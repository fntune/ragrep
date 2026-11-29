//! Black-box CLI/server smoke tests.
//!
//! Spawns the built `ragrep` binary as a subprocess and drives the documented
//! release contract end to end — `ingest` → `serve` → HTTP `/ready` + `/search`
//! → `<term> --server` → SIGTERM — with the keyless `hash` embedder so the whole
//! flow runs offline. This is the only coverage of arg parsing, config/env
//! resolution, TCP bind, and graceful shutdown; the in-process router tests
//! (`tests/e2e.rs`) never exercise the binary itself.

use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

/// Binary under test; Cargo exports this path to integration tests.
const BIN: &str = env!("CARGO_BIN_EXE_ragrep");

/// Kills the spawned server if a test panics before its explicit shutdown.
struct ChildGuard(Child);
impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .expect("bind ephemeral port")
        .local_addr()
        .unwrap()
        .port()
}

/// Write a hash-embedder config with one freshdesk index, rooted under `tmp`.
fn write_config(tmp: &Path) -> PathBuf {
    let cfg_path = tmp.join("config.toml");
    let toml = format!(
        "[data]\nraw_dir = \"{}\"\nindex_dir = \"{}\"\n\n\
         [embedding]\nprovider = \"hash\"\nmodel_name = \"smoke\"\n\n\
         [reranker]\nprovider = \"none\"\n\n\
         [[index]]\nid = \"help-articles\"\nconnector = \"freshdesk\"\n",
        tmp.join("raw").display(),
        tmp.join("index").display(),
    );
    std::fs::write(&cfg_path, toml).unwrap();
    cfg_path
}

/// Seed two freshdesk records into the raw store `ragrep ingest` reads.
fn seed_articles(tmp: &Path) {
    let dir = tmp.join("raw").join("help-articles");
    std::fs::create_dir_all(&dir).unwrap();
    let mut f = std::fs::File::create(dir.join("records.jsonl")).unwrap();
    for rec in [
        serde_json::json!({"id":"1","title":"Profile","content":"identity verification flow","status":2}),
        serde_json::json!({"id":"2","title":"Uploads","content":"maximum upload size and limits","status":2}),
    ] {
        writeln!(f, "{rec}").unwrap();
    }
}

#[test]
fn tiling_changes_require_full_forced_ingest() {
    let root = tempfile::tempdir().unwrap();
    seed_articles(root.path());
    let config = write_config(root.path());
    let native = std::fs::read_to_string(&config).unwrap();
    let tiled = native.replace(
        "[embedding]",
        "[embedding]\nruntime_dim = 1024\ndim_expansion = \"tile\"",
    );
    let ingest = |args: &[&str]| {
        Command::new(BIN)
            .current_dir(root.path())
            .args(["ingest", "--config"])
            .arg(&config)
            .args(args)
            .output()
            .unwrap()
    };
    let success = |output: std::process::Output| {
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
    };
    success(ingest(&[]));
    let current = root.path().join("index/CURRENT");
    let tiled_larger = tiled.replace("1024", "1536");
    for next in [&tiled, &tiled_larger, &native] {
        std::fs::write(&config, next).unwrap();
        let generation = std::fs::read_to_string(&current).unwrap();
        for args in [
            &[][..],
            &["--index", "help-articles"],
            &["--index", "help-articles", "--force"],
        ] {
            let output = ingest(args);
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(
                !output.status.success() && stderr.contains("ragrep ingest --force"),
                "{args:?}: {stderr}"
            );
            assert_eq!(std::fs::read_to_string(&current).unwrap(), generation);
        }
        success(ingest(&["--force"]));
        assert_ne!(std::fs::read_to_string(&current).unwrap(), generation);
    }
}

fn get_json(client: &reqwest::blocking::Client, url: &str) -> Option<serde_json::Value> {
    let resp = client.get(url).send().ok()?;
    resp.status()
        .is_success()
        .then(|| resp.json().ok())
        .flatten()
}

/// Poll `/ready` until it reports a loaded generation (chunks > 0), or panic.
fn wait_ready(client: &reqwest::blocking::Client, base: &str) -> serde_json::Value {
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        if let Some(body) = get_json(client, &format!("{base}/ready")) {
            if body["chunks"].as_u64().unwrap_or(0) > 0 {
                return body;
            }
        }
        assert!(
            Instant::now() < deadline,
            "server never became ready with chunks>0 within 20s"
        );
        std::thread::sleep(Duration::from_millis(100));
    }
}

fn result_ids(body: &serde_json::Value) -> Vec<String> {
    body["results"]
        .as_array()
        .map(|rs| {
            rs.iter()
                .filter_map(|r| r["id"].as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default()
}

#[test]
fn help_shows_about_and_subcommands() {
    let out = Command::new(BIN).arg("--help").output().unwrap();
    assert!(out.status.success());
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(
        text.contains("Hybrid-retrieval engine"),
        "help shows the about line: {text}"
    );
    for sub in ["serve", "ingest", "stats", "inspect"] {
        assert!(
            text.contains(sub),
            "help lists the {sub} subcommand: {text}"
        );
    }
}

#[test]
fn version_prints_crate_version() {
    let out = Command::new(BIN).arg("--version").output().unwrap();
    assert!(out.status.success());
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(
        text.contains(env!("CARGO_PKG_VERSION")),
        "version output: {text}"
    );
}

#[test]
fn serve_help_lists_bind_flags() {
    let out = Command::new(BIN)
        .args(["serve", "--help"])
        .output()
        .unwrap();
    assert!(out.status.success());
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("--port"), "serve --help shows --port: {text}");
    assert!(text.contains("--host"), "serve --help shows --host: {text}");
    assert!(text.contains("--ready-json"));
    assert!(text.contains("--exit-on-stdin-eof"));
}

fn sidecar_command(tmp: &Path, cfg: &Path) -> Command {
    let mut command = Command::new(BIN);
    command
        .env_clear()
        .env("HOME", tmp)
        .env("RAGREP_NO_DOTENV", "1")
        .current_dir(tmp)
        .args([
            "serve",
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--ready-json",
            "--exit-on-stdin-eof",
            "--config",
        ])
        .arg(cfg)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    command
}

fn sidecar_ready(child: &mut Child) -> serde_json::Value {
    let line = sidecar_readiness(child)
        .recv_timeout(Duration::from_secs(10))
        .expect("sidecar readiness within 10s")
        .expect("read sidecar readiness");
    serde_json::from_str(&line).expect("sidecar emitted JSON readiness")
}

fn sidecar_readiness(child: &mut Child) -> std::sync::mpsc::Receiver<std::io::Result<String>> {
    let stdout = child.stdout.take().unwrap();
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let mut line = String::new();
        let result = BufReader::new(stdout).read_line(&mut line).map(|_| line);
        let _ = sender.send(result);
    });
    receiver
}

fn wait_for_exit(child: &mut Child) -> std::process::ExitStatus {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        if let Some(status) = child.try_wait().unwrap() {
            return status;
        }
        assert!(Instant::now() < deadline, "sidecar did not exit within 10s");
        std::thread::sleep(Duration::from_millis(25));
    }
}

#[test]
fn sidecar_reports_assigned_port_and_exits_on_parent_eof() {
    let tmp = tempfile::tempdir().unwrap();
    let cfg = write_config(tmp.path());
    let mut guard = ChildGuard(sidecar_command(tmp.path(), &cfg).spawn().unwrap());
    let ready = sidecar_ready(&mut guard.0);
    assert_eq!(ready["type"], "ready");
    assert_eq!(ready["protocolVersion"], 1);
    let address = ready["address"].as_str().unwrap();
    let url = reqwest::Url::parse(address).unwrap();
    assert_eq!(url.host_str(), Some("127.0.0.1"));
    assert_ne!(url.port().unwrap(), 0);
    let client = reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(2))
        .build()
        .unwrap();
    assert!(get_json(&client, &format!("{address}/ready")).is_some());
    guard
        .0
        .stdin
        .as_mut()
        .unwrap()
        .write_all(b"alive\n")
        .unwrap();
    assert!(guard.0.try_wait().unwrap().is_none());
    drop(guard.0.stdin.take());
    assert!(wait_for_exit(&mut guard.0).success());
}

#[test]
fn replacement_worker_serves_the_deletion_published_during_shutdown() {
    let tmp = tempfile::tempdir().unwrap();
    let cfg = write_config(tmp.path());
    seed_articles(tmp.path());
    let initial = Command::new(BIN)
        .env_clear()
        .env("RAGREP_NO_DOTENV", "1")
        .args(["ingest", "--config"])
        .arg(&cfg)
        .output()
        .unwrap();
    assert!(initial.status.success());
    let start_worker = || {
        ChildGuard(
            sidecar_command(tmp.path(), &cfg)
                .env("RAGREP_WORKER_LOCK", tmp.path().join("worker.lock"))
                .env("RAGREP_SOURCES_PAUSED", "1")
                .spawn()
                .unwrap(),
        )
    };
    let client = reqwest::blocking::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(5))
        .build()
        .unwrap();
    let mut old = start_worker();
    let ready = sidecar_ready(&mut old.0);
    let address = ready["address"].as_str().unwrap();
    let search =
        |address| get_json(&client, &format!("{address}/search?q=identity&mode=grep")).unwrap();
    assert_eq!(result_ids(&search(address)).len(), 1);
    let deletion = client
        .delete(format!("{address}/knowledge/records/help-articles/1"))
        .send()
        .unwrap();
    assert!(deletion.status().is_success());
    let marker = tmp.path().join("raw/help-articles/.publish-pending");
    assert!(marker.exists());

    let mut replacement = start_worker();
    let readiness = sidecar_readiness(&mut replacement.0);
    // The old worker is paused until EOF, so a replacement that loads now serves the old index.
    let early = match readiness.recv_timeout(Duration::from_secs(2)) {
        Ok(line) => Some(line.unwrap()),
        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => None,
        Err(error) => panic!("read replacement readiness: {error}"),
    };
    drop(old.0.stdin.take());
    assert!(wait_for_exit(&mut old.0).success());
    assert!(!marker.exists(), "the old worker must publish before exit");

    let started_early = early.is_some();
    let line = early.unwrap_or_else(|| {
        readiness
            .recv_timeout(Duration::from_secs(10))
            .expect("replacement readiness after the old worker exits")
            .unwrap()
    });
    let ready: serde_json::Value = serde_json::from_str(&line).unwrap();
    assert_eq!(
        result_ids(&search(ready["address"].as_str().unwrap())).len(),
        0,
        "the replacement still serves the deleted record after the old worker cleared its marker"
    );
    assert!(
        !started_early,
        "the replacement started before the old worker exited"
    );
    drop(replacement.0.stdin.take());
    assert!(wait_for_exit(&mut replacement.0).success());
}

#[test]
fn managed_server_parent_eof_bounds_shutdown_with_a_blocked_publication() {
    let tmp = tempfile::tempdir().unwrap();
    let cfg = write_config(tmp.path());
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let config = std::fs::read_to_string(&cfg).unwrap().replace(
        "provider = \"hash\"\nmodel_name = \"smoke\"",
        &format!(
            "provider = \"openai\"\nmodel_name = \"text-embedding-3-small\"\ndim = 2\nbase_url = \"http://{}\"",
            listener.local_addr().unwrap()
        ),
    );
    std::fs::write(&cfg, config).unwrap();
    let mut guard = ChildGuard(sidecar_command(tmp.path(), &cfg).spawn().unwrap());
    let ready = sidecar_ready(&mut guard.0);
    let address = ready["address"].as_str().unwrap();
    let response = reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(2))
        .build()
        .unwrap()
        .post(format!("{address}/knowledge/records/help-articles"))
        .json(&serde_json::json!({"upsert":[{"id":"one","title":"Durable record","content":"Recover this after parent loss","status":2}]}))
        .send()
        .unwrap();
    assert!(response.status().is_success());
    let deadline = Instant::now() + Duration::from_secs(10);
    let _blocked_connection = loop {
        match listener.accept() {
            Ok((connection, _)) => break connection,
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                assert!(
                    Instant::now() < deadline,
                    "publisher did not request embeddings"
                );
                assert!(guard.0.try_wait().unwrap().is_none());
                std::thread::sleep(Duration::from_millis(25));
            }
            Err(error) => panic!("accept embed request: {error}"),
        }
    };
    let closed_at = Instant::now();
    drop(guard.0.stdin.take());
    assert!(wait_for_exit(&mut guard.0).success());
    assert!(closed_at.elapsed() < Duration::from_secs(6));
    assert!(tmp.path().join("raw/help-articles/records.jsonl").exists());
    assert!(tmp
        .path()
        .join("raw/help-articles/.publish-pending")
        .exists());
    // The raw publication journal survives the watchdog exit and replays.
    let cfg = write_config(tmp.path());
    let mut recovered = ChildGuard(sidecar_command(tmp.path(), &cfg).spawn().unwrap());
    let ready = sidecar_ready(&mut recovered.0);
    let client = reqwest::blocking::Client::new();
    wait_ready(&client, ready["address"].as_str().unwrap());
    drop(recovered.0.stdin.take());
    assert!(wait_for_exit(&mut recovered.0).success());
}

#[cfg(unix)]
#[test]
fn sidecar_sigterm_exits_while_parent_stdin_remains_open() {
    let tmp = tempfile::tempdir().unwrap();
    let cfg = write_config(tmp.path());
    let mut guard = ChildGuard(sidecar_command(tmp.path(), &cfg).spawn().unwrap());
    sidecar_ready(&mut guard.0);
    assert!(Command::new("kill")
        .args(["-TERM", &guard.0.id().to_string()])
        .status()
        .unwrap()
        .success());
    assert!(wait_for_exit(&mut guard.0).success());
    assert!(guard.0.stdin.is_some());
}

#[test]
fn sidecar_can_disable_both_dotenv_discovery_locations() {
    for relative in [".env", ".config/ragrep/.env"] {
        let tmp = tempfile::tempdir().unwrap();
        let cfg = write_config(tmp.path());
        let dotenv = tmp.path().join(relative);
        std::fs::create_dir_all(dotenv.parent().unwrap()).unwrap();
        std::fs::write(&dotenv, "RAGREP_AUTH_MODE=unexpected\n").unwrap();
        let mut guard = ChildGuard(sidecar_command(tmp.path(), &cfg).spawn().unwrap());
        sidecar_ready(&mut guard.0);
        drop(guard.0.stdin.take());
        assert!(wait_for_exit(&mut guard.0).success());

        let output = sidecar_command(tmp.path(), &cfg)
            .env_remove("RAGREP_NO_DOTENV")
            .stderr(Stdio::piped())
            .output()
            .unwrap();
        assert!(!output.status.success());
        assert!(String::from_utf8_lossy(&output.stderr)
            .contains("unsupported RAGREP_AUTH_MODE=unexpected"));
    }
}

#[test]
fn managed_ingest_finishes_while_parent_stdin_remains_open() {
    let tmp = tempfile::tempdir().unwrap();
    let cfg = write_config(tmp.path());
    seed_articles(tmp.path());
    let mut guard = ChildGuard(
        Command::new(BIN)
            .env_clear()
            .env("RAGREP_NO_DOTENV", "1")
            .args(["ingest", "--exit-on-stdin-eof", "--config"])
            .arg(cfg)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap(),
    );
    assert!(wait_for_exit(&mut guard.0).success());
    assert!(guard.0.stdin.is_some());
    assert!(tmp.path().join("index/CURRENT").exists());
}

#[test]
fn managed_ingest_parent_eof_cancels_blocked_embedding_without_replacing_generation() {
    let tmp = tempfile::tempdir().unwrap();
    let cfg = write_config(tmp.path());
    seed_articles(tmp.path());
    let initial = Command::new(BIN)
        .env_clear()
        .env("RAGREP_NO_DOTENV", "1")
        .args(["ingest", "--config"])
        .arg(&cfg)
        .output()
        .unwrap();
    assert!(initial.status.success());
    let current = tmp.path().join("index/CURRENT");
    let previous = std::fs::read(&current).unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let config = std::fs::read_to_string(&cfg).unwrap().replace(
        "provider = \"hash\"\nmodel_name = \"smoke\"",
        &format!(
            "provider = \"openai\"\nmodel_name = \"text-embedding-3-small\"\ndim = 2\nbase_url = \"http://{}\"",
            listener.local_addr().unwrap()
        ),
    );
    std::fs::write(&cfg, config).unwrap();
    let mut guard = ChildGuard(
        Command::new(BIN)
            .env_clear()
            .env("RAGREP_NO_DOTENV", "1")
            .args(["ingest", "--exit-on-stdin-eof", "--config"])
            .arg(cfg)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap(),
    );
    let deadline = Instant::now() + Duration::from_secs(10);
    let _blocked_connection = loop {
        match listener.accept() {
            Ok((connection, _)) => break connection,
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                assert!(
                    Instant::now() < deadline,
                    "ingest did not request embeddings"
                );
                assert!(guard.0.try_wait().unwrap().is_none());
                std::thread::sleep(Duration::from_millis(25));
            }
            Err(error) => panic!("accept embed request: {error}"),
        }
    };
    drop(guard.0.stdin.take());
    assert!(!wait_for_exit(&mut guard.0).success());
    assert_eq!(std::fs::read(current).unwrap(), previous);
}

#[test]
fn ingest_serve_query_offline_end_to_end() {
    let tmp = tempfile::tempdir().unwrap();
    let cfg = write_config(tmp.path());
    seed_articles(tmp.path());

    let ingest = Command::new(BIN)
        .args(["ingest", "--config"])
        .arg(&cfg)
        .output()
        .unwrap();
    assert!(
        ingest.status.success(),
        "ingest failed: {}",
        String::from_utf8_lossy(&ingest.stderr)
    );

    // Ignore shell overrides that could enable authentication or block writes.
    let port = free_port();
    let base = format!("http://127.0.0.1:{port}");
    let child = Command::new(BIN)
        .args(["serve", "--host", "127.0.0.1", "--port"])
        .arg(port.to_string())
        .arg("--config")
        .arg(&cfg)
        .env_remove("RAGREP_AUTH_TOKEN")
        .env_remove("RAGREP_AUTH_MODE")
        .env_remove("RAGREP_API_KEYS_FILE")
        .env_remove("RAGREP_PROFILE")
        .spawn()
        .unwrap();
    let mut guard = ChildGuard(child);
    let client = reqwest::blocking::Client::new();

    let ready = wait_ready(&client, &base);
    assert_eq!(ready["provider"], "hash");

    let grep = get_json(&client, &format!("{base}/search?q=identity&mode=grep&n=5")).unwrap();
    assert!(
        result_ids(&grep)
            .iter()
            .any(|id| id.contains("help-articles")),
        "grep over HTTP found the ingested article: {:?}",
        result_ids(&grep)
    );
    let semantic = get_json(
        &client,
        &format!("{base}/search?q=maximum%20upload&mode=semantic&n=5"),
    )
    .unwrap();
    assert!(
        !result_ids(&semantic).is_empty(),
        "semantic search over HTTP returns hits via the hash embedder"
    );

    let proxy = Command::new(BIN)
        .args(["identity", "--server", &base, "--mode", "grep", "--json"])
        .env_remove("RAGREP_AUTH_TOKEN")
        .output()
        .unwrap();
    assert!(
        proxy.status.success(),
        "query --server failed: {}",
        String::from_utf8_lossy(&proxy.stderr)
    );
    let proxy_out = String::from_utf8_lossy(&proxy.stdout);
    assert!(
        proxy_out.contains("help-articles"),
        "query --server returned the article: {proxy_out}"
    );

    let pid = guard.0.id();
    assert!(
        Command::new("kill")
            .args(["-TERM", &pid.to_string()])
            .status()
            .unwrap()
            .success(),
        "dispatched SIGTERM"
    );
    let deadline = Instant::now() + Duration::from_secs(10);
    let status = loop {
        if let Some(status) = guard.0.try_wait().unwrap() {
            break status;
        }
        assert!(
            Instant::now() < deadline,
            "server did not exit within 10s of SIGTERM"
        );
        std::thread::sleep(Duration::from_millis(50));
    };
    assert!(
        status.success(),
        "graceful shutdown should exit 0, got {status:?}"
    );
}

/// An engine binary from before the worker protocol report starts and prints
/// a readiness line, so the service must refuse it before it accepts work.
#[cfg(unix)]
#[test]
fn service_refuses_an_engine_binary_with_another_worker_protocol() {
    use std::os::unix::fs::PermissionsExt;
    let tmp = tempfile::tempdir().unwrap();
    let old = tmp.path().join("old-ragrep");
    std::fs::write(
        &old,
        "#!/bin/sh\nfor arg in \"$@\"; do [ \"$arg\" = --worker-protocol ] && exit 2; done\nprintf '{\"type\":\"ready\",\"address\":\"http://127.0.0.1:1\",\"protocolVersion\":1}\\n'\nsleep 30\n",
    )
    .unwrap();
    std::fs::set_permissions(&old, std::fs::Permissions::from_mode(0o700)).unwrap();
    let output = Command::new(BIN)
        .args(["service", "--port", "0", "--data-dir"])
        .arg(tmp.path().join("data"))
        .arg("--engine-binary")
        .arg(&old)
        .env("RAGREP_NO_DOTENV", "1")
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("worker protocol"), "{stderr}");
    let probe = Command::new(BIN)
        .args(["serve", "--worker-protocol"])
        .output()
        .unwrap();
    let reported: serde_json::Value = serde_json::from_slice(&probe.stdout).unwrap();
    assert_eq!(reported["workerProtocol"], ragrep::serve::WORKER_PROTOCOL);
}

#[cfg(unix)]
#[test]
fn service_refuses_worker_protocol_two() {
    use std::os::unix::fs::PermissionsExt;
    let tmp = tempfile::tempdir().unwrap();
    let old = tmp.path().join("old-ragrep");
    std::fs::write(
        &old,
        "#!/bin/sh\n[ \"$2\" = --worker-protocol ] || exit 1\nprintf '{\"workerProtocol\":2}\\n'\n",
    )
    .unwrap();
    std::fs::set_permissions(&old, std::fs::Permissions::from_mode(0o700)).unwrap();
    let output = Command::new(BIN)
        .args([
            "service",
            "--port",
            "0",
            "--exit-on-stdin-eof",
            "--data-dir",
        ])
        .arg(tmp.path().join("data"))
        .arg("--engine-binary")
        .arg(&old)
        .env_clear()
        .env("HOME", tmp.path())
        .env("RAGREP_NO_DOTENV", "1")
        .stdin(Stdio::null())
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !output.status.success(),
        "service accepted worker protocol 2"
    );
    assert!(stderr.contains("uses worker protocol 2"), "{stderr}");
}

/// The probe runs with the same environment as a worker and has a deadline.
#[cfg(unix)]
#[test]
fn service_probes_a_wrapped_engine_with_the_worker_environment_and_a_deadline() {
    use std::os::unix::fs::PermissionsExt;
    let tmp = tempfile::tempdir().unwrap();
    let script = |name: &str, body: String| {
        let path = tmp.path().join(name);
        std::fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o700)).unwrap();
        path
    };
    // /bin/sh supplies a default PATH when none is set, so the check looks for
    // a directory only the caller's PATH has.
    let marker = tmp.path().join("caller-path");
    std::fs::create_dir(&marker).unwrap();
    let wrapper = script(
        "wrapper",
        format!(
            "case \":$PATH:\" in *\":{}:\"*) ;; *) exit 3 ;; esac\nexec \"{BIN}\" \"$@\"",
            marker.display()
        ),
    );
    let path = format!("{}:{}", std::env::var("PATH").unwrap(), marker.display());
    let output = Command::new(BIN)
        .args([
            "service",
            "--port",
            "0",
            "--exit-on-stdin-eof",
            "--data-dir",
        ])
        .arg(tmp.path().join("wrapped"))
        .arg("--engine-binary")
        .arg(&wrapper)
        .env("RAGREP_NO_DOTENV", "1")
        .env("PATH", &path)
        .stdin(Stdio::null())
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!stderr.contains("worker protocol"), "{stderr}");
    let hanging = script(
        "hanging",
        "for arg in \"$@\"; do [ \"$arg\" = --worker-protocol ] && exec sleep 60; done".into(),
    );
    let started = Instant::now();
    let output = Command::new(BIN)
        .args(["service", "--port", "0", "--data-dir"])
        .arg(tmp.path().join("hanging"))
        .arg("--engine-binary")
        .arg(&hanging)
        .env("RAGREP_NO_DOTENV", "1")
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(started.elapsed() < Duration::from_secs(30));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("did not report its worker protocol"),
        "{stderr}"
    );
}
