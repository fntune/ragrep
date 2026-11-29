//! Portable knowledge service process entrypoint.
use anyhow::{Context, Result};
use clap::Args;
use std::{
    io::Write,
    net::{IpAddr, Ipv4Addr, SocketAddr},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::Duration,
};

const OLLAMA_ADDRESS: SocketAddr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 11435);

/// The watcher owns the child. Dropping this guard revokes trust immediately
/// and aborts that watcher, which kills the child through `kill_on_drop`.
struct ManagedOllama {
    alive: Arc<AtomicBool>,
    watcher: tokio::task::JoinHandle<()>,
}

impl Drop for ManagedOllama {
    fn drop(&mut self) {
        self.alive.store(false, Ordering::Release);
        self.watcher.abort();
    }
}

impl ManagedOllama {
    async fn stop(mut self) {
        self.alive.store(false, Ordering::Release);
        self.watcher.abort();
        let _ = (&mut self.watcher).await;
    }
}

fn watch_ollama(mut child: tokio::process::Child) -> ManagedOllama {
    let alive = Arc::new(AtomicBool::new(true));
    let watched = alive.clone();
    let watcher = tokio::spawn(async move {
        struct Revoke(Arc<AtomicBool>);
        impl Drop for Revoke {
            fn drop(&mut self) {
                self.0.store(false, Ordering::Release);
            }
        }
        let _revoke = Revoke(watched);
        let status = child.wait().await;
        tracing::warn!(
            ?status,
            "Private Ollama runtime exited; local-model access revoked"
        );
    });
    ManagedOllama { alive, watcher }
}

async fn wait_for_ollama(
    child: &mut tokio::process::Child,
    address: SocketAddr,
    startup_timeout: Duration,
) -> Result<()> {
    let client = reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_millis(500))
        .build()?;
    let health = async {
        loop {
            if let Some(status) = child.try_wait()? {
                anyhow::bail!("Private Ollama exited before becoming healthy ({status})");
            }
            let healthy = match client
                .get(format!("http://{address}/api/version"))
                .send()
                .await
            {
                Ok(response) if response.status().is_success() => response
                    .json::<serde_json::Value>()
                    .await
                    .ok()
                    .is_some_and(|value| {
                        value["version"]
                            .as_str()
                            .is_some_and(|version| !version.is_empty())
                    }),
                _ => false,
            };
            // A response on the port never establishes ownership on its own.
            // The child we launched must still be running after the response.
            if let Some(status) = child.try_wait()? {
                anyhow::bail!("Private Ollama exited before becoming healthy ({status})");
            }
            if healthy {
                return Ok::<_, anyhow::Error>(());
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    };
    tokio::time::timeout(startup_timeout, health)
        .await
        .context("Private Ollama did not become healthy within the startup deadline")??;
    Ok(())
}

async fn start_ollama(
    binary: &Path,
    address: SocketAddr,
    startup_timeout: Duration,
) -> Result<ManagedOllama> {
    // Probe the actual TCP port before spawning, including non-HTTP occupants.
    // Ollama needs to bind this address itself, so release the probe just before
    // launch and verify the child both before and after the health request.
    let reservation = std::net::TcpListener::bind(address).with_context(|| {
        format!("Private Ollama address {address} is already in use or unavailable")
    })?;
    let mut command = tokio::process::Command::new(binary);
    command.arg("serve").env_clear();
    for key in ["PATH", "HOME", "TMPDIR", "TMP", "TEMP", "OLLAMA_MODELS"] {
        if let Some(value) = std::env::var_os(key) {
            command.env(key, value);
        }
    }
    command
        .env("OLLAMA_HOST", address.to_string())
        .env("OLLAMA_NO_CLOUD", "1")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::inherit())
        .kill_on_drop(true);
    drop(reservation);
    let mut child = command.spawn().context("Starting private Ollama runtime")?;
    wait_for_ollama(&mut child, address, startup_timeout).await?;
    Ok(watch_ollama(child))
}

#[derive(Args, Debug)]
pub struct ServiceArgs {
    /// Private application data root. Defaults to the per-user Ragrep directory.
    #[arg(long)]
    pub data_dir: Option<PathBuf>,
    #[arg(long, default_value = "127.0.0.1")]
    pub host: String,
    #[arg(long, default_value_t = 0)]
    pub port: u16,
    #[arg(long)]
    pub ready_json: bool,
    /// Enable authenticated MCP over HTTP at /mcp (disabled by default).
    #[arg(long)]
    pub mcp_http: bool,
    #[arg(long)]
    pub exit_on_stdin_eof: bool,
    #[arg(long, env = "RAGREP_PLUGINS_DIR")]
    pub plugin_dir: Option<PathBuf>,
    /// Executable for private engine workers (normally this executable).
    #[arg(long)]
    pub engine_binary: Option<PathBuf>,
    /// Launch a private Ollama runtime with cloud forwarding disabled.
    #[arg(long)]
    pub ollama: Option<PathBuf>,
}

pub fn default_data_dir() -> PathBuf {
    if let Some(value) = std::env::var_os("RAGREP_DATA_DIR") {
        return value.into();
    }
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    if cfg!(target_os = "macos") {
        home.join("Library/Application Support/Ragrep")
    } else {
        home.join(".local/share/ragrep")
    }
}

pub fn run(args: ServiceArgs) -> Result<()> {
    use tracing_subscriber::prelude::*;
    let _ = tracing_subscriber::registry()
        .with(tracing_subscriber::EnvFilter::from_default_env())
        // Rig's provider encoders can trace complete prompts and embeddings
        // independently of its telemetry-content setting. This hard filter
        // keeps those events out even when RUST_LOG explicitly enables TRACE.
        .with(tracing_subscriber::filter::filter_fn(|metadata| {
            !["rig", "rig_core", "rig_http", "rig_reqwest"]
                .iter()
                .any(|prefix| {
                    metadata.target() == *prefix
                        || metadata
                            .target()
                            .strip_prefix(prefix)
                            .is_some_and(|suffix| suffix.starts_with("::"))
                })
        }))
        .with(tracing_subscriber::fmt::layer().with_writer(std::io::stderr))
        .try_init();
    if !matches!(args.host.as_str(), "127.0.0.1" | "localhost" | "::1")
        && std::env::var("RAGREP_SERVICE_TOKEN")
            .ok()
            .filter(|s| !s.is_empty())
            .is_none()
    {
        anyhow::bail!("Non-loopback service requires RAGREP_SERVICE_TOKEN");
    }
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    rt.block_on(async move {
        let ollama = if let Some(binary) = &args.ollama {
            Some(start_ollama(binary, OLLAMA_ADDRESS, Duration::from_secs(15)).await?)
        } else {
            None
        };
        let engine_binary = match args.engine_binary {
            Some(binary) => {
                crate::service::check_worker_protocol(&binary).await?;
                binary
            }
            None => std::env::current_exe()?,
        };
        let runtime = crate::service::KnowledgeRuntime::open(
            args.data_dir.unwrap_or_else(default_data_dir),
            engine_binary,
            args.plugin_dir
                .unwrap_or_else(crate::service::default_plugin_root),
            std::env::var("RAGREP_SERVICE_TOKEN").ok(),
        )?;
        if let Some(ollama) = &ollama {
            runtime.set_managed_local(ollama.alive.clone()).await;
            let crate::service::SettingsDocument {
                mut settings,
                revision,
            } = runtime.settings_document();
            settings.local_model.base_url = "http://127.0.0.1:11435/v1".into();
            runtime.update_settings(settings, Some(revision)).await?;
        }
        let listener = tokio::net::TcpListener::bind((args.host.as_str(), args.port)).await?;
        let address = format!("http://{}", listener.local_addr()?);
        runtime.set_address(address.clone()).await?;
        if args.ready_json {
            let mut out = std::io::stdout().lock();
            serde_json::to_writer(
                &mut out,
                &serde_json::json!({"type":"ready","protocolVersion":1,"address":address}),
            )?;
            out.write_all(b"\n")?;
            out.flush()?;
        } else {
            tracing::info!(%address,"Knowledge service listening");
        }
        let maintenance = runtime.start_maintenance();
        let state = Arc::clone(&runtime);
        let mcp = if args.mcp_http {
            Some(crate::service::mcp::ServiceClient::new(
                &address,
                &runtime.token,
            )?)
        } else {
            None
        };
        axum::serve(listener, crate::service::http::router_with_mcp(state, mcp))
            .with_graceful_shutdown(shutdown(args.exit_on_stdin_eof))
            .await?;
        maintenance.abort();
        runtime.shutdown().await;
        if let Some(ollama) = ollama {
            ollama.stop().await;
        }
        Ok::<(), anyhow::Error>(())
    })
}

async fn shutdown(stdin: bool) {
    let parent = async move {
        if !stdin {
            std::future::pending::<()>().await;
        }
        let (send, receive) = tokio::sync::oneshot::channel();
        std::thread::spawn(move || {
            use std::io::Read;
            let mut buffer = [0u8; 256];
            let mut input = std::io::stdin().lock();
            loop {
                match input.read(&mut buffer) {
                    Ok(0) | Err(_) => break,
                    Ok(_) => {}
                }
            }
            let _ = send.send(());
        });
        let _ = receive.await;
    };
    #[cfg(unix)]
    {
        let terminate = async {
            if let Ok(mut signal) =
                tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
            {
                signal.recv().await;
            } else {
                std::future::pending::<()>().await;
            }
        };
        tokio::select! {_=tokio::signal::ctrl_c()=>{},_=terminate=>{},_=parent=>{}}
    }
    #[cfg(not(unix))]
    {
        tokio::select! {_=tokio::signal::ctrl_c()=>{},_=parent=>{}}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn occupied_port_is_rejected_before_spawning_any_binary() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let error = start_ollama(
            Path::new("/nonexistent-ollama-fixture"),
            listener.local_addr().unwrap(),
            Duration::from_secs(1),
        )
        .await
        .err()
        .unwrap();
        assert!(error.to_string().contains("already in use"), "{error:#}");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn healthy_foreign_endpoint_does_not_authorize_an_exited_child() {
        use axum::{routing::get, Json, Router};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            axum::serve(
                listener,
                Router::new().route(
                    "/api/version",
                    get(|| async { Json(serde_json::json!({"version":"fixture"})) }),
                ),
            )
            .await
            .unwrap();
        });
        let mut child = tokio::process::Command::new("/bin/sh")
            .args(["-c", "exit 23"])
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        child.wait().await.unwrap();
        let error = wait_for_ollama(&mut child, address, Duration::from_secs(1))
            .await
            .unwrap_err();
        assert!(
            error.to_string().contains("exited before becoming healthy"),
            "{error:#}"
        );
        server.abort();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn unhealthy_child_has_a_bounded_startup_deadline() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let mut child = tokio::process::Command::new("/bin/sleep")
            .arg("30")
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let error = wait_for_ollama(
            &mut child,
            listener.local_addr().unwrap(),
            Duration::from_millis(80),
        )
        .await
        .unwrap_err();
        assert!(error.to_string().contains("startup deadline"), "{error:#}");
        child.kill().await.unwrap();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn child_exit_revokes_the_shared_live_flag() {
        let child = tokio::process::Command::new("/bin/sh")
            .args(["-c", "exit 0"])
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let managed = watch_ollama(child);
        tokio::time::timeout(Duration::from_secs(2), async {
            while managed.alive.load(Ordering::Acquire) {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();
        assert!(!managed.alive.load(Ordering::Acquire));
        managed.stop().await;
    }
}
