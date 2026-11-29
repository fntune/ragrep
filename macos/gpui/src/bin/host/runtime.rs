use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::json;
use std::{
    fs::{self, DirBuilder, File, OpenOptions},
    io::{BufRead, BufReader, Write},
    os::{
        fd::AsRawFd,
        unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt},
    },
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};
use url::Url;
use uuid::Uuid;

use super::platform::Platform;

pub struct Runtime {
    pub stopping: Arc<AtomicBool>,
    pub status: Arc<Mutex<String>>,
    supervisor: Option<JoinHandle<()>>,
    listener: Option<JoinHandle<()>>,
    platform: Arc<Platform>,
    _lock: File,
}

impl Runtime {
    pub fn start(root: &Path, resources: PathBuf) -> Result<Option<Self>> {
        DirBuilder::new().recursive(true).mode(0o700).create(root)?;
        let lock = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW)
            .open(root.join("macos-host.lock"))?;
        // The lock descriptor stays open until all listeners have shut down.
        if unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
            let error = std::io::Error::last_os_error();
            if error.kind() == std::io::ErrorKind::WouldBlock {
                return Ok(None);
            }
            return Err(error).context("Locking the Ragrep data directory");
        }

        let stopping = Arc::new(AtomicBool::new(false));
        let status = Arc::new(Mutex::new("Starting service…".into()));
        let token = format!("{}{}", Uuid::new_v4(), Uuid::new_v4());
        let platform_token = format!("{}{}", Uuid::new_v4(), Uuid::new_v4());
        let platform = Arc::new(Platform::new(root, platform_token.clone())?);
        let connection = root.join("macos-connection.json");
        let _ = fs::remove_file(&connection);
        let listener = platform.listen(Arc::clone(&stopping))?;
        let service = Service {
            connection,
            root: root.to_owned(),
            resources,
            token,
            platform_token,
            stopping: Arc::clone(&stopping),
            status: Arc::clone(&status),
        };
        let supervisor = thread::spawn(move || service.supervise());
        Ok(Some(Self {
            stopping,
            status,
            supervisor: Some(supervisor),
            listener: Some(listener),
            platform,
            _lock: lock,
        }))
    }

    pub fn stop(&mut self) {
        self.stopping.store(true, Ordering::Relaxed);
        if let Some(supervisor) = self.supervisor.take() {
            let _ = supervisor.join();
        }
        if let Some(listener) = self.listener.take() {
            let _ = listener.join();
        }
        self.platform.stop();
    }
}

impl Drop for Runtime {
    fn drop(&mut self) {
        self.stop();
    }
}

struct Service {
    connection: PathBuf,
    root: PathBuf,
    resources: PathBuf,
    token: String,
    platform_token: String,
    stopping: Arc<AtomicBool>,
    status: Arc<Mutex<String>>,
}

#[derive(Deserialize)]
struct ReadyMessage {
    #[serde(rename = "type")]
    kind: String,
    address: String,
}

impl Service {
    fn supervise(self) {
        while !self.stopping.load(Ordering::Relaxed) {
            let result = self.run();
            let _ = fs::remove_file(&self.connection);
            if self.stopping.load(Ordering::Relaxed) {
                break;
            }
            if let Err(error) = result {
                eprintln!("RagrepHost: {error:#}");
                *self.status.lock().unwrap() = format!("{error}. Retrying shortly…");
            }
            for _ in 0..50 {
                if self.stopping.load(Ordering::Relaxed) {
                    break;
                }
                thread::sleep(Duration::from_millis(100));
            }
        }
    }

    fn run(&self) -> Result<()> {
        let executable = self.resources.join("bin/ragrep");
        ensure!(
            executable.is_file(),
            "The bundled Ragrep executable is missing. Rebuild with script/build_and_run.sh"
        );
        let log = private_log(&self.root.join("service.log"))?;
        let mut command = Command::new(executable);
        for name in [
            "VOYAGE_API_KEY",
            "OPENAI_API_KEY",
            "GEMINI_API_KEY",
            "RAGREP_AUTH_TOKEN",
            "RAGREP_INDEX_DIR",
            "RAGREP_CONFIG",
            "RAGREP_API_KEYS_FILE",
        ] {
            command.env_remove(name);
        }
        let child = command
            .args(["service", "--data-dir"])
            .arg(&self.root)
            .args(["--port", "0", "--ready-json", "--exit-on-stdin-eof"])
            .env("RAGREP_NO_DOTENV", "1")
            .env("RAGREP_SERVICE_TOKEN", &self.token)
            .env("RAGREP_PLATFORM_SOCKET", self.root.join("platform.sock"))
            .env("RAGREP_PLATFORM_TOKEN", &self.platform_token)
            .env("RAGREP_PLUGINS_DIR", self.resources.join("plugins"))
            .env("RAGREP_NODE_PATH", self.resources.join("bin/node"))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(log)
            .spawn()
            .context("Starting the knowledge service")?;
        let mut child = ManagedService(child);
        let stdout = child.0.stdout.take().unwrap();
        let (addresses, ready) = mpsc::sync_channel(1);
        thread::spawn(move || {
            let mut reader = BufReader::new(stdout);
            let mut line = Vec::new();
            loop {
                line.clear();
                let mut limited = std::io::Read::take(&mut reader, 1_000_001);
                match limited.read_until(b'\n', &mut line) {
                    Ok(1..=1_000_000) => {
                        if let Ok(message) = serde_json::from_slice::<ReadyMessage>(&line)
                            && message.kind == "ready"
                            && Url::parse(&message.address).is_ok_and(|address| {
                                address.scheme() == "http"
                                    && address.host_str() == Some("127.0.0.1")
                            })
                        {
                            let _ = addresses.try_send(message.address);
                        }
                    }
                    Ok(0) | Err(_) => break,
                    _ => {}
                }
            }
        });
        while !self.stopping.load(Ordering::Relaxed) {
            if let Some(status) = child.0.try_wait()? {
                anyhow::bail!("The knowledge service exited ({status})");
            }
            if let Ok(address) = ready.try_recv() {
                private_json(
                    &self.connection,
                    &json!({"address": address.as_str(), "token": self.token, "platformToken": self.platform_token}),
                )?;
                *self.status.lock().unwrap() = "Search and Ask are ready".into();
            }
            thread::sleep(Duration::from_millis(100));
        }
        Ok(())
    }
}

struct ManagedService(Child);

impl Drop for ManagedService {
    fn drop(&mut self) {
        drop(self.0.stdin.take());
        let deadline = Instant::now() + Duration::from_secs(2);
        while let Ok(None) = self.0.try_wait() {
            if Instant::now() >= deadline {
                let _ = self.0.kill();
                let _ = self.0.wait();
                break;
            }
            thread::sleep(Duration::from_millis(20));
        }
    }
}

pub fn private_log(path: &Path) -> Result<File> {
    let file = OpenOptions::new()
        .create(true)
        .append(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW)
        .open(path)?;
    file.set_permissions(fs::Permissions::from_mode(0o600))?;
    Ok(file)
}

pub fn private_json(path: &Path, value: &impl serde::Serialize) -> Result<()> {
    let mut file = tempfile::NamedTempFile::new_in(path.parent().unwrap())?;
    serde_json::to_writer(file.as_file_mut(), value)?;
    file.flush()?;
    file.as_file().sync_all()?;
    file.persist(path)?;
    Ok(())
}
