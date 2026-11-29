use anyhow::{Context, Result, ensure};
use reqwest::blocking::Client;
use serde_json::{Value, json};
use std::{
    net::TcpListener,
    os::unix::process::CommandExt,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{Arc, Mutex},
    thread,
    time::{Duration, Instant},
};

use super::runtime::private_log;

const ADDRESS: &str = "127.0.0.1:11435";
const BASE_URL: &str = "http://127.0.0.1:11435";
const HEALTH_URL: &str = "http://127.0.0.1:11435/api/version";

pub struct ModelHost {
    log: PathBuf,
    http: Client,
    state: Arc<Mutex<State>>,
}

#[derive(Default)]
struct State {
    process: Option<Child>,
    downloading: Option<String>,
    error: Option<String>,
    stopped: bool,
}

impl ModelHost {
    pub fn new(root: &Path) -> Result<Self> {
        Ok(Self {
            log: root.join("local-model.log"),
            http: Client::builder()
                .no_proxy()
                .connect_timeout(Duration::from_millis(250))
                .redirect(reqwest::redirect::Policy::none())
                .build()?,
            state: Arc::new(Mutex::new(State::default())),
        })
    }

    pub fn start(&self) -> Result<Value> {
        let mut state = self.state.lock().unwrap();
        self.ensure_running(&mut state)?;
        Ok(state.status())
    }

    pub fn status(&self) -> Value {
        self.state.lock().unwrap().status()
    }

    pub fn pull(&self, model: &str) -> Result<Value> {
        ensure!(
            !model.is_empty()
                && model.len() <= 200
                && !model.contains(['/', '\\'])
                && !model.to_ascii_lowercase().contains("cloud"),
            "Choose a local Ollama model name."
        );
        let mut state = self.state.lock().unwrap();
        self.ensure_running(&mut state)?;
        ensure!(
            state.downloading.is_none(),
            "A model download is already running."
        );
        state.downloading = Some(model.into());
        state.error = None;

        let model = model.to_owned();
        let shared_state = Arc::clone(&self.state);
        let http = self.http.clone();
        thread::spawn(move || {
            let result = (|| -> Result<()> {
                let response = http
                    .post(format!("{BASE_URL}/api/pull"))
                    .timeout(Duration::from_secs(3600))
                    .json(&json!({"model": model, "stream": false}))
                    .send()?;
                if !response.status().is_success() {
                    let error: Value = response.json().unwrap_or(Value::Null);
                    anyhow::bail!(
                        "{}",
                        error["error"].as_str().unwrap_or("Model download failed.")
                    );
                }
                Ok(())
            })();
            let mut state = shared_state.lock().unwrap();
            state.error = result.err().map(|error| error.to_string());
            state.downloading = None;
        });
        Ok(state.status())
    }

    pub fn stop(&self) {
        let mut state = self.state.lock().unwrap();
        state.stopped = true;
        state.stop_process();
    }

    fn ensure_running(&self, state: &mut State) -> Result<()> {
        ensure!(!state.stopped, "The Ragrep host is shutting down.");
        if state.running() {
            return Ok(());
        }
        let executable = [
            "/opt/homebrew/bin/ollama",
            "/usr/local/bin/ollama",
            "/Applications/Ollama.app/Contents/Resources/ollama",
        ]
        .into_iter()
        .find(|candidate| Path::new(candidate).is_file())
        .context("Install Ollama to use local answers, then start the local runtime.")?;
        let port = TcpListener::bind(ADDRESS).context(
            "Port 11435 is already in use. Stop that server before starting the private local model runtime.",
        )?;
        let log = private_log(&self.log)?;
        let mut command = Command::new(executable);
        command.arg("serve").env_clear();
        for key in ["PATH", "HOME", "TMPDIR", "TMP", "TEMP", "OLLAMA_MODELS"] {
            if let Some(value) = std::env::var_os(key) {
                command.env(key, value);
            }
        }
        command
            .env("OLLAMA_HOST", ADDRESS)
            .env("OLLAMA_NO_CLOUD", "1")
            .stdin(Stdio::null())
            .stdout(log.try_clone()?)
            .stderr(log)
            .process_group(0);
        drop(port);
        state.process = Some(
            command
                .spawn()
                .context("Starting the private Ollama runtime")?,
        );

        let deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < deadline {
            ensure!(
                state.running(),
                "The local model runtime stopped. Check local-model.log in Ragrep’s data directory."
            );
            if self
                .http
                .get(HEALTH_URL)
                .timeout(Duration::from_millis(250))
                .send()
                .is_ok_and(|response| response.status().is_success())
                && state.running()
            {
                return Ok(());
            }
            thread::sleep(Duration::from_millis(200));
        }
        state.stop_process();
        anyhow::bail!("The local model runtime did not become ready.")
    }
}

impl State {
    fn running(&mut self) -> bool {
        if let Some(process) = &mut self.process {
            if matches!(process.try_wait(), Ok(None)) {
                return true;
            }
            self.process = None;
        }
        false
    }

    fn status(&mut self) -> Value {
        json!({
            "running": self.running(),
            "baseUrl": format!("{BASE_URL}/v1"),
            "localOnly": true,
            "downloading": self.downloading,
            "error": self.error,
        })
    }

    fn stop_process(&mut self) {
        if let Some(mut process) = self.process.take()
            && matches!(process.try_wait(), Ok(None))
        {
            // Ollama can start model runners in this process group.
            unsafe { libc::kill(-(process.id() as libc::pid_t), libc::SIGTERM) };
            let deadline = Instant::now() + Duration::from_secs(1);
            while matches!(process.try_wait(), Ok(None)) {
                if Instant::now() >= deadline {
                    unsafe { libc::kill(-(process.id() as libc::pid_t), libc::SIGKILL) };
                    let _ = process.wait();
                    break;
                }
                thread::sleep(Duration::from_millis(20));
            }
        }
    }
}

impl Drop for State {
    fn drop(&mut self) {
        self.stop_process();
    }
}
