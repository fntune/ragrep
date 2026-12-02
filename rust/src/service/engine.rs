//! Managed engine workers. No worker address or administrator token leaves this module.
use super::{
    error::{Result, ServiceError},
    storage,
    types::EmbeddingSettings,
};
use crate::serve::search::search_work_permits;
use crate::source::process::CHROME_PROFILE_ENVIRONMENT;
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    fs::TryLockError,
    io::ErrorKind,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
};
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
    process::{Child, ChildStdin},
    sync::{Mutex, Semaphore},
};

const SEARCH_WORK_CAPACITY: usize = 8;
/// Request body limit of a managed worker. It holds the largest record that
/// the service accepts, so every record fits in one raw write.
pub(crate) const WORKER_BODY_BYTES: usize = 40 << 20;

#[derive(Clone)]
pub struct WorkerClient {
    pub(crate) address: String,
    pub(crate) token: String,
    pub(crate) profile: String,
    search_work: Arc<Semaphore>,
    scheduling: Arc<AtomicBool>,
}

impl WorkerClient {
    /// Workers start with source scheduling and publication paused.
    pub(crate) fn scheduling(&self) -> bool {
        self.scheduling.load(Ordering::Acquire)
    }
}
struct Worker {
    client: WorkerClient,
    process: Child,
    input: Option<ChildStdin>,
}

/// Fails when the worker binary reports another protocol, or none because it
/// predates the report.
pub async fn check_worker_protocol(binary: &Path) -> Result<()> {
    let probe = worker_command(binary)
        .args(["serve", "--worker-protocol"])
        .stdin(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .output();
    let output = tokio::time::timeout(PROTOCOL_PROBE_TIMEOUT, probe)
        .await
        .map_err(|_| {
            ServiceError::setup(format!(
                "The engine binary {} did not report its worker protocol within {} seconds",
                binary.display(),
                PROTOCOL_PROBE_TIMEOUT.as_secs()
            ))
        })?
        .map_err(|e| ServiceError::setup(format!("Cannot start engine: {e}")))?;
    let reported = serde_json::from_slice::<Value>(&output.stdout)
        .ok()
        .and_then(|value| value["workerProtocol"].as_u64());
    if !output.status.success() || reported != Some(crate::serve::WORKER_PROTOCOL) {
        return Err(protocol_mismatch(binary, reported));
    }
    Ok(())
}

const PROTOCOL_PROBE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);

/// Environment variables a worker inherits from the service.
const WORKER_ENVIRONMENT: [&str; 11] = [
    "PATH",
    "HOME",
    "TMPDIR",
    "TEMP",
    "TMP",
    "LANG",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "RAGREP_NODE_PATH",
    "HF_HOME",
    "HF_HUB_CACHE",
];

/// A worker process with only the permitted environment. The protocol probe
/// and the real launch use it, so a binary that starts for one starts for
/// the other. The process stops when its handle drops.
fn worker_command(binary: &Path) -> tokio::process::Command {
    let mut command = tokio::process::Command::new(binary);
    command
        .env_clear()
        .env("RAGREP_NO_DOTENV", "1")
        .kill_on_drop(true);
    for name in WORKER_ENVIRONMENT
        .into_iter()
        .chain(CHROME_PROFILE_ENVIRONMENT.iter().copied())
    {
        if let Some(value) = std::env::var_os(name) {
            command.env(name, value);
        }
    }
    command
}

fn protocol_mismatch(binary: &Path, reported: Option<u64>) -> ServiceError {
    ServiceError::setup(format!(
        "The engine binary {} uses worker protocol {}, and this service requires {}; use an engine binary from the same Ragrep release",
        binary.display(),
        reported.map_or("1".into(), |v| v.to_string()),
        crate::serve::WORKER_PROTOCOL
    ))
}

pub struct EngineFleet {
    root: PathBuf,
    binary: PathBuf,
    workers: Mutex<BTreeMap<String, Worker>>,
    http: reqwest::Client,
    permits: Arc<Semaphore>,
}

impl EngineFleet {
    pub fn new(root: PathBuf, binary: PathBuf) -> Result<Self> {
        Ok(Self {
            root,
            binary,
            workers: Mutex::new(BTreeMap::new()),
            // Workers listen on loopback; a proxy must never see their traffic.
            http: reqwest::Client::builder()
                .no_proxy()
                .timeout(std::time::Duration::from_secs(90))
                .build()
                .map_err(|_| ServiceError::internal("Cannot initialize engine client"))?,
            permits: Arc::new(Semaphore::new(4)),
        })
    }

    pub async fn ensure(
        &self,
        profile: &str,
        embedding: &EmbeddingSettings,
        service_url: &str,
        capability: &str,
        plugin_root: &Path,
    ) -> Result<WorkerClient> {
        let mut workers = self.workers.lock().await;
        if let Some(worker) = workers.get_mut(profile) {
            if let Some(status) = worker.process.try_wait()? {
                tracing::warn!(profile, %status, "Engine worker exited; restarting");
            } else {
                return Ok(worker.client.clone());
            }
            workers.remove(profile);
        }
        if embedding.provider == "fastembed" && !cfg!(feature = "local-embeddings") {
            return Err(ServiceError::setup("Local embeddings require a Ragrep build with --features local-embeddings, or a configured local embedding server"));
        }
        let dir = self.root.join("profiles").join(profile);
        storage::private_dir(&dir)?;
        let lock_path = dir.join("worker.lock");
        let mut cfg = crate::config::Config::default();
        cfg.data.raw_dir = dir.join("raw").to_string_lossy().into();
        cfg.data.index_dir = dir.join("index").to_string_lossy().into();
        cfg.indexes = vec![crate::config::IndexConfig {
            id: "personal".into(),
            connector: "document".into(),
            metadata_indexes: vec!["source_id".into(), "source_kind".into()],
        }];
        cfg.embedding.provider = embedding.provider.clone();
        cfg.embedding.model_name = embedding.model_name.clone();
        cfg.embedding.dim = embedding.dim;
        let http_embedding = matches!(embedding.provider.as_str(), "openai" | "voyage" | "gemini");
        cfg.embedding.base_url = if http_embedding {
            Some(format!("{service_url}/internal/embedding/{profile}"))
        } else {
            embedding.base_url.clone()
        };
        cfg.reranker.provider = "none".into();
        let cache = self.root.join("models");
        storage::private_dir(&cache)?;
        let config_path = dir.join("config.toml");
        // Settings permit a new model contract only for an empty profile.
        // Keep the previous config until its index is retired so a crash at
        // either step retries this transition without opening incompatible vectors.
        let retirement_lock = match std::fs::read_to_string(&config_path) {
            Ok(content) => {
                let previous: crate::config::Config = toml::from_str(&content).map_err(|_| {
                    ServiceError::internal("Invalid persisted engine configuration")
                })?;
                if (
                    &previous.embedding.provider,
                    &previous.embedding.model_name,
                    previous.embedding.dim,
                ) == (
                    &cfg.embedding.provider,
                    &cfg.embedding.model_name,
                    cfg.embedding.dim,
                ) {
                    None
                } else {
                    let lock = crate::serve::open_worker_lock(&lock_path)?;
                    match lock.try_lock() {
                        Ok(()) => {}
                        Err(TryLockError::WouldBlock) => {
                            return Err(ServiceError::new(
                                "busy",
                                "The previous engine worker is shutting down. Retry shortly",
                            ))
                        }
                        Err(TryLockError::Error(error)) => return Err(error.into()),
                    }
                    let retired = dir.join("retired");
                    storage::private_dir(&retired)?;
                    match std::fs::rename(
                        dir.join("index"),
                        retired.join(uuid::Uuid::new_v4().to_string()),
                    ) {
                        Ok(()) => {}
                        Err(error) if error.kind() == ErrorKind::NotFound => {}
                        Err(error) => return Err(error.into()),
                    }
                    Some(lock)
                }
            }
            Err(error) if error.kind() == ErrorKind::NotFound => None,
            Err(error) => return Err(error.into()),
        };
        let serialized = toml::to_string(&cfg)
            .map_err(|_| ServiceError::internal("Cannot serialize engine configuration"))?;
        storage::save_bytes(&config_path, serialized.as_bytes())?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&config_path, std::fs::Permissions::from_mode(0o600))?;
        }
        drop(retirement_lock);
        let token = uuid::Uuid::new_v4().to_string();
        let mut command = worker_command(&self.binary);
        command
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
            .arg(&config_path)
            .env(crate::serve::WORKER_LOCK_ENV, &lock_path)
            .env("RAGREP_AUTH_TOKEN", &token)
            .env("RAGREP_MAX_INFLIGHT", SEARCH_WORK_CAPACITY.to_string())
            .env("RAGREP_MAX_BODY_BYTES", WORKER_BODY_BYTES.to_string())
            .env("RAGREP_SOURCES_PAUSED", "1")
            .env(
                "RAGREP_CREDENTIAL_BROKER_URL",
                format!("{service_url}/internal/credentials"),
            )
            .env("RAGREP_CREDENTIAL_BROKER_TOKEN", capability)
            .env("RAGREP_PLUGIN_ROOT", plugin_root)
            .env(
                "FASTEMBED_CACHE_DIR",
                std::env::var_os("FASTEMBED_CACHE_DIR").unwrap_or_else(|| cache.clone().into()),
            )
            .env("RAGREP_MODEL_CACHE", &cache)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::inherit());
        if http_embedding {
            for name in ["VOYAGE_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY"] {
                command.env(name, capability);
            }
        }
        let mut process = command
            .spawn()
            .map_err(|e| ServiceError::setup(format!("Cannot start engine: {e}")))?;
        let stdout = process
            .stdout
            .take()
            .ok_or_else(|| ServiceError::internal("Missing engine readiness pipe"))?;
        let mut reader = BufReader::new(stdout);
        let mut line = String::new();
        let readiness = tokio::time::timeout(
            std::time::Duration::from_secs(120),
            reader.read_line(&mut line),
        )
        .await;
        match readiness {
            Ok(Ok(n)) if n > 0 => {}
            _ => {
                let _ = process.kill().await;
                return Err(ServiceError::setup(
                    "Engine did not become ready; check model setup and engine diagnostics",
                ));
            }
        }
        let ready: Value = match serde_json::from_str(&line) {
            Ok(ready) => ready,
            Err(_) => {
                let _ = process.kill().await;
                return Err(ServiceError::internal("Invalid engine readiness response"));
            }
        };
        let reported = ready["workerProtocol"].as_u64();
        if reported != Some(crate::serve::WORKER_PROTOCOL) {
            let _ = process.kill().await;
            return Err(protocol_mismatch(&self.binary, reported));
        }
        let address = ready["address"]
            .as_str()
            .filter(|s| s.starts_with("http://127.0.0.1:"))
            .ok_or_else(|| ServiceError::internal("Invalid engine listener"))?
            .to_string();
        // Keep stdout drained; only readiness belongs to the parent protocol.
        tokio::spawn(async move {
            let mut sink = tokio::io::sink();
            let _ = tokio::io::copy(&mut reader, &mut sink).await;
        });
        let client = WorkerClient {
            address,
            token,
            profile: profile.into(),
            search_work: Arc::new(Semaphore::new(SEARCH_WORK_CAPACITY)),
            scheduling: Arc::new(AtomicBool::new(false)),
        };
        let input = process.stdin.take();
        workers.insert(
            profile.into(),
            Worker {
                client: client.clone(),
                process,
                input,
            },
        );
        Ok(client)
    }

    pub async fn request(
        &self,
        client: &WorkerClient,
        method: reqwest::Method,
        path: &str,
        body: Option<Value>,
    ) -> Result<Value> {
        let mut request = self
            .http
            .request(method, format!("{}{}", client.address, path))
            .bearer_auth(&client.token);
        if let Some(body) = body {
            request = request.json(&body);
        }
        let response = request.send().await.map_err(|_| {
            ServiceError::internal(format!("{} engine is unavailable", client.profile))
        })?;
        let status = response.status();
        let value = response
            .json::<Value>()
            .await
            .map_err(|_| ServiceError::internal("Invalid engine response"))?;
        if !status.is_success() {
            let code = match status.as_u16() {
                400 => "invalidRequest",
                404 => "notFound",
                410 => "sessionExpired",
                429 => "busy",
                _ => "serviceUnavailable",
            };
            let message = value["error"]
                .as_str()
                .or_else(|| value["error"]["message"].as_str())
                .unwrap_or("Engine request failed");
            return Err(ServiceError::new(code, message));
        }
        Ok(value)
    }

    pub async fn search(
        &self,
        client: &WorkerClient,
        body: Value,
        cancel: Arc<AtomicBool>,
    ) -> Result<Value> {
        let work = search_work_permits(&serde_json::from_value(body.clone())?);
        let permits = self.permits.clone();
        let http = self.http.clone();
        let client = client.clone();
        // Detached work retains its permit even if its parent is cancelled.
        // Queued work observes cancellation before starting an engine exchange.
        tokio::spawn(async move {
            // Queue work here before it reaches the engine's fail-fast admission.
            let _work = client
                .search_work
                .clone()
                .acquire_many_owned(work)
                .await
                .map_err(|_| ServiceError::internal("Engine search scheduler stopped"))?;
            let _permit = permits
                .acquire_owned()
                .await
                .map_err(|_| ServiceError::internal("Search scheduler stopped"))?;
            if cancel.load(Ordering::Acquire) {
                return Err(ServiceError::new("cancelled", "Operation cancelled"));
            }
            let response = http
                .post(format!("{}/search", client.address))
                .bearer_auth(client.token)
                .json(&body)
                .send()
                .await
                .map_err(|_| ServiceError::internal("Engine search failed"))?;
            let status = response.status();
            let value: Value = response
                .json()
                .await
                .map_err(|_| ServiceError::internal("Invalid engine response"))?;
            if !status.is_success() {
                return Err(ServiceError::new(
                    if status.as_u16() == 429 {
                        "busy"
                    } else {
                        "serviceUnavailable"
                    },
                    "Engine search failed",
                ));
            }
            Ok(value)
        })
        .await
        .map_err(|_| ServiceError::internal("Search task stopped"))?
    }

    pub async fn pause(&self, client: &WorkerClient, paused: bool) -> Result<()> {
        self.request(
            client,
            reqwest::Method::POST,
            "/knowledge/sources/pause",
            Some(json!({"paused":paused})),
        )
        .await?;
        client.scheduling.store(!paused, Ordering::Release);
        Ok(())
    }

    pub async fn stop(&self, profile: &str) {
        let Some(mut worker) = self.workers.lock().await.remove(profile) else {
            return;
        };
        if let Some(mut input) = worker.input.take() {
            let _ = input.shutdown().await;
        }
        if tokio::time::timeout(std::time::Duration::from_secs(8), worker.process.wait())
            .await
            .is_err()
        {
            let _ = worker.process.kill().await;
        }
    }

    pub async fn shutdown(&self) {
        self.stop("cloud").await;
        self.stop("local").await;
    }
}
