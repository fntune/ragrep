//! Portable application service. Clients share this owner of policy, Search/Ask,
//! evidence, learning, and durable changes; engine workers remain private.
mod catalog;
mod engine;
pub mod error;
mod gateway;
pub mod http;
pub mod mcp;
mod native_counts;
mod operations;
mod platform;
mod rig_embeddings;
mod rig_model;
mod sources;
mod storage;
pub mod types;

use catalog::{Catalog, RecordPolicy};
pub use engine::check_worker_protocol;
use engine::{EngineFleet, WorkerClient};
pub use error::{Result, ServiceError};
use fs2::FileExt;
use gateway::ModelGateway;
use platform::Platform;
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, HashMap},
    fs::{File, OpenOptions},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
};
use tokio::sync::{Mutex, RwLock};
pub use types::*;

pub(crate) struct Session {
    pub page: ResultPage,
    pub evidence: Vec<Evidence>,
    pub touched: u64,
    pub revision: u64,
}
pub(crate) struct Conversation {
    pub turns: Vec<Value>,
    pub policy: RecordPolicy,
    pub touched: u64,
    pub revision: u64,
}

pub struct KnowledgeRuntime {
    pub(crate) root: PathBuf,
    pub(crate) token: String,
    pub(crate) catalog: Arc<Catalog>,
    pub(crate) fleet: EngineFleet,
    pub(crate) gateway: ModelGateway,
    pub(crate) platform: Platform,
    pub(crate) plugin_root: PathBuf,
    pub(crate) address: RwLock<String>,
    pub(crate) mutation: Mutex<()>,
    pub(crate) initialized: Mutex<BTreeMap<String, String>>,
    pub(crate) sessions: Mutex<HashMap<String, Session>>,
    pub(crate) conversations: Mutex<HashMap<String, Conversation>>,
    pub(crate) operations: Mutex<HashMap<String, Arc<AtomicBool>>>,
    pub(crate) sync_errors: Mutex<HashMap<String, String>>,
    native_source_counts: Arc<Mutex<native_counts::NativeSourceCounts>>,
    pub(crate) stopped: AtomicBool,
    _lock: File,
}

impl KnowledgeRuntime {
    pub fn open(
        root: PathBuf,
        binary: PathBuf,
        plugin_root: PathBuf,
        token: Option<String>,
    ) -> Result<Arc<Self>> {
        storage::private_dir(&root)?;
        let mut options = OpenOptions::new();
        options.read(true).write(true).create(true).truncate(false);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let lock = options.open(root.join("service.lock"))?;
        lock.try_lock_exclusive().map_err(|_| {
            ServiceError::new(
                "conflict",
                "Another knowledge service owns this data directory",
            )
        })?;
        let token_path = root.join("service-token.json");
        let token = match token {
            Some(token) if !token.trim().is_empty() => token,
            _ if token_path.exists() => {
                serde_json::from_slice::<String>(&std::fs::read(&token_path)?)?
            }
            _ => uuid::Uuid::new_v4().to_string() + &uuid::Uuid::new_v4().to_string(),
        };
        storage::save(&token_path, &token)?;
        let catalog = Arc::new(Catalog::open(root.join("catalog.json"))?);
        let data = catalog.read();
        let new_bindings = gateway::key_uses(&data.settings)
            .into_iter()
            .filter(|(reference, origin)| {
                !data.credential_origins.contains_key(reference)
                    && gateway::can_bind_key_origin(reference, origin)
            })
            .collect::<Vec<_>>();
        if !new_bindings.is_empty() {
            catalog.transact(|data| {
                for (reference, origin) in new_bindings {
                    data.credential_origins.entry(reference).or_insert(origin);
                }
                Ok(())
            })?;
        }
        let platform = Platform::from_env();
        let gateway = ModelGateway::new(catalog.clone(), platform.clone())?;
        Ok(Arc::new(Self {
            root: root.clone(),
            token,
            catalog,
            fleet: EngineFleet::new(root, binary)?,
            gateway,
            platform,
            plugin_root,
            address: RwLock::new(String::new()),
            mutation: Mutex::new(()),
            initialized: Mutex::new(BTreeMap::new()),
            sessions: Mutex::new(HashMap::new()),
            conversations: Mutex::new(HashMap::new()),
            operations: Mutex::new(HashMap::new()),
            sync_errors: Mutex::new(HashMap::new()),
            native_source_counts: Arc::default(),
            stopped: AtomicBool::new(false),
            _lock: lock,
        }))
    }

    pub async fn set_address(&self, address: String) -> Result<()> {
        *self.address.write().await = address.clone();
        storage::save(
            &self.root.join("connection.json"),
            &json!({"address":address,"token":self.token,"protocolVersion":1}),
        )
    }

    pub(crate) async fn set_managed_local(&self, alive: Arc<AtomicBool>) {
        self.gateway.set_managed_local(alive).await;
    }

    pub fn settings(&self) -> Settings {
        self.catalog.settings().settings
    }

    pub fn settings_document(&self) -> SettingsDocument {
        self.catalog.settings()
    }

    pub async fn update_settings(
        &self,
        settings: Settings,
        expected_revision: Option<u64>,
    ) -> Result<SettingsDocument> {
        gateway::validate_settings(&settings)?;
        let _mutation = self.mutation.lock().await;
        let previous = self.catalog.read();
        if let Some(expected) = expected_revision {
            if expected != previous.settings_revision {
                return Err(ServiceError::new(
                    "conflict",
                    format!("Settings changed since revision {expected}; read them again"),
                ));
            }
        }
        if previous.settings.cloud_embedding.is_some()
            && settings.cloud_embedding.is_none()
            && previous
                .source_deletions
                .values()
                .any(|profiles| profiles.contains("cloud"))
            && self.publication_pending("cloud")?
        {
            return Err(ServiceError::cloud_deletion_pending());
        }
        let key_origins = gateway::bind_key_origins(&previous.credential_origins, &settings)?;
        let local_changed = previous.settings.local_embedding != settings.local_embedding;
        let cloud_changed = previous.settings.cloud_embedding != settings.cloud_embedding;
        let identity = |embedding: &EmbeddingSettings| {
            (
                embedding.provider.clone(),
                embedding.model_name.clone(),
                embedding.dim,
            )
        };
        let local_identity_changed =
            identity(&previous.settings.local_embedding) != identity(&settings.local_embedding);
        let cloud_identity_changed = previous.settings.cloud_embedding.as_ref().map(identity)
            != settings.cloud_embedding.as_ref().map(identity);
        // Changing embedding identities without a generation migration would
        // make old vectors unreadable. Require explicit empty-profile setup;
        // source moves are supported by configure_source's journaled migration.
        if (local_identity_changed
            && (previous
                .sources
                .values()
                .any(|s| s.profile == "local" || self.catalog.has_local_records(&s.id))
                || previous
                    .migrations
                    .values()
                    .any(|m| m.from == "local" || m.to == "local")))
            || (cloud_identity_changed
                && (previous.sources.values().any(|s| s.profile == "cloud")
                    || previous
                        .migrations
                        .values()
                        .any(|m| m.from == "cloud" || m.to == "cloud")))
        {
            return Err(ServiceError::new(
                "conflict",
                "Move or remove sources from a profile before changing its embedding model",
            ));
        }
        self.gateway.revoke("cloud").await;
        let revision = self.catalog.transact(|data| {
            data.settings = settings.clone();
            data.credential_origins = key_origins;
            data.revision += 1;
            data.settings_revision += 1;
            Ok(data.settings_revision)
        })?;
        self.invalidate().await;
        if cloud_changed {
            let mut initialized = self.initialized.lock().await;
            self.fleet.stop("cloud").await;
            initialized.remove("cloud");
            self.gateway.renew("cloud").await;
        }
        if local_changed {
            let mut initialized = self.initialized.lock().await;
            self.fleet.stop("local").await;
            initialized.remove("local");
            self.gateway.renew("local").await;
        }
        self.gateway.enable("cloud").await;
        Ok(SettingsDocument { settings, revision })
    }

    pub(crate) async fn engine(&self, profile: &str) -> Result<WorkerClient> {
        let mut initialized = self.initialized.lock().await;
        let data = self.catalog.read();
        let embedding = match profile {
            "local" => data.settings.local_embedding.clone(),
            "cloud" => data.settings.cloud_embedding.clone().ok_or_else(|| {
                ServiceError::setup("Configure cloud embeddings before using a cloud source")
            })?,
            _ => return Err(ServiceError::invalid("Unknown engine profile")),
        };
        let capability = self.gateway.lease(profile).await;
        let address = self.address.read().await.clone();
        if address.is_empty() {
            return Err(ServiceError::internal(
                "Knowledge service has not bound its listener",
            ));
        }
        let worker = self
            .fleet
            .ensure(
                profile,
                &embedding,
                &address,
                &capability,
                &self.plugin_root,
            )
            .await?;
        if initialized.get(profile) != Some(&worker.token) {
            for source in data
                .sources
                .values()
                .filter(|s| s.profile == profile && !native_source(&s.plugin_id))
            {
                // A missing or invalid plugin package, or a configuration the
                // plugin rejects, fails only its own source. The worker still
                // serves the other sources and can remove this one.
                match self.install_source(&worker, source).await {
                    Err(error)
                        if matches!(error.code.as_str(), "setupRequired" | "invalidRequest") =>
                    {
                        self.sync_errors
                            .lock()
                            .await
                            .insert(source.id.clone(), error.message);
                    }
                    result => result?,
                }
            }
            // Restart recovery keeps a cloud profile fenced until its durable
            // migration has been reconciled by the maintenance task.
            let migrating = data
                .migrations
                .values()
                .any(|m| m.from == profile || m.to == profile);
            let fenced = profile == "cloud" && data.cloud_fenced;
            // Loopback embedding requests remain available while a cloud fence
            // drains old placements. Source scheduling stays paused below.
            if profile == "local" {
                self.gateway.enable(profile).await;
            }
            if !migrating && !fenced {
                self.gateway.enable(profile).await;
                self.fleet.pause(&worker, false).await?;
            }
            initialized.insert(profile.into(), worker.token.clone());
        }
        Ok(worker)
    }

    pub(crate) async fn install_source(
        &self,
        worker: &WorkerClient,
        source: &SourceConfiguration,
    ) -> Result<()> {
        let plugin_path = self.plugin_path(&source.plugin_id)?;
        self.fleet.request(worker,reqwest::Method::PUT,&format!("/knowledge/sources/{}/configuration",source.id),Some(json!({"pluginPath":plugin_path,"indexId":"personal","enabled":source.enabled,"config":source.config,"credentialRef":source.credential_ref,"syncIntervalMs":source.sync_interval_ms}))).await?;
        self.sync_errors.lock().await.remove(&source.id);
        Ok(())
    }

    pub(crate) fn plugin_path(&self, id: &str) -> Result<PathBuf> {
        crate::ingest::plugin::validate_index_id(id)
            .map_err(|_| ServiceError::invalid("Invalid plugin ID"))?;
        let root = self
            .plugin_root
            .canonicalize()
            .map_err(|_| ServiceError::setup("Source plugin directory is unavailable"))?;
        let path = root
            .join(id)
            .canonicalize()
            .map_err(|_| ServiceError::setup(format!("Source plugin {id} is not installed")))?;
        if !path.starts_with(&root) {
            return Err(ServiceError::invalid(
                "Plugin must be inside the configured plugin directory",
            ));
        }
        Ok(path)
    }

    pub(crate) async fn invalidate(&self) {
        self.sessions.lock().await.clear();
        self.conversations.lock().await.clear();
        for cancel in self.operations.lock().await.values() {
            cancel.store(true, Ordering::Release);
        }
    }

    pub async fn cancel(&self, id: &str) -> Result<()> {
        if let Some(cancel) = self.operations.lock().await.get(id) {
            cancel.store(true, Ordering::Release);
            return Ok(());
        }
        Err(ServiceError::new(
            "notFound",
            "Operation is no longer active",
        ))
    }

    pub async fn shutdown(&self) {
        self.stopped.store(true, Ordering::Release);
        self.invalidate().await;
        self.gateway.revoke("cloud").await;
        self.fleet.shutdown().await;
        let _ = std::fs::remove_file(self.root.join("connection.json"));
    }

    pub fn start_maintenance(self: &Arc<Self>) -> tokio::task::JoinHandle<()> {
        let runtime = self.clone();
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(std::time::Duration::from_secs(30));
            interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            loop {
                interval.tick().await;
                if runtime.stopped.load(Ordering::Acquire) {
                    break;
                }
                if let Err(error) = runtime.maintenance().await {
                    tracing::warn!(code=%error.code,"Knowledge service maintenance needs attention");
                }
            }
        })
    }

    async fn maintenance(&self) -> Result<()> {
        let _mutation = self.mutation.lock().await;
        self.retry_spotlight_removals().await;
        // Retirement cancels a move that has not reached cutover, so the
        // retired records never reach a new profile.
        self.retire_sources().await;
        self.resume_migrations().await?;
        // A crash can land after a policy ceiling was tightened but before its
        // old placement was removed. Recover that durable fence before source
        // workers or native feeds can schedule more provider work.
        if self.catalog.read().cloud_fenced {
            self.resume_cloud().await?;
        }
        self.resume_paused_workers().await?;
        self.resume_source_deletion_publication().await?;
        if let Err(error) = self.recover_writes(None).await {
            tracing::warn!(code=%error.code,"Unfinished record write will retry");
        }
        for source in self
            .catalog
            .read()
            .sources
            .values()
            .filter(|s| s.enabled && !native_source(&s.plugin_id))
        {
            if let Err(error) = self.engine(&source.profile).await {
                self.sync_errors
                    .lock()
                    .await
                    .insert(source.id.clone(), error.message);
            }
        }
        self.publish_spotlight().await
    }
}

// Keep the stored identifiers so maintenance can remove retired sources.
// Their records are in the service-owned raw store.
pub(crate) const RETIRED_SOURCE_KINDS: [&str; 2] = ["uptodo", "screenshots"];

pub(crate) fn native_source(plugin: &str) -> bool {
    plugin == "records" || RETIRED_SOURCE_KINDS.contains(&plugin)
}
pub(crate) fn canonical_id(record: &RecordRef) -> String {
    format!("{}:{}", record.source_id, record.external_id)
}
pub(crate) fn default_plugin_root() -> PathBuf {
    if let Ok(executable) = std::env::current_exe() {
        if let Some(directory) = executable.parent() {
            for path in [
                directory.join("plugins"),
                directory.join("../share/ragrep/plugins"),
            ] {
                if path.is_dir() {
                    return path;
                }
            }
        }
    }
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join("plugins")
}
