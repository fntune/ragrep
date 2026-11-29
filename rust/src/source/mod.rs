mod credentials;
pub mod process;
mod snapshot;
mod store;

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, TryLockError};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::{watch, Notify};

use crate::ingest::{plugin, records};
use crate::serve::AppState;
use store::{Apply, Source, Store};

#[derive(Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Configure {
    pub plugin_path: PathBuf,
    pub index_id: String,
    pub enabled: bool,
    #[serde(default = "empty_object")]
    pub config: Value,
    #[serde(default = "default_interval")]
    pub sync_interval_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub credential_ref: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ConfigurePatch {
    pub plugin_path: Option<PathBuf>,
    pub index_id: Option<String>,
    pub enabled: Option<bool>,
    pub config: Option<Value>,
    pub sync_interval_ms: Option<u64>,
    pub credential_ref: Option<String>,
}

fn empty_object() -> Value {
    json!({})
}
fn default_interval() -> u64 {
    15 * 60 * 1000
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SourceStatus {
    pub id: String,
    pub plugin_id: String,
    pub index_id: String,
    pub enabled: bool,
    pub state: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_sync_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    pub records: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub configuration: Option<PublicConfiguration>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub progress: Option<crate::ingest::pipeline::Progress>,
    #[serde(default)]
    pub paused: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retry_at: Option<String>,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PublicConfiguration {
    pub plugin_id: String,
    pub config: Value,
    pub sync_interval_ms: u64,
}

fn public_configuration(manifest: &process::Manifest, settings: &Configure) -> PublicConfiguration {
    let mut config = serde_json::Map::new();
    if let Some(properties) = manifest
        .config_schema
        .get("properties")
        .and_then(Value::as_object)
    {
        for (key, schema) in properties {
            let name = key.to_ascii_lowercase();
            let private = ["secret", "token", "password", "key"]
                .iter()
                .any(|part| name.contains(part))
                || schema.get("writeOnly") == Some(&Value::Bool(true))
                || schema.get("format").and_then(Value::as_str) == Some("password");
            let public_type = schema
                .get("type")
                .and_then(Value::as_str)
                .is_some_and(|kind| matches!(kind, "number" | "integer" | "boolean"));
            if !private && public_type {
                if let Some(value) = settings.config.get(key) {
                    config.insert(key.clone(), value.clone());
                }
            }
        }
    }
    PublicConfiguration {
        plugin_id: manifest.id.clone(),
        config: Value::Object(config),
        sync_interval_ms: settings.sync_interval_ms,
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Page {
    records: Vec<Value>,
    #[serde(default)]
    deleted_ids: Vec<String>,
    checkpoint: Value,
    complete: bool,
    #[serde(default)]
    discovered_ids: Option<Vec<String>>,
    #[serde(default)]
    progress: Option<PageProgress>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct PageProgress {
    completed: usize,
    total: usize,
}

pub struct Host {
    store: Mutex<Store>,
    status_snapshot: Mutex<Vec<SourceStatus>>,
    running: Mutex<HashMap<String, watch::Sender<bool>>>,
    queued: Mutex<BTreeSet<String>>,
    paused: AtomicBool,
    notify: Notify,
    snapshots: Mutex<BTreeMap<String, snapshot::Snapshot>>,
}

fn source_statuses(store: &Store) -> Vec<SourceStatus> {
    store
        .sources
        .values()
        .map(|source| {
            let mut status = source.status.clone();
            status.retry_at = (source.failures > 0)
                .then(|| {
                    time::OffsetDateTime::from_unix_timestamp_nanos(
                        i128::from(source.retry_at_ms) * 1_000_000,
                    )
                    .ok()
                    .and_then(|date| {
                        date.format(&time::format_description::well_known::Rfc3339)
                            .ok()
                    })
                })
                .flatten();
            status
        })
        .collect()
}

impl Host {
    pub fn load(raw_dir: &std::path::Path) -> Result<Self> {
        let path = raw_dir
            .parent()
            .unwrap_or(raw_dir)
            .join("sources")
            .join("state.json");
        let mut store = Store::load(path)?;
        for source in store.sources.values_mut() {
            if source.status.state == "fetching" {
                source.status.state = "idle".into();
            }
        }
        Ok(Self {
            status_snapshot: Mutex::new(source_statuses(&store)),
            store: Mutex::new(store),
            running: Mutex::new(HashMap::new()),
            queued: Mutex::new(BTreeSet::new()),
            paused: AtomicBool::new(std::env::var("RAGREP_SOURCES_PAUSED").as_deref() == Ok("1")),
            notify: Notify::new(),
            snapshots: Mutex::new(BTreeMap::new()),
        })
    }

    pub fn list(&self) -> Result<Vec<SourceStatus>> {
        self.read_statuses(None)
    }

    pub fn get(&self, id: &str) -> Result<SourceStatus> {
        self.read_statuses(Some(id))?
            .into_iter()
            .find(|s| s.id == id)
            .context("source not found")
    }

    fn read_statuses(&self, required_id: Option<&str>) -> Result<Vec<SourceStatus>> {
        let store = match self.store.try_lock() {
            Ok(store) => store,
            Err(TryLockError::WouldBlock) => {
                // The journal lock can be held while synchronizing large staged records.
                // Existing sources can report their last published progress during that write.
                let cached = self
                    .status_snapshot
                    .lock()
                    .map_err(|_| anyhow::anyhow!("source status lock poisoned"))?;
                if required_id.is_none_or(|id| cached.iter().any(|source| source.id == id)) {
                    return Ok(self.with_pause(cached.clone()));
                }
                drop(cached);
                self.store
                    .lock()
                    .map_err(|_| anyhow::anyhow!("source store lock poisoned"))?
            }
            Err(TryLockError::Poisoned(_)) => bail!("source store lock poisoned"),
        };
        let statuses = source_statuses(&store);
        self.publish_statuses(statuses.clone())?;
        Ok(self.with_pause(statuses))
    }

    fn publish_statuses(&self, statuses: Vec<SourceStatus>) -> Result<()> {
        *self
            .status_snapshot
            .lock()
            .map_err(|_| anyhow::anyhow!("source status lock poisoned"))? = statuses;
        Ok(())
    }

    fn with_pause(&self, mut statuses: Vec<SourceStatus>) -> Vec<SourceStatus> {
        let paused = self.paused();
        for status in &mut statuses {
            status.paused = paused;
        }
        statuses
    }

    fn save_store(&self, store: &Store) -> Result<()> {
        store.save()?;
        self.publish_statuses(source_statuses(store))
    }

    pub fn configure(
        &self,
        state: &AppState,
        id: &str,
        mut settings: Configure,
    ) -> Result<SourceStatus> {
        plugin::validate_index_id(id)?;
        let target = state.engine.registry().target(&settings.index_id)?;
        if target.kind() != "document" {
            bail!("source index must use the document connector")
        }
        if !(1000..=7 * 24 * 60 * 60 * 1000).contains(&settings.sync_interval_ms) {
            bail!("syncIntervalMs must be between 1000 and 604800000")
        }
        if settings
            .credential_ref
            .as_deref()
            .is_some_and(|value| value.is_empty() || value.len() > 512)
        {
            bail!("invalid credentialRef");
        }
        if !settings.config.is_object() {
            bail!("source config must be an object")
        }
        settings.plugin_path = settings
            .plugin_path
            .canonicalize()
            .context("source plugin path not found")?;
        let (manifest, _) = process::load_manifest(&settings.plugin_path)?;
        process::validate_config(&manifest.config_schema, &settings.config)?;
        self.cancel(id);
        let mut store = self
            .store
            .lock()
            .map_err(|_| anyhow::anyhow!("source store lock poisoned"))?;
        if let Some(existing) = store.sources.get(id) {
            if existing.settings.index_id != settings.index_id {
                bail!("remove the source before changing its index")
            }
        }
        let old = store.sources.get(id);
        let same = old.is_some_and(|s| {
            s.settings.plugin_path == settings.plugin_path
                && s.settings.config == settings.config
                && s.plugin_version == manifest.version
                && s.status.plugin_id == manifest.id
        });
        let supported = manifest.capabilities.iter().any(|c| c == "sync");
        let status = SourceStatus {
            id: id.into(),
            plugin_id: manifest.id.clone(),
            index_id: settings.index_id.clone(),
            enabled: settings.enabled,
            state: if supported { "idle" } else { "unsupported" }.into(),
            last_sync_at: old.and_then(|s| s.status.last_sync_at.clone()),
            error: None,
            records: old.map_or(0, |s| s.status.records),
            configuration: Some(public_configuration(&manifest, &settings)),
            progress: old.filter(|_| same).and_then(|s| s.status.progress.clone()),
            paused: self.paused(),
            retry_at: None,
        };
        let source = Source {
            status: status.clone(),
            settings,
            plugin_version: manifest.version,
            checkpoint: old
                .filter(|_| same)
                .map_or(Value::Null, |s| s.checkpoint.clone()),
            staged: old
                .filter(|_| same)
                .map_or_else(BTreeMap::new, |s| s.staged.clone()),
            deleted: old
                .filter(|_| same)
                .map_or_else(Vec::new, |s| s.deleted.clone()),
            pending_publication: old.is_some_and(|s| s.pending_publication),
            applying: old.and_then(|s| s.applying.clone()),
            retry_at_ms: 0,
            failures: 0,
            remove_after_publish: false,
            revision: old.map_or(1, |s| s.revision + 1),
        };
        store.sources.insert(id.into(), source);
        self.save_store(&store)?;
        self.notify.notify_one();
        Ok(status)
    }

    pub fn configure_patch(
        &self,
        state: &AppState,
        id: &str,
        patch: ConfigurePatch,
    ) -> Result<SourceStatus> {
        let previous = self
            .store
            .lock()
            .map_err(|_| anyhow::anyhow!("source store lock poisoned"))?
            .sources
            .get(id)
            .map(|source| source.settings.clone());
        let mut settings = match previous {
            Some(settings) => settings,
            None => Configure {
                plugin_path: patch
                    .plugin_path
                    .clone()
                    .context("pluginPath is required for a new source")?,
                index_id: patch
                    .index_id
                    .clone()
                    .context("indexId is required for a new source")?,
                enabled: patch
                    .enabled
                    .context("enabled is required for a new source")?,
                config: empty_object(),
                sync_interval_ms: default_interval(),
                credential_ref: None,
            },
        };
        if let Some(path) = patch.plugin_path {
            settings.plugin_path = path;
        }
        if let Some(index) = patch.index_id {
            settings.index_id = index;
        }
        if let Some(enabled) = patch.enabled {
            settings.enabled = enabled;
        }
        if let Some(reference) = patch.credential_ref {
            settings.credential_ref = (!reference.is_empty()).then_some(reference);
        }
        if let Some(interval) = patch.sync_interval_ms {
            settings.sync_interval_ms = interval;
        }
        if let Some(config) = patch.config {
            let fields = config
                .as_object()
                .context("source config must be an object")?;
            let target = settings
                .config
                .as_object_mut()
                .context("stored source config must be an object")?;
            target.extend(
                fields
                    .iter()
                    .map(|(key, value)| (key.clone(), value.clone())),
            );
        }
        self.configure(state, id, settings)
    }

    pub fn request_sync(&self, id: &str) -> Result<SourceStatus> {
        let mut store = self
            .store
            .lock()
            .map_err(|_| anyhow::anyhow!("source store lock poisoned"))?;
        let source = store.sources.get_mut(id).context("source not found")?;
        if !source.status.enabled {
            bail!("source is disabled")
        }
        if source.status.state == "unsupported" {
            bail!("source plugin does not support sync")
        }
        if source.status.state == "failed" {
            source.status.state = "idle".into();
            source.status.error = None;
        }
        source.retry_at_ms = 0;
        let status = source.status.clone();
        self.save_store(&store)?;
        self.queued
            .lock()
            .map_err(|_| anyhow::anyhow!("source queue lock poisoned"))?
            .insert(id.into());
        self.notify.notify_one();
        Ok(status)
    }

    pub fn set_paused(&self, paused: bool) {
        self.paused.store(paused, Ordering::SeqCst);
        if paused {
            if let Ok(running) = self.running.lock() {
                for cancel in running.values() {
                    let _ = cancel.send(true);
                }
            }
        }
        self.notify.notify_one();
    }

    pub fn paused(&self) -> bool {
        self.paused.load(Ordering::SeqCst)
    }

    fn cancel(&self, id: &str) {
        if let Ok(running) = self.running.lock() {
            if let Some(cancel) = running.get(id) {
                let _ = cancel.send(true);
            }
        }
    }

    pub fn remove(&self, state: &AppState, id: &str) -> Result<SourceStatus> {
        self.cancel(id);
        let mut store = self
            .store
            .lock()
            .map_err(|_| anyhow::anyhow!("source store lock poisoned"))?;
        let source = store.sources.get_mut(id).context("source not found")?;
        source.settings.enabled = false;
        source.status.enabled = false;
        source.revision += 1;
        let owned = owned_records(state, &source.status.index_id, id)?;
        source.applying = Some(Apply {
            records: Vec::new(),
            deleted_ids: owned.keys().cloned().collect(),
            checkpoint: Value::Null,
            record_count: 0,
        });
        source.remove_after_publish = true;
        source.staged.clear();
        source.deleted.clear();
        self.save_store(&store)?;
        self.apply_locked(state, &mut store, id)?;
        let status = store.sources[id].status.clone();
        self.notify.notify_one();
        Ok(status)
    }

    fn apply_locked(&self, state: &AppState, store: &mut Store, id: &str) -> Result<()> {
        let source = store.sources.get_mut(id).context("source not found")?;
        let Some(apply) = source.applying.clone() else {
            return Ok(());
        };
        let target = state.engine.registry().target(&source.status.index_id)?;
        records::apply(
            &state.engine.config().raw_dir(),
            &target,
            apply.records,
            apply.deleted_ids,
        )?;
        source.checkpoint = apply.checkpoint;
        source.status.records = apply.record_count;
        source.status.state = "indexing".into();
        source.status.last_sync_at = Some(now_iso());
        source.status.error = None;
        source.pending_publication = true;
        source.applying = None;
        source.staged.clear();
        source.deleted.clear();
        source.failures = 0;
        source.retry_at_ms = now_ms() + source.settings.sync_interval_ms;
        let index = source.status.index_id.clone();
        self.save_store(store)?;
        state.enqueue_publish(&index);
        Ok(())
    }

    fn refresh(&self, state: &AppState) -> Result<()> {
        let mut store = self
            .store
            .lock()
            .map_err(|_| anyhow::anyhow!("source store lock poisoned"))?;
        let ids: Vec<String> = store.sources.keys().cloned().collect();
        let mut changed = false;
        for id in ids {
            if store.sources[&id].applying.is_some() {
                self.apply_locked(state, &mut store, &id)?;
            }
            let source = store.sources.get_mut(&id).unwrap();
            if source.pending_publication
                && records::publication_token(
                    &state.engine.config().raw_dir(),
                    &source.status.index_id,
                )?
                .is_none()
                && !state
                    .publish_pending_by_index()
                    .iter()
                    .any(|(index, pending)| index == &source.status.index_id && *pending)
            {
                source.pending_publication = false;
                source.status.state = "ready".into();
                source.status.error = None;
                if source.remove_after_publish {
                    store.sources.remove(&id);
                }
                changed = true;
            } else if source.pending_publication {
                if let Some(error) = state.publication_error(&source.status.index_id) {
                    if source.status.state != "failed"
                        || source.status.error.as_deref() != Some(error)
                    {
                        source.status.state = "failed".into();
                        source.status.error = Some(error.into());
                        changed = true;
                    }
                } else if source.status.error.as_deref()
                    == Some("Index publication failed; retrying")
                {
                    source.status.state = "indexing".into();
                    source.status.error = None;
                    changed = true;
                }
            }
        }
        if changed {
            self.save_store(&store)?;
        }
        Ok(())
    }

    pub async fn run(state: Arc<AppState>) {
        let mut tick = tokio::time::interval(Duration::from_secs(1));
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            tokio::select! { _ = tick.tick() => {}, _ = state.sources.notify.notified() => {} }
            let s = Arc::clone(&state);
            if let Err(error) = tokio::task::spawn_blocking(move || s.sources.refresh(&s))
                .await
                .unwrap_or_else(|e| Err(e.into()))
            {
                tracing::warn!("source publication recovery failed: {error:#}");
            }
            if state.sources.paused() {
                continue;
            }
            let candidates = {
                let Ok(store) = state.sources.store.lock() else {
                    continue;
                };
                let Ok(queued) = state.sources.queued.lock() else {
                    continue;
                };
                store
                    .sources
                    .values()
                    .filter(|s| {
                        s.status.enabled
                            && s.status.state != "unsupported"
                            && !s.pending_publication
                            && (s.retry_at_ms <= now_ms() || queued.contains(&s.status.id))
                    })
                    .map(|s| (s.status.id.clone(), s.revision))
                    .collect::<Vec<_>>()
            };
            for (id, revision) in candidates {
                let (cancel, cancelled) = watch::channel(false);
                {
                    let Ok(mut running) = state.sources.running.lock() else {
                        continue;
                    };
                    if running.len() >= 2 || running.contains_key(&id) {
                        continue;
                    }
                    running.insert(id.clone(), cancel);
                }
                if let Ok(mut queued) = state.sources.queued.lock() {
                    queued.remove(&id);
                }
                let state = Arc::clone(&state);
                tokio::spawn(async move {
                    let result = Self::sync(Arc::clone(&state), &id, revision, cancelled).await;
                    if let Ok(mut store) = state.sources.store.lock() {
                        if let Some(source) = store
                            .sources
                            .get_mut(&id)
                            .filter(|s| s.revision == revision)
                        {
                            if let Err(error) = result {
                                source.status.state =
                                    if error.to_string().starts_with("unsupported:") {
                                        "unsupported"
                                    } else {
                                        "failed"
                                    }
                                    .into();
                                source.status.error = Some(error.to_string());
                                source.failures = source.failures.saturating_add(1);
                                source.retry_at_ms =
                                    now_ms() + (1000_u64 << source.failures.min(8)).min(300_000);
                            } else if source.status.state == "fetching" {
                                source.status.state = "idle".into();
                            }
                            if let Err(error) = state.sources.save_store(&store) {
                                tracing::error!("saving source status failed: {error:#}");
                            }
                        }
                    }
                    if let Ok(mut running) = state.sources.running.lock() {
                        running.remove(&id);
                    }
                    state.sources.notify.notify_one();
                });
            }
        }
    }

    async fn sync(
        state: Arc<AppState>,
        id: &str,
        revision: u64,
        mut cancelled: watch::Receiver<bool>,
    ) -> Result<()> {
        let mut source = {
            let mut store = state
                .sources
                .store
                .lock()
                .map_err(|_| anyhow::anyhow!("source store lock poisoned"))?;
            let source = store.sources.get_mut(id).context("source not found")?;
            if source.revision != revision {
                return Ok(());
            }
            if source.checkpoint.is_null() {
                source.status.progress = Some(crate::ingest::pipeline::Progress::new(
                    "fetching",
                    Some(0),
                    None,
                    "records",
                    0,
                ));
            }
            source.status.state = "fetching".into();
            source.status.error = None;
            let source = source.clone();
            state.sources.save_store(&store)?;
            source
        };
        let (manifest, entrypoint) = process::load_manifest(&source.settings.plugin_path)?;
        process::validate_config(&manifest.config_schema, &source.settings.config)?;
        if source.plugin_version != manifest.version || source.status.plugin_id != manifest.id {
            let mut store = state
                .sources
                .store
                .lock()
                .map_err(|_| anyhow::anyhow!("source store lock poisoned"))?;
            let current = store.sources.get_mut(id).context("source not found")?;
            if current.revision != revision {
                return Ok(());
            }
            current.checkpoint = Value::Null;
            current.staged.clear();
            current.deleted.clear();
            current.plugin_version = manifest.version.clone();
            current.status.plugin_id = manifest.id.clone();
            current.status.configuration = Some(public_configuration(&manifest, &current.settings));
            source = current.clone();
            state.sources.save_store(&store)?;
        }
        let credentials = tokio::select! {
            credentials = credentials::resolve(id, source.settings.credential_ref.as_deref()) => credentials?,
            _ = cancelled.changed() => return Ok(()),
        };
        let mut process = tokio::select! {
            result = process::Process::start_with_credentials(&manifest, &entrypoint, &source.settings.config, &credentials) => result?,
            _ = cancelled.changed() => return Ok(()),
        };
        let mut checkpoint = source.checkpoint;
        for _ in 0..10_000 {
            let credentials = tokio::select! {
                credentials = credentials::resolve(id, source.settings.credential_ref.as_deref()) => credentials?,
                _ = cancelled.changed() => { process.cancel().await; return Ok(()); },
            };
            let response = tokio::select! {
                response = process.call(
                    "sync",
                    json!({"checkpoint":checkpoint,"config":source.settings.config,"credentials":credentials}),
                ) => response?,
                _ = cancelled.changed() => { process.cancel().await; return Ok(()); },
            };
            let page: Page =
                serde_json::from_value(response).context("invalid source sync page")?;
            let complete = page.complete;
            if !complete && page.checkpoint == checkpoint {
                bail!("source plugin did not advance its checkpoint")
            }
            checkpoint = page.checkpoint.clone();
            let state2 = Arc::clone(&state);
            let id2 = id.to_string();
            tokio::task::spawn_blocking(move || {
                state2.sources.stage(&state2, &id2, revision, page)
            })
            .await??;
            if complete {
                process.shutdown().await;
                return Ok(());
            }
        }
        bail!("source sync exceeded maximum page count")
    }

    fn stage(&self, state: &AppState, id: &str, revision: u64, page: Page) -> Result<()> {
        let mut store = self
            .store
            .lock()
            .map_err(|_| anyhow::anyhow!("source store lock poisoned"))?;
        let source = store.sources.get_mut(id).context("source not found")?;
        if source.revision != revision || !source.status.enabled || self.paused() {
            bail!("source configuration changed during sync")
        }
        let target = state.engine.registry().target(&source.status.index_id)?;
        let mut staged = source.staged.clone();
        let mut deleted: BTreeSet<String> = source.deleted.iter().cloned().collect();
        for mut record in page.records {
            let map = record
                .as_object_mut()
                .context("source record must be an object")?;
            let external_id = map
                .get("id")
                .and_then(Value::as_str)
                .context("source record id must be a string")?;
            let record_id = prefixed_id(id, external_id)?;
            map.insert("id".into(), Value::String(record_id.clone()));
            let metadata = map
                .entry("metadata")
                .or_insert_with(empty_object)
                .as_object_mut()
                .context("source metadata must be an object")?;
            metadata.insert("source_id".into(), Value::String(id.into()));
            target.plugin().validate_record(&record_id, map)?;
            deleted.remove(&record_id);
            staged.insert(record_id, record);
        }
        for external_id in page.deleted_ids {
            let record_id = prefixed_id(id, &external_id)?;
            staged.remove(&record_id);
            deleted.insert(record_id);
        }
        if let Some(progress) = &page.progress {
            if progress.completed > progress.total {
                bail!("source progress exceeds total")
            }
            if page.complete && progress.completed != progress.total {
                bail!("incomplete source progress on final page")
            }
        }
        source.status.progress = Some(crate::ingest::pipeline::Progress::new(
            "fetching",
            Some(page.progress.as_ref().map_or(staged.len(), |p| p.completed)),
            page.progress.as_ref().map(|p| p.total),
            "records",
            0,
        ));
        source.staged = staged;
        source.deleted = deleted.into_iter().collect();
        if !page.complete {
            source.checkpoint = page.checkpoint;
            self.save_store(&store)?;
            return Ok(());
        }
        let existing = owned_records(state, &source.status.index_id, id)?;
        let mut deletes: BTreeSet<String> = source.deleted.iter().cloned().collect();
        if let Some(ids) = page.discovered_ids {
            let discovered = ids
                .iter()
                .map(|item| prefixed_id(id, item))
                .collect::<Result<BTreeSet<_>>>()?;
            if source.staged.keys().any(|item| !discovered.contains(item)) {
                bail!("source discovery omitted a returned record")
            }
            deletes.extend(
                existing
                    .keys()
                    .filter(|item| !discovered.contains(*item))
                    .cloned(),
            );
        }
        let mut remaining: BTreeSet<String> = existing.keys().cloned().collect();
        for item in &deletes {
            remaining.remove(item);
        }
        remaining.extend(source.staged.keys().cloned());
        source.status.state = "stored".into();
        source.applying = Some(Apply {
            records: source.staged.values().cloned().collect(),
            deleted_ids: deletes.into_iter().collect(),
            checkpoint: page.checkpoint,
            record_count: remaining.len(),
        });
        self.save_store(&store)?;
        self.apply_locked(state, &mut store, id)
    }
}

fn prefixed_id(source: &str, id: &str) -> Result<String> {
    if id.trim().is_empty() || id.len() > 1024 || id.chars().any(char::is_control) {
        bail!("invalid source record id")
    }
    Ok(format!("{source}:{id}"))
}

fn owned_records(state: &AppState, index: &str, source: &str) -> Result<BTreeMap<String, Value>> {
    let target = state.engine.registry().target(index)?;
    let (all, _) = records::list(
        &state.engine.config().raw_dir(),
        &target,
        &plugin::ListFilter::default(),
    )?;
    Ok(all
        .into_iter()
        .filter(|record| {
            record
                .pointer("/metadata/source_id")
                .and_then(Value::as_str)
                == Some(source)
        })
        .filter_map(|record| {
            record
                .get("id")
                .and_then(Value::as_str)
                .map(str::to_string)
                .map(|id| (id, record))
        })
        .collect())
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}
fn now_iso() -> String {
    time::OffsetDateTime::now_utc()
        .format(&time::format_description::well_known::Rfc3339)
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_status_reads_do_not_wait_for_the_journal() {
        let dir = tempfile::tempdir().unwrap();
        store::save_json(
            &dir.path().join("sources/state.json"),
            &json!({"fixture": {
                "status": {
                    "id": "fixture", "pluginId": "fixture", "indexId": "personal",
                    "enabled": true, "state": "fetching", "records": 7
                },
                "settings": {"pluginPath": "fixture", "indexId": "personal", "enabled": true},
                "failures": 1, "retryAtMs": 1000
            }}),
        )
        .unwrap();
        let host = Host::load(&dir.path().join("raw")).unwrap();
        let mut journal = host.store.lock().unwrap();
        journal.sources.get_mut("fixture").unwrap().status.records = 8;
        host.set_paused(true);

        std::thread::scope(|scope| {
            let (sender, receiver) = std::sync::mpsc::channel();
            let host = &host;
            scope.spawn(move || {
                let single = host.get("fixture").unwrap();
                let all = host.list().unwrap();
                sender.send((single, all)).ok();
            });
            let cached = receiver.recv_timeout(Duration::from_secs(1));
            drop(journal);
            let (single, all) = cached.expect("status reads waited for the journal");
            assert_eq!(all.len(), 1);
            for status in [&single, &all[0]] {
                assert_eq!(status.records, 7);
                assert_eq!(status.state, "idle");
                assert!(status.paused);
                assert_eq!(status.retry_at.as_deref(), Some("1970-01-01T00:00:01Z"));
            }
        });
        assert_eq!(host.get("fixture").unwrap().records, 8);
        assert!(host.get("unknown").is_err());
    }
}
