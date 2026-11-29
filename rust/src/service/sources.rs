use super::{
    canonical_id,
    catalog::{self, Migration, WriteOutcome, WriteStatus},
    engine::WorkerClient,
    error::{Result, ServiceError},
    native_source, storage,
    types::*,
    KnowledgeRuntime, RETIRED_SOURCE_KINDS,
};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

impl KnowledgeRuntime {
    pub fn plugins(&self) -> Vec<Value> {
        let mut plugins = vec![
            json!({"id":"records","name":"Developer records","configSchema":{"type":"object"},"supported":true,"credentialNames":[]}),
        ];
        if let Ok(entries) = std::fs::read_dir(&self.plugin_root) {
            for entry in entries.flatten() {
                let Ok(bytes) = std::fs::read(entry.path().join("plugin.json")) else {
                    continue;
                };
                let Ok(manifest) = serde_json::from_slice::<Value>(&bytes) else {
                    continue;
                };
                if manifest["kind"] != "ragrep-source" {
                    continue;
                }
                let mut plugin = json!({
                    "id": manifest["id"],
                    "name": manifest.get("name").unwrap_or(&manifest["id"]),
                    "configSchema": manifest["configSchema"],
                    "supported": manifest["capabilities"].as_array().is_some_and(|a| a.iter().any(|v| v == "sync")),
                });
                if let Some(names) = manifest["credentialNames"].as_array() {
                    plugin["credentialNames"] =
                        json!(names.iter().filter_map(Value::as_str).collect::<Vec<_>>());
                }
                plugins.push(plugin);
            }
        }
        plugins.sort_by_key(|v| v["id"].as_str().unwrap_or("").to_string());
        plugins
    }

    pub async fn source_status(&self, id: &str) -> Result<SourceStatus> {
        let source = self.catalog.source(id)?;
        let mut status = SourceStatus {
            configuration: source.clone(),
            state: if source.enabled { "idle" } else { "paused" }.into(),
            records: 0,
            error: self.sync_errors.lock().await.get(id).cloned(),
            progress: None,
        };
        if self.catalog.source_is_migrating(id) {
            status.state = "migrating".into();
            return Ok(status);
        }
        if source.enabled && !native_source(&source.plugin_id) {
            match self.engine(&source.profile).await {
                Ok(worker) => match self
                    .fleet
                    .request(
                        &worker,
                        reqwest::Method::GET,
                        &format!("/knowledge/sources/{id}"),
                        None,
                    )
                    .await
                {
                    Ok(value) => {
                        let value = &value["source"];
                        status.state = value["state"].as_str().unwrap_or("idle").into();
                        status.records = value["records"].as_u64().unwrap_or(0) as usize;
                        status.error = value["error"].as_str().map(str::to_owned);
                        status.progress = serde_json::from_value(value["progress"].clone()).ok();
                    }
                    Err(error) => {
                        status.state = "failed".into();
                        // A source the worker could not install has no worker
                        // status; its installation error explains why.
                        status.error = status.error.or(Some(error.message));
                    }
                },
                Err(error) => {
                    status.state = "setupRequired".into();
                    status.error = Some(error.message);
                }
            }
        } else if native_source(&source.plugin_id) {
            // The blocking job owns the guard even if its HTTP caller cancels.
            // A second caller waits for the same snapshot rather than scanning it again.
            let mut cache = self.native_source_counts.clone().lock_owned().await;
            let root = self.root.clone();
            let id = id.to_owned();
            status.records = tokio::task::spawn_blocking(move || cache.count(&root, &id))
                .await
                .map_err(|error| ServiceError::internal(error.to_string()))??;
            if status.error.is_some() {
                status.state = "failed".into();
            }
        }
        Ok(status)
    }

    pub async fn configure_source(&self, source: SourceConfiguration) -> Result<SourceStatus> {
        catalog::validate_source(&source)?;
        if RETIRED_SOURCE_KINDS.contains(&source.plugin_id.as_str()) {
            return Err(ServiceError::invalid(format!(
                "The {} source kind is no longer supported",
                source.plugin_id
            )));
        }
        if !native_source(&source.plugin_id) {
            let path = self.plugin_path(&source.plugin_id)?;
            let (manifest, _) = crate::source::process::load_manifest(&path)
                .map_err(|e| ServiceError::invalid(e.to_string()))?;
            crate::source::process::validate_config(&manifest.config_schema, &source.config)
                .map_err(|e| ServiceError::invalid(e.to_string()))?;
            if !manifest.capabilities.iter().any(|c| c == "sync") {
                return Err(ServiceError::setup(
                    "This source plugin does not support synchronization",
                ));
            }
        }
        let _mutation = self.mutation.lock().await;
        self.configure_source_locked(source).await
    }

    /// Changes only the enabled state, so a client that shows an older copy of
    /// the configuration cannot write back a permission revoked elsewhere.
    pub async fn set_source_enabled(&self, id: &str, enabled: bool) -> Result<SourceStatus> {
        let _mutation = self.mutation.lock().await;
        let mut source = self.catalog.source(id)?;
        if enabled && RETIRED_SOURCE_KINDS.contains(&source.plugin_id.as_str()) {
            return Err(ServiceError::invalid(format!(
                "The {} source kind is no longer supported",
                source.plugin_id
            )));
        }
        if let Some(pending) = self.catalog.read().migrations.get(id) {
            if pending.stage == "removing" {
                return Err(ServiceError::new("conflict", "Source removal is pending"));
            }
            // The flag goes on the pending configuration. Its profile and
            // policy stay as the move recorded them, so the move continues.
            self.catalog.transact(|data| {
                if let Some(migration) = data.migrations.get_mut(id) {
                    let was_visible =
                        spotlight_visible(&source) || spotlight_visible(&migration.desired);
                    migration.desired.enabled = enabled;
                    let next = migration.desired.clone();
                    mark_spotlight(data, was_visible, &next);
                }
                if let Some(source) = data.sources.get_mut(id) {
                    source.enabled = enabled;
                }
                data.revision += 1;
                Ok(())
            })?;
            self.invalidate().await;
            if !enabled {
                self.remove_spotlight(id).await;
            }
            if let Err(error) = self.resume_migrations().await {
                tracing::warn!(code=%error.code,source=%id,"Source move will resume");
            }
            return self.source_status(id).await;
        }
        source.enabled = enabled;
        self.configure_source_locked(source).await
    }

    async fn configure_source_locked(&self, source: SourceConfiguration) -> Result<SourceStatus> {
        let state = self.catalog.read();
        if let Some(pending) = state.migrations.get(&source.id) {
            if pending.stage == "removing" {
                return Err(ServiceError::source_deletion_pending());
            }
            // Before cutover the old profile still owns the source, so a request
            // for that profile cancels the move instead of waiting on it.
            let rollback = pending.from != pending.to
                && source.profile == pending.from
                && matches!(pending.stage.as_str(), "prepared" | "snapshotted");
            if rollback {
                self.cancel_migration(pending).await?;
            } else if serde_json::to_value(&pending.desired)? != serde_json::to_value(&source)? {
                return Err(ServiceError::new("conflict","Source migration is pending; retry its existing configuration, or request its previous profile to cancel the move"));
            } else {
                self.resume_migration_of(&source.id).await?;
                return self.source_status(&source.id).await;
            }
        }
        if let Some(profiles) = state.source_deletions.get(&source.id) {
            for profile in profiles {
                if self.publication_pending(profile)? {
                    return Err(ServiceError::source_deletion_pending());
                }
            }
        }
        let previous = state.sources.get(&source.id);
        if source.profile == "cloud" && state.settings.cloud_embedding.is_none() {
            return Err(ServiceError::setup(
                "Configure cloud embeddings before assigning a source",
            ));
        }
        if let Some(previous) = previous {
            if previous.plugin_id != source.plugin_id {
                return Err(ServiceError::new(
                    "conflict",
                    "Create a new source when changing its plugin identity",
                ));
            }
            if previous.profile != source.profile {
                // A destination that cannot start would leave the move pending.
                self.engine(&source.profile).await?;
                self.fence_cloud().await?;
                let was_visible = spotlight_visible(previous);
                self.catalog.transact(|data| {
                    mark_spotlight(data, was_visible, &source);
                    data.migrations.insert(
                        source.id.clone(),
                        Migration {
                            source_id: source.id.clone(),
                            from: previous.profile.clone(),
                            to: source.profile.clone(),
                            stage: "prepared".into(),
                            snapshot_file: None,
                            desired: source.clone(),
                        },
                    );
                    data.revision += 1;
                    Ok(())
                })?;
                self.invalidate().await;
                if was_visible && !spotlight_visible(&source) {
                    self.remove_spotlight(&source.id).await;
                }
                self.resume_migration_of(&source.id).await?;
                return self.source_status(&source.id).await;
            }
            if previous.enabled && !source.enabled {
                // An unfinished write completes while its upserts are still
                // permitted. A failure here does not block the pause.
                if let Err(error) = self.recover_writes(Some(&source.id)).await {
                    tracing::warn!(code=%error.code,source=%source.id,"An unfinished record write did not complete before the pause");
                }
            }
            if previous.policy != source.policy || previous.enabled != source.enabled {
                self.fence_cloud().await?;
            }
        }
        self.catalog.transact(|data| {
            if let Some(previous) = previous {
                mark_spotlight(data, spotlight_visible(previous), &source);
            }
            data.source_deletions.remove(&source.id);
            data.sources.insert(source.id.clone(), source.clone());
            data.revision += 1;
            Ok(())
        })?;
        self.invalidate().await;
        if !source.policy.spotlight || !source.enabled {
            self.remove_spotlight(&source.id).await;
        }
        // Native records with lineage are relocated while remote admission is
        // closed; source defaults never override their saved ceilings.
        self.reconcile_restricted_records().await?;
        if !native_source(&source.plugin_id) {
            match self.engine(&source.profile).await {
                Ok(worker) => {
                    self.install_source(&worker, &source).await?;
                    if source.profile != "cloud" || !self.catalog.read().cloud_fenced {
                        self.fleet.pause(&worker, false).await?;
                    }
                }
                Err(error) => {
                    self.sync_errors
                        .lock()
                        .await
                        .insert(source.id.clone(), error.message);
                }
            }
        }
        if self.catalog.read().cloud_fenced {
            self.resume_cloud().await?;
        }
        self.resume_paused_workers().await?;
        self.source_status(&source.id).await
    }

    pub async fn sync_source(&self, id: &str) -> Result<Value> {
        let source = self.catalog.source(id)?;
        if !source.enabled {
            return Err(ServiceError::new("conflict", "Source is paused"));
        }
        if native_source(&source.plugin_id) {
            return Ok(json!({"scheduled":false}));
        }
        let worker = self.engine(&source.profile).await?;
        self.fleet
            .request(
                &worker,
                reqwest::Method::POST,
                &format!("/knowledge/sources/{id}/sync"),
                Some(json!({})),
            )
            .await
    }

    pub async fn remove_source(&self, id: &str) -> Result<Value> {
        let _mutation = self.mutation.lock().await;
        self.journal_removal(id).await?;
        self.resume_migration_of(id).await?;
        Ok(json!({"removed":id,"pending":true}))
    }

    async fn journal_removal(&self, id: &str) -> Result<()> {
        let source = self.catalog.source(id)?;
        let mut snapshot_file = None;
        if let Some(pending) = self.catalog.read().migrations.get(id) {
            match pending.stage.as_str() {
                "removing" => return Ok(()),
                // The old profile still owns the source before cutover.
                "prepared" | "snapshotted" => self.cancel_migration(pending).await?,
                "cutover" | "cleaned"
                    if RETIRED_SOURCE_KINDS.contains(&source.plugin_id.as_str()) =>
                {
                    snapshot_file = pending.snapshot_file.clone();
                }
                _ => {
                    return Err(ServiceError::new(
                        "conflict",
                        "Finish the source migration before removing it",
                    ))
                }
            }
        }
        self.fence_cloud().await?;
        // Journal removal before cleanup so a restart cannot strand a disabled
        // source or reopen provider admission with its derived records stale.
        let mut desired = source.clone();
        desired.enabled = false;
        self.catalog.transact(|data| {
            data.sources.insert(id.into(), desired.clone());
            data.migrations.insert(
                id.into(),
                Migration {
                    source_id: id.into(),
                    from: source.profile.clone(),
                    to: source.profile.clone(),
                    stage: "removing".into(),
                    snapshot_file,
                    desired,
                },
            );
            data.revision += 1;
            data.feedback.retain(|f| f.record.source_id != id);
            data.spotlight_removals.insert(id.into());
            Ok(())
        })?;
        self.invalidate().await;
        self.remove_spotlight(id).await;
        Ok(())
    }

    /// Journals the removal of each retired source on its own; the caller
    /// then resumes migrations once, so no other source's recovery can move a
    /// retired source first. A failed source is retried on the next pass.
    pub(crate) async fn retire_sources(&self) {
        let retired = self
            .catalog
            .read()
            .sources
            .values()
            .filter(|s| RETIRED_SOURCE_KINDS.contains(&s.plugin_id.as_str()))
            .map(|s| s.id.clone())
            .collect::<Vec<_>>();
        for id in retired {
            if let Err(error) = self.journal_removal(&id).await {
                tracing::warn!(code=%error.code,source=%id,"Retired source removal will retry");
            }
        }
    }

    pub(crate) fn raw_source(&self, profile: &str, id: &str) -> Result<Vec<Value>> {
        let (records, skipped) = crate::ingest::records::list(
            &self.root.join("profiles").join(profile).join("raw"),
            &personal_target()?,
            &Default::default(),
        )
        .map_err(|e| ServiceError::internal(e.to_string()))?;
        if skipped > 0 {
            return Err(ServiceError::internal(
                "Cannot snapshot an incomplete raw record inventory",
            ));
        }
        Ok(records
            .into_iter()
            .filter(|r| r.pointer("/metadata/source_id").and_then(Value::as_str) == Some(id))
            .collect())
    }

    /// Sends raw changes in pages bounded by count and serialized bytes. The
    /// worker applies deletes before upserts, and the pages keep that order.
    pub(crate) async fn write_raw(
        &self,
        worker: &WorkerClient,
        upsert: Vec<Value>,
        delete: Vec<String>,
    ) -> Result<Value> {
        let mut pending = false;
        let mut sequence = 0;
        for body in write_pages(upsert, delete)? {
            let value = self
                .fleet
                .request(
                    worker,
                    reqwest::Method::POST,
                    "/knowledge/records/personal",
                    Some(body),
                )
                .await?;
            pending |= value["pending"].as_bool().unwrap_or(false);
            sequence = sequence.max(value["publish_sequence"].as_u64().unwrap_or(0));
        }
        Ok(json!({"pending":pending,"publish_sequence":sequence}))
    }

    pub async fn apply_records(&self, batch: RecordBatch) -> Result<WriteReceipt> {
        let key = &batch.idempotency_key;
        if key.trim().is_empty() || key.len() > 256 {
            return Err(ServiceError::invalid(
                "A nonempty idempotencyKey of at most 256 characters is required",
            ));
        }
        let payload = serde_json::to_vec(&batch)?;
        let fingerprint = storage::hash(&payload);
        let _guard = self.mutation.lock().await;
        if let Some(receipt) = self.catalog.mutation_receipt(key, &fingerprint)? {
            return Ok(receipt);
        }
        validate_batch(&self.catalog.source(&batch.source_id)?, &batch)?;
        // A worker can commit a write before a crash loses its receipt. Finish
        // that write first so a retry of its key cannot overtake a newer write.
        self.recover_writes(Some(&batch.source_id)).await?;
        if let Some(receipt) = self.catalog.mutation_receipt(key, &fingerprint)? {
            return Ok(receipt);
        }
        let file = self
            .root
            .join("writes")
            .join(format!("{}.json", uuid::Uuid::new_v4()));
        storage::save_bytes(&file, &payload)?;
        drop(payload);
        let pending = catalog::PendingWrite {
            source_id: batch.source_id.clone(),
            file: file.clone(),
        };
        if let Err(error) = self.catalog.journal_write(key, fingerprint, pending) {
            let _ = std::fs::remove_file(&file);
            return Err(error);
        }
        let mut dispatched = false;
        let outcome = self.apply_records_inner(&batch, &mut dispatched).await;
        // After a page reached a worker, the outcome is partial or unknown.
        // The journal then stays pending, and the next write for this source
        // finishes it first.
        match &outcome {
            Ok(receipt) => self
                .catalog
                .finish_mutation(key, WriteOutcome::Receipt(receipt.clone()))?,
            Err(_) if !dispatched => self
                .catalog
                .finish_mutation(key, WriteOutcome::Incomplete(WriteStatus::Retryable))?,
            Err(_) => {}
        }
        outcome
    }

    pub(crate) async fn recover_writes(&self, source_id: Option<&str>) -> Result<()> {
        for (key, pending) in self.catalog.pending_writes(source_id) {
            let batch: RecordBatch = serde_json::from_slice(&std::fs::read(&pending.file)?)?;
            let outcome = match self.apply_records_inner(&batch, &mut false).await {
                Ok(receipt) => WriteOutcome::Receipt(receipt),
                Err(error) if error.code == "policyChanged" => {
                    tracing::warn!(source=%pending.source_id,"An unfinished record write is no longer permitted and is abandoned");
                    WriteOutcome::Incomplete(WriteStatus::Abandoned)
                }
                Err(error) => return Err(error),
            };
            self.catalog.finish_mutation(&key, outcome)?;
        }
        Ok(())
    }

    pub(crate) async fn apply_records_inner(
        &self,
        batch: &RecordBatch,
        dispatched: &mut bool,
    ) -> Result<WriteReceipt> {
        if self
            .catalog
            .read()
            .migrations
            .contains_key(&batch.source_id)
        {
            return Err(ServiceError::new(
                "busy",
                "Source migration must finish before writing records",
            ));
        }
        let source = self.catalog.source(&batch.source_id)?;
        if !native_source(&source.plugin_id) {
            return Err(ServiceError::new("conflict","Plugin-owned records must be changed at their source; create a records source for developer ingestion"));
        }
        let mut groups: BTreeMap<String, Vec<Value>> = BTreeMap::new();
        let mut placements = BTreeMap::new();
        for record in &batch.upsert {
            let reference = RecordRef {
                source_id: source.id.clone(),
                external_id: record.id.clone(),
            };
            let policy = self.catalog.record_policy(&reference)?;
            let profile = if policy.local_embedding {
                "local"
            } else {
                source.profile.as_str()
            };
            placements.insert(canonical_id(&reference), profile.to_string());
            groups
                .entry(profile.into())
                .or_default()
                .push(Value::Object(worker_record(&source, record)));
        }
        let owns_fence = !self.catalog.read().cloud_fenced
            && self.raw_source("cloud", &source.id)?.iter().any(|record| {
                record["id"]
                    .as_str()
                    .is_some_and(|id| placements.get(id).is_some_and(|p| p == "local"))
            });
        if owns_fence {
            self.fence_cloud().await?;
        }
        let mut pending = false;
        let mut sequence = 0;
        for profile in ["local", "cloud"] {
            if profile == "cloud" && self.settings().cloud_embedding.is_none() {
                continue;
            }
            let upsert = groups.remove(profile).unwrap_or_default();
            let mut delete = batch
                .delete
                .iter()
                .map(|id| {
                    canonical_id(&RecordRef {
                        source_id: source.id.clone(),
                        external_id: id.clone(),
                    })
                })
                .collect::<Vec<_>>();
            // A record has exactly one embedding placement, including records
            // whose inherited ceiling is stricter than their source default.
            let old_ids = self
                .raw_source(profile, &source.id)?
                .into_iter()
                .filter_map(|r| r["id"].as_str().map(str::to_owned))
                .collect::<std::collections::BTreeSet<_>>();
            delete.extend(
                placements
                    .iter()
                    .filter(|(id, owner)| owner.as_str() != profile && old_ids.contains(*id))
                    .map(|(id, _)| id.clone()),
            );
            if upsert.is_empty() && delete.is_empty() {
                continue;
            }
            let worker = self.engine(profile).await?;
            *dispatched = true;
            let value = self.write_raw(&worker, upsert, delete).await?;
            pending |= value["pending"].as_bool().unwrap_or(false);
            sequence = sequence.max(value["publish_sequence"].as_u64().unwrap_or(0));
        }
        if owns_fence {
            self.resume_cloud().await?;
        }
        Ok(WriteReceipt {
            source_id: source.id.clone(),
            pending,
            publish_sequence: sequence,
            readiness_url: format!("/v1/readiness/{}", source.id),
        })
    }

    pub async fn readiness(&self, id: &str) -> Result<Value> {
        let source = self.catalog.source(id)?;
        let mut pending = false;
        let mut profiles = vec![];
        for profile in ["local", "cloud"] {
            if profile != source.profile && !self.catalog.has_local_records(id) {
                continue;
            }
            if profile == "cloud" && self.settings().cloud_embedding.is_none() {
                continue;
            }
            let worker = self.engine(profile).await?;
            let response = self
                .fleet
                .request(
                    &worker,
                    reqwest::Method::GET,
                    "/knowledge/readiness/personal?seq=0",
                    None,
                )
                .await?;
            pending |= response["pending"].as_bool().unwrap_or(false);
            profiles.push(json!({"profile":profile,"readiness":response}));
        }
        Ok(
            json!({"sourceId":id,"pending":pending,"status":if pending{"pending"}else{"ready"},"profiles":profiles}),
        )
    }

    pub(crate) async fn await_publication(&self, worker: &WorkerClient) -> Result<()> {
        let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(180);
        loop {
            let response = self
                .fleet
                .request(
                    worker,
                    reqwest::Method::GET,
                    "/knowledge/readiness/personal?seq=0",
                    None,
                )
                .await?;
            if response["pending"] == false {
                return Ok(());
            }
            if tokio::time::Instant::now() > deadline {
                return Err(ServiceError::new(
                    "busy",
                    "Index publication is pending; the durable operation will resume",
                ));
            }
            tokio::time::sleep(std::time::Duration::from_millis(250)).await;
        }
    }

    /// Persist denial before draining requests. Stopping the old publisher is
    /// essential: it may retain a raw snapshot across later source mutations.
    pub(crate) async fn fence_cloud(&self) -> Result<()> {
        self.catalog.transact(|data| {
            if !data.cloud_fenced {
                data.cloud_fenced = true;
                data.revision += 1;
            }
            Ok(())
        })?;
        self.invalidate().await;
        self.gateway.revoke("cloud").await;
        self.reset_cloud_worker().await;
        Ok(())
    }

    async fn reset_cloud_worker(&self) {
        // engine() holds this same lock while starting/installing a worker, so
        // it cannot recreate the old publisher between stop and rekey.
        let mut initialized = self.initialized.lock().await;
        self.fleet.stop("cloud").await;
        initialized.remove("cloud");
        self.gateway.renew("cloud").await;
    }

    /// Recover all record ceilings before allowing a fresh cloud publisher to
    /// read the now-clean canonical inventory. A failed audit leaves the
    /// durable fence closed for maintenance to retry after restart.
    pub(crate) async fn resume_cloud(&self) -> Result<()> {
        if !self.catalog.read().cloud_fenced {
            return Ok(());
        }
        self.reconcile_restricted_records().await?;
        if self.catalog.read().migrations.values().any(|m| {
            m.stage == "removing" || (m.from == "cloud" && m.to != "cloud" && m.stage != "cleaned")
        }) {
            return Err(ServiceError::new(
                "busy",
                "Cloud processing remains paused until the restrictive source migration completes",
            ));
        }
        self.gateway.revoke("cloud").await;
        self.reset_cloud_worker().await;
        self.catalog.transact(|data| {
            data.cloud_fenced = false;
            Ok(())
        })?;
        self.gateway.enable("cloud").await;
        Ok(())
    }

    async fn cancel_migration(&self, migration: &Migration) -> Result<()> {
        let records: Vec<Value> = match &migration.snapshot_file {
            Some(file) => serde_json::from_slice(&std::fs::read(file)?)?,
            None => vec![],
        };
        let ids = records
            .iter()
            .filter_map(|v| v["id"].as_str().map(str::to_owned))
            .collect::<Vec<_>>();
        // The snapshot holds every record the move can have copied, and each
        // record has one placement, so these IDs are only destination copies.
        if migration.stage == "snapshotted" {
            // Restore any original that is gone before the destination copies
            // go, so each record keeps at least one copy at every step.
            let present = self
                .raw_source(&migration.from, &migration.source_id)?
                .into_iter()
                .filter_map(|r| r["id"].as_str().map(str::to_owned))
                .collect::<BTreeSet<_>>();
            let missing = records
                .iter()
                .filter(|r| r["id"].as_str().is_some_and(|id| !present.contains(id)))
                .cloned()
                .collect::<Vec<_>>();
            if !missing.is_empty() {
                self.apply_raw(&migration.from, missing, vec![]).await?;
            }
            if !native_source(&migration.desired.plugin_id) {
                if let Ok(worker) = self.engine(&migration.to).await {
                    self.delete_source_owner(&worker, &migration.source_id)
                        .await?;
                }
            }
            self.apply_raw(&migration.to, vec![], ids).await?;
        }
        self.catalog.transact(|data| {
            data.migrations.remove(&migration.source_id);
            data.revision += 1;
            Ok(())
        })?;
        if let Some(file) = &migration.snapshot_file {
            let _ = std::fs::remove_file(file);
        }
        self.invalidate().await;
        Ok(())
    }

    /// Writes raw records through the profile's worker. When no worker can
    /// serve the profile, its raw store is idle and is written directly.
    async fn apply_raw(
        &self,
        profile: &str,
        upsert: Vec<Value>,
        delete: Vec<String>,
    ) -> Result<()> {
        match self.engine(profile).await {
            Ok(worker) => self.write_raw(&worker, upsert, delete).await.map(|_| ()),
            Err(_) => crate::ingest::records::apply(
                &self.root.join("profiles").join(profile).join("raw"),
                &personal_target()?,
                upsert,
                delete,
            )
            .map(|_| ())
            .map_err(|e| ServiceError::internal(e.to_string())),
        }
    }

    async fn delete_source_owner(&self, worker: &WorkerClient, id: &str) -> Result<()> {
        match self
            .fleet
            .request(
                worker,
                reqwest::Method::DELETE,
                &format!("/knowledge/sources/{id}"),
                None,
            )
            .await
        {
            Ok(_) => Ok(()),
            // Removal can commit and publish before a crash loses the reply.
            Err(error) if error.code == "notFound" => Ok(()),
            Err(error) => Err(error),
        }
    }

    fn migration_records(
        &self,
        migration: &Migration,
        records: &[Value],
    ) -> Result<(Vec<Value>, Vec<Value>)> {
        let mut destination = vec![];
        let mut retained = vec![];
        for record in records {
            let id = record["id"].as_str().ok_or_else(|| {
                ServiceError::internal("Migration snapshot contains an invalid record ID")
            })?;
            let prefix = format!("{}:", migration.source_id);
            let external = id.strip_prefix(&prefix).ok_or_else(|| {
                ServiceError::internal("Migration snapshot contains a record from another source")
            })?;
            let reference = RecordRef {
                source_id: migration.source_id.clone(),
                external_id: external.into(),
            };
            // record_policy projects the durable desired source policy while
            // retaining saved per-record ceilings and transitive lineage.
            if self
                .catalog
                .read()
                .forgotten
                .get(&reference.source_id)
                .is_some_and(|ids| ids.contains(&reference.external_id))
            {
                continue;
            }
            let policy = self.catalog.placement_policy(&reference)?;
            if migration.to == "cloud" && policy.local_embedding {
                retained.push(record.clone());
            } else {
                destination.push(record.clone());
            }
        }
        Ok((destination, retained))
    }

    async fn finish_source_removal(&self, migration: &Migration) -> Result<()> {
        for profile in ["local", "cloud"] {
            if profile == "cloud" && self.settings().cloud_embedding.is_none() {
                continue;
            }
            let owner = profile == migration.from && !native_source(&migration.desired.plugin_id);
            let raw = self.raw_source(profile, &migration.source_id)?;
            // A profile with no owner and no records has no removal work, so
            // its worker is not started.
            if !owner && raw.is_empty() {
                continue;
            }
            let worker = self.engine(profile).await?;
            if owner {
                self.delete_source_owner(&worker, &migration.source_id)
                    .await?;
            }
            self.write_raw(
                &worker,
                vec![],
                raw.iter()
                    .filter_map(|v| v["id"].as_str().map(str::to_owned))
                    .collect(),
            )
            .await?;
        }
        if let Some(file) = &migration.snapshot_file {
            match std::fs::remove_file(file) {
                Ok(()) => {}
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => return Err(error.into()),
            }
        }
        // SHORTCUT: the worker tracks publication for each profile's whole index.
        // Unrelated writes can delay reuse. A durable watermark per source would avoid this.
        let mut pending = BTreeSet::new();
        for profile in ["local", "cloud"] {
            if self.publication_pending(profile)? {
                pending.insert(profile.to_owned());
            }
        }
        let settled = self.catalog.transact(|data| {
            data.sources.remove(&migration.source_id);
            data.forgotten.remove(&migration.source_id);
            data.migrations.remove(&migration.source_id);
            if !pending.is_empty() {
                data.source_deletions
                    .insert(migration.source_id.clone(), pending);
            }
            Ok(data
                .mutations
                .values_mut()
                .filter(|m| {
                    m.pending
                        .as_ref()
                        .is_some_and(|p| p.source_id == migration.source_id)
                })
                .filter_map(|m| m.settle(WriteOutcome::Incomplete(WriteStatus::Abandoned)))
                .collect::<Vec<_>>())
        })?;
        for pending in settled {
            let _ = std::fs::remove_file(pending.file);
        }
        Ok(())
    }

    pub(super) fn publication_pending(&self, profile: &str) -> Result<bool> {
        let raw = self.root.join("profiles").join(profile).join("raw");
        crate::ingest::records::publication_token(&raw, "personal")
            .map(|token| token.is_some())
            .map_err(|error| ServiceError::internal(error.to_string()))
    }

    pub(super) async fn resume_source_deletion_publication(&self) -> Result<()> {
        let data = self.catalog.read();
        let profiles: BTreeSet<_> = data.source_deletions.values().flatten().collect();
        let mut finished = BTreeSet::new();
        for profile in profiles {
            if !self.publication_pending(profile)? {
                finished.insert(profile);
                continue;
            }
            if profile == "cloud" && data.settings.cloud_embedding.is_none() {
                continue;
            }
            if let Err(error) = self.engine(profile).await {
                tracing::warn!(code=%error.code, %profile,"Source deletion publication will retry");
            }
        }
        if !finished.is_empty() {
            self.catalog.transact(|data| {
                data.source_deletions.retain(|_, profiles| {
                    profiles.retain(|profile| !finished.contains(profile));
                    !profiles.is_empty()
                });
                Ok(())
            })?;
        }
        Ok(())
    }

    /// Recovers the whole journal and returns its first failure.
    pub(crate) async fn resume_migrations(&self) -> Result<()> {
        let (mut failures, settled) = self.recover_journal().await;
        match failures.pop_first() {
            Some((_, error)) => Err(error),
            None => settled,
        }
    }

    /// Recovers the whole journal and returns only the result of the entry
    /// for `id`. The failures of other entries and of the shared steps after
    /// the journal are logged, and maintenance retries them.
    async fn resume_migration_of(&self, id: &str) -> Result<()> {
        let (mut failures, settled) = self.recover_journal().await;
        if let Some(error) = failures.remove(id) {
            return Err(error);
        }
        if let Err(error) = settled {
            tracing::warn!(code=%error.code,"Source migration settlement will retry");
        }
        Ok(())
    }

    /// Returns the failure of each journal entry, and the result of opening
    /// the cloud fence and resuming workers once no entry failed.
    async fn recover_journal(&self) -> (BTreeMap<String, ServiceError>, Result<()>) {
        let mut migrations = self
            .catalog
            .read()
            .migrations
            .values()
            // A retired source waits for its removal to be journaled; its
            // move must not carry its records to another profile meanwhile.
            .filter(|m| {
                m.stage == "removing"
                    || !RETIRED_SOURCE_KINDS.contains(&m.desired.plugin_id.as_str())
            })
            .cloned()
            .collect::<Vec<_>>();
        // Restrictive moves must finish before a granting migration can open
        // cloud dispatch to publish its destination generation.
        migrations
            .sort_by_key(|m| !(m.stage == "removing" || (m.from == "cloud" && m.to == "local")));
        let settled = !migrations.is_empty();
        // Each journal entry recovers on its own; a failed one keeps its entry,
        // so resume_cloud keeps the cloud restriction in force.
        let mut failures = BTreeMap::new();
        for migration in migrations {
            let source = migration.source_id.clone();
            if let Err(error) = self.resume_migration(migration).await {
                tracing::warn!(code=%error.code,source=%source,"Source migration will retry");
                failures.insert(source, error);
            }
        }
        // The fence opens only when no restrictive move remains, so it opens
        // once, after the whole journal, instead of after each entry.
        let outcome = if settled && failures.is_empty() {
            match self.resume_cloud().await {
                Ok(()) => self.resume_paused_workers().await,
                Err(error) => Err(error),
            }
        } else {
            Ok(())
        };
        (failures, outcome)
    }

    async fn resume_migration(&self, mut migration: Migration) -> Result<()> {
        self.fence_cloud().await?;
        if migration.stage == "removing" {
            return self.finish_source_removal(&migration).await;
        }
        if !matches!(
            migration.stage.as_str(),
            "prepared" | "snapshotted" | "cutover" | "cleaned"
        ) {
            return Err(ServiceError::internal("Unknown source migration stage"));
        }
        if migration.stage == "prepared" {
            let records =
                if native_source(&migration.desired.plugin_id) {
                    self.raw_source(&migration.from, &migration.source_id)?
                } else {
                    let from = self.engine(&migration.from).await?;
                    let mut response = self
                        .fleet
                        .request(
                            &from,
                            reqwest::Method::POST,
                            &format!("/knowledge/sources/{}/suspend", migration.source_id),
                            Some(json!({"limit":1000})),
                        )
                        .await?;
                    let snapshot = response["snapshot_id"]
                        .as_str()
                        .ok_or_else(|| ServiceError::internal("Missing source snapshot"))?
                        .to_string();
                    let mut records = vec![];
                    loop {
                        records.extend(response["records"].as_array().cloned().ok_or_else(
                            || ServiceError::internal("Invalid source snapshot page"),
                        )?);
                        let Some(cursor) = response["next_cursor"].as_str() else {
                            break;
                        };
                        let path = format!(
                            "/knowledge/sources/{}/export?snapshot_id={}&limit=1000&cursor={}",
                            migration.source_id,
                            encode(&snapshot),
                            encode(cursor)
                        );
                        response = self
                            .fleet
                            .request(&from, reqwest::Method::GET, &path, None)
                            .await?;
                    }
                    records
                };
            let path = self
                .root
                .join("migrations")
                .join(format!("{}.json", migration.source_id));
            storage::save(&path, &records)?;
            migration.snapshot_file = Some(path.to_string_lossy().into());
            migration.stage = "snapshotted".into();
            self.catalog.transact(|data| {
                data.migrations
                    .insert(migration.source_id.clone(), migration.clone());
                Ok(())
            })?;
        }
        if migration.stage == "snapshotted" {
            let snapshot = migration
                .snapshot_file
                .as_ref()
                .ok_or_else(|| ServiceError::internal("Missing durable migration snapshot"))?;
            let records: Vec<Value> = serde_json::from_slice(&std::fs::read(snapshot)?)?;
            let (destination, _) = self.migration_records(&migration, &records)?;
            let mut to = self.engine(&migration.to).await?;
            if !native_source(&migration.desired.plugin_id) {
                let mut disabled = migration.desired.clone();
                disabled.enabled = false;
                self.install_source(&to, &disabled).await?;
            }
            self.write_raw(&to, destination, vec![]).await?;
            if migration.to == "cloud" {
                self.resume_cloud().await?;
                to = self.engine("cloud").await?;
            }
            // The engine's global source pause also pauses publication.
            // This source remains individually disabled until cutover.
            self.fleet.pause(&to, false).await?;
            self.await_publication(&to).await?;
            migration.stage = "cutover".into();
            self.catalog.transact(|data| {
                data.sources
                    .insert(migration.source_id.clone(), migration.desired.clone());
                data.migrations
                    .insert(migration.source_id.clone(), migration.clone());
                data.revision += 1;
                Ok(())
            })?;
            self.invalidate().await;
        }
        if migration.stage == "cutover" {
            // Never replay destination writes after cutover. It may already
            // contain newer archived content from a completed sync.
            self.fence_cloud().await?;
            let snapshot = migration
                .snapshot_file
                .as_ref()
                .ok_or_else(|| ServiceError::internal("Missing durable migration snapshot"))?;
            let records: Vec<Value> = serde_json::from_slice(&std::fs::read(snapshot)?)?;
            let (_, retained) = self.migration_records(&migration, &records)?;
            let from = self.engine(&migration.from).await?;
            if !native_source(&migration.desired.plugin_id) {
                self.delete_source_owner(&from, &migration.source_id)
                    .await?;
            }
            // Owner deletion and raw cleanup are independently replayable.
            // Even an already-absent owner may have an archived raw copy.
            let retained_ids = retained
                .iter()
                .filter_map(|v| v["id"].as_str())
                .collect::<BTreeSet<_>>();
            let deleted = records
                .iter()
                .filter_map(|v| v["id"].as_str())
                .filter(|id| !retained_ids.contains(id))
                .map(str::to_owned)
                .collect::<Vec<_>>();
            self.write_raw(&from, vec![], deleted).await?;
            if !native_source(&migration.desired.plugin_id) {
                // If explicit record ceilings ever partition a plugin
                // source, preserve those records after its owner is removed.
                self.write_raw(&from, retained, vec![]).await?;
            }
            migration.stage = "cleaned".into();
            self.catalog.transact(|data| {
                data.migrations
                    .insert(migration.source_id.clone(), migration.clone());
                Ok(())
            })?;
        }
        let to = self.engine(&migration.to).await?;
        if !native_source(&migration.desired.plugin_id) {
            self.install_source(&to, &migration.desired).await?;
        }
        self.catalog.transact(|data| {
            data.migrations.remove(&migration.source_id);
            Ok(())
        })?;
        if let Some(path) = migration.snapshot_file {
            let _ = std::fs::remove_file(path);
        }
        self.reconcile_restricted_records().await?;
        Ok(())
    }

    /// Workers may boot with source scheduling paused for migration recovery.
    /// The engine's global source pause also pauses publication, so every
    /// completed migration, removals included, settles ownership and resumes it.
    /// With no move and no fence left, this resumes every running worker. A
    /// worker that starts later starts unpaused, so none is started here.
    pub(crate) async fn resume_paused_workers(&self) -> Result<()> {
        let data = self.catalog.read();
        if !data.migrations.is_empty() || data.cloud_fenced {
            return Ok(());
        }
        let profiles = self
            .initialized
            .lock()
            .await
            .keys()
            .cloned()
            .collect::<Vec<_>>();
        for profile in profiles {
            let worker = self.engine(&profile).await?;
            if !worker.scheduling() {
                self.fleet.pause(&worker, false).await?;
            }
        }
        Ok(())
    }

    pub async fn published(&self, id: &str, cursor: Option<&str>) -> Result<Value> {
        let source = self.catalog.source(id)?;
        if !source.enabled || !source.policy.spotlight {
            return Ok(json!({"generationId":null,"records":[],"nextCursor":null}));
        }
        // Public native projection uses one complete source snapshot across its
        // placement partitions; engine cursors stay private.
        if cursor.is_some() {
            return Err(ServiceError::new(
                "sessionExpired",
                "Restart published source inventory",
            ));
        }
        let mut records = vec![];
        let mut generations = vec![];
        let mut seen = BTreeSet::new();
        for profile in ["local", "cloud"] {
            if profile == "cloud" && self.settings().cloud_embedding.is_none() {
                continue;
            }
            if profile != source.profile && !self.catalog.has_local_records(id) {
                continue;
            }
            let worker = self.engine(profile).await?;
            let mut cursor: Option<String> = None;
            loop {
                let path = format!(
                    "/knowledge/published-records/personal?source_id={}&limit=500{}",
                    encode(id),
                    cursor
                        .as_ref()
                        .map(|c| format!("&cursor={}", encode(c)))
                        .unwrap_or_default()
                );
                let page = self
                    .fleet
                    .request(&worker, reqwest::Method::GET, &path, None)
                    .await?;
                if cursor.is_none() {
                    generations.push(page["generation_id"].clone());
                }
                for value in page["records"].as_array().into_iter().flatten() {
                    let raw = value["id"].as_str().unwrap_or("");
                    let external = raw.strip_prefix(&format!("{id}:")).unwrap_or(raw);
                    let reference = RecordRef {
                        source_id: id.into(),
                        external_id: external.into(),
                    };
                    let Ok(policy) = self.catalog.record_policy(&reference) else {
                        continue;
                    };
                    if !policy.spotlight
                        || (policy.local_embedding && profile == "cloud")
                        || !seen.insert(reference)
                    {
                        continue;
                    }
                    records.push(json!({"id":raw,"title":value["title"],"searchableText":value["searchable_text"],"metadata":value["metadata"],"contentHash":value["content_hash"]}));
                }
                cursor = page["next_cursor"].as_str().map(str::to_owned);
                if cursor.is_none() {
                    break;
                }
            }
        }
        Ok(
            json!({"generationId":storage::hash(serde_json::to_vec(&generations)?),"records":records,"nextCursor":null}),
        )
    }

    /// The marker of a removed source stays until the host confirms deletion,
    /// so maintenance retries a failed removal after the catalog drops it.
    async fn remove_spotlight(&self, id: &str) {
        if !self.platform.connected() {
            return;
        }
        match self
            .platform
            .call("spotlight.remove", json!({"sourceId":id}))
            .await
        {
            Ok(_) => {
                let cleared = self.catalog.transact(|data| {
                    data.spotlight_removals.remove(id);
                    Ok(())
                });
                if let Err(error) = cleared {
                    tracing::warn!(code=%error.code,"Spotlight removal marker remains");
                }
            }
            Err(error) => {
                tracing::warn!(code=%error.code,"Spotlight removal will retry");
            }
        }
    }

    /// Sends the inventory in bounded batches of one generation. The host
    /// deletes items absent from the generation only after its last batch.
    async fn replace_spotlight(
        &self,
        source_id: &str,
        records: &[Value],
        batched: bool,
    ) -> Result<()> {
        if !batched {
            // A host from before batches treats every request as a complete
            // inventory, so it gets exactly one request or none.
            let mut batches =
                spotlight_batches(source_id, records, SPOTLIGHT_LEGACY_BYTES, usize::MAX)?;
            if batches.len() > 1 {
                return Err(ServiceError::setup(
                    "This source is too large for the installed Ragrep app; update the app to publish it to Spotlight",
                ));
            }
            self.platform
                .call(
                    "spotlight.replace",
                    json!({"sourceId":source_id,"records":batches.pop().unwrap_or_default(),"linkVersion":SPOTLIGHT_LINK_VERSION}),
                )
                .await?;
            return Ok(());
        }
        let generation = uuid::Uuid::new_v4().to_string();
        let batches = spotlight_batches(
            source_id,
            records,
            SPOTLIGHT_BATCH_BYTES,
            SPOTLIGHT_BATCH_RECORDS,
        )?;
        let last = batches.len() - 1;
        for (index, batch) in batches.into_iter().enumerate() {
            self.platform
                .call(
                    "spotlight.replace",
                    json!({"sourceId":source_id,"records":batch,"generation":generation,"index":index,"last":index == last,"linkVersion":SPOTLIGHT_LINK_VERSION}),
                )
                .await?;
        }
        Ok(())
    }

    /// Removed sources have no engine work left, so their Spotlight deletion
    /// does not wait for migration recovery.
    pub(crate) async fn retry_spotlight_removals(&self) {
        if !self.platform.connected() {
            return;
        }
        let removals = self.catalog.read().spotlight_removals;
        for id in removals {
            self.remove_spotlight(&id).await;
        }
    }

    pub(crate) async fn publish_spotlight(&self) -> Result<()> {
        if !self.platform.connected() {
            return Ok(());
        }
        let (published, hidden): (Vec<_>, Vec<_>) = self
            .catalog
            .read()
            .sources
            .into_values()
            .partition(|source| source.enabled && source.policy.spotlight);
        for source in hidden {
            let _ = self
                .platform
                .call("spotlight.remove", json!({"sourceId":source.id}))
                .await;
        }
        if published.is_empty() {
            return Ok(());
        }
        let batched = match self.platform.call("capabilities", json!({})).await {
            Ok(value) => value["capabilities"]
                .as_array()
                .is_some_and(|names| names.iter().any(|name| name == SPOTLIGHT_BATCHES)),
            Err(error) => {
                tracing::warn!(code=%error.code,"Spotlight publication waits for the platform host");
                return Ok(());
            }
        };
        for source in published {
            match self.published(&source.id, None).await {
                Ok(value) => {
                    let records = value["records"].as_array().map_or(&[][..], Vec::as_slice);
                    if let Err(error) = self.replace_spotlight(&source.id, records, batched).await {
                        tracing::warn!(code=%error.code,source=%source.id,"Spotlight publication failed; existing items retained");
                    }
                }
                Err(error) => {
                    tracing::debug!(code=%error.code,"Spotlight inventory will retry; existing donations retained");
                }
            }
        }
        Ok(())
    }

    pub(crate) async fn reconcile_restricted_records(&self) -> Result<()> {
        if self.settings().cloud_embedding.is_none() {
            return Ok(());
        }
        let data = self.catalog.read();
        let mut moves: Vec<Value> = vec![];
        // Before cutover the old profile still owns a moving source's records.
        // The move deletes those originals only at cutover, and cancellation
        // needs them, so this check leaves them in place.
        let before_cutover = |id: &str| {
            data.migrations
                .get(id)
                .is_some_and(|m| matches!(m.stage.as_str(), "prepared" | "snapshotted"))
        };
        for source in data
            .sources
            .values()
            .filter(|s| native_source(&s.plugin_id) && !before_cutover(&s.id))
        {
            for record in self.raw_source("cloud", &source.id)? {
                let Some(id) = record["id"].as_str() else {
                    continue;
                };
                let external = id.strip_prefix(&format!("{}:", source.id)).unwrap_or(id);
                let reference = RecordRef {
                    source_id: source.id.clone(),
                    external_id: external.into(),
                };
                // A paused owner still publishes its raw archive, and a record
                // whose placement cannot be resolved keeps the fence closed.
                if self.catalog.placement_policy(&reference)?.local_embedding {
                    moves.push(record);
                }
            }
        }
        if moves.is_empty() {
            return Ok(());
        }
        if !data.cloud_fenced {
            self.fence_cloud().await?;
        }
        let local = self.engine("local").await?;
        let cloud = self.engine("cloud").await?;
        let ids = moves
            .iter()
            .filter_map(|r| r["id"].as_str().map(str::to_owned))
            .collect();
        // Persist the destination before removing its old placement. The same
        // raw records make this replay safe after either write.
        self.write_raw(&local, moves, vec![]).await?;
        self.write_raw(&cloud, vec![], ids).await?;
        Ok(())
    }
}

fn spotlight_visible(source: &SourceConfiguration) -> bool {
    source.enabled && source.policy.spotlight
}

/// A source that leaves Spotlight keeps a durable removal marker until the
/// host confirms the deletion, so maintenance retries it even while a move of
/// that source stays blocked. A source that returns to Spotlight drops it.
fn mark_spotlight(data: &mut catalog::CatalogData, was_visible: bool, next: &SourceConfiguration) {
    if spotlight_visible(next) {
        data.spotlight_removals.remove(&next.id);
    } else if was_visible {
        data.spotlight_removals.insert(next.id.clone());
    }
}

pub(super) fn personal_target() -> Result<crate::ingest::plugin::Target> {
    crate::ingest::plugin::IndexRegistry::from_config(&[crate::config::IndexConfig {
        id: "personal".into(),
        connector: "document".into(),
        metadata_indexes: vec![],
    }])
    .and_then(|registry| registry.target("personal"))
    .map_err(|e| ServiceError::internal(e.to_string()))
}

/// The newest record link the service opens: version 2 names the record by
/// its base64url external ID for `GET /v1/records/{sourceId}/{id}`. A host
/// makes version 2 links only for a service that sends this.
const SPOTLIGHT_LINK_VERSION: u64 = 2;
/// Host capability for batched inventories of one generation.
const SPOTLIGHT_BATCHES: &str = "spotlight.batches";
const SPOTLIGHT_BATCH_RECORDS: usize = 1000;
/// Record bytes per batch; the request envelope adds well under the margin
/// between this and the host's frame limit.
const SPOTLIGHT_BATCH_BYTES: usize = 8 << 20;
/// Record bytes for a host without batches. Its frame limit is 64 MiB.
const SPOTLIGHT_LEGACY_BYTES: usize = (64 << 20) - (1 << 20);
const SPOTLIGHT_TEXT_BYTES: usize = 1 << 20;
const SPOTLIGHT_TITLE_BYTES: usize = 4 << 10;

fn truncate(text: &str, bytes: usize) -> &str {
    let mut end = bytes.min(text.len());
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}

/// Splits the projected inventory so that each serialized batch stays within
/// `limit` bytes of records and `count` records. An empty inventory is one
/// empty batch. A record that cannot fit alone is left out and logged.
fn spotlight_batches(
    source_id: &str,
    records: &[Value],
    limit: usize,
    count: usize,
) -> Result<Vec<Vec<Value>>> {
    let mut batches: Vec<Vec<Value>> = vec![vec![]];
    let mut bytes = 0;
    let mut skipped_ids = 0;
    let prefix = format!("{source_id}:");
    for record in records {
        let id = record["id"]
            .as_str()
            .map(|id| id.strip_prefix(&prefix).unwrap_or(id))
            .filter(|id| !id.trim().is_empty());
        let Some(id) = id else {
            skipped_ids += 1;
            continue;
        };
        let record = json!({
            "id": id,
            "title": truncate(record["title"].as_str().unwrap_or_default(), SPOTLIGHT_TITLE_BYTES),
            "searchableText": truncate(record["searchableText"].as_str().unwrap_or_default(), SPOTLIGHT_TEXT_BYTES),
        });
        let size = serde_json::to_vec(&record)?.len() + 1;
        if size > limit {
            tracing::warn!(source=%source_id,"A Spotlight record exceeds the host request limit and is left out");
            continue;
        }
        let full = batches.last().is_some_and(|batch| {
            !batch.is_empty() && (batch.len() == count || bytes + size > limit)
        });
        if full {
            batches.push(vec![]);
            bytes = 0;
        }
        bytes += size;
        if let Some(batch) = batches.last_mut() {
            batch.push(record);
        }
    }
    if skipped_ids > 0 {
        tracing::warn!(source = %source_id, skipped_ids, "Spotlight skipped records without an openable ID");
    }
    Ok(batches)
}

const WRITE_PAGE_RECORDS: usize = 500;
const WRITE_PAGE_BYTES: usize = 4 << 20;

fn write_pages(upsert: Vec<Value>, delete: Vec<String>) -> Result<Vec<Value>> {
    let size = |value: &Value| serde_json::to_vec(value).map(|bytes| bytes.len() + 1);
    let deletes = delete.into_iter().map(Value::String).collect::<Vec<_>>();
    let mut total = 0;
    for value in deletes.iter().chain(&upsert) {
        let bytes = size(value)?;
        if bytes > super::engine::WORKER_BODY_BYTES - 1024 {
            return Err(ServiceError::invalid(
                "A record exceeds the engine write limit",
            ));
        }
        total += bytes;
    }
    if deletes.len() + upsert.len() <= WRITE_PAGE_RECORDS && total <= WRITE_PAGE_BYTES {
        if deletes.is_empty() && upsert.is_empty() {
            return Ok(vec![]);
        }
        return Ok(vec![json!({"upsert":upsert,"delete":deletes})]);
    }
    let mut pages = vec![];
    for (field, values) in [("delete", deletes), ("upsert", upsert)] {
        let mut page = vec![];
        let mut bytes = 0;
        for value in values {
            let next = size(&value)?;
            if !page.is_empty()
                && (page.len() == WRITE_PAGE_RECORDS || bytes + next > WRITE_PAGE_BYTES)
            {
                pages.push(json!({ field: std::mem::take(&mut page) }));
                bytes = 0;
            }
            bytes += next;
            page.push(value);
        }
        if !page.is_empty() {
            pages.push(json!({ field: page }));
        }
    }
    Ok(pages)
}

/// Rejects every record the engine would reject, before any page is sent.
/// A rejection after an earlier page committed would leave a partial write.
fn validate_batch(source: &SourceConfiguration, batch: &RecordBatch) -> Result<()> {
    if batch.upsert.len() + batch.delete.len() > 1000 {
        return Err(ServiceError::invalid(
            "Record batches are limited to 1000 entries",
        ));
    }
    let valid_id =
        |id: &str| !id.trim().is_empty() && id.len() <= 1024 && !id.chars().any(char::is_control);
    // Records stored before this check may have IDs it rejects, such as
    // whitespace-only ones, and stay deletable one by one.
    let deletable = |id: &str| id.len() <= 1024;
    if batch
        .upsert
        .iter()
        .any(|record| !valid_id(&record.id) || record.content.trim().is_empty())
        || !batch.delete.iter().all(|id| deletable(id))
    {
        return Err(ServiceError::invalid(
            "Records need a valid id and nonempty content",
        ));
    }
    let target = personal_target()?;
    for record in &batch.upsert {
        let id = canonical_id(&RecordRef {
            source_id: source.id.clone(),
            external_id: record.id.clone(),
        });
        target
            .plugin()
            .validate_record(&id, &worker_record(source, record))
            .map_err(|e| ServiceError::invalid(format!("Record {}: {e}", record.id)))?;
    }
    Ok(())
}

/// The raw record the worker receives. The service owns `source_id` and
/// `source_kind`, so they replace any caller values.
fn worker_record(
    source: &SourceConfiguration,
    record: &Document,
) -> serde_json::Map<String, Value> {
    let id = canonical_id(&RecordRef {
        source_id: source.id.clone(),
        external_id: record.id.clone(),
    });
    let mut metadata = record.metadata.clone();
    metadata.insert("source_id".into(), json!(source.id));
    metadata.insert("source_kind".into(), json!(source.plugin_id));
    serde_json::Map::from_iter([
        ("id".to_string(), json!(id)),
        ("title".to_string(), json!(record.title)),
        ("content".to_string(), json!(record.content)),
        ("metadata".to_string(), json!(metadata)),
    ])
}

pub(crate) fn encode(value: &str) -> String {
    reqwest::Url::parse("http://local/")
        .unwrap()
        .query_pairs_mut()
        .append_pair("v", value)
        .finish()
        .query()
        .unwrap()[2..]
        .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spotlight_batches_send_only_host_fields_within_the_frame_limit() {
        assert_eq!(
            spotlight_batches("notes", &[], SPOTLIGHT_BATCH_BYTES, SPOTLIGHT_BATCH_RECORDS)
                .unwrap(),
            vec![Vec::<Value>::new()]
        );
        let text = "é".repeat(SPOTLIGHT_TEXT_BYTES);
        let mut records = (0..20)
            .map(|i| json!({"id":format!("notes:a:{i}"),"title":"t".repeat(SPOTLIGHT_TITLE_BYTES * 2),"searchableText":text,"metadata":{"large":"m".repeat(9 << 20)},"contentHash":"h"}))
            .collect::<Vec<_>>();
        records.push(json!({"id":"x".repeat(SPOTLIGHT_BATCH_BYTES),"searchableText":""}));
        let batches = spotlight_batches(
            "notes",
            &records,
            SPOTLIGHT_BATCH_BYTES,
            SPOTLIGHT_BATCH_RECORDS,
        )
        .unwrap();
        assert!(batches.len() > 1);
        assert_eq!(batches.iter().map(Vec::len).sum::<usize>(), 20);
        for batch in &batches {
            let request =
                json!({"sourceId":"notes","records":batch,"generation":"g","index":0,"last":false});
            assert!(serde_json::to_vec(&request).unwrap().len() <= SPOTLIGHT_BATCH_BYTES + 1024);
            for record in batch {
                let fields = record
                    .as_object()
                    .unwrap()
                    .keys()
                    .cloned()
                    .collect::<Vec<_>>();
                assert_eq!(fields, ["id", "searchableText", "title"]);
                assert!(record["id"].as_str().unwrap().starts_with("a:"));
                assert!(record["title"].as_str().unwrap().len() <= SPOTLIGHT_TITLE_BYTES);
            }
        }
    }

    #[test]
    fn spotlight_keeps_valid_records_when_an_old_external_id_is_empty() {
        let records = [
            json!({"id":"notes:", "title":"Old item"}),
            json!({"id":"notes:..", "title":""}),
        ];
        for limit in [SPOTLIGHT_BATCH_RECORDS, usize::MAX] {
            let batches =
                spotlight_batches("notes", &records, SPOTLIGHT_BATCH_BYTES, limit).unwrap();
            assert_eq!(
                batches,
                vec![vec![json!({"id":"..","title":"","searchableText":""})]]
            );
        }
    }

    #[test]
    fn a_host_without_batches_gets_one_request_for_many_short_records() {
        let records = (0..SPOTLIGHT_BATCH_RECORDS + 1)
            .map(|i| json!({"id":format!("notes:{i}"),"title":"t","searchableText":"x"}))
            .collect::<Vec<_>>();
        let legacy =
            spotlight_batches("notes", &records, SPOTLIGHT_LEGACY_BYTES, usize::MAX).unwrap();
        assert_eq!(legacy.len(), 1);
        assert_eq!(legacy[0].len(), SPOTLIGHT_BATCH_RECORDS + 1);
        let batched = spotlight_batches(
            "notes",
            &records,
            SPOTLIGHT_BATCH_BYTES,
            SPOTLIGHT_BATCH_RECORDS,
        )
        .unwrap();
        assert_eq!(batched.len(), 2);
    }

    #[test]
    fn write_pages_bound_bytes_and_keep_deletes_first() {
        assert!(write_pages(vec![], vec![]).unwrap().is_empty());
        let small = write_pages(vec![json!({"id":"a"})], vec!["b".into()]).unwrap();
        assert_eq!(small, [json!({"upsert":[{"id":"a"}],"delete":["b"]})]);
        let large = |id: &str| json!({"id":id,"content":"x".repeat(WRITE_PAGE_BYTES / 2)});
        let pages =
            write_pages(vec![large("a"), large("b"), large("c")], vec!["d".into()]).unwrap();
        assert_eq!(pages.len(), 4);
        assert_eq!(pages[0], json!({"delete":["d"]}));
        assert!(pages[1..]
            .iter()
            .all(|page| page["upsert"].as_array().unwrap().len() == 1));
        let many = (0..WRITE_PAGE_RECORDS + 1).map(|i| i.to_string()).collect();
        assert_eq!(write_pages(vec![], many).unwrap().len(), 2);
        let oversized =
            json!({"id":"a","content":"x".repeat(super::super::engine::WORKER_BODY_BYTES)});
        assert_eq!(
            write_pages(vec![oversized], vec![]).unwrap_err().code,
            "invalidRequest"
        );
    }
}
