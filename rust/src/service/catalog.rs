//! Durable application ownership, separate from engine checkpoints/index files.
use super::{
    error::{Result, ServiceError},
    storage,
    types::*,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    path::PathBuf,
    sync::Mutex,
};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct RecordPolicy {
    pub local_embedding: bool,
    pub cloud_context: bool,
    pub spotlight: bool,
    pub lineage: Vec<RecordRef>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LearnedJudgment {
    pub query: String,
    pub record: RecordRef,
    pub revision: String,
    pub verdict: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Mutation {
    fingerprint: String,
    result: Option<WriteOutcome>,
    #[serde(default)]
    pub pending: Option<PendingWrite>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(untagged)]
pub(super) enum WriteOutcome {
    Receipt(WriteReceipt),
    Incomplete(WriteStatus),
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) enum WriteStatus {
    Retryable,
    Abandoned,
}

impl Mutation {
    pub(super) fn settle(&mut self, outcome: WriteOutcome) -> Option<PendingWrite> {
        self.result = Some(outcome);
        self.pending.take()
    }

    fn replay(&self, fingerprint: &str) -> Result<Option<WriteReceipt>> {
        if self.fingerprint != fingerprint {
            return Err(ServiceError::new(
                "conflict",
                "Idempotency key already used for another request",
            ));
        }
        match &self.result {
            Some(WriteOutcome::Receipt(receipt)) => Ok(Some(receipt.clone())),
            Some(WriteOutcome::Incomplete(WriteStatus::Retryable)) => Ok(None),
            None if self.pending.is_some() => Ok(None),
            // An older service left both fields empty for abandoned writes.
            None | Some(WriteOutcome::Incomplete(WriteStatus::Abandoned)) => {
                Err(ServiceError::new(
                    "conflict",
                    "Record write was abandoned or has an unknown outcome and may have applied in part. Use a new idempotency key for a new write",
                ))
            }
        }
    }
}

/// A record write that may have reached a worker without its receipt.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PendingWrite {
    pub source_id: String,
    pub file: PathBuf,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Migration {
    pub source_id: String,
    pub from: String,
    pub to: String,
    pub stage: String,
    pub snapshot_file: Option<String>,
    pub desired: SourceConfiguration,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct CatalogData {
    pub revision: u64,
    pub cloud_fenced: bool,
    pub settings: Settings,
    /// Counts committed settings writes; clients compare it, not documents.
    pub settings_revision: u64,
    pub sources: BTreeMap<String, SourceConfiguration>,
    pub overrides: BTreeMap<String, RecordPolicy>,
    pub feedback: Vec<LearnedJudgment>,
    pub mutations: BTreeMap<String, Mutation>,
    pub migrations: BTreeMap<String, Migration>,
    pub source_deletions: BTreeMap<String, BTreeSet<String>>,
    pub forgotten: BTreeMap<String, Vec<String>>,
    /// Removed, paused or opted-out sources whose Spotlight items the host has
    /// not yet deleted.
    pub spotlight_removals: BTreeSet<String>,
    /// Credential reference -> the only origin that may receive its key.
    pub credential_origins: BTreeMap<String, String>,
}

pub struct Catalog {
    path: PathBuf,
    data: Mutex<CatalogData>,
}

impl Catalog {
    pub fn open(path: PathBuf) -> Result<Self> {
        let data = if path.exists() {
            serde_json::from_slice(&std::fs::read(&path)?)?
        } else {
            CatalogData::default()
        };
        Ok(Self {
            path,
            data: Mutex::new(data),
        })
    }

    pub fn read(&self) -> CatalogData {
        self.data.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// The model cancellation loop only needs these admission fields, not a
    /// clone of every saved record and mutation journal entry on each tick.
    pub(crate) fn dispatch_state(&self) -> (u64, bool) {
        let data = self.data.lock().unwrap_or_else(|e| e.into_inner());
        (data.revision, data.cloud_fenced)
    }

    pub fn transact<T>(&self, change: impl FnOnce(&mut CatalogData) -> Result<T>) -> Result<T> {
        let mut guard = self
            .data
            .lock()
            .map_err(|_| ServiceError::internal("Catalog lock unavailable"))?;
        let mut next = guard.clone();
        let value = change(&mut next)?;
        storage::save(&self.path, &next)?;
        *guard = next;
        Ok(value)
    }

    pub fn settings(&self) -> SettingsDocument {
        let data = self.data.lock().unwrap_or_else(|e| e.into_inner());
        SettingsDocument {
            settings: data.settings.clone(),
            revision: data.settings_revision,
        }
    }

    pub fn source(&self, id: &str) -> Result<SourceConfiguration> {
        self.data
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .sources
            .get(id)
            .cloned()
            .ok_or_else(|| ServiceError::new("notFound", "Source not found"))
    }

    pub(crate) fn source_summaries(&self) -> SourceSummaries {
        let data = self.data.lock().unwrap_or_else(|e| e.into_inner());
        SourceSummaries {
            catalog_revision: data.revision,
            sources: data
                .sources
                .values()
                .map(|source| SourceSummary {
                    id: source.id.clone(),
                    name: source.name.clone(),
                    enabled: source.enabled,
                    policy: source.policy.clone(),
                })
                .collect(),
        }
    }

    pub(crate) fn source_is_migrating(&self, id: &str) -> bool {
        self.data
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .migrations
            .contains_key(id)
    }

    pub fn selected(&self, ids: Option<&[String]>) -> Result<Vec<SourceConfiguration>> {
        let data = self.read();
        if let Some(ids) = ids {
            for id in ids {
                if !data.sources.contains_key(id) {
                    return Err(ServiceError::new(
                        "invalidScope",
                        format!("Unknown source: {id}"),
                    ));
                }
            }
        }
        Ok(data
            .sources
            .values()
            .filter(|source| source.enabled && ids.is_none_or(|ids| ids.contains(&source.id)))
            .cloned()
            .collect())
    }

    pub fn has_local_records(&self, source_id: &str) -> bool {
        let data = self.read();
        let prefix = format!("{}:{}", source_id.len(), source_id);
        data.overrides.keys().any(|key| {
            key.strip_prefix(&prefix).is_some_and(|external_id| {
                effective_policy(
                    &data,
                    &RecordRef {
                        source_id: source_id.into(),
                        external_id: external_id.into(),
                    },
                )
                .is_ok_and(|policy| policy.local_embedding)
            })
        })
    }

    pub(crate) fn key_origin(&self, reference: &str) -> Option<String> {
        self.data
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .credential_origins
            .get(reference)
            .cloned()
    }

    pub fn record_policy(&self, record: &RecordRef) -> Result<RecordPolicy> {
        effective_policy(&self.read(), record)
    }

    pub(crate) fn placement_policy(&self, record: &RecordRef) -> Result<RecordPolicy> {
        // Pausing a source hides it from retrieval, but its archive still needs
        // its full saved and inherited ceilings when changing storage profiles.
        effective_policy_for(&self.read(), record, true)
    }

    pub(super) fn mutation_receipt(
        &self,
        key: &str,
        fingerprint: &str,
    ) -> Result<Option<WriteReceipt>> {
        let data = self.data.lock().unwrap_or_else(|e| e.into_inner());
        match data.mutations.get(key) {
            Some(entry) => entry.replay(fingerprint),
            None => Ok(None),
        }
    }

    pub(super) fn journal_write(
        &self,
        key: &str,
        fingerprint: String,
        pending: PendingWrite,
    ) -> Result<()> {
        self.transact(|data| {
            data.mutations.insert(
                key.into(),
                Mutation {
                    fingerprint,
                    result: None,
                    pending: Some(pending),
                },
            );
            Ok(())
        })
    }

    pub(super) fn finish_mutation(&self, key: &str, outcome: WriteOutcome) -> Result<()> {
        let pending = self.transact(|data| {
            let entry = data
                .mutations
                .get_mut(key)
                .ok_or_else(|| ServiceError::internal("Missing mutation journal"))?;
            Ok(entry.settle(outcome))
        })?;
        if let Some(pending) = pending {
            let _ = std::fs::remove_file(pending.file);
        }
        Ok(())
    }

    /// Unfinished writes in key order; each source has at most one, because a
    /// write recovers its source's unfinished write before it begins.
    pub(crate) fn pending_writes(&self, source_id: Option<&str>) -> Vec<(String, PendingWrite)> {
        let data = self.data.lock().unwrap_or_else(|e| e.into_inner());
        data.mutations
            .iter()
            .filter_map(|(key, m)| Some((key.clone(), m.pending.clone()?)))
            .filter(|(_, p)| source_id.is_none_or(|id| p.source_id == id))
            .collect()
    }
}

pub fn record_key(record: &RecordRef) -> String {
    // Length prefix makes upstream ':' characters unambiguous.
    format!(
        "{}:{}{}",
        record.source_id.len(),
        record.source_id,
        record.external_id
    )
}

fn effective_policy(data: &CatalogData, record: &RecordRef) -> Result<RecordPolicy> {
    effective_policy_for(data, record, false)
}

fn effective_policy_for(
    data: &CatalogData,
    record: &RecordRef,
    include_disabled_owner: bool,
) -> Result<RecordPolicy> {
    // A durable migration changes permission immediately. Retrieval ownership
    // remains on the old generation until cutover, but cannot retain an older,
    // more permissive policy while destination publication is pending.
    let configured_source = |id: &str| {
        data.migrations
            .get(id)
            .map(|m| &m.desired)
            .or_else(|| data.sources.get(id))
    };
    let source = configured_source(&record.source_id)
        .filter(|s| s.enabled || include_disabled_owner)
        .ok_or_else(|| ServiceError::new("policyChanged", "This source is no longer available"))?;
    if data
        .forgotten
        .get(&record.source_id)
        .is_some_and(|ids| ids.contains(&record.external_id))
    {
        return Err(ServiceError::new(
            "policyChanged",
            "This record was forgotten",
        ));
    }
    let mut policy = RecordPolicy {
        local_embedding: source.profile == "local",
        cloud_context: source.policy.cloud_context,
        spotlight: source.policy.spotlight,
        lineage: vec![],
    };
    if let Some(ceiling) = data.overrides.get(&record_key(record)) {
        policy.local_embedding |= ceiling.local_embedding;
        policy.cloud_context &= ceiling.cloud_context;
        policy.spotlight &= ceiling.spotlight;
        policy.lineage = ceiling.lineage.clone();
        // Saved notes outlive a removed source, but missing lineage cannot
        // authorize new remote processing or publication.
        let mut pending = ceiling.lineage.clone();
        let mut visited = std::collections::BTreeSet::new();
        visited.insert(record.clone());
        while let Some(ancestor) = pending.pop() {
            if !visited.insert(ancestor.clone()) {
                continue;
            }
            if visited.len() > 1024 {
                return Err(ServiceError::new(
                    "policyChanged",
                    "Record lineage exceeds the supported bound",
                ));
            }
            let forgotten = data
                .forgotten
                .get(&ancestor.source_id)
                .is_some_and(|ids| ids.contains(&ancestor.external_id));
            if let Some(origin) =
                configured_source(&ancestor.source_id).filter(|s| s.enabled && !forgotten)
            {
                policy.local_embedding |= origin.profile == "local";
                policy.cloud_context &= origin.policy.cloud_context;
                policy.spotlight &= origin.policy.spotlight;
                if let Some(ancestor_policy) = data.overrides.get(&record_key(&ancestor)) {
                    policy.local_embedding |= ancestor_policy.local_embedding;
                    policy.cloud_context &= ancestor_policy.cloud_context;
                    policy.spotlight &= ancestor_policy.spotlight;
                    pending.extend(ancestor_policy.lineage.iter().cloned());
                }
            } else {
                policy.local_embedding = true;
                policy.cloud_context = false;
                policy.spotlight = false;
            }
        }
    }
    Ok(policy)
}

pub fn validate_source(source: &SourceConfiguration) -> Result<()> {
    crate::ingest::plugin::validate_index_id(&source.id)
        .map_err(|e| ServiceError::invalid(e.to_string()))?;
    if !matches!(source.profile.as_str(), "local" | "cloud") {
        return Err(ServiceError::invalid("profile must be local or cloud"));
    }
    if source.name.trim().is_empty() || !source.config.is_object() {
        return Err(ServiceError::invalid(
            "Source name and object config are required",
        ));
    }
    if !(1_000..=604_800_000).contains(&source.sync_interval_ms) {
        return Err(ServiceError::invalid(
            "syncIntervalMs must be between 1000 and 604800000",
        ));
    }
    reject_secrets(&source.config)?;
    Ok(())
}

fn reject_secrets(value: &Value) -> Result<()> {
    if let Some(map) = value.as_object() {
        for (key, value) in map {
            let key = key.to_ascii_lowercase().replace(['_', '-'], "");
            if matches!(
                key.as_str(),
                "token"
                    | "accesstoken"
                    | "refreshtoken"
                    | "apikey"
                    | "password"
                    | "secret"
                    | "clientsecret"
            ) {
                return Err(ServiceError::invalid(
                    "Secrets must use credentialRef, not source config",
                ));
            }
            reject_secrets(value)?;
        }
    } else if let Some(items) = value.as_array() {
        for value in items {
            reject_secrets(value)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn source(id: &str, profile: &str) -> SourceConfiguration {
        SourceConfiguration {
            id: id.into(),
            name: id.into(),
            plugin_id: "records".into(),
            profile: profile.into(),
            enabled: true,
            config: serde_json::json!({}),
            credential_ref: None,
            sync_interval_ms: 60_000,
            policy: SourcePolicy {
                cloud_context: true,
                spotlight: true,
            },
        }
    }
    #[test]
    fn empty_scope_is_empty_and_mutations_survive_restart() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("catalog.json");
        let catalog = Catalog::open(path.clone()).unwrap();
        catalog
            .transact(|d| {
                d.sources.insert("a".into(), source("a", "local"));
                d.mutations.insert(
                    "legacy".into(),
                    Mutation {
                        fingerprint: "fingerprint".into(),
                        result: None,
                        pending: None,
                    },
                );
                Ok(())
            })
            .unwrap();
        assert!(catalog.selected(Some(&[])).unwrap().is_empty());
        for key in ["written", "abandoned", "retryable"] {
            catalog
                .journal_write(
                    key,
                    "fingerprint".into(),
                    PendingWrite {
                        source_id: "a".into(),
                        file: temp.path().join(key),
                    },
                )
                .unwrap();
        }
        catalog
            .finish_mutation(
                "written",
                WriteOutcome::Receipt(WriteReceipt {
                    source_id: "a".into(),
                    pending: true,
                    publish_sequence: 42,
                    readiness_url: "/v1/readiness/a".into(),
                }),
            )
            .unwrap();
        catalog
            .finish_mutation(
                "abandoned",
                WriteOutcome::Incomplete(WriteStatus::Abandoned),
            )
            .unwrap();
        catalog
            .finish_mutation(
                "retryable",
                WriteOutcome::Incomplete(WriteStatus::Retryable),
            )
            .unwrap();
        let reopened = Catalog::open(path).unwrap();
        assert_eq!(
            reopened
                .mutation_receipt("written", "fingerprint")
                .unwrap()
                .unwrap()
                .publish_sequence,
            42
        );
        for (key, fingerprint) in [
            ("written", "different"),
            ("abandoned", "fingerprint"),
            ("legacy", "fingerprint"),
        ] {
            assert_eq!(
                reopened
                    .mutation_receipt(key, fingerprint)
                    .unwrap_err()
                    .code,
                "conflict"
            );
        }
        assert!(reopened
            .mutation_receipt("retryable", "fingerprint")
            .unwrap()
            .is_none());
    }
    #[test]
    fn derived_policy_tightens_with_ancestor_and_never_elevates() {
        let mut data = CatalogData::default();
        data.sources
            .insert("origin".into(), source("origin", "local"));
        data.sources
            .insert("notes".into(), source("notes", "cloud"));
        let record = RecordRef {
            source_id: "notes".into(),
            external_id: "n".into(),
        };
        data.overrides.insert(
            record_key(&record),
            RecordPolicy {
                local_embedding: false,
                cloud_context: true,
                spotlight: true,
                lineage: vec![RecordRef {
                    source_id: "origin".into(),
                    external_id: "a".into(),
                }],
            },
        );
        assert!(effective_policy(&data, &record).unwrap().local_embedding);
        data.sources.remove("origin");
        let policy = effective_policy(&data, &record).unwrap();
        assert!(!policy.cloud_context && !policy.spotlight && policy.local_embedding);
    }
}
