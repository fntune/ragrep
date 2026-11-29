//! Quiescent source snapshots for migration and archival export.

use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::Host;
use crate::serve::AppState;

const RETENTION: Duration = Duration::from_secs(600);
const MAX_SNAPSHOTS: usize = 16;

pub(super) struct Snapshot {
    source_id: String,
    index_id: String,
    records: Arc<Vec<Value>>,
    created: Instant,
}

#[derive(Serialize, Deserialize)]
struct Cursor {
    snapshot_id: String,
    offset: usize,
}

impl Host {
    /// Disable and drain the source before exposing an immutable raw snapshot.
    /// This is a writer fence, not a model-egress fence: the parent must revoke
    /// its provider gateway before a restrictive policy migration.
    pub async fn suspend(state: Arc<AppState>, id: String, limit: usize) -> Result<Value> {
        let revision = {
            let mut store = state
                .sources
                .store
                .lock()
                .map_err(|_| anyhow::anyhow!("source store lock poisoned"))?;
            let source = store.sources.get_mut(&id).context("source not found")?;
            source.settings.enabled = false;
            source.status.enabled = false;
            source.revision += 1;
            let revision = source.revision;
            state.sources.save_store(&store)?;
            revision
        };
        state.sources.cancel(&id);
        tokio::time::timeout(Duration::from_secs(30), async {
            loop {
                let running = state
                    .sources
                    .running
                    .lock()
                    .map_err(|_| anyhow::anyhow!("source worker lock poisoned"))?
                    .contains_key(&id);
                if !running {
                    return Ok::<_, anyhow::Error>(());
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .context("source suspension timed out")??;

        tokio::task::spawn_blocking(move || {
            let mut store = state
                .sources
                .store
                .lock()
                .map_err(|_| anyhow::anyhow!("source store lock poisoned"))?;
            let source = store.sources.get(&id).context("source not found")?;
            if source.revision != revision || source.settings.enabled {
                bail!("source configuration changed during suspension");
            }
            // Complete any already journaled raw transaction while holding the
            // same source lock used by stage/refresh. No future replay can then
            // change the captured canonical inventory.
            state.sources.apply_locked(&state, &mut store, &id)?;
            let source = store.sources.get(&id).context("source not found")?;
            let index_id = source.status.index_id.clone();
            let target = state.engine.registry().target(&index_id)?;
            let (all, skipped) = crate::ingest::records::list(
                &state.engine.config().raw_dir(),
                &target,
                &crate::ingest::plugin::ListFilter::default(),
            )?;
            if skipped != 0 {
                bail!("cannot snapshot an incomplete raw inventory");
            }
            let mut records: Vec<Value> = all
                .into_iter()
                .filter(|record| {
                    record
                        .pointer("/metadata/source_id")
                        .and_then(Value::as_str)
                        == Some(id.as_str())
                })
                .collect();
            records.sort_by(|a, b| a["id"].as_str().cmp(&b["id"].as_str()));
            drop(store);
            let snapshot_id = uuid::Uuid::new_v4().to_string();
            let mut snapshots = state
                .sources
                .snapshots
                .lock()
                .map_err(|_| anyhow::anyhow!("source snapshot lock poisoned"))?;
            snapshots.retain(|_, snapshot| snapshot.created.elapsed() < RETENTION);
            if snapshots.len() >= MAX_SNAPSHOTS {
                if let Some(oldest) = snapshots
                    .iter()
                    .min_by_key(|(_, snapshot)| snapshot.created)
                    .map(|(id, _)| id.clone())
                {
                    snapshots.remove(&oldest);
                }
            }
            snapshots.insert(
                snapshot_id.clone(),
                Snapshot {
                    source_id: id.clone(),
                    index_id,
                    records: Arc::new(records),
                    created: Instant::now(),
                },
            );
            drop(snapshots);
            state
                .sources
                .export_snapshot(&id, &snapshot_id, None, limit)
        })
        .await?
    }

    pub fn export_snapshot(
        &self,
        source_id: &str,
        snapshot_id: &str,
        cursor: Option<&str>,
        limit: usize,
    ) -> Result<Value> {
        let offset = if let Some(encoded) = cursor {
            if encoded.len() > 1024 {
                bail!("invalid snapshot cursor");
            }
            let bytes = URL_SAFE_NO_PAD
                .decode(encoded)
                .context("invalid snapshot cursor")?;
            let cursor: Cursor =
                serde_json::from_slice(&bytes).context("invalid snapshot cursor")?;
            if cursor.snapshot_id != snapshot_id {
                bail!("invalid snapshot cursor: snapshot mismatch");
            }
            cursor.offset
        } else {
            0
        };
        let snapshots = self
            .snapshots
            .lock()
            .map_err(|_| anyhow::anyhow!("source snapshot lock poisoned"))?;
        let snapshot = snapshots
            .get(snapshot_id)
            .filter(|snapshot| snapshot.created.elapsed() < RETENTION)
            .context("gone: source snapshot expired; suspend again")?;
        if snapshot.source_id != source_id {
            bail!("invalid snapshot source");
        }
        if offset > snapshot.records.len() {
            bail!("invalid snapshot cursor offset");
        }
        let end = offset
            .saturating_add(limit.clamp(1, 1000))
            .min(snapshot.records.len());
        let next_cursor = if end < snapshot.records.len() {
            Some(URL_SAFE_NO_PAD.encode(serde_json::to_vec(&Cursor {
                snapshot_id: snapshot_id.into(),
                offset: end,
            })?))
        } else {
            None
        };
        Ok(
            json!({"snapshot_id":snapshot_id,"source_id":source_id,"index_id":snapshot.index_id,
            "records":snapshot.records[offset..end],"count":snapshot.records.len(),"next_cursor":next_cursor}),
        )
    }
}
