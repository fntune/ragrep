//! Named-index records stored as raw JSONL.
//!
//! Applications own upstream sync. This module owns raw record files so
//! HTTP writes and scoped ingest mutate the same per-index data that plugins
//! normalize into indexable documents.

use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};
use fs2::FileExt;
use serde_json::{Map, Value};

use crate::ingest::plugin::{IndexRegistry, ListFilter, Plugin, Scope, Target};
use crate::ingest::Source;
use crate::models::Document;

const LOCK_FILE: &str = ".records.lock";
const RECORDS_FILE: &str = "records.jsonl";
const PUBLICATION_FILE: &str = ".publish-pending";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WriteResult {
    pub changed: bool,
    pub upserted: usize,
    pub deleted: usize,
    pub unchanged: usize,
    pub total_records: usize,
    /// Lines in the on-disk file skipped as unparseable/unkeyable while reading
    /// the existing records. Surfaced so a poison line dropped from the index is
    /// observable at the API, not only in a per-replica log line.
    pub skipped: usize,
}

pub fn list(raw_dir: &Path, target: &Target, filter: &ListFilter) -> Result<(Vec<Value>, usize)> {
    let _lock = lock(raw_dir)?;
    let (records, skipped) = read_records(raw_dir, target)?;
    let out = records
        .into_values()
        .filter(|record| target.plugin().matches_list_filter(record, filter))
        .collect();
    Ok((out, skipped))
}

pub fn fetch(raw_dir: &Path, target: &Target, id: &str) -> Result<Option<Value>> {
    let id = normalize_id(id)?;
    let _lock = lock(raw_dir)?;
    let (records, _skipped) = read_records(raw_dir, target)?;
    Ok(records.get(&id).cloned())
}

pub fn upsert(raw_dir: &Path, target: &Target, id: &str, record: Value) -> Result<WriteResult> {
    apply(
        raw_dir,
        target,
        vec![record_with_path_id(target.plugin(), id, record)?],
        Vec::new(),
    )
}

pub fn delete(raw_dir: &Path, target: &Target, id: &str) -> Result<WriteResult> {
    apply(raw_dir, target, Vec::new(), vec![id.to_string()])
}

pub fn apply(
    raw_dir: &Path,
    target: &Target,
    upserts: Vec<Value>,
    deletes: Vec<String>,
) -> Result<WriteResult> {
    let _lock = lock(raw_dir)?;
    let (mut records, skipped) = read_records(raw_dir, target)?;
    let mut changed = false;
    let mut upserted = 0;
    let mut deleted = 0;
    let mut unchanged = 0;

    for raw_id in deletes {
        let id = normalize_id(&raw_id)?;
        if records.remove(&id).is_some() {
            changed = true;
            deleted += 1;
        } else {
            unchanged += 1;
        }
    }

    for record in upserts {
        let (id, record) = normalize_record(target.plugin(), None, record)?;
        if records.get(&id) == Some(&record) {
            unchanged += 1;
            continue;
        }
        records.insert(id, record);
        changed = true;
        upserted += 1;
    }

    mark_publication_locked(raw_dir, target.index_id())?;
    if changed {
        write_records(raw_dir, target, &records)?;
    }

    Ok(WriteResult {
        changed,
        upserted,
        deleted,
        unchanged,
        total_records: records.len(),
        skipped,
    })
}

pub fn normalize_scope(
    raw_dir: &Path,
    registry: &IndexRegistry,
    scope: &Scope,
) -> Result<Vec<Document>> {
    let mut docs = Vec::new();
    for target in targets(raw_dir, registry, scope)? {
        let mut unique = BTreeMap::new();
        Jsonl(raw_dir).documents(&target, &mut |doc| {
            unique.insert(doc.id.clone(), doc);
            Ok(())
        })?;
        docs.extend(unique.into_values());
    }
    Ok(docs)
}

/// The `records.jsonl` file of each index under a raw directory.
#[derive(Clone, Copy)]
pub struct Jsonl<'a>(pub &'a Path);

impl Source for Jsonl<'_> {
    fn documents(
        &self,
        target: &Target,
        emit: &mut dyn FnMut(Document) -> Result<()>,
    ) -> Result<()> {
        let path = records_path(self.0, target);
        let file = match File::open(&path) {
            Ok(file) => file,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(err) => return Err(err).with_context(|| format!("opening {}", path.display())),
        };
        // A record that fails to normalize fails the publish only when no
        // later line with the same id replaces it, as with last-wins keying.
        let mut failed: BTreeMap<String, anyhow::Error> = BTreeMap::new();
        each_record(&file, &path, target, |id, record| {
            match target.plugin().normalize_record(target, &record) {
                Ok(doc) => {
                    failed.remove(&id);
                    emit(doc)
                }
                Err(err) => {
                    failed.insert(
                        id,
                        err.context(format!(
                            "normalizing {} record in {}",
                            target.kind(),
                            target.key()
                        )),
                    );
                    Ok(())
                }
            }
        })
        .with_context(|| format!("reading records for {}", target.key()))?;
        match failed.into_values().next() {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }
}

/// Resolve the targets a scope covers. `Scope::All` enumerates registered
/// indexes that have a raw dir on disk; `Scope::Index` is the single target.
pub fn targets(raw_dir: &Path, registry: &IndexRegistry, scope: &Scope) -> Result<Vec<Target>> {
    match scope {
        Scope::All => {
            let mut out = Vec::new();
            for index_id in registry.ids() {
                if raw_dir.join(index_id).join(RECORDS_FILE).exists() {
                    out.push(registry.target(index_id)?);
                }
            }
            out.sort_by(|a, b| a.index_id().cmp(b.index_id()));
            Ok(out)
        }
        Scope::Index(target) => Ok(vec![target.clone()]),
    }
}

fn record_with_path_id(plugin: &'static Plugin, id: &str, record: Value) -> Result<Value> {
    let (_, record) = normalize_record(plugin, Some(id), record)?;
    Ok(record)
}

/// Strict normalization for the write path: derive the canonical id, fold the
/// id fields onto `plugin.id_field()`, then enforce the plugin's record
/// contract. `apply`/`upsert` funnel incoming records through here so only
/// valid records ever reach disk.
fn normalize_record(
    plugin: &'static Plugin,
    path_id: Option<&str>,
    record: Value,
) -> Result<(String, Value)> {
    let (id, record) = key_record(plugin, path_id, record)?;
    plugin.validate_record(&id, &record)?;
    Ok((id, Value::Object(record)))
}

/// Derive the canonical id and fold the plugin's id fields onto its
/// `id_field()`, without enforcing the record contract. This is the read-path
/// keying used by `read_records`: it must succeed for any record that has a
/// usable id so list/fetch/delete keep working even when the record body would
/// fail strict validation. Content-level validation belongs to the write path
/// (`normalize_record`) and to ingest normalization.
fn key_record(
    plugin: &'static Plugin,
    path_id: Option<&str>,
    record: Value,
) -> Result<(String, Map<String, Value>)> {
    let Value::Object(mut map) = record else {
        bail!("invalid {} record: expected JSON object", plugin.kind());
    };

    let body_id = plugin
        .id_fields()
        .iter()
        .filter_map(|field| {
            map.get(*field)
                .and_then(scalar_string)
                .map(|id| (*field, id))
        })
        .next();

    let id = match (path_id, body_id.as_ref()) {
        (Some(path_id), Some((_, body_id))) => {
            let path_id = normalize_id(path_id)?;
            if &path_id != body_id {
                bail!(
                    "invalid {} record id: path id {} does not match body id {}",
                    plugin.kind(),
                    path_id,
                    body_id
                );
            }
            path_id
        }
        (Some(path_id), None) => normalize_id(path_id)?,
        (None, Some((_, body_id))) => normalize_id(body_id)?,
        (None, None) => bail!(
            "invalid {} record: {} is required",
            plugin.kind(),
            plugin.id_field()
        ),
    };

    for field in plugin.id_fields() {
        if let Some(value) = map.get(*field).and_then(scalar_string) {
            if value != id {
                bail!(
                    "invalid {} record id: field {} has {}, expected {}",
                    plugin.kind(),
                    field,
                    value,
                    id
                );
            }
        }
    }

    for field in plugin.id_fields() {
        if *field != plugin.id_field() {
            map.remove(*field);
        }
    }
    map.insert(plugin.id_field().to_string(), Value::String(id.clone()));

    Ok((id, map))
}

/// Read and key every usable record from disk. Per-line failures (unreadable
/// IO aside) are skipped with a warning instead of propagating, so a single
/// poison line cannot brick list/fetch/delete or block deletion of the records
/// around it. The write path re-validates on upsert and rewrites the file,
/// which drops skipped lines as a side effect. IO errors still propagate.
///
/// Returns the kept records plus the count of skipped lines, so list/write
/// responses can report how many records were dropped rather than leaving that
/// signal to a log line on a single replica.
fn read_records(raw_dir: &Path, target: &Target) -> Result<(BTreeMap<String, Value>, usize)> {
    let path = records_path(raw_dir, target);
    if !path.exists() {
        return Ok((BTreeMap::new(), 0));
    }
    let file = File::open(&path).with_context(|| format!("opening {}", path.display()))?;
    read_snapshot(&file, &path, target, std::convert::identity)
}

/// Read one already-open raw snapshot, keeping only the fields needed by the
/// caller. Raw writes replace the file atomically, so an open descriptor sees
/// a complete snapshot even if its path is replaced during the read.
pub fn read_snapshot<T>(
    file: &File,
    path: &Path,
    target: &Target,
    project: impl Fn(Value) -> T,
) -> Result<(BTreeMap<String, T>, usize)> {
    let mut records = BTreeMap::new();
    let skipped = each_record(file, path, target, |id, record| {
        records.insert(id, project(Value::Object(record)));
        Ok(())
    })?;
    Ok((records, skipped))
}

/// Key each record line of an open snapshot in file order and pass it to `f`.
/// Returns the number of lines skipped as unparseable or unkeyable.
fn each_record(
    file: &File,
    path: &Path,
    target: &Target,
    mut f: impl FnMut(String, Map<String, Value>) -> Result<()>,
) -> Result<usize> {
    let reader = BufReader::new(file);
    let mut skipped = 0usize;
    for (i, line) in reader.lines().enumerate() {
        let line = line.with_context(|| format!("reading line {} of {}", i + 1, path.display()))?;
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let record: Value = match serde_json::from_str(line) {
            Ok(record) => record,
            Err(err) => {
                tracing::warn!(
                    target: "ragrep::records",
                    "skipping line {} of {}: invalid JSON: {err}",
                    i + 1,
                    path.display()
                );
                skipped += 1;
                continue;
            }
        };
        match key_record(target.plugin(), None, record) {
            Ok((id, record)) => f(id, record)?,
            Err(err) => {
                tracing::warn!(
                    target: "ragrep::records",
                    "skipping line {} of {}: {err:#}",
                    i + 1,
                    path.display()
                );
                skipped += 1;
            }
        }
    }
    Ok(skipped)
}

fn write_records(raw_dir: &Path, target: &Target, records: &BTreeMap<String, Value>) -> Result<()> {
    let dir = target_dir(raw_dir, target);
    std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
    let path = records_path(raw_dir, target);
    let tmp = temp_file_path(&path);
    let result = (|| -> Result<()> {
        let file = File::create(&tmp).with_context(|| format!("creating {}", tmp.display()))?;
        let mut writer = BufWriter::new(file);
        for record in records.values() {
            serde_json::to_writer(&mut writer, record)
                .with_context(|| format!("serializing record for {}", tmp.display()))?;
            writer.write_all(b"\n")?;
        }
        writer.flush()?;
        writer.get_ref().sync_all()?;
        std::fs::rename(&tmp, &path)
            .with_context(|| format!("renaming {} -> {}", tmp.display(), path.display()))?;
        File::open(&dir)?.sync_all()?;
        Ok(())
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    result
}

fn mark_publication_locked(raw_dir: &Path, index_id: &str) -> Result<()> {
    let dir = raw_dir.join(index_id);
    std::fs::create_dir_all(&dir)?;
    let path = dir.join(PUBLICATION_FILE);
    let tmp = temp_file_path(&path);
    let mut file = File::create(&tmp)?;
    file.write_all(uuid::Uuid::new_v4().to_string().as_bytes())?;
    file.sync_all()?;
    std::fs::rename(tmp, path)?;
    File::open(dir)?.sync_all()?;
    Ok(())
}

pub fn publication_token(raw_dir: &Path, index_id: &str) -> Result<Option<String>> {
    let path = raw_dir
        .join(crate::ingest::plugin::validate_index_id(index_id)?)
        .join(PUBLICATION_FILE);
    match std::fs::read_to_string(path) {
        Ok(value) => Ok(Some(value)),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error.into()),
    }
}

/// Wait for the raw write that set the marker before starting a publication.
pub fn publication_token_for_attempt(raw_dir: &Path, index_id: &str) -> Result<Option<String>> {
    let _lock = lock(raw_dir)?;
    publication_token(raw_dir, index_id)
}

pub fn complete_publication(raw_dir: &Path, index_id: &str, token: Option<&str>) -> Result<()> {
    let Some(token) = token else { return Ok(()) };
    let _lock = lock(raw_dir)?;
    if publication_token(raw_dir, index_id)?.as_deref() == Some(token) {
        let dir = raw_dir.join(index_id);
        std::fs::remove_file(dir.join(PUBLICATION_FILE))?;
        File::open(dir)?.sync_all()?;
    }
    Ok(())
}

pub fn records_path(raw_dir: &Path, target: &Target) -> PathBuf {
    target_dir(raw_dir, target).join(RECORDS_FILE)
}

fn target_dir(raw_dir: &Path, target: &Target) -> PathBuf {
    raw_dir.join(target.index_id())
}

fn normalize_id(id: &str) -> Result<String> {
    let id = id.trim();
    if id.is_empty() {
        bail!("invalid record id: id is required");
    }
    Ok(id.to_string())
}

fn scalar_string(value: &Value) -> Option<String> {
    match value {
        Value::String(value) => {
            let value = value.trim();
            (!value.is_empty()).then(|| value.to_string())
        }
        Value::Number(value) => Some(value.to_string()),
        Value::Bool(value) => Some(value.to_string()),
        _ => None,
    }
}

fn temp_file_path(path: &Path) -> PathBuf {
    path.with_extension(format!("tmp-{}-{}", std::process::id(), unique_suffix()))
}

fn unique_suffix() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or_default()
}

struct RawLock(File);

fn lock(raw_dir: &Path) -> Result<RawLock> {
    std::fs::create_dir_all(raw_dir).with_context(|| format!("creating {}", raw_dir.display()))?;
    let path = raw_dir.join(LOCK_FILE);
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&path)
        .with_context(|| format!("opening {}", path.display()))?;
    file.lock_exclusive()
        .with_context(|| format!("locking {}", path.display()))?;
    Ok(RawLock(file))
}

impl Drop for RawLock {
    fn drop(&mut self) {
        let _ = self.0.unlock();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::IndexConfig;
    use crate::ingest::plugin;
    use serde_json::json;

    fn target(plugin: &'static Plugin, index_id: &str) -> Target {
        Target::new(plugin, index_id).unwrap()
    }

    fn registry(entries: &[(&str, &str)]) -> IndexRegistry {
        let cfg: Vec<IndexConfig> = entries
            .iter()
            .map(|(id, connector)| IndexConfig {
                id: id.to_string(),
                connector: connector.to_string(),
                metadata_indexes: Vec::new(),
            })
            .collect();
        IndexRegistry::from_config(&cfg).unwrap()
    }

    #[test]
    fn upsert_fetch_list_and_delete_freshdesk_record() {
        let dir = tempfile::tempdir().unwrap();
        let target = target(&plugin::freshdesk::PLUGIN, "tenant-a");

        let result = upsert(
            dir.path(),
            &target,
            "123",
            json!({"title":"Profile","content":"How profiles work","status":2}),
        )
        .unwrap();

        assert!(result.changed);
        assert_eq!(result.upserted, 1);
        assert_eq!(result.total_records, 1);
        assert_eq!(
            fetch(dir.path(), &target, "123")
                .unwrap()
                .and_then(|record| record.get("id").cloned()),
            Some(json!("123"))
        );
        assert_eq!(
            list(dir.path(), &target, &ListFilter::default())
                .unwrap()
                .0
                .len(),
            1
        );

        let result = delete(dir.path(), &target, "123").unwrap();

        assert!(result.changed);
        assert_eq!(result.deleted, 1);
        assert_eq!(result.total_records, 0);
        assert!(fetch(dir.path(), &target, "123").unwrap().is_none());
    }

    #[test]
    fn same_record_id_can_exist_in_multiple_instances() {
        let dir = tempfile::tempdir().unwrap();
        let tenant_a = target(&plugin::freshdesk::PLUGIN, "tenant-a");
        let tenant_b = target(&plugin::freshdesk::PLUGIN, "tenant-b");

        upsert(
            dir.path(),
            &tenant_a,
            "123",
            json!({"title":"Tenant A Profile","content":"Tenant A"}),
        )
        .unwrap();
        upsert(
            dir.path(),
            &tenant_b,
            "123",
            json!({"title":"Tenant B Profile","content":"Tenant B"}),
        )
        .unwrap();

        assert_eq!(
            fetch(dir.path(), &tenant_a, "123")
                .unwrap()
                .and_then(|record| record.get("title").cloned()),
            Some(json!("Tenant A Profile"))
        );
        assert_eq!(
            fetch(dir.path(), &tenant_b, "123")
                .unwrap()
                .and_then(|record| record.get("title").cloned()),
            Some(json!("Tenant B Profile"))
        );
    }

    #[test]
    fn youtube_records_use_video_id_and_filter_by_playlist() {
        let dir = tempfile::tempdir().unwrap();
        let target = target(&plugin::youtube::PLUGIN, "tenant-a");

        apply(
            dir.path(),
            &target,
            vec![
                json!({"id":"v1","title":"Invoices","playlist_id":"p1"}),
                json!({"video_id":"v2","title":"Uploads","playlist_id":"p2"}),
            ],
            Vec::new(),
        )
        .unwrap();

        let (records, _skipped) = list(
            dir.path(),
            &target,
            &ListFilter {
                playlist_id: Some("p1".into()),
            },
        )
        .unwrap();

        assert_eq!(records.len(), 1);
        assert_eq!(records[0].get("video_id"), Some(&json!("v1")));
        assert!(records[0].get("id").is_none());
    }

    #[test]
    fn normalize_scope_produces_index_documents() {
        let dir = tempfile::tempdir().unwrap();
        let target = target(&plugin::freshdesk::PLUGIN, "tenant-a");
        upsert(
            dir.path(),
            &target,
            "123",
            json!({"title":"Profile","content":"How profiles work"}),
        )
        .unwrap();
        let registry = registry(&[("tenant-a", "freshdesk")]);

        let docs = normalize_scope(dir.path(), &registry, &Scope::Index(target)).unwrap();

        assert_eq!(docs.len(), 1);
        assert_eq!(docs[0].index_id, "tenant-a");
        assert_eq!(docs[0].record_id, "123");
    }

    #[test]
    fn scope_all_enumerates_registered_indexes_with_raw_dirs() {
        let dir = tempfile::tempdir().unwrap();
        let articles = target(&plugin::freshdesk::PLUGIN, "help-articles");
        let videos = target(&plugin::youtube::PLUGIN, "help-videos");
        upsert(
            dir.path(),
            &articles,
            "123",
            json!({"title":"Profile","content":"How profiles work"}),
        )
        .unwrap();
        upsert(dir.path(), &videos, "v1", json!({"title":"Invoices"})).unwrap();
        let registry = registry(&[
            ("help-articles", "freshdesk"),
            ("help-videos", "youtube"),
            ("help-empty", "freshdesk"),
        ]);

        let docs = normalize_scope(dir.path(), &registry, &Scope::All).unwrap();

        let mut ids: Vec<&str> = docs.iter().map(|doc| doc.index_id.as_str()).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids, vec!["help-articles", "help-videos"]);
    }

    #[test]
    fn ingest_normalize_rejects_content_less_records() {
        // A record with a valid id but no content keys cleanly (so list/fetch
        // /delete keep working) but must still fail ingest normalization.
        let dir = tempfile::tempdir().unwrap();
        let target = target(&plugin::freshdesk::PLUGIN, "tenant-a");
        let records_path = records_path(dir.path(), &target);
        std::fs::create_dir_all(records_path.parent().unwrap()).unwrap();
        std::fs::write(records_path, r#"{"id":"123","title":"Profile"}"#).unwrap();
        let registry = registry(&[("tenant-a", "freshdesk")]);

        let err = normalize_scope(dir.path(), &registry, &Scope::Index(target)).unwrap_err();

        assert!(format!("{err:#}").contains("normalizing freshdesk record in tenant-a"));
        assert!(format!("{err:#}").contains("content is required"));
    }

    #[test]
    fn jsonl_source_keeps_the_last_line_of_a_repeated_id() {
        let dir = tempfile::tempdir().unwrap();
        let target = target(&plugin::freshdesk::PLUGIN, "tenant-a");
        let records_path = records_path(dir.path(), &target);
        std::fs::create_dir_all(records_path.parent().unwrap()).unwrap();
        let registry = registry(&[("tenant-a", "freshdesk")]);

        std::fs::write(
            &records_path,
            "{\"id\":\"1\",\"title\":\"no content\"}\n{\"id\":\"1\",\"title\":\"Profile\",\"content\":\"fixed\"}\n",
        )
        .unwrap();
        let docs = normalize_scope(dir.path(), &registry, &Scope::Index(target.clone())).unwrap();
        assert_eq!(docs.len(), 1);
        assert_eq!(docs[0].content, "fixed");

        std::fs::write(
            &records_path,
            "{\"id\":\"1\",\"title\":\"Profile\",\"content\":\"ok\"}\n{\"id\":\"1\",\"title\":\"no content\"}\n",
        )
        .unwrap();
        let err = normalize_scope(dir.path(), &registry, &Scope::Index(target)).unwrap_err();
        assert!(format!("{err:#}").contains("content is required"));
    }

    #[test]
    fn poison_line_does_not_brick_list_fetch_or_delete() {
        let dir = tempfile::tempdir().unwrap();
        let target = target(&plugin::freshdesk::PLUGIN, "tenant-a");
        let records_path = records_path(dir.path(), &target);
        std::fs::create_dir_all(records_path.parent().unwrap()).unwrap();
        std::fs::write(
            &records_path,
            "{not json\n{\"title\":\"orphan\",\"content\":\"no id\"}\n{\"id\":\"123\",\"title\":\"Profile\",\"content\":\"How profiles work\"}\n",
        )
        .unwrap();

        let (listed, skipped) = list(dir.path(), &target, &ListFilter::default()).unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(skipped, 2);
        assert!(fetch(dir.path(), &target, "123").unwrap().is_some());

        // Deleting the good record still succeeds despite the poison lines, and
        // the rewrite drops the skipped lines from disk.
        let result = delete(dir.path(), &target, "123").unwrap();
        assert!(result.changed);
        assert_eq!(result.deleted, 1);
        assert_eq!(result.total_records, 0);
        assert!(fetch(dir.path(), &target, "123").unwrap().is_none());
        assert_eq!(std::fs::read_to_string(&records_path).unwrap(), "");
    }

    #[test]
    fn deleting_a_poison_record_by_id_succeeds() {
        let dir = tempfile::tempdir().unwrap();
        let target = target(&plugin::freshdesk::PLUGIN, "tenant-a");
        let records_path = records_path(dir.path(), &target);
        std::fs::create_dir_all(records_path.parent().unwrap()).unwrap();
        std::fs::write(&records_path, "{\"id\":\"bad\",\"title\":\"no content\"}\n").unwrap();

        assert!(fetch(dir.path(), &target, "bad").unwrap().is_some());
        let result = delete(dir.path(), &target, "bad").unwrap();
        assert!(result.changed);
        assert_eq!(result.deleted, 1);
        assert_eq!(result.total_records, 0);
    }

    #[test]
    fn unchanged_upsert_does_not_rewrite() {
        let dir = tempfile::tempdir().unwrap();
        let target = target(&plugin::freshdesk::PLUGIN, "tenant-a");
        let record = json!({"id":"123","title":"Profile","content":"How profiles work"});

        upsert(dir.path(), &target, "123", record.clone()).unwrap();
        let result = upsert(dir.path(), &target, "123", record).unwrap();

        assert!(!result.changed);
        assert_eq!(result.unchanged, 1);
        assert_eq!(result.total_records, 1);
    }

    #[test]
    fn rejects_conflicting_path_and_body_id() {
        let dir = tempfile::tempdir().unwrap();
        let target = target(&plugin::freshdesk::PLUGIN, "tenant-a");

        let err = upsert(
            dir.path(),
            &target,
            "123",
            json!({"id":"456","title":"Profile","content":"How profiles work"}),
        )
        .unwrap_err();

        assert!(format!("{err:#}").contains("path id 123 does not match body id 456"));
    }

    #[test]
    fn rejects_records_without_indexable_text() {
        let dir = tempfile::tempdir().unwrap();
        let target = target(&plugin::youtube::PLUGIN, "tenant-a");

        let err = upsert(dir.path(), &target, "v1", json!({"title":""})).unwrap_err();

        assert!(format!("{err:#}").contains("content, title, or description is required"));
    }

    #[test]
    fn rejects_freshdesk_records_without_content() {
        let dir = tempfile::tempdir().unwrap();
        let target = target(&plugin::freshdesk::PLUGIN, "tenant-a");

        let err = upsert(dir.path(), &target, "123", json!({"title":"Profile"})).unwrap_err();

        assert!(format!("{err:#}").contains("content is required"));
    }
}
