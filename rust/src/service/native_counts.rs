//! Count the latest raw snapshots without retaining their document bodies.

use super::error::{Result, ServiceError};
use crate::ingest::{
    plugin::{document, Target},
    records,
};
use serde_json::Value;
use std::{collections::BTreeMap, fs::File, io::ErrorKind, path::Path, time::SystemTime};

#[derive(Debug, PartialEq, Eq)]
struct RawIdentity {
    modified: SystemTime,
    bytes: u64,
    #[cfg(unix)]
    device_inode: (u64, u64),
    #[cfg(not(unix))]
    created: Option<SystemTime>,
}

impl RawIdentity {
    fn read(file: &File) -> Result<Self> {
        #[cfg(unix)]
        use std::os::unix::fs::MetadataExt;
        let metadata = file.metadata()?;
        Ok(Self {
            modified: metadata.modified()?,
            bytes: metadata.len(),
            #[cfg(unix)]
            device_inode: (metadata.dev(), metadata.ino()),
            #[cfg(not(unix))]
            created: metadata.created().ok(),
        })
    }
}

#[derive(Default)]
struct Snapshot {
    identity: Option<RawIdentity>,
    sources_by_id: BTreeMap<String, Option<String>>,
}

#[derive(Default)]
pub(super) struct NativeSourceCounts {
    snapshots: [Snapshot; 2],
    counts: Option<BTreeMap<String, usize>>,
}

impl NativeSourceCounts {
    pub(super) fn count(&mut self, root: &Path, source_id: &str) -> Result<usize> {
        let target = Target::new(&document::PLUGIN, "personal")
            .map_err(|error| ServiceError::internal(error.to_string()))?;
        for (profile, snapshot) in ["local", "cloud"].into_iter().zip(&mut self.snapshots) {
            let raw = root.join("profiles").join(profile).join("raw");
            let path = records::records_path(&raw, &target);
            let file = match File::open(&path) {
                Ok(file) => Some(file),
                Err(error) if error.kind() == ErrorKind::NotFound => None,
                Err(error) => return Err(error.into()),
            };
            let identity = file.as_ref().map(RawIdentity::read).transpose()?;
            if identity == snapshot.identity {
                continue;
            }
            let sources_by_id = if let Some(file) = file {
                tracing::debug!(profile, "Scanning raw snapshot for source counts");
                let (sources, skipped) = records::read_snapshot(&file, &path, &target, |record| {
                    record
                        .pointer("/metadata/source_id")
                        .and_then(Value::as_str)
                        .map(str::to_owned)
                })
                .map_err(|error| ServiceError::internal(error.to_string()))?;
                if skipped > 0 {
                    return Err(ServiceError::internal(
                        "Cannot snapshot an incomplete raw record inventory",
                    ));
                }
                if Some(RawIdentity::read(&file)?) != identity {
                    return Err(ServiceError::internal(
                        "Raw record inventory changed while counting",
                    ));
                }
                sources
            } else {
                BTreeMap::new()
            };
            *snapshot = Snapshot {
                identity,
                sources_by_id,
            };
            self.counts = None;
        }
        let counts = self.counts.get_or_insert_with(|| {
            let [local, cloud] = &self.snapshots;
            let sources = local.sources_by_id.values().chain(
                cloud
                    .sources_by_id
                    .iter()
                    .filter(|(id, source)| local.sources_by_id.get(*id) != Some(*source))
                    .map(|(_, source)| source),
            );
            let mut counts = BTreeMap::new();
            for source in sources.flatten() {
                *counts.entry(source.as_str()).or_insert(0) += 1;
            }
            counts
                .into_iter()
                .map(|(source, count)| (source.to_owned(), count))
                .collect()
        });
        Ok(counts.get(source_id).copied().unwrap_or(0))
    }
}
