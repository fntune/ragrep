use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{Configure, SourceStatus};

#[derive(Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Source {
    pub status: SourceStatus,
    pub settings: Configure,
    #[serde(default)]
    pub plugin_version: String,
    #[serde(default)]
    pub checkpoint: Value,
    #[serde(default)]
    pub staged: BTreeMap<String, Value>,
    #[serde(default)]
    pub deleted: Vec<String>,
    #[serde(default)]
    pub pending_publication: bool,
    #[serde(default)]
    pub retry_at_ms: u64,
    #[serde(default)]
    pub failures: u32,
    #[serde(default)]
    pub remove_after_publish: bool,
    #[serde(default)]
    pub revision: u64,
    #[serde(default)]
    pub applying: Option<Apply>,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Apply {
    pub records: Vec<Value>,
    pub deleted_ids: Vec<String>,
    pub checkpoint: Value,
    pub record_count: usize,
}

pub struct Store {
    pub path: PathBuf,
    pub sources: BTreeMap<String, Source>,
}

impl Store {
    pub fn load(path: PathBuf) -> Result<Self> {
        let sources = if path.exists() {
            serde_json::from_slice(&fs::read(&path)?).context("invalid source checkpoint store")?
        } else {
            BTreeMap::new()
        };
        Ok(Self { path, sources })
    }

    pub fn save(&self) -> Result<()> {
        save_json(&self.path, &self.sources)
    }
}

pub fn save_json(path: &Path, value: &impl Serialize) -> Result<()> {
    let parent = path.parent().context("state path has no parent")?;
    fs::create_dir_all(parent)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(parent, fs::Permissions::from_mode(0o700))?;
    }
    let tmp = path.with_extension(format!("{}.tmp", uuid::Uuid::new_v4()));
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let result = (|| {
        let mut file = options.open(&tmp)?;
        write_json(&mut file, value)?;
        file.sync_all()?;
        fs::rename(&tmp, path)?;
        File::open(parent)?.sync_all()?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(tmp);
    }
    result
}

fn write_json(writer: &mut impl Write, value: &impl Serialize) -> Result<()> {
    // Source snapshots contain the growing staged inventory. serde_json emits
    // many small fragments; buffering prevents a syscall per fragment while
    // the source-store mutex is held. Flush before the caller's durability sync.
    let mut buffered = BufWriter::with_capacity(128 * 1024, writer);
    serde_json::to_writer(&mut buffered, value)?;
    buffered.write_all(b"\n")?;
    buffered.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct Writes {
        bytes: Vec<u8>,
        calls: usize,
    }
    impl Write for Writes {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.calls += 1;
            self.bytes.extend_from_slice(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn large_checkpoint_uses_bounded_writes_and_preserves_json() {
        let records=(0..1000).map(|id|serde_json::json!({"id":id,"content":"line with quote \" and tab\t\n".repeat(128)})).collect::<Vec<_>>();
        let value = serde_json::json!({"staged":records});
        let mut unbuffered = Writes::default();
        serde_json::to_writer(&mut unbuffered, &value).unwrap();
        let mut buffered = Writes::default();
        write_json(&mut buffered, &value).unwrap();
        assert!(unbuffered.calls > 100_000);
        assert!(
            buffered.calls < 100,
            "{} writes for {} bytes",
            buffered.calls,
            buffered.bytes.len()
        );
        assert_eq!(
            serde_json::from_slice::<Value>(&buffered.bytes).unwrap(),
            value
        );
        eprintln!(
            "checkpoint write calls: {} -> {} for {} bytes",
            unbuffered.calls,
            buffered.calls,
            buffered.bytes.len()
        );
    }

    #[test]
    fn buffered_save_is_private_and_replaces_atomically() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("sources/state.json");
        save_json(&path, &serde_json::json!({"old":true})).unwrap();
        let updated = serde_json::json!({"records":123,"content":"checkpoint".repeat(30_000)});
        save_json(&path, &updated).unwrap();
        assert_eq!(
            serde_json::from_slice::<Value>(&std::fs::read(&path).unwrap()).unwrap(),
            updated
        );
        assert_eq!(
            std::fs::read_dir(path.parent().unwrap()).unwrap().count(),
            1
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                std::fs::metadata(&path).unwrap().permissions().mode() & 0o777,
                0o600
            );
        }
    }
}
