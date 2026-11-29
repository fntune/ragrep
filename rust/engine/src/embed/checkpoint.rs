//! Resumable, checkpointing driver for `Embedder::embed_documents`.
//!
//! Embedding a large corpus is a long sequence of HTTP batches; a failure near
//! the end (rate-limit exhaustion, transient 5xx, crash) shouldn't discard all
//! prior work. This module owns the provider-agnostic scaffolding —
//! resume-from-checkpoint, snapshot every N batches, save-on-error,
//! delete-on-success — so every provider gains crash-resume by delegating its
//! per-batch call. The checkpoint is a header plus a flat little-endian f32
//! prefix:
//!
//! ```text
//! [0..4]   u32 magic   = 0x5241_4332 ("RAG2")
//! [4..8]   u32 version
//! [8..12]  u32 n_done
//! [12..16] u32 total
//! [16..20] u32 dim
//! [20..52] 32 bytes corpus fingerprint
//! [52..]   n_done × dim × 4 bytes f32
//! ```
//!
//! The fingerprint binds the checkpoint to its exact input corpus, so a
//! checkpoint left by a *different* embed job is never resumed even when its
//! `total` and `dim` happen to match. A checkpoint resumes only when its
//! `magic`, `version`, `total`, `dim`, and `fingerprint` all match the current
//! job (otherwise it is silently ignored), and it is removed on success.

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use sha2::{Digest, Sha256};

use super::{cache, Input, Part};

/// Name prefix of the checkpoint files in an index directory.
pub const FILE_PREFIX: &str = ".embed_checkpoint";

/// The checkpoint file of a publish with `embedder`. The header binds a
/// checkpoint to its inputs and dimension but not to the embedder, so each
/// embedder identity has its own file and never resumes vectors of another
/// embedder of the same dimension.
pub fn path(index_dir: &Path, embedder: &crate::index::manifest::EmbedderManifest) -> PathBuf {
    let identity = cache::hash(&format!(
        "{}\0{}\0{}\0{:?}\0{}",
        embedder.provider, embedder.model, embedder.dim, embedder.tiled_from, embedder.identity
    ));
    let name: String = identity[..8].iter().map(|b| format!("{b:02x}")).collect();
    index_dir.join(format!("{FILE_PREFIX}.{name}.bin"))
}

const CKPT_MAGIC: u32 = 0x5241_4332; // "RAG2"
/// Bumped to 2 when the corpus fingerprint was added to the header.
const CKPT_VERSION: u32 = 2;
const FINGERPRINT_BYTES: usize = 32;
const CKPT_HEADER_BYTES: usize = 4 + 4 + 4 + 4 + 4 + FINGERPRINT_BYTES;
/// Snapshot progress every N API batches.
const CHECKPOINT_EVERY: usize = 500;
const DEFAULT_PROGRESS_INTERVAL: Duration = Duration::from_secs(10);
const ENV_PROGRESS_INTERVAL: &str = "RAGREP_EMBED_PROGRESS_INTERVAL_MS";

/// 32-byte fingerprint over the ordered input `texts`: sha256 of the
/// concatenated per-text sha256 digests. Order- and content-sensitive, so any
/// change to the corpus (different texts, reordering, additions) yields a
/// different fingerprint and invalidates a stale checkpoint.
fn fingerprint(texts: &[&str]) -> [u8; FINGERPRINT_BYTES] {
    let mut hasher = Sha256::new();
    for t in texts {
        hasher.update(cache::hash(t));
    }
    hasher.finalize().into()
}

/// Fingerprint over ordered document inputs: each title, then each part as a
/// tag and the sha256 of its text, or of its mime and bytes.
pub fn fingerprint_inputs(inputs: &[Input<'_>]) -> [u8; FINGERPRINT_BYTES] {
    let mut hasher = Sha256::new();
    for input in inputs {
        hasher.update(cache::hash(input.title));
        for part in &input.parts {
            match part {
                Part::Text(text) => {
                    hasher.update([0]);
                    hasher.update(cache::hash(text));
                }
                Part::Image { mime, bytes } => {
                    hasher.update([1]);
                    hasher.update(cache::hash(mime));
                    hasher.update(Sha256::digest(bytes));
                }
            }
        }
    }
    hasher.finalize().into()
}

/// Drive `embed_batch` over `texts` in `api_batch`-sized slices with up to
/// `concurrency` batches in flight, resuming from and checkpointing to
/// `checkpoint` (when `Some`). `embed_batch` performs one provider call for a
/// slice — including its own retry and any normalization — and returns that
/// slice's vectors in input order; `pace` is called before every dispatch
/// after the first (the provider sleeps its current throttle delay there), so
/// request *spacing* stays provider-controlled while `concurrency` only
/// overlaps the in-flight round-trips. Results land in input order regardless
/// of completion order. On a batch error the contiguous completed prefix is
/// checkpointed before the error propagates (later out-of-order completions
/// are discarded — the checkpoint format is a strict prefix); on full success
/// the checkpoint file is removed.
pub fn embed_documents_checkpointed(
    texts: &[&str],
    api_batch: usize,
    checkpoint: Option<&Path>,
    dim: usize,
    concurrency: usize,
    pace: impl Fn(),
    embed_batch: impl Fn(&[&str]) -> Result<Vec<Vec<f32>>> + Sync,
) -> Result<Vec<Vec<f32>>> {
    embed_documents_with_progress(
        texts,
        api_batch,
        checkpoint,
        dim,
        concurrency,
        pace,
        embed_batch,
        &|_, _| {},
    )
}

#[allow(clippy::too_many_arguments)]
pub fn embed_documents_with_progress(
    texts: &[&str],
    api_batch: usize,
    checkpoint: Option<&Path>,
    dim: usize,
    concurrency: usize,
    pace: impl Fn(),
    embed_batch: impl Fn(&[&str]) -> Result<Vec<Vec<f32>>> + Sync,
    progress: &dyn Fn(usize, usize),
) -> Result<Vec<Vec<f32>>> {
    run(
        texts,
        fingerprint(texts),
        api_batch,
        checkpoint,
        dim,
        concurrency,
        pace,
        embed_batch,
        progress,
    )
}

/// The driver of [`embed_documents_with_progress`] over any item, with the
/// caller's fingerprint of the ordered items.
#[allow(clippy::too_many_arguments)]
pub fn run<T: Sync>(
    items: &[T],
    fp: [u8; FINGERPRINT_BYTES],
    api_batch: usize,
    checkpoint: Option<&Path>,
    dim: usize,
    concurrency: usize,
    pace: impl Fn(),
    embed_batch: impl Fn(&[T]) -> Result<Vec<Vec<f32>>> + Sync,
    progress: &dyn Fn(usize, usize),
) -> Result<Vec<Vec<f32>>> {
    let total = items.len();
    if api_batch == 0 {
        bail!("embed api_batch must be greater than zero");
    }
    let mut all: Vec<Vec<f32>> = Vec::with_capacity(total);
    let mut start = 0usize;
    if let Some(path) = checkpoint {
        if let Some(resumed) = read_checkpoint(path, total, dim, &fp)? {
            tracing::info!(
                target: "ragrep::embed",
                "resuming embed from checkpoint: {}/{}",
                resumed.len(),
                total
            );
            start = resumed.len();
            all = resumed;
        }
    }
    progress(start, total);
    if start >= total {
        return Ok(all);
    }
    let window = concurrency.max(1);
    tracing::info!(
        target: "ragrep::embed",
        "embedding {total} texts (api_batch={api_batch}, start={start}, concurrency={window})"
    );

    let batches: Vec<&[T]> = items[start..].chunks(api_batch).collect();
    let run_total_batches = batches.len();
    let run_started = Instant::now();
    let progress_interval = progress_interval();
    let mut last_progress = Instant::now();

    // First error by batch index: with a window, several batches can fail
    // before the pipeline drains; the earliest one is what a sequential run
    // would have reported.
    let mut first_error: Option<(usize, anyhow::Error)> = None;
    let mut drained = 0usize;

    std::thread::scope(|scope| {
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let embed_batch = &embed_batch;
        let mut next = 0usize;
        let mut in_flight = 0usize;
        let mut dispatched_any = false;
        // Out-of-order completions wait here until their predecessors land.
        let mut completed: std::collections::BTreeMap<usize, Vec<Vec<f32>>> =
            std::collections::BTreeMap::new();

        loop {
            while first_error.is_none() && in_flight < window && next < run_total_batches {
                if dispatched_any {
                    pace();
                }
                dispatched_any = true;
                let batch = batches[next];
                let index = next;
                let done = done_tx.clone();
                scope.spawn(move || {
                    // Catch panics so a worker crash does not deadlock recv():
                    // without this the scope's own done_tx clone keeps the channel
                    // open and recv() blocks forever when all workers are gone.
                    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        embed_batch(batch)
                    }))
                    .unwrap_or_else(|_| Err(anyhow::anyhow!("embed worker panicked")));
                    let _ = done.send((index, result));
                });
                in_flight += 1;
                next += 1;
            }
            if in_flight == 0 {
                break;
            }

            let (index, result) = done_rx.recv().expect("embed worker channel closed");
            in_flight -= 1;
            match result {
                Ok(vs) => {
                    completed.insert(index, vs);
                }
                Err(e) => {
                    if first_error.as_ref().is_none_or(|(seen, _)| index < *seen) {
                        first_error = Some((index, e));
                    }
                    continue;
                }
            }

            // Drain the contiguous completed prefix into `all`, validating
            // each batch: the downstream pipeline indexes positionally, so a
            // batch must return exactly one `dim`-length vector per input.
            while let Some(vs) = completed.remove(&drained) {
                let want = batches[drained].len();
                if vs.len() != want {
                    let error = anyhow::anyhow!(
                        "embed batch returned {} vectors for {} inputs",
                        vs.len(),
                        want
                    );
                    if first_error.as_ref().is_none_or(|(seen, _)| drained < *seen) {
                        first_error = Some((drained, error));
                    }
                    break;
                }
                if let Some(v) = vs.iter().find(|v| v.len() != dim) {
                    let error = anyhow::anyhow!(
                        "embed batch returned vector of dim {} (expected {})",
                        v.len(),
                        dim
                    );
                    if first_error.as_ref().is_none_or(|(seen, _)| drained < *seen) {
                        first_error = Some((drained, error));
                    }
                    break;
                }
                all.extend(vs);
                progress(all.len(), total);
                drained += 1;
                if drained.is_multiple_of(CHECKPOINT_EVERY) && all.len() < total {
                    if let Err(e) = save_checkpoint(checkpoint, &all, total, dim, &fp) {
                        if first_error.as_ref().is_none_or(|(seen, _)| drained < *seen) {
                            first_error = Some((drained, e));
                        }
                        break;
                    }
                }
                if should_emit_progress(progress_interval, last_progress, all.len(), total) {
                    last_progress = Instant::now();
                    let elapsed = run_started.elapsed().as_secs_f64();
                    eprintln!(
                        "embed batch progress: texts={}/{} batches={}/{} api_batch={} concurrency={} elapsed={:.1}s",
                        all.len(),
                        total,
                        drained,
                        run_total_batches,
                        api_batch,
                        window,
                        elapsed
                    );
                    tracing::info!(
                        target: "ragrep::embed",
                        "embed batch progress: texts={}/{} batches={}/{} api_batch={} concurrency={} elapsed={:.1}s",
                        all.len(),
                        total,
                        drained,
                        run_total_batches,
                        api_batch,
                        window,
                        elapsed
                    );
                }
            }
        }
    });

    if let Some((_, error)) = first_error {
        let checkpoint = match save_checkpoint(checkpoint, &all, total, dim, &fp) {
            Ok(()) => "checkpoint saved".to_owned(),
            Err(error) => format!("checkpoint write failed: {error:#}"),
        };
        return Err(error).with_context(|| {
            format!("embed failed at {}/{} ({checkpoint})", all.len(), total)
        });
    }

    // Success: drop the checkpoint.
    if let Some(path) = checkpoint {
        let _ = std::fs::remove_file(path);
    }
    Ok(all)
}

fn progress_interval() -> Duration {
    let Some(ms) = std::env::var(ENV_PROGRESS_INTERVAL)
        .ok()
        .and_then(|value| value.parse::<u64>().ok())
    else {
        return DEFAULT_PROGRESS_INTERVAL;
    };
    Duration::from_millis(ms)
}

fn should_emit_progress(interval: Duration, last: Instant, done: usize, total: usize) -> bool {
    !interval.is_zero() && (done >= total || last.elapsed() >= interval)
}

/// Try to read a checkpoint at `path`. Returns `Some(prefix)` only when the
/// checkpoint's `magic`, `version`, `total`, `dim`, and corpus `fingerprint`
/// all match the current job; otherwise `None` (the file is quietly ignored).
/// Errors only on I/O / parse problems.
fn read_checkpoint(
    path: &Path,
    expected_total: usize,
    expected_dim: usize,
    expected_fp: &[u8; FINGERPRINT_BYTES],
) -> Result<Option<Vec<Vec<f32>>>> {
    if !path.exists() {
        return Ok(None);
    }
    let file =
        File::open(path).with_context(|| format!("opening checkpoint {}", path.display()))?;
    let mut r = BufReader::new(file);
    let mut header = [0u8; CKPT_HEADER_BYTES];
    if r.read_exact(&mut header).is_err() {
        return Ok(None);
    }
    let magic = u32::from_le_bytes(header[0..4].try_into().unwrap());
    let version = u32::from_le_bytes(header[4..8].try_into().unwrap());
    let n_done = u32::from_le_bytes(header[8..12].try_into().unwrap()) as usize;
    let total = u32::from_le_bytes(header[12..16].try_into().unwrap()) as usize;
    let dim = u32::from_le_bytes(header[16..20].try_into().unwrap()) as usize;
    let fp: &[u8] = &header[20..20 + FINGERPRINT_BYTES];
    if magic != CKPT_MAGIC
        || version != CKPT_VERSION
        || total != expected_total
        || dim != expected_dim
        || fp != expected_fp
    {
        // Stale or foreign checkpoint; ignore.
        return Ok(None);
    }
    // Defend against a truncated/corrupt header claiming more than `total`.
    let n_done = n_done.min(total);
    let mut bytes = vec![0u8; n_done * dim * 4];
    r.read_exact(&mut bytes)
        .with_context(|| format!("reading checkpoint body of {}", path.display()))?;
    let flat: &[f32] = bytemuck::cast_slice(&bytes);
    let out: Vec<Vec<f32>> = flat.chunks_exact(dim).map(|c| c.to_vec()).collect();
    Ok(Some(out))
}

/// Atomically write a checkpoint with the embeddings collected so far.
fn save_checkpoint(
    path: Option<&Path>,
    all: &[Vec<f32>],
    total: usize,
    dim: usize,
    fp: &[u8; FINGERPRINT_BYTES],
) -> Result<()> {
    let Some(path) = path else { return Ok(()) };
    if all.is_empty() {
        return Ok(());
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).ok();
    }
    let tmp = path.with_extension("bin.tmp");
    let file =
        File::create(&tmp).with_context(|| format!("creating checkpoint {}", tmp.display()))?;
    let mut w = BufWriter::new(file);
    w.write_all(&CKPT_MAGIC.to_le_bytes())?;
    w.write_all(&CKPT_VERSION.to_le_bytes())?;
    w.write_all(&(all.len() as u32).to_le_bytes())?;
    w.write_all(&(total as u32).to_le_bytes())?;
    w.write_all(&(dim as u32).to_le_bytes())?;
    w.write_all(fp)?;
    for v in all {
        w.write_all(bytemuck::cast_slice(v))?;
    }
    w.flush()?;
    drop(w);
    std::fs::rename(&tmp, path)
        .with_context(|| format!("renaming {} → {}", tmp.display(), path.display()))?;
    tracing::info!(
        target: "ragrep::embed",
        "checkpoint saved: {}/{} at {}",
        all.len(),
        total,
        path.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;
    use std::time::Duration;
    use tempfile::tempdir;

    /// Shorthand: no pacing, sequential window.
    fn run_sequential(
        texts: &[&str],
        api_batch: usize,
        checkpoint: Option<&Path>,
        dim: usize,
        embed_batch: impl Fn(&[&str]) -> Result<Vec<Vec<f32>>> + Sync,
    ) -> Result<Vec<Vec<f32>>> {
        embed_documents_checkpointed(texts, api_batch, checkpoint, dim, 1, || {}, embed_batch)
    }

    #[test]
    fn progress_counts_only_validated_vectors_and_includes_resumed_prefix() {
        use std::cell::RefCell;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("checkpoint");
        let texts = ["a", "b", "c"];
        let seen = RefCell::new(Vec::new());
        let failed = embed_documents_with_progress(
            &texts,
            1,
            Some(&path),
            2,
            1,
            || {},
            |batch| {
                if batch[0] == "b" {
                    anyhow::bail!("offline")
                }
                Ok(vec![vec![1.0, 0.0]])
            },
            &|done, total| seen.borrow_mut().push((done, total)),
        );
        assert!(failed.is_err());
        assert_eq!(*seen.borrow(), vec![(0, 3), (1, 3)]);
        seen.borrow_mut().clear();
        embed_documents_with_progress(
            &texts,
            1,
            Some(&path),
            2,
            1,
            || {},
            |_| Ok(vec![vec![1.0, 0.0]]),
            &|done, total| seen.borrow_mut().push((done, total)),
        )
        .unwrap();
        assert_eq!(*seen.borrow(), vec![(1, 3), (2, 3), (3, 3)]);
        assert!(!path.exists());
    }

    #[test]
    fn runs_all_batches_without_checkpoint() {
        let texts = ["a", "b", "c"];
        let out = run_sequential(&texts, 2, None, 1, |b| {
            Ok(b.iter().map(|_| vec![1.0]).collect())
        })
        .unwrap();
        assert_eq!(out, vec![vec![1.0], vec![1.0], vec![1.0]]);
    }

    #[test]
    fn rejects_zero_api_batch() {
        let texts = ["a"];
        let err = run_sequential(&texts, 0, None, 1, |_| Ok(vec![vec![1.0]])).unwrap_err();
        assert!(format!("{err}").contains("api_batch"));
    }

    #[test]
    fn checkpoint_write_failure_preserves_send_refusal() {
        let dir = tempdir().unwrap();
        let blocked = dir.path().join("blocked");
        std::fs::write(&blocked, "file in place of the checkpoint directory").unwrap();
        let ckpt = blocked.join("ck.bin");
        let error = run_sequential(&["one", "two"], 1, Some(&ckpt), 1, |batch| {
            if batch == ["one"] {
                Ok(vec![vec![1.0]])
            } else {
                Err(crate::embed::gemini::test_refusal())
            }
        })
        .unwrap_err();

        assert!(error.is::<crate::embed::gemini::SendRefused>(), "{error:#}");
        assert!(format!("{error:#}").contains("checkpoint"));
        assert!(format!("{error:#}").contains("blocked"));
    }

    #[test]
    fn resumes_after_failure_then_completes_and_clears() {
        let dir = tempdir().unwrap();
        let ckpt = dir.path().join("ck.bin");
        let texts = ["a", "b", "c", "d"];

        // First run: first batch (a,b) succeeds, second batch fails.
        let calls = AtomicUsize::new(0);
        let r1 = run_sequential(&texts, 2, Some(&ckpt), 1, |batch| {
            if calls.fetch_add(1, Ordering::SeqCst) == 0 {
                Ok(batch.iter().map(|_| vec![1.0]).collect())
            } else {
                anyhow::bail!("simulated outage")
            }
        });
        assert!(r1.is_err());
        assert!(ckpt.exists(), "failure should leave a checkpoint");

        // Second run: resumes from the checkpoint, only re-embeds the remainder.
        let seen: Mutex<Vec<String>> = Mutex::new(Vec::new());
        let r2 = run_sequential(&texts, 2, Some(&ckpt), 1, |batch| {
            seen.lock()
                .unwrap()
                .extend(batch.iter().map(|t| t.to_string()));
            Ok(batch.iter().map(|_| vec![2.0]).collect())
        })
        .unwrap();

        assert_eq!(r2.len(), 4);
        assert_eq!(
            *seen.lock().unwrap(),
            vec!["c", "d"],
            "only the unfinished tail is re-embedded"
        );
        assert!(!ckpt.exists(), "success should delete the checkpoint");
    }

    /// Helper: write a 2-of-4 checkpoint at the given dim by failing the
    /// second batch, then assert it landed.
    fn write_half_checkpoint(ckpt: &Path, texts: &[&str], dim: usize) {
        let _ = run_sequential(texts, 2, Some(ckpt), dim, |batch| {
            if batch[0] == texts[0] {
                Ok(batch.iter().map(|_| vec![1.0; dim]).collect())
            } else {
                anyhow::bail!("stop")
            }
        });
        assert!(ckpt.exists(), "failure should leave a checkpoint");
    }

    #[test]
    fn stale_total_or_dim_is_ignored() {
        let dir = tempdir().unwrap();
        let ckpt = dir.path().join("ck.bin");
        let texts = ["a", "b", "c", "d"];
        write_half_checkpoint(&ckpt, &texts, 1);
        // A different dim → checkpoint ignored, embeds from scratch.
        let seen: Mutex<Vec<String>> = Mutex::new(Vec::new());
        let out = run_sequential(&texts, 2, Some(&ckpt), 2, |batch| {
            seen.lock()
                .unwrap()
                .extend(batch.iter().map(|t| t.to_string()));
            Ok(batch.iter().map(|_| vec![3.0, 3.0]).collect())
        })
        .unwrap();
        assert_eq!(out.len(), 4);
        assert_eq!(
            *seen.lock().unwrap(),
            vec!["a", "b", "c", "d"],
            "stale checkpoint forces a full re-embed"
        );
    }

    #[test]
    fn checkpoint_for_different_texts_is_ignored() {
        let dir = tempdir().unwrap();
        let ckpt = dir.path().join("ck.bin");
        // Checkpoint from one corpus.
        write_half_checkpoint(&ckpt, &["a", "b", "c", "d"], 1);
        // Same total (4) and dim (1) but a *different* corpus → fingerprint
        // mismatch → checkpoint ignored, embeds from scratch.
        let seen: Mutex<Vec<String>> = Mutex::new(Vec::new());
        let out = run_sequential(&["w", "x", "y", "z"], 2, Some(&ckpt), 1, |batch| {
            seen.lock()
                .unwrap()
                .extend(batch.iter().map(|t| t.to_string()));
            Ok(batch.iter().map(|_| vec![5.0]).collect())
        })
        .unwrap();
        assert_eq!(out.len(), 4);
        assert_eq!(
            *seen.lock().unwrap(),
            vec!["w", "x", "y", "z"],
            "a checkpoint from a different corpus must not be resumed"
        );
    }

    #[test]
    fn batch_count_mismatch_errors() {
        // A batch returning the wrong number of vectors must fail loudly to
        // protect downstream positional indexing.
        let texts = ["a", "b", "c"];
        let r = run_sequential(&texts, 2, None, 1, |batch| {
            // Drop one vector regardless of batch size.
            Ok(batch.iter().skip(1).map(|_| vec![1.0]).collect())
        });
        let err = format!("{:#}", r.unwrap_err());
        assert!(err.contains("vectors for"), "actual: {err}");
        assert!(err.contains("embed failed at 0/3"), "actual: {err}");
    }

    #[test]
    fn batch_dim_mismatch_errors() {
        // A vector of the wrong dimension must fail loudly.
        let texts = ["a", "b"];
        let r = run_sequential(&texts, 2, None, 3, |batch| {
            Ok(batch.iter().map(|_| vec![1.0, 1.0]).collect())
        });
        let err = format!("{:#}", r.unwrap_err());
        assert!(err.contains("dim 2"), "actual: {err}");
    }

    /// Per-text value embedding: text "t<i>" → vector [i]. Lets order
    /// assertions detect any cross-batch reordering.
    fn value_of(text: &str) -> f32 {
        text.trim_start_matches('t').parse::<f32>().unwrap()
    }

    #[test]
    fn windowed_results_land_in_input_order() {
        let owned: Vec<String> = (0..18).map(|i| format!("t{i}")).collect();
        let texts: Vec<&str> = owned.iter().map(String::as_str).collect();
        let out = embed_documents_checkpointed(
            &texts,
            2,
            None,
            1,
            4,
            || {},
            |batch| {
                // Uneven completion: later batches often finish first.
                let first = value_of(batch[0]) as u64;
                std::thread::sleep(Duration::from_millis((first * 13) % 40));
                Ok(batch.iter().map(|t| vec![value_of(t)]).collect())
            },
        )
        .unwrap();
        let got: Vec<f32> = out.into_iter().map(|v| v[0]).collect();
        let expected: Vec<f32> = (0..18).map(|i| i as f32).collect();
        assert_eq!(got, expected, "completion order must not leak into results");
    }

    #[test]
    fn windowed_overlap_cuts_wall_clock() {
        let owned: Vec<String> = (0..12).map(|i| format!("t{i}")).collect();
        let texts: Vec<&str> = owned.iter().map(String::as_str).collect();
        let embed = |batch: &[&str]| {
            std::thread::sleep(Duration::from_millis(30));
            Ok(batch.iter().map(|t| vec![value_of(t)]).collect())
        };

        let sequential = Instant::now();
        embed_documents_checkpointed(&texts, 1, None, 1, 1, || {}, embed).unwrap();
        let sequential = sequential.elapsed();

        let windowed = Instant::now();
        embed_documents_checkpointed(&texts, 1, None, 1, 6, || {}, embed).unwrap();
        let windowed = windowed.elapsed();

        assert!(
            sequential >= Duration::from_millis(345),
            "12 sequential 30ms batches must take >= 345ms, took {sequential:?}"
        );
        assert!(
            windowed * 2 < sequential,
            "6-wide window must at least halve wall-clock: windowed {windowed:?} vs sequential {sequential:?}"
        );
    }

    #[test]
    fn pace_runs_between_dispatches() {
        let owned: Vec<String> = (0..10).map(|i| format!("t{i}")).collect();
        let texts: Vec<&str> = owned.iter().map(String::as_str).collect();
        let paced = AtomicUsize::new(0);
        embed_documents_checkpointed(
            &texts,
            2,
            None,
            1,
            3,
            || {
                paced.fetch_add(1, Ordering::SeqCst);
            },
            |batch| Ok(batch.iter().map(|t| vec![value_of(t)]).collect()),
        )
        .unwrap();
        // 5 batches → paced before every dispatch except the first.
        assert_eq!(paced.load(Ordering::SeqCst), 4);
    }

    #[test]
    fn windowed_error_checkpoints_contiguous_prefix_and_resumes() {
        let dir = tempdir().unwrap();
        let ckpt = dir.path().join("ck.bin");
        let owned: Vec<String> = (0..8).map(|i| format!("t{i}")).collect();
        let texts: Vec<&str> = owned.iter().map(String::as_str).collect();

        // Window of 4 dispatches all 4 batches at once. Batch 2 (t4,t5) fails
        // fast; batches 0,1 complete *after* the failure and must still reach
        // the checkpoint; batch 3 completes but is past the failure, so it is
        // discarded (strict-prefix format).
        let r1 = embed_documents_checkpointed(
            &texts,
            2,
            Some(&ckpt),
            1,
            4,
            || {},
            |batch| {
                let first = value_of(batch[0]) as u64;
                if first == 4 {
                    anyhow::bail!("simulated outage");
                }
                std::thread::sleep(Duration::from_millis(20));
                Ok(batch.iter().map(|t| vec![value_of(t)]).collect())
            },
        );
        let err = format!("{:#}", r1.unwrap_err());
        assert!(err.contains("embed failed at 4/8"), "actual: {err}");
        assert!(ckpt.exists());

        // Resume: only the failed batch and the discarded tail re-embed.
        let seen: Mutex<Vec<String>> = Mutex::new(Vec::new());
        let out = embed_documents_checkpointed(
            &texts,
            2,
            Some(&ckpt),
            1,
            4,
            || {},
            |batch| {
                seen.lock()
                    .unwrap()
                    .extend(batch.iter().map(|t| t.to_string()));
                Ok(batch.iter().map(|t| vec![value_of(t)]).collect())
            },
        )
        .unwrap();
        let got: Vec<f32> = out.into_iter().map(|v| v[0]).collect();
        let expected: Vec<f32> = (0..8).map(|i| i as f32).collect();
        assert_eq!(got, expected);
        // Both resumed batches run concurrently, so observation order is a
        // race; only the *set* of re-embedded texts is the contract.
        let mut seen = seen.into_inner().unwrap();
        seen.sort();
        assert_eq!(seen, vec!["t4", "t5", "t6", "t7"]);
        assert!(!ckpt.exists(), "success should delete the checkpoint");
    }
}
