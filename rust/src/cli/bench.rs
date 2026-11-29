use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use clap::{Args, Subcommand};
use serde::Serialize;

use crate::config;
use crate::index::manifest::EmbedderManifest;
use crate::index::{chunks, store};
use crate::models::MetaValue;

#[derive(Args, Debug)]
pub struct BenchArgs {
    #[command(subcommand)]
    pub cmd: BenchCmd,
}

#[derive(Subcommand, Debug)]
pub enum BenchCmd {
    /// Export the active generation as JSONL for benchmark adapters.
    ExportVectors(ExportVectorsArgs),
    /// Embed benchmark queries as JSONL for vector-database adapters.
    EmbedQueries(EmbedQueriesArgs),
    /// Measure a keyword-only engine in process: publish, load, lexical
    /// latency, and memory across single-record republishes. Prints JSON.
    Keyword(KeywordArgs),
}

#[derive(Args, Debug)]
pub struct KeywordArgs {
    /// Empty or missing directory the engine writes its index into.
    #[arg(long)]
    pub dir: PathBuf,

    /// Raw directory that holds `history/records.jsonl` (document records).
    #[arg(long)]
    pub raw: PathBuf,

    /// JSON object with `common`, `middle`, `rare` and `pair` query lists.
    #[arg(long)]
    pub queries: PathBuf,
}

#[derive(Args, Debug)]
pub struct ExportVectorsArgs {
    /// Path to config.toml.
    #[arg(long)]
    pub config: Option<PathBuf>,

    /// Output JSONL path.
    #[arg(long)]
    pub out: PathBuf,
}

#[derive(Args, Debug)]
pub struct EmbedQueriesArgs {
    /// Path to config.toml.
    #[arg(long)]
    pub config: Option<PathBuf>,

    /// TSV file with query_id<TAB>query text rows.
    #[arg(long)]
    pub queries: PathBuf,

    /// Output JSONL path.
    #[arg(long)]
    pub out: PathBuf,
}

#[derive(Serialize)]
struct VectorRow<'a> {
    id: &'a str,
    doc_id: &'a str,
    record_id: &'a str,
    index_id: &'a str,
    title: &'a str,
    text: &'a str,
    metadata: &'a std::collections::BTreeMap<String, MetaValue>,
    vector: &'a [f32],
}

#[derive(Serialize)]
struct ManifestRow<'a> {
    kind: &'static str,
    generation_id: Option<&'a str>,
    provider: &'a str,
    model: &'a str,
    dim: u32,
    rows: u32,
}

#[derive(Debug, PartialEq, Eq)]
struct QueryInput {
    id: String,
    text: String,
}

#[derive(Serialize)]
struct QueryRow<'a> {
    id: &'a str,
    text: &'a str,
    vector: &'a [f32],
}

pub fn run(args: BenchArgs) -> Result<()> {
    match args.cmd {
        BenchCmd::ExportVectors(a) => export_vectors(a),
        BenchCmd::EmbedQueries(a) => embed_queries(a),
        BenchCmd::Keyword(a) => keyword::run(a),
    }
}

fn export_vectors(args: ExportVectorsArgs) -> Result<()> {
    let cfg = config::load(args.config.as_deref())?;
    let embedder = crate::embed::make_configured(&cfg.embedding)?;
    if let Some(parent) = args.out.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating {}", parent.display()))?;
    }
    let file =
        File::create(&args.out).with_context(|| format!("creating {}", args.out.display()))?;
    let writer = std::cell::RefCell::new(BufWriter::new(file));
    let mut rows = 0usize;
    let mut generation_id = String::new();
    store::stream_vector_export(
        &cfg.index_dir(),
        &EmbedderManifest::from(embedder.as_ref()),
        |manifest| {
            generation_id = manifest.generation_id.clone();
            let (Some(embedder), Some(embeddings)) = (&manifest.embedder, &manifest.embeddings)
            else {
                anyhow::bail!("generation {} has no vectors", manifest.generation_id);
            };
            let manifest = ManifestRow {
                kind: "manifest",
                generation_id: Some(&manifest.generation_id),
                provider: &embedder.provider,
                model: &embedder.model,
                dim: embedder.dim,
                rows: embeddings.rows,
            };
            let mut writer = writer.borrow_mut();
            serde_json::to_writer(&mut *writer, &manifest)
                .context("writing vector export manifest")?;
            writer.write_all(b"\n")?;
            Ok(())
        },
        |chunk, vector| {
            rows += 1;
            let mut writer = writer.borrow_mut();
            write_vector_row(&mut writer, chunk, vector)
        },
    )?;
    writer.borrow_mut().flush()?;
    eprintln!(
        "exported {} vectors from generation {} to {}",
        rows,
        generation_id,
        args.out.display()
    );
    Ok(())
}

fn embed_queries(args: EmbedQueriesArgs) -> Result<()> {
    let cfg = config::load(args.config.as_deref())?;
    let embedder = crate::embed::make_configured(&cfg.embedding)?;
    let queries = read_queries(&args.queries)?;
    if let Some(parent) = args.out.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating {}", parent.display()))?;
    }
    let file =
        File::create(&args.out).with_context(|| format!("creating {}", args.out.display()))?;
    let mut writer = BufWriter::new(file);
    let manifest = ManifestRow {
        kind: "manifest",
        generation_id: None,
        provider: embedder.provider(),
        model: embedder.model(),
        dim: embedder.dim() as u32,
        rows: queries.len() as u32,
    };
    serde_json::to_writer(&mut writer, &manifest).context("writing query export manifest")?;
    writer.write_all(b"\n")?;
    let query_texts = queries
        .iter()
        .map(|query| query.text.as_str())
        .collect::<Vec<_>>();
    let vectors = embedder
        .embed_queries(&query_texts, cfg.ingest.batch_size)
        .context("embedding benchmark query batch")?;
    if vectors.len() != queries.len() {
        anyhow::bail!(
            "embedded {} query vectors for {} queries",
            vectors.len(),
            queries.len()
        );
    }
    for (query, vector) in queries.iter().zip(vectors.iter()) {
        if vector.len() != embedder.dim() {
            anyhow::bail!(
                "query {} embedded to dim {}; expected {}",
                query.id,
                vector.len(),
                embedder.dim()
            );
        }
        let row = QueryRow {
            id: &query.id,
            text: &query.text,
            vector,
        };
        serde_json::to_writer(&mut writer, &row).context("writing query vector row")?;
        writer.write_all(b"\n")?;
    }
    writer.flush()?;
    eprintln!(
        "exported {} query vectors to {}",
        queries.len(),
        args.out.display()
    );
    Ok(())
}

fn read_queries(path: &Path) -> Result<Vec<QueryInput>> {
    let content =
        std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let mut rows = Vec::new();
    for (line_no, line) in content.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let Some((id, text)) = line.split_once('\t') else {
            anyhow::bail!(
                "invalid query row {} in {}; expected query_id<TAB>query text",
                line_no + 1,
                path.display()
            );
        };
        if id.trim().is_empty() || text.trim().is_empty() {
            anyhow::bail!(
                "invalid query row {} in {}; id and text must be non-empty",
                line_no + 1,
                path.display()
            );
        }
        rows.push(QueryInput {
            id: id.to_string(),
            text: text.to_string(),
        });
    }
    Ok(rows)
}

/// The in-process keyword benchmark behind `ragrep bench keyword`.
mod keyword {
    use std::collections::BTreeMap;
    use std::num::NonZeroUsize;
    use std::path::Path;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use anyhow::{bail, Context, Result};
    use serde::Deserialize;
    use serde_json::{json, Value};

    use super::KeywordArgs;
    use crate::config::{Config, IndexConfig};
    use crate::index::manifest;
    use crate::ingest::plugin::Target;
    use crate::ingest::{records, Source};
    use crate::models::{Document, MetaValue};
    use ragrep_engine::{search, Engine};

    const INDEX: &str = "history";
    const GROUPS: [&str; 4] = ["common", "middle", "rare", "pair"];
    /// Passes over every query list, as in the server measurement.
    const PASSES: usize = 3;
    const REPUBLISHES: usize = 4;
    const HITS: usize = 20;
    const FOOTPRINT_SAMPLE: Duration = Duration::from_millis(5);
    /// Wait after a republish returns before the settled footprint is read.
    const SETTLE: Duration = Duration::from_secs(1);

    #[derive(Deserialize)]
    struct Queries {
        common: Vec<String>,
        middle: Vec<String>,
        rare: Vec<String>,
        pair: Vec<String>,
    }

    /// The raw records with at most one record replaced, the way a caller's
    /// database would hand the engine a changed row.
    struct Edited<'a> {
        records: records::Jsonl<'a>,
        replacement: Option<Document>,
    }

    impl Source for Edited<'_> {
        fn documents(
            &self,
            target: &Target,
            emit: &mut dyn FnMut(Document) -> Result<()>,
        ) -> Result<()> {
            self.records.documents(target, emit)?;
            match &self.replacement {
                Some(doc) => emit(doc.clone()),
                None => Ok(()),
            }
        }
    }

    pub fn run(args: KeywordArgs) -> Result<()> {
        if args.dir.exists()
            && std::fs::read_dir(&args.dir)
                .with_context(|| format!("reading {}", args.dir.display()))?
                .next()
                .is_some()
        {
            bail!("{} must be empty or missing", args.dir.display());
        }
        let raw = std::fs::read_to_string(&args.queries)
            .with_context(|| format!("reading {}", args.queries.display()))?;
        let queries: Queries = serde_json::from_str(&raw)
            .with_context(|| format!("parsing {}", args.queries.display()))?;
        let groups = [
            &queries.common,
            &queries.middle,
            &queries.rare,
            &queries.pair,
        ];
        let mut cfg = Config::default();
        cfg.data.raw_dir = args.raw.display().to_string();
        cfg.data.index_dir = args.dir.display().to_string();
        cfg.data.retain_generations = NonZeroUsize::MIN;
        cfg.reranker.provider = "none".into();
        cfg.indexes = vec![IndexConfig {
            id: INDEX.into(),
            connector: "document".into(),
            metadata_indexes: vec!["source_id".into(), "kind".into()],
        }];
        let sampler = Sampler::start()?;

        let mut engine = Engine::open(cfg.clone(), None)?;
        let records = records::Jsonl(&args.raw);
        let source = Edited {
            records,
            replacement: None,
        };
        let publish = sampler.measure(|| engine.publish(INDEX, &source, None, &|_| {}))?;
        let generation = generation_files(&args.dir)?;

        drop(engine);
        let released = footprint::read()?.now;
        let started = Instant::now();
        engine = Engine::open(cfg, None)?;
        let load_seconds = started.elapsed().as_secs_f64();
        let loaded = footprint::read()?.now;

        let mut lexical = serde_json::Map::new();
        let mut all = Vec::new();
        let mut all_hits = 0usize;
        for (name, group) in GROUPS.iter().zip(groups) {
            let mut samples = Vec::new();
            let mut hits = 0usize;
            for _ in 0..PASSES {
                for q in group {
                    let started = Instant::now();
                    let output = engine.search(&lexical_query(q), None)?;
                    samples.push(started.elapsed().as_secs_f64() * 1000.0);
                    hits += output.hits.len();
                }
            }
            all.extend_from_slice(&samples);
            all_hits += hits;
            lexical.insert((*name).into(), latency(samples, hits));
        }
        lexical.insert("all".into(), latency(all, all_hits));
        let after_queries = footprint::read()?.now;

        let mut republishes = Vec::new();
        for round in 1..=REPUBLISHES {
            let marker = format!("zzqmarker{round}");
            let source = Edited {
                records,
                replacement: Some(edited_record(round, &marker)),
            };
            let measured = sampler
                .measure(|| engine.publish(INDEX, &source, Some(round.to_string()), &|_| {}))?;
            let found = engine.search(&lexical_query(&marker), None)?.hits.len();
            std::thread::sleep(SETTLE);
            let settled = footprint::read()?.now;
            republishes.push(json!({
                "round": round,
                "seconds": round2(measured.seconds),
                "peak_footprint_mb": mb(measured.peak),
                "footprint_mb": mb(measured.after),
                "settled_footprint_mb": mb(settled),
                "found": found,
            }));
        }

        let report = json!({
            "chunks": publish.value.chunks,
            "publish": {
                "seconds": round2(publish.seconds),
                "peak_footprint_mb": mb(publish.peak),
                "footprint_mb": mb(publish.after),
            },
            "generation": generation,
            "load": {
                "seconds": round2(load_seconds),
                "footprint_mb_before": mb(released),
                "footprint_mb": mb(loaded),
            },
            "lexical": lexical,
            "after_queries_footprint_mb": mb(after_queries),
            "republish": republishes,
            "peak_footprint_mb": mb(footprint::read()?.peak),
        });
        println!("{}", serde_json::to_string_pretty(&report)?);
        Ok(())
    }

    fn lexical_query(q: &str) -> search::Query {
        search::Query {
            q: q.into(),
            mode: "lexical".into(),
            n: HITS,
            offset: 0,
            cursor: None,
            index: Some(INDEX.into()),
            filter: None,
            filters: Vec::new(),
            after: None,
            before: None,
            context: 0,
            full: false,
            scores: false,
            metadata: false,
            total_matches: Some(false),
            source_ids: None,
            rerank: false,
        }
    }

    fn edited_record(round: usize, marker: &str) -> Document {
        let record_id = format!("history-{round:06}");
        Document {
            id: format!("{INDEX}:{record_id}"),
            index_id: INDEX.into(),
            record_id,
            content: format!("{marker} edited content for republish round {round}"),
            title: "edited".into(),
            metadata: BTreeMap::from([
                ("kind".into(), MetaValue::Str("history".into())),
                ("source_id".into(), MetaValue::Str("history".into())),
            ]),
            assets: Vec::new(),
        }
    }

    fn latency(mut samples: Vec<f64>, hits: usize) -> Value {
        samples.sort_by(f64::total_cmp);
        let n = samples.len();
        let at = |q: f64| samples[((n as f64 * q).ceil() as usize).clamp(1, n) - 1];
        json!({
            "n": n,
            "p50_ms": round2(at(0.50)),
            "p95_ms": round2(at(0.95)),
            "max_ms": round2(samples[n - 1]),
            "mean_hits": round2(hits as f64 / n as f64),
        })
    }

    fn generation_files(index_dir: &Path) -> Result<Value> {
        let id = manifest::read_current(index_dir)?.context("no active generation")?;
        let mut files = serde_json::Map::new();
        let mut total = 0u64;
        for entry in std::fs::read_dir(manifest::generation_dir(index_dir, &id))? {
            let entry = entry?;
            let bytes = entry.metadata()?.len();
            total += bytes;
            files.insert(entry.file_name().to_string_lossy().into(), json!(mb(bytes)));
        }
        Ok(json!({ "id": id, "files_mb": files, "total_mb": mb(total) }))
    }

    fn mb(bytes: u64) -> f64 {
        round2(bytes as f64 / f64::from(1 << 20))
    }

    fn round2(value: f64) -> f64 {
        (value * 100.0).round() / 100.0
    }

    struct Measured<T> {
        value: T,
        seconds: f64,
        /// Highest sampled footprint while the call ran, in bytes.
        peak: u64,
        /// Footprint when the call returned, in bytes.
        after: u64,
    }

    /// Samples the process footprint on a thread so each measured call reports
    /// its own peak; the Mach ledger peak only ever rises over the process life.
    struct Sampler {
        peak: Arc<AtomicU64>,
        stop: Arc<AtomicBool>,
        thread: Option<std::thread::JoinHandle<()>>,
    }

    impl Sampler {
        fn start() -> Result<Self> {
            footprint::read()?;
            let peak = Arc::new(AtomicU64::new(0));
            let stop = Arc::new(AtomicBool::new(false));
            let thread = {
                let (peak, stop) = (Arc::clone(&peak), Arc::clone(&stop));
                std::thread::Builder::new()
                    .name("ragrep-footprint".into())
                    .spawn(move || {
                        while !stop.load(Ordering::Relaxed) {
                            if let Ok(sample) = footprint::read() {
                                peak.fetch_max(sample.now, Ordering::Relaxed);
                            }
                            std::thread::sleep(FOOTPRINT_SAMPLE);
                        }
                    })?
            };
            Ok(Self {
                peak,
                stop,
                thread: Some(thread),
            })
        }

        fn measure<T>(&self, call: impl FnOnce() -> Result<T>) -> Result<Measured<T>> {
            self.peak.store(footprint::read()?.now, Ordering::Relaxed);
            let started = Instant::now();
            let value = call()?;
            let seconds = started.elapsed().as_secs_f64();
            let after = footprint::read()?.now;
            Ok(Measured {
                value,
                seconds,
                peak: self.peak.load(Ordering::Relaxed).max(after),
                after,
            })
        }
    }

    impl Drop for Sampler {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::Relaxed);
            if let Some(thread) = self.thread.take() {
                let _ = thread.join();
            }
        }
    }

    /// Physical footprint as the `footprint` tool reports it.
    mod footprint {
        use anyhow::Result;

        pub struct Footprint {
            pub now: u64,
            /// Highest footprint over the life of the process.
            pub peak: u64,
        }

        #[cfg(target_os = "macos")]
        pub fn read() -> Result<Footprint> {
            /// Leading fields of `task_vm_info` (mach/task_info.h) through
            /// `phys_footprint`; the kernel fills as many words as the count names.
            #[repr(C)]
            #[derive(Default)]
            struct TaskVmInfo {
                virtual_size: u64,
                region_count: i32,
                page_size: i32,
                resident_size: u64,
                resident_size_peak: u64,
                device: u64,
                device_peak: u64,
                internal: u64,
                internal_peak: u64,
                external: u64,
                external_peak: u64,
                reusable: u64,
                reusable_peak: u64,
                purgeable_volatile_pmap: u64,
                purgeable_volatile_resident: u64,
                purgeable_volatile_virtual: u64,
                compressed: u64,
                compressed_peak: u64,
                compressed_lifetime: u64,
                phys_footprint: u64,
            }
            const TASK_VM_INFO: libc::task_flavor_t = 22;

            let mut info = TaskVmInfo::default();
            let mut count = (std::mem::size_of::<TaskVmInfo>()
                / std::mem::size_of::<libc::natural_t>())
                as libc::mach_msg_type_number_t;
            // SAFETY: `info` is a writable, properly aligned buffer of `count`
            // natural_t words, the layout task_info fills for TASK_VM_INFO.
            #[allow(deprecated)]
            let status = unsafe {
                libc::task_info(
                    libc::mach_task_self(),
                    TASK_VM_INFO,
                    (&mut info as *mut TaskVmInfo).cast(),
                    &mut count,
                )
            };
            if status != libc::KERN_SUCCESS {
                anyhow::bail!("task_info(TASK_VM_INFO) failed with {status}");
            }
            // SAFETY: an all-zero rusage_info_v4 is valid; proc_pid_rusage fills it.
            let mut usage: libc::rusage_info_v4 = unsafe { std::mem::zeroed() };
            // SAFETY: the buffer is a rusage_info_v4, the struct RUSAGE_INFO_V4 names.
            let status = unsafe {
                libc::proc_pid_rusage(
                    std::process::id() as libc::c_int,
                    libc::RUSAGE_INFO_V4,
                    (&mut usage as *mut libc::rusage_info_v4).cast(),
                )
            };
            if status != 0 {
                anyhow::bail!(
                    "proc_pid_rusage failed: {}",
                    std::io::Error::last_os_error()
                );
            }
            Ok(Footprint {
                now: info.phys_footprint,
                peak: usage.ri_lifetime_max_phys_footprint,
            })
        }

        #[cfg(not(target_os = "macos"))]
        pub fn read() -> Result<Footprint> {
            anyhow::bail!("the keyword bench reads the Mach physical footprint; run it on macOS")
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn latency_reports_nearest_rank_percentiles() {
            let samples: Vec<f64> = (1..=20).rev().map(f64::from).collect();
            let report = latency(samples, 40);
            assert_eq!(report["n"], 20);
            assert_eq!(report["p50_ms"], 10.0);
            assert_eq!(report["p95_ms"], 19.0);
            assert_eq!(report["max_ms"], 20.0);
            assert_eq!(report["mean_hits"], 2.0);
        }

        #[cfg(target_os = "macos")]
        #[test]
        fn footprint_tracks_a_touched_allocation() {
            let before = footprint::read().unwrap();
            let block = vec![1u8; 64 << 20];
            let during = footprint::read().unwrap();
            assert!(
                during.now >= before.now + (48 << 20),
                "{} -> {}",
                before.now,
                during.now
            );
            assert!(during.peak >= during.now);
            drop(block);
        }
    }
}

fn write_vector_row(
    writer: &mut BufWriter<File>,
    chunk: chunks::Ref<'_>,
    vector: &[f32],
) -> Result<()> {
    let metadata = chunk.metadata.to_map();
    let row = VectorRow {
        id: chunk.id,
        doc_id: chunk.doc_id,
        record_id: chunk.record_id,
        index_id: chunk.index_id,
        title: chunk.title,
        text: chunk.content,
        metadata: &metadata,
        vector,
    };
    serde_json::to_writer(&mut *writer, &row).context("writing vector row")?;
    writer.write_all(b"\n")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_queries_accepts_tsv_rows() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("queries.tsv");
        std::fs::write(&path, "q1\talpha beta\n\nq2\tgamma\n").unwrap();

        let rows = read_queries(&path).unwrap();

        assert_eq!(
            rows,
            vec![
                QueryInput {
                    id: "q1".to_string(),
                    text: "alpha beta".to_string()
                },
                QueryInput {
                    id: "q2".to_string(),
                    text: "gamma".to_string()
                }
            ]
        );
    }

    #[test]
    fn read_queries_rejects_rows_without_tab() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("queries.tsv");
        std::fs::write(&path, "q1 only text\n").unwrap();

        let err = read_queries(&path).unwrap_err();

        assert!(err.to_string().contains("expected query_id<TAB>query text"));
    }
}
