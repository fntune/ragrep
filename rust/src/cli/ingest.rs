use std::path::PathBuf;

use anyhow::{anyhow, Context, Result};
use clap::Args;

use crate::config;
use crate::embed;
use crate::ingest::plugin::IndexRegistry;
use crate::ingest::{pipeline, records};

#[derive(Args, Debug)]
pub struct IngestArgs {
    /// Re-embed everything (ignore the embedding cache).
    #[arg(long)]
    pub force: bool,

    /// Limit to one index by id. Omit to ingest every configured index.
    #[arg(short = 'i', long)]
    pub index: Option<String>,

    /// Path to config.toml.
    #[arg(long)]
    pub config: Option<PathBuf>,

    /// Cancel ingestion when the parent's stdin pipe closes.
    #[arg(long)]
    pub exit_on_stdin_eof: bool,
}

pub fn run(args: IngestArgs) -> Result<()> {
    if !args.exit_on_stdin_eof {
        return run_ingest(args);
    }
    let (sender, receiver) = std::sync::mpsc::channel();
    let parent_closed = sender.clone();
    super::parent::watch_stdin_eof(move || {
        let _ = parent_closed.send(Err(anyhow!("ingestion cancelled: parent stdin closed")));
    })?;
    // Return to main promptly even if a provider request is blocked. Process
    // exit stops the worker; an unfinished generation never replaces CURRENT.
    std::thread::Builder::new()
        .name("ragrep-managed-ingest".into())
        .spawn(move || {
            let _ = sender.send(run_ingest(args));
        })?;
    receiver
        .recv()
        .context("managed ingestion worker stopped")?
}

fn run_ingest(args: IngestArgs) -> Result<()> {
    // Pre-warm rayon (chunk + future parallel-normalize benefit) the same way
    // cli::search::run does — fire-and-forget so its init overlaps with config load.
    std::thread::spawn(|| {
        use rayon::prelude::*;
        [0u8; 1].par_iter().for_each(|_| ());
    });

    init_tracing();
    let cfg = config::load(args.config.as_deref())?;
    let registry = IndexRegistry::from_config(&cfg.indexes)?;

    let embedder = embed::make_configured(&cfg.embedding)?;
    let raw_dir = cfg.raw_dir();
    let stats = pipeline::run(
        pipeline::Input {
            cfg: &cfg,
            registry: &registry,
            embedder: Some(embedder.as_ref()),
            source: &records::Jsonl(&raw_dir),
            index: args.index.as_deref(),
            force: args.force,
            mark: None,
        },
        &|_| {},
    )?
    .stats;

    if stats.documents == 0 && stats.chunks == 0 {
        eprintln!("(no documents found in {})", cfg.raw_dir().display());
        return Ok(());
    }

    println!(
        "\nIngestion complete: {} docs → {} chunks in {:.1}s",
        stats.documents, stats.chunks, stats.elapsed_s
    );
    for (index_id, count) in &stats.indexes {
        println!("  {index_id}: {count}");
    }

    Ok(())
}

fn init_tracing() {
    use tracing_subscriber::{fmt, EnvFilter};
    let _ = fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .with_target(false)
        .with_writer(std::io::stderr)
        .try_init();
}
