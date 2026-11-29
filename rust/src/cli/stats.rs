use std::path::PathBuf;
use std::{collections::BTreeMap, fs};

use anyhow::Result;
use clap::Args;

use crate::config;
use crate::index::manifest;
use crate::index::store;

#[derive(Args, Debug)]
pub struct StatsArgs {
    /// Path to config.toml.
    #[arg(long)]
    pub config: Option<PathBuf>,
}

pub fn run(args: StatsArgs) -> Result<()> {
    let cfg = config::load(args.config.as_deref())?;
    let index_dir = cfg.index_dir();

    if !store::index_exists(&index_dir)? {
        println!(
            "No active generation in {}. Run 'ragrep ingest' first.",
            index_dir.display()
        );
        return Ok(());
    }

    let m = store::runtime_manifest(&index_dir)?;
    let chunks = store::load_chunks(&index_dir)?;
    let id = m.generation_id.clone();
    let gen_dir = manifest::generation_dir(&index_dir, &id);

    println!("Index: {}", index_dir.display());
    println!("  Generation:   {}", id);
    println!("  Created (ms): {}", m.created_ms);
    match &m.embedder {
        Some(e) => println!("  Embedder:     {}/{} dim={}", e.provider, e.model, e.dim),
        None => println!("  Embedder:     none"),
    }
    println!("  Index kind:   {}", m.index_kind);
    if let Some(embeddings) = &m.embeddings {
        println!("  Vectors:      {}", embeddings.rows);
        println!("  Dim:          {}", embeddings.dim);
    }
    println!("  Chunks:       {}", chunks.len());

    let mut indexes: BTreeMap<String, usize> = BTreeMap::new();
    for chunk in chunks.iter() {
        *indexes.entry(chunk.index_id.to_string()).or_insert(0) += 1;
    }

    println!("  Indexes:");
    let mut index_counts: Vec<(String, usize)> = indexes.into_iter().collect();
    index_counts.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    for (index_id, count) in index_counts {
        println!("    {index_id}: {count}");
    }

    if let Some(embeddings) = &m.embeddings {
        println!(
            "  {}: {:.1} MB",
            manifest::FILE_EMBEDDINGS,
            bytes_mb(embeddings.bytes)
        );
    }
    println!(
        "  {}: {:.1} MB",
        manifest::FILE_CHUNKS,
        bytes_mb(m.chunks.bytes)
    );
    println!(
        "  {}: {:.1} MB",
        manifest::FILE_BM25,
        bytes_mb(m.bm25.bytes)
    );
    println!("  Generation dir: {}", gen_dir.display());

    let cache_dir = index_dir.join("embed_cache");
    if cache_dir.is_dir() {
        let mut entries = fs::read_dir(&cache_dir)?
            .filter_map(|entry| entry.ok())
            .filter(|entry| entry.path().is_file())
            .collect::<Vec<_>>();
        entries.sort_by_key(|entry| entry.file_name());
        for entry in entries {
            let name = entry.file_name();
            let name = name.to_string_lossy();
            println!("  embed_cache/{name}: {:.1} MB", file_mb(&entry.path())?);
        }
    }

    let all_gens = manifest::list_generation_ids(&index_dir)?;
    if all_gens.len() > 1 {
        println!("  Retained generations:");
        for g in all_gens {
            let marker = if g == id { " (active)" } else { "" };
            println!("    {g}{marker}");
        }
    }

    Ok(())
}

fn bytes_mb(bytes: u64) -> f64 {
    bytes as f64 / 1024.0 / 1024.0
}

fn file_mb(path: &std::path::Path) -> Result<f64> {
    Ok(fs::metadata(path)?.len() as f64 / 1024.0 / 1024.0)
}
