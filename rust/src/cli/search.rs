use std::path::PathBuf;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use clap::Args;
use serde::Serialize;

use crate::config;
use crate::embed;
use crate::index::manifest::EmbedderManifest;
use crate::index::store;
use crate::ingest::plugin::{self, IndexRegistry};
use crate::models::{Asset, MetaValue, Modality, SearchResult};
use crate::query;
use crate::splash;

#[derive(Args, Debug)]
pub struct SearchArgs {
    /// Search term (positional).
    pub term: String,

    /// Number of results.
    #[arg(short, long, default_value_t = 5)]
    pub n: usize,

    /// Scope the search to one index by id.
    #[arg(short = 'i', long)]
    pub index: Option<String>,

    /// Search mode.
    #[arg(short = 'm', long, default_value = "hybrid", value_parser = ["grep", "semantic", "hybrid"])]
    pub mode: String,

    /// Repeatable metadata filter, AND-combined, substring match.
    #[arg(short = 'f', long = "filter", value_name = "KEY=VAL")]
    pub filter: Vec<String>,

    /// Inclusive lower date bound (YYYY-MM-DD or relative: 3m, 2w, 90d, 1y).
    #[arg(long)]
    pub after: Option<String>,

    /// Exclusive upper date bound.
    #[arg(long)]
    pub before: Option<String>,

    /// Snippet length in chars (0 disables).
    #[arg(short, long, default_value_t = 200)]
    pub context: usize,

    /// Show full chunk content.
    #[arg(long)]
    pub full: bool,

    /// JSON output (for agents/scripts).
    #[arg(long)]
    pub json: bool,

    /// Include scores in JSON output.
    #[arg(long)]
    pub scores: bool,

    /// Include metadata in JSON output.
    #[arg(long)]
    pub metadata: bool,

    /// Server URL. Omit for local mode.
    #[arg(long, env = "RAGREP_SERVER")]
    pub server: Option<String>,

    /// Path to config.toml.
    #[arg(long)]
    pub config: Option<PathBuf>,
}

pub fn run(args: SearchArgs) -> Result<()> {
    let wall_start = Instant::now();

    if let Some(server) = args.server.as_deref() {
        run_proxy(server, &args)?;
        eprintln!(
            "\n({:.2}s wall, server mode)",
            wall_start.elapsed().as_secs_f32()
        );
        return Ok(());
    }

    // Hide rayon's first-call thread-pool init (~6ms) behind config + msgpack
    // load so the search loop measures the steady-state ~2ms instead of ~8ms.
    std::thread::spawn(|| {
        use rayon::prelude::*;
        [0u8; 1].par_iter().for_each(|_| ());
    });

    let cfg = config::load(args.config.as_deref())?;
    let registry = IndexRegistry::from_config(&cfg.indexes)?;
    plugin::scope(&registry, args.index.as_deref())?;
    let dir = cfg.index_dir();

    match args.mode.as_str() {
        "grep" => run_grep(&dir, &args),
        "semantic" => run_semantic(&dir, &cfg, &args),
        "hybrid" => run_hybrid(&dir, &cfg, &args),
        m => bail!("unknown mode: {m}"),
    }?;

    eprintln!(
        "\n({:.2}s wall, local mode)",
        wall_start.elapsed().as_secs_f32()
    );
    Ok(())
}

fn run_proxy(server: &str, args: &SearchArgs) -> Result<()> {
    use std::time::Duration;

    let url = format!("{}/search", server.trim_end_matches('/'));
    let client = reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(180))
        .build()
        .context("building HTTP client")?;

    let n_str = args.n.to_string();
    let context_str = args.context.to_string();
    let full_str = args.full.to_string();
    let scores_str = args.scores.to_string();
    let metadata_str = args.metadata.to_string();
    let mut params: Vec<(&str, &str)> = vec![
        ("q", args.term.as_str()),
        ("mode", &args.mode),
        ("n", &n_str),
        ("context", &context_str),
        ("full", &full_str),
        ("scores", &scores_str),
        ("metadata", &metadata_str),
    ];
    if let Some(index) = args.index.as_deref() {
        params.push(("index", index));
    }
    let filter_joined = args.filter.join(",");
    if !filter_joined.is_empty() {
        params.push(("filter", &filter_joined));
    }
    if let Some(a) = args.after.as_deref() {
        params.push(("after", a));
    }
    if let Some(b) = args.before.as_deref() {
        params.push(("before", b));
    }

    let mut request = client.get(&url).query(&params);
    if let Some(token) = server_auth_token() {
        request = request.bearer_auth(token);
    }
    let resp = request
        .send()
        .with_context(|| format!("contacting server at {server}"))?;

    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().unwrap_or_default();
        bail!("server returned {status}: {body}");
    }
    let body = resp.text().context("reading server response body")?;

    if args.json {
        println!("{body}");
        return Ok(());
    }

    let payload: ServerPayload =
        serde_json::from_str(&body).context("parsing server response (expected JSON)")?;

    if payload.mode == "grep" {
        if let Some(t) = payload.total_matches {
            println!("{} chunks match '{}'\n", t, args.term);
        }
    } else {
        println!(
            "Top {} results for '{}'\n",
            payload.results.len(),
            args.term
        );
    }
    for r in &payload.results {
        let score_str = if args.scores {
            server_scores_inline(r)
        } else {
            String::new()
        };
        println!(
            "  [{}] [{}] {}  {}",
            r.rank,
            r.index_id,
            truncate_title(&r.title),
            score_str
        );
        println!("      id: {}", r.id);
        println!("      record_id: {}", r.record_id);
        if let Some(c) = &r.content {
            println!("      {}", c);
        } else if let Some(s) = &r.snippet {
            println!("      {}", s);
        }
    }
    Ok(())
}

/// Bearer token for talking to a protected `ragrep serve`, read from
/// `RAGREP_AUTH_TOKEN` (the same env the server uses). `None` when unset.
fn server_auth_token() -> Option<String> {
    std::env::var("RAGREP_AUTH_TOKEN")
        .ok()
        .map(|t| t.trim().to_string())
        .filter(|t| !t.is_empty())
}

#[derive(serde::Deserialize)]
struct ServerPayload {
    mode: String,
    #[serde(default)]
    total_matches: Option<usize>,
    results: Vec<ServerResult>,
}

#[derive(serde::Deserialize)]
struct ServerResult {
    rank: usize,
    id: String,
    index_id: String,
    record_id: String,
    title: String,
    #[serde(default)]
    snippet: Option<String>,
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    score: Option<f64>,
    #[serde(default)]
    rerank: Option<f64>,
    #[serde(default)]
    rrf: Option<f64>,
    #[serde(default)]
    dense: Option<f64>,
    #[serde(default)]
    bm25: Option<f64>,
}

fn server_scores_inline(r: &ServerResult) -> String {
    let mut parts = Vec::new();
    if let Some(v) = r.score {
        parts.push(format!("score={v:.3}"));
    }
    if let Some(v) = r.rerank {
        parts.push(format!("rerank={v:.3}"));
    }
    if let Some(v) = r.rrf {
        parts.push(format!("rrf={v:.3}"));
    }
    if let Some(v) = r.dense {
        parts.push(format!("dense={v:.3}"));
    }
    if let Some(v) = r.bm25 {
        parts.push(format!("bm25={v:.3}"));
    }
    parts.join("  ")
}

fn run_grep(dir: &std::path::Path, args: &SearchArgs) -> Result<()> {
    if !store::index_exists(dir)? {
        splash::print();
        return Ok(());
    }

    let chunks = store::load_chunks(dir)?;
    let after = args
        .after
        .as_deref()
        .map(query::filters::parse_date)
        .transpose()?;
    let before = args
        .before
        .as_deref()
        .map(query::filters::parse_date)
        .transpose()?;
    let filt = query::Filters::new(
        args.index.as_deref(),
        query::filters::parse_filters(&args.filter)?,
        after.as_deref(),
        before.as_deref(),
    )?;
    let result = query::grep(&chunks, &args.term, &filt, args.n);

    if args.json {
        print_json(
            &result.query,
            "grep",
            result.total_matches,
            &result.hits,
            args,
        )?;
    } else {
        print_human(
            &result.query,
            "grep",
            result.total_matches,
            &result.hits,
            args,
        );
    }
    Ok(())
}

fn run_semantic(
    dir: &std::path::Path,
    cfg: &crate::config::Config,
    args: &SearchArgs,
) -> Result<()> {
    if !store::index_exists(dir)? {
        splash::print();
        return Ok(());
    }

    let embedder = embed::make_configured(&cfg.embedding)?;
    let runtime = store::load_runtime(dir, &EmbedderManifest::from(embedder.as_ref()))?;
    let query_emb = embedder.embed_query(&args.term)?;

    let after = args
        .after
        .as_deref()
        .map(query::filters::parse_date)
        .transpose()?;
    let before = args
        .before
        .as_deref()
        .map(query::filters::parse_date)
        .transpose()?;
    let filt = query::Filters::new(
        args.index.as_deref(),
        query::filters::parse_filters(&args.filter)?,
        after.as_deref(),
        before.as_deref(),
    )?;
    let result = query::semantic(
        runtime
            .dense
            .as_deref()
            .context("generation has no vectors")?,
        &runtime.chunks,
        &args.term,
        &query_emb,
        &filt,
        args.n,
        cfg.retrieval.dense_overfetch_initial,
        cfg.retrieval.dense_overfetch_max,
    );

    if args.json {
        print_json(&result.query, "semantic", None, &result.hits, args)?;
    } else {
        print_human(&result.query, "semantic", None, &result.hits, args);
    }
    Ok(())
}

fn run_hybrid(dir: &std::path::Path, cfg: &crate::config::Config, args: &SearchArgs) -> Result<()> {
    if !store::index_exists(dir)? {
        splash::print();
        return Ok(());
    }

    let embedder = embed::make_configured(&cfg.embedding)?;
    let runtime = store::load_runtime(dir, &EmbedderManifest::from(embedder.as_ref()))?;
    let query_emb = embedder.embed_query(&args.term)?;

    let after = args
        .after
        .as_deref()
        .map(query::filters::parse_date)
        .transpose()?;
    let before = args
        .before
        .as_deref()
        .map(query::filters::parse_date)
        .transpose()?;
    let result = query::hybrid(
        runtime
            .dense
            .as_deref()
            .context("generation has no vectors")?,
        &runtime.bm25,
        &runtime.chunks,
        &args.term,
        &query_emb,
        query::HybridOpts {
            n: args.n,
            top_k_dense: cfg.retrieval.top_k_dense,
            top_k_bm25: cfg.retrieval.top_k_bm25,
            dense_overfetch_initial: cfg.retrieval.dense_overfetch_initial,
            dense_overfetch_max: cfg.retrieval.dense_overfetch_max,
            rerank_pool: (args.n * 4).max(cfg.retrieval.top_k_rerank),
            rrf_k: cfg.retrieval.rrf_k,
            rerank_provider: &cfg.reranker.provider,
            rerank_model: &cfg.reranker.model_name,
            // One-shot CLI query: no per-server breaker to guard the call.
            rerank_breaker: None,
            candidates: None,
            bm25_candidate_scope: None,
            dense_search_cache: None,
            bm25_score_cache: None,
            stage_observer: None,
            filters: query::Filters::new(
                args.index.as_deref(),
                query::filters::parse_filters(&args.filter)?,
                after.as_deref(),
                before.as_deref(),
            )?,
        },
    )?;

    if args.json {
        print_json(&result.query, "hybrid", None, &result.hits, args)?;
    } else {
        print_human(&result.query, "hybrid", None, &result.hits, args);
    }
    Ok(())
}

fn print_human(
    term: &str,
    mode: &str,
    total: Option<usize>,
    hits: &[query::Hit],
    args: &SearchArgs,
) {
    if mode == "grep" {
        if let Some(t) = total {
            println!("{} chunks match '{}'\n", t, term);
        }
    } else {
        println!("Top {} results for '{}'\n", hits.len(), term);
    }
    for h in hits {
        let r = &h.result;
        let score_str = if args.scores {
            scores_inline(r, mode)
        } else {
            String::new()
        };
        println!(
            "  [{}] [{}] {}  {}",
            h.rank,
            r.index_id,
            truncate_title(&r.title),
            score_str
        );
        println!("      id: {}", r.chunk_id);
        println!("      record_id: {}", r.record_id);
        if args.full {
            println!("      {}", r.content);
        } else if args.context > 0 {
            println!("      {}", snippet(&r.content, args.context, term));
        }
    }
}

fn scores_inline(r: &SearchResult, mode: &str) -> String {
    let mut parts = Vec::new();
    match mode {
        "semantic" => parts.push(format!("score={:.3}", r.dense_score)),
        "hybrid" => {
            parts.push(format!("rerank={:.3}", r.rerank_score));
            parts.push(format!("rrf={:.3}", r.rrf_score));
            parts.push(format!("dense={:.3}", r.dense_score));
            parts.push(format!("bm25={:.3}", r.bm25_score));
        }
        _ => {}
    }
    parts.join("  ")
}

#[derive(Serialize)]
struct JsonHit<'a> {
    rank: usize,
    id: &'a str,
    index_id: &'a str,
    record_id: &'a str,
    title: String,
    modality: Modality,
    #[serde(skip_serializing_if = "Option::is_none")]
    asset: Option<&'a Asset>,
    #[serde(skip_serializing_if = "Option::is_none")]
    snippet: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    score: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    rerank: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    rrf: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    dense: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    bm25: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    metadata: Option<&'a std::collections::BTreeMap<String, MetaValue>>,
}

#[derive(Serialize)]
struct JsonOut<'a> {
    query: &'a str,
    mode: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    total_matches: Option<usize>,
    results: Vec<JsonHit<'a>>,
}

fn print_json(
    query: &str,
    mode: &str,
    total: Option<usize>,
    hits: &[query::Hit],
    args: &SearchArgs,
) -> Result<()> {
    let context = if args.json && !args.full && args.context == 200 {
        // JSON mode defaults to compact records unless context/full is explicit.
        0
    } else {
        args.context
    };

    let results: Vec<JsonHit> = hits
        .iter()
        .map(|h| {
            let r = &h.result;
            let title = truncate_title(&r.title);
            let (snippet_v, content_v) = if args.full {
                (None, Some(r.content.as_str()))
            } else if context > 0 {
                (Some(snippet(&r.content, context, query)), None)
            } else {
                (None, None)
            };
            JsonHit {
                rank: h.rank,
                id: r.chunk_id.as_str(),
                index_id: r.index_id.as_str(),
                record_id: r.record_id.as_str(),
                title,
                modality: r.modality,
                asset: r.asset.as_ref(),
                snippet: snippet_v,
                content: content_v,
                score: semantic_score(r.dense_score, mode, args.scores),
                rerank: hybrid_score(r.rerank_score, mode, args.scores),
                rrf: hybrid_score(r.rrf_score, mode, args.scores),
                dense: hybrid_score(r.dense_score, mode, args.scores),
                bm25: hybrid_score(r.bm25_score, mode, args.scores),
                metadata: if args.metadata {
                    Some(&r.metadata)
                } else {
                    None
                },
            }
        })
        .collect();

    let out = JsonOut {
        query,
        mode,
        total_matches: total,
        results,
    };
    println!("{}", serde_json::to_string_pretty(&out)?);
    Ok(())
}

fn truncate_title(title: &str) -> String {
    let chars: Vec<char> = title.chars().collect();
    if chars.len() <= 80 {
        title.to_string()
    } else {
        let mut s: String = chars[..77].iter().collect();
        s.push_str("...");
        s
    }
}

fn semantic_score(v: f32, mode: &str, on: bool) -> Option<f64> {
    if on && mode == "semantic" {
        Some(round_score(v))
    } else {
        None
    }
}

fn hybrid_score(v: f32, mode: &str, on: bool) -> Option<f64> {
    if on && mode == "hybrid" {
        Some(round_score(v))
    } else {
        None
    }
}

fn round_score(v: f32) -> f64 {
    ((v as f64) * 1000.0).round() / 1000.0
}

fn snippet(content: &str, length: usize, term: &str) -> String {
    let flat: String = content
        .chars()
        .map(|c| if c == '\n' { ' ' } else { c })
        .collect();
    let trimmed = flat.trim();
    if length == 0 || length >= trimmed.chars().count() {
        return trimmed.to_string();
    }
    let lower = trimmed.to_lowercase();
    if let Some(pos) = lower.find(&term.to_lowercase()) {
        // Approximate centering on `term`. `pos` is a byte offset into `lower`,
        // so count the prefix there — slicing the original `trimmed` at `pos`
        // can split a char when case folding changed byte lengths (e.g. the
        // Kelvin sign 'K' U+212A lowercases to ASCII 'k', three bytes to one).
        let prefix_chars = lower[..pos].chars().count();
        let half_back = length / 4;
        let start = prefix_chars.saturating_sub(half_back);
        let chars: Vec<char> = trimmed.chars().collect();
        let end = (start + length).min(chars.len());
        let mut s: String = chars[start..end].iter().collect();
        if start > 0 {
            s.insert_str(0, "...");
        }
        if end < chars.len() {
            s.push_str("...");
        }
        return s;
    }
    let chars: Vec<char> = trimmed.chars().collect();
    let mut s: String = chars[..length.min(chars.len())].iter().collect();
    if chars.len() > length {
        s.push_str("...");
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_semantic_scores_use_score_field() {
        assert_eq!(semantic_score(0.98765, "semantic", true), Some(0.988));
        assert_eq!(hybrid_score(0.98765, "semantic", true), None);
    }

    #[test]
    fn local_hybrid_scores_include_zero_values() {
        assert_eq!(semantic_score(0.25, "hybrid", true), None);
        assert_eq!(hybrid_score(0.0, "hybrid", true), Some(0.0));
    }

    #[test]
    fn server_semantic_score_prints_inline() {
        let result = ServerResult {
            rank: 1,
            id: "chunk".to_string(),
            index_id: "help-articles".to_string(),
            record_id: "record".to_string(),
            title: "title".to_string(),
            snippet: None,
            content: None,
            score: Some(0.5),
            rerank: None,
            rrf: None,
            dense: None,
            bm25: None,
        };
        assert_eq!(server_scores_inline(&result), "score=0.500");
    }

    #[test]
    fn snippet_survives_unicode_case_folding() {
        // The Kelvin sign 'K' (U+212A, 3 bytes) lowercases to ASCII 'k' (1 byte),
        // so slicing the original string at a byte offset taken from the
        // lowercased string used to split a char and panic. It must just render.
        let content = "\u{212a} foobar baz";
        let s = snippet(content, 10, "foobar");
        assert!(s.to_lowercase().contains("foobar"), "got {s:?}");
    }
}
