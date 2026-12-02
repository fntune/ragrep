//! Index three documents in process and run one hybrid query.
//!
//! cargo run --manifest-path rust/Cargo.toml -p ragrep-engine --example library

use std::collections::BTreeMap;

use anyhow::Result;
use ragrep_engine::config::{Config, IndexConfig};
use ragrep_engine::ingest::plugin::Target;
use ragrep_engine::ingest::Source;
use ragrep_engine::models::Document;
use ragrep_engine::search::Query;
use ragrep_engine::{embed, Engine};

struct Notes(Vec<(&'static str, &'static str, &'static str)>);

impl Source for Notes {
    fn documents(
        &self,
        target: &Target,
        emit: &mut dyn FnMut(Document) -> Result<()>,
    ) -> Result<()> {
        for (id, title, content) in &self.0 {
            emit(Document {
                id: format!("{}:{id}", target.index_id()),
                index_id: target.index_id().into(),
                record_id: (*id).into(),
                title: (*title).into(),
                content: (*content).into(),
                metadata: BTreeMap::new(),
                assets: Vec::new(),
            })?;
        }
        Ok(())
    }
}

fn main() -> Result<()> {
    let dir = std::env::temp_dir().join("ragrep-library-example");
    let mut cfg = Config::default();
    cfg.data.index_dir = dir.join("index").display().to_string();
    cfg.embedding.provider = "hash".into(); // offline; use "gemini", "openai" or "voyage" for real vectors
    cfg.reranker.provider = "none".into();
    cfg.indexes = vec![IndexConfig {
        id: "notes".into(),
        connector: "document".into(),
        metadata_indexes: Vec::new(),
    }];

    let embedder = embed::make_configured(&cfg.embedding)?;
    let engine = Engine::open(cfg, Some(embedder))?;
    let notes = Notes(vec![
        (
            "1",
            "How sign-in works",
            "Users sign in with an email link that expires after 15 minutes.",
        ),
        (
            "2",
            "API rate limits",
            "Error RL-1007 means the client sent more than 100 requests per minute.",
        ),
        (
            "3",
            "Refund policy",
            "Annual plans are refundable within 30 days of purchase.",
        ),
    ]);
    engine.publish("notes", &notes, None, &|_| {})?;

    let query: Query =
        serde_json::from_value(serde_json::json!({ "q": "RL-1007", "mode": "hybrid", "n": 2 }))?;
    for hit in engine.search(&query, None)?.hits {
        println!("{} {}", hit.rank, hit.result.title);
    }
    Ok(())
}
