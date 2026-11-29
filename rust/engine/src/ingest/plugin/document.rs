use std::collections::BTreeMap;

use anyhow::{bail, Context, Result};
use serde_json::{Map, Value};

use super::{Plugin, Target};
use crate::models::{self, Asset, Document, MetaValue};

pub const PLUGIN: Plugin = Plugin {
    kind: "document",
    id_field: "id",
    id_fields: &["id"],
    validate_record,
    matches_list_filter: |_, _| true,
    normalize_record,
};

/// A document needs string content, nonempty unless it has assets.
fn validate_record(id: &str, record: &Map<String, Value>) -> Result<()> {
    let Some(content) = record.get("content").and_then(Value::as_str) else {
        bail!("invalid document {id}: content must be a string");
    };
    let assets = assets(record).with_context(|| format!("invalid document {id}"))?;
    if content.trim().is_empty() && assets.is_empty() {
        bail!("invalid document {id}: nonempty content is required without assets");
    }
    if record.get("title").is_some_and(|v| !v.is_string()) {
        bail!("invalid document {id}: title must be a string");
    }
    metadata(record)?;
    Ok(())
}

fn assets(record: &Map<String, Value>) -> Result<Vec<Asset>> {
    let Some(value) = record.get("assets") else {
        return Ok(Vec::new());
    };
    let assets: Vec<Asset> = serde_json::from_value(value.clone())
        .context("assets must be a list of {id, mime, hash} objects")?;
    models::validate_assets(&assets)?;
    Ok(assets)
}

fn metadata(record: &Map<String, Value>) -> Result<BTreeMap<String, MetaValue>> {
    let Some(value) = record.get("metadata") else {
        return Ok(BTreeMap::new());
    };
    let Some(map) = value.as_object() else {
        bail!("invalid document metadata: expected an object")
    };
    let mut out = BTreeMap::new();
    for (key, value) in map {
        if key == "chunk_idx" {
            bail!("invalid document metadata: chunk_idx is reserved")
        }
        let value = match value {
            Value::String(v) => MetaValue::Str(v.clone()),
            Value::Number(v) if v.as_i64().is_some() => MetaValue::Int(v.as_i64().unwrap()),
            Value::Number(v) => MetaValue::Float(
                v.as_f64()
                    .ok_or_else(|| anyhow::anyhow!("invalid metadata number"))?,
            ),
            _ => bail!("invalid document metadata {key}: expected string or number"),
        };
        out.insert(key.clone(), value);
    }
    Ok(out)
}

fn normalize_record(target: &Target, record: &Map<String, Value>) -> Result<Document> {
    let id = record
        .get("id")
        .and_then(Value::as_str)
        .filter(|v| !v.trim().is_empty())
        .ok_or_else(|| anyhow::anyhow!("invalid document: id is required"))?;
    validate_record(id, record)?;
    Ok(Document {
        id: format!("{}:{id}", target.index_id()),
        index_id: target.index_id().into(),
        record_id: id.into(),
        content: record["content"].as_str().unwrap().into(),
        title: record
            .get("title")
            .and_then(Value::as_str)
            .unwrap_or("")
            .into(),
        metadata: metadata(record)?,
        assets: assets(record)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn preserves_citation_metadata_without_interpreting_content() {
        let target = Target::new(&PLUGIN, "meetings").unwrap();
        let value = json!({"id":"m1:seg1","content":"Release scheduled for Friday","title":"Planning","metadata":{"source_id":"meetings","session_id":"m1","start_ms":1234,"url":"app://session/m1"}});
        let doc = normalize_record(&target, value.as_object().unwrap()).unwrap();
        assert_eq!(doc.id, "meetings:m1:seg1");
        assert_eq!(doc.metadata["start_ms"], MetaValue::Int(1234));
        assert_eq!(doc.metadata["source_id"], MetaValue::Str("meetings".into()));
    }

    #[test]
    fn rejects_unsupported_metadata_and_empty_content() {
        let png = json!({"id":"shot","mime":"image/png","hash":"0".repeat(64)});
        for value in [
            json!({"content":" "}),
            json!({"title":"no content","assets":[png]}),
            json!({"content":"ok","metadata":{"people":[]}}),
            json!({"content":"ok","metadata":{"chunk_idx":4}}),
            json!({"content":"","assets":[{"id":"shot","mime":"text/plain","hash":"0".repeat(64)}]}),
            json!({"content":"","assets":[{"id":"shot","mime":"image/png","hash":"ABC"}]}),
            json!({"content":"","assets":[{"id":"shot","mime":"image/png","hash":"0".repeat(64),"url":"x"}]}),
            json!({"content":"","assets":[png, png]}),
        ] {
            assert!(
                validate_record("1", value.as_object().unwrap()).is_err(),
                "{value}"
            );
        }
    }

    #[test]
    fn accepts_assets_with_empty_content() {
        let target = Target::new(&PLUGIN, "shots").unwrap();
        let value = json!({"id":"s1","content":"","assets":[{"id":"shot","mime":"image/png","hash":"ab".repeat(32)}]});
        let doc = normalize_record(&target, value.as_object().unwrap()).unwrap();
        assert_eq!(doc.content, "");
        assert_eq!(
            doc.assets,
            [Asset {
                id: "shot".into(),
                mime: "image/png".into(),
                hash: "ab".repeat(32),
            }]
        );
    }
}
