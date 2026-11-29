//! Freshdesk support articles -> `Document`.

use std::collections::BTreeMap;

use anyhow::{bail, Result};
use serde_json::{Map, Value};

use super::{Plugin, Target};
use crate::models::{Document, MetaValue};

pub const PLUGIN: Plugin = Plugin {
    kind: "freshdesk",
    id_field: "id",
    id_fields: &["id"],
    validate_record,
    matches_list_filter,
    normalize_record,
};

fn validate_record(id: &str, map: &Map<String, Value>) -> Result<()> {
    if !has_text(map, "content") {
        bail!("invalid freshdesk record {id}: content is required");
    }
    Ok(())
}

fn matches_list_filter(_record: &Value, _filter: &super::ListFilter) -> bool {
    true
}

fn normalize_record(target: &Target, record: &Map<String, Value>) -> Result<Document> {
    let article_id = scalar_string(record.get("id"));
    if article_id.is_empty() {
        bail!("invalid freshdesk record: id is required");
    }
    validate_record(&article_id, record)?;

    let title = scalar_string(record.get("title"));
    let content = scalar_string(record.get("content"));
    let mut metadata = BTreeMap::new();
    metadata.insert("article_id".into(), MetaValue::Str(article_id.clone()));
    insert_str(&mut metadata, "category_id", record.get("category_id"));
    insert_str(&mut metadata, "category_name", record.get("category_name"));
    insert_str(&mut metadata, "folder_id", record.get("folder_id"));
    insert_str(&mut metadata, "folder_name", record.get("folder_name"));
    insert_str(&mut metadata, "portal_id", record.get("portal_id"));
    insert_i64(&mut metadata, "status", record.get("status"));
    insert_i64(&mut metadata, "thumbs_up", record.get("thumbs_up"));
    insert_i64(&mut metadata, "thumbs_down", record.get("thumbs_down"));
    insert_i64(&mut metadata, "hits", record.get("hits"));
    insert_str(&mut metadata, "created_at", record.get("created_at"));
    insert_str(&mut metadata, "updated_at", record.get("updated_at"));
    insert_str(&mut metadata, "link", record.get("link"));

    Ok(Document {
        id: format!("{}:{article_id}", target.index_id()),
        index_id: target.index_id().to_string(),
        record_id: article_id,
        content,
        title,
        metadata,
        assets: Vec::new(),
    })
}

fn insert_str(metadata: &mut BTreeMap<String, MetaValue>, key: &str, value: Option<&Value>) {
    let value = scalar_string(value);
    if !value.is_empty() {
        metadata.insert(key.to_string(), MetaValue::Str(value));
    }
}

fn insert_i64(metadata: &mut BTreeMap<String, MetaValue>, key: &str, value: Option<&Value>) {
    if let Some(value) = scalar_i64(value) {
        metadata.insert(key.to_string(), MetaValue::Int(value));
    }
}

fn scalar_i64(value: Option<&Value>) -> Option<i64> {
    match value {
        Some(Value::Number(number)) => number.as_i64(),
        Some(Value::String(value)) => value.parse().ok(),
        _ => None,
    }
}

fn scalar_string(value: Option<&Value>) -> String {
    match value {
        Some(Value::String(value)) => value.trim().to_string(),
        Some(Value::Number(value)) => value.to_string(),
        Some(Value::Bool(value)) => value.to_string(),
        _ => String::new(),
    }
}

fn has_text(map: &Map<String, Value>, key: &str) -> bool {
    !scalar_string(map.get(key)).is_empty()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn normalizes_article_records() {
        let target = Target::new(&PLUGIN, "tenant-a").unwrap();
        let Value::Object(record) = json!({
            "id": "123",
            "title": "Profile",
            "content": "How Profile works",
            "status": 2,
            "portal_id": "800",
            "folder_name": "Account",
            "updated_at": "2026-05-16",
            "link": "https://support.example.test/123"
        }) else {
            unreachable!()
        };

        let doc = normalize_record(&target, &record).unwrap();

        assert_eq!(doc.id, "tenant-a:123");
        assert_eq!(doc.index_id, "tenant-a");
        assert_eq!(doc.record_id, "123");
        assert_eq!(doc.title, "Profile");
        assert_eq!(
            doc.metadata.get("article_id"),
            Some(&MetaValue::Str("123".to_string()))
        );
        assert_eq!(doc.metadata.get("status"), Some(&MetaValue::Int(2)));
        assert_eq!(
            doc.metadata.get("portal_id"),
            Some(&MetaValue::Str("800".to_string()))
        );
    }
}
