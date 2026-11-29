//! YouTube support videos -> `Document`.

use std::collections::BTreeMap;

use anyhow::{bail, Result};
use serde_json::{Map, Value};

use super::{Plugin, Target};
use crate::models::{Document, MetaValue};

pub const PLUGIN: Plugin = Plugin {
    kind: "youtube",
    id_field: "video_id",
    id_fields: &["video_id", "id"],
    validate_record,
    matches_list_filter,
    normalize_record,
};

fn validate_record(id: &str, map: &Map<String, Value>) -> Result<()> {
    if !has_text(map, "content") && !has_text(map, "title") && !has_text(map, "description") {
        bail!("invalid youtube record {id}: content, title, or description is required");
    }
    Ok(())
}

fn matches_list_filter(record: &Value, filter: &super::ListFilter) -> bool {
    if let Some(playlist_id) = filter.playlist_id.as_deref() {
        return non_empty_string(record.get("playlist_id"))
            .is_some_and(|value| value == playlist_id);
    }
    true
}

fn normalize_record(target: &Target, record: &Map<String, Value>) -> Result<Document> {
    let video_id = non_empty_string(record.get("video_id"))
        .or_else(|| non_empty_string(record.get("id")))
        .unwrap_or_default();
    if video_id.is_empty() {
        bail!("invalid youtube record: video_id is required");
    }
    validate_record(&video_id, record)?;

    let title = scalar_string(record.get("title"));
    let description = scalar_string(record.get("description"));
    let content = non_empty_string(record.get("content")).unwrap_or_else(|| {
        if title.is_empty() {
            description.clone()
        } else if description.is_empty() {
            title.clone()
        } else {
            format!("{title}. {description}")
        }
    });

    let mut metadata = BTreeMap::new();
    metadata.insert("video_id".into(), MetaValue::Str(video_id.clone()));
    metadata.insert("title".into(), MetaValue::Str(title.clone()));
    insert_str(&mut metadata, "description", record.get("description"));
    insert_str(&mut metadata, "video_url", record.get("video_url"));
    insert_str(&mut metadata, "thumbnail_url", record.get("thumbnail_url"));
    insert_str(&mut metadata, "published_at", record.get("published_at"));
    insert_str(&mut metadata, "playlist_id", record.get("playlist_id"));
    insert_str(&mut metadata, "channel_id", record.get("channel_id"));
    insert_str(&mut metadata, "updated_at", record.get("updated_at"));

    Ok(Document {
        id: format!("{}:{video_id}", target.index_id()),
        index_id: target.index_id().to_string(),
        record_id: video_id,
        content,
        title,
        metadata,
        assets: Vec::new(),
    })
}

fn insert_str(metadata: &mut BTreeMap<String, MetaValue>, key: &str, value: Option<&Value>) {
    if let Some(value) = non_empty_string(value) {
        metadata.insert(key.to_string(), MetaValue::Str(value));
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

fn non_empty_string(value: Option<&Value>) -> Option<String> {
    let value = scalar_string(value);
    (!value.is_empty()).then_some(value)
}

fn has_text(map: &Map<String, Value>, key: &str) -> bool {
    non_empty_string(map.get(key)).is_some()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn normalizes_video_records() {
        let target = Target::new(&PLUGIN, "tenant-a").unwrap();
        let Value::Object(record) = json!({
            "video_id": "v1",
            "title": "Invoices",
            "description": "How invoices work",
            "video_url": "https://youtu.be/v1",
            "thumbnail_url": "https://images.example.test/v1.jpg",
            "playlist_id": "p1"
        }) else {
            unreachable!()
        };

        let doc = normalize_record(&target, &record).unwrap();

        assert_eq!(doc.id, "tenant-a:v1");
        assert_eq!(doc.index_id, "tenant-a");
        assert_eq!(doc.record_id, "v1");
        assert_eq!(doc.content, "Invoices. How invoices work");
        assert_eq!(
            doc.metadata.get("video_id"),
            Some(&MetaValue::Str("v1".to_string()))
        );
        assert_eq!(
            doc.metadata.get("playlist_id"),
            Some(&MetaValue::Str("p1".to_string()))
        );
    }

    #[test]
    fn explicit_content_wins_over_title_description() {
        let target = Target::new(&PLUGIN, "tenant-a").unwrap();
        let Value::Object(record) = json!({
            "video_id": "v1",
            "title": "Invoices",
            "description": "How invoices work",
            "content": "Transcript content",
            "playlist_id": "p1"
        }) else {
            unreachable!()
        };

        let doc = normalize_record(&target, &record).unwrap();

        assert_eq!(doc.content, "Transcript content");
    }
}
