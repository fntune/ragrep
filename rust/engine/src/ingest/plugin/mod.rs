//! Plugin kinds: raw application records -> `Document`.
//!
//! Ragrep owns the record-shape and indexing contract. Applications own upstream
//! API calls and sync policy, then write records into named plugin instances.

use anyhow::{bail, Result};
use serde_json::{Map, Value};

use crate::config::IndexConfig;
use crate::models::Document;

pub mod document;
pub mod freshdesk;
pub mod youtube;

#[derive(Debug)]
pub struct Plugin {
    kind: &'static str,
    id_field: &'static str,
    id_fields: &'static [&'static str],
    validate_record: fn(&str, &Map<String, Value>) -> Result<()>,
    matches_list_filter: fn(&Value, &ListFilter) -> bool,
    normalize_record: fn(&Target, &Map<String, Value>) -> Result<Document>,
}

impl Plugin {
    pub fn kind(&self) -> &'static str {
        self.kind
    }

    pub fn id_field(&self) -> &'static str {
        self.id_field
    }

    pub fn id_fields(&self) -> &'static [&'static str] {
        self.id_fields
    }

    pub fn validate_record(&self, id: &str, record: &Map<String, Value>) -> Result<()> {
        (self.validate_record)(id, record)
    }

    pub fn matches_list_filter(&self, record: &Value, filter: &ListFilter) -> bool {
        (self.matches_list_filter)(record, filter)
    }

    pub fn normalize_record(
        &self,
        target: &Target,
        record: &Map<String, Value>,
    ) -> Result<Document> {
        (self.normalize_record)(target, record)
    }
}

#[derive(Debug, Clone)]
pub struct Target {
    plugin: &'static Plugin,
    index_id: String,
}

impl Target {
    pub fn new(plugin: &'static Plugin, index_id: &str) -> Result<Self> {
        Ok(Self {
            plugin,
            index_id: validate_index_id(index_id)?,
        })
    }

    pub fn plugin(&self) -> &'static Plugin {
        self.plugin
    }

    pub fn kind(&self) -> &'static str {
        self.plugin.kind()
    }

    pub fn index_id(&self) -> &str {
        &self.index_id
    }

    pub fn key(&self) -> String {
        self.index_id.clone()
    }
}

#[derive(Debug, Clone)]
pub enum Scope {
    All,
    Index(Target),
}

/// Runtime map from `index_id` to its connector, resolved from config.
#[derive(Debug)]
pub struct IndexRegistry {
    entries: Vec<(String, &'static Plugin)>,
}

impl IndexRegistry {
    pub fn from_config(cfg: &[IndexConfig]) -> Result<Self> {
        let mut entries: Vec<(String, &'static Plugin)> = Vec::with_capacity(cfg.len());
        for index in cfg {
            let id = validate_index_id(&index.id)?;
            if entries.iter().any(|(existing, _)| *existing == id) {
                bail!("duplicate index id: {id}");
            }
            let connector = find(&index.connector)?;
            entries.push((id, connector));
        }
        Ok(Self { entries })
    }

    pub fn connector(&self, index_id: &str) -> Result<&'static Plugin> {
        self.entries
            .iter()
            .find(|(id, _)| id == index_id)
            .map(|(_, plugin)| *plugin)
            .ok_or_else(|| {
                let configured = self
                    .entries
                    .iter()
                    .map(|(id, _)| id.as_str())
                    .collect::<Vec<_>>()
                    .join(", ");
                anyhow::anyhow!("unknown index: {index_id}; configured indexes: {configured}")
            })
    }

    pub fn target(&self, index_id: &str) -> Result<Target> {
        Target::new(self.connector(index_id)?, index_id)
    }

    pub fn ids(&self) -> impl Iterator<Item = &str> {
        self.entries.iter().map(|(id, _)| id.as_str())
    }

    pub fn contains(&self, index_id: &str) -> bool {
        self.entries.iter().any(|(id, _)| id == index_id)
    }
}

#[derive(Debug, Default)]
pub struct ListFilter {
    pub playlist_id: Option<String>,
}

const PLUGINS: &[Plugin] = &[freshdesk::PLUGIN, youtube::PLUGIN, document::PLUGIN];

pub fn all() -> &'static [Plugin] {
    PLUGINS
}

pub fn find(kind: &str) -> Result<&'static Plugin> {
    PLUGINS
        .iter()
        .find(|plugin| plugin.kind() == kind)
        .ok_or_else(|| {
            let supported = PLUGINS
                .iter()
                .map(|plugin| plugin.kind())
                .collect::<Vec<_>>()
                .join(", ");
            anyhow::anyhow!("unknown plugin: {kind}; supported plugins: {supported}")
        })
}

pub fn scope(registry: &IndexRegistry, index_id: Option<&str>) -> Result<Scope> {
    match index_id {
        None => Ok(Scope::All),
        Some(id) => Ok(Scope::Index(registry.target(id)?)),
    }
}

pub fn validate_index_id(index_id: &str) -> Result<String> {
    let mut chars = index_id.chars();
    let Some(first) = chars.next() else {
        bail!("invalid index id: index id is required");
    };
    if index_id.len() > 128 || !first.is_ascii_alphanumeric() {
        bail!("invalid index id: {index_id}");
    }
    if !chars.all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '_' | '.' | '-')) {
        bail!("invalid index id: {index_id}");
    }
    Ok(index_id.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_contains_only_current_plugins() {
        let plugins: Vec<&str> = all().iter().map(|plugin| plugin.kind()).collect();
        assert_eq!(plugins, vec!["freshdesk", "youtube", "document"]);
    }

    #[test]
    fn unknown_plugin_is_contract_error() {
        let err = find("slack").unwrap_err().to_string();
        assert!(err.contains("unknown plugin: slack"));
        assert!(err.contains("freshdesk, youtube"));
    }

    #[test]
    fn index_ids_are_path_safe_slugs() {
        for valid in ["default", "tenant-a", "tenant.a", "tenant_a", "A1"] {
            assert_eq!(validate_index_id(valid).unwrap(), valid);
        }
        for invalid in [
            "",
            "-bad",
            ".bad",
            "_bad",
            "../x",
            "a/b",
            "space bad",
            " default",
            "default ",
        ] {
            assert!(validate_index_id(invalid).is_err(), "{invalid}");
        }
    }

    #[test]
    fn target_constructor_validates_index_id() {
        let err = Target::new(&freshdesk::PLUGIN, "../x")
            .unwrap_err()
            .to_string();
        assert!(err.contains("invalid index id"));
    }

    fn index_config(id: &str, connector: &str) -> IndexConfig {
        IndexConfig {
            id: id.to_string(),
            connector: connector.to_string(),
            metadata_indexes: Vec::new(),
        }
    }

    #[test]
    fn registry_resolves_valid_config() {
        let registry = IndexRegistry::from_config(&[
            index_config("help-articles", "freshdesk"),
            index_config("help-videos", "youtube"),
        ])
        .unwrap();

        assert_eq!(
            registry.connector("help-articles").unwrap().kind(),
            "freshdesk"
        );
        assert_eq!(registry.connector("help-videos").unwrap().kind(), "youtube");
        assert!(registry.contains("help-articles"));
        assert_eq!(
            registry.ids().collect::<Vec<_>>(),
            vec!["help-articles", "help-videos"]
        );
    }

    #[test]
    fn registry_rejects_duplicate_id() {
        let err = IndexRegistry::from_config(&[
            index_config("help-articles", "freshdesk"),
            index_config("help-articles", "youtube"),
        ])
        .unwrap_err()
        .to_string();
        assert!(err.contains("duplicate index id: help-articles"));
    }

    #[test]
    fn registry_rejects_unknown_connector() {
        let err = IndexRegistry::from_config(&[index_config("team-slack", "slack")])
            .unwrap_err()
            .to_string();
        assert!(err.contains("unknown plugin: slack"));
    }

    #[test]
    fn registry_reports_unknown_index() {
        let registry =
            IndexRegistry::from_config(&[index_config("help-articles", "freshdesk")]).unwrap();
        let err = registry.connector("missing").unwrap_err().to_string();
        assert!(err.contains("unknown index: missing"));
        assert!(err.contains("help-articles"));
    }
}
