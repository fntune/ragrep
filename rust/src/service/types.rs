//! Transport-independent knowledge service contracts.
use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "camelCase")]
pub struct RecordRef {
    pub source_id: String,
    pub external_id: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct SourcePolicy {
    #[serde(default)]
    pub cloud_context: bool,
    #[serde(default)]
    pub spotlight: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SourceConfiguration {
    pub id: String,
    pub name: String,
    pub plugin_id: String,
    #[serde(default = "local")]
    pub profile: String,
    #[serde(default = "yes")]
    pub enabled: bool,
    #[serde(default = "object")]
    pub config: Value,
    #[serde(default)]
    pub credential_ref: Option<String>,
    #[serde(default = "interval")]
    pub sync_interval_ms: u64,
    #[serde(default)]
    pub policy: SourcePolicy,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SourceSummary {
    pub id: String,
    pub name: String,
    pub enabled: bool,
    pub policy: SourcePolicy,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SourceSummaries {
    pub catalog_revision: u64,
    pub sources: Vec<SourceSummary>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SourceProgress {
    pub stage: String,
    pub completed: Option<usize>,
    pub total: Option<usize>,
    pub unit: String,
    pub cached: usize,
    pub updated_at: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SourceStatus {
    #[serde(flatten)]
    pub configuration: SourceConfiguration,
    pub state: String,
    pub records: usize,
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub progress: Option<SourceProgress>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct EmbeddingSettings {
    pub provider: String,
    pub model_name: String,
    #[serde(default)]
    pub base_url: Option<String>,
    #[serde(default)]
    pub dim: Option<usize>,
    #[serde(default)]
    pub credential_ref: Option<String>,
}

impl Default for EmbeddingSettings {
    fn default() -> Self {
        Self {
            provider: "fastembed".into(),
            model_name: "all-MiniLM-L6-v2-q".into(),
            base_url: None,
            dim: None,
            credential_ref: None,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ModelConnection {
    #[serde(default, skip_serializing_if = "ModelProvider::is_openai")]
    pub provider: ModelProvider,
    pub base_url: String,
    pub model: String,
    #[serde(default)]
    pub credential_ref: Option<String>,
}

impl Default for ModelConnection {
    fn default() -> Self {
        Self {
            provider: ModelProvider::Openai,
            base_url: "http://127.0.0.1:11434/v1".into(),
            model: "gemma3:4b".into(),
            credential_ref: None,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum ModelProvider {
    #[default]
    Openai,
    Anthropic,
}

impl ModelProvider {
    fn is_openai(&self) -> bool {
        *self == Self::Openai
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct LiveSearchSettings {
    pub enabled: bool,
    pub target: String,
    pub debounce_ms: u64,
    pub min_chars: usize,
}

impl Default for LiveSearchSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            target: local(),
            debounce_ms: 700,
            min_chars: 3,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", default)]
pub struct Settings {
    pub local_embedding: EmbeddingSettings,
    pub cloud_embedding: Option<EmbeddingSettings>,
    pub local_model: ModelConnection,
    pub provider_model: Option<ModelConnection>,
    pub learning: bool,
    pub live_search: LiveSearchSettings,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            local_embedding: EmbeddingSettings::default(),
            cloud_embedding: None,
            local_model: ModelConnection::default(),
            provider_model: None,
            learning: true,
            live_search: LiveSearchSettings::default(),
        }
    }
}

/// The committed settings and the revision of the write that committed them.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SettingsDocument {
    #[serde(flatten)]
    pub settings: Settings,
    pub revision: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SettingsUpdate {
    #[serde(flatten)]
    pub settings: Settings,
    #[serde(default)]
    pub expected_revision: Option<u64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SearchRequest {
    pub query: String,
    #[serde(default)]
    pub source_ids: Option<Vec<String>>,
    #[serde(default = "standard")]
    pub experience: String,
    #[serde(default = "hybrid")]
    pub mode: String,
    #[serde(default = "page_size")]
    pub page_size: usize,
    #[serde(default)]
    pub after: Option<String>,
    #[serde(default)]
    pub before: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AskRequest {
    pub question: String,
    #[serde(default)]
    pub source_ids: Option<Vec<String>>,
    #[serde(default)]
    pub after: Option<String>,
    #[serde(default)]
    pub before: Option<String>,
    #[serde(default)]
    pub conversation_id: Option<String>,
    #[serde(default = "auto")]
    pub target: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Warning {
    pub code: String,
    pub message: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Evidence {
    pub id: String,
    pub record: RecordRef,
    pub title: String,
    pub excerpt: String,
    pub content_revision: String,
    pub passage_hash: String,
    pub source_url: Option<String>,
    pub metadata: BTreeMap<String, Value>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SearchHit {
    pub id: String,
    pub record: RecordRef,
    pub title: String,
    pub snippet: String,
    pub source_url: Option<String>,
    pub metadata: BTreeMap<String, Value>,
    pub citation_id: String,
    /// Elapsed retrieval time when the first successful engine leg found this record.
    #[serde(default)]
    pub latency_ms: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ResultPage {
    pub operation_id: String,
    pub session_id: String,
    pub query: String,
    pub results: Vec<SearchHit>,
    pub next_cursor: Option<String>,
    pub warnings: Vec<Warning>,
    pub queries: Vec<String>,
    /// Total retrieval time for the original search snapshot, including materialization.
    #[serde(default)]
    pub latency_ms: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OperationEvent {
    pub operation_id: String,
    pub sequence: u64,
    #[serde(rename = "type")]
    pub kind: String,
    pub data: Value,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Document {
    pub id: String,
    #[serde(default)]
    pub title: String,
    pub content: String,
    #[serde(default)]
    pub metadata: BTreeMap<String, Value>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RecordBatch {
    pub source_id: String,
    #[serde(default)]
    pub upsert: Vec<Document>,
    #[serde(default)]
    pub delete: Vec<String>,
    pub idempotency_key: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WriteReceipt {
    pub source_id: String,
    pub pending: bool,
    pub publish_sequence: u64,
    pub readiness_url: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Feedback {
    pub citation_id: String,
    pub query: String,
    pub verdict: String,
}

pub(crate) fn local() -> String {
    "local".into()
}
fn yes() -> bool {
    true
}
fn interval() -> u64 {
    900_000
}
fn object() -> Value {
    serde_json::json!({})
}
fn standard() -> String {
    "standard".into()
}
fn hybrid() -> String {
    "hybrid".into()
}
fn auto() -> String {
    "auto".into()
}
fn page_size() -> usize {
    20
}
