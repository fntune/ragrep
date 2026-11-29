//! All remote model dispatch is authorized here. Engine capabilities are
//! profile/epoch scoped and never contain upstream provider credentials.
use super::{
    catalog::{Catalog, RecordPolicy},
    error::{Result, ServiceError},
    platform::Platform,
    rig_embeddings, rig_model,
    types::*,
};
use futures_util::StreamExt;
use rig_core::{
    http_client::DynHttpClient,
    streaming::{Item, StreamEvent},
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
};
use tokio::sync::{RwLock, Semaphore};

#[derive(Clone)]
struct Lease {
    token: String,
    enabled: bool,
}

pub struct ModelGateway {
    catalog: Arc<Catalog>,
    platform: Platform,
    leases: RwLock<BTreeMap<String, Lease>>,
    // Dispatch admission and revocation are serialized. Outstanding requests
    // retain their read guard until their responses settle.
    admission: RwLock<()>,
    model_permit: Arc<Semaphore>,
    managed_local: RwLock<Option<Arc<AtomicBool>>>,
    http: DynHttpClient,
    local_http: DynHttpClient,
}

impl ModelGateway {
    pub fn new(catalog: Arc<Catalog>, platform: Platform) -> Result<Self> {
        Ok(Self {
            catalog,
            platform,
            leases: RwLock::new(BTreeMap::new()),
            admission: RwLock::new(()),
            model_permit: Arc::new(Semaphore::new(1)),
            managed_local: RwLock::new(None),
            http: rig_model::transport(rig_model::Route::Provider)?,
            local_http: rig_model::transport(rig_model::Route::Local)?,
        })
    }
    pub async fn set_managed_local(&self, alive: Arc<AtomicBool>) {
        *self.managed_local.write().await = Some(alive);
    }

    pub async fn lease(&self, profile: &str) -> String {
        let mut leases = self.leases.write().await;
        leases
            .entry(profile.into())
            .or_insert_with(|| Lease {
                token: uuid::Uuid::new_v4().to_string(),
                enabled: false,
            })
            .token
            .clone()
    }
    pub async fn enable(&self, profile: &str) {
        if let Some(lease) = self.leases.write().await.get_mut(profile) {
            lease.enabled = true;
        }
    }
    pub async fn revoke(&self, profile: &str) {
        // Close admission first; old tokens can never become valid again.
        if let Some(lease) = self.leases.write().await.get_mut(profile) {
            lease.enabled = false;
        }
        let _barrier = self.admission.write().await;
    }
    pub async fn renew(&self, profile: &str) -> String {
        let _barrier = self.admission.write().await;
        let token = uuid::Uuid::new_v4().to_string();
        self.leases.write().await.insert(
            profile.into(),
            Lease {
                token: token.clone(),
                enabled: false,
            },
        );
        token
    }
    pub async fn identify(&self, token: &str) -> Result<String> {
        self.leases
            .read()
            .await
            .iter()
            .find(|(_, l)| l.token == token)
            .map(|(p, _)| p.clone())
            .ok_or_else(|| ServiceError::new("unauthorized", "Invalid engine capability"))
    }
    /// Refuses to send a key to an origin other than the one it is bound to,
    /// and refuses a key with no binding.
    fn check_key_origin(&self, reference: Option<&str>, origin: &str) -> Result<()> {
        let Some(reference) = reference else {
            return Ok(());
        };
        match self.catalog.key_origin(reference) {
            Some(bound) if bound == origin => Ok(()),
            Some(_) => Err(ServiceError::new(
                "policyChanged",
                "This API key is bound to another endpoint; store a new key for this endpoint",
            )),
            None => Err(unbound_key()),
        }
    }

    pub async fn credential(&self, reference: Option<&str>) -> Result<Option<Value>> {
        match reference {
            Some(reference) => self.platform.credentials(reference).await.map(Some),
            None => Ok(None),
        }
    }
    pub async fn embedding(
        &self,
        profile: &str,
        token: &str,
        suffix: &str,
        body: Value,
    ) -> Result<Value> {
        let _dispatch = self.admission.read().await;
        let leases = self.leases.read().await;
        let lease = leases
            .get(profile)
            .filter(|l| l.enabled && l.token == token)
            .ok_or_else(|| {
                ServiceError::new("policyChanged", "Embedding permission was revoked")
            })?;
        let _ = lease;
        drop(leases);
        let data = self.catalog.read();
        if profile == "cloud" && data.cloud_fenced {
            return Err(ServiceError::new(
                "policyChanged",
                "Cloud processing is fenced during policy reconciliation",
            ));
        }
        let settings = match profile {
            "local" => data.settings.local_embedding,
            "cloud" => data
                .settings
                .cloud_embedding
                .ok_or_else(|| ServiceError::setup("Cloud embeddings are not configured"))?,
            _ => {
                return Err(ServiceError::new(
                    "unauthorized",
                    "Unknown embedding profile",
                ))
            }
        };
        let suffix = suffix.trim_start_matches('/');
        let allowed = match settings.provider.as_str() {
            "openai" | "voyage" => suffix == "embeddings",
            "gemini" => {
                suffix == format!("models/{}:embedContent", settings.model_name)
                    || suffix == format!("models/{}:batchEmbedContents", settings.model_name)
            }
            _ => false,
        };
        if !allowed {
            return Err(ServiceError::invalid("Unsupported embedding operation"));
        }
        let expected_model = if settings.provider == "gemini" {
            format!("models/{}", settings.model_name)
        } else {
            settings.model_name.clone()
        };
        for model in body.get("model").and_then(Value::as_str).into_iter().chain(
            body.get("requests")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(|request| request.get("model").and_then(Value::as_str)),
        ) {
            if model != expected_model {
                return Err(ServiceError::invalid(
                    "Embedding model does not match configured profile",
                ));
            }
        }
        let base = settings
            .base_url
            .as_deref()
            .unwrap_or(match settings.provider.as_str() {
                "voyage" => "https://api.voyageai.com/v1",
                "openai" => "https://api.openai.com/v1",
                "gemini" => "https://generativelanguage.googleapis.com/v1beta",
                _ => return Err(ServiceError::invalid("Unsupported provider")),
            });
        if profile == "local" {
            let url = reqwest::Url::parse(base)
                .map_err(|_| ServiceError::invalid("Invalid local embedding URL"))?;
            let loopback = url.host_str().is_some_and(|host| {
                host.eq_ignore_ascii_case("localhost")
                    || host
                        .trim_matches(['[', ']'])
                        .parse::<std::net::IpAddr>()
                        .is_ok_and(|address| address.is_loopback())
            });
            if !loopback
                || !matches!(url.scheme(), "http" | "https")
                || !url.username().is_empty()
                || url.password().is_some()
                || url.query().is_some()
                || url.fragment().is_some()
            {
                return Err(ServiceError::invalid(
                    "Local HTTP embeddings require a loopback URL without embedded credentials, query, or fragment",
                ));
            }
        }
        self.check_key_origin(
            settings.credential_ref.as_deref(),
            &embedding_origin(&settings),
        )?;
        let credentials = self.credential(settings.credential_ref.as_deref()).await?;
        let credential = credentials.as_ref().map(credential_token).transpose()?;
        rig_embeddings::embed(
            if profile == "local" {
                self.local_http.clone()
            } else {
                self.http.clone()
            },
            rig_embeddings::EmbeddingRequest {
                provider: &settings.provider,
                model: &settings.model_name,
                dimensions: settings.dim,
                base,
                credential,
                suffix,
                body,
            },
        )
        .await
    }

    pub async fn chat(
        &self,
        target: &str,
        policy: &RecordPolicy,
        messages: Value,
        structured: bool,
        revision: u64,
        cancel: &AtomicBool,
    ) -> Result<String> {
        self.complete(target, policy, messages, structured, revision, cancel, None)
            .await
    }

    pub async fn generate(
        &self,
        target: &str,
        policy: &RecordPolicy,
        messages: Value,
        revision: u64,
        cancel: &AtomicBool,
        output: tokio::sync::mpsc::Sender<String>,
    ) -> Result<String> {
        self.complete(
            target,
            policy,
            messages,
            false,
            revision,
            cancel,
            Some(output),
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn complete(
        &self,
        target: &str,
        policy: &RecordPolicy,
        messages: Value,
        structured: bool,
        revision: u64,
        cancel: &AtomicBool,
        output: Option<tokio::sync::mpsc::Sender<String>>,
    ) -> Result<String> {
        let provider = target == "provider";
        let _permit = self
            .while_authorized(
                revision,
                cancel,
                provider,
                self.model_permit.clone().acquire_owned(),
            )
            .await?
            .map_err(|_| ServiceError::internal("Model runtime stopped"))?;
        let settings = self.catalog.read().settings;
        if provider && !policy.cloud_context {
            return Err(ServiceError::new(
                "policyChanged",
                "This context is restricted to local models",
            ));
        }
        let model = if provider {
            settings
                .provider_model
                .clone()
                .ok_or_else(|| ServiceError::setup("Configure a provider model in Settings"))?
        } else {
            self.while_authorized(
                revision,
                cancel,
                provider,
                self.local_model(settings.local_model),
            )
            .await??
        };
        // Keep revocation's admission barrier for the entire SDK operation,
        // including its streamed response. Dropping a cancelled SDK future or
        // stream drops its in-flight HTTP request before releasing this guard.
        let _dispatch = self
            .while_authorized(revision, cancel, provider, self.admission.read())
            .await?;
        self.check_key_origin(model.credential_ref.as_deref(), &model_origin(&model))?;
        let credentials = self
            .while_authorized(
                revision,
                cancel,
                provider,
                self.credential(model.credential_ref.as_deref()),
            )
            .await??;
        let credential = credentials.as_ref().map(credential_token).transpose()?;
        if !provider
            && self
                .while_authorized(revision, cancel, provider, self.local_model(model.clone()))
                .await??
                .base_url
                != model.base_url
        {
            return Err(ServiceError::setup(
                "Managed model endpoint changed; retry the operation",
            ));
        }
        let request = rig_model::request(&model, messages, structured)?;
        let http = if provider {
            self.http.clone()
        } else {
            self.local_http.clone()
        };
        let model = rig_model::model(http, &model, credential);
        self.check_dispatch(revision, cancel, provider)?;
        if let Some(output) = output {
            let mut stream = model.stream(request).map_err(rig_model::failure)?;
            let mut answer = String::new();
            while let Some(item) = self
                .while_authorized(revision, cancel, provider, stream.next())
                .await?
            {
                if let Item::Event(StreamEvent::Text { text, .. }) =
                    item.map_err(rig_model::failure)?
                {
                    if answer.len().saturating_add(text.len()) > rig_model::MAX_ANSWER_BYTES {
                        return Err(ServiceError::internal("Model answer exceeds the limit"));
                    }
                    answer.push_str(&text);
                    self.while_authorized(revision, cancel, provider, output.send(text))
                        .await?
                        .map_err(|_| {
                            ServiceError::new("cancelled", "Answer listener disconnected")
                        })?;
                }
            }
            let response = self
                .while_authorized(revision, cancel, provider, stream.finish())
                .await?
                .map_err(rig_model::failure)?;
            let completed = rig_model::response_text(response)?;
            if completed != answer {
                return Err(ServiceError::internal(
                    "Model stream did not complete consistently",
                ));
            }
            Ok(answer)
        } else {
            let response = self
                .while_authorized(revision, cancel, provider, model.call(request))
                .await?
                .map_err(rig_model::failure)?;
            rig_model::response_text(response)
        }
    }

    async fn while_authorized<T>(
        &self,
        revision: u64,
        cancel: &AtomicBool,
        provider: bool,
        future: impl std::future::Future<Output = T>,
    ) -> Result<T> {
        tokio::pin!(future);
        let mut poll = tokio::time::interval(std::time::Duration::from_millis(25));
        poll.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            self.check_dispatch(revision, cancel, provider)?;
            tokio::select! {
                biased;
                _ = poll.tick() => {},
                value = &mut future => {
                    self.check_dispatch(revision, cancel, provider)?;
                    return Ok(value);
                }
            }
        }
    }

    fn check_dispatch(&self, revision: u64, cancel: &AtomicBool, provider: bool) -> Result<()> {
        if cancel.load(Ordering::Acquire) {
            return Err(ServiceError::new("cancelled", "Operation cancelled"));
        }
        let (current_revision, cloud_fenced) = self.catalog.dispatch_state();
        if current_revision != revision || (provider && cloud_fenced) {
            return Err(ServiceError::new(
                "policyChanged",
                "Source permissions changed before model dispatch",
            ));
        }
        Ok(())
    }

    async fn local_model(&self, configured: ModelConnection) -> Result<ModelConnection> {
        if configured.provider != ModelProvider::Openai {
            return Err(ServiceError::invalid(
                "Local generation requires an OpenAI-compatible model",
            ));
        }
        let url = reqwest::Url::parse(&configured.base_url)
            .map_err(|_| ServiceError::invalid("Invalid local model URL"))?;
        if !matches!(url.host_str(), Some("127.0.0.1" | "localhost" | "::1")) {
            return Err(ServiceError::invalid("Local model must use loopback"));
        }
        if configured.model.ends_with("-cloud") || configured.model.contains(":cloud") {
            return Err(ServiceError::invalid(
                "Cloud model aliases are not permitted for local inference",
            ));
        }
        let status = self
            .platform
            .call("localModel.start", json!({"model":configured.model}))
            .await;
        let resolved = match status {
            Ok(value) if value["localOnly"] == true && value["running"] == true => {
                let mut model = configured.clone();
                if let Some(base) = value["baseUrl"].as_str() {
                    let url = reqwest::Url::parse(base)
                        .map_err(|_| ServiceError::invalid("Invalid managed model URL"))?;
                    if !matches!(url.host_str(), Some("127.0.0.1" | "localhost" | "::1")) {
                        return Err(ServiceError::invalid("Managed model must use loopback"));
                    }
                    model.base_url = base.into();
                }
                model
            }
            _ => {
                if !self
                    .managed_local
                    .read()
                    .await
                    .as_ref()
                    .is_some_and(|alive| alive.load(Ordering::Acquire))
                    || configured.base_url != "http://127.0.0.1:11435/v1"
                {
                    return Err(ServiceError::setup("Start the managed local model runtime in Settings, or run ragrep service --ollama PATH"));
                }
                configured.clone()
            }
        };
        Ok(resolved)
    }
}

pub fn credential_token(value: &Value) -> Result<&str> {
    ["apiKey", "accessToken", "token"]
        .into_iter()
        .find_map(|key| value[key].as_str())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| ServiceError::setup("Credential has no usable access token"))
}

/// The origin that receives a key: the endpoint override's origin, or
/// `default:<provider>` when the provider's own endpoint receives it.
fn key_origin(provider: &str, base_url: Option<&str>) -> String {
    match base_url.filter(|url| !url.is_empty()) {
        Some(url) => reqwest::Url::parse(url)
            .map(|url| url.origin().ascii_serialization())
            .unwrap_or_else(|_| url.to_owned()),
        None => format!("default:{provider}"),
    }
}

fn model_origin(model: &ModelConnection) -> String {
    let provider = match model.provider {
        ModelProvider::Openai => "openai",
        ModelProvider::Anthropic => "anthropic",
    };
    key_origin(provider, Some(&model.base_url))
}

fn embedding_origin(embedding: &EmbeddingSettings) -> String {
    key_origin(&embedding.provider, embedding.base_url.as_deref())
}

/// Each credential reference that a connection names, with the origin that
/// would receive its key.
pub(crate) fn key_uses(settings: &Settings) -> Vec<(String, String)> {
    let models = [
        Some(&settings.local_model),
        settings.provider_model.as_ref(),
    ]
    .into_iter()
    .flatten()
    .filter_map(|m| Some((m.credential_ref.clone()?, model_origin(m))));
    let embeddings = [
        Some(&settings.local_embedding),
        settings.cloud_embedding.as_ref(),
    ]
    .into_iter()
    .flatten()
    .filter_map(|e| Some((e.credential_ref.clone()?, embedding_origin(e))));
    models.chain(embeddings).collect()
}

/// A credential reference stays bound to the first origin that received it,
/// also after its connection is removed or when another connection names it.
/// A reference with no binding is bound only when its name carries the
/// digest of the origin it is for, as the app names a new key, or when it
/// names an environment variable. Any other unbound reference may be a key
/// saved for another endpoint before the service recorded bindings, so its
/// key must be entered again.
/// Returns the bindings with those of `settings` added.
pub fn bind_key_origins(
    bound: &BTreeMap<String, String>,
    settings: &Settings,
) -> Result<BTreeMap<String, String>> {
    let mut next = bound.clone();
    for (reference, origin) in key_uses(settings) {
        match next.get(&reference) {
            Some(bound) if bound != &origin => {
                return Err(ServiceError::invalid(
                    "Store a new API key reference when changing the endpoint or provider that receives the key",
                ))
            }
            Some(_) => {}
            None if can_bind_key_origin(&reference, &origin) => {
                next.insert(reference, origin);
            }
            None => return Err(unbound_key()),
        }
    }
    Ok(next)
}

pub(super) fn can_bind_key_origin(reference: &str, origin: &str) -> bool {
    reference.starts_with("env:") || names_origin(reference, origin)
}

fn unbound_key() -> ServiceError {
    ServiceError::setup(
        "This saved API key has no recorded endpoint; enter the key again for this endpoint",
    )
}

/// True when `reference` has the form `{prefix}:{sha256(origin) hex}:{uuid}`.
fn names_origin(reference: &str, origin: &str) -> bool {
    let mut parts = reference.rsplitn(3, ':');
    let (Some(id), Some(digest), Some(prefix)) = (parts.next(), parts.next(), parts.next()) else {
        return false;
    };
    !prefix.is_empty()
        && id.len() == 32
        && id.bytes().all(|b| b.is_ascii_hexdigit())
        && digest == format!("{:x}", Sha256::digest(origin.as_bytes()))
}

pub fn validate_settings(settings: &Settings) -> Result<()> {
    if !matches!(settings.live_search.target.as_str(), "local" | "provider")
        || !(200..=5000).contains(&settings.live_search.debounce_ms)
        || settings.live_search.min_chars < 1
    {
        return Err(ServiceError::invalid("Invalid live search settings"));
    }
    for embedding in [&settings.local_embedding]
        .into_iter()
        .chain(settings.cloud_embedding.iter())
    {
        if embedding.model_name.trim().is_empty() || embedding.dim == Some(0) {
            return Err(ServiceError::invalid(
                "Embedding model/dimension is invalid",
            ));
        }
    }
    let local = &settings.local_embedding;
    match local.provider.as_str() {
        "fastembed" | "hash" | "synthetic_dense" => {
            if local.base_url.is_some() || local.dim.is_some() {
                return Err(ServiceError::invalid(
                    "Native local embedding providers have fixed model dimensions and no baseUrl",
                ));
            }
            if local.provider == "fastembed"
                && !matches!(
                    local.model_name.as_str(),
                    "all-MiniLM-L6-v2" | "all-MiniLM-L6-v2-q"
                )
            {
                return Err(ServiceError::invalid("Unsupported FastEmbed model"));
            }
        }
        "openai" | "voyage" | "gemini" => {
            let base = local.base_url.as_deref().ok_or_else(|| {
                ServiceError::invalid("Local HTTP embeddings require a loopback baseUrl")
            })?;
            let url = reqwest::Url::parse(base)
                .map_err(|_| ServiceError::invalid("Invalid local embedding URL"))?;
            if !matches!(url.scheme(), "http" | "https")
                || !matches!(url.host_str(), Some("127.0.0.1" | "localhost" | "::1"))
            {
                return Err(ServiceError::invalid("Local embeddings must use loopback"));
            }
        }
        _ => {
            return Err(ServiceError::invalid(
                "Unsupported local embedding provider",
            ))
        }
    }
    if let Some(cloud) = &settings.cloud_embedding {
        if !matches!(cloud.provider.as_str(), "openai" | "voyage" | "gemini") {
            return Err(ServiceError::invalid(
                "Unsupported cloud embedding provider",
            ));
        }
        if let Some(base) = &cloud.base_url {
            let url = reqwest::Url::parse(base)
                .map_err(|_| ServiceError::invalid("Invalid cloud embedding URL"))?;
            if !matches!(url.scheme(), "http" | "https") || url.host_str().is_none() {
                return Err(ServiceError::invalid("Invalid cloud embedding URL"));
            }
        }
    }
    let local_url = reqwest::Url::parse(&settings.local_model.base_url)
        .map_err(|_| ServiceError::invalid("Invalid local model URL"))?;
    if settings.local_model.provider != ModelProvider::Openai
        || !matches!(
            local_url.host_str(),
            Some("127.0.0.1" | "localhost" | "::1")
        )
        || settings.local_model.model.ends_with("-cloud")
        || settings.local_model.model.contains(":cloud")
    {
        return Err(ServiceError::invalid(
            "Local generation requires a loopback model with cloud forwarding disabled",
        ));
    }
    for model in [&settings.local_model]
        .into_iter()
        .chain(settings.provider_model.iter())
    {
        let url = reqwest::Url::parse(&model.base_url)
            .map_err(|_| ServiceError::invalid("Invalid model URL"))?;
        if !matches!(url.scheme(), "http" | "https") || model.model.trim().is_empty() {
            return Err(ServiceError::invalid("Invalid model connection"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[tokio::test]
    async fn local_runtime_approval_expires_when_its_owned_process_exits() {
        let temp = tempfile::tempdir().unwrap();
        let catalog = Arc::new(Catalog::open(temp.path().join("catalog.json")).unwrap());
        let gateway = ModelGateway::new(catalog, Platform::default()).unwrap();
        let model = ModelConnection {
            base_url: "http://127.0.0.1:11435/v1".into(),
            ..Default::default()
        };
        assert_eq!(
            gateway.local_model(model.clone()).await.unwrap_err().code,
            "setupRequired"
        );
        let alive = Arc::new(AtomicBool::new(true));
        gateway.set_managed_local(alive.clone()).await;
        assert!(gateway.local_model(model.clone()).await.is_ok());
        alive.store(false, Ordering::Release);
        assert_eq!(
            gateway.local_model(model).await.unwrap_err().code,
            "setupRequired"
        );
    }

    #[tokio::test]
    async fn queued_model_dispatch_uses_callers_revision_and_cancellation() {
        let temp = tempfile::tempdir().unwrap();
        let catalog = Arc::new(Catalog::open(temp.path().join("catalog.json")).unwrap());
        let gateway = Arc::new(ModelGateway::new(catalog.clone(), Platform::default()).unwrap());
        let permit = gateway.model_permit.clone().acquire_owned().await.unwrap();
        let policy = RecordPolicy {
            local_embedding: false,
            cloud_context: true,
            spotlight: false,
            lineage: vec![],
        };
        let queued = gateway.clone();
        let queued_policy = policy.clone();
        let task = tokio::spawn(async move {
            queued
                .chat(
                    "provider",
                    &queued_policy,
                    json!([]),
                    false,
                    0,
                    &AtomicBool::new(false),
                )
                .await
        });
        tokio::task::yield_now().await;
        catalog
            .transact(|d| {
                d.revision += 1;
                Ok(())
            })
            .unwrap();
        drop(permit);
        assert_eq!(task.await.unwrap().unwrap_err().code, "policyChanged");
        let error = gateway
            .chat(
                "provider",
                &policy,
                json!([]),
                false,
                1,
                &AtomicBool::new(true),
            )
            .await
            .unwrap_err();
        assert_eq!(error.code, "cancelled");
        catalog
            .transact(|d| {
                d.cloud_fenced = true;
                Ok(())
            })
            .unwrap();
        let error = gateway
            .chat(
                "provider",
                &policy,
                json!([]),
                false,
                1,
                &AtomicBool::new(false),
            )
            .await
            .unwrap_err();
        assert_eq!(error.code, "policyChanged");
    }
}

#[cfg(test)]
#[path = "gateway_tests.rs"]
mod adapter_tests;
