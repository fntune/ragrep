use std::{collections::BTreeMap, future::Future, rc::Rc, time::Duration};

use anyhow::{Context as _, Result, ensure};
use gpui::{
    AnyElement, AnyWindowHandle, App, AppContext, Context, Div, Entity, EventEmitter,
    InteractiveElement, IntoElement, ParentElement, Render, SharedString,
    StatefulInteractiveElement, Styled, Task, Window, div, prelude::FluentBuilder as _, px,
};
use gpui_component::{
    ActiveTheme, Disableable, Selectable, Sizable, StyledExt,
    button::{Button, ButtonVariants},
    checkbox::Checkbox,
    input::{Input, InputState},
};
use objc2_foundation::NSString;
use objc2_service_management::{SMAppService, SMAppServiceStatus};
use reqwest::{Method, StatusCode};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use uuid::Uuid;

use crate::client::{Client, Rejected, runtime};

const SETTINGS: &str = "/v1/settings";
const LOGIN_ITEM: &str = "dev.ragrep.host";
const CREDENTIAL_STATUS_BUDGET: Duration = Duration::from_secs(2);
const EMBEDDING_REFERENCE: &str = "models:embedding";
const SAVE_RETRY_DELAYS: [Duration; 3] = [
    Duration::from_millis(500),
    Duration::from_secs(2),
    Duration::from_secs(5),
];

pub enum SettingsChanged {
    Committed(Value),
    LiveSaveFailed(String),
}

pub struct SettingsPane {
    window: AnyWindowHandle,
    client: Option<Client>,
    generation: u64,
    poll: Option<Task<()>>,
    credential_check: Option<Task<()>>,
    saved: Value,
    draft: Value,
    provider_enabled: bool,
    provider_preset: ProviderPreset,
    provider_drafts: BTreeMap<ProviderPreset, Value>,
    credential_status: BTreeMap<String, bool>,
    cloud_enabled: bool,
    fields: Fields,
    active: bool,
    ready: bool,
    busy: bool,
    message: Option<String>,
    error: Option<String>,
    model_status: Value,
    model_revision: u64,
    login_status: SMAppServiceStatus,
    section: SettingsSection,
    confirm_reset: bool,
    has_login_item: bool,
}

impl EventEmitter<SettingsChanged> for SettingsPane {}

struct Fields {
    local_model: Entity<InputState>,
    local_endpoint: Entity<InputState>,
    provider_model: Entity<InputState>,
    provider_endpoint: Entity<InputState>,
    provider_key: Entity<InputState>,
    cloud_model: Entity<InputState>,
    cloud_endpoint: Entity<InputState>,
    cloud_dim: Entity<InputState>,
    cloud_key: Entity<InputState>,
    debounce: Entity<InputState>,
    min_chars: Entity<InputState>,
}

struct KeyReplacement {
    reference: String,
    secret: String,
}

impl KeyReplacement {
    fn for_connection(connection: &Value, secret: Option<String>) -> Result<Option<Self>> {
        secret
            .map(|secret| {
                Ok(Self {
                    reference: connection["credentialRef"]
                        .as_str()
                        .context("Missing reference for the new key")?
                        .to_owned(),
                    secret,
                })
            })
            .transpose()
    }
}

enum Settled {
    Saved(Value),
    NotApplied(anyhow::Error),
    Reload {
        settings: Result<Value>,
        error: String,
        first_attempt_rejected: bool,
    },
}

#[derive(Clone, Copy)]
enum SettingsEdit {
    Pane,
    LiveSwitch,
}

enum Effect {
    Loaded(Value),
    Write(SettingsEdit, Settled),
    Model { status: Value, download: bool },
    LearningReset,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SettingsSection {
    General,
    Models,
    Search,
}

impl SettingsSection {
    fn title(self) -> &'static str {
        match self {
            Self::General => "General",
            Self::Models => "Models",
            Self::Search => "Search",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum ProviderPreset {
    Anthropic,
    OpenRouter,
    Compatible,
}

impl ProviderPreset {
    fn label(self) -> &'static str {
        match self {
            Self::Anthropic => "Anthropic",
            Self::OpenRouter => "OpenRouter",
            Self::Compatible => "OpenAI-compatible",
        }
    }

    fn protocol(self) -> &'static str {
        match self {
            Self::Anthropic => "anthropic",
            Self::OpenRouter | Self::Compatible => "openai",
        }
    }

    fn credential_ref(self) -> &'static str {
        match self {
            Self::Anthropic => "models:anthropic",
            Self::OpenRouter => "models:openrouter",
            Self::Compatible => "models:provider",
        }
    }

    fn connection(self) -> Value {
        let (endpoint, model) = match self {
            Self::Anthropic => ("https://api.anthropic.com", "claude-haiku-5-5"),
            Self::OpenRouter => ("https://openrouter.ai/api/v1", "anthropic/claude-haiku-5.5"),
            Self::Compatible => ("https://api.openai.com/v1", ""),
        };
        json!({"provider": self.protocol(), "baseUrl": endpoint, "model": model,
            "credentialRef": (self != Self::Compatible).then(|| self.credential_ref())})
    }

    fn for_connection(connection: &Value) -> Self {
        if connection["provider"].as_str() == Some("anthropic") {
            Self::Anthropic
        } else if connection["baseUrl"]
            .as_str()
            .is_some_and(|value| value.trim_end_matches('/') == "https://openrouter.ai/api/v1")
        {
            Self::OpenRouter
        } else {
            Self::Compatible
        }
    }
}

impl SettingsPane {
    pub fn new(window: &mut Window, cx: &mut Context<Self>) -> Self {
        let window_handle = window.window_handle();
        let mut field = |placeholder: &'static str, masked| {
            cx.new(|cx| {
                InputState::new(window, cx)
                    .placeholder(placeholder)
                    .masked(masked)
            })
        };
        Self {
            window: window_handle,
            client: None,
            generation: 0,
            poll: None,
            credential_check: None,
            saved: Value::Null,
            draft: Value::Null,
            provider_enabled: false,
            provider_preset: ProviderPreset::Anthropic,
            provider_drafts: BTreeMap::new(),
            credential_status: BTreeMap::new(),
            cloud_enabled: false,
            fields: Fields {
                local_model: field("gemma3:4b", false),
                local_endpoint: field("http://127.0.0.1:11435/v1", false),
                provider_model: field("Model name", false),
                provider_endpoint: field("https://api.openai.com/v1", false),
                provider_key: field("Enter a new API key", true),
                cloud_model: field("Embedding model", false),
                cloud_endpoint: field("Provider default", false),
                cloud_dim: field("Provider default", false),
                cloud_key: field("Enter a new embedding API key", true),
                debounce: field("700", false),
                min_chars: field("3", false),
            },
            ready: false,
            active: false,
            busy: false,
            message: None,
            error: None,
            model_status: Value::Null,
            model_revision: 0,
            login_status: login_status(),
            section: SettingsSection::General,
            confirm_reset: false,
            has_login_item: has_login_item(),
        }
    }

    pub fn set_client(
        &mut self,
        connection: Option<(Client, Value)>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.generation += 1;
        self.client = None;
        self.poll = None;
        self.credential_check = None;
        self.confirm_reset = false;
        self.ready = false;
        self.busy = false;
        self.message = None;
        self.error = None;
        self.model_status = Value::Null;
        self.credential_status.clear();
        self.provider_drafts.clear();
        self.login_status = login_status();
        if let Some((client, settings)) = connection {
            self.client = Some(client);
            self.install(settings, window, cx);
            self.check_credentials(cx);
        }
        self.refresh(cx);
        cx.notify();
    }

    pub fn set_active(&mut self, active: bool, cx: &mut Context<Self>) {
        self.active = active;
        if active {
            self.refresh(cx);
        } else {
            self.poll = None;
            self.confirm_reset = false;
        }
    }

    fn refresh(&mut self, cx: &mut Context<Self>) {
        if !self.active {
            return;
        }
        if let Some(client) = self.client.clone() {
            if !self.ready {
                self.load(cx);
            }
            if self.poll.is_some()
                || !matches!(
                    self.section,
                    SettingsSection::General | SettingsSection::Models
                )
            {
                return;
            }
            let generation = self.generation;
            let section = self.section;
            let executor = cx.background_executor().clone();
            self.poll = Some(cx.spawn(async move |this, cx| {
                loop {
                    let Ok(revision) = this.update(cx, |pane, _| pane.model_revision) else {
                        break;
                    };
                    let status = if section == SettingsSection::Models {
                        let client = client.clone();
                        runtime()
                                .spawn(async move {
                                    client.platform("localModel.status", json!({})).await
                                })
                                .await
                                .ok()
                                .and_then(Result::ok)
                    } else {
                        None
                    };
                    let Ok(current) = this.update(cx, |pane, cx| {
                        if pane.generation != generation {
                            return false;
                        }
                        if section == SettingsSection::General {
                            let status_at_login = login_status();
                            if pane.login_status != status_at_login {
                                pane.login_status = status_at_login;
                                cx.notify();
                            }
                        }
                        if pane.model_revision == revision
                            && let Some(value) = status
                            && pane.model_status != value
                        {
                            pane.model_status = value;
                            cx.notify();
                        }
                        true
                    }) else {
                        break;
                    };
                    if !current {
                        break;
                    }
                    executor.timer(Duration::from_secs(3)).await;
                }
            }));
        }
    }

    fn load(&mut self, cx: &mut Context<Self>) {
        if self.busy {
            return;
        }
        let Some(client) = self.client.clone() else {
            return;
        };
        self.run(cx, async move {
            Ok(Effect::Loaded(load_document(&client).await?))
        });
    }

    fn select_section(&mut self, section: SettingsSection, cx: &mut Context<Self>) {
        if self.section != section {
            self.section = section;
            self.confirm_reset = false;
            self.poll = None;
            self.refresh(cx);
            cx.notify();
        }
    }

    fn check_credentials(&mut self, cx: &mut Context<Self>) {
        let Some(client) = self.client.clone() else {
            return;
        };
        let generation = self.generation;
        let provider_reference = self.draft["providerModel"]["credentialRef"]
            .as_str()
            .map(str::to_owned);
        let cloud_reference = self.draft["cloudEmbedding"]["credentialRef"]
            .as_str()
            .map(str::to_owned);
        self.credential_check = Some(cx.spawn(async move |this, cx| {
            let result = runtime()
                .spawn(async move {
                    credential_statuses(&client, [provider_reference, cloud_reference]).await
                })
                .await;
            let _ = this.update(cx, |pane, cx| {
                if pane.generation == generation {
                    pane.credential_check = None;
                    pane.credential_status = result.unwrap_or_default();
                    if pane.active && pane.section == SettingsSection::Models {
                        cx.notify();
                    }
                }
            });
        }));
    }

    pub fn can_save(&self) -> bool {
        self.ready && !self.busy
    }

    pub fn set_live(&mut self, enabled: bool, cx: &mut Context<Self>) {
        self.save_edit(SettingsEdit::LiveSwitch, cx, |pane, _| {
            let mut draft = pane.saved.clone();
            draft["liveSearch"]["enabled"] = json!(enabled);
            Ok((draft, Vec::new()))
        });
    }

    fn run(
        &mut self,
        cx: &mut Context<Self>,
        operation: impl Future<Output = Result<Effect>> + Send + 'static,
    ) {
        let window = self.window;
        let generation = self.generation;
        self.busy = true;
        self.error = None;
        self.message = None;
        cx.notify();
        cx.spawn(async move |this, cx| {
            let result = runtime()
                .spawn(operation)
                .await
                .context("The settings task ended unexpectedly")
                .and_then(|result| result);
            let _ = cx.update_window(window, |_, window, cx| {
                let _ = this.update(cx, |pane, cx| {
                    if pane.generation == generation {
                        pane.finish(result, window, cx);
                    }
                });
            });
        })
        .detach();
    }

    fn finish(&mut self, result: Result<Effect>, window: &mut Window, cx: &mut Context<Self>) {
        self.busy = false;
        self.message = match result {
            Ok(Effect::Loaded(value)) => {
                self.install_committed(value, window, cx);
                None
            }
            Ok(Effect::Write(edit, settled)) => self.finish_save(edit, settled, window, cx),
            Ok(Effect::Model { status, download }) => {
                self.model_revision += 1;
                if let Some(endpoint) = status["baseUrl"].as_str() {
                    set(&self.fields.local_endpoint, endpoint.to_owned(), window, cx);
                }
                self.model_status = status;
                Some(if download {
                    "Model download started. Save settings to use this model.".into()
                } else {
                    "Local runtime started with cloud forwarding disabled.".into()
                })
            }
            Ok(Effect::LearningReset) => Some("Retrieval learning reset.".into()),
            Err(error) => {
                self.error = Some(error.to_string());
                None
            }
        };
        cx.notify();
    }

    fn finish_save(
        &mut self,
        edit: SettingsEdit,
        settled: Settled,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Option<String> {
        let error = match settled {
            Settled::Saved(value) => {
                match edit {
                    SettingsEdit::Pane => self.install_committed(value, window, cx),
                    SettingsEdit::LiveSwitch => {
                        self.draft["liveSearch"]["enabled"] =
                            value["liveSearch"]["enabled"].clone();
                        self.saved = value.clone();
                        cx.emit(SettingsChanged::Committed(value));
                    }
                }
                return Some("Settings saved.".into());
            }
            Settled::NotApplied(error) => error.to_string(),
            Settled::Reload {
                settings, error, ..
            } => match settings {
                Ok(value) => {
                    self.install_committed(value, window, cx);
                    format!("{error} Review the current settings before saving again.")
                }
                Err(load_error) => {
                    self.ready = false;
                    format!(
                        "{error} Could not load the current settings ({load_error}). Open Settings to reload them."
                    )
                }
            },
        };
        if matches!(edit, SettingsEdit::LiveSwitch) {
            cx.emit(SettingsChanged::LiveSaveFailed(error.clone()));
        }
        self.error = Some(error);
        None
    }

    fn install_committed(&mut self, value: Value, window: &mut Window, cx: &mut Context<Self>) {
        self.install(value.clone(), window, cx);
        self.check_credentials(cx);
        cx.emit(SettingsChanged::Committed(value));
    }

    fn install(&mut self, value: Value, window: &mut Window, cx: &mut Context<Self>) {
        let fields = &self.fields;
        let cloud = &value["cloudEmbedding"];
        let provider = if value["providerModel"].is_null() {
            ProviderPreset::Anthropic.connection()
        } else {
            value["providerModel"].clone()
        };
        self.provider_preset = ProviderPreset::for_connection(&provider);
        self.provider_drafts.clear();
        self.provider_drafts
            .insert(self.provider_preset, provider.clone());
        for (field, value) in [
            (&fields.local_model, value["localModel"]["model"].as_str()),
            (
                &fields.local_endpoint,
                value["localModel"]["baseUrl"].as_str(),
            ),
            (&fields.provider_model, provider["model"].as_str()),
            (
                &fields.provider_endpoint,
                provider["baseUrl"]
                    .as_str()
                    .or(Some("https://api.openai.com/v1")),
            ),
            (
                &fields.cloud_model,
                cloud["modelName"].as_str().or(Some("voyage-4")),
            ),
            (&fields.cloud_endpoint, cloud["baseUrl"].as_str()),
            (&fields.provider_key, None),
            (&fields.cloud_key, None),
        ] {
            set(field, value.unwrap_or_default().to_owned(), window, cx);
        }
        for (field, value) in [
            (&fields.cloud_dim, &cloud["dim"]),
            (&fields.debounce, &value["liveSearch"]["debounceMs"]),
            (&fields.min_chars, &value["liveSearch"]["minChars"]),
        ] {
            let value = value
                .as_u64()
                .map(|number| number.to_string())
                .unwrap_or_default();
            set(field, value, window, cx);
        }
        self.saved = value.clone();
        self.draft = value;
        self.provider_enabled = !self.draft["providerModel"].is_null();
        self.draft["providerModel"] = provider;
        self.cloud_enabled = !self.draft["cloudEmbedding"].is_null();
        if !self.cloud_enabled {
            self.draft["cloudEmbedding"] = json!({"provider": "voyage"});
        }
        self.ready = true;
    }

    fn save(&mut self, cx: &mut Context<Self>) {
        self.save_edit(SettingsEdit::Pane, cx, Self::build_settings);
    }

    fn save_edit(
        &mut self,
        edit: SettingsEdit,
        cx: &mut Context<Self>,
        build: impl FnOnce(&Self, &App) -> Result<(Value, Vec<KeyReplacement>)>,
    ) {
        if !self.can_save() {
            return;
        }
        let Some(client) = self.client.clone() else {
            return;
        };
        let settings = settings_revision(&self.saved).and_then(|revision| {
            let (draft, keys) = build(self, cx)?;
            Ok((revision, draft, keys))
        });
        let (expected_revision, draft, keys) = match settings {
            Ok(values) => values,
            Err(error) => {
                self.error = Some(error.to_string());
                self.message = None;
                cx.notify();
                return;
            }
        };
        self.run(cx, async move {
            let mut stored = Ok(());
            for key in &keys {
                stored = client
                    .platform(
                        "credential.store",
                        json!({"reference": key.reference, "credentials": {"apiKey": key.secret, "token": key.secret}}),
                    )
                    .await
                    .map(drop);
                if stored.is_err() {
                    break;
                }
            }
            let settled = match stored {
                Ok(()) => {
                    settle(
                        draft,
                        expected_revision,
                        |method, body| client.call(method, SETTINGS, body),
                        &SAVE_RETRY_DELAYS,
                    )
                    .await
                }
                Err(error) => Settled::NotApplied(error),
            };
            for reference in unused_references(&keys, &settled) {
                // A leftover Keychain item is unreachable from settings, so a failed cleanup must not change the save result.
                let _ = client
                    .platform("credential.delete", json!({"reference": reference}))
                    .await;
            }
            Ok(Effect::Write(edit, settled))
        });
    }

    fn build_settings(&self, cx: &App) -> Result<(Value, Vec<KeyReplacement>)> {
        let mut draft = self.draft.clone();
        let value = |field: &Entity<InputState>| field.read(cx).value().trim().to_owned();
        let fields = &self.fields;
        draft["localModel"]["model"] = json!(value(&fields.local_model));
        draft["localModel"]["baseUrl"] = json!(value(&fields.local_endpoint));
        validate_endpoint(&draft["localModel"]["baseUrl"], "Local endpoint", true)?;
        let model = draft["localModel"]["model"].as_str().unwrap_or_default();
        ensure!(
            !model.is_empty() && !model.ends_with("-cloud") && !model.contains(":cloud"),
            "Enter a local model name with cloud forwarding disabled."
        );
        let debounce = value(&fields.debounce)
            .parse::<u64>()
            .context("Enter a typing pause in milliseconds.")?;
        ensure!(
            (200..=5000).contains(&debounce),
            "Typing pause must be between 200 and 5,000 ms."
        );
        draft["liveSearch"]["debounceMs"] = json!(debounce);
        let min_chars = value(&fields.min_chars)
            .parse::<usize>()
            .ok()
            .filter(|minimum| *minimum > 0)
            .context("Minimum query length must be at least one character.")?;
        draft["liveSearch"]["minChars"] = json!(min_chars);

        let mut keys = Vec::new();
        if self.provider_enabled {
            let provider_key = nonempty(value(&fields.provider_key));
            draft["providerModel"] = provider_connection(
                &draft["providerModel"],
                self.provider_preset,
                value(&fields.provider_model),
                value(&fields.provider_endpoint),
                provider_key.is_some(),
            )?;
            if provider_key.is_none()
                && let Some(reference) = draft["providerModel"]["credentialRef"].as_str()
            {
                ensure!(
                    self.credential_status.get(reference) != Some(&false),
                    "Enter an API key for {} before saving.",
                    self.provider_preset.label()
                );
            }
            keys.extend(KeyReplacement::for_connection(
                &draft["providerModel"],
                provider_key,
            )?);
        } else {
            draft["providerModel"] = Value::Null;
        }
        if self.cloud_enabled {
            let cloud = &mut draft["cloudEmbedding"];
            let model = value(&fields.cloud_model);
            ensure!(!model.is_empty(), "Enter a cloud embedding model name.");
            cloud["modelName"] = json!(model);
            cloud["baseUrl"] = json!(nonempty(value(&fields.cloud_endpoint)));
            if !cloud["baseUrl"].is_null() {
                validate_endpoint(&cloud["baseUrl"], "Cloud embedding endpoint", false)?;
            }
            let dim = value(&fields.cloud_dim);
            cloud["dim"] = if dim.is_empty() {
                Value::Null
            } else {
                json!(
                    dim.parse::<usize>()
                        .ok()
                        .filter(|dim| *dim > 0)
                        .context("Cloud embedding dimensions must be a positive integer.")?
                )
            };
            let embedding_key = nonempty(value(&fields.cloud_key));
            draft["cloudEmbedding"] = embedding_connection(
                &self.saved["cloudEmbedding"],
                &draft["cloudEmbedding"],
                embedding_key.is_some(),
            )?;
            keys.extend(KeyReplacement::for_connection(
                &draft["cloudEmbedding"],
                embedding_key,
            )?);
        } else {
            draft["cloudEmbedding"] = Value::Null;
        }
        Ok((draft, keys))
    }

    fn choose_provider(
        &mut self,
        preset: ProviderPreset,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.provider_preset == preset {
            return;
        }
        let previous = provider_draft(
            &self.draft["providerModel"],
            self.fields.provider_model.read(cx).value().to_string(),
            self.fields.provider_endpoint.read(cx).value().to_string(),
        );
        self.provider_drafts.insert(self.provider_preset, previous);
        let connection = self
            .provider_drafts
            .get(&preset)
            .cloned()
            .unwrap_or_else(|| preset.connection());
        set(
            &self.fields.provider_model,
            connection["model"].as_str().unwrap_or_default().to_owned(),
            window,
            cx,
        );
        set(
            &self.fields.provider_endpoint,
            connection["baseUrl"]
                .as_str()
                .unwrap_or_default()
                .to_owned(),
            window,
            cx,
        );
        set(&self.fields.provider_key, String::new(), window, cx);
        self.draft["providerModel"] = connection;
        self.provider_preset = preset;
        self.error = None;
        self.message = None;
        cx.notify();
    }

    fn provider_choices(&self, cx: &Context<Self>) -> Div {
        div().flex().flex_wrap().gap_2().children(
            [
                ProviderPreset::Anthropic,
                ProviderPreset::OpenRouter,
                ProviderPreset::Compatible,
            ]
            .map(|preset| {
                panel_button(
                    preset.label(),
                    preset.label(),
                    !self.busy,
                    cx,
                    |button| {
                        button
                            .small()
                            .ghost()
                            .selected(self.provider_preset == preset)
                    },
                    move |pane, window, cx| pane.choose_provider(preset, window, cx),
                )
            }),
        )
    }

    fn local_model(&mut self, download: bool, cx: &mut Context<Self>) {
        let Some(client) = self.client.clone() else {
            return;
        };
        let model = self.fields.local_model.read(cx).value().to_string();
        let action = if download {
            "localModel.pull"
        } else {
            "localModel.start"
        };
        self.model_revision += 1;
        self.run(cx, async move {
            let status = client.platform(action, json!({"model": model})).await?;
            Ok(Effect::Model { status, download })
        });
    }

    fn reset_learning(&mut self, cx: &mut Context<Self>) {
        if !std::mem::take(&mut self.confirm_reset) || self.busy {
            return;
        }
        let Some(client) = self.client.clone() else {
            return;
        };
        self.run(cx, async move {
            client.call(Method::DELETE, "/v1/feedback", None).await?;
            Ok(Effect::LearningReset)
        });
    }

    fn toggle_login(&mut self, enabled: bool, cx: &mut Context<Self>) {
        let service = login_item_service();
        let result = if enabled {
            unsafe { service.registerAndReturnError() }
        } else {
            unsafe { service.unregisterAndReturnError() }
        };
        self.login_status = unsafe { service.status() };
        self.error = result
            .err()
            .map(|error| error.localizedDescription().to_string());
        self.message = None;
        cx.notify();
    }

    fn switch(
        &self,
        id: &'static str,
        label: &'static str,
        checked: bool,
        cx: &Context<Self>,
        changed: impl Fn(&mut Self, bool) + 'static,
    ) -> AnyElement {
        panel_checkbox(
            id,
            label,
            !self.busy,
            checked,
            cx,
            move |pane, value, cx| {
                changed(pane, value);
                cx.notify();
            },
        )
    }

    fn choices(
        &self,
        active: &Value,
        options: &[(&'static str, &'static str, &'static str)],
        cx: &Context<Self>,
        changed: fn(&mut Self, &'static str),
    ) -> Div {
        div()
            .flex()
            .flex_wrap()
            .gap_2()
            .children(options.iter().map(|&(id, label, value)| {
                panel_button(
                    id,
                    label,
                    !self.busy,
                    cx,
                    |button| {
                        button
                            .small()
                            .ghost()
                            .selected(active.as_str() == Some(value))
                    },
                    move |pane, _, cx| {
                        changed(pane, value);
                        cx.notify();
                    },
                )
            }))
    }
}

pub(crate) fn panel_button<T: 'static>(
    id: impl Into<SharedString>,
    label: impl Into<SharedString>,
    enabled: bool,
    cx: &Context<T>,
    style: impl FnOnce(Button) -> Button,
    action: impl Fn(&mut T, &mut Window, &mut Context<T>) + 'static,
) -> AnyElement {
    let id = id.into();
    let label = label.into();
    let action = Rc::new(action);
    let click = action.clone();
    let entity = cx.weak_entity();
    let button = style(Button::new(id.clone()).label(label.clone()))
        .disabled(!enabled)
        .on_click(cx.listener(move |pane, _, window, cx| click(pane, window, cx)));
    crate::accessibility::button(
        button,
        id.to_string(),
        label.to_string(),
        enabled,
        move |window, cx| {
            let _ = entity.update(cx, |pane, cx| action(pane, window, cx));
        },
    )
    .into_any_element()
}

pub(crate) fn panel_checkbox<T: 'static>(
    id: impl Into<SharedString>,
    label: impl Into<SharedString>,
    enabled: bool,
    checked: bool,
    cx: &Context<T>,
    action: impl Fn(&mut T, bool, &mut Context<T>) + 'static,
) -> AnyElement {
    let id = id.into();
    let label = label.into();
    let action = Rc::new(action);
    let click = action.clone();
    let entity = cx.weak_entity();
    let checkbox = Checkbox::new(id.clone())
        .label(label.clone())
        .checked(checked)
        .disabled(!enabled)
        .on_click(cx.listener(move |pane, value: &bool, _, cx| click(pane, *value, cx)));
    crate::accessibility::checkbox(
        checkbox,
        id.to_string(),
        label.to_string(),
        enabled,
        checked,
        move |_, cx| {
            let _ = entity.update(cx, |pane, cx| action(pane, !checked, cx));
        },
    )
    .into_any_element()
}

impl Render for SettingsPane {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = cx.theme();
        let muted = theme.muted_foreground;
        let danger = theme.danger;
        let content = div()
            .id(("settings-scroll", self.section as usize))
            .w_full()
            .flex_1()
            .min_w_0()
            .min_h_0()
            .flex()
            .flex_col()
            .overflow_y_scroll()
            .px_6()
            .py_4()
            .child(
                div()
                    .max_w(px(760.))
                    .mx_auto()
                    .w_full()
                    .flex_shrink_0()
                    .flex()
                    .flex_col()
                    .gap_3()
                    .child(div().text_sm().text_color(muted).child(match self.section {
                        SettingsSection::General => "Background host and login behavior.",
                        SettingsSection::Models => {
                            "Local runtimes, answer providers, and embeddings."
                        }
                        SettingsSection::Search => "Live query expansion and retrieval feedback.",
                    })),
            );

        if !self.ready {
            let message = if let Some(error) = &self.error {
                error.as_str()
            } else if self.client.is_some() {
                "Loading settings…"
            } else {
                "Waiting for the background host…"
            };
            return div().size_full().flex().flex_col().child(
                content.child(
                    div()
                        .mx_auto()
                        .max_w(px(760.))
                        .w_full()
                        .mt_4()
                        .text_sm()
                        .text_color(muted)
                        .child(crate::accessibility::status(
                            div().child(message.to_owned()),
                            "settings-load-status",
                            message,
                            self.error.is_some(),
                        ))
                        .when(self.error.is_some() && self.client.is_some(), |this| {
                            this.child(div().mt_3().child(panel_button(
                                "retry-settings",
                                "Retry",
                                !self.busy,
                                cx,
                                |button| button.outline(),
                                |pane, _, cx| pane.load(cx),
                            )))
                        }),
                ),
            );
        }

        let locked = self.busy;
        let fields = &self.fields;
        let panel = match self.section {
            SettingsSection::General => {
                let pending_login = self.login_status == SMAppServiceStatus::RequiresApproval;
                let has_login_item = self.has_login_item;
                card("Background", cx)
            .child(panel_checkbox("start-at-login", "Start Ragrep at login",
                has_login_item && !locked, self.login_status == SMAppServiceStatus::Enabled || pending_login, cx,
                |pane, enabled, cx| pane.toggle_login(enabled, cx)))
            .when(pending_login, |this| this.child(
                div().child(panel_button("approve-login", "Approve in Login Items settings", !locked, cx,
                    |button| button.small().outline(),
                    |_, _, _| unsafe { SMAppService::openSystemSettingsLoginItems() })),
            ))
            .when(!has_login_item, |this| this.child(
                div().text_sm().text_color(muted).child("The packaged background host is required to start at login."),
            ))
            .child(div().text_sm().text_color(muted)
                .child("The background host keeps sources, Raycast, and Spotlight available after the window closes."))
            }
            SettingsSection::Models => {
                let model_status = &self.model_status;
                let downloading = model_status["downloading"].as_str();
                let model_ready = model_status["running"].as_bool() == Some(true);
                let provider = &self.draft["providerModel"];
                let cloud = &self.draft["cloudEmbedding"];
                let provider_key_status = match provider["credentialRef"]
                    .as_str()
                    .and_then(|reference| self.credential_status.get(reference))
                {
                    Some(true) => "API key saved in Keychain. Leave blank to keep it.",
                    Some(false) => "No API key saved for this provider. Enter one above.",
                    None if self.credential_check.is_some() => "Checking Keychain…",
                    None => "Enter an API key, or leave blank to keep the configured credential.",
                };
                let cloud_key_status = match cloud["credentialRef"]
                    .as_str()
                    .and_then(|reference| self.credential_status.get(reference))
                {
                    Some(true) => {
                        "An embedding key is stored in Keychain. Leave the field blank to keep it."
                    }
                    Some(false) => "No embedding key saved. Enter one above.",
                    None if self.credential_check.is_some()
                        && cloud["credentialRef"].is_string() =>
                    {
                        "Checking Keychain…"
                    }
                    None => {
                        "Enter an embedding key, or leave blank to keep the configured credential."
                    }
                };
                let local = card("Local answers and query expansion", cx)
                    .child(field("Local model", &fields.local_model, locked))
                    .child(field("Local endpoint", &fields.local_endpoint, locked))
                    .child(
                        div()
                            .flex()
                            .flex_wrap()
                            .gap_2()
                            .child(panel_button(
                                "local-model-start",
                                "Start local runtime",
                                !locked,
                                cx,
                                |button| button.small().outline(),
                                |pane, _, cx| pane.local_model(false, cx),
                            ))
                            .child(panel_button(
                                "local-model-pull",
                                "Download model",
                                !locked && downloading.is_none(),
                                cx,
                                |button| button.small().outline(),
                                |pane, _, cx| pane.local_model(true, cx),
                            )),
                    )
                    .when_some(
                        downloading.map(|model| format!("Downloading {model}…")),
                        |this, label| {
                            this.child(crate::accessibility::status(
                                div().text_sm().text_color(muted).child(label.clone()),
                                "local-model-download-status",
                                label,
                                false,
                            ))
                        },
                    )
                    .when(model_ready && downloading.is_none(), |this| {
                        this.child(crate::accessibility::status(
                            div()
                                .text_sm()
                                .text_color(muted)
                                .child("Local runtime is running."),
                            "local-model-status",
                            "Local runtime is running.",
                            false,
                        ))
                    })
                    .when_some(
                        model_status["error"].as_str().map(str::to_owned),
                        |this, error| {
                            this.child(crate::accessibility::status(
                                div().text_sm().text_color(danger).child(error.clone()),
                                "local-model-error",
                                error,
                                true,
                            ))
                        },
                    )
                    .child(div().text_sm().text_color(muted).child(
                        "Ragrep starts an isolated Ollama runtime with cloud forwarding disabled.",
                    ));

                let provider_card = card("Provider answers and live expansion", cx)
            .child(self.switch("provider-toggle", "Configure a provider", self.provider_enabled, cx, |pane, enabled| {
                pane.provider_enabled = enabled;
            }))
            .when(self.provider_enabled, |this| this
                .child(self.provider_choices(cx))
                .child(field("Endpoint", &fields.provider_endpoint, locked))
                .child(field("Model", &fields.provider_model, locked))
                .child(secure_field("API key", &fields.provider_key, locked))
                .child(crate::accessibility::text(div().text_sm().text_color(muted).child(provider_key_status), "provider-key-status", provider_key_status))
                .child(div().text_sm().text_color(muted)
                    .child("Provider live search sends typed queries. Source content is sent only when that source allows provider AI.")));

                let cloud_card = card("Cloud embeddings", cx)
                    .child(self.switch(
                        "cloud-toggle",
                        "Configure cloud embeddings",
                        self.cloud_enabled,
                        cx,
                        |pane, enabled| pane.cloud_enabled = enabled,
                    ))
                    .when(self.cloud_enabled, |this| {
                        this.child(self.choices(
                            &cloud["provider"],
                            &[
                                ("cloud-voyage", "Voyage", "voyage"),
                                ("cloud-openai", "OpenAI compatible", "openai"),
                                ("cloud-gemini", "Gemini", "gemini"),
                            ],
                            cx,
                            |pane, value| pane.draft["cloudEmbedding"]["provider"] = json!(value),
                        ))
                        .child(field("Model", &fields.cloud_model, locked))
                        .child(field(
                            "Endpoint override (optional)",
                            &fields.cloud_endpoint,
                            locked,
                        ))
                        .child(field("Dimensions (optional)", &fields.cloud_dim, locked))
                        .child(secure_field("Embedding API key", &fields.cloud_key, locked))
                        .child(crate::accessibility::text(
                            div().text_sm().text_color(muted).child(cloud_key_status),
                            "embedding-key-status",
                            cloud_key_status,
                        ))
                    });
                div()
                    .flex()
                    .flex_col()
                    .gap_4()
                    .child(local)
                    .child(provider_card)
                    .child(cloud_card)
            }
            SettingsSection::Search => {
                let live = &self.draft["liveSearch"];
                card("Search and learning", cx)
                    .child(self.switch(
                        "live-search",
                        "Live enhanced search",
                        live["enabled"].as_bool() == Some(true),
                        cx,
                        |pane, enabled| {
                            pane.draft["liveSearch"]["enabled"] = json!(enabled);
                        },
                    ))
                    .child(div().text_sm().child("Live search model"))
                    .child(self.choices(
                        &live["target"],
                        &[
                            ("live-local", "Local", "local"),
                            ("live-provider", "Provider", "provider"),
                        ],
                        cx,
                        |pane, value| pane.draft["liveSearch"]["target"] = json!(value),
                    ))
                    .child(field("Typing pause (ms)", &fields.debounce, locked))
                    .child(field("Minimum query length", &fields.min_chars, locked))
                    .child(self.switch(
                        "learning",
                        "Learn from explicit feedback",
                        self.draft["learning"].as_bool() == Some(true),
                        cx,
                        |pane, enabled| {
                            pane.draft["learning"] = json!(enabled);
                        },
                    ))
                    .when(self.confirm_reset, |this| {
                        let message = "Clear the feedback Ragrep uses to rank results?";
                        this.child(crate::accessibility::text(
                            div().text_sm().child(message),
                            "reset-learning-description",
                            message,
                        ))
                    })
                    .child(
                        div()
                            .flex()
                            .gap_2()
                            .child(panel_button(
                                "reset-learning",
                                if self.confirm_reset {
                                    "Cancel"
                                } else {
                                    "Reset retrieval learning"
                                },
                                !locked,
                                cx,
                                |button| {
                                    if self.confirm_reset {
                                        button.small().ghost()
                                    } else {
                                        button.small().outline()
                                    }
                                },
                                |pane, _, cx| {
                                    pane.confirm_reset = !pane.confirm_reset;
                                    cx.notify();
                                },
                            ))
                            .when(self.confirm_reset, |this| {
                                this.child(panel_button(
                                    "confirm-reset-learning",
                                    "Clear retrieval feedback",
                                    !locked,
                                    cx,
                                    |button| button.small().danger(),
                                    |pane, _, cx| pane.reset_learning(cx),
                                ))
                            }),
                    )
            }
        };

        div()
            .size_full()
            .flex()
            .flex_col()
            .child(
                div()
                    .flex_shrink_0()
                    .border_b_1()
                    .border_color(theme.border)
                    .px_6()
                    .py_3()
                    .child(
                        div()
                            .max_w(px(760.))
                            .mx_auto()
                            .flex()
                            .flex_wrap()
                            .gap_2()
                            .children(
                                [
                                    SettingsSection::General,
                                    SettingsSection::Models,
                                    SettingsSection::Search,
                                ]
                                .map(|section| {
                                    panel_button(
                                        format!("settings-{}", section.title()),
                                        section.title(),
                                        true,
                                        cx,
                                        |button| {
                                            button.small().ghost().selected(self.section == section)
                                        },
                                        move |pane, _, cx| pane.select_section(section, cx),
                                    )
                                }),
                            ),
                    ),
            )
            .child(
                content.child(
                    div()
                        .mx_auto()
                        .max_w(px(760.))
                        .w_full()
                        .flex_shrink_0()
                        .min_w_0()
                        .flex()
                        .flex_col()
                        .gap_4()
                        .pt_3()
                        .child(panel),
                ),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_4()
                    .border_t_1()
                    .border_color(theme.border)
                    .bg(theme.sidebar)
                    .px_6()
                    .py_2()
                    .child(crate::accessibility::status(
                        div()
                            .flex_1()
                            .text_sm()
                            .when_some(self.error.clone(), |this, error| {
                                this.text_color(danger).child(error)
                            })
                            .when_some(self.message.clone(), |this, message| {
                                this.text_color(muted).child(message)
                            }),
                        "settings-save-status",
                        self.error
                            .as_deref()
                            .or(self.message.as_deref())
                            .unwrap_or(""),
                        self.error.is_some(),
                    ))
                    .child(panel_button(
                        "save-settings",
                        "Save settings",
                        !locked,
                        cx,
                        |button| button.small().primary(),
                        |pane, _, cx| pane.save(cx),
                    )),
            )
    }
}

fn provider_draft(saved: &Value, model: String, endpoint: String) -> Value {
    let mut connection = saved.clone();
    if !same_origin(saved["baseUrl"].as_str().unwrap_or_default(), &endpoint) {
        connection["credentialRef"] = Value::Null;
    }
    connection["model"] = json!(model);
    connection["baseUrl"] = json!(endpoint);
    connection
}

fn provider_connection(
    saved: &Value,
    preset: ProviderPreset,
    model: String,
    endpoint: String,
    new_key: bool,
) -> Result<Value> {
    ensure!(!model.is_empty(), "Enter a provider model name.");
    let url = reqwest::Url::parse(&endpoint).context("Enter a valid provider endpoint URL.")?;
    ensure!(
        matches!(url.scheme(), "http" | "https")
            && url.host_str().is_some()
            && url.username().is_empty()
            && url.password().is_none(),
        "Provider endpoint must be an HTTP or HTTPS URL without embedded credentials."
    );
    let changed_origin = !same_origin(saved["baseUrl"].as_str().unwrap_or_default(), &endpoint);
    let saved_reference = saved["credentialRef"].as_str();
    let official_anthropic = url.scheme() == "https"
        && url.host_str() == Some("api.anthropic.com")
        && url.port_or_known_default() == Some(443);
    let official_openrouter = url.scheme() == "https"
        && url.host_str() == Some("openrouter.ai")
        && url.port_or_known_default() == Some(443);
    let wrong_reserved_reference = match saved_reference {
        Some("models:anthropic") => !official_anthropic,
        Some("models:openrouter") => !official_openrouter,
        _ => false,
    };
    ensure!(
        new_key || saved_reference.is_none() || (!changed_origin && !wrong_reserved_reference),
        "The provider endpoint changed. Enter its API key before saving."
    );
    let mut connection = saved.clone();
    connection["provider"] = json!(preset.protocol());
    connection["model"] = json!(model);
    connection["baseUrl"] = json!(endpoint);
    if new_key {
        connection["credentialRef"] = json!(key_reference(
            preset.credential_ref(),
            &url.origin().ascii_serialization()
        ));
    } else if changed_origin {
        connection["credentialRef"] = Value::Null;
    }
    Ok(connection)
}

fn embedding_connection(saved: &Value, draft: &Value, new_key: bool) -> Result<Value> {
    let origin = embedding_origin(draft).context("Choose a cloud embedding provider.")?;
    let mut connection = draft.clone();
    connection["credentialRef"] = if new_key {
        json!(key_reference(EMBEDDING_REFERENCE, &origin))
    } else if let Some(reference) = saved["credentialRef"].as_str() {
        ensure!(
            embedding_origin(saved).as_deref() == Some(origin.as_str()),
            "The embedding endpoint changed. Enter its API key before saving."
        );
        json!(reference)
    } else {
        Value::Null
    };
    Ok(connection)
}

fn embedding_origin(connection: &Value) -> Option<String> {
    match connection["baseUrl"].as_str() {
        Some(endpoint) => reqwest::Url::parse(endpoint)
            .ok()
            .map(|url| url.origin().ascii_serialization()),
        None => connection["provider"]
            .as_str()
            .map(|provider| format!("default:{provider}")),
    }
}

/// A new key never overwrites the Keychain item that the active settings still use.
fn key_reference(prefix: &str, origin: &str) -> String {
    format!(
        "{prefix}:{:x}:{}",
        Sha256::digest(origin.as_bytes()),
        Uuid::new_v4().simple()
    )
}

pub async fn load_document(client: &Client) -> Result<Value> {
    let value = client.call(Method::GET, SETTINGS, None).await?;
    settings_revision(&value)?;
    Ok(value)
}

fn settings_revision(settings: &Value) -> Result<u64> {
    settings["revision"]
        .as_u64()
        .context("Missing settings revision")
}

async fn settle<F, R>(
    mut draft: Value,
    expected_revision: u64,
    mut call: F,
    delays: &[Duration],
) -> Settled
where
    F: FnMut(Method, Option<Value>) -> R,
    R: Future<Output = Result<Value>>,
{
    draft["expectedRevision"] = json!(expected_revision);
    let mut delays = delays.iter();
    let mut uncertain = false;
    let (error, first_attempt_rejected) = loop {
        let result = call(Method::PUT, Some(draft.clone()))
            .await
            .and_then(|value| {
                ensure!(
                    settings_revision(&value)?.checked_sub(1) == Some(expected_revision),
                    "Unexpected revision in the save response"
                );
                Ok(value)
            });
        let error = match result {
            Ok(value) => return Settled::Saved(value),
            Err(error) => error,
        };
        if let Some(rejected) = error.downcast_ref::<Rejected>() {
            if !uncertain && rejected.status != StatusCode::CONFLICT {
                return Settled::NotApplied(error);
            }
            break (error, !uncertain);
        }
        uncertain = true;
        let Some(delay) = delays.next() else {
            break (error, false);
        };
        tokio::time::sleep(*delay).await;
    };
    let settings = call(Method::GET, None).await.and_then(|value| {
        settings_revision(&value)?;
        Ok(value)
    });
    Settled::Reload {
        settings,
        error: if first_attempt_rejected {
            format!("The settings save was rejected ({error}).")
        } else {
            format!("Ragrep could not confirm the settings save ({error}).")
        },
        first_attempt_rejected,
    }
}

fn unused_references<'a>(keys: &'a [KeyReplacement], settled: &Settled) -> Vec<&'a str> {
    match settled {
        Settled::NotApplied(_)
        | Settled::Reload {
            first_attempt_rejected: true,
            ..
        } => keys.iter().map(|key| key.reference.as_str()).collect(),
        // SHORTCUT: Keep published and possibly published keys until the service can retire references atomically with settings writes.
        Settled::Saved(_) | Settled::Reload { .. } => Vec::new(),
    }
}

fn same_origin(first: &str, second: &str) -> bool {
    match (reqwest::Url::parse(first), reqwest::Url::parse(second)) {
        (Ok(first), Ok(second)) => first.origin() == second.origin(),
        _ => false,
    }
}

async fn credential_statuses(
    client: &Client,
    saved_references: [Option<String>; 2],
) -> BTreeMap<String, bool> {
    let mut references = ["models:anthropic", "models:openrouter", "models:provider"]
        .into_iter()
        .map(str::to_owned)
        .collect::<Vec<_>>();
    for reference in saved_references.into_iter().flatten() {
        if !references.contains(&reference) {
            references.push(reference);
        }
    }
    let checks = references.into_iter().map(|reference| async move {
        let status = client
            .platform("credential.status", json!({"reference": reference}))
            .await
            .ok()?;
        Some((reference, status["stored"].as_bool()?))
    });
    bounded_credential_statuses(checks, CREDENTIAL_STATUS_BUDGET).await
}

async fn bounded_credential_statuses<F>(
    checks: impl IntoIterator<Item = F>,
    budget: Duration,
) -> BTreeMap<String, bool>
where
    F: Future<Output = Option<(String, bool)>>,
{
    let deadline = tokio::time::Instant::now() + budget;
    let checks = checks.into_iter().map(|check| async move {
        tokio::time::timeout_at(deadline, check)
            .await
            .ok()
            .flatten()
    });
    futures_util::future::join_all(checks)
        .await
        .into_iter()
        .flatten()
        .collect()
}

fn login_status() -> SMAppServiceStatus {
    unsafe { login_item_service().status() }
}

// The identifier must match the signed helper in Contents/Library/LoginItems.
fn login_item_service() -> objc2::rc::Retained<SMAppService> {
    unsafe { SMAppService::loginItemServiceWithIdentifier(&NSString::from_str(LOGIN_ITEM)) }
}

fn has_login_item() -> bool {
    objc2_foundation::NSBundle::mainBundle()
        .bundleURL()
        .path()
        .map(|path| std::path::PathBuf::from(path.to_string()))
        .is_some_and(|path| {
            path.join("Contents/Library/LoginItems/RagrepHost.app")
                .is_dir()
        })
}

fn validate_endpoint(value: &Value, label: &str, local: bool) -> Result<()> {
    let parsed = reqwest::Url::parse(value.as_str().unwrap_or_default())
        .with_context(|| format!("Enter a valid {label} URL."))?;
    ensure!(
        matches!(parsed.scheme(), "http" | "https") && parsed.host_str().is_some(),
        "{label} must use HTTP or HTTPS."
    );
    if local {
        ensure!(
            matches!(parsed.host_str(), Some("127.0.0.1" | "localhost" | "::1")),
            "{label} must point to a loopback address."
        );
    }
    Ok(())
}

fn nonempty(value: String) -> Option<String> {
    (!value.is_empty()).then_some(value)
}

fn set(state: &Entity<InputState>, value: String, window: &mut Window, cx: &mut App) {
    let focused = window.focused(cx);
    state.update(cx, |state, cx| {
        state.set_value(value, window, cx);
        state.set_cursor_position(gpui_component::input::Position::new(0, 0), window, cx);
    });
    if let Some(focused) = focused {
        window.focus(&focused);
    } else {
        window.blur();
    }
}

fn field(label: &'static str, input: &Entity<InputState>, disabled: bool) -> Div {
    field_with_security(label, input, disabled, false)
}

fn secure_field(label: &'static str, input: &Entity<InputState>, disabled: bool) -> Div {
    field_with_security(label, input, disabled, true)
}

fn field_with_security(
    label: &'static str,
    input: &Entity<InputState>,
    disabled: bool,
    secure: bool,
) -> Div {
    div()
        .w_full()
        .min_w_0()
        .flex_shrink_0()
        .flex()
        .items_center()
        .gap_4()
        .text_sm()
        .child(div().w(px(196.)).flex_shrink_0().child(label))
        .child(
            div()
                .flex()
                .flex_1()
                .min_w(px(240.))
                .child(crate::accessibility::input_enabled(
                    Input::new(input)
                        .small()
                        .flex_1()
                        .min_w_0()
                        .disabled(disabled),
                    format!("setting-input-{:?}", input.entity_id()),
                    label,
                    input.clone(),
                    secure,
                    !disabled,
                )),
        )
}

fn card(title: &'static str, cx: &App) -> Div {
    div()
        .w_full()
        .min_w_0()
        .flex_shrink_0()
        .flex()
        .flex_col()
        .gap_3()
        .border_t_1()
        .border_color(cx.theme().border)
        .pt_4()
        .pb_1()
        .child(div().text_sm().font_semibold().child(title))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_switch_gives_the_pane_the_committed_revision() {
        check_live_switch(false);
    }

    #[test]
    fn live_switch_reloads_when_another_client_saves_first() {
        check_live_switch(true);
    }

    fn check_live_switch(conflict: bool) {
        use crate::workspace::Workspace;
        use gpui::{AppContext, EmptyView, TestAppContext};
        use std::{
            fs::OpenOptions,
            os::unix::fs::OpenOptionsExt,
            sync::{Arc, Mutex},
            time::Instant,
        };

        let settings = Arc::new(Mutex::new(json!({
            "revision": 1,
            "localModel":{"baseUrl":"http://127.0.0.1:11435/v1","model":"gemma3:4b"},
            "learning":true,
            "liveSearch":{"enabled":false,"target":"local","debounceMs":700,"minChars":3}
        })));
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let address = listener.local_addr().unwrap();
        let listener =
            runtime().block_on(async { tokio::net::TcpListener::from_std(listener).unwrap() });
        let server = runtime().spawn(settings_server(listener, settings.clone(), conflict));
        let root = tempfile::tempdir().unwrap();
        let discovery = OpenOptions::new()
            .create_new(true)
            .write(true)
            .mode(0o600)
            .open(root.path().join("macos-connection.json"))
            .unwrap();
        serde_json::to_writer(
            discovery,
            &json!({"token":"settings-test","address":format!("http://{address}")}),
        )
        .unwrap();

        let mut cx = TestAppContext::single();
        cx.update(gpui_component::init);
        let window = cx.add_window(|_, _| EmptyView);
        let workspace = window
            .update(&mut cx, |_, window, cx| {
                let workspace = cx.new(|cx| Workspace::new(window, cx));
                workspace.update(cx, |view, cx| {
                    let client = Client::discover_at(root.path().into(), None).unwrap();
                    view.client = Some(client.clone());
                    let settings = runtime().block_on(load_document(&client)).unwrap();
                    view.settings = settings.clone();
                    view.settings_pane.update(cx, |pane, cx| {
                        pane.set_client(Some((client, settings)), window, cx);
                        set(&pane.fields.debounce, "800".into(), window, cx);
                    });
                });
                workspace
            })
            .unwrap();
        let pane = cx.read(|cx| workspace.read(cx).settings_pane.clone());
        let wait = |cx: &mut TestAppContext| {
            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                cx.run_until_parked();
                if cx.read(|cx| !pane.read(cx).busy)
                    && settings.lock().unwrap()["revision"].as_u64().unwrap() >= 2
                {
                    break;
                }
                assert!(Instant::now() < deadline, "Settings operation timed out");
                std::thread::sleep(Duration::from_millis(2));
            }
        };
        window
            .update(&mut cx, |_, _, cx| {
                workspace.update(cx, |view, cx| view.set_live(true, cx));
            })
            .unwrap();
        wait(&mut cx);

        let document = settings.lock().unwrap().clone();
        assert_eq!(document["liveSearch"]["enabled"], !conflict);
        assert_eq!(
            document["liveSearch"]["debounceMs"],
            if conflict { 900 } else { 700 }
        );
        assert_eq!(document["revision"], 2);
        cx.read(|cx| {
            assert_eq!(pane.read(cx).saved, document);
            assert_eq!(workspace.read(cx).settings, document);
            assert_eq!(workspace.read(cx).live_enhanced(), !conflict);
        });
        window
            .update(&mut cx, |_, _, cx| {
                pane.update(cx, |pane, cx| pane.save(cx))
            })
            .unwrap();
        wait(&mut cx);
        let document = settings.lock().unwrap().clone();
        assert_eq!(document["revision"], 3);
        assert_eq!(
            document["liveSearch"]["debounceMs"],
            if conflict { 900 } else { 800 }
        );
        cx.read(|cx| {
            assert_eq!(pane.read(cx).saved, document);
            assert_eq!(workspace.read(cx).settings, document);
        });
        server.abort();
    }

    async fn settings_server(
        listener: tokio::net::TcpListener,
        settings: std::sync::Arc<std::sync::Mutex<Value>>,
        mut conflict: bool,
    ) {
        use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};

        while let Ok((stream, _)) = listener.accept().await {
            let mut stream = BufReader::new(stream);
            let mut line = String::new();
            stream.read_line(&mut line).await.unwrap();
            let put = line.starts_with("PUT /v1/settings ");
            let mut size = 0;
            loop {
                line.clear();
                stream.read_line(&mut line).await.unwrap();
                if line == "\r\n" || line.is_empty() {
                    break;
                }
                if let Some((name, value)) = line.split_once(':')
                    && name.eq_ignore_ascii_case("content-length")
                {
                    size = value.trim().parse().unwrap();
                }
            }
            let mut body = vec![0; size];
            stream.read_exact(&mut body).await.unwrap();
            let (status, body) = {
                let mut current = settings.lock().unwrap();
                let mut status = "200 OK";
                let mut response = current.clone();
                if put {
                    let mut draft: Value = serde_json::from_slice(&body).unwrap();
                    if std::mem::take(&mut conflict) {
                        current["revision"] = json!(2);
                        current["liveSearch"]["debounceMs"] = json!(900);
                    }
                    let revision = current["revision"].as_u64().unwrap();
                    if !draft["expectedRevision"].is_null() && draft["expectedRevision"] != revision
                    {
                        status = "409 Conflict";
                        response =
                            json!({"error":{"code":"conflict","message":"Settings changed"}});
                    } else {
                        draft.as_object_mut().unwrap().remove("expectedRevision");
                        draft["revision"] = json!(revision + 1);
                        *current = draft;
                        response = current.clone();
                    }
                }
                (status, response.to_string())
            };
            stream.get_mut().write_all(format!(
                "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len(),
            ).as_bytes()).await.unwrap();
        }
    }

    #[test]
    fn credential_status_timeout_preserves_unknown_and_completed_checks() {
        tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .unwrap()
            .block_on(async {
                let checks = ["present", "missing", "pending", "error"].into_iter().map(
                    |reference| async move {
                        match reference {
                            "present" => Some((reference.to_owned(), true)),
                            "missing" => Some((reference.to_owned(), false)),
                            "pending" => futures_util::future::pending().await,
                            _ => None,
                        }
                    },
                );
                let statuses = tokio::time::timeout(
                    Duration::from_secs(1),
                    bounded_credential_statuses(checks, Duration::from_millis(10)),
                )
                .await
                .expect("Keychain approval must not block loading settings");
                assert_eq!(
                    statuses,
                    BTreeMap::from([("present".to_owned(), true), ("missing".to_owned(), false)])
                );
            });
    }

    #[test]
    fn provider_presets_keep_protocols_and_credentials_separate() {
        let anthropic = ProviderPreset::Anthropic.connection();
        let router = ProviderPreset::OpenRouter.connection();
        assert_eq!(anthropic["provider"], "anthropic");
        assert_eq!(anthropic["model"], "claude-haiku-5-5");
        assert_eq!(anthropic["credentialRef"], "models:anthropic");
        assert_eq!(router["provider"], "openai");
        assert_eq!(router["model"], "anthropic/claude-haiku-5.5");
        assert_eq!(router["credentialRef"], "models:openrouter");
        assert!(ProviderPreset::Compatible.connection()["credentialRef"].is_null());
    }

    #[test]
    fn moving_a_saved_key_to_a_different_origin_requires_a_new_key() {
        for endpoint in [
            "https://openrouter.ai/api/v1",
            "https://api.anthropic.com.evil.test",
            "http://api.anthropic.com",
        ] {
            assert!(
                provider_connection(
                    &ProviderPreset::Anthropic.connection(),
                    ProviderPreset::Anthropic,
                    "claude-haiku-5-5".into(),
                    endpoint.into(),
                    false
                )
                .is_err()
            );
        }
        let custom = json!({"provider": "openai", "model": "original", "baseUrl": "https://old.example/v1", "credentialRef": "models:provider"});
        assert!(
            provider_connection(
                &custom,
                ProviderPreset::Compatible,
                "updated".into(),
                "https://new.example/v1".into(),
                false
            )
            .is_err()
        );
        let new = provider_connection(
            &custom,
            ProviderPreset::Compatible,
            "updated".into(),
            "https://new.example/v1".into(),
            true,
        )
        .unwrap();
        assert_ne!(new["credentialRef"], "models:provider");
        assert!(
            new["credentialRef"]
                .as_str()
                .unwrap()
                .starts_with("models:provider:")
        );
    }

    #[test]
    fn caching_an_edited_endpoint_cannot_rebind_its_old_key() {
        let original = json!({"provider": "openai", "model": "original", "baseUrl": "https://old.example/v1", "credentialRef": "models:provider"});
        let cached = provider_draft(&original, "updated".into(), "https://new.example/v1".into());
        assert!(cached["credentialRef"].is_null());
        let restored = provider_connection(
            &cached,
            ProviderPreset::Compatible,
            "updated".into(),
            "https://new.example/v1".into(),
            false,
        )
        .unwrap();
        assert!(restored["credentialRef"].is_null());
        let unchanged = provider_draft(
            &original,
            "updated".into(),
            "https://old.example/another-api".into(),
        );
        assert_eq!(unchanged["credentialRef"], "models:provider");
    }

    #[test]
    fn imported_keys_cannot_be_bound_to_an_untrusted_saved_endpoint() {
        let mut saved = ProviderPreset::OpenRouter.connection();
        saved["baseUrl"] = json!("https://proxy.example/v1");
        assert!(
            provider_connection(
                &saved,
                ProviderPreset::OpenRouter,
                "anthropic/claude-haiku-5.5".into(),
                "https://proxy.example/v1".into(),
                false
            )
            .is_err()
        );
        let updated = provider_connection(
            &saved,
            ProviderPreset::OpenRouter,
            "anthropic/claude-haiku-5.5".into(),
            "https://proxy.example/v1".into(),
            true,
        )
        .unwrap();
        assert_ne!(updated["credentialRef"], "models:openrouter");
        assert!(
            provider_connection(
                &saved,
                ProviderPreset::OpenRouter,
                "model".into(),
                "https://username:password@localhost/api/v1".into(),
                true
            )
            .is_err()
        );
    }

    #[test]
    fn a_new_provider_key_never_overwrites_the_active_reference() {
        let saved = json!({"provider": "openai", "model": "m", "baseUrl": "https://old.example/v1", "credentialRef": "models:provider"});
        let updated = provider_connection(
            &saved,
            ProviderPreset::Compatible,
            "m".into(),
            "https://old.example/v2".into(),
            true,
        )
        .unwrap();
        let reference = updated["credentialRef"].as_str().unwrap();
        assert_ne!(reference, "models:provider");
        let official = provider_connection(
            &ProviderPreset::Anthropic.connection(),
            ProviderPreset::Anthropic,
            "claude-haiku-5-5".into(),
            "https://api.anthropic.com".into(),
            true,
        )
        .unwrap();
        assert!(
            official["credentialRef"]
                .as_str()
                .unwrap()
                .starts_with("models:anthropic:")
        );
    }

    #[test]
    fn an_embedding_key_stays_bound_to_its_endpoint_origin() {
        let saved = json!({"provider": "voyage", "modelName": "voyage-4", "baseUrl": null, "credentialRef": "models:embedding"});
        let mut draft = saved.clone();
        draft["dim"] = json!(512);
        assert_eq!(
            embedding_connection(&saved, &draft, false).unwrap()["credentialRef"],
            "models:embedding"
        );
        for (provider, endpoint) in [
            ("openai", Value::Null),
            ("voyage", json!("https://proxy.example/v1")),
        ] {
            let mut moved = saved.clone();
            moved["provider"] = json!(provider);
            moved["baseUrl"] = endpoint;
            assert!(embedding_connection(&saved, &moved, false).is_err());
            let replaced = embedding_connection(&saved, &moved, true).unwrap();
            let reference = replaced["credentialRef"].as_str().unwrap();
            assert!(reference.starts_with("models:embedding:"));
            assert_ne!(
                reference,
                embedding_connection(&saved, &moved, true).unwrap()["credentialRef"]
            );
        }
        let unkeyed =
            json!({"provider": "openai", "modelName": "m", "baseUrl": "https://a.example/v1"});
        let mut moved = unkeyed.clone();
        moved["baseUrl"] = json!("https://b.example/v1");
        assert!(embedding_connection(&unkeyed, &moved, false).unwrap()["credentialRef"].is_null());
    }

    fn settled(attempts: Vec<(Method, Result<Value>)>) -> Settled {
        let mut attempts = attempts.into_iter();
        let outcome = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .unwrap()
            .block_on(settle(
                json!({"revision": 0}),
                0,
                |method, body| {
                    let (expected, response) = attempts.next().unwrap();
                    assert_eq!(method, expected);
                    if method == Method::PUT {
                        assert_eq!(body.unwrap()["expectedRevision"], 0);
                    } else {
                        assert!(body.is_none());
                    }
                    std::future::ready(response)
                },
                &[Duration::ZERO; 3],
            ));
        assert!(attempts.next().is_none());
        outcome
    }

    fn lost() -> Result<Value> {
        Err(anyhow::anyhow!("connection closed before the response"))
    }

    fn rejected(status: StatusCode) -> Result<Value> {
        Err(Rejected {
            status,
            message: "Save rejected".into(),
        }
        .into())
    }

    fn staged_keys() -> [KeyReplacement; 1] {
        [KeyReplacement {
            reference: "models:provider:new".into(),
            secret: "secret".into(),
        }]
    }

    #[test]
    fn a_lost_save_response_cannot_overwrite_an_intervening_save() {
        let mut current = json!({"revision": 0, "liveSearch": {"debounceMs": 700}});
        let mut put_revisions = Vec::new();
        let mut reads = 0;
        let outcome = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .unwrap()
            .block_on(settle(
                current.clone(),
                0,
                |method, body| {
                    if method == Method::GET {
                        reads += 1;
                        return std::future::ready(Ok(current.clone()));
                    }
                    assert_eq!(method, Method::PUT);
                    let mut draft = body.unwrap();
                    let expected = draft["expectedRevision"].as_u64();
                    put_revisions.push(expected);
                    let revision = current["revision"].as_u64().unwrap();
                    let result = match expected {
                        Some(expected) if expected != revision => rejected(StatusCode::CONFLICT),
                        _ => {
                            draft.as_object_mut().unwrap().remove("expectedRevision");
                            draft["revision"] = json!(revision + 1);
                            current = draft;
                            if put_revisions.len() == 1 {
                                current["revision"] = json!(revision + 2);
                                current["liveSearch"]["debounceMs"] = json!(900);
                                lost()
                            } else {
                                Ok(current.clone())
                            }
                        }
                    };
                    std::future::ready(result)
                },
                &[Duration::ZERO],
            ));
        assert_eq!(current["liveSearch"]["debounceMs"], 900);
        assert_eq!(current["revision"], 2);
        assert_eq!(put_revisions, [Some(0), Some(0)]);
        assert_eq!(reads, 1);
        let Settled::Reload {
            settings: Ok(settings),
            first_attempt_rejected: false,
            ..
        } = &outcome
        else {
            panic!("the lost response must stay unconfirmed while the app reloads");
        };
        assert_eq!(settings, &current);
        assert!(unused_references(&staged_keys(), &outcome).is_empty());
    }

    #[test]
    fn a_successful_retry_confirms_the_save_and_keeps_published_keys() {
        let keys = staged_keys();
        let committed =
            json!({"revision": 1, "providerModel": {"credentialRef": keys[0].reference}});
        let outcome = settled(vec![
            (Method::PUT, lost()),
            (Method::PUT, Ok(committed.clone())),
        ]);
        let Settled::Saved(confirmed) = &outcome else {
            panic!("a resent save must confirm the committed settings");
        };
        assert_eq!(confirmed, &committed);
        assert!(unused_references(&keys, &outcome).is_empty());
    }

    #[test]
    fn an_unconfirmed_save_with_no_current_settings_keeps_every_key() {
        let keys = staged_keys();
        let outcome = settled(vec![
            (Method::PUT, lost()),
            (Method::PUT, lost()),
            (Method::PUT, lost()),
            (Method::PUT, lost()),
            (Method::GET, lost()),
        ]);
        assert!(matches!(
            outcome,
            Settled::Reload {
                settings: Err(_),
                first_attempt_rejected: false,
                ..
            }
        ));
        assert!(unused_references(&keys, &outcome).is_empty());
        let outcome = settled(vec![
            (Method::PUT, lost()),
            (Method::PUT, rejected(StatusCode::BAD_REQUEST)),
            (Method::GET, Ok(json!({"revision": 1}))),
        ]);
        assert!(matches!(
            outcome,
            Settled::Reload {
                settings: Ok(_),
                first_attempt_rejected: false,
                ..
            }
        ));
        assert!(unused_references(&keys, &outcome).is_empty());
    }

    #[test]
    fn a_conflict_on_the_first_attempt_reloads_and_discards_only_staged_keys() {
        let keys = staged_keys();
        let current =
            json!({"revision": 1, "providerModel": {"credentialRef": "models:provider:current"}});
        let outcome = settled(vec![
            (Method::PUT, rejected(StatusCode::CONFLICT)),
            (Method::GET, Ok(current.clone())),
        ]);
        let Settled::Reload {
            settings: Ok(settings),
            first_attempt_rejected: true,
            ..
        } = &outcome
        else {
            panic!("the first rejected attempt must reload the current settings");
        };
        assert_eq!(settings, &current);
        assert_eq!(
            unused_references(&keys, &outcome),
            [keys[0].reference.as_str()]
        );

        let outcome = settled(vec![(Method::PUT, rejected(StatusCode::BAD_REQUEST))]);
        assert!(matches!(outcome, Settled::NotApplied(_)));
        assert_eq!(
            unused_references(&keys, &outcome),
            [keys[0].reference.as_str()]
        );
    }
}
