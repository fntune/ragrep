use anyhow::{Context as _, Result, ensure};
use gpui::{
    AnyElement, App, AppContext as _, Context, Div, Entity, FocusHandle, FontWeight,
    InteractiveElement as _, IntoElement as _, ParentElement as _, PathPromptOptions, ScrollHandle,
    SharedString, StatefulInteractiveElement as _, Styled as _, Window, div,
    prelude::FluentBuilder as _, px,
};
use gpui_component::{
    ActiveTheme as _, Icon, IconName, Selectable as _, Sizable as _, WindowExt as _,
    button::{Button, ButtonVariants as _},
    input::{Input, InputState},
};
use reqwest::Method;
use serde_json::{Map, Value, json};

use crate::client::{segment, text};
use crate::settings::{panel_button, panel_checkbox};

use super::{SourcesPane, error_label, heading, source_name};

impl SourcesPane {
    pub(super) fn render_editor(&self, editor: &SourceEditor, cx: &mut Context<Self>) -> Div {
        let existing = editor.existing.is_some();
        let busy = self.mutation.is_some();
        let unavailable = self.client.is_none();
        let muted = cx.theme().muted_foreground;
        let border = cx.theme().border;
        let source = form_group("Source", border)
            .child(input_row("Name", &editor.name, busy))
            .children(editor.issue_for(EditorField::Name, cx))
            .child(choice_row(
                "Source type",
                ChoiceField::SourceType,
                &editor.plugin,
                existing || busy,
                cx,
            ))
            .children(editor.issue_for(EditorField::SourceType, cx));
        let connection = form_group("Connection", border)
            .children(editor.fields.iter().enumerate().map(|(index, field)| {
                div().flex().flex_col().gap_1()
                    .child(render_config_field(index, field, busy, editor.choosing_folders, cx))
                    .children(editor.issue_for(EditorField::Config(index), cx))
            }).collect::<Vec<_>>())
            .when(editor.has_credentials(), |this| {
                this.when(editor.credential_names.iter().any(|name| name == "email"), |this| {
                    this.child(input_row("Account email (optional)", &editor.email, busy))
                })
                .child(secure_input_row("Access token or API key", &editor.secret, busy))
                .child(div().text_xs().text_color(muted).child(
                    "Credentials are stored in Keychain. Leave the token blank to keep existing credentials.",
                ))
            });
        let processing = form_group("Permissions", border)
            .child(panel_checkbox(
                "source-enabled",
                "Enable synchronization",
                !busy,
                editor.enabled,
                cx,
                |this, checked, cx| {
                    if let Some(editor) = &mut this.editor {
                        editor.enabled = checked;
                    }
                    cx.notify();
                },
            ))
            .child(panel_checkbox(
                "source-cloud-context",
                "Allow provider AI context",
                !busy,
                editor.cloud_context,
                cx,
                |this, checked, cx| {
                    if let Some(editor) = &mut this.editor {
                        editor.cloud_context = checked;
                    }
                    cx.notify();
                },
            ))
            .child(panel_checkbox(
                "source-spotlight",
                "Publish in Spotlight",
                !busy,
                editor.spotlight,
                cx,
                |this, checked, cx| {
                    if let Some(editor) = &mut this.editor {
                        editor.spotlight = checked;
                    }
                    cx.notify();
                },
            ));
        let advanced = div()
            .border_t_1()
            .border_color(border)
            .pt_3()
            .pb_1()
            .child(panel_button(
                "source-advanced",
                if editor.advanced {
                    "Hide advanced settings"
                } else {
                    "Advanced settings"
                },
                true,
                cx,
                |button| button.small().ghost(),
                |this, _, cx| {
                    if let Some(editor) = &mut this.editor {
                        editor.advanced = !editor.advanced;
                    }
                    cx.notify();
                },
            ));
        let advanced_fields = div()
            .flex()
            .flex_col()
            .gap_3()
            .child(input_row("Identifier", &editor.id, existing || busy))
            .children(editor.issue_for(EditorField::Identifier, cx))
            .child(choice_row(
                "Embeddings",
                ChoiceField::Profile,
                &editor.profile,
                busy,
                cx,
            ))
            .children(editor.issue_for(EditorField::Profile, cx))
            .child(input_row(
                "Refresh interval (minutes)",
                &editor.interval,
                busy,
            ))
            .children(editor.issue_for(EditorField::Interval, cx))
            .when(editor.has_credentials(), |this| {
                this.child(input_row("Credential reference", &editor.reference, busy))
            });
        let actions = div()
            .flex()
            .items_center()
            .justify_between()
            .gap_3()
            .flex_wrap()
            .child(div().when(existing, |this| {
                this.child(panel_button(
                    "remove-source",
                    if editor.confirm_remove {
                        "Confirm removal"
                    } else {
                        "Remove source"
                    },
                    !busy && !unavailable,
                    cx,
                    |button| button.danger().small(),
                    |this, _, cx| {
                        let Some(editor) = this.editor.as_mut() else {
                            return;
                        };
                        if editor.confirm_remove {
                            let id = editor.existing.clone().unwrap_or_default();
                            this.mutate(
                                Method::DELETE,
                                format!("/v1/sources/{}", segment(&id)),
                                None,
                                None,
                                cx,
                            );
                        } else {
                            editor.confirm_remove = true;
                            this.error = None;
                            cx.notify();
                        }
                    },
                ))
            }))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(panel_button(
                        "close-source-editor",
                        "Cancel",
                        !busy,
                        cx,
                        |button| button.small().ghost(),
                        |this, window, cx| this.close_editor(window, cx),
                    ))
                    .child(panel_button(
                        "save-source",
                        if busy { "Working…" } else { "Save source" },
                        !busy && !unavailable,
                        cx,
                        |button| button.small().primary(),
                        |this, window, cx| this.save(window, cx),
                    )),
            );
        div()
            .size_full()
            .min_h_0()
            .min_w_0()
            .flex()
            .flex_col()
            .child(div().flex_shrink_0().px_6().pt_4().pb_2().child(
                div().w_full().max_w(px(700.)).mx_auto().child(heading(
                    if existing {
                        "Edit source"
                    } else {
                        "Add source"
                    },
                    "Choose what Ragrep indexes and how it can be used.",
                    cx,
                )),
            ))
            .child(
                div()
                    .id("source-form")
                    .track_scroll(&editor.scroll)
                    .flex()
                    .flex_col()
                    .gap_4()
                    .flex_1()
                    .min_h_0()
                    .overflow_y_scroll()
                    .px_6()
                    .py_2()
                    .child(editor_section(source))
                    .when(
                        !editor.fields.is_empty() || editor.has_credentials(),
                        |this| this.child(editor_section(connection)),
                    )
                    .child(editor_section(processing))
                    .child(editor_section(advanced))
                    .when(editor.advanced, |this| {
                        this.child(editor_section(advanced_fields))
                    }),
            )
            .child(
                div()
                    .flex_shrink_0()
                    .border_t_1()
                    .border_color(border)
                    .bg(cx.theme().sidebar)
                    .px_6()
                    .py_3()
                    .child(
                        div()
                            .w_full()
                            .max_w(px(700.))
                            .mx_auto()
                            .flex()
                            .flex_col()
                            .gap_2()
                            .children(
                                self.error
                                    .as_ref()
                                    .map(|message| error_label("source-save-error", message, cx)),
                            )
                            .when(editor.confirm_remove, |this| {
                                this.child(error_label(
                                    "source-remove-confirmation",
                                    "Remove this source and its Ragrep index?",
                                    cx,
                                ))
                            })
                            .child(actions),
                    ),
            )
    }

    fn open_source_choices(
        &self,
        field: ChoiceField,
        label: SharedString,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let Some(editor) = self.editor.as_ref() else {
            return;
        };
        let Some(choices) = editor.choices(field) else {
            return;
        };
        if self.mutation.is_some()
            || (field == ChoiceField::SourceType && editor.existing.is_some())
        {
            return;
        }

        let draft = editor.name.entity_id();
        let source = cx.weak_entity();
        let options = choices.options.clone();
        let selected = choices.selected;
        window.focus(&choices.focus);
        window.open_dialog(cx, move |dialog, _, _| {
            dialog
                .title(crate::accessibility::text(
                    div().child(label.clone()),
                    "source-choice-title",
                    label.to_string(),
                ))
                .close_button(false)
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap_3()
                        .child(
                            div()
                                .id("source-choice-options")
                                .flex()
                                .flex_col()
                                .max_h(px(240.))
                                .overflow_y_scroll()
                                .children(options.iter().enumerate().map(|(index, option)| {
                                    let source = source.clone();
                                    choice_dialog_button(
                                        format!("source-choice-option-{index}"),
                                        option.title.clone(),
                                        selected == Some(index),
                                        move |window, cx| {
                                            let _ = source.update(cx, |this, cx| {
                                                if this.editor.as_ref().is_some_and(|editor| {
                                                    editor.name.entity_id() == draft
                                                }) {
                                                    this.select_source_choice(
                                                        field, index, window, cx,
                                                    );
                                                }
                                            });
                                            window.close_dialog(cx);
                                        },
                                    )
                                })),
                        )
                        .child(div().flex().justify_end().child(choice_dialog_button(
                            "source-choice-cancel",
                            "Cancel",
                            false,
                            |window, cx| window.close_dialog(cx),
                        ))),
                )
        });
    }

    fn select_source_choice(
        &mut self,
        field: ChoiceField,
        index: usize,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let Some(editor) = self.editor.as_ref() else {
            return;
        };
        let Some(choices) = editor.choices(field) else {
            return;
        };
        if choices.selected == Some(index) || self.mutation.is_some() {
            return;
        }
        let Some(option) = choices.options.get(index) else {
            return;
        };
        let plugin = (field == ChoiceField::SourceType).then(|| {
            let plugins = self.plugins();
            let fields = config_fields(&option.value, plugins, &Map::new(), window, cx);
            let credentials = credential_names(&option.value, plugins);
            (fields, credentials)
        });
        let Some(editor) = self.editor.as_mut() else {
            return;
        };
        if let Some(choices) = editor.choices_mut(field) {
            choices.selected = Some(index);
        }
        if let Some((fields, credentials)) = plugin {
            editor.config.clear();
            editor.fields = fields;
            editor.credential_names = credentials;
            for input in [&editor.reference, &editor.email, &editor.secret] {
                input.update(cx, |state, cx| state.set_value("", window, cx));
            }
        }
        editor.issue = None;
        cx.notify();
    }

    fn choose_source_folders(&mut self, index: usize, cx: &mut Context<Self>) {
        let Some(editor) = &mut self.editor else {
            return;
        };
        if editor.choosing_folders {
            return;
        }
        let draft = editor.name.entity_id();
        editor.choosing_folders = true;
        let picker = cx.prompt_for_paths(PathPromptOptions {
            files: false,
            directories: true,
            multiple: true,
            prompt: Some("Choose folders to index".into()),
        });
        cx.notify();
        cx.spawn(async move |this, cx| {
            let picked = picker
                .await
                .context("The folder picker closed unexpectedly")
                .and_then(|result| result);
            let _ = this.update(cx, |this, cx| {
                let Some(editor) = &mut this.editor else {
                    return;
                };
                if editor.name.entity_id() != draft {
                    return;
                }
                editor.choosing_folders = false;
                if let Some(ConfigField {
                    control: FieldControl::Folders(folders),
                    ..
                }) = editor.fields.get_mut(index)
                {
                    match picked {
                        Ok(Some(paths)) => {
                            let paths = paths
                                .into_iter()
                                .map(|path| {
                                    path.into_os_string().into_string().map_err(|_| {
                                        anyhow::anyhow!("Choose folders with UTF-8 paths.")
                                    })
                                })
                                .collect::<Result<Vec<_>>>();
                            match paths {
                                Ok(paths) => {
                                    for path in paths {
                                        if !folders.contains(&path) {
                                            folders.push(path);
                                        }
                                    }
                                    editor.issue = None;
                                }
                                Err(error) => this.error = Some(error.to_string()),
                            }
                        }
                        Ok(None) => {}
                        Err(error) => this.error = Some(error.to_string()),
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }
}

fn editor_section(content: Div) -> Div {
    div()
        .w_full()
        .max_w(px(700.))
        .mx_auto()
        .flex_shrink_0()
        .child(content)
}

#[derive(Clone)]
struct Choice {
    value: String,
    title: SharedString,
}

struct Choices {
    options: Vec<Choice>,
    selected: Option<usize>,
    focus: FocusHandle,
}

impl Choices {
    fn new(options: Vec<Choice>, value: &str, cx: &App) -> Self {
        Self {
            selected: options.iter().position(|option| option.value == value),
            options,
            focus: cx.focus_handle().tab_stop(true),
        }
    }

    fn selected_option(&self) -> Option<&Choice> {
        self.selected.and_then(|index| self.options.get(index))
    }

    fn selected_value(&self) -> Option<&str> {
        self.selected_option().map(|option| option.value.as_str())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ChoiceField {
    SourceType,
    Profile,
    Config(usize),
}

impl ChoiceField {
    fn id(self) -> String {
        match self {
            Self::SourceType => "source-type".into(),
            Self::Profile => "source-embedding-profile".into(),
            Self::Config(index) => format!("source-config-choice-{index}"),
        }
    }
}

pub(super) struct SourceEditor {
    existing: Option<String>,
    name: Entity<InputState>,
    id: Entity<InputState>,
    plugin: Choices,
    profile: Choices,
    interval: Entity<InputState>,
    reference: Entity<InputState>,
    email: Entity<InputState>,
    secret: Entity<InputState>,
    enabled: bool,
    spotlight: bool,
    cloud_context: bool,
    config: Map<String, Value>,
    fields: Vec<ConfigField>,
    credential_names: Vec<String>,
    scroll: ScrollHandle,
    issue: Option<ValidationIssue>,
    advanced: bool,
    choosing_folders: bool,
    confirm_remove: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum EditorField {
    Name,
    SourceType,
    Identifier,
    Profile,
    Interval,
    Config(usize),
}

pub(super) struct ValidationIssue {
    field: EditorField,
    message: String,
}

impl ValidationIssue {
    fn new(field: EditorField, message: impl Into<String>) -> Self {
        Self {
            field,
            message: message.into(),
        }
    }
}

impl SourceEditor {
    pub(super) fn new(
        existing: Option<&Value>,
        plugins: &[Value],
        window: &mut Window,
        cx: &mut Context<SourcesPane>,
    ) -> Self {
        let source = existing.unwrap_or(&Value::Null);
        let mut choices = plugins
            .iter()
            .filter(|plugin| plugin["supported"].as_bool() != Some(false))
            .map(|plugin| choice(text(&plugin["id"]), source_name(plugin)))
            .collect::<Vec<_>>();
        let plugin_id = if existing.is_some() {
            let id = text(&source["pluginId"]);
            if !choices.iter().any(|choice| choice.value == id) {
                choices.push(choice(id, id));
            }
            id.to_owned()
        } else if choices.iter().any(|choice| choice.value == "local-folders") {
            "local-folders".to_owned()
        } else {
            choices
                .first()
                .map(|choice| choice.value.clone())
                .unwrap_or_default()
        };
        let plugin = Choices::new(choices, &plugin_id, cx);
        let profile = Choices::new(
            vec![choice("local", "Local"), choice("cloud", "Cloud")],
            source["profile"].as_str().unwrap_or("local"),
            cx,
        );
        let config = source["config"].as_object().cloned().unwrap_or_default();
        let fields = config_fields(&plugin_id, plugins, &config, window, cx);
        let existing = existing.map(|source| text(&source["id"]).to_owned());
        let id = existing
            .clone()
            .unwrap_or_else(|| format!("source-{}", uuid::Uuid::new_v4().simple()));
        Self {
            existing,
            id: new_input(id, "source-identifier", false, false, window, cx),
            name: new_input(
                text(&source["name"]).to_owned(),
                "Source name",
                false,
                false,
                window,
                cx,
            ),
            plugin,
            profile,
            interval: new_input(
                (source["syncIntervalMs"].as_u64().unwrap_or(900_000) as f64 / 60_000.).to_string(),
                "15",
                false,
                false,
                window,
                cx,
            ),
            reference: new_input(
                text(&source["credentialRef"]).to_owned(),
                "Optional",
                false,
                false,
                window,
                cx,
            ),
            email: new_input("", "Optional", false, false, window, cx),
            secret: new_input("", "Optional", false, true, window, cx),
            enabled: source["enabled"].as_bool().unwrap_or(true),
            spotlight: source["policy"]["spotlight"].as_bool().unwrap_or(false),
            cloud_context: source["policy"]["cloudContext"].as_bool().unwrap_or(false),
            config,
            fields,
            credential_names: credential_names(&plugin_id, plugins),
            scroll: ScrollHandle::new(),
            issue: None,
            advanced: false,
            choosing_folders: false,
            confirm_remove: false,
        }
    }

    pub(super) fn focus(&self, window: &mut Window, cx: &mut Context<SourcesPane>) {
        self.name.update(cx, |input, cx| input.focus(window, cx));
    }

    fn choices(&self, field: ChoiceField) -> Option<&Choices> {
        match field {
            ChoiceField::SourceType => Some(&self.plugin),
            ChoiceField::Profile => Some(&self.profile),
            ChoiceField::Config(index) => match &self.fields.get(index)?.control {
                FieldControl::Choice(choices) => Some(choices),
                _ => None,
            },
        }
    }

    fn choices_mut(&mut self, field: ChoiceField) -> Option<&mut Choices> {
        match field {
            ChoiceField::SourceType => Some(&mut self.plugin),
            ChoiceField::Profile => Some(&mut self.profile),
            ChoiceField::Config(index) => match &mut self.fields.get_mut(index)?.control {
                FieldControl::Choice(choices) => Some(choices),
                _ => None,
            },
        }
    }

    fn has_credentials(&self) -> bool {
        !self.credential_names.is_empty()
    }

    fn issue_for(&self, field: EditorField, cx: &App) -> Option<AnyElement> {
        self.issue
            .as_ref()
            .filter(|issue| issue.field == field)
            .map(|issue| error_label("source-field-error", &issue.message, cx))
    }

    pub(super) fn reveal_issue(
        &mut self,
        issue: ValidationIssue,
        window: &mut Window,
        cx: &mut Context<SourcesPane>,
    ) {
        let field = issue.field;
        self.issue = Some(issue);
        let item = match field {
            EditorField::Name | EditorField::SourceType => 0,
            EditorField::Config(_) => 1,
            _ => {
                self.advanced = true;
                let connection = !self.fields.is_empty() || self.has_credentials();
                3 + usize::from(connection)
            }
        };
        self.scroll.scroll_to_top_of_item(item);
        match field {
            EditorField::Name => self.focus(window, cx),
            EditorField::Identifier => self.id.update(cx, |input, cx| input.focus(window, cx)),
            EditorField::Interval => self
                .interval
                .update(cx, |input, cx| input.focus(window, cx)),
            EditorField::SourceType => window.focus(&self.plugin.focus),
            EditorField::Profile => window.focus(&self.profile.focus),
            EditorField::Config(index) => match &self.fields[index].control {
                FieldControl::Text(input, _) => {
                    input.update(cx, |input, cx| input.focus(window, cx))
                }
                FieldControl::Choice(choices) => window.focus(&choices.focus),
                _ => {}
            },
        }
    }

    pub(super) fn payload(
        &self,
        cx: &App,
    ) -> std::result::Result<(String, Value, Option<Value>), ValidationIssue> {
        let name = self.name.read(cx).value();
        let name = name.trim();
        if name.is_empty() {
            return Err(ValidationIssue::new(
                EditorField::Name,
                "Enter a source name.",
            ));
        }
        let id = self
            .existing
            .clone()
            .unwrap_or_else(|| self.id.read(cx).value().trim().to_owned());
        let mut bytes = id.bytes();
        let valid_id = id.len() <= 128
            && bytes
                .next()
                .is_some_and(|byte| byte.is_ascii_alphanumeric())
            && bytes.all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.'));
        if !valid_id {
            return Err(ValidationIssue::new(
                EditorField::Identifier,
                "Use up to 128 letters, digits, dashes, underscores, or dots, starting with a letter or digit.",
            ));
        }
        let plugin = self.plugin.selected_value().ok_or_else(|| {
            ValidationIssue::new(EditorField::SourceType, "Select a source type.")
        })?;
        let profile = self.profile.selected_value().ok_or_else(|| {
            ValidationIssue::new(EditorField::Profile, "Select an embedding profile.")
        })?;
        let minutes = self
            .interval
            .read(cx)
            .value()
            .trim()
            .parse::<f64>()
            .map_err(|_| {
                ValidationIssue::new(
                    EditorField::Interval,
                    "Enter a refresh interval in minutes.",
                )
            })?;
        let interval_ms = (minutes * 60_000.).round();
        if !(1_000. ..=604_800_000.).contains(&interval_ms) {
            return Err(ValidationIssue::new(
                EditorField::Interval,
                "Enter a refresh interval between one second and seven days.",
            ));
        }
        let mut config = self.config.clone();
        for (index, field) in self.fields.iter().enumerate() {
            let value = field.control.raw_value(cx);
            if value == field.initial_value && (!field.required || config.contains_key(&field.key))
            {
                continue;
            }
            match field.value(value).map_err(|error| {
                ValidationIssue::new(EditorField::Config(index), error.to_string())
            })? {
                Some(value) => {
                    config.insert(field.key.clone(), value);
                }
                None => {
                    config.remove(&field.key);
                }
            }
        }
        let mut reference = self.reference.read(cx).value().trim().to_owned();
        let token = self.secret.read(cx).value();
        let credential = if token.is_empty() || !self.has_credentials() {
            None
        } else {
            if reference.is_empty() {
                reference = format!("source:{id}");
            }
            let email = self.email.read(cx).value();
            let mut credentials = json!({"token":token.as_ref(),"apiKey":token.as_ref(),"accessToken":token.as_ref(),"apiToken":token.as_ref()});
            if self.credential_names.iter().any(|name| name == "email") && !email.trim().is_empty()
            {
                credentials["email"] = json!(email.trim());
            }
            Some(json!({"reference":reference,"credentials":credentials}))
        };
        let body = json!({
            "name":name,"pluginId":plugin,"profile":profile,"enabled":self.enabled,
            "config":config,"credentialRef":(!reference.is_empty()).then_some(reference),
            "syncIntervalMs":interval_ms as u64,
            "policy":{"cloudContext":self.cloud_context,"spotlight":self.spotlight}
        });
        Ok((id, body, credential))
    }
}

fn credential_names(plugin_id: &str, plugins: &[Value]) -> Vec<String> {
    plugins
        .iter()
        .find(|plugin| plugin["id"] == plugin_id)
        .and_then(|plugin| plugin["credentialNames"].as_array())
        .map(|names| {
            names
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_else(|| match plugin_id {
            "local-folders" | "chrome-bookmarks" | "claude-code" | "records" => Vec::new(),
            _ => vec!["accessToken".into(), "email".into()],
        })
}

enum FieldControl {
    Checkbox(bool),
    Choice(Choices),
    Text(Entity<InputState>, TextFormat),
    Folders(Vec<String>),
}

impl FieldControl {
    fn raw_value(&self, cx: &App) -> Value {
        match self {
            Self::Checkbox(checked) => json!(checked),
            Self::Choice(choices) => json!(choices.selected_value()),
            Self::Text(input, _) => json!(input.read(cx).value().as_ref()),
            Self::Folders(folders) => json!(folders),
        }
    }
}

#[derive(Clone, Copy)]
enum TextFormat {
    String,
    Lines,
    Integer,
    Number,
    Json,
}

struct ConfigField {
    key: String,
    label: String,
    description: String,
    required: bool,
    initial_value: Value,
    control: FieldControl,
}

impl ConfigField {
    fn value(&self, raw_value: Value) -> Result<Option<Value>> {
        let value = match &self.control {
            FieldControl::Checkbox(_) | FieldControl::Choice(_) => {
                (!raw_value.is_null()).then_some(raw_value)
            }
            FieldControl::Folders(folders) => (!folders.is_empty()).then_some(raw_value),
            FieldControl::Text(_, format) => {
                let content = raw_value.as_str().unwrap_or("").trim();
                if content.is_empty() {
                    None
                } else {
                    let parsed = match format {
                        TextFormat::String => raw_value,
                        TextFormat::Lines => json!(
                            content
                                .lines()
                                .map(str::trim)
                                .filter(|line| !line.is_empty())
                                .collect::<Vec<_>>()
                        ),
                        TextFormat::Integer | TextFormat::Number | TextFormat::Json => {
                            let parsed: Value =
                                serde_json::from_str(content).with_context(|| {
                                    format!("Enter a valid value for {}.", self.label)
                                })?;
                            let valid = match format {
                                TextFormat::Integer => parsed.is_i64() || parsed.is_u64(),
                                TextFormat::Number => parsed.is_number(),
                                _ => true,
                            };
                            ensure!(valid, "Enter a valid number for {}.", self.label);
                            parsed
                        }
                    };
                    Some(parsed)
                }
            }
        };
        ensure!(
            value.is_some() || !self.required,
            "Enter a value for {}.",
            self.label
        );
        Ok(value)
    }
}

fn config_fields(
    plugin_id: &str,
    plugins: &[Value],
    config: &Map<String, Value>,
    window: &mut Window,
    cx: &mut Context<SourcesPane>,
) -> Vec<ConfigField> {
    let Some(plugin) = plugins.iter().find(|plugin| plugin["id"] == plugin_id) else {
        return Vec::new();
    };
    let schema = &plugin["configSchema"];
    let Some(properties) = schema["properties"].as_object() else {
        return Vec::new();
    };
    properties
        .iter()
        .map(|(key, property)| {
            let label = property["title"].as_str().unwrap_or(key);
            let initial = config
                .get(key)
                .or_else(|| property.get("default"))
                .unwrap_or(&Value::Null);
            let control = match text(&property["type"]) {
                "array" if plugin_id == "local-folders" && key == "paths" => FieldControl::Folders(
                    initial
                        .as_array()
                        .into_iter()
                        .flatten()
                        .filter_map(Value::as_str)
                        .map(str::to_owned)
                        .collect(),
                ),
                "boolean" => FieldControl::Checkbox(initial.as_bool().unwrap_or(false)),
                "string" if property["enum"].is_array() => {
                    let options = property["enum"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .filter_map(Value::as_str)
                        .map(|name| choice(name, name))
                        .collect();
                    FieldControl::Choice(Choices::new(
                        options,
                        initial.as_str().unwrap_or_default(),
                        cx,
                    ))
                }
                kind => {
                    let format = match kind {
                        "array" if property["items"]["type"] == "string" => TextFormat::Lines,
                        "integer" => TextFormat::Integer,
                        "number" => TextFormat::Number,
                        "string" => TextFormat::String,
                        _ => TextFormat::Json,
                    };
                    let (initial, placeholder, multiline) = match format {
                        TextFormat::String => {
                            (initial.as_str().unwrap_or("").to_owned(), "", false)
                        }
                        TextFormat::Lines => (
                            initial
                                .as_array()
                                .into_iter()
                                .flatten()
                                .filter_map(Value::as_str)
                                .collect::<Vec<_>>()
                                .join("\n"),
                            "One value per line",
                            true,
                        ),
                        TextFormat::Json | TextFormat::Integer | TextFormat::Number => {
                            let value = if initial.is_null() {
                                String::new()
                            } else {
                                initial.to_string()
                            };
                            if matches!(format, TextFormat::Json) {
                                (value, "JSON", true)
                            } else {
                                (value, "", false)
                            }
                        }
                    };
                    FieldControl::Text(
                        new_input(initial, placeholder, multiline, false, window, cx),
                        format,
                    )
                }
            };
            ConfigField {
                key: key.clone(),
                label: label.to_owned(),
                description: text(&property["description"]).to_owned(),
                required: schema["required"]
                    .as_array()
                    .is_some_and(|fields| fields.iter().any(|field| field == key)),
                initial_value: control.raw_value(cx),
                control,
            }
        })
        .collect()
}

fn render_config_field(
    index: usize,
    field: &ConfigField,
    busy: bool,
    choosing_folders: bool,
    cx: &mut Context<SourcesPane>,
) -> AnyElement {
    let label = if field.required {
        format!("{} *", field.label)
    } else {
        field.label.clone()
    };
    let element = match &field.control {
        FieldControl::Text(input, _) => input_row(label, input, busy).into_any_element(),
        FieldControl::Choice(choices) => {
            choice_row(label, ChoiceField::Config(index), choices, busy, cx).into_any_element()
        }
        FieldControl::Checkbox(checked) => panel_checkbox(
            format!("source-config-toggle-{index}"),
            label,
            !busy,
            *checked,
            cx,
            move |this, checked, cx| {
                if let Some(editor) = &mut this.editor
                    && let Some(ConfigField {
                        control: FieldControl::Checkbox(value),
                        ..
                    }) = editor.fields.get_mut(index)
                {
                    *value = checked;
                    cx.notify();
                }
            },
        ),
        FieldControl::Folders(folders) => field_row(
            label,
            div()
                .flex()
                .flex_col()
                .gap_2()
                .children(folders.iter().enumerate().map(|(folder_index, folder)| {
                    div()
                        .flex()
                        .items_center()
                        .gap_2()
                        .child(div().flex_1().min_w_0().text_sm().child(folder.clone()))
                        .child(panel_button(
                            format!("remove-source-folder-{folder_index}"),
                            format!("Remove {folder}"),
                            !busy,
                            cx,
                            |button| button.label("Remove").small().ghost(),
                            move |this, _, cx| {
                                if let Some(editor) = &mut this.editor
                                    && let Some(ConfigField {
                                        control: FieldControl::Folders(folders),
                                        ..
                                    }) = editor.fields.get_mut(index)
                                    && folder_index < folders.len()
                                {
                                    folders.remove(folder_index);
                                    editor.issue = None;
                                    cx.notify();
                                }
                            },
                        ))
                }))
                .child(div().child(panel_button(
                    "choose-source-folders",
                    "Choose folders…",
                    !busy && !choosing_folders,
                    cx,
                    |button| button.small().outline(),
                    move |this, _, cx| this.choose_source_folders(index, cx),
                ))),
        )
        .into_any_element(),
    };
    div()
        .flex()
        .flex_col()
        .gap_1()
        .child(element)
        .when(!field.description.is_empty(), |this| {
            this.child(
                div()
                    .text_xs()
                    .text_color(cx.theme().muted_foreground)
                    .child(field.description.clone()),
            )
        })
        .into_any_element()
}

fn choice(value: &str, title: &str) -> Choice {
    Choice {
        value: value.to_owned(),
        title: title.to_owned().into(),
    }
}

fn new_input(
    value: impl Into<SharedString>,
    placeholder: &'static str,
    multiline: bool,
    masked: bool,
    window: &mut Window,
    cx: &mut Context<SourcesPane>,
) -> Entity<InputState> {
    cx.new(|cx| {
        let input = InputState::new(window, cx)
            .placeholder(placeholder)
            .masked(masked)
            .default_value(value);
        if multiline {
            input.multi_line(true).rows(3)
        } else {
            input
        }
    })
}

fn input_row(label: impl Into<SharedString>, input: &Entity<InputState>, disabled: bool) -> Div {
    input_row_with_security(label, input, disabled, false)
}

fn secure_input_row(
    label: impl Into<SharedString>,
    input: &Entity<InputState>,
    disabled: bool,
) -> Div {
    input_row_with_security(label, input, disabled, true)
}

fn input_row_with_security(
    label: impl Into<SharedString>,
    input: &Entity<InputState>,
    disabled: bool,
    secure: bool,
) -> Div {
    let label = label.into();
    let field = Input::new(input).small().disabled(disabled).w_full();
    field_row(
        label.clone(),
        crate::accessibility::input_enabled(
            field,
            format!("source-input-{:?}", input.entity_id()),
            label.to_string(),
            input.clone(),
            secure,
            !disabled,
        ),
    )
}

fn choice_row(
    label: impl Into<SharedString>,
    field: ChoiceField,
    choices: &Choices,
    disabled: bool,
    cx: &Context<SourcesPane>,
) -> Div {
    let label = label.into();
    let id = field.id();
    let selection = choices
        .selected_option()
        .map_or_else(|| "Choose…".into(), |option| option.title.clone());
    let enabled = !disabled && !choices.options.is_empty();
    let border = cx.theme().input;
    let ring = cx.theme().ring;
    let hover = cx.theme().accent;
    let muted = cx.theme().muted_foreground;
    let source = cx.weak_entity();
    let dialog_label = label.clone();
    let action = move |window: &mut Window, cx: &mut App| {
        let _ = source.update(cx, |this, cx| {
            this.open_source_choices(field, dialog_label.clone(), window, cx);
        });
    };
    let click = action.clone();
    let trigger = div()
        .id(SharedString::from(id.clone()))
        .flex()
        .items_center()
        .justify_between()
        .gap_2()
        .w_full()
        .h_6()
        .px_2()
        .rounded_md()
        .border_1()
        .border_color(border)
        .text_sm()
        .child(selection.clone())
        .child(Icon::new(IconName::ChevronDown).small())
        .when(enabled, |this| {
            this.track_focus(&choices.focus)
                .focus(move |style| style.border_color(ring))
                .hover(move |style| style.bg(hover))
                .on_click(move |_, window, cx| click(window, cx))
        })
        .when(!enabled, |this| this.text_color(muted));
    let announcement = if choices.selected.is_some() {
        format!("{label}, {selection}")
    } else {
        format!("{label}, no selection")
    };
    field_row(
        label,
        crate::accessibility::button(trigger, id, announcement, enabled, action),
    )
}

fn choice_dialog_button(
    id: impl Into<SharedString>,
    label: impl Into<SharedString>,
    selected: bool,
    action: impl Fn(&mut Window, &mut App) + Clone + 'static,
) -> AnyElement {
    let id = id.into();
    let label = label.into();
    let click = action.clone();
    let button = Button::new(id.clone())
        .small()
        .ghost()
        .selected(selected)
        .when(selected, |button| button.icon(IconName::Check))
        .label(label.clone())
        .on_click(move |_, window, cx| click(window, cx));
    let announcement = if selected {
        format!("{label}, selected")
    } else {
        label.to_string()
    };
    crate::accessibility::button(button, id.to_string(), announcement, true, action)
        .into_any_element()
}

fn field_row(label: impl Into<SharedString>, field: impl gpui::IntoElement) -> Div {
    div()
        .w_full()
        .flex()
        .items_start()
        .gap_4()
        .child(
            div()
                .w(px(180.))
                .flex_shrink_0()
                .pt_1()
                .text_sm()
                .child(label.into()),
        )
        .child(div().flex_1().min_w_0().child(field))
}

fn form_group(label: &'static str, border: gpui::Hsla) -> Div {
    div()
        .w_full()
        .flex()
        .flex_col()
        .gap_3()
        .border_t_1()
        .border_color(border)
        .pt_4()
        .pb_1()
        .child(div().text_sm().font_weight(FontWeight::MEDIUM).child(label))
}
