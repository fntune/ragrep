mod editor;

use std::time::Duration;

use gpui::{
    AnyElement, AnyWindowHandle, App, AppContext as _, Context, Div, EventEmitter, FocusHandle,
    FontWeight, InteractiveElement as _, IntoElement as _, ParentElement as _, Render,
    StatefulInteractiveElement as _, Styled as _, Task, Window, div, prelude::FluentBuilder as _,
    px,
};
use gpui_component::{
    ActiveTheme as _, Icon, IconName, Sizable as _, button::ButtonVariants as _, progress::Progress,
};
use reqwest::Method;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::accessibility;
use crate::client::{Client, list, runtime, segment, text};
use crate::settings::panel_button;

use editor::SourceEditor;

pub struct SourcesChanged;

#[derive(Clone, PartialEq, Eq, Deserialize)]
pub struct SourceSummary {
    pub id: String,
    pub name: String,
    pub enabled: bool,
    pub policy: Value,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct SourceSummaries {
    sources: Vec<SourceSummary>,
    catalog_revision: Option<u64>,
}

pub struct SourcesPane {
    client: Option<Client>,
    active: bool,
    summaries: Vec<SourceSummary>,
    catalog_revision: Option<u64>,
    summary_refresh: Option<Task<()>>,
    summary_poll: Option<Task<()>>,
    catalog: Value,
    editor: Option<SourceEditor>,
    editor_trigger: Option<FocusHandle>,
    window: AnyWindowHandle,
    error: Option<String>,
    refresh_error: Option<String>,
    refresh: Option<Task<()>>,
    manual_refresh: bool,
    poll: Option<Task<()>>,
    mutation: Option<Task<()>>,
}

impl EventEmitter<SourcesChanged> for SourcesPane {}

impl SourcesPane {
    pub fn new(window: &mut Window, _: &mut Context<Self>) -> Self {
        Self {
            client: None,
            active: false,
            summaries: Vec::new(),
            catalog_revision: None,
            summary_refresh: None,
            summary_poll: None,
            catalog: Value::Null,
            editor: None,
            editor_trigger: None,
            window: window.window_handle(),
            error: None,
            refresh_error: None,
            refresh: None,
            manual_refresh: false,
            poll: None,
            mutation: None,
        }
    }

    pub fn set_client(&mut self, client: Option<Client>, cx: &mut Context<Self>) {
        self.client = client;
        self.summary_refresh = None;
        self.summary_poll = None;
        let had_revision = self.catalog_revision.take().is_some();
        if had_revision || !self.summaries.is_empty() {
            self.summaries.clear();
            cx.emit(SourcesChanged);
        }
        self.catalog = Value::Null;
        self.refresh = None;
        self.manual_refresh = false;
        self.mutation = None;
        self.error = None;
        self.refresh_error = None;
        if self.client.is_some() {
            self.refresh_summary(cx);
            self.summary_poll = Some(cx.spawn(async move |this, cx| {
                loop {
                    cx.background_executor().timer(Duration::from_secs(5)).await;
                    if this
                        .update(cx, |this, cx| this.refresh_summary(cx))
                        .is_err()
                    {
                        break;
                    }
                }
            }));
        }
        if self.active {
            self.refresh(cx);
        }
        cx.notify();
    }

    pub fn set_active(&mut self, active: bool, cx: &mut Context<Self>) {
        self.active = active;
        if !active {
            self.poll = None;
            self.refresh = None;
            self.manual_refresh = false;
        } else if self.poll.is_none() {
            self.refresh(cx);
            self.poll = Some(cx.spawn(async move |this, cx| {
                loop {
                    let Ok(delay) = this.update(cx, |this, _| {
                        if this
                            .sources()
                            .iter()
                            .any(|source| source_syncing(text(&source["state"])))
                        {
                            Duration::from_secs(3)
                        } else {
                            Duration::from_secs(15)
                        }
                    }) else {
                        break;
                    };
                    cx.background_executor().timer(delay).await;
                    if this.update(cx, |this, cx| this.refresh(cx)).is_err() {
                        break;
                    }
                }
            }));
        }
    }

    pub fn scope(&self) -> &[SourceSummary] {
        &self.summaries
    }

    pub fn catalog_revision(&self) -> Option<u64> {
        self.catalog_revision
    }

    pub fn refresh_summary(&mut self, cx: &mut Context<Self>) {
        let Some(client) = self.client.clone() else {
            return;
        };
        if self.summary_refresh.is_some() {
            return;
        }
        let request = runtime().spawn(async move {
            let value = client
                .call(Method::GET, "/v1/source-summaries", None)
                .await?;
            Ok::<_, anyhow::Error>(serde_json::from_value::<SourceSummaries>(value)?)
        });
        self.summary_refresh = Some(cx.spawn(async move |this, cx| {
            let response = request.await;
            let _ = this.update(cx, |this, cx| {
                this.summary_refresh = None;
                if let Ok(Ok(summary)) = response
                    && (this.summaries != summary.sources
                        || this.catalog_revision != summary.catalog_revision)
                {
                    this.summaries = summary.sources;
                    this.catalog_revision = summary.catalog_revision;
                    cx.emit(SourcesChanged);
                }
            });
        }));
    }

    fn sources(&self) -> &[Value] {
        list(&self.catalog["sources"])
    }

    fn plugins(&self) -> &[Value] {
        list(&self.catalog["plugins"])
    }

    pub fn refresh(&mut self, cx: &mut Context<Self>) {
        let Some(client) = self.client.clone() else {
            return;
        };
        if !self.active
            || self.editor.is_some()
            || self.refresh.is_some()
            || self.mutation.is_some()
        {
            return;
        }
        let request =
            runtime().spawn(async move { client.call(Method::GET, "/v1/sources", None).await });
        self.refresh = Some(cx.spawn(async move |this, cx| {
            let response = request.await.map_err(anyhow::Error::from).flatten();
            let _ = this.update(cx, |this, cx| {
                this.refresh = None;
                let visible_change = match response {
                    Ok(value) => {
                        let changed = this.refresh_error.is_some()
                            || source_list_changed(&this.catalog, &value);
                        this.refresh_error = None;
                        if this.catalog != value {
                            this.catalog = value;
                        }
                        changed
                    }
                    Err(error) => {
                        let message = error.to_string();
                        let changed = this.refresh_error.as_ref() != Some(&message);
                        this.refresh_error = Some(message);
                        changed
                    }
                };
                let manual = std::mem::take(&mut this.manual_refresh);
                if this.active && (visible_change || manual) {
                    cx.notify();
                }
            });
        }));
    }

    fn edit(&mut self, existing: Option<Value>, window: &mut Window, cx: &mut Context<Self>) {
        self.error = None;
        self.refresh = None;
        self.manual_refresh = false;
        self.editor_trigger = window.focused(cx);
        self.editor = Some(SourceEditor::new(
            existing.as_ref(),
            self.plugins(),
            window,
            cx,
        ));
        if let Some(editor) = &self.editor {
            editor.focus(window, cx);
        }
        cx.notify();
    }

    fn close_editor(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.editor = None;
        self.error = None;
        if let Some(trigger) = self.editor_trigger.take() {
            window.focus(&trigger);
        }
        self.refresh(cx);
        cx.notify();
    }

    fn save(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.mutation.is_some() {
            return;
        }
        let Some(editor) = self.editor.as_ref() else {
            return;
        };
        match editor.payload(cx) {
            Ok((id, body, credential)) => {
                self.mutate(
                    Method::PUT,
                    format!("/v1/sources/{}", segment(&id)),
                    Some(body),
                    credential,
                    cx,
                );
            }
            Err(error) => {
                if let Some(editor) = &mut self.editor {
                    editor.reveal_issue(error, window, cx);
                }
                self.error = None;
                cx.notify();
            }
        }
    }

    fn mutate(
        &mut self,
        method: Method,
        path: String,
        body: Option<Value>,
        credential: Option<Value>,
        cx: &mut Context<Self>,
    ) {
        let Some(client) = self.client.clone() else {
            self.error = Some("Ragrep’s background service is unavailable.".into());
            cx.notify();
            return;
        };
        if self.mutation.is_some() {
            return;
        }
        let close_editor = method != Method::POST;
        self.refresh = None;
        self.manual_refresh = false;
        self.error = None;
        let window_handle = self.window;
        let request = runtime().spawn(async move {
            if let Some(credential) = credential {
                client.platform("credential.store", credential).await?;
            }
            client.call(method, &path, body).await
        });
        self.mutation = Some(cx.spawn(async move |this, cx| {
            let response = request.await.map_err(anyhow::Error::from).flatten();
            let _ = cx.update_window(window_handle, |_, window, cx| {
                let _ = this.update(cx, |this, cx| {
                    this.mutation = None;
                    match response {
                        Ok(_) if close_editor => {
                            this.close_editor(window, cx);
                            this.summary_refresh = None;
                            this.refresh_summary(cx);
                        }
                        Ok(_) => {}
                        Err(error) => this.error = Some(error.to_string()),
                    }
                    this.refresh(cx);
                    cx.notify();
                });
            });
        }));
        cx.notify();
    }

    fn render_list(&self, cx: &mut Context<Self>) -> Div {
        let count = self.sources().len();
        let count_label = if count == 1 {
            "1 connected source".to_owned()
        } else {
            format!("{count} connected sources")
        };
        let available = self.client.is_some();
        let busy = self.mutation.is_some();
        let refresh_label = if self.manual_refresh {
            "Refreshing…"
        } else {
            "Refresh"
        };
        div()
            .flex()
            .flex_col()
            .gap_4()
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_3()
                    .child(
                        accessibility::text(div()
                            .text_sm()
                            .text_color(cx.theme().muted_foreground)
                            .child(count_label.clone()), "sources-count", count_label),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_shrink_0()
                            .gap_2()
                            .child(
                                panel_button("refresh-sources", refresh_label, available && !busy && !self.manual_refresh, cx,
                                    |button| button.ghost().small().w(px(92.)), |this, _, cx| {
                                        this.error = None;
                                        this.manual_refresh = true;
                                        this.refresh(cx);
                                        cx.notify();
                                    }),
                            )
                            .child(
                                panel_button("add-source", "Add source", available && !busy && !self.plugins().is_empty(), cx,
                                    |button| button.icon(IconName::Plus).primary().small(),
                                    |this, window, cx| this.edit(None, window, cx)),
                            ),
                    ),
            )
            .children(
                self.error.as_ref().or(self.refresh_error.as_ref()).map(|message| error_label("sources-error", message, cx)),
            )
            .child(
                div()
                    .when(count == 0, |this| {
                        let message = if !available {
                            "Waiting for the background service."
                        } else if self.catalog.is_null() {
                            if self.refresh_error.is_some() { "Source status is unavailable. Try refreshing." } else { "Loading your sources…" }
                        } else {
                            "No sources connected. Add a source to start building your searchable knowledge."
                        };
                        this.child(
                            accessibility::status(div()
                                .px_1()
                                .py_8()
                                .border_t_1()
                                .border_color(cx.theme().border)
                                .text_sm()
                                .text_color(cx.theme().muted_foreground)
                                .child(message), "sources-empty-status", message, false),
                        )
                    })
                    .children(
                        self.sources()
                            .iter()
                            .map(|source| render_source(source, available && !busy, cx))
                            .collect::<Vec<_>>(),
                    ),
            )
    }
}

impl Render for SourcesPane {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl gpui::IntoElement {
        if let Some(editor) = &self.editor {
            return self.render_editor(editor, cx).into_any_element();
        }
        let body = self.render_list(cx);
        div()
            .size_full()
            .min_h_0()
            .min_w_0()
            .id("source-list")
            .overflow_y_scroll()
            .child(div().max_w(px(1040.)).mx_auto().px_6().py_4().child(body))
            .into_any_element()
    }
}

fn render_source(source: &Value, available: bool, cx: &Context<SourcesPane>) -> Div {
    let id = text(&source["id"]).to_owned();
    let state = text(&source["state"]);
    let enabled = source["enabled"].as_bool().unwrap_or(true);
    let syncing = source_syncing(state);
    let plugin = text(&source["pluginId"]);
    let records = match source["records"].as_u64().unwrap_or_default() {
        1 => "1 record".into(),
        count => format!("{count} records"),
    };
    let summary = format!("{records} · {} embeddings", text(&source["profile"]));
    let state_label = status_label(state);
    let muted = cx.theme().muted_foreground;
    let (icon, state_color) = (
        match plugin {
            "local-folders" => IconName::Folder,
            "github" => IconName::GitHub,
            "claude-code" => IconName::SquareTerminal,
            "notion" => IconName::BookOpen,
            "chrome-bookmarks" | "youtube" => IconName::Globe,
            _ => IconName::Inbox,
        },
        match state {
            "failed" | "setupRequired" => cx.theme().warning,
            "ready" if enabled => cx.theme().success,
            _ => muted,
        },
    );
    let sync_path = format!("/v1/sources/{}/sync", segment(&id));
    div()
        .flex()
        .items_start()
        .justify_between()
        .gap_3()
        .px_1()
        .py_3()
        .border_t_1()
        .border_color(cx.theme().border)
        .child(
            div()
                .flex()
                .items_start()
                .gap_3()
                .min_w_0()
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_center()
                        .size(px(28.))
                        .flex_shrink_0()
                        .rounded_md()
                        .bg(cx.theme().secondary)
                        .text_color(muted)
                        .child(Icon::new(icon).small()),
                )
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap_1()
                        .min_w_0()
                        .child(accessibility::text(
                            div()
                                .text_sm()
                                .font_weight(FontWeight::MEDIUM)
                                .child(source_name(source).to_owned()),
                            format!("source-name-{id}"),
                            source_name(source),
                        ))
                        .child(
                            div()
                                .flex()
                                .flex_wrap()
                                .gap_2()
                                .text_xs()
                                .text_color(muted)
                                .child(accessibility::text(
                                    div().child(summary.clone()),
                                    format!("source-records-{id}"),
                                    summary,
                                ))
                                .child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .gap_1()
                                        .child(div().size(px(5.)).rounded_full().bg(state_color))
                                        .child(accessibility::text(
                                            div().child(state_label.clone()),
                                            format!("source-state-{id}"),
                                            state_label,
                                        )),
                                ),
                        )
                        .when(syncing, |this| {
                            this.child(render_progress(&source["progress"], state, &id, cx))
                        })
                        .children(source["error"].as_str().map(|error| {
                            accessibility::text(
                                div()
                                    .text_xs()
                                    .text_color(cx.theme().warning)
                                    .child(error.to_owned()),
                                format!("source-error-{id}"),
                                error,
                            )
                        })),
                ),
        )
        .child(
            div()
                .flex()
                .flex_shrink_0()
                .gap_1()
                .child(panel_button(
                    format!("source-sync-{id}"),
                    format!("Sync {}", source_name(source)),
                    available && enabled && !syncing && plugin != "records",
                    cx,
                    |button| {
                        button
                            .ghost()
                            .small()
                            .label("Sync")
                            .tooltip(format!("Sync {}", source_name(source)))
                    },
                    move |this, _, cx| {
                        this.mutate(Method::POST, sync_path.clone(), Some(json!({})), None, cx);
                    },
                ))
                .child(panel_button(
                    format!("source-edit-{id}"),
                    format!("Edit {}", source_name(source)),
                    available,
                    cx,
                    |button| {
                        button
                            .ghost()
                            .small()
                            .label("Edit")
                            .tooltip(format!("Edit {}", source_name(source)))
                    },
                    move |this, window, cx| {
                        let source = this.sources().iter().find(|source| source["id"] == id);
                        if let Some(source) = source.cloned() {
                            this.edit(Some(source), window, cx);
                        }
                    },
                )),
        )
}

fn source_list_changed(previous: &Value, current: &Value) -> bool {
    if previous.is_null() != current.is_null()
        || list(&previous["plugins"]).is_empty() != list(&current["plugins"]).is_empty()
    {
        return true;
    }

    let previous = list(&previous["sources"]);
    let current = list(&current["sources"]);
    previous.len() != current.len()
        || previous.iter().zip(current).any(|(previous, current)| {
            let fields = [
                "id", "name", "state", "enabled", "pluginId", "records", "profile", "error",
            ];
            if fields.into_iter().any(|key| previous[key] != current[key]) {
                return true;
            }

            let progress_fields = ["stage", "completed", "total", "unit", "cached"];
            source_syncing(text(&current["state"]))
                && progress_fields
                    .into_iter()
                    .any(|key| previous["progress"][key] != current["progress"][key])
        })
}

fn source_syncing(state: &str) -> bool {
    matches!(state, "fetching" | "stored" | "indexing" | "migrating")
}

fn render_progress(progress: &Value, fallback: &str, id: &str, cx: &App) -> Div {
    let stage = progress["stage"].as_str().unwrap_or(fallback);
    let completed = progress["completed"].as_u64();
    let total = progress["total"].as_u64().filter(|&total| total > 0);
    let mut detail = status_label(stage);
    if let Some(completed) = completed {
        let unit = text(&progress["unit"]);
        detail.push_str(&match total {
            Some(total) => format!(" · {completed} of {total} {unit}"),
            None => format!(" · {completed} {unit}"),
        });
    }
    if let Some(cached) = progress["cached"].as_u64().filter(|&cached| cached > 0) {
        detail.push_str(&format!(" · {cached} cached"));
    }
    div()
        .flex()
        .flex_col()
        .gap_1()
        .max_w(px(320.))
        .children(completed.zip(total).map(|(completed, total)| {
            Progress::new()
                .h(px(3.))
                .value(100. * completed as f32 / total as f32)
        }))
        .child(accessibility::text(
            div()
                .text_xs()
                .text_color(cx.theme().muted_foreground)
                .child(detail.clone()),
            format!("source-progress-{id}"),
            detail,
        ))
}

fn status_label(state: &str) -> String {
    match state {
        "setupRequired" => "Setup required".into(),
        "" => "Unknown".into(),
        _ => {
            let mut chars = state.chars();
            let first = chars
                .next()
                .map(|c| c.to_uppercase().to_string())
                .unwrap_or_default();
            format!("{first}{}", chars.as_str()).replace(['_', '-'], " ")
        }
    }
}

fn heading(title: &'static str, subtitle: &'static str, cx: &App) -> Div {
    div()
        .flex()
        .flex_col()
        .gap_1()
        .child(
            div()
                .text_size(px(16.))
                .font_weight(FontWeight::SEMIBOLD)
                .child(title),
        )
        .child(
            div()
                .text_sm()
                .text_color(cx.theme().muted_foreground)
                .child(subtitle),
        )
}

fn error_label(id: impl Into<String>, message: &str, cx: &App) -> AnyElement {
    accessibility::status(
        div()
            .text_sm()
            .text_color(cx.theme().danger)
            .child(message.to_owned()),
        id,
        message,
        true,
    )
    .into_any_element()
}

fn source_name(value: &Value) -> &str {
    value["name"]
        .as_str()
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| text(&value["id"]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_list_refresh_ignores_updates_outside_the_visible_rows() {
        let previous = json!({
            "sources": [{
                "id": "example",
                "state": "indexing",
                "records": 40,
                "progress": { "completed": 15, "total": 40, "updatedAt": "before" },
                "config": {"path": "before"}
            }],
            "plugins": [{"id": "local-folders"}]
        });
        let mut current = previous.clone();
        current["sources"][0]["progress"]["updatedAt"] = json!("after");
        current["sources"][0]["config"]["path"] = json!("after");
        assert!(!source_list_changed(&previous, &current));

        current["sources"][0]["progress"]["completed"] = json!(16);
        assert!(source_list_changed(&previous, &current));
        assert!(source_list_changed(&Value::Null, &current));
    }
}
