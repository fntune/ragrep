use std::{
    collections::{BTreeSet, HashMap},
    time::Duration,
};

use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use futures_util::{FutureExt as _, select};
use gpui::{
    AppContext as _, Context, Entity, FocusHandle, ListAlignment, ListOffset, ListState,
    SharedString, Subscription, Task, Window, px,
};
use gpui_component::input::{InputEvent, InputState};
use reqwest::{Method, Url};
use serde_json::{Value, json};
use tokio::{
    sync::{mpsc, oneshot},
    task::AbortHandle,
};

use crate::{
    client::{Client, launch_host, list, runtime, segment, text},
    settings::{SettingsChanged, SettingsPane, load_document},
    sources::{SourceSummary, SourcesChanged, SourcesPane},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Route {
    Search,
    Ask,
    Sources,
    Settings,
}

impl Route {
    pub fn name(self) -> &'static str {
        match self {
            Self::Search => "Search",
            Self::Ask => "Ask",
            Self::Sources => "Sources",
            Self::Settings => "Settings",
        }
    }

    pub fn is_query(self) -> bool {
        matches!(self, Self::Search | Self::Ask)
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub enum Target {
    #[default]
    Auto,
    Local,
    Provider,
}

impl Target {
    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "Automatic",
            Self::Local => "Local",
            Self::Provider => "Provider",
        }
    }

    fn value(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Local => "local",
            Self::Provider => "provider",
        }
    }
}

#[derive(Default)]
struct Request {
    revision: u64,
    pending: Option<Task<()>>,
    remote: Option<AbortHandle>,
}

impl Request {
    fn cancel(&mut self) {
        self.revision = self.revision.wrapping_add(1);
        self.pending.take();
        if let Some(request) = self.remote.take() {
            request.abort();
        }
    }
}

impl Drop for Request {
    fn drop(&mut self) {
        self.cancel();
    }
}

pub struct ResultRow {
    pub id: String,
    pub source_id: String,
    external_id: String,
    pub title: SharedString,
    pub snippet: SharedString,
    pub excerpt: SharedString,
    pub url: Option<Url>,
    pub latency: Option<f64>,
}

impl ResultRow {
    fn from_value(value: &Value) -> Self {
        let excerpt: SharedString = text(&value["snippet"]).to_owned().into();
        let snippet = if excerpt.contains(['\n', '\r', '\t']) {
            excerpt
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
                .into()
        } else {
            excerpt.clone()
        };
        let snippet = match snippet.char_indices().nth(240) {
            Some((end, _)) => format!("{}…", snippet[..end].trim_end()).into(),
            None => snippet,
        };
        Self {
            id: text(&value["citationId"]).into(),
            source_id: text(&value["record"]["sourceId"]).into(),
            external_id: text(&value["record"]["externalId"]).into(),
            title: display_title(value),
            snippet,
            excerpt,
            url: source_url(value),
            latency: latency(value),
        }
    }

    fn is(&self, record: &RequestedRecord) -> bool {
        !self.external_id.is_empty()
            && self.source_id == record.source_id
            && self.external_id == record.external_id
    }

    /// Unversioned links from items donated before external IDs carry the
    /// internal ID, which prefixes the source ID.
    fn is_legacy(&self, record: &RequestedRecord) -> bool {
        !self.external_id.is_empty()
            && record
                .external_id
                .strip_prefix(self.source_id.as_str())
                .and_then(|rest| rest.strip_prefix(':'))
                == Some(self.external_id.as_str())
    }

    fn matches_record(&self, value: &Value) -> bool {
        !self.source_id.is_empty()
            && !self.external_id.is_empty()
            && self.source_id == text(&value["record"]["sourceId"])
            && self.external_id == text(&value["record"]["externalId"])
    }
}

struct SearchPage {
    rows: Vec<ResultRow>,
    latency: Option<f64>,
    cursor: Option<String>,
    warnings: Vec<String>,
}

impl From<Value> for SearchPage {
    fn from(value: Value) -> Self {
        Self {
            rows: list(&value["results"])
                .iter()
                .map(ResultRow::from_value)
                .collect(),
            latency: latency(&value),
            cursor: value["nextCursor"].as_str().map(str::to_owned),
            warnings: list(&value["warnings"])
                .iter()
                .map(|warning| {
                    warning
                        .as_str()
                        .unwrap_or_else(|| text(&warning["message"]))
                        .to_owned()
                })
                .collect(),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SearchPhase {
    Idle,
    Waiting,
    Searching,
    Enhancing,
}

pub struct SearchWorkspace {
    pub input: Entity<InputState>,
    pub scope: Option<BTreeSet<String>>,
    pub enhanced: bool,
    pub rows: Vec<ResultRow>,
    pub latency: Option<f64>,
    pub cursor: Option<String>,
    pub warnings: Vec<String>,
    pub error: Option<String>,
    pub phase: SearchPhase,
    pub paging: bool,
    pub list: ListState,
    pub results_focus: FocusHandle,
    pub selected: Option<usize>,
    pub draft: String,
    pub displayed_query: Option<String>,
    displayed_revision: Option<u64>,
    requested_record: Option<RequestedRecord>,
    request: Request,
}

/// The record that a `ragrep://record` link names. A version 2 link names it
/// by its base64url external ID and opens it by a direct lookup; an
/// unversioned link searches for its title.
#[derive(Debug, PartialEq)]
struct RequestedRecord {
    source_id: String,
    external_id: String,
    direct: bool,
}

const RECORD_LINK_VERSION: &str = "2";

/// What a submitted search sends.
#[derive(Debug, PartialEq)]
enum SearchCall {
    /// A version 2 record link opens its record directly, with or without a
    /// query. The external ID is base64url in the path, because URL parsing
    /// drops `.` and `..` segments even when they are percent-encoded.
    Lookup(String),
    Search(Value),
}

impl SearchCall {
    fn new(
        query: &str,
        experience: &str,
        scope: &Option<BTreeSet<String>>,
        record: Option<&RequestedRecord>,
    ) -> Self {
        match record.filter(|record| record.direct) {
            Some(record) => Self::Lookup(format!(
                "/v1/records/{}/{}",
                segment(&record.source_id),
                URL_SAFE_NO_PAD.encode(&record.external_id)
            )),
            None => Self::Search(scoped(
                json!({"query":query, "experience":experience, "mode":"hybrid", "pageSize":20}),
                scope,
            )),
        }
    }
}

/// What a `ragrep://` link asks the workspace to do.
#[derive(Debug, PartialEq)]
enum Link {
    /// Runs the search. A record link scopes it to one source and can name a record to open.
    Search {
        query: String,
        scope: Option<BTreeSet<String>>,
        record: Option<RequestedRecord>,
    },
    /// Fills the Ask composer. Any app or page can open a link, and Ask sends
    /// evidence and history to a model, so the user must submit it.
    Ask { query: String },
}

impl Link {
    fn parse(value: &str) -> Option<Self> {
        let url = Url::parse(value).ok()?;
        if url.scheme() != "ragrep" {
            return None;
        }
        let parameter = |name: &str| {
            url.query_pairs()
                .find(|(key, _)| key == name)
                .map(|(_, value)| value.into_owned())
        };
        let query = parameter("query").unwrap_or_default();
        match url.host_str()? {
            "ask" => Some(Self::Ask { query }),
            host @ ("search" | "record") => {
                let source = (host == "record")
                    .then(|| url.path_segments().and_then(Iterator::last))
                    .flatten()
                    .and_then(|id| percent_encoding::percent_decode_str(id).decode_utf8().ok())
                    .map(|id| id.into_owned());
                let direct = parameter("v").as_deref() == Some(RECORD_LINK_VERSION);
                // A version 2 ID that does not decode names no record, so the
                // link runs its title search only.
                let external_id = parameter("id").and_then(|id| {
                    if !direct {
                        return Some(id);
                    }
                    String::from_utf8(URL_SAFE_NO_PAD.decode(id).ok()?).ok()
                });
                Some(Self::Search {
                    query,
                    scope: source.clone().map(|id| BTreeSet::from([id])),
                    record: source.zip(external_id).map(|(source_id, external_id)| {
                        RequestedRecord {
                            source_id,
                            external_id,
                            direct,
                        }
                    }),
                })
            }
            _ => None,
        }
    }

    fn route(&self) -> Route {
        match self {
            Self::Search { .. } => Route::Search,
            Self::Ask { .. } => Route::Ask,
        }
    }

    fn submits(&self) -> bool {
        matches!(self, Self::Search { .. })
    }
}

impl SearchWorkspace {
    fn linked_row(&self, record: &RequestedRecord) -> Option<&ResultRow> {
        let rows = || self.rows.iter();
        rows()
            .find(|row| row.is(record))
            .or_else(|| rows().find(|row| !record.direct && row.is_legacy(record)))
    }

    pub fn updating(&self) -> bool {
        self.phase != SearchPhase::Idle
    }

    pub fn can_act(&self) -> bool {
        self.displayed_revision == Some(self.request.revision) && !self.updating()
    }

    fn cancel(&mut self) {
        self.request.cancel();
        self.phase = SearchPhase::Idle;
        self.paging = false;
    }

    fn clear(&mut self) {
        self.cancel();
        self.rows.clear();
        self.displayed_query = None;
        self.displayed_revision = None;
        self.latency = None;
        self.cursor = None;
        self.warnings.clear();
        self.error = None;
        self.selected = None;
        self.list.reset(0);
    }

    fn apply(&mut self, page: SearchPage, query: String) {
        self.rows = page.rows;
        self.latency = page.latency;
        self.cursor = page.cursor;
        self.warnings = page.warnings;
        self.displayed_query = Some(query);
        self.displayed_revision = Some(self.request.revision);
        self.selected = None;
        self.list.reset(self.rows.len());
    }
}

pub struct AskTurn {
    pub id: u64,
    pub question: SharedString,
    pub answer: String,
    pub prepared: Option<(SharedString, bool)>,
    pub citations: Vec<Value>,
    pub warnings: Vec<String>,
    pub stage: &'static str,
    pub error: Option<String>,
    pub latency: Option<f64>,
    pub found: usize,
    pub complete: bool,
    pub focus: Option<FocusHandle>,
    rows: Vec<ResultRow>,
}

impl AskTurn {
    fn new(id: u64, question: String) -> Self {
        Self {
            id,
            question: question.into(),
            answer: String::new(),
            prepared: None,
            citations: Vec::new(),
            warnings: Vec::new(),
            stage: "Retrieving evidence…",
            error: None,
            latency: None,
            found: 0,
            complete: false,
            focus: None,
            rows: Vec::new(),
        }
    }

    fn warn(&mut self, warning: &str) -> bool {
        if !warning.is_empty() && !self.warnings.iter().any(|existing| existing == warning) {
            self.warnings.push(warning.to_owned());
            true
        } else {
            false
        }
    }

    fn evidence_latency(&self, evidence: &Value) -> Option<f64> {
        self.rows
            .iter()
            .find(|row| row.id == text(&evidence["id"]))
            .and_then(|row| row.latency)
            .or_else(|| {
                self.rows
                    .iter()
                    .filter(|row| row.matches_record(evidence))
                    .filter_map(|row| row.latency)
                    .min_by(f64::total_cmp)
            })
    }
}

pub struct AskWorkspace {
    pub input: Entity<InputState>,
    pub draft: String,
    pub scope: Option<BTreeSet<String>>,
    pub target: Target,
    pub turns: Vec<AskTurn>,
    pub list: ListState,
    pub busy: bool,
    pub fresh_context: bool,
    conversation: Option<String>,
    operation: Option<String>,
    request: Request,
}

impl AskWorkspace {
    fn follow_tail(&self) {
        if self.list.max_offset_for_scrollbar().height
            + self.list.scroll_px_offset_for_scrollbar().y
            <= px(24.)
        {
            self.scroll_to_bottom();
        }
    }

    fn scroll_to_bottom(&self) {
        self.list.scroll_to(ListOffset {
            item_ix: self.turns.len(),
            offset_in_item: px(0.),
        });
    }
}

pub struct Workspace {
    pub route: Route,
    pub focus_handle: FocusHandle,
    pub search: SearchWorkspace,
    pub ask: AskWorkspace,
    pub sources: Entity<SourcesPane>,
    pub settings_pane: Entity<SettingsPane>,
    pub client: Option<Client>,
    pub source_summaries: Vec<SourceSummary>,
    source_names: HashMap<String, SharedString>,
    source_summary_initialized: bool,
    catalog_revision: Option<u64>,
    pub evidence: Option<Value>,
    pub selected_evidence: Option<String>,
    pub evidence_elapsed: Option<f64>,
    pub evidence_focus: FocusHandle,
    evidence_previous_focus: Option<FocusHandle>,
    evidence_query: String,
    pub error: Option<String>,
    pub settings: Value,
    queued_link: bool,
    evidence_revision: u64,
    connector: Option<Task<()>>,
    _subscriptions: Vec<Subscription>,
}

impl Workspace {
    pub fn new(window: &mut Window, cx: &mut Context<Self>) -> Self {
        let search_input =
            cx.new(|cx| InputState::new(window, cx).placeholder("Search your knowledge"));
        let ask_input = cx.new(|cx| {
            InputState::new(window, cx).placeholder("Ask a question across your knowledge")
        });
        let sources = cx.new(|cx| SourcesPane::new(window, cx));
        let settings_pane = cx.new(|cx| SettingsPane::new(window, cx));
        let subscriptions = vec![
            cx.subscribe_in(
                &search_input,
                window,
                |view, input, event, window, cx| match event {
                    InputEvent::Change => {
                        let _span = crate::timing::input_update();
                        let value = input.read(cx).value().to_string();
                        if view.search.draft != value {
                            view.queued_link = false;
                            view.search.draft = value;
                            view.queue_search(window, cx);
                        }
                    }
                    InputEvent::PressEnter { .. } if view.route == Route::Search => {
                        view.submit(window, cx)
                    }
                    _ => {}
                },
            ),
            cx.subscribe_in(
                &ask_input,
                window,
                |view, input, event, window, cx| match event {
                    InputEvent::Change => {
                        let _span = crate::timing::input_update();
                        let value = input.read(cx).value().to_string();
                        if view.ask.draft != value {
                            view.queued_link = false;
                            view.ask.draft = value;
                            cx.notify();
                        }
                    }
                    InputEvent::PressEnter { .. } if view.route == Route::Ask => {
                        view.submit(window, cx)
                    }
                    _ => {}
                },
            ),
            cx.subscribe_in(
                &sources,
                window,
                |view, sources, _: &SourcesChanged, window, cx| {
                    let pane = sources.read(cx);
                    let next = pane.scope().to_vec();
                    let revision = pane.catalog_revision();
                    view.update_source_summaries(next, revision, window, cx);
                },
            ),
            cx.subscribe_in(
                &settings_pane,
                window,
                |view, _, event: &SettingsChanged, window, cx| match event {
                    SettingsChanged::Committed(settings) => {
                        view.update_settings(settings.clone(), window, cx);
                    }
                    SettingsChanged::LiveSaveFailed(error) => {
                        view.error = Some(error.clone());
                        cx.notify();
                    }
                },
            ),
            cx.observe(&settings_pane, |_, _, cx| cx.notify()),
        ];
        let view = Self {
            route: Route::Search,
            focus_handle: cx.focus_handle(),
            search: SearchWorkspace {
                input: search_input,
                scope: None,
                enhanced: false,
                rows: Vec::new(),
                latency: None,
                cursor: None,
                warnings: Vec::new(),
                error: None,
                phase: SearchPhase::Idle,
                paging: false,
                list: ListState::new(0, ListAlignment::Top, px(96.)),
                results_focus: cx.focus_handle().tab_stop(true),
                selected: None,
                draft: String::new(),
                displayed_query: None,
                displayed_revision: None,
                requested_record: None,
                request: Request::default(),
            },
            ask: AskWorkspace {
                input: ask_input,
                draft: String::new(),
                scope: None,
                target: Target::Auto,
                turns: Vec::new(),
                list: ListState::new(0, ListAlignment::Top, px(96.)),
                busy: false,
                fresh_context: false,
                conversation: None,
                operation: None,
                request: Request::default(),
            },
            sources,
            settings_pane,
            client: None,
            source_summaries: Vec::new(),
            source_names: HashMap::new(),
            source_summary_initialized: false,
            catalog_revision: None,
            evidence: None,
            selected_evidence: None,
            evidence_elapsed: None,
            evidence_focus: cx.focus_handle(),
            evidence_previous_focus: None,
            evidence_query: String::new(),
            error: None,
            settings: Value::Null,
            queued_link: false,
            evidence_revision: 0,
            connector: None,
            _subscriptions: subscriptions,
        };
        view.focus_input(window, cx);
        view
    }

    pub fn input(&self) -> &Entity<InputState> {
        if self.route == Route::Ask {
            &self.ask.input
        } else {
            &self.search.input
        }
    }

    fn focus_input(&self, window: &mut Window, cx: &mut Context<Self>) {
        self.input().update(cx, |state, cx| state.focus(window, cx));
    }

    pub fn navigate(&mut self, route: Route, window: &mut Window, cx: &mut Context<Self>) {
        if self.route != route {
            self.queued_link = false;
            self.clear_evidence();
            self.route = route;
            self.sources
                .update(cx, |pane, cx| pane.set_active(route == Route::Sources, cx));
            self.settings_pane
                .update(cx, |pane, cx| pane.set_active(route == Route::Settings, cx));
            if route == Route::Search && !self.search.can_act() && !self.search.updating() {
                self.queue_search(window, cx);
            }
            cx.notify();
        }
        if route.is_query() {
            self.focus_input(window, cx);
        } else {
            window.focus(&self.focus_handle);
        }
    }

    fn update_source_summaries(
        &mut self,
        next: Vec<SourceSummary>,
        revision: Option<u64>,
        window: &Window,
        cx: &mut Context<Self>,
    ) {
        // A connection reset emits an empty snapshot before the new catalog arrives.
        if !self.source_summary_initialized && revision.is_none() && next.is_empty() {
            return;
        }
        let changed_revision = self
            .catalog_revision
            .zip(revision)
            .is_some_and(|(old, new)| old != new);
        self.catalog_revision = revision;
        if self.source_summary_initialized && self.source_summaries == next && !changed_revision {
            return;
        }
        let search_changed = changed_revision
            || (self.source_summary_initialized
                && boundaries_changed(&self.source_summaries, &next, &self.search.scope));
        let ask_changed = changed_revision
            || (self.source_summary_initialized
                && boundaries_changed(&self.source_summaries, &next, &self.ask.scope));
        self.source_summary_initialized = true;
        let search_changed = retain_eligible(&mut self.search.scope, &next) || search_changed;
        let ask_changed = retain_eligible(&mut self.ask.scope, &next) || ask_changed;
        self.source_names = next
            .iter()
            .map(|source| (source.id.clone(), source.name.clone().into()))
            .collect();
        self.source_summaries = next;
        if search_changed {
            self.search.clear();
            if self.route == Route::Search {
                self.clear_evidence();
                self.queue_search(window, cx);
            }
        }
        if ask_changed {
            self.clear_ask();
            if self.route == Route::Ask {
                self.clear_evidence();
            }
        }
        cx.notify();
    }

    pub fn source_name(&self, source_id: &str) -> SharedString {
        self.source_names
            .get(source_id)
            .cloned()
            .unwrap_or_else(|| source_id.to_owned().into())
    }

    fn update_settings(&mut self, settings: Value, window: &Window, cx: &mut Context<Self>) {
        if self.settings == settings {
            return;
        }
        self.settings = settings;
        self.search.clear();
        self.clear_ask();
        self.clear_evidence();
        if self.route == Route::Search {
            self.queue_search(window, cx);
        }
        self.sources.update(cx, |pane, cx| pane.refresh_summary(cx));
        cx.notify();
    }

    pub fn connect(&mut self, window: &Window, cx: &mut Context<Self>) {
        self.error = None;
        self.connector = Some(cx.spawn_in(window, async move |view, cx| {
            let timer = cx.background_executor().clone();
            let mut launch_attempted = false;
            let mut last_connection: Option<Client> = None;
            loop {
                let missing;
                let current = last_connection.clone();
                let result = runtime()
                    .spawn(async move {
                        let client = Client::discover_reusing(current.as_ref())?;
                        if current
                            .as_ref()
                            .is_some_and(|previous| client.same_connection(previous))
                        {
                            client.call(Method::GET, "/v1/capabilities", None).await?;
                            return Ok::<_, anyhow::Error>((client, None));
                        }
                        let settings = load_document(&client).await?;
                        Ok((client, Some(settings)))
                    })
                    .await;
                match result {
                    Ok(Ok((client, settings))) => {
                        last_connection = Some(client.clone());
                        launch_attempted = true;
                        missing = false;
                        if let Some(settings) = settings
                            && view
                                .update_in(cx, |this, window, cx| {
                                    this.search.clear();
                                    this.clear_ask();
                                    this.clear_evidence();
                                    this.client = Some(client.clone());
                                    this.settings = settings.clone();
                                    this.source_summaries.clear();
                                    this.source_names.clear();
                                    this.source_summary_initialized = false;
                                    this.catalog_revision = None;
                                    this.error = None;
                                    this.sources.update(cx, |pane, cx| {
                                        pane.set_client(Some(client.clone()), cx)
                                    });
                                    this.settings_pane.update(cx, |pane, cx| {
                                        pane.set_client(Some((client, settings)), window, cx);
                                    });
                                    if this.queued_link {
                                        this.submit(window, cx);
                                    } else if this.route == Route::Search {
                                        this.queue_search(window, cx);
                                    }
                                    cx.notify();
                                })
                                .is_err()
                        {
                            break;
                        }
                    }
                    _ => {
                        missing = true;
                        if last_connection.take().is_some()
                            && view
                                .update_in(cx, |this, window, cx| {
                                    this.search.clear();
                                    this.clear_ask();
                                    this.clear_evidence();
                                    this.client = None;
                                    this.source_summaries.clear();
                                    this.source_names.clear();
                                    this.source_summary_initialized = false;
                                    this.catalog_revision = None;
                                    this.sources
                                        .update(cx, |pane, cx| pane.set_client(None, cx));
                                    this.settings_pane
                                        .update(cx, |pane, cx| pane.set_client(None, window, cx));
                                    cx.notify();
                                })
                                .is_err()
                        {
                            break;
                        }
                        if !launch_attempted {
                            launch_attempted = true;
                            let launched = runtime().spawn_blocking(launch_host).await;
                            if let Ok(Err(error)) = launched {
                                let _ = view.update(cx, |this, cx| {
                                    this.error = Some(error.to_string());
                                    cx.notify();
                                });
                            }
                        }
                    }
                }
                timer
                    .timer(Duration::from_millis(if missing { 500 } else { 5_000 }))
                    .await;
            }
        }));
        cx.notify();
    }

    pub fn query_is_empty(&self) -> bool {
        if self.route == Route::Ask {
            &self.ask.draft
        } else {
            &self.search.draft
        }
        .trim()
        .is_empty()
    }

    pub fn scope(&self) -> &Option<BTreeSet<String>> {
        if self.route == Route::Ask {
            &self.ask.scope
        } else {
            &self.search.scope
        }
    }

    pub fn no_sources_selected(&self) -> bool {
        self.scope().as_ref().is_some_and(BTreeSet::is_empty)
            || (self.source_summary_initialized
                && !self.source_summaries.iter().any(|source| {
                    source.enabled
                        && self
                            .scope()
                            .as_ref()
                            .is_none_or(|ids| ids.contains(&source.id))
                }))
    }

    pub fn active_result(&self, id: &str) -> Option<&ResultRow> {
        if self.route == Route::Search && self.search.can_act() {
            self.search.rows.iter().find(|row| row.id == id)
        } else {
            None
        }
    }

    pub fn live_enhanced(&self) -> bool {
        self.settings["liveSearch"]["enabled"]
            .as_bool()
            .unwrap_or_default()
    }

    pub fn set_live(&mut self, enabled: bool, cx: &mut Context<Self>) {
        if self.settings_pane.read(cx).can_save() {
            self.error = None;
            self.settings_pane
                .update(cx, |pane, cx| pane.set_live(enabled, cx));
        }
    }

    pub fn set_scope(
        &mut self,
        scope: Option<BTreeSet<String>>,
        window: &Window,
        cx: &mut Context<Self>,
    ) {
        if self.route == Route::Ask {
            if !self.ask.busy && self.ask.scope != scope {
                self.ask.scope = scope;
                self.ask.fresh_context = !self.ask.turns.is_empty();
                self.ask.conversation = None;
                cx.notify();
            }
        } else if self.search.scope != scope {
            self.search.scope = scope;
            self.search.clear();
            self.clear_evidence();
            self.queue_search(window, cx);
            cx.notify();
        }
    }

    pub fn set_target(&mut self, target: Target, cx: &mut Context<Self>) {
        if !self.ask.busy && self.ask.target != target {
            self.ask.target = target;
            self.ask.fresh_context = !self.ask.turns.is_empty();
            self.ask.conversation = None;
            cx.notify();
        }
    }

    pub fn queue_search(&mut self, window: &Window, cx: &mut Context<Self>) {
        self.search.cancel();
        self.search.requested_record = None;
        self.search.error = None;
        if self.search.draft.trim().is_empty() || self.no_sources_selected() {
            self.search.clear();
            if self.route == Route::Search {
                self.clear_evidence();
            }
            cx.notify();
            return;
        }
        if self.client.is_none() || self.route != Route::Search {
            cx.notify();
            return;
        }
        let live = self.live_enhanced();
        let delay = if live {
            self.settings["liveSearch"]["debounceMs"]
                .as_u64()
                .unwrap_or(700)
        } else {
            180
        };
        let minimum = self.settings["liveSearch"]["minChars"]
            .as_u64()
            .unwrap_or(3) as usize;
        let experience = if live && self.search.draft.trim().chars().count() >= minimum {
            "liveEnhanced"
        } else {
            "standard"
        };
        self.search.phase = SearchPhase::Waiting;
        let revision = self.search.request.revision;
        self.search.request.pending = Some(cx.spawn_in(window, async move |view, cx| {
            cx.background_executor()
                .timer(Duration::from_millis(delay))
                .await;
            let _ = view.update_in(cx, |this, window, cx| {
                if this.search.request.revision == revision {
                    this.run_search(experience, window, cx);
                }
            });
        }));
        cx.notify();
    }

    pub fn submit(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let lookup = self.route == Route::Search
            && self
                .search
                .requested_record
                .as_ref()
                .is_some_and(|record| record.direct);
        if !self.route.is_query()
            || self.client.is_none()
            || (!lookup && (self.query_is_empty() || self.no_sources_selected()))
        {
            return;
        }
        self.queued_link = false;
        if self.route == Route::Ask {
            if !self.ask.busy {
                self.run_ask(window, cx);
            }
        } else {
            self.search.cancel();
            let experience = if self.search.enhanced {
                "enhanced"
            } else {
                "standard"
            };
            self.run_search(experience, window, cx);
        }
    }

    fn run_search(&mut self, experience: &'static str, window: &Window, cx: &mut Context<Self>) {
        let Some(client) = self.client.clone() else {
            return;
        };
        self.search.error = None;
        self.search.phase = if experience == "standard" {
            SearchPhase::Searching
        } else {
            SearchPhase::Enhancing
        };
        let revision = self.search.request.revision;
        let query = self.search.draft.clone();
        let call = SearchCall::new(
            &query,
            experience,
            &self.search.scope,
            self.search.requested_record.as_ref(),
        );
        let request = runtime().spawn(async move {
            let _span = crate::timing::span("Search retrieval");
            match call {
                SearchCall::Lookup(path) => client.call(Method::GET, &path, None).await,
                SearchCall::Search(body) => {
                    client.call(Method::POST, "/v1/search", Some(body)).await
                }
            }
            .map(SearchPage::from)
        });
        self.search.request.remote = Some(request.abort_handle());
        self.search.request.pending = Some(cx.spawn_in(window, async move |view, cx| {
            let result = request.await;
            let _ = view.update_in(cx, |this, window, cx| {
                if this.search.request.revision != revision {
                    return;
                }
                this.search.request.remote = None;
                this.search.phase = SearchPhase::Idle;
                match result {
                    Ok(Ok(page)) => {
                        this.search.apply(page, query);
                        if this.route == Route::Search {
                            if this.evidence_focus.contains_focused(window, cx) {
                                this.close_evidence(window, cx);
                            } else {
                                this.clear_evidence();
                            }
                            if let Some(record) = this.search.requested_record.take()
                                && let Some(row) = this.search.linked_row(&record)
                            {
                                this.preview(row.id.clone(), window, cx);
                            }
                        }
                    }
                    Ok(Err(error)) => this.search.error = Some(error.to_string()),
                    Err(error) if !error.is_cancelled() => {
                        this.search.error = Some(error.to_string())
                    }
                    _ => {}
                }
                if this.route == Route::Search {
                    cx.notify();
                }
            });
        }));
        cx.notify();
    }

    fn run_ask(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(client) = self.client.clone() else {
            return;
        };
        self.ask.request.cancel();
        self.clear_evidence();
        self.ask.busy = true;
        self.ask.fresh_context = false;
        let revision = self.ask.request.revision;
        let question = std::mem::take(&mut self.ask.draft);
        self.ask
            .input
            .update(cx, |state, cx| state.set_value("", window, cx));
        let mut body = scoped(
            json!({"question":question,"target":self.ask.target.value()}),
            &self.ask.scope,
        );
        if let Some(conversation) = &self.ask.conversation {
            body["conversationId"] = json!(conversation);
        }
        let mut turn = AskTurn::new(revision, question);
        turn.focus = Some(cx.focus_handle());
        let index = self.ask.turns.len();
        self.ask
            .list
            .splice_focusable(index..index, [turn.focus.clone()]);
        self.ask.turns.push(turn);
        self.ask.scroll_to_bottom();
        let (sender, mut events) = mpsc::channel(24);
        let request = runtime().spawn(async move {
            let _span = crate::timing::span("Ask response");
            client.ask(body, &sender).await
        });
        self.ask.request.remote = Some(request.abort_handle());
        self.ask.request.pending = Some(cx.spawn_in(window, async move |view, cx| {
            while let Some(first) = events.recv().await {
                let (tick, frame) = oneshot::channel();
                let wait_for_frame = view.update_in(cx, |this, window, _| {
                    if this.ask.request.revision == revision && this.route == Route::Ask {
                        window.on_next_frame(move |_, _| {
                            let _ = tick.send(());
                        });
                        true
                    } else {
                        false
                    }
                });
                match wait_for_frame {
                    Ok(true) => {
                        // A minimized window may stop getting display callbacks.
                        let timeout = cx.background_executor().timer(Duration::from_millis(64));
                        futures_util::pin_mut!(timeout);
                        select! {
                            _ = frame.fuse() => {},
                            _ = timeout.fuse() => {},
                        }
                    }
                    Ok(false) => {}
                    Err(_) => {
                        request.abort();
                        return;
                    }
                }
                let result = view.update(cx, |this, cx| {
                    if this.ask.request.revision != revision {
                        return;
                    }
                    let mut changed = this.apply_ask_event(first);
                    for _ in 0..24 {
                        let Ok(event) = events.try_recv() else { break };
                        changed |= this.apply_ask_event(event);
                    }
                    if changed && this.route == Route::Ask {
                        this.ask.follow_tail();
                        cx.notify();
                    }
                });
                if result.is_err() {
                    request.abort();
                    return;
                }
            }
            let result = request.await;
            let answer = view
                .update_in(cx, |this, window, cx| {
                    if this.ask.request.revision != revision {
                        return None;
                    }
                    this.ask.request.remote = None;
                    this.ask.operation = None;
                    this.ask.busy = false;
                    let turn = this.ask.turns.last_mut()?;
                    if turn.error.is_none() {
                        turn.error = match result {
                            Ok(Err(error)) => Some(error.to_string()),
                            Err(error) if !error.is_cancelled() => Some(error.to_string()),
                            Ok(Ok(())) if !turn.complete => {
                                Some("The answer stream ended early. Try again.".into())
                            }
                            _ => None,
                        };
                    }
                    turn.stage = "";
                    let answer = turn.complete.then(|| turn.answer.clone());
                    if !turn.complete && this.ask.fresh_context && this.ask.draft.is_empty() {
                        this.ask.draft = turn.question.to_string();
                        this.ask.input.update(cx, |state, cx| {
                            state.set_value(turn.question.clone(), window, cx);
                        });
                    }
                    if this.route == Route::Ask {
                        this.ask.follow_tail();
                        cx.notify();
                    }
                    answer
                })
                .ok()
                .flatten();
            if let Some(answer) = answer {
                let prepared = runtime().spawn_blocking(move || {
                    let safe = crate::view::safe_markdown(&answer);
                    (SharedString::from(answer), safe)
                });
                let _ = view.update(cx, |_, cx| {
                    cx.spawn(async move |view, cx| {
                        let Ok(prepared) = prepared.await else { return };
                        let _ = view.update(cx, |this, cx| {
                            if let Some(turn) =
                                this.ask.turns.iter_mut().find(|turn| turn.id == revision)
                            {
                                turn.prepared = Some(prepared);
                                if this.route == Route::Ask {
                                    this.ask.follow_tail();
                                    cx.notify();
                                }
                            }
                        });
                    })
                    .detach();
                });
            }
        }));
        cx.notify();
    }

    fn apply_ask_event(&mut self, event: Value) -> bool {
        let Some(turn) = self.ask.turns.last_mut() else {
            return false;
        };
        if self.ask.operation.is_none() {
            self.ask.operation = event["operationId"].as_str().map(str::to_owned);
        }
        let data = &event["data"];
        match text(&event["type"]) {
            "progress" => {
                let stage = match text(&data["stage"]) {
                    "answering" => "Writing answer…",
                    _ => "Retrieving evidence…",
                };
                let changed = turn.stage != stage;
                turn.stage = stage;
                changed
            }
            "results" => {
                turn.latency = latency(data);
                turn.rows = list(&data["results"])
                    .iter()
                    .map(ResultRow::from_value)
                    .collect();
                turn.found = turn.rows.len();
                for warning in list(&data["warnings"]) {
                    turn.warn(
                        warning
                            .as_str()
                            .unwrap_or_else(|| text(&warning["message"])),
                    );
                }
                true
            }
            "citation" => {
                turn.citations.push(data.clone());
                true
            }
            "answerDelta" => {
                let delta = text(&data["text"]);
                turn.answer.push_str(delta);
                !delta.is_empty()
            }
            "warning" if data["code"] == "sessionExpired" => {
                self.ask.conversation = None;
                self.ask.fresh_context = true;
                turn.error = Some("The conversation expired. Send again to start fresh.".into());
                true
            }
            "warning" => turn.warn(text(&data["message"])),
            "completed" => {
                match data["status"].as_str().unwrap_or("complete") {
                    "complete" => {
                        turn.complete = true;
                        if let Some(id) = data["conversationId"].as_str() {
                            self.ask.conversation = Some(id.to_owned());
                        }
                    }
                    "cancelled" => turn.error = Some("Stopped".into()),
                    _ => {
                        turn.error.get_or_insert_with(|| {
                            "The answer could not be completed. Try again.".into()
                        });
                    }
                }
                false
            }
            "error" => {
                turn.error = Some(
                    data["message"]
                        .as_str()
                        .unwrap_or("The answer failed. Try again.")
                        .into(),
                );
                true
            }
            _ => false,
        }
    }

    pub fn cancel(&mut self, cx: &mut Context<Self>) {
        match self.route {
            Route::Search if self.search.updating() => self.search.cancel(),
            Route::Ask if self.ask.busy => self.cancel_ask(),
            _ => return,
        }
        cx.notify();
    }

    fn cancel_ask(&mut self) {
        self.ask.request.cancel();
        if let (Some(client), Some(operation)) = (self.client.clone(), self.ask.operation.take()) {
            runtime().spawn(async move {
                let path = format!("/v1/operations/{}/cancel", segment(&operation));
                let _ = client.call(Method::POST, &path, Some(json!({}))).await;
            });
        }
        if self.ask.busy
            && let Some(turn) = self.ask.turns.last_mut()
        {
            turn.error = Some("Stopped".into());
            turn.stage = "";
        }
        self.ask.busy = false;
    }

    fn clear_ask(&mut self) {
        self.cancel_ask();
        self.ask.turns.clear();
        self.ask.conversation = None;
        self.ask.fresh_context = false;
        self.ask.list.reset(0);
    }

    pub fn new_conversation(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.clear_ask();
        self.clear_evidence();
        self.ask.draft.clear();
        self.ask
            .input
            .update(cx, |state, cx| state.set_value("", window, cx));
        self.navigate(Route::Ask, window, cx);
        cx.notify();
    }

    pub fn ask_from_search(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if !self.search.can_act() || self.ask.busy || !self.ask.draft.trim().is_empty() {
            return;
        }
        self.ask.draft.clone_from(&self.search.draft);
        self.ask.scope.clone_from(&self.search.scope);
        self.ask.fresh_context = !self.ask.turns.is_empty();
        self.ask.conversation = None;
        self.ask.input.update(cx, |state, cx| {
            state.set_value(self.ask.draft.clone(), window, cx)
        });
        self.navigate(Route::Ask, window, cx);
        cx.notify();
    }

    pub fn load_more(&mut self, window: &Window, cx: &mut Context<Self>) {
        let (Some(client), Some(cursor)) = (self.client.clone(), self.search.cursor.clone()) else {
            return;
        };
        if self.route != Route::Search || self.search.paging || !self.search.can_act() {
            return;
        }
        self.search.paging = true;
        let revision = self.search.request.revision;
        cx.spawn_in(window, async move |view, cx| {
            let path = format!(
                "/v1/pages?{}",
                url::form_urlencoded::Serializer::new(String::new())
                    .append_pair("cursor", &cursor)
                    .finish()
            );
            let result = runtime()
                .spawn(async move {
                    client
                        .call(Method::GET, &path, None)
                        .await
                        .map(SearchPage::from)
                })
                .await;
            let _ = view.update(cx, |this, cx| {
                if this.search.request.revision != revision {
                    return;
                }
                match result {
                    Ok(Ok(page)) => {
                        let old_count = this.search.rows.len();
                        this.search.rows.extend(page.rows);
                        this.search.cursor = page.cursor;
                        this.search
                            .list
                            .splice(old_count..old_count, this.search.rows.len() - old_count);
                    }
                    Ok(Err(error)) => this.search.error = Some(error.to_string()),
                    Err(error) => this.search.error = Some(error.to_string()),
                }
                this.search.paging = false;
                if this.route == Route::Search {
                    cx.notify();
                }
            });
        })
        .detach();
        cx.notify();
    }

    pub fn move_result(&mut self, forward: bool, window: &mut Window, cx: &mut Context<Self>) {
        if self.route != Route::Search || !self.search.can_act() || self.search.rows.is_empty() {
            return;
        }
        let index = match self.search.selected {
            Some(index) if forward => (index + 1).min(self.search.rows.len() - 1),
            Some(index) => index.saturating_sub(1),
            None if forward => self
                .search
                .list
                .logical_scroll_top()
                .item_ix
                .min(self.search.rows.len() - 1),
            None => 0,
        };
        self.search.selected = Some(index);
        self.search.list.scroll_to_reveal_item(index);
        window.focus(&self.search.results_focus);
        cx.notify();
    }

    pub fn open_selected(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(row) = self
            .search
            .rows
            .get(self.search.selected.unwrap_or_default())
        {
            self.preview(row.id.clone(), window, cx);
        }
    }

    pub fn preview(&mut self, id: String, window: &mut Window, cx: &mut Context<Self>) {
        let Some(client) = self.client.clone() else {
            return;
        };
        if id.is_empty() {
            return;
        }
        let (elapsed, query) = if self.route == Route::Search && self.search.can_act() {
            let Some(index) = self.search.rows.iter().position(|row| row.id == id) else {
                return;
            };
            self.search.selected = Some(index);
            (
                self.search.rows[index].latency,
                self.search.displayed_query.clone().unwrap_or_default(),
            )
        } else if self.route == Route::Ask {
            let Some((turn, citation)) = self.ask.turns.iter().find_map(|turn| {
                turn.citations
                    .iter()
                    .find(|citation| citation["id"].as_str() == Some(id.as_str()))
                    .map(|citation| (turn, citation))
            }) else {
                return;
            };
            (turn.evidence_latency(citation), turn.question.to_string())
        } else {
            return;
        };
        let previous = if self.selected_evidence.is_some() {
            self.evidence_previous_focus.clone()
        } else {
            window.focused(cx)
        };
        self.clear_evidence();
        self.selected_evidence = Some(id.clone());
        self.evidence_elapsed = elapsed;
        self.evidence_query = query;
        self.evidence_previous_focus = previous;
        window.focus(&self.evidence_focus);
        let revision = self.evidence_revision;
        cx.spawn_in(window, async move |view, cx| {
            let result = runtime()
                .spawn(async move {
                    client
                        .call(Method::GET, &format!("/v1/evidence/{}", segment(&id)), None)
                        .await
                })
                .await;
            let _ = view.update_in(cx, |this, window, cx| {
                if this.evidence_revision != revision {
                    return;
                }
                match result {
                    Ok(Ok(evidence)) => this.evidence = Some(evidence),
                    Ok(Err(error)) => {
                        this.close_evidence(window, cx);
                        this.error = Some(error.to_string());
                    }
                    Err(error) => {
                        this.close_evidence(window, cx);
                        this.error = Some(error.to_string());
                    }
                }
                cx.notify();
            });
        })
        .detach();
        cx.notify();
    }

    fn clear_evidence(&mut self) {
        self.evidence_revision = self.evidence_revision.wrapping_add(1);
        self.evidence = None;
        self.selected_evidence = None;
        self.evidence_elapsed = None;
        self.evidence_previous_focus = None;
        self.evidence_query.clear();
    }

    pub fn close_evidence(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.selected_evidence.is_none() {
            return;
        }
        let previous = self.evidence_previous_focus.take();
        self.clear_evidence();
        if let Some(previous) = previous {
            window.focus(&previous);
        } else if self.route.is_query() {
            self.focus_input(window, cx);
        }
        cx.notify();
    }

    pub fn cycle_evidence_focus(&self, forward: bool, window: &mut Window, cx: &Context<Self>) {
        let advance = |window: &mut Window| {
            if forward {
                window.focus_next();
            } else {
                window.focus_prev();
            }
        };
        advance(window);
        let first = window.focused(cx);
        while !self.evidence_focus.contains_focused(window, cx) {
            advance(window);
            if window.focused(cx) == first {
                window.focus(&self.evidence_focus);
                break;
            }
        }
    }

    pub fn evidence_action_allowed(&self, id: &str) -> bool {
        self.selected_evidence.as_deref() == Some(id)
            && (self.route == Route::Ask || self.active_result(id).is_some())
    }

    pub fn feedback(&mut self, id: String, verdict: &'static str, cx: &mut Context<Self>) {
        let Some(client) = self.client.clone() else {
            return;
        };
        if id.is_empty() || (self.route == Route::Search && self.active_result(&id).is_none()) {
            return;
        }
        let query = if self.selected_evidence.as_deref() == Some(id.as_str()) {
            self.evidence_query.clone()
        } else if self.route == Route::Search {
            self.search.displayed_query.clone().unwrap_or_default()
        } else {
            self.ask
                .turns
                .iter()
                .find(|turn| {
                    turn.citations
                        .iter()
                        .any(|citation| citation["id"].as_str() == Some(id.as_str()))
                })
                .map(|turn| turn.question.to_string())
                .unwrap_or_default()
        };
        if query.is_empty() {
            return;
        }
        let body = json!({"citationId": id, "query": query, "verdict": verdict});
        cx.spawn(async move |view, cx| {
            let result = runtime()
                .spawn(async move { client.call(Method::POST, "/v1/feedback", Some(body)).await })
                .await;
            if let Some(message) = match result {
                Ok(Ok(_)) => None,
                Ok(Err(error)) => Some(error.to_string()),
                Err(error) => Some(error.to_string()),
            } {
                let _ = view.update(cx, |this, cx| {
                    this.error = Some(message);
                    cx.notify();
                });
            }
        })
        .detach();
    }

    pub fn open_route(&mut self, value: &str, window: &mut Window, cx: &mut Context<Self>) {
        let Some(link) = Link::parse(value) else {
            return;
        };
        let submits = link.submits();
        self.navigate(link.route(), window, cx);
        match link {
            Link::Search {
                query,
                scope,
                record,
            } => {
                if self.search.scope != scope {
                    self.search.clear();
                    self.clear_evidence();
                }
                self.search.scope = scope;
                self.search.requested_record = record;
                self.search.draft.clone_from(&query);
                self.search
                    .input
                    .update(cx, |state, cx| state.set_value(query, window, cx));
            }
            Link::Ask { query } => {
                self.ask.draft.clone_from(&query);
                self.ask
                    .input
                    .update(cx, |state, cx| state.set_value(query, window, cx));
                self.set_scope(None, window, cx);
                if !self.ask.busy {
                    self.ask.fresh_context = !self.ask.turns.is_empty();
                    self.ask.conversation = None;
                }
            }
        }
        self.queued_link = submits && self.client.is_none();
        if submits {
            if self.search.draft.trim().is_empty() {
                self.search.clear();
                self.clear_evidence();
            }
            self.submit(window, cx);
        }
        cx.notify();
    }
}

fn scoped(mut body: Value, scope: &Option<BTreeSet<String>>) -> Value {
    if let Some(ids) = scope {
        body["sourceIds"] = json!(ids);
    }
    body
}

fn retain_eligible(scope: &mut Option<BTreeSet<String>>, summaries: &[SourceSummary]) -> bool {
    let Some(ids) = scope else { return false };
    let previous_len = ids.len();
    ids.retain(|id| {
        summaries
            .iter()
            .any(|source| source.enabled && &source.id == id)
    });
    previous_len != ids.len()
}

fn boundaries_changed(
    old: &[SourceSummary],
    new: &[SourceSummary],
    scope: &Option<BTreeSet<String>>,
) -> bool {
    let relevant = |source: &&SourceSummary| {
        source.enabled && scope.as_ref().is_none_or(|ids| ids.contains(&source.id))
    };
    !old.iter()
        .filter(relevant)
        .map(|s| (&s.id, &s.policy))
        .eq(new.iter().filter(relevant).map(|s| (&s.id, &s.policy)))
}

pub fn display_title(value: &Value) -> SharedString {
    value["title"]
        .as_str()
        .filter(|title| !title.is_empty())
        .unwrap_or("Untitled")
        .to_owned()
        .into()
}

pub fn source_url(value: &Value) -> Option<Url> {
    let url = Url::parse(text(&value["sourceUrl"])).ok()?;
    matches!(url.scheme(), "https" | "http" | "file" | "ragrep").then_some(url)
}

pub fn latency(value: &Value) -> Option<f64> {
    value["latencyMs"]
        .as_f64()
        .filter(|ms| ms.is_finite() && *ms >= 0.)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_ask_link_only_fills_the_composer() {
        for value in [
            "ragrep://ask?query=private%20question",
            "ragrep://ask?query=private%20question&submit=1",
        ] {
            let link = Link::parse(value).unwrap();
            assert_eq!(
                link,
                Link::Ask {
                    query: "private question".into()
                }
            );
            assert_eq!(link.route(), Route::Ask);
            assert!(!link.submits());
        }
    }

    #[test]
    fn a_version_2_link_opens_its_record_without_a_query_and_keeps_dot_ids() {
        let Some(Link::Search {
            query,
            scope,
            record,
        }) = Link::parse("ragrep://record/notes?v=2&id=Li4")
        else {
            panic!("not a search link");
        };
        assert!(query.is_empty());
        let record = record.unwrap();
        assert_eq!(record.external_id, "..");
        assert_eq!(
            SearchCall::new(&query, "standard", &scope, Some(&record)),
            SearchCall::Lookup("/v1/records/notes/Li4".into())
        );
        let legacy = RequestedRecord {
            direct: false,
            ..record
        };
        assert!(matches!(
            SearchCall::new("t", "standard", &scope, Some(&legacy)),
            SearchCall::Search(body) if body["sourceIds"] == json!(["notes"])
        ));
    }

    #[test]
    fn search_and_record_links_run_a_search() {
        let search = Link::parse("ragrep://search?query=notes").unwrap();
        assert!(search.submits());
        assert_eq!(
            search,
            Link::Search {
                query: "notes".into(),
                scope: None,
                record: None
            }
        );
        let record = |value| match Link::parse(value) {
            Some(Link::Search { scope, record, .. }) => (scope, record),
            other => panic!("not a search link: {other:?}"),
        };
        let (scope, direct) = record("ragrep://record/my%20notes?id=YTpi&v=2");
        assert_eq!(scope, Some(BTreeSet::from(["my notes".to_owned()])));
        assert_eq!(
            direct,
            Some(RequestedRecord {
                source_id: "my notes".into(),
                external_id: "a:b".into(),
                direct: true
            })
        );
        assert!(!record("ragrep://record/notes?id=notes:a").1.unwrap().direct);
        assert_eq!(record("ragrep://record/notes?v=2&id=a:b").1, None);
        assert_eq!(record("ragrep://record/notes").1, None);
        for value in [
            "https://search.example.test?query=x",
            "ragrep://settings",
            "not a url",
        ] {
            assert_eq!(Link::parse(value), None);
        }
    }

    #[test]
    fn record_links_match_the_exact_record_and_only_legacy_links_strip_a_prefix() {
        let row = ResultRow::from_value(
            &json!({"citationId":"c","record":{"sourceId":"notes","externalId":"a:b"}}),
        );
        let link = |external_id: &str, direct| RequestedRecord {
            source_id: "notes".into(),
            external_id: external_id.into(),
            direct,
        };
        assert!(row.is(&link("a:b", true)));
        assert!(!row.is(&link("notes:a:b", true)));
        assert!(row.is_legacy(&link("notes:a:b", false)));
        assert!(!row.is_legacy(&link("other:a:b", false)));
        assert!(!row.is(&RequestedRecord {
            source_id: "other".into(),
            ..link("a:b", true)
        }));
    }

    fn summary(id: &str, name: &str, enabled: bool, policy: Value) -> SourceSummary {
        SourceSummary {
            id: id.into(),
            name: name.into(),
            enabled,
            policy,
        }
    }

    #[test]
    fn removing_the_last_selected_source_keeps_an_explicit_empty_scope() {
        let sources = [
            summary("unavailable", "Unavailable", false, Value::Null),
            summary("available", "Available", true, Value::Null),
        ];
        let mut scope = Some(BTreeSet::from(["unavailable".into()]));
        assert!(retain_eligible(&mut scope, &sources));
        assert_eq!(scope, Some(BTreeSet::new()));
        assert_eq!(scoped(json!({}), &scope), json!({"sourceIds":[]}));
    }

    #[test]
    fn scope_boundaries_track_eligibility_and_policy_separately_from_names() {
        let old = [
            summary("one", "One", true, json!({"local": true})),
            summary("two", "Two", true, json!({"local": true})),
        ];
        let mut next = old.clone();
        next[0].name = "Renamed".into();
        assert!(!boundaries_changed(&old, &next, &None));
        next[1].policy = json!({"local": false});
        let scope = Some(BTreeSet::from(["one".into()]));
        assert!(!boundaries_changed(&old, &next, &scope));
        assert!(boundaries_changed(&old, &next, &None));
        next[0].enabled = false;
        assert!(boundaries_changed(&old, &next, &scope));
    }

    #[test]
    fn row_preview_flattens_newlines_without_changing_the_copied_excerpt() {
        let row = ResultRow::from_value(&json!({"snippet": "first\nsecond"}));
        assert_eq!(row.snippet.as_ref(), "first second");
        assert_eq!(row.excerpt.as_ref(), "first\nsecond");
    }

    #[test]
    fn timing_accepts_older_responses_and_zero_duration() {
        assert_eq!(latency(&json!({"latencyMs": 1234.567})), Some(1234.567));
        assert_eq!(latency(&json!({"latencyMs": 0})), Some(0.0));
        assert_eq!(latency(&json!({"latencyMs": -1})), None);
        assert_eq!(latency(&json!({"latencyMs": null})), None);
        assert_eq!(latency(&json!({"title": "Older result"})), None);
    }

    #[test]
    fn evidence_timing_prefers_exact_passage_then_earliest_record_hit() {
        let record = json!({"sourceId": "notes", "externalId": "document"});
        let rows = [
            json!({"citationId": "exact", "record": record, "latencyMs": 41.25}),
            json!({"citationId": "earlier", "record": record, "latencyMs": 24.1}),
            json!({"citationId": "other", "record": {"sourceId": "archive", "externalId": "document"}, "latencyMs": 3}),
        ];
        let mut turn = AskTurn::new(1, "Question".into());
        turn.rows = rows.iter().map(ResultRow::from_value).collect();
        assert_eq!(
            turn.evidence_latency(&json!({"id": "exact", "record": record})),
            Some(41.25)
        );
        assert_eq!(
            turn.evidence_latency(&json!({"id": "new", "record": record})),
            Some(24.1)
        );
        assert_eq!(turn.evidence_latency(&json!({"id": "unknown"})), None);
    }
}
