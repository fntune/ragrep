use gpui::{
    AnyElement, App, AvailableSpace, Bounds, ClipboardItem, Context, Element, ElementId,
    FontWeight, GlobalElementId, InspectorElementId, IntoElement, LayoutId, Pixels, Render,
    SharedString, Size, TextAlign, WhiteSpace, Window, WindowControlArea, WrappedLine, div, list,
    prelude::*, px, rgb,
};
use gpui_component::{
    ActiveTheme, Disableable, Icon, IconName, Selectable, Sizable, WindowExt,
    button::{Button, ButtonVariants},
    input::Input,
    text::TextView,
};
use reqwest::Url;
use serde_json::Value;
use std::{cell::RefCell, collections::BTreeSet, rc::Rc};

use crate::{
    Ask, CloseInspector, EvidenceNext, EvidencePrevious, NewConversation, Search, SearchNext,
    SearchOpen, SearchPrevious, ShowSettings, Stop, Submit, accessibility,
    client::text,
    workspace::{AskTurn, Route, SearchPhase, Target, Workspace, display_title, source_url},
};

impl Route {
    fn icon(self) -> IconName {
        match self {
            Self::Search => IconName::Search,
            Self::Ask => IconName::Bot,
            Self::Sources => IconName::GalleryVerticalEnd,
            Self::Settings => IconName::Settings,
        }
    }

    fn shortcut(self) -> &'static str {
        match self {
            Self::Search => "⌘K",
            Self::Ask => "⇧⌘K",
            Self::Sources => "",
            Self::Settings => "⌘,",
        }
    }
}

impl Render for Workspace {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let foreground = cx.theme().foreground;
        let border = cx.theme().border;
        let sidebar = self.sidebar(cx);
        let title = div()
            .h(px(42.))
            .flex_none()
            .px_4()
            .flex()
            .items_center()
            .justify_between()
            .window_control_area(WindowControlArea::Drag)
            .border_b_1()
            .border_color(border)
            .when(self.route == Route::Search, |d| {
                d.child(self.search_bar(cx))
            })
            .when(self.route != Route::Search, |d| {
                d.child(
                    div()
                        .flex()
                        .items_center()
                        .gap_2()
                        .text_sm()
                        .font_weight(FontWeight::MEDIUM)
                        .child(
                            Icon::new(self.route.icon())
                                .size(px(15.))
                                .text_color(cx.theme().muted_foreground),
                        )
                        .child(self.route.name()),
                )
            })
            .when(self.route == Route::Ask, |d| {
                d.child(workspace_button(
                    icon_button("new-conversation", IconName::Plus, "New conversation · ⌘N"),
                    "new-conversation",
                    "New conversation",
                    true,
                    cx,
                    Workspace::new_conversation,
                ))
            });
        let content = match self.route {
            Route::Sources => self.sources.clone().into_any_element(),
            Route::Settings => self.settings_pane.clone().into_any_element(),
            Route::Search | Route::Ask => self.query_view(window, cx).into_any_element(),
        };

        div()
            .id("ragrep-workspace")
            .key_context("RagrepWorkspace")
            .track_focus(&self.focus_handle)
            .on_action(
                cx.listener(|this, _: &Search, window, cx| {
                    this.navigate(Route::Search, window, cx)
                }),
            )
            .on_action(
                cx.listener(|this, _: &Ask, window, cx| this.navigate(Route::Ask, window, cx)),
            )
            .on_action(cx.listener(|this, _: &ShowSettings, window, cx| {
                this.navigate(Route::Settings, window, cx)
            }))
            .on_action(cx.listener(|this, _: &NewConversation, window, cx| {
                this.new_conversation(window, cx)
            }))
            .on_action(cx.listener(|this, _: &Submit, window, cx| this.submit(window, cx)))
            .on_action(cx.listener(|this, _: &Stop, _, cx| this.cancel(cx)))
            .on_action(
                cx.listener(|this, _: &CloseInspector, window, cx| this.close_evidence(window, cx)),
            )
            .on_action(
                cx.listener(|this, _: &SearchNext, window, cx| this.move_result(true, window, cx)),
            )
            .on_action(cx.listener(|this, _: &SearchPrevious, window, cx| {
                this.move_result(false, window, cx)
            }))
            .on_action(
                cx.listener(|this, _: &SearchOpen, window, cx| this.open_selected(window, cx)),
            )
            .size_full()
            .flex()
            .text_color(foreground)
            .text_size(px(13.))
            .child(sidebar)
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .h_full()
                    .flex()
                    .flex_col()
                    .overflow_hidden()
                    .child(title)
                    .when_some(self.error.clone(), |d, error| {
                        d.child(
                            div()
                                .flex()
                                .items_center()
                                .gap_2()
                                .px_6()
                                .py_2()
                                .bg(cx.theme().danger.opacity(0.10))
                                .text_color(cx.theme().foreground)
                                .text_sm()
                                .child(Icon::new(IconName::TriangleAlert).size(px(14.)))
                                .child(div().flex_1().child(error))
                                .child(workspace_button(
                                    icon_button("dismiss-error", IconName::Close, "Dismiss"),
                                    "dismiss-error",
                                    "Dismiss error",
                                    true,
                                    cx,
                                    |this, _, cx| {
                                        this.error = None;
                                        cx.notify();
                                    },
                                )),
                        )
                    })
                    .child(div().flex_1().min_h_0().overflow_hidden().child(content)),
            )
    }
}

impl Workspace {
    fn sidebar(&self, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let theme = cx.theme();
        let border = theme.sidebar_border;
        let muted = theme.muted_foreground;
        let connected = self.client.is_some();
        let enabled = self
            .source_summaries
            .iter()
            .filter(|source| source.enabled)
            .collect::<Vec<_>>();
        div()
            .w(px(184.))
            .flex_none()
            .h_full()
            .flex()
            .flex_col()
            .bg(theme.sidebar)
            .text_color(theme.sidebar_foreground)
            .border_r_1()
            .border_color(border)
            .child(
                div()
                    .h(px(42.))
                    .flex_none()
                    .border_b_1()
                    .border_color(border)
                    .window_control_area(WindowControlArea::Drag),
            )
            .child(
                div()
                    .h(px(46.))
                    .px_4()
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(Icon::new(IconName::Asterisk).size(px(16.)))
                    .child(
                        div()
                            .text_sm()
                            .font_weight(FontWeight::SEMIBOLD)
                            .child("Ragrep"),
                    ),
            )
            .child(div().px_2().flex().flex_col().gap_1().children(
                [Route::Search, Route::Ask, Route::Sources].map(|route| self.nav_row(route, cx)),
            ))
            .child(
                div()
                    .mt_5()
                    .px_4()
                    .pb_2()
                    .flex()
                    .items_center()
                    .justify_between()
                    .text_size(px(10.))
                    .text_color(muted)
                    .child("CONNECTED SOURCES")
                    .child(enabled.len().to_string()),
            )
            .child(
                div()
                    .id("sidebar-sources")
                    .flex_1()
                    .min_h_0()
                    .overflow_y_scroll()
                    .px_2()
                    .children(enabled.into_iter().map(|source| {
                        let id = source.id.clone();
                        let selected = self.route == Route::Search
                            && self
                                .search
                                .scope
                                .as_ref()
                                .is_some_and(|scope| scope.len() == 1 && scope.contains(&id));
                        let control = format!("sidebar-source-{id}");
                        let button = Button::new(SharedString::from(control.clone()))
                            .ghost()
                            .small()
                            .w_full()
                            .h(px(29.))
                            .px_2()
                            .overflow_hidden()
                            .justify_start()
                            .selected(selected)
                            .text_color(muted)
                            .child(Icon::new(IconName::Folder).size(px(13.)))
                            .child(
                                div()
                                    .w(px(130.))
                                    .text_size(px(12.))
                                    .text_left()
                                    .truncate()
                                    .child(source.name.clone()),
                            )
                            .tooltip(source.name.clone());
                        workspace_button(
                            button,
                            control,
                            format!("Search {}", source.name),
                            true,
                            cx,
                            move |this, window, cx| {
                                this.navigate(Route::Search, window, cx);
                                this.set_scope(Some(BTreeSet::from([id.clone()])), window, cx);
                            },
                        )
                    })),
            )
            .child(div().px_2().py_2().child(self.nav_row(Route::Settings, cx)))
            .child(
                div()
                    .h(px(32.))
                    .flex_none()
                    .px_4()
                    .border_t_1()
                    .border_color(border)
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(div().size(px(5.)).rounded_full().bg(rgb(if connected {
                        0x83bda1
                    } else {
                        0xdbab69
                    })))
                    .child(div().flex_1().text_size(px(11.)).text_color(muted).child(
                        if connected {
                            "Service connected"
                        } else {
                            "Connecting…"
                        },
                    ))
                    .when(!connected, |d| {
                        d.child(workspace_button(
                            quiet_button("retry", "Retry"),
                            "retry-connection",
                            "Retry service connection",
                            true,
                            cx,
                            |this, window, cx| this.connect(window, cx),
                        ))
                    }),
            )
    }

    fn nav_row(&self, route: Route, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let selected = self.route == route;
        let button = Button::new(route.name())
            .ghost()
            .small()
            .selected(selected)
            .w_full()
            .h(px(30.))
            .px_2()
            .justify_start()
            .child(Icon::new(route.icon()).size(px(15.)))
            .child(div().flex_1().text_left().child(route.name()))
            .child(
                div()
                    .text_xs()
                    .text_color(cx.theme().muted_foreground)
                    .child(route.shortcut()),
            );
        workspace_button(
            button,
            format!("nav-{}", route.name()),
            route.name(),
            true,
            cx,
            move |this, window, cx| this.navigate(route, window, cx),
        )
    }

    fn query_view(&self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let asking = self.route == Route::Ask;
        let inspecting = self.selected_evidence.is_some();
        let reserve_inspector = window.viewport_size().width >= px(1120.);
        if inspecting && !reserve_inspector && !self.evidence_focus.contains_focused(window, cx) {
            window.focus(&self.evidence_focus);
        }
        let background = cx.theme().background.opacity(1.);

        div()
            .relative()
            .size_full()
            .flex()
            .min_h_0()
            .bg(background)
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .min_h_0()
                    .flex()
                    .flex_col()
                    .child(if asking {
                        self.ask_content(window, cx)
                    } else {
                        self.search_content(cx)
                    })
                    .when(asking, |d| d.child(self.ask_composer(cx))),
            )
            .when(reserve_inspector, |d| d.child(self.inspector(window, cx)))
            .when(inspecting && !reserve_inspector, |d| {
                d.child(
                    div()
                        .id("dismiss-evidence-overlay")
                        .absolute()
                        .inset_0()
                        .occlude()
                        .bg(cx.theme().overlay)
                        .on_click(
                            cx.listener(|this, _, window, cx| this.close_evidence(window, cx)),
                        ),
                )
                .child(
                    div()
                        .absolute()
                        .top_0()
                        .right_0()
                        .bottom_0()
                        .w(px(300.))
                        .occlude()
                        .child(accessibility::modal(self.inspector(window, cx))),
                )
            })
    }

    fn submit_button(&self, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let asking = self.route == Route::Ask;
        let busy = if asking {
            self.ask.busy
        } else {
            self.search.updating()
        };
        let (id, label) = if busy {
            (if asking { "stop-answer" } else { "stop-search" }, "Stop")
        } else if asking {
            ("send-question", "Send")
        } else {
            ("run-search", "Search")
        };
        let enabled = busy
            || (!self.query_is_empty() && self.client.is_some() && !self.no_sources_selected());
        let button = if asking {
            Button::new("query-action")
                .small()
                .primary()
                .label(label)
                .w(px(62.))
        } else {
            Button::new("query-action")
                .small()
                .ghost()
                .icon(if busy {
                    IconName::Close
                } else {
                    IconName::ArrowUp
                })
                .w(px(34.))
        };
        workspace_button(
            button.tooltip(if busy {
                "Stop · ⌘."
            } else if asking {
                "Send · Return"
            } else {
                "Search · Return"
            }),
            id,
            label,
            enabled,
            cx,
            move |this, window, cx| {
                if busy {
                    this.cancel(cx);
                } else {
                    this.submit(window, cx);
                }
            },
        )
    }

    fn search_bar(&self, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        div()
            .w_full()
            .min_w_0()
            .flex()
            .items_center()
            .gap_2()
            .child(
                Icon::new(IconName::Search)
                    .size(px(15.))
                    .text_color(cx.theme().muted_foreground),
            )
            .child(
                div()
                    .id("search-field")
                    .key_context("RagrepSearchInput")
                    .min_w_0()
                    .flex_1()
                    .child(accessibility::input(
                        Input::new(&self.search.input)
                            .appearance(false)
                            .small()
                            .w_full(),
                        "search-input",
                        "Search your knowledge",
                        self.search.input.clone(),
                        false,
                    )),
            )
            .child(self.scope_button(cx))
            .child(self.search_options(cx))
            .child(self.submit_button(cx))
    }

    fn search_options(&self, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let enhanced = self.search.enhanced;
        let live = self.live_enhanced();
        let view = cx.entity().downgrade();
        let button = Button::new("search-options")
            .small()
            .ghost()
            .icon(IconName::Settings2)
            .selected(enhanced || live)
            .tooltip("Search options");
        workspace_button(
            button,
            "search-options",
            "Search options",
            true,
            cx,
            move |_, window, cx| {
                let view = view.clone();
                window.open_dialog(cx, move |dialog, _, cx| {
                    let enhanced_view = view.clone();
                    let live_view = view.clone();
                    let enabled = view
                        .upgrade()
                        .is_some_and(|view| view.read(cx).settings_pane.read(cx).can_save());
                    let enhanced = view
                        .upgrade()
                        .is_some_and(|view| view.read(cx).search.enhanced);
                    let live = view
                        .upgrade()
                        .is_some_and(|view| view.read(cx).live_enhanced());
                    dialog_done(
                        dialog.title("Search options").child(
                            div()
                                .flex()
                                .flex_col()
                                .gap_2()
                                .child(dialog_check(
                                    "enhanced-search",
                                    "Enhanced search on submit",
                                    enhanced,
                                    true,
                                    move |_, cx| {
                                        let _ = enhanced_view.update(cx, |this, cx| {
                                            this.search.enhanced = !enhanced;
                                            cx.notify();
                                        });
                                    },
                                ))
                                .child(dialog_check(
                                    "live-search",
                                    "Live enhanced search",
                                    live,
                                    enabled,
                                    move |_, cx| {
                                        let _ = live_view
                                            .update(cx, |this, cx| this.set_live(!live, cx));
                                    },
                                )),
                        ),
                        "Done",
                    )
                });
            },
        )
    }

    fn ask_composer(&self, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        div().flex_none().px_5().pb_4().pt_2().child(
            div()
                .rounded_lg()
                .border_1()
                .border_color(cx.theme().border)
                .bg(cx.theme().secondary)
                .px_3()
                .pt_2()
                .pb_2()
                .when(self.ask.fresh_context, |d| {
                    d.child(
                        div()
                            .text_xs()
                            .text_color(cx.theme().muted_foreground)
                            .child("The next answer starts fresh with this scope and model."),
                    )
                })
                .child(accessibility::input(
                    Input::new(&self.ask.input).appearance(false).w_full(),
                    "ask-input",
                    "Ask a question",
                    self.ask.input.clone(),
                    false,
                ))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap_1()
                        .pt_1()
                        .child(self.scope_button(cx))
                        .child(self.target_button(cx))
                        .child(div().flex_1())
                        .child(self.submit_button(cx)),
                ),
        )
    }

    fn scope_button(&self, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let label = self.scope().as_ref().map_or_else(
            || "All sources".into(),
            |ids| {
                let mut selected = self
                    .source_summaries
                    .iter()
                    .filter(|source| source.enabled && ids.contains(&source.id));
                let first = selected.next();
                match (first, selected.count()) {
                    (Some(source), 0) => source.name.clone(),
                    (Some(_), remaining) => format!("{} sources", remaining + 1),
                    (None, _) => "No sources selected".into(),
                }
            },
        );
        let route = self.route;
        let view = cx.entity().downgrade();
        let button = Button::new("scope")
            .small()
            .ghost()
            .max_w(px(184.))
            .icon(IconName::ChevronDown)
            .child(div().truncate().child(label.clone()))
            .tooltip(label.clone());
        workspace_button(
            button,
            "scope",
            format!("Sources: {label}"),
            !(route == Route::Ask && self.ask.busy),
            cx,
            move |_, window, cx| {
                let view = view.clone();
                window.open_dialog(cx, move |dialog, _, cx| {
                    let Some(entity) = view.upgrade() else {
                        return dialog;
                    };
                    let this = entity.read(cx);
                    if this.route != route {
                        return dialog;
                    }
                    let eligible: BTreeSet<_> = this
                        .source_summaries
                        .iter()
                        .filter(|s| s.enabled)
                        .map(|s| s.id.clone())
                        .collect();
                    let current = this.scope().clone();
                    let all_view = view.clone();
                    let mut choices = div()
                        .id("source-scope-options")
                        .max_h(px(320.))
                        .overflow_y_scroll()
                        .flex()
                        .flex_col()
                        .gap_1()
                        .child(dialog_check(
                            "scope-all",
                            "All enabled sources",
                            current.is_none(),
                            true,
                            move |window, cx| {
                                let _ = all_view
                                    .update(cx, |this, cx| this.set_scope(None, window, cx));
                            },
                        ));
                    for source in this.source_summaries.iter().filter(|s| s.enabled) {
                        let mut next = current.as_ref().map_or_else(
                            || eligible.clone(),
                            |ids| ids.intersection(&eligible).cloned().collect(),
                        );
                        let checked = next.remove(&source.id);
                        if !checked {
                            next.insert(source.id.clone());
                        }
                        let row_view = view.clone();
                        choices = choices.child(dialog_check(
                            format!("scope-{}", source.id),
                            source.name.clone(),
                            checked,
                            true,
                            move |window, cx| {
                                let _ = row_view.update(cx, |this, cx| {
                                    this.set_scope(Some(next.clone()), window, cx)
                                });
                            },
                        ));
                    }
                    dialog_done(dialog.title("Search sources").child(choices), "Done")
                });
            },
        )
    }

    fn target_button(&self, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let view = cx.entity().downgrade();
        let provider_model = text(&self.settings["providerModel"]["model"]).to_owned();
        let provider_label = match provider_model.as_str() {
            "claude-haiku-5-5" | "anthropic/claude-haiku-5.5" => "Haiku 5.5",
            "" => "Provider",
            model => model,
        };
        let label = if self.ask.target == Target::Provider {
            provider_label
        } else {
            self.ask.target.label()
        };
        workspace_button(
            Button::new("ask-target")
                .small()
                .ghost()
                .icon(IconName::ChevronDown)
                .child(div().max_w(px(150.)).truncate().child(label.to_owned())),
            "ask-target",
            format!("Answer model: {label}"),
            !self.ask.busy,
            cx,
            move |_, window, cx| {
                let view = view.clone();
                let provider_model = provider_model.clone();
                window.open_dialog(cx, move |dialog, _, cx| {
                    let current = view
                        .upgrade()
                        .map_or(Target::Auto, |entity| entity.read(cx).ask.target);
                    dialog_done(
                        dialog.title("Answer model").child(
                            div().flex().flex_col().gap_1().children(
                                [Target::Auto, Target::Local, Target::Provider].map(|target| {
                                    let label = if target == Target::Provider
                                        && !provider_model.is_empty()
                                    {
                                        format!("Provider · {provider_model}")
                                    } else {
                                        target.label().into()
                                    };
                                    let view = view.clone();
                                    dialog_option(
                                        format!("target-{}", target.label()),
                                        label,
                                        target == current,
                                        target != Target::Provider || !provider_model.is_empty(),
                                        move |window, cx| {
                                            let _ = view
                                                .update(cx, |this, cx| this.set_target(target, cx));
                                            window.close_dialog(cx);
                                        },
                                    )
                                }),
                            ),
                        ),
                        "Cancel",
                    )
                });
            },
        )
    }

    fn search_content(&self, cx: &mut Context<Self>) -> AnyElement {
        let state = &self.search;
        let has_page = state.displayed_query.is_some();
        let label = match state.phase {
            SearchPhase::Idle if has_page && !state.can_act() => "Previous results",
            SearchPhase::Idle => "",
            SearchPhase::Waiting | SearchPhase::Searching | SearchPhase::Enhancing if has_page => {
                "Updating…"
            }
            SearchPhase::Waiting | SearchPhase::Searching => "Searching…",
            SearchPhase::Enhancing => "Enhancing search…",
        };
        let result_count = if state.cursor.is_some() {
            format!("{} loaded", state.rows.len())
        } else if state.rows.len() == 1 {
            "1 result".into()
        } else {
            format!("{} results", state.rows.len())
        };
        let handoff_enabled = state.can_act()
            && !state.rows.is_empty()
            && !self.ask.busy
            && self.ask.draft.trim().is_empty();
        let header = div()
            .h(px(36.))
            .flex_none()
            .px_5()
            .flex()
            .items_center()
            .gap_2()
            .border_b_1()
            .border_color(cx.theme().border)
            .text_xs()
            .text_color(cx.theme().muted_foreground)
            .when(has_page, |d| {
                d.child(accessibility::status(
                    div().child(result_count.clone()),
                    "search-result-count",
                    result_count,
                    false,
                ))
            })
            .when_some(state.latency, |d, elapsed| {
                d.child("·")
                    .child(timing("search-total-latency", elapsed, " total", cx))
            })
            .when(!label.is_empty(), |d| {
                d.child(accessibility::status(
                    div().child(label),
                    "search-status",
                    label,
                    false,
                ))
            })
            .child(div().flex_1())
            .when(has_page && !state.rows.is_empty(), |d| {
                d.child(workspace_button(
                    quiet_button("ask-from-search", "Ask about this").tooltip(
                        if !self.ask.draft.trim().is_empty() {
                            "Finish or clear your current Ask draft first"
                        } else {
                            "Open this query and source scope in Ask"
                        },
                    ),
                    "ask-from-search",
                    "Ask about this",
                    handoff_enabled,
                    cx,
                    Workspace::ask_from_search,
                ))
            });
        let rows = if state.rows.is_empty() {
            let (title, description) = if self.client.is_none() {
                (
                    "Connecting to Ragrep",
                    "Your search will start when the service is ready.",
                )
            } else if self.no_sources_selected() {
                ("No sources selected", "Choose a source from the toolbar.")
            } else if self.query_is_empty() {
                (
                    "Find it again",
                    "Search notes, sessions, code, and saved videos.",
                )
            } else if state.updating() && !has_page {
                ("Searching", "Results will appear here.")
            } else if state.error.is_some() {
                ("Search unavailable", "Press Return to try again.")
            } else if !has_page {
                ("Search ready", "Press Return to search.")
            } else {
                (
                    "No matching records",
                    "Try a different query or change the selected sources.",
                )
            };
            self.empty_view(title, description, cx)
        } else {
            let view = cx.entity().downgrade();
            let list = list(state.list.clone(), move |index, window, cx| {
                view.update(cx, |this, cx| this.search_result_row(index, window, cx))
                    .unwrap_or_else(|_| div().into_any_element())
            })
            .size_full()
            .px_5()
            .pb_4();
            div()
                .id("search-results")
                .key_context("RagrepResults")
                .track_focus(&state.results_focus)
                .on_key_down(cx.listener(|this, event: &gpui::KeyDownEvent, _, cx| {
                    let key = &event.keystroke;
                    let modifiers = key.modifiers;
                    if modifiers.alt || modifiers.control || modifiers.platform || modifiers.shift {
                        return;
                    }
                    match key.key.as_str() {
                        "pageup" => this.scroll_search_viewport(false, cx),
                        "pagedown" => this.scroll_search_viewport(true, cx),
                        _ => return,
                    }
                    cx.stop_propagation();
                }))
                .flex_1()
                .min_h_0()
                .child(list)
                .into_any_element()
        };
        div()
            .flex()
            .flex_col()
            .flex_1()
            .min_h_0()
            .child(header)
            .when_some(state.error.as_deref(), |d, error| {
                d.child(notice("search-error", error, true, cx))
            })
            .children(
                state
                    .warnings
                    .iter()
                    .filter(|w| !w.is_empty())
                    .enumerate()
                    .map(|(index, warning)| {
                        notice(format!("search-warning-{index}"), warning, false, cx)
                    }),
            )
            .child(rows)
            .when(state.cursor.is_some() || state.rows.len() > 1, |d| {
                d.child(self.search_footer(cx))
            })
            .into_any_element()
    }

    fn empty_view(
        &self,
        title: &'static str,
        subtitle: &'static str,
        cx: &gpui::App,
    ) -> AnyElement {
        div()
            .flex_1()
            .min_h_0()
            .flex()
            .flex_col()
            .items_center()
            .justify_center()
            .gap_3()
            .px_5()
            .text_center()
            .child(
                Icon::new(self.route.icon())
                    .size(px(22.))
                    .text_color(cx.theme().muted_foreground),
            )
            .child(
                div()
                    .text_size(px(18.))
                    .font_weight(FontWeight::SEMIBOLD)
                    .child(title),
            )
            .child(
                div()
                    .text_sm()
                    .text_color(cx.theme().muted_foreground)
                    .child(subtitle),
            )
            .into_any_element()
    }

    fn search_footer(&self, cx: &mut Context<Self>) -> AnyElement {
        div()
            .h(px(36.))
            .flex_none()
            .px_5()
            .flex()
            .items_center()
            .border_t_1()
            .border_color(cx.theme().border)
            .when(self.search.cursor.is_some(), |footer| {
                let label = if self.search.paging {
                    "Loading…"
                } else {
                    "More results"
                };
                footer.child(workspace_button(
                    Button::new("more-results").small().outline().label(label),
                    "more-results",
                    label,
                    self.search.can_act() && !self.search.paging,
                    cx,
                    |this, window, cx| this.load_more(window, cx),
                ))
            })
            .child(div().flex_1())
            .when(self.search.rows.len() > 1, |footer| {
                let list = &self.search.list;
                let top = list.logical_scroll_top();
                let at_top = top.item_ix == 0 && top.offset_in_item == px(0.);
                let at_end = self.search_bottom_gap().is_some_and(|gap| gap <= px(0.));
                footer.child(
                    div()
                        .flex()
                        .items_center()
                        .gap_1()
                        .child(workspace_button(
                            icon_button(
                                "previous-results-viewport",
                                IconName::ChevronUp,
                                "Previous visible results",
                            ),
                            "previous-results-viewport",
                            "Previous visible results",
                            !at_top,
                            cx,
                            |this, _, cx| this.scroll_search_viewport(false, cx),
                        ))
                        .child(workspace_button(
                            icon_button(
                                "next-results-viewport",
                                IconName::ChevronDown,
                                "Next visible results",
                            ),
                            "next-results-viewport",
                            "Next visible results",
                            !at_end,
                            cx,
                            |this, _, cx| this.scroll_search_viewport(true, cx),
                        )),
                )
            })
            .into_any_element()
    }

    fn search_bottom_gap(&self) -> Option<Pixels> {
        let last = self.search.rows.len().checked_sub(1)?;
        let list = &self.search.list;
        Some(list.bounds_for_item(last)?.bottom() - list.viewport_bounds().bottom())
    }

    fn scroll_search_viewport(&mut self, forward: bool, cx: &mut Context<Self>) {
        let list = &self.search.list;
        let page = (list.viewport_bounds().size.height - px(56.)).max(px(0.));
        let delta = if forward {
            self.search_bottom_gap()
                .map_or(page, |gap| page.min(gap.max(px(0.))))
        } else {
            -page
        };
        list.scroll_by(delta);
        cx.notify();
    }

    fn search_result_row(
        &self,
        index: usize,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let row = &self.search.rows[index];
        let id = row.id.clone();
        let active = self.search.selected == Some(index);
        let enabled = self.search.can_act();
        let title = row.title.clone();
        let snippet = row.snippet.clone();
        let elapsed = row.latency;
        let url = row.url.clone();
        let source = self.source_name(&row.source_id);
        let ring = cx.theme().ring;
        let focus_ring = active && self.search.results_focus.is_focused(window);
        div()
            .id(SharedString::from(format!("result-{id}")))
            .px_2()
            .py_2()
            .rounded_md()
            .border_1()
            .border_color(if focus_ring {
                ring
            } else {
                cx.theme().border.opacity(0.)
            })
            .when(active, |d| d.bg(cx.theme().secondary))
            .flex()
            .flex_col()
            .gap_1()
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .min_w_0()
                    .child(
                        div().flex_1().min_w_0().child(workspace_button(
                            Button::new("title")
                                .ghost()
                                .compact()
                                .w_full()
                                .min_w_0()
                                .justify_start()
                                .child(
                                    div()
                                        .truncate()
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .child(title.clone()),
                                )
                                .tooltip(title.clone()),
                            format!("result-title-{id}"),
                            title,
                            enabled,
                            cx,
                            move |this, window, cx| this.preview(id.clone(), window, cx),
                        )),
                    )
                    .when_some(elapsed, |d, ms| {
                        d.child(timing(format!("result-latency-{}", row.id), ms, "", cx))
                    }),
            )
            .child(accessibility::text(
                div()
                    .text_sm()
                    .text_color(cx.theme().muted_foreground)
                    .line_height(px(19.))
                    .max_h(px(38.))
                    .overflow_hidden()
                    .line_clamp(2)
                    .child(snippet.clone()),
                format!("result-excerpt-{}", row.id),
                snippet.to_string(),
            ))
            .child(
                div()
                    .h(px(26.))
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .truncate()
                            .text_xs()
                            .text_color(cx.theme().muted_foreground)
                            .child(source),
                    )
                    .when_some(url, |d, url| {
                        let id = row.id.clone();
                        d.child(workspace_button(
                            icon_button("open", IconName::ExternalLink, "Open source"),
                            format!("result-open-{id}"),
                            "Open source",
                            enabled,
                            cx,
                            move |this, _, cx| {
                                if this.active_result(&id).is_some() {
                                    cx.open_url(url.as_str());
                                }
                            },
                        ))
                    })
                    .child(self.result_actions(&row.id, &row.title, enabled, cx)),
            )
            .into_any_element()
    }

    fn result_actions(
        &self,
        citation: &str,
        title: &str,
        enabled: bool,
        cx: &mut Context<Self>,
    ) -> impl IntoElement + use<> {
        let citation = citation.to_owned();
        let view = cx.entity().downgrade();
        workspace_button(
            icon_button("result-actions", IconName::Ellipsis, "Result actions"),
            format!("result-actions-{citation}"),
            format!("Actions for {title}"),
            enabled,
            cx,
            move |this, window, cx| {
                if this.active_result(&citation).is_none() {
                    return;
                }
                let view = view.clone();
                let citation = citation.clone();
                window.open_dialog(cx, move |dialog, _, _| {
                    let copy_view = view.clone();
                    let copy_id = citation.clone();
                    dialog_done(
                        dialog.title("Result actions").child(
                            div()
                                .flex()
                                .flex_col()
                                .gap_1()
                                .child(dialog_option(
                                    "result-copy",
                                    "Copy excerpt",
                                    false,
                                    true,
                                    move |window, cx| {
                                        if let Some(view) = copy_view.upgrade()
                                            && let Some(row) = view.read(cx).active_result(&copy_id)
                                        {
                                            cx.write_to_clipboard(ClipboardItem::new_string(
                                                row.excerpt.to_string(),
                                            ));
                                        }
                                        window.close_dialog(cx);
                                    },
                                ))
                                .children(
                                    [("Relevant", "relevant"), ("Not relevant", "irrelevant")].map(
                                        |(label, verdict)| {
                                            let view = view.clone();
                                            let citation = citation.clone();
                                            dialog_option(
                                                verdict,
                                                label,
                                                false,
                                                true,
                                                move |window, cx| {
                                                    let _ = view.update(cx, |this, cx| {
                                                        this.feedback(citation.clone(), verdict, cx)
                                                    });
                                                    window.close_dialog(cx);
                                                },
                                            )
                                        },
                                    ),
                                ),
                        ),
                        "Cancel",
                    )
                });
            },
        )
    }

    fn ask_content(&self, _window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let _span = crate::timing::span("Ask view build");
        if self.ask.turns.is_empty() {
            return self.empty_view(
                "Ask your knowledge",
                "Get an answer with evidence from your connected sources.",
                cx,
            );
        }
        let view = cx.entity().downgrade();
        let turns = list(self.ask.list.clone(), move |index, window, cx| {
            view.update(cx, |this, cx| {
                div()
                    .w_full()
                    .max_w(px(680.))
                    .mx_auto()
                    .child(this.ask_turn(&this.ask.turns[index], window, cx))
                    .into_any_element()
            })
            .unwrap_or_else(|_| div().into_any_element())
        })
        .size_full()
        .px_5()
        .pb_4();
        div()
            .id("ask-thread")
            .flex_1()
            .min_h_0()
            .child(turns)
            .into_any_element()
    }

    fn ask_turn(&self, turn: &AskTurn, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let id = turn.id;
        let answer = if let Some((answer, safe)) = &turn.prepared {
            if *safe {
                accessibility::text(
                    TextView::markdown(("answer-body", id as usize), answer.clone(), window, cx)
                        .selectable(true),
                    format!("answer-{id}"),
                    answer.to_string(),
                )
                .into_any_element()
            } else {
                accessibility::text(
                    div().line_height(px(22.)).child(answer.clone()),
                    format!("answer-{id}"),
                    answer.to_string(),
                )
                .into_any_element()
            }
        } else if self.ask.busy && self.ask.turns.last().is_some_and(|last| last.id == id) {
            div()
                .line_height(px(22.))
                .child(StreamingAnswer(turn.answer.clone().into()))
                .into_any_element()
        } else {
            div()
                .line_height(px(22.))
                .child(turn.answer.clone())
                .into_any_element()
        };
        div()
            .id(("ask-turn", id as usize))
            .when_some(turn.focus.as_ref(), |d, focus| d.track_focus(focus))
            .py_5()
            .flex()
            .flex_col()
            .gap_3()
            .border_b_1()
            .border_color(cx.theme().border)
            .child(accessibility::text(
                div()
                    .text_size(px(16.))
                    .font_weight(FontWeight::SEMIBOLD)
                    .child(turn.question.clone()),
                format!("question-{id}"),
                turn.question.to_string(),
            ))
            .child(
                div()
                    .h(px(20.))
                    .flex_none()
                    .flex()
                    .items_center()
                    .gap_2()
                    .text_xs()
                    .text_color(cx.theme().muted_foreground)
                    .child(turn.stage)
                    .when_some(turn.latency, |d, elapsed| {
                        d.child(format!("{} results", turn.found)).child(timing(
                            format!("ask-latency-{id}"),
                            elapsed,
                            " retrieval",
                            cx,
                        ))
                    }),
            )
            .children(turn.warnings.iter().enumerate().map(|(index, warning)| {
                notice(format!("ask-warning-{id}-{index}"), warning, false, cx)
            }))
            .when_some(turn.error.as_deref(), |d, error| {
                d.child(notice(format!("ask-error-{id}"), error, true, cx))
            })
            .when(!turn.answer.is_empty(), |d| d.child(answer))
            .when(!turn.citations.is_empty(), |d| {
                d.child(
                    div()
                        .text_xs()
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(cx.theme().muted_foreground)
                        .child("Sources"),
                )
                .child(
                    div().flex().flex_col().children(
                        turn.citations
                            .iter()
                            .enumerate()
                            .map(|(index, citation)| self.citation_row(id, index, citation, cx)),
                    ),
                )
            })
            .when(turn.complete && !turn.answer.is_empty(), |d| {
                d.child(
                    div()
                        .flex()
                        .items_center()
                        .gap_2()
                        .child(workspace_button(
                            quiet_button("copy-answer", "Copy answer"),
                            format!("copy-answer-{id}"),
                            "Copy answer",
                            true,
                            cx,
                            move |this, _, cx| {
                                if let Some(turn) = this.ask.turns.iter().find(|turn| turn.id == id)
                                {
                                    cx.write_to_clipboard(ClipboardItem::new_string(
                                        turn.answer.clone(),
                                    ));
                                }
                            },
                        ))
                        .when_some(turn.citations.first(), |d, citation| {
                            let citation = text(&citation["id"]);
                            d.child(self.feedback_button(
                                "helpful", citation, "helpful", "Helpful", true, cx,
                            ))
                            .child(self.feedback_button(
                                "unhelpful",
                                citation,
                                "unhelpful",
                                "Unhelpful",
                                true,
                                cx,
                            ))
                        }),
                )
            })
            .into_any_element()
    }

    fn citation_row(
        &self,
        turn: u64,
        index: usize,
        citation: &Value,
        cx: &mut Context<Self>,
    ) -> impl IntoElement + use<> {
        let id = text(&citation["id"]).to_owned();
        let title = display_title(citation);
        let source = self.source_name(text(&citation["record"]["sourceId"]));
        let number = citation["label"].as_u64().unwrap_or(index as u64 + 1);
        let button = Button::new(("citation-row", index))
            .ghost()
            .small()
            .w_full()
            .min_w_0()
            .h(px(28.))
            .justify_start()
            .compact()
            .selected(self.selected_evidence.as_deref() == Some(id.as_str()))
            .child(
                div()
                    .text_xs()
                    .text_color(cx.theme().muted_foreground)
                    .child(format!("[{number}]")),
            )
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .truncate()
                    .text_left()
                    .child(title.clone()),
            )
            .child(
                div()
                    .max_w(px(144.))
                    .truncate()
                    .text_xs()
                    .text_color(cx.theme().muted_foreground)
                    .child(source),
            );
        workspace_button(
            button,
            format!("citation-{turn}-{index}"),
            format!("Citation {number}: {title}"),
            !id.is_empty(),
            cx,
            move |this, window, cx| this.preview(id.clone(), window, cx),
        )
    }

    fn inspector(&self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let enabled = self.route == Route::Ask || self.search.can_act();
        div()
            .id("evidence-inspector")
            .track_focus(&self.evidence_focus)
            .when(window.viewport_size().width < px(1120.), |inspector| {
                inspector
                    .key_context("RagrepEvidenceOverlay")
                    .on_action(cx.listener(|this, _: &EvidenceNext, window, cx| {
                        this.cycle_evidence_focus(true, window, cx);
                    }))
                    .on_action(cx.listener(|this, _: &EvidencePrevious, window, cx| {
                        this.cycle_evidence_focus(false, window, cx);
                    }))
            })
            .w(px(300.))
            .flex_none()
            .h_full()
            .flex()
            .flex_col()
            .bg(cx.theme().popover)
            .border_l_1()
            .border_color(cx.theme().border)
            .child(
                div()
                    .h(px(36.))
                    .flex_none()
                    .px_4()
                    .flex()
                    .items_center()
                    .justify_between()
                    .border_b_1()
                    .border_color(cx.theme().border)
                    .child(
                        div()
                            .text_sm()
                            .font_weight(FontWeight::SEMIBOLD)
                            .child("Evidence"),
                    )
                    .when(self.selected_evidence.is_some(), |d| {
                        d.child(workspace_button(
                            icon_button("close-evidence", IconName::Close, "Close evidence"),
                            "close-evidence",
                            "Close evidence",
                            true,
                            cx,
                            Workspace::close_evidence,
                        ))
                    }),
            )
            .child(
                div()
                    .id("evidence-content")
                    .flex_1()
                    .min_h_0()
                    .overflow_y_scroll()
                    .p_4()
                    .when(self.selected_evidence.is_none(), |d| {
                        d.child(
                            div()
                                .text_sm()
                                .text_color(cx.theme().muted_foreground)
                                .child(if self.route == Route::Ask {
                                    "Choose a citation to read the evidence."
                                } else {
                                    "Choose a result to inspect its evidence."
                                }),
                        )
                    })
                    .when_some(
                        self.selected_evidence
                            .as_deref()
                            .filter(|_| self.evidence.is_none()),
                        |d, id| {
                            let row = (self.route == Route::Search)
                                .then(|| self.active_result(id))
                                .flatten();
                            d.child(
                                div()
                                    .flex()
                                    .flex_col()
                                    .gap_3()
                                    .when_some(row, |d, row| {
                                        d.child(accessibility::text(
                                            div()
                                                .font_weight(FontWeight::SEMIBOLD)
                                                .text_size(px(18.))
                                                .child(row.title.clone()),
                                            "evidence-preview-title",
                                            row.title.to_string(),
                                        ))
                                    })
                                    .child(accessibility::text(
                                        div()
                                            .text_sm()
                                            .text_color(cx.theme().muted_foreground)
                                            .child("Loading evidence…"),
                                        "evidence-loading",
                                        "Loading evidence…",
                                    )),
                            )
                        },
                    )
                    .when_some(self.evidence.as_ref(), |d, evidence| {
                        let excerpt = text(&evidence["excerpt"]).to_owned();
                        let copy_excerpt = excerpt.clone();
                        let title = display_title(evidence);
                        let id = text(&evidence["id"]);
                        let open_id = id.to_owned();
                        let copy_id = open_id.clone();
                        d.child(
                            div()
                                .flex()
                                .flex_col()
                                .gap_3()
                                .child(accessibility::text(
                                    div()
                                        .text_size(px(18.))
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .child(title.clone()),
                                    "evidence-title",
                                    title.to_string(),
                                ))
                                .when_some(self.evidence_elapsed, |d, ms| {
                                    d.child(timing("evidence-latency", ms, "", cx))
                                })
                                .child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .gap_2()
                                        .flex_wrap()
                                        .when_some(source_url(evidence), |d, url| {
                                            d.child(workspace_button(
                                                quiet_button("evidence-open", "Open source"),
                                                "evidence-open",
                                                "Open source",
                                                enabled,
                                                cx,
                                                move |this, _, cx| {
                                                    if this.evidence_action_allowed(&open_id) {
                                                        cx.open_url(url.as_str());
                                                    }
                                                },
                                            ))
                                        })
                                        .child(workspace_button(
                                            icon_button(
                                                "evidence-copy",
                                                IconName::Copy,
                                                "Copy evidence",
                                            ),
                                            "evidence-copy",
                                            "Copy evidence",
                                            enabled,
                                            cx,
                                            move |this, _, cx| {
                                                if this.evidence_action_allowed(&copy_id) {
                                                    cx.write_to_clipboard(
                                                        ClipboardItem::new_string(
                                                            copy_excerpt.clone(),
                                                        ),
                                                    );
                                                }
                                            },
                                        ))
                                        .child(self.feedback_button(
                                            "evidence-relevant",
                                            id,
                                            "relevant",
                                            "Relevant",
                                            enabled,
                                            cx,
                                        ))
                                        .child(self.feedback_button(
                                            "evidence-irrelevant",
                                            id,
                                            "irrelevant",
                                            "Not relevant",
                                            enabled,
                                            cx,
                                        )),
                                )
                                .child(accessibility::text(
                                    selectable_excerpt(&excerpt, window, cx),
                                    "evidence-excerpt",
                                    excerpt,
                                )),
                        )
                    }),
            )
    }

    fn feedback_button(
        &self,
        key: &'static str,
        citation: &str,
        verdict: &'static str,
        label: &'static str,
        enabled: bool,
        cx: &mut Context<Self>,
    ) -> impl IntoElement + use<> {
        let citation = citation.to_owned();
        let icon = if matches!(verdict, "helpful" | "relevant") {
            IconName::ThumbsUp
        } else {
            IconName::ThumbsDown
        };
        workspace_button(
            icon_button(key, icon, label),
            format!("{key}-{citation}"),
            label,
            enabled && !citation.is_empty(),
            cx,
            move |this, _, cx| this.feedback(citation.clone(), verdict, cx),
        )
    }
}

/// Streaming answers use the standard GPUI glyph layout without walking every glyph
/// for a background pass when the text has no background.
struct StreamingAnswer(SharedString);

struct StreamingLayout {
    lines: Rc<RefCell<Vec<WrappedLine>>>,
    line_height: Pixels,
    align: TextAlign,
    background: bool,
}

impl IntoElement for StreamingAnswer {
    type Element = Self;

    fn into_element(self) -> Self {
        self
    }
}

impl Element for StreamingAnswer {
    type RequestLayoutState = StreamingLayout;
    type PrepaintState = ();

    fn id(&self) -> Option<ElementId> {
        None
    }

    fn source_location(&self) -> Option<&'static std::panic::Location<'static>> {
        None
    }

    fn request_layout(
        &mut self,
        _: Option<&GlobalElementId>,
        _: Option<&InspectorElementId>,
        window: &mut Window,
        _: &mut App,
    ) -> (LayoutId, StreamingLayout) {
        let style = window.text_style();
        let font_size = style.font_size.to_pixels(window.rem_size());
        let line_height = style
            .line_height
            .to_pixels(font_size.into(), window.rem_size());
        let text = self.0.clone();
        let run = style.to_run(text.len());
        let lines = Rc::new(RefCell::new(Vec::new()));
        let measured_lines = lines.clone();
        let mut last_measurement = None;
        let id = window.request_measured_layout(
            Default::default(),
            move |known, available, window, _| {
                let _span = crate::timing::span("Ask text layout");
                let wrap_width = if style.white_space == WhiteSpace::Normal {
                    known.width.or(match available.width {
                        AvailableSpace::Definite(width) => Some(width),
                        _ => None,
                    })
                } else {
                    None
                };
                if let Some((previous_width, size)) = last_measurement
                    && (wrap_width.is_none() || wrap_width == previous_width)
                {
                    return size;
                }
                let wrapped = window
                    .text_system()
                    .shape_text(
                        text.clone(),
                        font_size,
                        std::slice::from_ref(&run),
                        wrap_width,
                        style.line_clamp,
                    )
                    .unwrap_or_default();
                let mut size = Size::<Pixels>::default();
                for line in &wrapped {
                    let line_size = line.size(line_height);
                    size.height += line_size.height;
                    size.width = size.width.max(line_size.width).ceil();
                }
                *measured_lines.borrow_mut() = wrapped.into_vec();
                last_measurement = Some((wrap_width, size));
                size
            },
        );
        (
            id,
            StreamingLayout {
                lines,
                line_height,
                align: style.text_align,
                background: style.background_color.is_some(),
            },
        )
    }

    fn prepaint(
        &mut self,
        _: Option<&GlobalElementId>,
        _: Option<&InspectorElementId>,
        _: Bounds<Pixels>,
        _: &mut StreamingLayout,
        _: &mut Window,
        _: &mut App,
    ) {
    }

    fn paint(
        &mut self,
        _: Option<&GlobalElementId>,
        _: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        layout: &mut StreamingLayout,
        _: &mut (),
        window: &mut Window,
        cx: &mut App,
    ) {
        let _span = crate::timing::span("Ask text paint");
        let mut origin = bounds.origin;
        for line in layout.lines.borrow().iter() {
            if layout.background {
                let _ = line.paint_background(
                    origin,
                    layout.line_height,
                    layout.align,
                    Some(bounds),
                    window,
                    cx,
                );
            }
            let _ = line.paint(
                origin,
                layout.line_height,
                layout.align,
                Some(bounds),
                window,
                cx,
            );
            origin.y += line.size(layout.line_height).height;
        }
    }
}

fn workspace_button(
    button: Button,
    id: impl Into<String>,
    label: impl Into<String>,
    enabled: bool,
    cx: &Context<Workspace>,
    action: impl Fn(&mut Workspace, &mut Window, &mut Context<Workspace>) + Clone + 'static,
) -> AnyElement {
    let pointer_action = action.clone();
    let view = cx.entity().downgrade();
    accessibility::button(
        button
            .disabled(!enabled)
            .on_click(cx.listener(move |this, _, window, cx| pointer_action(this, window, cx))),
        id,
        label,
        enabled,
        move |window, cx| {
            let _ = view.update(cx, |this, cx| action(this, window, cx));
        },
    )
    .into_any_element()
}

fn dialog_option(
    id: impl Into<String>,
    label: impl Into<String>,
    selected: bool,
    enabled: bool,
    action: impl Fn(&mut Window, &mut gpui::App) + Clone + 'static,
) -> AnyElement {
    let id = id.into();
    let label = label.into();
    let button = dialog_option_button(&id, &label, selected, enabled, action.clone());
    let label = if selected {
        format!("{label}, selected")
    } else {
        label
    };
    accessibility::button(button, id, label, enabled, action).into_any_element()
}

fn dialog_check(
    id: impl Into<String>,
    label: impl Into<String>,
    checked: bool,
    enabled: bool,
    action: impl Fn(&mut Window, &mut gpui::App) + Clone + 'static,
) -> AnyElement {
    let id = id.into();
    let label = label.into();
    let button = dialog_option_button(&id, &label, checked, enabled, action.clone());
    accessibility::checkbox(button, id, label, enabled, checked, action).into_any_element()
}

fn dialog_option_button(
    id: &str,
    label: &str,
    selected: bool,
    enabled: bool,
    action: impl Fn(&mut Window, &mut gpui::App) + 'static,
) -> Button {
    Button::new(SharedString::from(id.to_owned()))
        .small()
        .ghost()
        .disabled(!enabled)
        .selected(selected)
        .w_full()
        .justify_start()
        .when(selected, |button| button.icon(IconName::Check))
        .label(label.to_owned())
        .on_click(move |_, window, cx| action(window, cx))
}

fn dialog_done(
    dialog: gpui_component::dialog::Dialog,
    label: &'static str,
) -> gpui_component::dialog::Dialog {
    dialog.close_button(false).footer(move |_, _, _, _| {
        vec![accessibility::button(
            Button::new("dialog-dismiss")
                .small()
                .outline()
                .label(label)
                .on_click(|_, window, cx| window.close_dialog(cx)),
            "dialog-dismiss",
            label,
            true,
            |window, cx| window.close_dialog(cx),
        )]
    })
}

fn notice(id: impl Into<String>, message: &str, error: bool, cx: &gpui::App) -> AnyElement {
    let color = if error {
        cx.theme().danger
    } else {
        cx.theme().warning
    };
    let content = div()
        .px_2()
        .py_1()
        .flex()
        .items_start()
        .gap_2()
        .text_xs()
        .text_color(cx.theme().muted_foreground)
        .child(
            Icon::new(IconName::TriangleAlert)
                .size(px(13.))
                .text_color(color),
        )
        .child(div().flex_1().child(message.to_owned()));
    accessibility::status(content, id, message, error).into_any_element()
}

fn quiet_button(id: &'static str, label: &'static str) -> Button {
    Button::new(id).small().ghost().label(label)
}

fn icon_button(id: &'static str, icon: IconName, label: &'static str) -> Button {
    Button::new(id).small().ghost().icon(icon).tooltip(label)
}

fn timing(id: impl Into<String>, ms: f64, suffix: &'static str, cx: &gpui::App) -> AnyElement {
    let label = if ms < 10. {
        format!("{ms:.2} ms{suffix}")
    } else if ms < 1000. {
        format!("{ms:.1} ms{suffix}")
    } else {
        format!("{:.2} s{suffix}", ms / 1000.)
    };
    accessibility::text(
        div()
            .text_xs()
            .font_family(cx.theme().mono_font_family.clone())
            .text_color(cx.theme().muted_foreground)
            .child(label.clone()),
        id,
        label,
    )
    .into_any_element()
}

pub(crate) fn safe_markdown(answer: &str) -> bool {
    use markdown::mdast::Node;

    fn safe(node: &Node) -> bool {
        (match node {
            Node::Html(_) | Node::Image(_) | Node::ImageReference(_) => false,
            Node::Link(link) => web_link(&link.url),
            Node::Definition(definition) => web_link(&definition.url),
            _ => true,
        }) && node
            .children()
            .is_none_or(|children| children.iter().all(safe))
    }

    fn web_link(value: &str) -> bool {
        Url::parse(value).is_ok_and(|url| matches!(url.scheme(), "https" | "http"))
    }

    markdown::to_mdast(answer, &markdown::ParseOptions::gfm()).is_ok_and(|node| safe(&node))
}

fn selectable_excerpt(excerpt: &str, window: &mut Window, cx: &mut gpui::App) -> AnyElement {
    let escaped = excerpt
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('\n', "<br>");
    TextView::html("captured-excerpt", format!("<p>{escaped}</p>"), window, cx)
        .selectable(true)
        .into_any_element()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn captured_evidence_can_open_only_expected_source_links() {
        assert!(source_url(&json!({"sourceUrl": "ragrep://record"})).is_some());
        assert!(source_url(&json!({"sourceUrl": "https://example.test/item"})).is_some());
        assert!(source_url(&json!({"sourceUrl": "javascript:alert(1)"})).is_none());
        assert!(source_url(&json!({"sourceUrl": "x-apple.systempreferences:privacy"})).is_none());
    }

    #[test]
    fn answer_markdown_limits_links_and_embedded_resources() {
        assert!(safe_markdown(
            "**Evidence** and a [link](https://example.test)"
        ));
        assert!(!safe_markdown(
            "![tracking image](https://example.test/pixel.png)"
        ));
        assert!(!safe_markdown("[Unsafe](file:///private/tmp/data)"));
        assert!(!safe_markdown(
            "[Unsafe][ref]\n\n[ref]: x-apple.systempreferences:privacy"
        ));
        assert!(!safe_markdown(
            r#"<img src="https://example.test/pixel.png">"#
        ));
    }
}
