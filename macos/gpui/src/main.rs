mod accessibility;
mod client;
mod settings;
mod sources;
mod theme;
mod timing;
mod view;
mod workspace;

use gpui::{
    App, AppContext as _, Application, Bounds, Context, Entity, IntoElement, KeyBinding, Menu,
    MenuItem, ParentElement as _, Render, Styled as _, TitlebarOptions, Window, WindowBounds,
    WindowHandle, WindowOptions, actions, div, point, px, size,
};
use gpui_component::Root;
use gpui_component_assets::Assets;
use workspace::Workspace;

actions!(
    ragrep,
    [
        Quit,
        Search,
        Ask,
        ShowSettings,
        NewConversation,
        Submit,
        Stop,
        CloseInspector,
        SearchNext,
        SearchPrevious,
        SearchOpen,
        EvidenceNext,
        EvidencePrevious
    ]
);

fn main() {
    timing::init();
    let application = Application::new().with_assets(Assets);
    let (links, mut incoming) = tokio::sync::mpsc::unbounded_channel();
    application.on_open_urls(move |urls| {
        for url in urls {
            let _ = links.send(url);
        }
    });
    application.on_reopen(|cx| {
        if cx.windows().is_empty() {
            open_window(cx);
        }
        cx.activate(true);
    });
    application.run(move |cx| {
        gpui_component::init(cx);
        theme::init(cx);
        cx.on_action(|_: &Quit, cx| cx.quit());
        cx.bind_keys([
            KeyBinding::new("cmd-q", Quit, None),
            KeyBinding::new("cmd-k", Search, None),
            KeyBinding::new("cmd-shift-k", Ask, None),
            KeyBinding::new("cmd-,", ShowSettings, None),
            KeyBinding::new("cmd-n", NewConversation, None),
            KeyBinding::new("cmd-enter", Submit, Some("RagrepWorkspace")),
            KeyBinding::new("cmd-.", Stop, Some("RagrepWorkspace")),
            KeyBinding::new("escape", CloseInspector, Some("RagrepWorkspace")),
            KeyBinding::new(
                "down",
                SearchNext,
                Some("RagrepWorkspace > RagrepSearchInput"),
            ),
            KeyBinding::new(
                "up",
                SearchPrevious,
                Some("RagrepWorkspace > RagrepSearchInput"),
            ),
            KeyBinding::new("down", SearchNext, Some("RagrepResults")),
            KeyBinding::new("up", SearchPrevious, Some("RagrepResults")),
            KeyBinding::new("enter", SearchOpen, Some("RagrepResults")),
            KeyBinding::new("tab", EvidenceNext, Some("RagrepEvidenceOverlay")),
            KeyBinding::new("shift-tab", EvidencePrevious, Some("RagrepEvidenceOverlay")),
        ]);
        cx.set_menus(vec![
            Menu {
                name: "Ragrep".into(),
                items: vec![
                    MenuItem::action("Settings…", ShowSettings),
                    MenuItem::separator(),
                    MenuItem::action("Quit Ragrep", Quit),
                ],
            },
            Menu {
                name: "Workspace".into(),
                items: vec![
                    MenuItem::action("Search", Search),
                    MenuItem::action("Ask Ragrep", Ask),
                    MenuItem::action("New conversation", NewConversation),
                ],
            },
        ]);
        open_window(cx);
        cx.activate(true);
        cx.spawn(async move |cx| {
            while let Some(link) = incoming.recv().await {
                let _ = cx.update(|cx| {
                    let window = cx
                        .windows()
                        .iter()
                        .find_map(|handle| handle.downcast::<Root>())
                        .or_else(|| open_window(cx));
                    if let Some(window) = window {
                        let _ = window.update(cx, |root, window, cx| {
                            if let Ok(desktop) = root.view().clone().downcast::<Desktop>() {
                                let workspace = desktop.read(cx).workspace.clone();
                                workspace.update(cx, |view, cx| view.open_route(&link, window, cx));
                            }
                            window.activate_window();
                        });
                    }
                });
            }
        })
        .detach();
    });
}

struct Desktop {
    workspace: Entity<Workspace>,
    accessibility: accessibility::Tree,
}

impl Render for Desktop {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        // Dialog builders can read Workspace, so build the overlay before that
        // entity enters its render lease.
        let dialogs = Root::render_dialog_layer(window, cx).map(accessibility::modal);
        accessibility::tree(
            div()
                .relative()
                .size_full()
                .child(self.workspace.clone())
                .children(dialogs),
            self.accessibility.clone(),
        )
    }
}

fn open_window(cx: &mut App) -> Option<WindowHandle<Root>> {
    let bounds = Bounds::centered(None, size(px(1120.), px(740.)), cx);
    match cx.open_window(
        WindowOptions {
            window_bounds: Some(WindowBounds::Windowed(bounds)),
            titlebar: Some(TitlebarOptions {
                title: Some("Ragrep".into()),
                appears_transparent: true,
                traffic_light_position: Some(point(px(16.), px(17.))),
            }),
            window_min_size: Some(size(px(900.), px(620.))),
            window_background: theme::window_background(),
            ..Default::default()
        },
        |window, cx| {
            theme::observe_appearance(window);
            let workspace = cx.new(|cx| {
                let mut view = Workspace::new(window, cx);
                view.connect(window, cx);
                view
            });
            let view = cx.new(|_| Desktop {
                workspace,
                accessibility: accessibility::Tree::default(),
            });
            cx.new(|cx| Root::new(view, window, cx))
        },
    ) {
        Ok(window) => Some(window),
        Err(error) => {
            eprintln!("Could not open Ragrep: {error}");
            None
        }
    }
}
