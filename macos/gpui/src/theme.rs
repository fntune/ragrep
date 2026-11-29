use std::ptr::NonNull;

use block2::RcBlock;
use gpui::{App, Hsla, Window, WindowBackgroundAppearance, px, rgb};
use gpui_component::Theme;
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_app_kit::{NSWorkspace, NSWorkspaceAccessibilityDisplayOptionsDidChangeNotification};
use objc2_foundation::{NSNotification, NSNotificationCenter, NSObjectProtocol};

struct DisplayObserver {
    center: Retained<NSNotificationCenter>,
    token: Retained<ProtocolObject<dyn NSObjectProtocol>>,
}

impl Drop for DisplayObserver {
    fn drop(&mut self) {
        // The token was created by this notification center and stays retained until removal.
        let token: &ProtocolObject<dyn NSObjectProtocol> = &self.token;
        unsafe { self.center.removeObserver(token.as_ref()) };
    }
}

pub fn init(cx: &mut App) {
    apply_palette(cx);

    let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
    let handler = RcBlock::new(move |_: NonNull<NSNotification>| {
        let _ = sender.send(());
    });
    let center = NSWorkspace::sharedWorkspace().notificationCenter();
    // The callback only sends a message; all AppKit and GPUI changes run on the UI thread.
    let token = unsafe {
        center.addObserverForName_object_queue_usingBlock(
            Some(NSWorkspaceAccessibilityDisplayOptionsDidChangeNotification),
            None,
            None,
            &handler,
        )
    };
    let observer = DisplayObserver { center, token };
    cx.spawn(async move |cx| {
        let _observer = observer;
        while receiver.recv().await.is_some() {
            let _ = cx.update(|cx| {
                apply_palette(cx);
                let background = window_background();
                for handle in cx.windows() {
                    let _ = handle.update(cx, |_, window, _| {
                        window.set_background_appearance(background);
                        window.refresh();
                    });
                }
            });
        }
    })
    .detach();
}

pub fn observe_appearance(window: &Window) {
    window
        .observe_window_appearance(|window, cx| {
            Theme::sync_system_appearance(Some(window), cx);
            apply_palette(cx);
            cx.refresh_windows();
        })
        .detach();
}

pub fn window_background() -> WindowBackgroundAppearance {
    if reduce_transparency() {
        WindowBackgroundAppearance::Opaque
    } else {
        WindowBackgroundAppearance::Blurred
    }
}

fn reduce_transparency() -> bool {
    NSWorkspace::sharedWorkspace().accessibilityDisplayShouldReduceTransparency()
}

fn tint(color: u32, opacity: f32) -> Hsla {
    Hsla::from(rgb(color)).opacity(opacity)
}

fn apply_palette(cx: &mut App) {
    let opaque = reduce_transparency();
    let theme = Theme::global_mut(cx);
    theme.radius = px(6.);
    theme.radius_lg = px(10.);
    if theme.is_dark() {
        // Root paints this tint once over GPUI's native blurred window. Child panes add
        // only a light overlay so the desktop remains visible through the whole shell.
        theme.background = rgb(0x17191e).into();
        if !opaque {
            theme.background = theme.background.opacity(0.76);
        }
        theme.foreground = rgb(0xf2f3f6).into();
        theme.muted_foreground = rgb(0xbcc0ca).into();
        // GPUI's Metal renderer adds quad alpha, so pane overlays must stay light
        // enough that they do not make the translucent root fully opaque.
        theme.sidebar = tint(0x111318, 0.05);
        theme.secondary = tint(0xffffff, 0.055);
        theme.secondary_hover = tint(0xffffff, 0.10);
        theme.secondary_active = tint(0xffffff, 0.14);
        theme.accent = tint(0xffffff, 0.09);
        theme.border = tint(0xffffff, 0.10);
        theme.input = tint(0xffffff, 0.17);
        theme.popover = rgb(0x24262c).into();
        theme.primary = rgb(0xc3cfe9).into();
        theme.primary_hover = rgb(0xd7dff0).into();
        theme.primary_active = rgb(0xacbddf).into();
        theme.primary_foreground = rgb(0x202632).into();
        theme.ring = rgb(0xa7bde7).into();
        theme.success = rgb(0x9bcbb0).into();
        theme.warning = rgb(0xe0bd8e).into();
        theme.danger = rgb(0xedaaa7).into();
        theme.danger_hover = rgb(0xf3bcba).into();
        theme.danger_active = rgb(0xe49a97).into();
        theme.danger_foreground = rgb(0x391c1d).into();
        theme.link = rgb(0xb7cbef).into();
        theme.selection = theme.primary.opacity(0.22);
    } else {
        theme.background = rgb(0xf2f3f5).into();
        if !opaque {
            theme.background = theme.background.opacity(0.80);
        }
        theme.foreground = rgb(0x252831).into();
        theme.muted_foreground = rgb(0x5b606c).into();
        theme.sidebar = tint(0xffffff, 0.04);
        theme.secondary = tint(0x17191e, 0.04);
        theme.secondary_hover = tint(0x17191e, 0.07);
        theme.secondary_active = tint(0x17191e, 0.11);
        theme.accent = tint(0x17191e, 0.065);
        theme.border = tint(0x17191e, 0.12);
        theme.input = tint(0x17191e, 0.22);
        theme.popover = rgb(0xfafbfc).into();
        theme.primary = rgb(0x485c86).into();
        theme.primary_hover = rgb(0x3b4f79).into();
        theme.primary_active = rgb(0x304268).into();
        theme.primary_foreground = rgb(0xf8faff).into();
        theme.ring = rgb(0x6681b3).into();
        theme.success = rgb(0x347751).into();
        theme.warning = rgb(0x8a5c24).into();
        theme.danger = rgb(0xaa4549).into();
        theme.danger_hover = rgb(0x943a3f).into();
        theme.danger_active = rgb(0x7e3036).into();
        theme.danger_foreground = rgb(0xffffff).into();
        theme.link = rgb(0x355e99).into();
        theme.selection = theme.primary.opacity(0.16);
    }
    theme.secondary_foreground = theme.foreground;
    theme.accent_foreground = theme.foreground;
    theme.popover_foreground = theme.foreground;
    theme.sidebar_foreground = theme.foreground;
    theme.sidebar_border = theme.border;
    theme.sidebar_accent = theme.accent;
    theme.sidebar_accent_foreground = theme.foreground;
    theme.sidebar_primary = theme.primary;
    theme.sidebar_primary_foreground = theme.primary_foreground;
    theme.title_bar = theme.secondary;
    theme.title_bar_border = theme.border;
    theme.caret = theme.foreground;
    theme.muted = theme.secondary_active;
    theme.link_hover = theme.link;
    theme.link_active = theme.link;
    theme.list = theme.secondary;
    theme.list_hover = theme.accent;
    theme.list_active = theme.accent;
    theme.list_active_border = theme.border;
    theme.scrollbar = theme.transparent;
    theme.scrollbar_thumb = theme.muted_foreground.opacity(0.22);
    theme.scrollbar_thumb_hover = theme.muted_foreground.opacity(0.36);
}
