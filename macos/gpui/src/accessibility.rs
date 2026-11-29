//! Native accessibility nodes for the controls painted by GPUI's custom view.

use std::{
    cell::RefCell,
    collections::{HashMap, HashSet},
    ptr::NonNull,
    rc::{Rc, Weak},
};

use block2::RcBlock;
use gpui::{
    AnyElement, App, AsyncWindowContext, Bounds, Element, ElementId, Entity, Focusable,
    GlobalElementId, InspectorElementId, IntoElement, LayoutId, Pixels, Window, px,
};
use gpui_component::input::InputState;
use objc2::{
    DefinedClass, MainThreadMarker, MainThreadOnly, define_class, msg_send,
    rc::Retained,
    runtime::{AnyObject, ProtocolObject},
};
use objc2_app_kit::{
    NSAccessibility, NSAccessibilityAnnouncementKey,
    NSAccessibilityAnnouncementRequestedNotification, NSAccessibilityButtonRole,
    NSAccessibilityCheckBoxRole, NSAccessibilityElement,
    NSAccessibilityFocusedUIElementChangedNotification, NSAccessibilityGroupRole,
    NSAccessibilityLayoutChangedNotification, NSAccessibilityPostNotification,
    NSAccessibilityPostNotificationWithUserInfo, NSAccessibilityPriorityKey,
    NSAccessibilityPriorityLevel, NSAccessibilitySecureTextFieldSubrole,
    NSAccessibilityStaticTextRole, NSAccessibilityTextFieldRole,
    NSAccessibilityValueChangedNotification, NSApplication, NSView,
    NSWindowDidResignKeyNotification,
};
use objc2_foundation::{
    NSArray, NSDictionary, NSNotification, NSNotificationCenter, NSNumber, NSObjectProtocol,
    NSPoint, NSRect, NSSize, NSString, ns_string,
};
use raw_window_handle::{HasWindowHandle, RawWindowHandle};

use crate::timing;

type Action = Rc<dyn Fn(&mut Window, &mut App)>;
type SetValue = Rc<dyn Fn(String, &mut Window, &mut App)>;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Role {
    Button,
    Checkbox,
    Input { secure: bool },
    Text,
    Status { urgent: bool },
}

struct Control {
    id: String,
    label: String,
    role: Role,
    enabled: bool,
    action: Option<Action>,
    input: Option<Entity<InputState>>,
    checked: bool,
}

#[derive(PartialEq)]
struct Presentation {
    label: String,
    role: Role,
    enabled: bool,
    value: Option<String>,
    checked: bool,
    focused: bool,
    frame: NSRect,
}

struct PaintedControl {
    id: String,
    presentation: Presentation,
    action: Option<Action>,
    set_value: Option<SetValue>,
}

struct NativeState {
    window: AsyncWindowContext,
    presentation: Presentation,
    action: Option<Action>,
    set_value: Option<SetValue>,
}

type NativeActions = Rc<RefCell<Option<NativeState>>>;

define_class!(
    #[unsafe(super(NSAccessibilityElement))]
    #[name = "RagrepAccessibleControl"]
    #[thread_kind = MainThreadOnly]
    #[ivars = NativeActions]
    struct NativeControl;

    impl NativeControl {
        #[unsafe(method(accessibilityPerformPress))]
        fn perform_press(&self) -> bool {
            self.queue_press()
        }

        #[unsafe(method(setAccessibilityFocused:))]
        fn focus(&self, focused: bool) {
            if focused && self.ivars().borrow().as_ref().is_some_and(|state| matches!(state.presentation.role, Role::Input { .. })) {
                self.queue_press();
            }
        }

        #[unsafe(method(isAccessibilityFocused))]
        fn is_focused(&self) -> bool {
            self.ivars().borrow().as_ref().is_some_and(|state| state.presentation.focused)
        }

        #[unsafe(method_id(accessibilityValue))]
        fn value(&self) -> Option<Retained<AnyObject>> {
            self.current_value()
        }

        #[unsafe(method(setAccessibilityValue:))]
        fn set_value(&self, value: Option<&AnyObject>) {
            let Some(value) = value.and_then(|value| value.downcast_ref::<NSString>()) else {
                return;
            };
            let state = self.ivars().borrow();
            let Some(state) = state.as_ref().filter(|state| state.presentation.enabled && state.set_value.is_some()) else {
                return;
            };
            let value = value.to_string();
            let label = state.presentation.label.clone();
            let role = state.presentation.role;
            let actions = self.ivars().clone();
            state.window.spawn(async move |cx| {
                let action = actions.borrow().as_ref().filter(|state| state.presentation.enabled && state.presentation.label == label && state.presentation.role == role).and_then(|state| state.set_value.clone());
                if let Some(action) = action {
                    let _ = cx.update(|window, cx| action(value, window, cx));
                }
            }).detach();
        }
    }
);

impl NativeControl {
    fn queue_press(&self) -> bool {
        let state = self.ivars().borrow();
        let Some(state) = state
            .as_ref()
            .filter(|state| state.presentation.enabled && state.action.is_some())
        else {
            return false;
        };
        let label = state.presentation.label.clone();
        let role = state.presentation.role;
        let actions = self.ivars().clone();
        state
            .window
            .spawn(async move |cx| {
                let action = actions
                    .borrow()
                    .as_ref()
                    .filter(|state| {
                        state.presentation.enabled
                            && state.presentation.label == label
                            && state.presentation.role == role
                    })
                    .and_then(|state| state.action.clone());
                if let Some(action) = action {
                    let _ = cx.update(|window, cx| action(window, cx));
                }
            })
            .detach();
        true
    }

    fn current_value(&self) -> Option<Retained<AnyObject>> {
        let state = self.ivars().borrow();
        let value = &state.as_ref()?.presentation;
        if value.role == Role::Checkbox {
            return Some(
                NSNumber::new_bool(value.checked)
                    .into_super()
                    .into_super()
                    .into_super(),
            );
        }
        value
            .value
            .as_ref()
            .map(|value| NSString::from_str(value).into_super().into_super())
    }
}

#[derive(Clone, Default)]
pub(crate) struct Tree(Rc<RefCell<TreeState>>);

#[derive(Default)]
struct TreeState {
    order: Vec<String>,
    nodes: HashMap<String, Retained<NativeControl>>,
    focused: Option<Retained<NativeControl>>,
    focus_observer: Option<FocusObserver>,
    initialized: bool,
}

struct FocusObserver {
    center: Retained<NSNotificationCenter>,
    token: Retained<ProtocolObject<dyn NSObjectProtocol>>,
}

impl Drop for FocusObserver {
    fn drop(&mut self) {
        unsafe { self.center.removeObserver(self.token.as_ref()) };
    }
}

impl Drop for TreeState {
    fn drop(&mut self) {
        if let Some(mtm) = MainThreadMarker::new() {
            clear_application_focus(self.focused.as_deref(), mtm);
        }
        for node in self.nodes.values() {
            node.ivars().borrow_mut().take();
        }
    }
}

thread_local! {
    static PAINTED: RefCell<Option<Vec<PaintedControl>>> = const { RefCell::new(None) };
}

impl Tree {
    fn sync(&self, items: Vec<PaintedControl>, window: &mut Window, cx: &App) {
        let Ok(handle) = HasWindowHandle::window_handle(window) else {
            return;
        };
        let RawWindowHandle::AppKit(handle) = handle.as_raw() else {
            return;
        };
        let Some(mtm) = MainThreadMarker::new() else {
            return;
        };
        // GPUI vends its live content NSView for the lifetime of the window borrow.
        let view = unsafe { handle.ns_view.cast::<NSView>().as_ref() };
        let mut tree = self.0.borrow_mut();
        let order = items.iter().map(|item| item.id.clone()).collect::<Vec<_>>();
        let order_changed = order != tree.order || !tree.initialized;
        if !tree.initialized {
            unsafe {
                view.setAccessibilityElement(true);
                view.setAccessibilityRole(Some(NSAccessibilityGroupRole));
                view.setAccessibilityLabel(Some(ns_string!("Ragrep workspace")));
            }
            tree.initialized = true;
        }
        if tree.focus_observer.is_none() {
            tree.focus_observer = observe_key_resignation(view, Rc::downgrade(&self.0));
        }
        if order_changed {
            let visible = order.iter().collect::<HashSet<_>>();
            tree.nodes.retain(|id, node| {
                let keep = visible.contains(id);
                if !keep {
                    node.ivars().borrow_mut().take();
                }
                keep
            });
        }
        let window_context = window.to_async(cx);
        let mut focused = None;
        let is_key = view.window().is_some_and(|window| window.isKeyWindow());
        for mut item in items {
            if !view.isFlipped() {
                item.presentation.frame.origin.y = view.bounds().size.height
                    - item.presentation.frame.origin.y
                    - item.presentation.frame.size.height;
            }
            let node = tree.nodes.entry(item.id.clone()).or_insert_with(|| {
                let node = NativeControl::alloc(mtm).set_ivars(Rc::new(RefCell::new(None)));
                let node: Retained<NativeControl> = unsafe { msg_send![super(node), init] };
                unsafe {
                    node.setAccessibilityElement(true);
                    node.setAccessibilityParent(Some(view.as_ref()));
                    node.setAccessibilityIdentifier(Some(&NSString::from_str(&item.id)));
                }
                node
            });
            let previous = node
                .ivars()
                .borrow_mut()
                .take()
                .map(|state| state.presentation);
            let previous = previous.as_ref();
            let current = &item.presentation;
            if previous.is_none_or(|previous| previous.label != current.label) {
                node.setAccessibilityLabel(Some(&NSString::from_str(&current.label)));
            }
            if previous.is_none_or(|previous| previous.role != current.role) {
                unsafe {
                    node.setAccessibilityRole(Some(match current.role {
                        Role::Button => NSAccessibilityButtonRole,
                        Role::Checkbox => NSAccessibilityCheckBoxRole,
                        Role::Input { .. } => NSAccessibilityTextFieldRole,
                        Role::Text | Role::Status { .. } => NSAccessibilityStaticTextRole,
                    }));
                    node.setAccessibilitySubrole(match current.role {
                        Role::Input { secure: true } => Some(NSAccessibilitySecureTextFieldSubrole),
                        _ => None,
                    });
                }
            }
            if previous.is_none_or(|previous| previous.frame != current.frame) {
                node.setAccessibilityFrameInParentSpace(current.frame);
            }
            if previous.is_none_or(|previous| previous.enabled != current.enabled) {
                node.setAccessibilityEnabled(current.enabled);
            }
            if is_key && current.focused {
                focused = Some(node.clone());
            }
            let value_changed = previous.is_some_and(|previous| {
                previous.checked != current.checked || previous.value != current.value
            });
            let announcement = match current.role {
                Role::Status { urgent }
                    if is_key
                        && !current.label.is_empty()
                        && previous.is_none_or(|previous| previous.label != current.label) =>
                {
                    Some((current.label.clone(), urgent))
                }
                _ => None,
            };
            *node.ivars().borrow_mut() = Some(NativeState {
                window: window_context.clone(),
                presentation: item.presentation,
                action: item.action,
                set_value: item.set_value,
            });
            if value_changed {
                unsafe {
                    NSAccessibilityPostNotification(
                        node.as_ref(),
                        NSAccessibilityValueChangedNotification,
                    )
                };
            }
            if let Some((message, urgent)) = announcement {
                let message = NSString::from_str(&message);
                let priority = NSNumber::new_isize(if urgent {
                    NSAccessibilityPriorityLevel::High.0
                } else {
                    NSAccessibilityPriorityLevel::Low.0
                });
                let user_info = unsafe {
                    NSDictionary::from_slices(
                        &[NSAccessibilityAnnouncementKey, NSAccessibilityPriorityKey],
                        &[
                            message.as_ref() as &AnyObject,
                            priority.as_ref() as &AnyObject,
                        ],
                    )
                };
                unsafe {
                    NSAccessibilityPostNotificationWithUserInfo(
                        view.as_ref(),
                        NSAccessibilityAnnouncementRequestedNotification,
                        Some(&user_info),
                    );
                }
            }
        }
        if order_changed {
            let children: Vec<Retained<AnyObject>> = order
                .iter()
                .filter_map(|id| tree.nodes.get(id))
                .map(|node| node.clone().into_super().into_super().into_super())
                .collect();
            unsafe {
                view.setAccessibilityChildren(Some(&NSArray::from_retained_slice(&children)));
                NSAccessibilityPostNotification(
                    view.as_ref(),
                    NSAccessibilityLayoutChangedNotification,
                );
            };
            tree.order = order;
        }
        let focused_node = focused.as_deref().map(|node| node.as_ref() as &AnyObject);
        let previous_node = tree
            .focused
            .as_deref()
            .map(|node| node.as_ref() as &AnyObject);
        if focused_node.map(std::ptr::from_ref) != previous_node.map(std::ptr::from_ref) {
            if let Some(node) = focused_node {
                unsafe {
                    NSApplication::sharedApplication(mtm)
                        .setAccessibilityApplicationFocusedUIElement(Some(node));
                    NSAccessibilityPostNotification(
                        node,
                        NSAccessibilityFocusedUIElementChangedNotification,
                    );
                }
            } else {
                clear_application_focus(tree.focused.as_deref(), mtm);
            }
            tree.focused = focused;
        }
    }
}

fn observe_key_resignation(view: &NSView, tree: Weak<RefCell<TreeState>>) -> Option<FocusObserver> {
    let window = view.window()?;
    let center = NSNotificationCenter::defaultCenter();
    let handler = RcBlock::new(move |_: NonNull<NSNotification>| {
        if let Some(mtm) = MainThreadMarker::new()
            && let Some(tree) = tree.upgrade()
            && let Ok(mut tree) = tree.try_borrow_mut()
        {
            clear_application_focus(tree.focused.take().as_deref(), mtm);
        }
    });
    // Native pickers can become key without scheduling another GPUI paint.
    let token = unsafe {
        center.addObserverForName_object_queue_usingBlock(
            Some(NSWindowDidResignKeyNotification),
            Some(window.as_ref()),
            None,
            &handler,
        )
    };
    Some(FocusObserver { center, token })
}

fn clear_application_focus(previous: Option<&NativeControl>, mtm: MainThreadMarker) {
    let Some(previous) = previous else { return };
    let application = NSApplication::sharedApplication(mtm);
    if application
        .accessibilityApplicationFocusedUIElement()
        .is_some_and(|focused| std::ptr::eq(&*focused, previous.as_ref()))
    {
        // Clear only Ragrep's virtual focus. A native panel may now own focus.
        unsafe { application.setAccessibilityApplicationFocusedUIElement(None) };
    }
}

pub(crate) fn tree(child: impl IntoElement, tree: Tree) -> impl IntoElement {
    Accessible {
        child: child.into_any_element(),
        tree: Some(tree),
        control: None,
        modal: false,
    }
}

pub(crate) fn modal(child: impl IntoElement) -> impl IntoElement {
    Accessible {
        child: child.into_any_element(),
        tree: None,
        control: None,
        modal: true,
    }
}

pub(crate) fn button(
    child: impl IntoElement,
    id: impl Into<String>,
    label: impl Into<String>,
    enabled: bool,
    action: impl Fn(&mut Window, &mut App) + 'static,
) -> impl IntoElement {
    control(
        child,
        Control {
            id: id.into(),
            label: label.into(),
            role: Role::Button,
            enabled,
            action: Some(Rc::new(action)),
            input: None,
            checked: false,
        },
    )
}

pub(crate) fn checkbox(
    child: impl IntoElement,
    id: impl Into<String>,
    label: impl Into<String>,
    enabled: bool,
    checked: bool,
    action: impl Fn(&mut Window, &mut App) + 'static,
) -> impl IntoElement {
    control(
        child,
        Control {
            id: id.into(),
            label: label.into(),
            role: Role::Checkbox,
            enabled,
            action: Some(Rc::new(action)),
            input: None,
            checked,
        },
    )
}

pub(crate) fn input(
    child: impl IntoElement,
    id: impl Into<String>,
    label: impl Into<String>,
    state: Entity<InputState>,
    secure: bool,
) -> impl IntoElement {
    input_enabled(child, id, label, state, secure, true)
}

pub(crate) fn input_enabled(
    child: impl IntoElement,
    id: impl Into<String>,
    label: impl Into<String>,
    state: Entity<InputState>,
    secure: bool,
    enabled: bool,
) -> impl IntoElement {
    control(
        child,
        Control {
            id: id.into(),
            label: label.into(),
            role: Role::Input { secure },
            enabled,
            action: None,
            input: Some(state),
            checked: false,
        },
    )
}

pub(crate) fn text(
    child: impl IntoElement,
    id: impl Into<String>,
    label: impl Into<String>,
) -> impl IntoElement {
    control(
        child,
        Control {
            id: id.into(),
            label: label.into(),
            role: Role::Text,
            enabled: true,
            action: None,
            input: None,
            checked: false,
        },
    )
}

pub(crate) fn status(
    child: impl IntoElement,
    id: impl Into<String>,
    label: impl Into<String>,
    urgent: bool,
) -> impl IntoElement {
    control(
        child,
        Control {
            id: id.into(),
            label: label.into(),
            role: Role::Status { urgent },
            enabled: true,
            action: None,
            input: None,
            checked: false,
        },
    )
}

fn control(child: impl IntoElement, control: Control) -> Accessible {
    Accessible {
        child: child.into_any_element(),
        tree: None,
        control: Some(control),
        modal: false,
    }
}

struct Accessible {
    child: AnyElement,
    tree: Option<Tree>,
    control: Option<Control>,
    modal: bool,
}

impl IntoElement for Accessible {
    type Element = Self;
    fn into_element(self) -> Self {
        self
    }
}

impl Element for Accessible {
    type RequestLayoutState = Option<timing::Span>;
    type PrepaintState = bool;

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
        cx: &mut App,
    ) -> (LayoutId, Self::RequestLayoutState) {
        let span = self
            .tree
            .as_ref()
            .map(|_| timing::span("Workspace layout and paint"));
        (self.child.request_layout(window, cx), span)
    }

    fn prepaint(
        &mut self,
        _: Option<&GlobalElementId>,
        _: Option<&InspectorElementId>,
        _: Bounds<Pixels>,
        _: &mut Self::RequestLayoutState,
        window: &mut Window,
        cx: &mut App,
    ) -> bool {
        self.child.prepaint(window, cx).is_some()
    }

    fn paint(
        &mut self,
        _: Option<&GlobalElementId>,
        _: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        span: &mut Self::RequestLayoutState,
        focused: &mut bool,
        window: &mut Window,
        cx: &mut App,
    ) {
        if let Some(tree) = &self.tree {
            let previous = PAINTED.replace(Some(Vec::new()));
            self.child.paint(window, cx);
            let items = PAINTED.replace(previous).unwrap_or_default();
            {
                let _span = timing::span("AppKit accessibility sync");
                tree.sync(items, window, cx);
            }
            drop(span.take());
            timing::frame_complete();
            return;
        }
        if self.modal {
            PAINTED.with_borrow_mut(|items| {
                if let Some(items) = items {
                    items.clear();
                }
            });
        }
        if let Some(control) = self.control.take() {
            let visible = bounds.intersect(&window.content_mask().bounds);
            if visible.size.width > px(0.) && visible.size.height > px(0.) {
                PAINTED.with_borrow_mut(|items| {
                    if let Some(items) = items {
                        items.push(control.painted(visible, window, cx, *focused));
                    }
                });
            }
        }
        self.child.paint(window, cx);
    }
}

impl Control {
    fn painted(
        self,
        bounds: Bounds<Pixels>,
        window: &Window,
        cx: &App,
        mut focused: bool,
    ) -> PaintedControl {
        let mut action = self.action;
        let mut set_value: Option<SetValue> = None;
        let mut value = None;
        if let Some(input) = self.input {
            let state = input.read(cx);
            focused = state.focus_handle(cx).is_focused(window);
            if self.role == (Role::Input { secure: false }) {
                value = Some(state.value().to_string());
            }
            let weak = input.downgrade();
            action = Some(Rc::new(move |window, cx| {
                let _ = weak.update(cx, |state, cx| state.focus(window, cx));
            }));
            let weak = input.downgrade();
            set_value = Some(Rc::new(move |value, window, cx| {
                let _ = weak.update(cx, |state, cx| state.set_value(value, window, cx));
            }));
        }
        PaintedControl {
            id: self.id,
            presentation: Presentation {
                label: self.label,
                role: self.role,
                enabled: self.enabled,
                value,
                checked: self.checked,
                focused,
                frame: NSRect::new(
                    NSPoint::new(bounds.origin.x.into(), bounds.origin.y.into()),
                    NSSize::new(bounds.size.width.into(), bounds.size.height.into()),
                ),
            },
            action,
            set_value,
        }
    }
}
