use anyhow::{Context, Result};
use block2::DynBlock;
use objc2::{
    DefinedClass, MainThreadMarker, MainThreadOnly, define_class, msg_send,
    rc::{Retained, autoreleasepool},
    runtime::{AnyObject, ProtocolObject, Sel},
    sel,
};
use objc2_app_kit::{
    NSApplication, NSApplicationActivationPolicy, NSApplicationDelegate, NSMenu, NSMenuItem,
    NSStatusBar, NSUserActivityRestoring, NSVariableStatusItemLength, NSWorkspace,
    NSWorkspaceOpenConfiguration,
};
use objc2_core_spotlight::{CSSearchableItemActionType, CSSearchableItemActivityIdentifier};
use objc2_foundation::{
    NSArray, NSBundle, NSDictionary, NSFileManager, NSNotification, NSObject, NSObjectProtocol,
    NSRunLoop, NSRunLoopCommonModes, NSString, NSTimer, NSURL, NSUserActivity, ns_string,
};
use std::{cell::RefCell, path::PathBuf, ptr::NonNull, sync::atomic::Ordering};

mod credentials;
mod models;
mod platform;
mod runtime;
mod spotlight;

use self::runtime::Runtime;

struct DelegateState {
    runtime: RefCell<Runtime>,
    status_item: Retained<NSMenuItem>,
    root: PathBuf,
    app: PathBuf,
}

define_class!(
    #[unsafe(super(NSObject))]
    #[name = "RagrepHostDelegate"]
    #[thread_kind = MainThreadOnly]
    #[ivars = DelegateState]
    struct Delegate;

    unsafe impl NSObjectProtocol for Delegate {}

    unsafe impl NSApplicationDelegate for Delegate {
        #[unsafe(method(applicationWillTerminate:))]
        fn application_will_terminate(&self, _notification: &NSNotification) {
            self.ivars().runtime.borrow_mut().stop();
        }

        #[unsafe(method(application:continueUserActivity:restorationHandler:))]
        fn continue_activity(
            &self,
            _application: &NSApplication,
            activity: &NSUserActivity,
            _handler: &DynBlock<dyn Fn(NonNull<NSArray<ProtocolObject<dyn NSUserActivityRestoring>>>)>,
        ) -> bool {
            if &*activity.activityType() != unsafe { CSSearchableItemActionType } {
                return false.into();
            }
            let Some(identifier) = activity.userInfo()
                .and_then(|info| info.objectForKey(unsafe { CSSearchableItemActivityIdentifier }))
                .and_then(|item| item.downcast::<NSString>().ok())
            else {
                return false.into();
            };
            let Some(link) = spotlight::resolve(&self.ivars().root, &identifier.to_string()) else {
                return false.into();
            };
            self.open_app(Some(&link));
            true
        }
    }

    impl Delegate {
        #[unsafe(method(openRagrep:))]
        fn open_ragrep(&self, _sender: &AnyObject) {
            self.open_app(None);
        }

        #[unsafe(method(quitRagrepHost:))]
        fn quit_host(&self, _sender: &AnyObject) {
            NSApplication::sharedApplication(self.mtm()).terminate(None);
        }

        #[unsafe(method(updateRagrepStatus:))]
        fn update_status(&self, _timer: &NSTimer) {
            let stopping = self.ivars().runtime.borrow().stopping.load(Ordering::Relaxed);
            if stopping {
                NSApplication::sharedApplication(self.mtm()).terminate(None);
                return;
            }
            let runtime = self.ivars().runtime.borrow();
            let status = runtime.status.lock().unwrap();
            let title: String = status.chars().take(160).collect();
            let title = NSString::from_str(&title);
            if self.ivars().status_item.title() != title {
                self.ivars().status_item.setTitle(&title);
            }
        }
    }
);

impl Delegate {
    fn new(mtm: MainThreadMarker, state: DelegateState) -> Retained<Self> {
        let delegate = Self::alloc(mtm).set_ivars(state);
        unsafe { msg_send![super(delegate), init] }
    }

    fn open_app(&self, link: Option<&str>) {
        let app = NSURL::fileURLWithPath_isDirectory(
            &NSString::from_str(&self.ivars().app.to_string_lossy()),
            true,
        );
        let workspace = NSWorkspace::sharedWorkspace();
        let options = NSWorkspaceOpenConfiguration::configuration();
        if let Some(root) = std::env::var_os("RAGREP_DATA_DIR") {
            let environment = NSDictionary::from_slices(
                &[ns_string!("RAGREP_DATA_DIR")],
                &[&*NSString::from_str(&root.to_string_lossy())],
            );
            options.setEnvironment(&environment);
        }
        if let Some(link) = link.and_then(|url| NSURL::URLWithString(&NSString::from_str(url))) {
            workspace.openURLs_withApplicationAtURL_configuration_completionHandler(
                &NSArray::from_slice(&[&*link]),
                &app,
                &options,
                None,
            );
        } else {
            workspace.openApplicationAtURL_configuration_completionHandler(&app, &options, None);
        }
    }
}

pub fn run() -> Result<()> {
    autoreleasepool(|_| {
        let mtm = MainThreadMarker::new().context("The host must start on the main thread")?;
        let bundle = NSBundle::mainBundle();
        let resources = bundle
            .resourceURL()
            .and_then(|url| url.path())
            .map(|path| PathBuf::from(path.to_string()))
            .context("Missing RagrepHost bundle resources")?;
        let host = bundle
            .bundleURL()
            .path()
            .context("Missing RagrepHost app bundle")?;
        let host = PathBuf::from(host.to_string());
        let enclosing_app = host
            .ancestors()
            .skip(1)
            .find(|path| path.extension().is_some_and(|extension| extension == "app"))
            .context("Install RagrepHost inside Ragrep.app")?;
        let home = NSFileManager::defaultManager()
            .homeDirectoryForCurrentUser()
            .path()
            .map(|path| PathBuf::from(path.to_string()))
            .context("Could not locate the home directory")?;
        let root = std::env::var_os("RAGREP_DATA_DIR")
            .filter(|path| !path.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| home.join("Library/Application Support/Ragrep"));
        let Some(runtime) = Runtime::start(&root, resources)? else {
            return Ok(());
        };
        let stopping = runtime.stopping.clone();
        ctrlc::set_handler(move || stopping.store(true, Ordering::Relaxed))?;

        let app = NSApplication::sharedApplication(mtm);
        app.setActivationPolicy(NSApplicationActivationPolicy::Accessory);
        let status = NSStatusBar::systemStatusBar();
        let icon = status.statusItemWithLength(NSVariableStatusItemLength);
        if let Some(button) = icon.button(mtm) {
            button.setTitle(ns_string!("Ragrep"));
        }
        let menu = NSMenu::new(mtm);
        menu.setAutoenablesItems(false);
        let status_item = NSMenuItem::new(mtm);
        status_item.setTitle(ns_string!("Starting service…"));
        status_item.setEnabled(false);
        menu.addItem(&status_item);
        let delegate = Delegate::new(
            mtm,
            DelegateState {
                runtime: RefCell::new(runtime),
                status_item,
                root,
                app: enclosing_app.to_path_buf(),
            },
        );
        menu.addItem(&menu_action(
            &delegate,
            ns_string!("Open Ragrep"),
            sel!(openRagrep:),
        ));
        menu.addItem(&NSMenuItem::separatorItem(mtm));
        menu.addItem(&menu_action(
            &delegate,
            ns_string!("Quit background service"),
            sel!(quitRagrepHost:),
        ));
        icon.setMenu(Some(&menu));
        app.setDelegate(Some(ProtocolObject::from_ref(&*delegate)));

        // The target owns this selector, and the timer runs on the main loop.
        let timer = unsafe {
            let timer = NSTimer::timerWithTimeInterval_target_selector_userInfo_repeats(
                0.25,
                &delegate,
                sel!(updateRagrepStatus:),
                None,
                true,
            );
            NSRunLoop::currentRunLoop().addTimer_forMode(&timer, NSRunLoopCommonModes);
            timer
        };
        app.run();
        timer.invalidate();
        app.setDelegate(None);
        status.removeStatusItem(&icon);
        delegate.ivars().runtime.borrow_mut().stop();
        Ok(())
    })
}

fn menu_action(delegate: &Delegate, title: &NSString, selector: Sel) -> Retained<NSMenuItem> {
    // The supplied selectors are actions implemented by Delegate.
    unsafe {
        let item = NSMenuItem::initWithTitle_action_keyEquivalent(
            NSMenuItem::alloc(delegate.mtm()),
            title,
            Some(selector),
            ns_string!(""),
        );
        item.setTarget(Some(delegate));
        item
    }
}
