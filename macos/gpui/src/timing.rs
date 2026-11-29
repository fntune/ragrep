//! Opt-in timing samples with file I/O kept off the UI thread.

use std::{
    cell::RefCell,
    fs::OpenOptions,
    io::{BufWriter, Write},
    os::unix::fs::OpenOptionsExt,
    sync::{OnceLock, mpsc},
    time::Instant,
};

struct Recorder {
    origin: Instant,
    sender: mpsc::SyncSender<Sample>,
    thread_cpu_available: bool,
}

struct Sample {
    name: &'static str,
    start_us: u128,
    duration_us: u128,
}

static RECORDER: OnceLock<Option<Recorder>> = OnceLock::new();

thread_local! {
    static INPUT_TO_PAINT: RefCell<Vec<Span>> = const { RefCell::new(Vec::new()) };
}

pub(crate) fn init() {
    RECORDER.get_or_init(|| {
        let path = std::env::var_os("RAGREP_UI_TIMING_FILE")?;
        let (sender, receiver) = mpsc::sync_channel::<Sample>(4096);
        std::thread::Builder::new()
            .name("ragrep-ui-timing".into())
            .spawn(move || {
                let Ok(file) = OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .mode(0o600)
                    .open(&path)
                else {
                    eprintln!("Could not create the Ragrep UI timing file.");
                    return;
                };
                let mut file = BufWriter::new(file);
                while let Ok(sample) = receiver.recv() {
                    if writeln!(
                        file,
                        "{}\t{}\t{}",
                        sample.name, sample.start_us, sample.duration_us
                    )
                    .and_then(|()| file.flush())
                    .is_err()
                    {
                        break;
                    }
                }
            })
            .ok()?;
        Some(Recorder {
            origin: Instant::now(),
            sender,
            thread_cpu_available: thread_cpu_us().is_some(),
        })
    });
}

#[must_use]
pub(crate) struct Span(Option<ActiveSpan>);

struct ActiveSpan {
    recorder: &'static Recorder,
    name: &'static str,
    started: Instant,
    cpu: Option<(&'static str, Option<u128>)>,
}

fn thread_cpu_us() -> Option<u128> {
    let mut time = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // Synchronous UI spans start and finish on the window's main thread.
    let result = unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut time) };
    (result == 0).then_some(time.tv_sec as u128 * 1_000_000 + time.tv_nsec as u128 / 1_000)
}

fn cpu_name(name: &str) -> Option<&'static str> {
    match name {
        "Workspace layout and paint" => Some("Workspace layout and paint CPU"),
        "AppKit accessibility sync" => Some("AppKit accessibility sync CPU"),
        "Ask view build" => Some("Ask view build CPU"),
        "Ask text layout" => Some("Ask text layout CPU"),
        "Ask text paint" => Some("Ask text paint CPU"),
        _ => None,
    }
}

pub(crate) fn span(name: &'static str) -> Span {
    Span(RECORDER.get().and_then(Option::as_ref).map(|recorder| {
        let cpu = cpu_name(name).map(|cpu_name| {
            let started = recorder.thread_cpu_available.then(thread_cpu_us).flatten();
            (cpu_name, started)
        });
        ActiveSpan {
            recorder,
            name,
            started: Instant::now(),
            cpu,
        }
    }))
}

pub(crate) fn input_update() -> Span {
    let until_paint = span("Input to paint");
    if until_paint.0.is_some() {
        INPUT_TO_PAINT.with_borrow_mut(|spans| spans.push(until_paint));
    }
    span("Input update")
}

pub(crate) fn frame_complete() {
    if RECORDER.get().is_some_and(Option::is_some) {
        INPUT_TO_PAINT.with_borrow_mut(Vec::clear);
    }
}

impl Drop for Span {
    fn drop(&mut self) {
        if let Some(ActiveSpan {
            recorder,
            name,
            started,
            cpu,
        }) = self.0.take()
        {
            let duration_us = started.elapsed().as_micros();
            let start_us = started.duration_since(recorder.origin).as_micros();
            let _ = recorder.sender.try_send(Sample {
                name,
                start_us,
                duration_us,
            });
            if let Some((name, cpu_start)) = cpu {
                let elapsed = cpu_start
                    .and_then(|start| thread_cpu_us().and_then(|end| end.checked_sub(start)));
                let sample = match elapsed {
                    Some(duration_us) => Sample {
                        name,
                        start_us,
                        duration_us,
                    },
                    None => Sample {
                        name: "Thread CPU sample unavailable",
                        start_us,
                        duration_us: 0,
                    },
                };
                let _ = recorder.sender.try_send(sample);
            }
        }
    }
}
