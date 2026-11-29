//! The macOS background application that supervises the portable service.
#[cfg(target_os = "macos")]
#[path = "host/main.rs"]
mod host;

#[cfg(target_os = "macos")]
fn main() {
    if let Err(error) = host::run() {
        eprintln!("RagrepHost: {error:#}");
        std::process::exit(1);
    }
}

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("RagrepHost requires macOS.");
    std::process::exit(1);
}
