//! Select assets without writing to the checkout or the unpacked crate.

use std::io;
use std::path::Path;

fn main() -> io::Result<()> {
    println!(
        "cargo::rustc-check-cfg=cfg(dashboard, values(\"workspace\", \"staged\", \"fallback\"))"
    );
    for (name, directory) in [
        ("workspace", "../ui/dist"),
        ("staged", "webdist"),
        ("fallback", "dashboard"),
    ] {
        println!("cargo::rerun-if-changed={directory}");
        if Path::new(directory).join("index.html").try_exists()? {
            println!("cargo::rustc-cfg=dashboard=\"{name}\"");
            return Ok(());
        }
    }
    Err(io::Error::new(
        io::ErrorKind::NotFound,
        "dashboard/index.html is missing",
    ))
}
