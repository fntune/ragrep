//! Cross compilation mounts only the crate directory. Embed the dashboard
//! from `webdist/` so a prebuilt bundle works without the sibling `ui/` directory.

use std::fs;
use std::path::Path;

fn main() {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    let manifest = Path::new(&manifest);
    let webdist = manifest.join("webdist");
    let source = manifest.join("..").join("ui").join("dist");

    if source.join("index.html").exists() {
        let _ = fs::remove_dir_all(&webdist);
        copy_dir(&source, &webdist);
    } else if !webdist.join("index.html").exists() {
        // No bundle anywhere (fresh checkout): stub so the crate still compiles.
        let _ = fs::create_dir_all(&webdist);
        let _ = fs::write(webdist.join("index.html"), STUB);
    }

    println!("cargo:rerun-if-changed=../ui/dist");
}

fn copy_dir(src: &Path, dst: &Path) {
    let _ = fs::create_dir_all(dst);
    let Ok(entries) = fs::read_dir(src) else {
        return;
    };
    for entry in entries.flatten() {
        let from = entry.path();
        let to = dst.join(entry.file_name());
        if from.is_dir() {
            copy_dir(&from, &to);
        } else {
            let _ = fs::copy(&from, &to);
        }
    }
}

const STUB: &str = r#"<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>ragrep console</title>
<style>body{background:#18191e;color:#e1e1e2;font-family:ui-monospace,monospace;
display:flex;min-height:100vh;align-items:center;justify-content:center;margin:0}
code{color:#14b8a6}</style></head>
<body><p>Dashboard not built. Run <code>make build-ui</code> (or <code>cd ui &amp;&amp; npm run build</code>).</p></body></html>
"#;
