use std::io::Read;

pub(super) fn watch_stdin_eof(on_closed: impl FnOnce() + Send + 'static) -> std::io::Result<()> {
    // A native reader does not keep a Tokio runtime alive during shutdown.
    std::thread::Builder::new()
        .name("ragrep-parent-stdin".into())
        .spawn(move || {
            let mut stdin = std::io::stdin().lock();
            let mut buffer = [0_u8; 1024];
            loop {
                match stdin.read(&mut buffer) {
                    Ok(0) => break,
                    Ok(_) => {}
                    Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(error) => {
                        tracing::warn!("parent stdin failed: {error}");
                        break;
                    }
                }
            }
            on_closed();
        })?;
    Ok(())
}
