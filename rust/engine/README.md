# Ragrep engine

Use `ragrep_engine::Engine` to publish documents and search named indexes from a Rust application. Pass an embedder to enable vector search, or pass `None` for keyword search. The caller supplies the document source and owns the worker threads.

```rust,no_run
use ragrep_engine::{config::Config, Engine};

fn main() -> anyhow::Result<()> {
    let mut config = Config::default();
    config.data.index_dir = "data/index".into();
    let engine = Engine::open(config, None)?;
    println!("Published mark: {:?}", engine.mark()?);
    Ok(())
}
```

See the [engine contract](https://github.com/fntune/ragrep/blob/main/docs/ENGINE.md) for publication, filtering, reload, and storage details.
