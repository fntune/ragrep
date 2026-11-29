use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use clap::Args;

use crate::config;
use crate::index::manifest;
use crate::index::store;
use crate::serve;

const DEFAULT_QUERY_CACHE_FLUSH_SECS: u64 = 60;

#[derive(Args, Debug)]
pub struct ServeArgs {
    /// Port to bind.
    #[arg(long, default_value_t = 8080)]
    pub port: u16,

    /// Host to bind.
    #[arg(long, default_value = "0.0.0.0")]
    pub host: String,

    /// Path to config.toml.
    #[arg(long)]
    pub config: Option<PathBuf>,

    /// Emit a JSON readiness record on stdout with the bound address.
    #[arg(long)]
    pub ready_json: bool,

    /// Shut down when the parent's stdin pipe closes.
    #[arg(long)]
    pub exit_on_stdin_eof: bool,

    /// Print the worker protocol as JSON and exit.
    #[arg(long, hide = true)]
    pub worker_protocol: bool,
}

pub fn run(args: ServeArgs) -> Result<()> {
    if args.worker_protocol {
        println!(
            "{}",
            serde_json::json!({"workerProtocol": serve::WORKER_PROTOCOL})
        );
        return Ok(());
    }
    // WorkerGuard must stay alive for the duration of the process to flush the
    // non-blocking writer before exit.
    let _tracing_guard = init_tracing();
    let stdin_eof = stdin_eof_signal(args.exit_on_stdin_eof)?;
    // A worker can still publish after its parent's pipe closes. Wait for it
    // before loading the generation and keep the lock through shutdown.
    let _profile_lock = std::env::var_os(serve::WORKER_LOCK_ENV)
        .map(PathBuf::from)
        .map(|path| {
            let file = serve::open_worker_lock(&path)
                .with_context(|| format!("opening worker lock {}", path.display()))?;
            file.lock()
                .with_context(|| format!("acquiring worker lock {}", path.display()))?;
            Ok::<_, anyhow::Error>(file)
        })
        .transpose()?;

    // Pre-warm rayon (the search-path's parallel inner-product loop needs it).
    std::thread::spawn(|| {
        use rayon::prelude::*;
        [0u8; 1].par_iter().for_each(|_| ());
    });

    let cfg = config::load(args.config.as_deref())?;
    let index_dir = resolve_index_dir(&cfg)?;
    tracing::info!(
        target: "ragrep::serve",
        "loading index from {}",
        index_dir.display()
    );
    let auth_policy = serve::auth::Policy::from_env()?;
    let metrics_handle = serve::metrics::install()?;
    let mut app_state = serve::AppState::load(cfg)?;
    app_state.metrics = Some(serve::metrics::MetricsState {
        handle: Arc::new(metrics_handle),
    });
    let state = Arc::new(app_state);
    let summary = state.engine.summary()?;
    tracing::info!(
        target: "ragrep::serve",
        "ready: {} chunks, generation={}, embedder={}, auth={}",
        summary.chunks,
        summary.generation.as_deref().unwrap_or("none"),
        state.engine.embedder().map_or_else(
            || "none".to_string(),
            |e| format!("{}/{} dim={}", e.provider(), e.model(), e.dim())
        ),
        auth_policy.label()
    );

    let app = serve::router(Arc::clone(&state), auth_policy);
    let bind = format!("{}:{}", args.host, args.port);
    let flush_interval = query_cache_flush_interval_env();

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    rt.block_on(async move {
        #[cfg(unix)]
        tokio::spawn(run_sighup(Arc::clone(&state)));
        tokio::spawn(run_query_cache_flush(Arc::clone(&state), flush_interval));
        tokio::spawn(Arc::clone(&state).run_publisher());

        let listener = tokio::net::TcpListener::bind(&bind).await?;
        let address = format!("http://{}", listener.local_addr()?);
        tracing::info!(target: "ragrep::serve", "listening on {address}");
        if args.ready_json {
            let mut stdout = std::io::stdout().lock();
            serde_json::to_writer(
                &mut stdout,
                &serde_json::json!({
                    "type": "ready",
                    "address": address,
                    "protocolVersion": 1,
                    "workerProtocol": crate::serve::WORKER_PROTOCOL,
                }),
            )?;
            stdout.write_all(b"\n")?;
            stdout.flush()?;
        }
        axum::serve(listener, app)
            .tcp_nodelay(true)
            .with_graceful_shutdown(shutdown_signal(stdin_eof))
            .await?;
        // Connections drained. Flush any deferred publish that hadn't landed yet
        // so a clean shutdown doesn't strand a record write until the next
        // write/SIGHUP.
        {
            let s = Arc::clone(&state);
            let _ = tokio::task::spawn_blocking(move || s.publish_dirty_once()).await;
        }
        // Persist the warm query cache before exit — the QueryCache `Drop` flush
        // does NOT run on SIGTERM (K8s termination), so this explicit flush is the
        // durable path on a clean shutdown.
        state.engine.query_cache().flush();
        tracing::info!(target: "ragrep::serve", "query cache flushed; shut down cleanly");
        Ok::<(), anyhow::Error>(())
    })?;

    Ok(())
}

/// SIGHUP handler: reload the active generation from disk on each signal, so an
/// out-of-band `ragrep ingest` on the shared volume is picked up without a
/// restart (also exposed as POST /knowledge/reload).
#[cfg(unix)]
async fn run_sighup(state: Arc<serve::AppState>) {
    let Ok(mut sig) = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::hangup()) else {
        tracing::warn!(target: "ragrep::reload", "failed to register SIGHUP handler");
        return;
    };
    tracing::info!(target: "ragrep::reload", "SIGHUP reload-trigger registered");
    while sig.recv().await.is_some() {
        run_local_reload(Arc::clone(&state), "sighup").await;
    }
}

/// Periodically persist the query embedding cache so warm entries survive an
/// ungraceful kill (where the graceful-shutdown flush won't run). Interval from
/// `RAGREP_QUERY_CACHE_FLUSH_SECS` (default 60s); 0 disables.
async fn run_query_cache_flush(state: Arc<serve::AppState>, interval_secs: u64) {
    if interval_secs == 0 {
        tracing::info!(target: "ragrep::serve", "periodic query-cache flush disabled");
        return;
    }
    let mut interval = tokio::time::interval(Duration::from_secs(interval_secs));
    interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    interval.tick().await; // first tick fires immediately; skip it
    loop {
        interval.tick().await;
        let s = Arc::clone(&state);
        // Cache iteration + file write off the async reactor.
        let _ = tokio::task::spawn_blocking(move || s.engine.query_cache().flush()).await;
    }
}

/// Resolve when the process receives SIGTERM (K8s pod termination) or SIGINT
/// (Ctrl-C), so `axum`'s graceful shutdown can drain in-flight requests and the
/// caller can flush the query cache before exit.
async fn shutdown_signal(stdin_eof: Option<tokio::sync::oneshot::Receiver<()>>) {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut sig) => {
                sig.recv().await;
            }
            Err(_) => std::future::pending::<()>().await,
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();
    let parent_closed = async {
        match stdin_eof {
            Some(eof) => {
                let _ = eof.await;
            }
            None => std::future::pending::<()>().await,
        }
    };

    tokio::select! {
        _ = ctrl_c => {}
        _ = terminate => {}
        _ = parent_closed => {}
    }
    tracing::info!(target: "ragrep::serve", "shutdown signal received; draining connections");
}

fn stdin_eof_signal(enabled: bool) -> std::io::Result<Option<tokio::sync::oneshot::Receiver<()>>> {
    if !enabled {
        return Ok(None);
    }
    let (sender, receiver) = tokio::sync::oneshot::channel();
    super::parent::watch_stdin_eof(move || {
        let _ = sender.send(());
        // A dead parent cannot enforce its own child timeout. Preserve normal
        // draining, but bound orphan lifetime if a provider or publish blocks.
        // Accepted raw writes have a durable publication journal for restart.
        std::thread::sleep(Duration::from_secs(5));
        std::process::exit(0);
    })?;
    Ok(Some(receiver))
}

// Only the SIGHUP path (unix) uses this; the HTTP `POST /knowledge/reload`
// handler calls `state.engine.reload()` directly. Gated to `unix` so Windows,
// which has no SIGHUP, doesn't see it as dead code under `-D warnings`.
#[cfg(unix)]
async fn run_local_reload(state: Arc<serve::AppState>, trigger: &'static str) {
    let result = tokio::task::spawn_blocking(move || state.engine.reload()).await;
    match result {
        Ok(Ok(summary)) => {
            tracing::info!(
                target: "ragrep::reload",
                "{trigger}: reload complete, generation={}",
                summary.generation.as_deref().unwrap_or("none")
            );
        }
        Ok(Err(e)) => {
            tracing::warn!(target: "ragrep::reload", "{trigger}: reload failed: {e:#}");
        }
        Err(e) => {
            tracing::warn!(target: "ragrep::reload", "{trigger}: join failed: {e}");
        }
    }
}

fn query_cache_flush_interval_env() -> u64 {
    std::env::var("RAGREP_QUERY_CACHE_FLUSH_SECS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(DEFAULT_QUERY_CACHE_FLUSH_SECS)
}

/// Check the active runtime index path. There is no remote sync — in the
/// single-replica model the index lives on a durable volume and is (re)built
/// in-cluster by ingest. A fresh volume with no active generation starts
/// empty-healthy rather than refusing to boot; the first ingest publishes a
/// generation and reloads.
fn resolve_index_dir(cfg: &config::Config) -> Result<PathBuf> {
    let dir = cfg.index_dir();
    if store::index_exists(&dir)? {
        tracing::info!(target: "ragrep::serve", "using index dir {}", dir.display());
    } else {
        tracing::warn!(
            target: "ragrep::serve",
            "no active generation in {} ({} missing); starting with an empty index — the first ingest will create one",
            dir.display(),
            manifest::FILE_CURRENT,
        );
    }
    Ok(dir)
}

fn init_tracing() -> Option<tracing_appender::non_blocking::WorkerGuard> {
    use tracing_subscriber::{fmt, EnvFilter};
    let (writer, guard) = tracing_appender::non_blocking(std::io::stderr());
    let ok = fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .with_target(false)
        .with_writer(writer)
        .try_init()
        .is_ok();
    ok.then_some(guard)
}
