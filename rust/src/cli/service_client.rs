//! Thin CLI over the portable knowledge service; engine positional search stays intact.

use std::io::{Read, Write};
use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::{Args, Subcommand};
use serde_json::{json, Value};

use crate::service::mcp::{self, encode, ServiceClient};

#[derive(Args, Debug, Clone)]
pub struct ConnectionArgs {
    /// Portable knowledge service address (not the engine's /search server).
    #[arg(long, env = "RAGREP_SERVICE_URL")]
    pub service_url: Option<String>,
    /// Service bearer token; prefer its environment variable or discovery file.
    #[arg(long, env = "RAGREP_SERVICE_TOKEN", hide_env_values = true)]
    pub token: Option<String>,
    /// Owner-only local service connection.json discovery file.
    #[arg(long, env = "RAGREP_CONNECTION_FILE")]
    pub connection_file: Option<PathBuf>,
}

impl ConnectionArgs {
    pub fn client(&self) -> Result<ServiceClient> {
        let file = self
            .connection_file
            .clone()
            .unwrap_or_else(default_connection_file);
        let discovery: Value = if self.service_url.is_none() || self.token.is_none() {
            let metadata = std::fs::symlink_metadata(&file)
                .with_context(|| format!("Service discovery unavailable at {}. Start ragrep service or set RAGREP_SERVICE_URL and RAGREP_SERVICE_TOKEN", file.display()))?;
            if metadata.file_type().is_symlink() || !metadata.is_file() {
                anyhow::bail!("service discovery must be a regular file");
            }
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt;
                if metadata.mode() & 0o077 != 0 || metadata.uid() != unsafe { libc::geteuid() } {
                    anyhow::bail!(
                        "service discovery must be owned by the current user with mode 0600"
                    );
                }
            }
            serde_json::from_slice(&std::fs::read(&file)?)?
        } else {
            Value::Null
        };
        let address = self
            .service_url
            .as_deref()
            .or_else(|| discovery["address"].as_str())
            .context("missing knowledge service address")?;
        let token = self
            .token
            .as_deref()
            .or_else(|| discovery["token"].as_str())
            .context("missing knowledge service token")?;
        ServiceClient::new(address, token).map_err(Into::into)
    }
}

pub fn default_connection_file() -> PathBuf {
    super::service::default_data_dir().join("connection.json")
}

#[derive(Args, Debug)]
pub struct SearchArgs {
    #[command(flatten)]
    pub connection: ConnectionArgs,
    pub query: String,
    #[arg(long = "source")]
    pub source_ids: Vec<String>,
    /// Explicitly select no sources.
    #[arg(long, conflicts_with = "source_ids")]
    pub no_sources: bool,
    #[arg(long, default_value = "standard", value_parser = ["standard", "enhanced", "liveEnhanced"])]
    pub experience: String,
    #[arg(short, long, default_value = "hybrid", value_parser = ["hybrid", "semantic", "grep", "lexical"])]
    pub mode: String,
    #[arg(short = 'n', long, default_value_t = 20)]
    pub page_size: usize,
    #[arg(long)]
    pub after: Option<String>,
    #[arg(long)]
    pub before: Option<String>,
    #[arg(long)]
    pub json: bool,
}

#[derive(Args, Debug)]
pub struct AskArgs {
    #[command(flatten)]
    pub connection: ConnectionArgs,
    pub question: String,
    #[arg(long = "source")]
    pub source_ids: Vec<String>,
    #[arg(long, conflicts_with = "source_ids")]
    pub no_sources: bool,
    #[arg(long)]
    pub after: Option<String>,
    #[arg(long)]
    pub before: Option<String>,
    #[arg(long)]
    pub conversation_id: Option<String>,
    #[arg(long, default_value = "auto", value_parser = ["auto", "local", "provider"])]
    pub target: String,
    /// Print each service event as newline-delimited JSON.
    #[arg(long)]
    pub json: bool,
}

#[derive(Args, Debug)]
pub struct SourcesArgs {
    #[command(flatten)]
    pub connection: ConnectionArgs,
    #[command(subcommand)]
    pub command: Option<SourcesCommand>,
}

#[derive(Subcommand, Debug)]
pub enum SourcesCommand {
    List,
    Get {
        id: String,
    },
    /// Configure a source from a JSON file (use - for stdin).
    Configure {
        id: String,
        #[arg(long)]
        file: PathBuf,
    },
    Sync {
        id: String,
    },
    Remove {
        id: String,
    },
}

#[derive(Args, Debug)]
pub struct KnowledgeArgs {
    #[command(subcommand)]
    pub command: KnowledgeCommand,
}

#[derive(Args, Debug)]
pub struct IdArgs {
    #[command(flatten)]
    pub connection: ConnectionArgs,
    pub id: String,
}

#[derive(Args, Debug)]
pub struct JsonArgs {
    #[command(flatten)]
    pub connection: ConnectionArgs,
    /// JSON file, or - to read stdin.
    #[arg(long)]
    pub file: PathBuf,
}

#[derive(Args, Debug)]
pub struct ReadinessArgs {
    #[command(flatten)]
    pub source: IdArgs,
}

#[derive(Args, Debug)]
pub struct PublishedArgs {
    #[command(flatten)]
    pub source: IdArgs,
    #[arg(long)]
    pub cursor: Option<String>,
}

#[derive(Subcommand, Debug)]
pub enum KnowledgeCommand {
    Search(SearchArgs),
    Ask(AskArgs),
    Sources(SourcesArgs),
    /// Continue a frozen result page; id is the opaque cursor.
    Page(IdArgs),
    Evidence(IdArgs),
    /// Apply a record batch; JSON must include idempotencyKey.
    Records(JsonArgs),
    Readiness(ReadinessArgs),
    Published(PublishedArgs),
    Feedback(JsonArgs),
    ResetFeedback(ConnectionArgs),
    Settings(ConnectionArgs),
    Capabilities(ConnectionArgs),
    ConfigureSettings(JsonArgs),
    Cancel(IdArgs),
}

#[derive(Args, Debug)]
pub struct McpArgs {
    #[command(flatten)]
    pub connection: ConnectionArgs,
}

fn runtime() -> Result<tokio::runtime::Runtime> {
    Ok(tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?)
}

fn scope(ids: Vec<String>, none: bool) -> Option<Vec<String>> {
    if none || !ids.is_empty() {
        Some(ids)
    } else {
        None
    }
}

fn read_json(path: PathBuf) -> Result<Value> {
    let mut bytes = Vec::new();
    if path.as_os_str() == "-" {
        std::io::stdin().take(8_000_001).read_to_end(&mut bytes)?;
    } else {
        std::fs::File::open(path)?
            .take(8_000_001)
            .read_to_end(&mut bytes)?;
    }
    if bytes.len() > 8_000_000 {
        anyhow::bail!("JSON input exceeds size limit");
    }
    serde_json::from_slice(&bytes).map_err(Into::into)
}

fn print_json(value: &Value) -> Result<()> {
    println!("{}", serde_json::to_string_pretty(value)?);
    Ok(())
}

pub fn run_search(args: SearchArgs) -> Result<()> {
    let client = args.connection.client()?;
    let body = json!({"query":args.query,"sourceIds":scope(args.source_ids,args.no_sources),"experience":args.experience,"mode":args.mode,"pageSize":args.page_size,"after":args.after,"before":args.before});
    let response = runtime()?.block_on(client.request("POST", "/v1/search", Some(&body)))?;
    if args.json {
        return print_json(&response);
    }
    if let Some(latency) = search_latency(&response) {
        println!("Search latency: {latency:.1} ms\n");
    }
    if let Some(results) = response["results"].as_array() {
        for hit in results {
            let latency = search_latency(hit)
                .map(|latency| format!("  found in {latency:.1} ms"))
                .unwrap_or_default();
            println!(
                "{}\n{}\n  {} / {}  citation:{}{}\n",
                hit["title"].as_str().unwrap_or("Untitled"),
                hit["snippet"].as_str().unwrap_or(""),
                hit["record"]["sourceId"].as_str().unwrap_or(""),
                hit["record"]["externalId"].as_str().unwrap_or(""),
                hit["citationId"].as_str().unwrap_or(""),
                latency
            );
        }
    }
    if let Some(cursor) = response["nextCursor"].as_str() {
        println!("Next cursor: {cursor}");
    }
    if let Some(warnings) = response["warnings"].as_array() {
        for warning in warnings {
            eprintln!(
                "{}: {}",
                warning["code"].as_str().unwrap_or("warning"),
                warning["message"].as_str().unwrap_or("")
            );
        }
    }
    Ok(())
}

fn search_latency(value: &Value) -> Option<f64> {
    value
        .get("latencyMs")?
        .as_f64()
        .filter(|latency| latency.is_finite() && *latency >= 0.0)
}

pub fn run_ask(args: AskArgs) -> Result<()> {
    let client = args.connection.client()?;
    let body = json!({"question":args.question,"sourceIds":scope(args.source_ids,args.no_sources),"after":args.after,"before":args.before,"conversationId":args.conversation_id,"target":args.target});
    runtime()?.block_on(async {
        let (cancel, cancelled) = tokio::sync::watch::channel(false);
        let interrupt = tokio::spawn(async move {
            if tokio::signal::ctrl_c().await.is_ok() {
                let _ = cancel.send(true);
            }
        });
        let result = client
            .ask(&body, cancelled, |event| {
                let output = if args.json {
                    format!("{event}\n")
                } else if event["type"] == "answerDelta" {
                    event["data"]["text"].as_str().unwrap_or("").into()
                } else if event["type"] == "citation" {
                    format!(
                        "\n[{}] {}\n",
                        event["data"]["id"].as_str().unwrap_or(""),
                        event["data"]["title"].as_str().unwrap_or("")
                    )
                } else if event["type"] == "warning" {
                    format!(
                        "\nWarning: {}\n",
                        event["data"]["message"].as_str().unwrap_or("")
                    )
                } else {
                    String::new()
                };
                let mut stdout = std::io::stdout().lock();
                stdout
                    .write_all(output.as_bytes())
                    .and_then(|_| stdout.flush())
                    .map_err(|_| mcp::ClientError {
                        code: "outputClosed".into(),
                        message: "output closed".into(),
                        status: 499,
                        retry_after_ms: None,
                    })
            })
            .await;
        interrupt.abort();
        let result = result?;
        if !args.json {
            println!();
        }
        if result["events"]
            .as_array()
            .and_then(|events| events.last())
            .is_some_and(|event| event["data"]["status"] == "failed")
        {
            anyhow::bail!("Ask failed; see warning events");
        }
        Ok(())
    })
}

pub fn run_sources(args: SourcesArgs) -> Result<()> {
    let client = args.connection.client()?;
    let (method, path, body) = match args.command.unwrap_or(SourcesCommand::List) {
        SourcesCommand::List => ("GET", "/v1/sources".into(), None),
        SourcesCommand::Get { id } => ("GET", format!("/v1/sources/{}", encode(&id)), None),
        SourcesCommand::Configure { id, file } => {
            let mut body = read_json(file)?;
            body.as_object_mut()
                .context("source configuration must be an object")?
                .insert("id".into(), json!(id));
            ("PUT", format!("/v1/sources/{}", encode(&id)), Some(body))
        }
        SourcesCommand::Sync { id } => (
            "POST",
            format!("/v1/sources/{}/sync", encode(&id)),
            Some(json!({})),
        ),
        SourcesCommand::Remove { id } => ("DELETE", format!("/v1/sources/{}", encode(&id)), None),
    };
    print_json(&runtime()?.block_on(client.request(method, &path, body.as_ref()))?)
}

pub fn run(args: KnowledgeArgs) -> Result<()> {
    let (connection, method, path, body) = match args.command {
        KnowledgeCommand::Search(args) => return run_search(args),
        KnowledgeCommand::Ask(args) => return run_ask(args),
        KnowledgeCommand::Sources(args) => return run_sources(args),
        KnowledgeCommand::Page(args) => (
            args.connection,
            "GET",
            format!("/v1/pages?cursor={}", encode(&args.id)),
            None,
        ),
        KnowledgeCommand::Evidence(args) => (
            args.connection,
            "GET",
            format!("/v1/evidence/{}", encode(&args.id)),
            None,
        ),
        KnowledgeCommand::Records(args) => (
            args.connection,
            "POST",
            "/v1/records".into(),
            Some(read_json(args.file)?),
        ),
        KnowledgeCommand::Readiness(args) => (
            args.source.connection,
            "GET",
            format!("/v1/readiness/{}", encode(&args.source.id)),
            None,
        ),
        KnowledgeCommand::Published(args) => (
            args.source.connection,
            "GET",
            format!(
                "/v1/published/{}{}",
                encode(&args.source.id),
                args.cursor
                    .map(|c| format!("?cursor={}", encode(&c)))
                    .unwrap_or_default()
            ),
            None,
        ),
        KnowledgeCommand::Feedback(args) => (
            args.connection,
            "POST",
            "/v1/feedback".into(),
            Some(read_json(args.file)?),
        ),
        KnowledgeCommand::ResetFeedback(args) => (args, "DELETE", "/v1/feedback".into(), None),
        KnowledgeCommand::Settings(args) => (args, "GET", "/v1/settings".into(), None),
        KnowledgeCommand::Capabilities(args) => (args, "GET", "/v1/capabilities".into(), None),
        KnowledgeCommand::ConfigureSettings(args) => (
            args.connection,
            "PUT",
            "/v1/settings".into(),
            Some(read_json(args.file)?),
        ),
        KnowledgeCommand::Cancel(args) => (
            args.connection,
            "POST",
            format!("/v1/operations/{}/cancel", encode(&args.id)),
            Some(json!({})),
        ),
    };
    print_json(&runtime()?.block_on(connection.client()?.request(method, &path, body.as_ref()))?)
}

pub fn run_mcp(args: McpArgs) -> Result<()> {
    runtime()?.block_on(mcp::stdio(args.connection.client()?))
}
