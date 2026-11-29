use anyhow::Result;
use clap::{Parser, Subcommand};

pub mod bench;
pub mod ingest;
pub mod inspect;
mod parent;
pub mod search;
pub mod serve;
pub mod service;
pub mod service_client;
pub mod stats;

/// Top-level CLI: search is the implicit default subcommand. With no args,
/// shows the welcome splash. With a positional term, runs `search`. With
/// any explicit subcommand, dispatches to it.
#[derive(Parser, Debug)]
#[command(
    name = "ragrep",
    version,
    about = "Hybrid-retrieval engine — dense vectors + BM25 + RRF over named indexes",
    arg_required_else_help = false
)]
pub struct Cli {
    /// Search term (default subcommand). Required unless an explicit subcommand is used.
    pub term: Option<String>,

    /// Search options (apply when no explicit subcommand is given).
    #[command(flatten)]
    pub search_opts: SearchOpts,

    #[command(subcommand)]
    pub cmd: Option<Cmd>,
}

#[derive(Subcommand, Debug)]
pub enum Cmd {
    /// Run the portable knowledge application service.
    Service(service::ServiceArgs),
    /// Search through the shared knowledge service.
    Search(service_client::SearchArgs),
    /// Ask a grounded question through the knowledge service.
    Ask(service_client::AskArgs),
    /// Manage knowledge-service sources.
    Sources(service_client::SourcesArgs),
    /// Additional service operations for scripts and developers.
    Knowledge(service_client::KnowledgeArgs),
    /// Expose service tools using MCP over stdio.
    Mcp(service_client::McpArgs),
    /// Run the HTTP search server.
    Serve(serve::ServeArgs),
    /// Build the vector + BM25 index from raw plugin records.
    Ingest(ingest::IngestArgs),
    /// Show index statistics.
    Stats(stats::StatsArgs),
    /// Inspect raw data and pipeline output.
    Inspect(inspect::InspectArgs),
    /// Internal benchmark helpers.
    #[command(hide = true)]
    Bench(bench::BenchArgs),
}

/// Subcommands added after the positional engine search shipped. Before them,
/// these words were valid one-word search terms.
const KNOWLEDGE_COMMANDS: [&str; 6] = ["service", "search", "ask", "sources", "knowledge", "mcp"];

/// The positional engine search alone, for command lines that the knowledge
/// subcommand of the same name rejects.
#[derive(Parser, Debug)]
#[command(name = "ragrep")]
struct EngineSearch {
    term: String,
    #[command(flatten)]
    search_opts: SearchOpts,
}

fn parse(args: Vec<std::ffi::OsString>) -> std::result::Result<Cli, clap::Error> {
    let error = match Cli::try_parse_from(&args) {
        Ok(cli) => return Ok(cli),
        Err(error) => error,
    };
    if matches!(
        error.kind(),
        clap::error::ErrorKind::DisplayHelp | clap::error::ErrorKind::DisplayVersion
    ) {
        return Err(error);
    }
    // The parsed term decides, so search options may come before or after it.
    match EngineSearch::try_parse_from(&args) {
        Ok(search) if KNOWLEDGE_COMMANDS.contains(&search.term.as_str()) => Ok(Cli {
            term: Some(search.term),
            search_opts: search.search_opts,
            cmd: None,
        }),
        _ => Err(error),
    }
}

#[derive(clap::Args, Debug)]
pub struct SearchOpts {
    /// Number of results.
    #[arg(short, long, default_value_t = 5)]
    pub n: usize,

    /// Scope the search to one index by id.
    #[arg(short = 'i', long)]
    pub index: Option<String>,

    /// Search mode.
    #[arg(short = 'm', long, default_value = "hybrid", value_parser = ["grep", "semantic", "hybrid"])]
    pub mode: String,

    /// Repeatable metadata filter, AND-combined, substring match.
    #[arg(short = 'f', long = "filter", value_name = "KEY=VAL")]
    pub filter: Vec<String>,

    /// Inclusive lower date bound (YYYY-MM-DD or relative: 3m, 2w, 90d, 1y).
    #[arg(long)]
    pub after: Option<String>,

    /// Exclusive upper date bound.
    #[arg(long)]
    pub before: Option<String>,

    /// Snippet length in chars (0 disables).
    #[arg(short, long, default_value_t = 200)]
    pub context: usize,

    /// Show full chunk content.
    #[arg(long)]
    pub full: bool,

    /// JSON output (for agents/scripts).
    #[arg(long)]
    pub json: bool,

    /// Include scores in JSON output.
    #[arg(long)]
    pub scores: bool,

    /// Include metadata in JSON output.
    #[arg(long)]
    pub metadata: bool,

    /// Server URL. Omit for local mode.
    #[arg(long, env = "RAGREP_SERVER")]
    pub server: Option<String>,

    /// Path to config.toml.
    #[arg(long)]
    pub config: Option<std::path::PathBuf>,
}

pub fn run() -> Result<()> {
    if std::env::var("RAGREP_NO_DOTENV").as_deref() != Ok("1") {
        crate::config::load_env_files();
    }
    let cli = parse(std::env::args_os().collect()).unwrap_or_else(|error| error.exit());

    match cli.cmd {
        Some(Cmd::Service(a)) => service::run(a),
        Some(Cmd::Search(a)) => service_client::run_search(a),
        Some(Cmd::Ask(a)) => service_client::run_ask(a),
        Some(Cmd::Sources(a)) => service_client::run_sources(a),
        Some(Cmd::Knowledge(a)) => service_client::run(a),
        Some(Cmd::Mcp(a)) => service_client::run_mcp(a),
        Some(Cmd::Serve(a)) => serve::run(a),
        Some(Cmd::Ingest(a)) => ingest::run(a),
        Some(Cmd::Stats(a)) => stats::run(a),
        Some(Cmd::Inspect(a)) => inspect::run(a),
        Some(Cmd::Bench(a)) => bench::run(a),
        None => match cli.term {
            Some(term) => search::run(search::SearchArgs {
                term,
                n: cli.search_opts.n,
                index: cli.search_opts.index,
                mode: cli.search_opts.mode,
                filter: cli.search_opts.filter,
                after: cli.search_opts.after,
                before: cli.search_opts.before,
                context: cli.search_opts.context,
                full: cli.search_opts.full,
                json: cli.search_opts.json,
                scores: cli.search_opts.scores,
                metadata: cli.search_opts.metadata,
                server: cli.search_opts.server,
                config: cli.search_opts.config,
            }),
            None => {
                crate::splash::print();
                Ok(())
            }
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cli(args: &[&str]) -> Cli {
        parse(args.iter().map(Into::into).collect()).unwrap()
    }

    #[test]
    fn command_words_keep_their_old_positional_search_forms() {
        let search = cli(&["ragrep", "search", "-m", "grep"]);
        assert!(search.cmd.is_none());
        assert_eq!(search.term.as_deref(), Some("search"));
        assert_eq!(search.search_opts.mode, "grep");
        let ask = cli(&["ragrep", "ask", "-n", "3"]);
        assert_eq!((ask.term.as_deref(), ask.search_opts.n), (Some("ask"), 3));
        let leading = cli(&["ragrep", "-m", "grep", "search"]);
        assert!(leading.cmd.is_none());
        assert_eq!(leading.term.as_deref(), Some("search"));
        assert_eq!(leading.search_opts.mode, "grep");
        let between = cli(&["ragrep", "-n", "2", "ask", "--json"]);
        assert_eq!(
            (between.term.as_deref(), between.search_opts.n),
            (Some("ask"), 2)
        );
        let escaped = cli(&["ragrep", "--json", "--", "sources"]);
        assert!(escaped.cmd.is_none());
        assert_eq!(escaped.term.as_deref(), Some("sources"));
        assert!(matches!(
            cli(&["ragrep", "search", "auth"]).cmd,
            Some(Cmd::Search(_))
        ));
        let unknown = parse(
            ["ragrep", "stats", "--bogus"]
                .iter()
                .map(Into::into)
                .collect(),
        );
        assert!(unknown.is_err());
        let other = parse(
            ["ragrep", "-m", "grep", "stats", "--bogus"]
                .iter()
                .map(Into::into)
                .collect(),
        );
        assert!(other.is_err());
    }
}
