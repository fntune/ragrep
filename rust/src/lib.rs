//! Run the Ragrep service or use its configuration loader from Rust.
//!
//! ```no_run
//! use std::path::Path;
//!
//! let config = ragrep::config::load(Some(Path::new("config.toml")))?;
//! let index_dir = config.index_dir();
//! # Ok::<(), anyhow::Error>(())
//! ```

pub use ragrep_engine::{embed, http, index, ingest, models, query};

pub mod cli;
pub mod config;
pub mod serve;
pub mod service;
pub mod source;
pub mod splash;
