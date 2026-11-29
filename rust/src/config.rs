pub use ragrep_engine::config::*;

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

const ENV_VAR_CONFIG: &str = "RAGREP_CONFIG";
const ENV_VAR_INDEX_DIR: &str = "RAGREP_INDEX_DIR";

fn apply_env_overrides(cfg: &mut Config) {
    if let Some(index_dir) = index_dir_env_override() {
        cfg.data.index_dir = index_dir;
    }
}

pub fn index_dir_env_override() -> Option<String> {
    env_non_empty(ENV_VAR_INDEX_DIR)
}

fn env_non_empty(key: &str) -> Option<String> {
    std::env::var(key).ok().and_then(|value| {
        let trimmed = value.trim();
        (!trimmed.is_empty()).then(|| trimmed.to_string())
    })
}

/// Load both `.env` files when present: the working directory's file first, then the user's.
/// Each file sets only variables that are absent from the environment.
pub fn load_env_files() {
    let mut candidates: Vec<PathBuf> = vec![PathBuf::from(".env")];
    if let Some(home) = dirs_home() {
        candidates.push(home.join(".config").join("ragrep").join(".env"));
    }
    for p in candidates {
        let _ = dotenvy::from_path(&p);
    }
}

/// Look for `config.toml` in this order: explicit path, `RAGREP_CONFIG`, working
/// directory, then the user's `.config/ragrep` directory.
pub fn find_config_path(explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = explicit {
        return Some(p.to_path_buf());
    }
    if let Ok(p) = std::env::var(ENV_VAR_CONFIG) {
        return Some(PathBuf::from(p));
    }
    let cwd = PathBuf::from("config.toml");
    if cwd.exists() {
        return Some(cwd);
    }
    if let Some(home) = dirs_home() {
        let xdg = home.join(".config").join("ragrep").join("config.toml");
        if xdg.exists() {
            return Some(xdg);
        }
    }
    None
}

/// Load config from TOML file. Falls back to defaults when no file is found.
pub fn load(path: Option<&Path>) -> Result<Config> {
    let resolved = find_config_path(path);
    let mut cfg: Config = match resolved {
        Some(p) if p.exists() => {
            let raw = fs::read_to_string(&p).with_context(|| format!("reading {}", p.display()))?;
            toml::from_str(&raw).with_context(|| format!("parsing {}", p.display()))?
        }
        _ => Config::default(),
    };
    apply_env_overrides(&mut cfg);
    cfg.validate()?;
    Ok(cfg)
}

fn dirs_home() -> Option<PathBuf> {
    std::env::var_os("HOME").map(PathBuf::from)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    fn with_index_dir_env<T>(value: Option<&str>, f: impl FnOnce() -> T) -> T {
        let _guard = ENV_LOCK.lock().unwrap();
        let previous = std::env::var_os(ENV_VAR_INDEX_DIR);
        match value {
            Some(value) => std::env::set_var(ENV_VAR_INDEX_DIR, value),
            None => std::env::remove_var(ENV_VAR_INDEX_DIR),
        }
        let out = f();
        match previous {
            Some(value) => std::env::set_var(ENV_VAR_INDEX_DIR, value),
            None => std::env::remove_var(ENV_VAR_INDEX_DIR),
        }
        out
    }

    #[test]
    fn load_applies_index_dir_env_override() {
        with_index_dir_env(Some("env-index"), || {
            let dir = tempfile::tempdir().unwrap();
            let config_path = dir.path().join("config.toml");
            fs::write(
                &config_path,
                r#"
                [data]
                index_dir = "config-index"
                "#,
            )
            .unwrap();

            let cfg = load(Some(&config_path)).unwrap();

            assert_eq!(cfg.data.index_dir, "env-index");
        });
    }

    #[test]
    fn load_ignores_empty_index_dir_env_override() {
        with_index_dir_env(Some("   "), || {
            let dir = tempfile::tempdir().unwrap();
            let config_path = dir.path().join("config.toml");
            fs::write(
                &config_path,
                r#"
                [data]
                index_dir = "config-index"
                "#,
            )
            .unwrap();

            let cfg = load(Some(&config_path)).unwrap();

            assert_eq!(cfg.data.index_dir, "config-index");
        });
    }
}
