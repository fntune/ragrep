use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};

const MAX_RESPONSE_BYTES: usize = 16 * 1024 * 1024;
pub(crate) const CHROME_PROFILE_ENVIRONMENT: &[&str] = &[
    "CHROME_USER_DATA_DIR",
    "CHROME_CONFIG_HOME",
    "XDG_CONFIG_HOME",
    "LOCALAPPDATA",
];

#[derive(Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Manifest {
    pub id: String,
    pub version: String,
    pub protocol_version: u32,
    pub kind: String,
    pub runtime: String,
    pub entrypoint: String,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub config_schema: Value,
    #[serde(default)]
    pub capabilities: Vec<String>,
}

pub fn load_manifest(path: &Path) -> Result<(Manifest, PathBuf)> {
    let manifest_path = if path.is_dir() {
        let canonical = path.join("plugin.json");
        if canonical.exists() {
            canonical
        } else {
            path.join("manifest.json")
        }
    } else {
        path.to_path_buf()
    };
    let manifest_path = manifest_path
        .canonicalize()
        .context("source plugin manifest not found")?;
    let manifest: Manifest = serde_json::from_slice(&std::fs::read(&manifest_path)?)
        .context("invalid source plugin manifest")?;
    crate::ingest::plugin::validate_index_id(&manifest.id)?;
    if manifest.version.is_empty()
        || manifest.protocol_version != 1
        || manifest.kind != "ragrep-source"
    {
        bail!("unsupported source plugin manifest: expected ragrep-source protocolVersion 1");
    }
    if !matches!(manifest.runtime.as_str(), "node" | "native") {
        bail!("unsupported source plugin runtime")
    }
    let root = manifest_path
        .parent()
        .context("source plugin has no directory")?;
    let entrypoint = root
        .join(&manifest.entrypoint)
        .canonicalize()
        .context("source plugin entrypoint not found")?;
    if !entrypoint.starts_with(root) || !entrypoint.is_file() {
        bail!("source plugin entrypoint must be inside its package")
    }
    Ok((manifest, entrypoint))
}

pub fn validate_config(schema: &Value, config: &Value) -> Result<()> {
    validate_value(schema, config, "config")
}

fn validate_value(schema: &Value, value: &Value, path: &str) -> Result<()> {
    if let Some(kind) = schema.get("type").and_then(Value::as_str) {
        let valid = match kind {
            "object" => value.is_object(),
            "array" => value.is_array(),
            "string" => value.is_string(),
            "number" => value.is_number(),
            "integer" => value.as_i64().is_some() || value.as_u64().is_some(),
            "boolean" => value.is_boolean(),
            "null" => value.is_null(),
            _ => false,
        };
        if !valid {
            bail!("invalid source {path}: expected {kind}")
        }
    }
    if let Some(values) = schema.get("enum").and_then(Value::as_array) {
        if !values.contains(value) {
            bail!("invalid source {path}: unsupported value")
        }
    }
    if let Some(object) = value.as_object() {
        if let Some(required) = schema.get("required").and_then(Value::as_array) {
            for key in required.iter().filter_map(Value::as_str) {
                if !object.contains_key(key) {
                    bail!("invalid source {path}: missing {key}")
                }
            }
        }
        let properties = schema.get("properties").and_then(Value::as_object);
        for (key, field) in object {
            if let Some(field_schema) = properties.and_then(|p| p.get(key)) {
                validate_value(field_schema, field, &format!("{path}.{key}"))?;
            } else if schema.get("additionalProperties") == Some(&Value::Bool(false)) {
                bail!("invalid source {path}: unknown field {key}");
            }
        }
    }
    if let Some(items) = value.as_array() {
        if let Some(item_schema) = schema.get("items") {
            for item in items {
                validate_value(item_schema, item, path)?;
            }
        }
    }
    if let Some(number) = value.as_f64() {
        if schema
            .get("minimum")
            .and_then(Value::as_f64)
            .is_some_and(|n| number < n)
            || schema
                .get("maximum")
                .and_then(Value::as_f64)
                .is_some_and(|n| number > n)
        {
            bail!("invalid source {path}: number is out of range");
        }
    }
    if let Some(text) = value.as_str() {
        if schema
            .get("minLength")
            .and_then(Value::as_u64)
            .is_some_and(|n| text.chars().count() < n as usize)
        {
            bail!("invalid source {path}: value is too short");
        }
    }
    Ok(())
}

pub struct Process {
    child: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
    next_id: u64,
}

impl Process {
    pub async fn start(manifest: &Manifest, entrypoint: &Path, config: &Value) -> Result<Self> {
        Self::start_with_credentials(manifest, entrypoint, config, &json!({})).await
    }

    pub async fn start_with_credentials(
        manifest: &Manifest,
        entrypoint: &Path,
        config: &Value,
        credentials: &Value,
    ) -> Result<Self> {
        let mut command = if manifest.runtime == "node" {
            let mut command =
                Command::new(std::env::var_os("RAGREP_NODE_PATH").unwrap_or_else(|| "node".into()));
            command.arg(entrypoint);
            command
        } else {
            Command::new(entrypoint)
        };
        command.args(&manifest.args).env_clear();
        let chrome_profile_environment = if manifest.id == "chrome-bookmarks" {
            CHROME_PROFILE_ENVIRONMENT
        } else {
            &[]
        };
        for key in [
            "PATH",
            "HOME",
            "TMPDIR",
            "TEMP",
            "TMP",
            "LANG",
            "LC_ALL",
            "SSL_CERT_FILE",
            "SSL_CERT_DIR",
            "SystemRoot",
        ]
        .into_iter()
        .chain(chrome_profile_environment.iter().copied())
        {
            if let Some(value) = std::env::var_os(key) {
                command.env(key, value);
            }
        }
        command
            .current_dir(entrypoint.parent().context("entrypoint has no parent")?)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true);
        let mut child = command.spawn().context("starting source plugin")?;
        let input = child
            .stdin
            .take()
            .context("source plugin stdin unavailable")?;
        let output = BufReader::new(
            child
                .stdout
                .take()
                .context("source plugin stdout unavailable")?,
        );
        let mut process = Self {
            child,
            input,
            output,
            next_id: 1,
        };
        let result = process
            .call("initialize", json!({"protocolVersion":1}))
            .await?;
        if result.get("protocolVersion").and_then(Value::as_u64) != Some(1)
            || !result
                .get("capabilities")
                .and_then(Value::as_array)
                .is_some_and(|c| c.iter().any(|v| v == "sync"))
        {
            bail!("unsupported: source plugin does not support sync protocol 1");
        }
        process
            .call(
                "configure",
                json!({"config":config,"credentials":credentials}),
            )
            .await?;
        Ok(process)
    }

    pub async fn call(&mut self, method: &str, params: Value) -> Result<Value> {
        let id = self.next_id;
        self.next_id += 1;
        let mut line =
            serde_json::to_vec(&json!({"jsonrpc":"2.0","id":id,"method":method,"params":params}))?;
        line.push(b'\n');
        let response = tokio::time::timeout(Duration::from_secs(60), async {
            self.input.write_all(&line).await?;
            self.input.flush().await?;
            loop {
                let mut bytes = Vec::new();
                loop {
                    let buf = self.output.fill_buf().await?;
                    if buf.is_empty() {
                        bail!("source plugin closed its output")
                    }
                    let take = buf
                        .iter()
                        .position(|b| *b == b'\n')
                        .map_or(buf.len(), |n| n + 1);
                    if bytes.len() + take > MAX_RESPONSE_BYTES {
                        bail!("source plugin response is too large")
                    }
                    let finished = buf[take - 1] == b'\n';
                    bytes.extend_from_slice(&buf[..take]);
                    self.output.consume(take);
                    if finished {
                        break;
                    }
                }
                let response: Value = serde_json::from_slice(&bytes)
                    .context("invalid source plugin JSON-RPC response")?;
                if response.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
                    bail!("invalid source plugin JSON-RPC version")
                }
                if response.get("id").is_none() {
                    continue;
                }
                if response.get("id").and_then(Value::as_u64) != Some(id) {
                    bail!("source plugin response id mismatch")
                }
                if let Some(error) = response.get("error") {
                    // Provider messages can contain configured secrets or full URLs.
                    bail!(
                        "source plugin {method} failed (code {})",
                        error.get("code").and_then(Value::as_i64).unwrap_or(-32000)
                    );
                }
                return response
                    .get("result")
                    .cloned()
                    .context("source plugin response has no result");
            }
        })
        .await
        .context("source plugin request timed out")??;
        Ok(response)
    }

    pub async fn shutdown(mut self) {
        let _ =
            tokio::time::timeout(Duration::from_secs(1), self.call("shutdown", json!({}))).await;
        let _ = self.input.shutdown().await;
        if tokio::time::timeout(Duration::from_secs(1), self.child.wait())
            .await
            .is_err()
        {
            let _ = self.child.kill().await;
        }
    }

    pub async fn cancel(mut self) {
        let notification = format!(
            "{}\n",
            json!({"jsonrpc":"2.0","method":"cancel","params":{"id":self.next_id.saturating_sub(1)}})
        );
        let _ = tokio::time::timeout(
            Duration::from_millis(250),
            self.input.write_all(notification.as_bytes()),
        )
        .await;
        let _ = self.input.shutdown().await;
        if tokio::time::timeout(Duration::from_secs(1), self.child.wait())
            .await
            .is_err()
        {
            let _ = self.child.kill().await;
        }
    }
}
