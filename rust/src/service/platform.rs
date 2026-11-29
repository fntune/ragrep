//! Optional operating-system capabilities. The portable service remains usable without a host.
use super::error::{Result, ServiceError};
use serde_json::{json, Value};

#[derive(Clone, Default)]
pub struct Platform {
    socket: Option<std::path::PathBuf>,
    token: Option<String>,
}

impl Platform {
    #[cfg(test)]
    pub(crate) fn test_socket(socket: std::path::PathBuf) -> Self {
        Self {
            socket: Some(socket),
            token: Some("platform-test".into()),
        }
    }
    pub fn from_env() -> Self {
        Self {
            socket: std::env::var_os("RAGREP_PLATFORM_SOCKET").map(Into::into),
            token: std::env::var("RAGREP_PLATFORM_TOKEN").ok(),
        }
    }

    /// Without a host there is nothing to publish to; pending work waits.
    pub fn connected(&self) -> bool {
        self.socket.is_some() && self.token.is_some()
    }

    pub async fn call(&self, action: &str, params: Value) -> Result<Value> {
        #[cfg(unix)]
        {
            use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
            let socket = self.socket.as_ref().ok_or_else(|| {
                ServiceError::setup("This operation requires the native platform host")
            })?;
            let token = self.token.as_ref().ok_or_else(|| {
                ServiceError::setup("Platform host authentication is unavailable")
            })?;
            let operation = async {
                let mut stream = tokio::net::UnixStream::connect(socket).await?;
                let mut bytes = serde_json::to_vec(
                    &json!({"version":1,"token":token,"action":action,"params":params}),
                )?;
                bytes.push(b'\n');
                stream.write_all(&bytes).await?;
                let mut reader = BufReader::new(stream);
                let mut response = Vec::new();
                loop {
                    let available = reader.fill_buf().await?;
                    if available.is_empty() {
                        break;
                    }
                    let end = available
                        .iter()
                        .position(|b| *b == b'\n')
                        .map(|i| i + 1)
                        .unwrap_or(available.len());
                    if response.len() + end > 32 * 1024 * 1024 {
                        return Err(ServiceError::internal("Platform response exceeds limit"));
                    }
                    let finished = available[end - 1] == b'\n';
                    response.extend_from_slice(&available[..end]);
                    reader.consume(end);
                    if finished {
                        break;
                    }
                }
                let value: Value = serde_json::from_slice(&response)?;
                if let Some(error) = value.get("error") {
                    return Err(ServiceError::new(
                        error["code"].as_str().unwrap_or("serviceUnavailable"),
                        error["message"]
                            .as_str()
                            .unwrap_or("Platform operation failed"),
                    ));
                }
                Ok(value.get("result").cloned().unwrap_or(Value::Null))
            };
            tokio::time::timeout(std::time::Duration::from_secs(60), operation)
                .await
                .map_err(|_| ServiceError::internal("Platform operation timed out"))?
        }
        #[cfg(not(unix))]
        {
            let _ = (action, params);
            Err(ServiceError::setup(
                "Native platform capabilities are unavailable on this operating system",
            ))
        }
    }

    pub async fn credentials(&self, reference: &str) -> Result<Value> {
        if let Some(name) = reference.strip_prefix("env:") {
            if name.is_empty() || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
                return Err(ServiceError::invalid(
                    "Invalid environment credential reference",
                ));
            }
            let value = std::env::var(name).map_err(|_| {
                ServiceError::setup(format!("Credential reference {reference} is unavailable"))
            })?;
            return Ok(serde_json::from_str(&value)
                .unwrap_or_else(|_| json!({"accessToken":value,"token":value,"apiKey":value})));
        }
        let value = self
            .call("credential.read", json!({"reference":reference}))
            .await?;
        value
            .get("credentials")
            .cloned()
            .ok_or_else(|| ServiceError::setup("Credential reference is unavailable"))
    }
}
