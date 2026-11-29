use std::{
    env, os::unix::fs::PermissionsExt, path::PathBuf, process::Command, sync::OnceLock,
    time::Duration,
};

use anyhow::{Context as _, Result, anyhow, bail, ensure};
use eventsource_stream::Eventsource;
use futures_util::StreamExt;
use reqwest::{Method, Response, StatusCode, Url};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
    net::UnixStream,
    runtime::Runtime,
    sync::mpsc,
};

static RUNTIME: OnceLock<Runtime> = OnceLock::new();
const PLATFORM_LIMIT: u64 = 64 * 1024 * 1024;

pub fn runtime() -> &'static Runtime {
    RUNTIME.get_or_init(|| Runtime::new().expect("start desktop I/O runtime"))
}

#[derive(Clone, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
struct Discovery {
    address: Url,
    token: String,
    platform_token: Option<String>,
}

#[derive(Clone)]
pub struct Client {
    discovery: Discovery,
    socket: PathBuf,
    http: reqwest::Client,
}

pub fn data_root() -> Result<PathBuf> {
    if let Some(path) = env::var_os("RAGREP_DATA_DIR").filter(|path| !path.is_empty()) {
        return Ok(path.into());
    }
    let home = objc2_foundation::NSFileManager::defaultManager()
        .homeDirectoryForCurrentUser()
        .path()
        .context("Could not determine your home directory.")?
        .to_string();
    let home = PathBuf::from(home);
    Ok(home.join("Library/Application Support/Ragrep"))
}

pub fn launch_host() -> Result<()> {
    let executable = env::current_exe()?;
    let contents = executable
        .parent()
        .and_then(std::path::Path::parent)
        .context("Ragrep must be run from its application bundle.")?;
    let host = contents.join("Library/LoginItems/RagrepHost.app");
    ensure!(
        host.is_dir(),
        "The background host is missing from this app bundle."
    );
    let mut command = Command::new("/usr/bin/open");
    command.arg("-g").arg("-a").arg(host);
    if let Some(data_dir) = env::var_os("RAGREP_DATA_DIR") {
        let mut assignment = std::ffi::OsString::from("RAGREP_DATA_DIR=");
        assignment.push(data_dir);
        command.arg("-n").arg("--env").arg(assignment);
    }
    ensure!(
        command.status()?.success(),
        "Could not open the background host."
    );
    Ok(())
}

impl Client {
    pub fn discover_reusing(previous: Option<&Self>) -> Result<Self> {
        Self::discover_at(data_root()?, previous)
    }

    pub(crate) fn discover_at(root: PathBuf, previous: Option<&Self>) -> Result<Self> {
        let path = root.join("macos-connection.json");
        let file = std::fs::File::open(path).context("Waiting for the background service.")?;
        ensure!(
            file.metadata()?.permissions().mode() & 0o077 == 0,
            "The service discovery file must be private."
        );
        let discovery: Discovery = serde_json::from_reader(file)?;
        ensure!(
            discovery.address.scheme() == "http"
                && matches!(
                    discovery.address.host_str(),
                    Some("127.0.0.1" | "localhost" | "[::1]")
                )
                && discovery.address.username().is_empty()
                && discovery.address.password().is_none()
                && !discovery.token.is_empty(),
            "The local service address is invalid."
        );
        let socket = root.join("platform.sock");
        if let Some(previous) = previous
            && previous.discovery == discovery
            && previous.socket == socket
        {
            return Ok(previous.clone());
        }
        let http = reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(Duration::from_secs(2))
            .timeout(Duration::from_secs(120))
            .build()?;
        Ok(Self {
            discovery,
            socket,
            http,
        })
    }

    pub fn same_connection(&self, other: &Self) -> bool {
        self.discovery == other.discovery && self.socket == other.socket
    }

    fn request(
        &self,
        method: Method,
        path: &str,
        body: Option<Value>,
    ) -> Result<reqwest::RequestBuilder> {
        ensure!(path.starts_with("/v1/"), "Invalid service route.");
        let url = self.discovery.address.join(path)?;
        ensure!(
            url.origin() == self.discovery.address.origin() && url.path().starts_with("/v1/"),
            "Invalid service route."
        );
        let mut request = self
            .http
            .request(method, url)
            .bearer_auth(&self.discovery.token);
        if let Some(body) = body {
            request = request.json(&body);
        }
        Ok(request)
    }

    pub async fn call(&self, method: Method, path: &str, body: Option<Value>) -> Result<Value> {
        let response = check(self.request(method, path, body)?.send().await?).await?;
        let bytes = response.bytes().await?;
        if bytes.is_empty() {
            return Ok(Value::Null);
        }
        Ok(serde_json::from_slice(&bytes)?)
    }

    pub async fn ask(&self, body: Value, sender: &mpsc::Sender<Value>) -> Result<()> {
        let response = check(
            self.request(Method::POST, "/v1/ask", Some(body))?
                .header(reqwest::header::ACCEPT, "text/event-stream")
                .send()
                .await?,
        )
        .await?;
        let mut events = response.bytes_stream().eventsource();
        let mut retrieval = None;
        let mut generation = None;
        while let Some(event) = events.next().await {
            let event = event.context("The answer stream disconnected.")?;
            let value: Value =
                serde_json::from_str(&event.data).context("Invalid answer event.")?;
            match (value["type"].as_str(), value["data"]["stage"].as_str()) {
                (Some("progress"), Some("retrieving")) => {
                    retrieval.get_or_insert_with(|| crate::timing::span("Ask retrieval"));
                }
                (Some("results"), _) => drop(retrieval.take()),
                (Some("progress"), Some("answering")) => {
                    generation.get_or_insert_with(|| crate::timing::span("Ask generation"));
                }
                (Some("completed" | "error" | "cancelled"), _) => drop(generation.take()),
                _ => {}
            }
            if sender.send(value).await.is_err() {
                return Ok(());
            }
        }
        Ok(())
    }

    pub async fn platform(&self, method: &str, params: Value) -> Result<Value> {
        let token = self
            .discovery
            .platform_token
            .as_ref()
            .context("The macOS helper is unavailable.")?;
        tokio::time::timeout(Duration::from_secs(30), async {
            let mut stream = UnixStream::connect(&self.socket)
                .await
                .context("The macOS helper is unavailable.")?;
            let mut body = serde_json::to_vec(
                &json!({"version":1,"token":token,"action":method,"params":params}),
            )?;
            body.push(b'\n');
            stream.write_all(&body).await?;
            stream.shutdown().await?;
            let mut bytes = Vec::new();
            BufReader::new(stream)
                .take(PLATFORM_LIMIT + 1)
                .read_until(b'\n', &mut bytes)
                .await?;
            ensure!(
                bytes.len() as u64 <= PLATFORM_LIMIT,
                "The helper response exceeds the size limit."
            );
            let response: Value = serde_json::from_slice(&bytes)?;
            if !response["error"].is_null() {
                bail!(
                    "{}",
                    response["error"]["message"]
                        .as_str()
                        .unwrap_or("The macOS helper request failed.")
                );
            }
            Ok(response["result"].clone())
        })
        .await
        .context("The macOS helper timed out.")?
    }
}

/// The service answered with a client error status, so it did not apply the request.
#[derive(Debug)]
pub struct Rejected {
    pub status: StatusCode,
    pub message: String,
}

impl std::fmt::Display for Rejected {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for Rejected {}

async fn check(response: Response) -> Result<Response> {
    let status = response.status();
    if status.is_success() {
        return Ok(response);
    }
    let body = response.json::<Value>().await.unwrap_or(Value::Null);
    let message = body["error"]["message"]
        .as_str()
        .or_else(|| body["error"].as_str())
        .map_or_else(
            || format!("Service request failed ({status})."),
            str::to_owned,
        );
    Err(if status.is_client_error() {
        Rejected { status, message }.into()
    } else {
        anyhow!(message)
    })
}

pub fn segment(value: &str) -> String {
    url::form_urlencoded::byte_serialize(value.as_bytes())
        .collect::<String>()
        .replace('+', "%20")
}

pub fn text(value: &Value) -> &str {
    value.as_str().unwrap_or_default()
}

pub fn list(value: &Value) -> &[Value] {
    value.as_array().map(Vec::as_slice).unwrap_or_default()
}
