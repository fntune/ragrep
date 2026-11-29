//! Transient, source-scoped credentials supplied by a managed parent.

use std::time::Duration;

use anyhow::{bail, Context, Result};
use serde_json::{json, Value};

pub(super) async fn resolve(source_id: &str, credential_ref: Option<&str>) -> Result<Value> {
    let Some(credential_ref) = credential_ref else {
        return Ok(json!({}));
    };
    let address = std::env::var("RAGREP_CREDENTIAL_BROKER_URL")
        .context("authentication required: credential broker is not configured")?;
    let token = std::env::var("RAGREP_CREDENTIAL_BROKER_TOKEN")
        .context("authentication required: credential broker capability is missing")?;
    resolve_from(source_id, credential_ref, &address, &token).await
}

async fn resolve_from(
    source_id: &str,
    credential_ref: &str,
    address: &str,
    token: &str,
) -> Result<Value> {
    if token.is_empty() {
        bail!("authentication required: credential broker capability is missing");
    }
    let url = reqwest::Url::parse(address).context("invalid credential broker address")?;
    let loopback = url.host_str().is_some_and(|host| {
        host.eq_ignore_ascii_case("localhost")
            || host
                .trim_matches(['[', ']'])
                .parse::<std::net::IpAddr>()
                .is_ok_and(|ip| ip.is_loopback())
    });
    if !loopback
        || !matches!(url.scheme(), "http" | "https")
        || !url.username().is_empty()
        || url.password().is_some()
    {
        bail!("credential broker must use an authenticated loopback endpoint");
    }
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(10))
        .redirect(reqwest::redirect::Policy::none())
        .build()?;
    let mut response = client
        .post(url)
        .bearer_auth(token)
        .json(&json!({"source_id":source_id,"credential_ref":credential_ref}))
        .send()
        .await
        .map_err(|_| anyhow::anyhow!("authentication required: credential broker unavailable"))?;
    if !response.status().is_success() {
        bail!("authentication required: source credentials unavailable");
    }
    let mut bytes = Vec::new();
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|_| anyhow::anyhow!("invalid credential broker response"))?
    {
        if bytes.len() + chunk.len() > 65_536 {
            bail!("credential broker response is too large");
        }
        bytes.extend_from_slice(&chunk);
    }
    let response: Value =
        serde_json::from_slice(&bytes).context("invalid credential broker response")?;
    let credentials = response
        .get("credentials")
        .filter(|value| value.is_object())
        .context("invalid credential broker response")?;
    Ok(credentials.clone())
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{http::HeaderMap, routing::post, Json, Router};

    #[tokio::test]
    async fn broker_receives_only_source_reference_and_capability() {
        let app = Router::new().route(
            "/credentials",
            post(|headers: HeaderMap, Json(body): Json<Value>| async move {
                assert_eq!(headers["authorization"], "Bearer engine-capability");
                assert_eq!(
                    body,
                    json!({"source_id":"notes","credential_ref":"vault-ref"})
                );
                Json(json!({"credentials":{"accessToken":"transient-fixture-token"}}))
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/credentials", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let credentials = resolve_from("notes", "vault-ref", &url, "engine-capability")
            .await
            .unwrap();
        assert_eq!(credentials["accessToken"], "transient-fixture-token");
        server.abort();
    }

    #[tokio::test]
    async fn broker_is_loopback_only_and_does_not_follow_redirects() {
        assert!(
            resolve_from("notes", "ref", "https://example.com/credentials", "token")
                .await
                .unwrap_err()
                .to_string()
                .contains("loopback")
        );
        let app = Router::new().route(
            "/credentials",
            post(|| async {
                axum::response::Redirect::temporary("https://example.com/credentials")
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/credentials", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let error = resolve_from("notes", "ref", &url, "token")
            .await
            .unwrap_err()
            .to_string();
        assert_eq!(
            error,
            "authentication required: source credentials unavailable"
        );
        server.abort();
    }
}
