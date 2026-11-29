//! Voyage AI rerank — direct HTTP, no SDK.
//!
//! Retries on 429, 5xx, and transport errors using the shared `Throttle`
//! backoff. Persistent failure surfaces as an `Err`; the caller
//! (`query::rerank::rerank`) converts that to a `RerankOutcome::degraded`
//! and falls back to RRF ordering rather than failing the whole search.

use std::env;
use std::thread;
use std::time::Duration;

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};

use crate::http::throttle::Throttle;

use super::Item;

const PROD_BASE: &str = "https://api.voyageai.com/v1";
const ENV_KEY: &str = "VOYAGE_API_KEY";
/// Override the base URL (e.g. `http://127.0.0.1:PORT/v1` in tests).
const ENV_BASE_URL: &str = "RAGREP_VOYAGE_RERANK_URL";
/// Per-attempt HTTP timeout. Kept at/under the serve request timeout (~8s) so a
/// stalled reranker cannot pin a blocking thread far past the point the request
/// itself was abandoned; the circuit breaker (see `super::breaker`) then stops
/// issuing calls entirely once failures accumulate.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(8);
/// Per-call retry budget on transient errors (rate-limit, 5xx, transport). Low
/// by design: rerank is a degradable in-request pass, not a background job — a
/// couple of fast attempts then fall back to RRF rather than burn the request.
const MAX_ATTEMPTS: u32 = 2;

#[derive(Serialize)]
struct Request<'a> {
    model: &'a str,
    query: &'a str,
    documents: &'a [&'a str],
    top_k: usize,
}

#[derive(Deserialize)]
struct Response {
    data: Vec<Entry>,
}

#[derive(Deserialize)]
struct Entry {
    index: usize,
    relevance_score: f32,
}

pub fn rerank(model: &str, query: &str, docs: &[&str], top_k: usize) -> Result<Vec<Item>> {
    if docs.is_empty() {
        return Ok(Vec::new());
    }
    let api_key = env::var(ENV_KEY)
        .map_err(|_| anyhow!("{ENV_KEY} is not set (add to .env or export it)"))?;
    let base = env::var(ENV_BASE_URL).unwrap_or_else(|_| PROD_BASE.to_string());
    rerank_with(&base, &api_key, model, query, docs, top_k)
}

/// Inner entry point: the retry loop. Public-in-crate so integration tests can
/// inject a mock URL directly without racing env vars under `cargo test`.
pub(crate) fn rerank_with(
    base: &str,
    api_key: &str,
    model: &str,
    query: &str,
    docs: &[&str],
    top_k: usize,
) -> Result<Vec<Item>> {
    if docs.is_empty() {
        return Ok(Vec::new());
    }
    let client = crate::http::client()
        .timeout(REQUEST_TIMEOUT)
        .build()
        .context("building HTTP client")?;

    // Rerank is per-query: start fast, back off on signal.
    let mut throttle = Throttle::new(1.0, 0.1, 30.0);
    let mut attempt = 0u32;
    let mut last_reason: Option<String> = None;

    loop {
        attempt += 1;
        match send_once(&client, base, api_key, model, query, docs, top_k) {
            Step::Ok(items) => return Ok(items),
            Step::Retriable {
                retry_after,
                reason,
            } => {
                if attempt >= MAX_ATTEMPTS {
                    bail!(
                        "Voyage rerank: retry budget exhausted ({MAX_ATTEMPTS} attempts) — last: {reason}"
                    );
                }
                throttle.on_rate_limit(retry_after);
                tracing::warn!(
                    target: "ragrep::rerank",
                    "voyage rerank retriable failure; sleeping {:.1}s (attempt {}/{}, reason: {})",
                    throttle.delay,
                    attempt,
                    MAX_ATTEMPTS,
                    reason
                );
                last_reason = Some(reason);
                thread::sleep(Duration::from_secs_f32(throttle.delay));
                continue;
            }
            Step::Fatal(e) => {
                if let Some(reason) = last_reason {
                    return Err(e).context(format!(
                        "after {} retriable attempts: {reason}",
                        attempt - 1
                    ));
                }
                return Err(e);
            }
        }
    }
}

enum Step {
    Ok(Vec<Item>),
    Retriable {
        retry_after: Option<f32>,
        reason: String,
    },
    Fatal(anyhow::Error),
}

#[allow(clippy::too_many_arguments)]
fn send_once(
    client: &reqwest::blocking::Client,
    base: &str,
    api_key: &str,
    model: &str,
    query: &str,
    docs: &[&str],
    top_k: usize,
) -> Step {
    let url = format!("{base}/rerank");
    let send_result = client
        .post(&url)
        .bearer_auth(api_key)
        .json(&Request {
            model,
            query,
            documents: docs,
            top_k,
        })
        .send();

    let resp = match send_result {
        Ok(r) => r,
        Err(e) if e.is_connect() || e.is_timeout() => {
            return Step::Retriable {
                retry_after: None,
                reason: format!("transport: {e}"),
            };
        }
        Err(e) => {
            return Step::Fatal(anyhow::Error::new(e).context("sending rerank request"));
        }
    };

    let status = resp.status();
    if status.is_success() {
        match resp.json::<Response>() {
            Ok(payload) => match items_from_response(payload, docs.len()) {
                Ok(items) => Step::Ok(items),
                // Malformed indices are a fatal parse failure: surfacing an Err
                // lets the caller degrade hybrid to RRF order rather than serve
                // a silently dropped/duplicated hit set.
                Err(e) => Step::Fatal(e),
            },
            Err(e) => Step::Fatal(anyhow::Error::new(e).context("parsing rerank response")),
        }
    } else if status.as_u16() == 429 || status.is_server_error() {
        let retry_after = parse_retry_after_header(resp.headers());
        let body = resp.text().unwrap_or_default();
        Step::Retriable {
            retry_after,
            reason: format!("HTTP {status} — {body}"),
        }
    } else {
        let body = resp.text().unwrap_or_default();
        Step::Fatal(anyhow!("Voyage rerank failed: HTTP {status} — {body}"))
    }
}

/// Convert a parsed response into validated items. `pool_size` is the number of
/// documents sent to the reranker; every returned `index` must address a
/// document in `[0, pool_size)` and appear at most once. A response that points
/// past the pool or repeats an index is rejected, so the hybrid path falls back
/// to RRF order instead of dropping or double-counting hits.
fn items_from_response(payload: Response, pool_size: usize) -> Result<Vec<Item>> {
    let mut seen = vec![false; pool_size];
    let mut items = Vec::with_capacity(payload.data.len());
    for e in payload.data {
        if e.index >= pool_size {
            bail!(
                "Voyage rerank: index {} out of range for pool of {pool_size}",
                e.index
            );
        }
        if std::mem::replace(&mut seen[e.index], true) {
            bail!("Voyage rerank: duplicate index {} in response", e.index);
        }
        items.push(Item {
            index: e.index,
            score: e.relevance_score,
        });
    }
    Ok(items)
}

fn parse_retry_after_header(headers: &reqwest::header::HeaderMap) -> Option<f32> {
    let raw = headers.get(reqwest::header::RETRY_AFTER)?.to_str().ok()?;
    raw.trim().parse::<f32>().ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};
    use std::thread;

    /// Tiny single-shot HTTP responder. Binds 127.0.0.1:0, accepts `responses.len()`
    /// connections, and replies with each canned raw HTTP response in order.
    /// Returns the bound base URL ("http://127.0.0.1:PORT/v1") and a join handle.
    fn mock_server(responses: Vec<&'static str>) -> (String, Arc<Mutex<Vec<String>>>) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let port = listener.local_addr().unwrap().port();
        let received = Arc::new(Mutex::new(Vec::<String>::new()));
        let recv_clone = Arc::clone(&received);

        thread::spawn(move || {
            for (i, raw) in responses.iter().enumerate() {
                let (mut stream, _) = match listener.accept() {
                    Ok(s) => s,
                    Err(_) => return,
                };
                // Drain the request (just consume headers; body is ignored).
                let mut reader = BufReader::new(stream.try_clone().expect("clone"));
                let mut buf = String::new();
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap_or(0) == 0 {
                        break;
                    }
                    buf.push_str(&line);
                    if line == "\r\n" {
                        break;
                    }
                }
                recv_clone
                    .lock()
                    .unwrap()
                    .push(format!("req{i}: {} bytes", buf.len()));
                let _ = stream.write_all(raw.as_bytes());
                let _ = stream.flush();
            }
        });

        (format!("http://127.0.0.1:{port}/v1"), received)
    }

    const OK_BODY: &str = concat!(
        "HTTP/1.1 200 OK\r\n",
        "content-type: application/json\r\n",
        "content-length: 56\r\n",
        "connection: close\r\n",
        "\r\n",
        r#"{"data":[{"index":0,"relevance_score":0.9}]}            "#
    );

    // 200 OK whose only item points past the (single-doc) pool.
    const OK_INDEX_OUT_OF_RANGE: &str = concat!(
        "HTTP/1.1 200 OK\r\n",
        "content-type: application/json\r\n",
        "content-length: 44\r\n",
        "connection: close\r\n",
        "\r\n",
        r#"{"data":[{"index":5,"relevance_score":0.9}]}"#
    );

    const RATE_LIMIT_503: &str = concat!(
        "HTTP/1.1 503 Service Unavailable\r\n",
        "content-length: 9\r\n",
        "connection: close\r\n",
        "\r\n",
        "try later"
    );

    const RATE_LIMIT_429_WITH_RETRY_AFTER: &str = concat!(
        "HTTP/1.1 429 Too Many Requests\r\n",
        "retry-after: 0\r\n",
        "content-length: 7\r\n",
        "connection: close\r\n",
        "\r\n",
        "slowing"
    );

    const FATAL_400: &str = concat!(
        "HTTP/1.1 400 Bad Request\r\n",
        "content-length: 3\r\n",
        "connection: close\r\n",
        "\r\n",
        "bad"
    );

    #[test]
    fn retries_on_5xx_then_succeeds() {
        let (base, _received) = mock_server(vec![RATE_LIMIT_503, OK_BODY]);
        let out = rerank_with(&base, "test-key", "rerank-2.5", "q", &["doc"], 1).unwrap();
        assert_eq!(out.len(), 1);
        assert!((out[0].score - 0.9).abs() < 1e-3);
    }

    #[test]
    fn retries_on_429_honoring_retry_after_zero() {
        let (base, _received) = mock_server(vec![RATE_LIMIT_429_WITH_RETRY_AFTER, OK_BODY]);
        let out = rerank_with(&base, "test-key", "rerank-2.5", "q", &["doc"], 1).unwrap();
        assert_eq!(out.len(), 1);
    }

    #[test]
    fn exhausts_retry_budget_returns_err() {
        let responses = vec![
            RATE_LIMIT_503,
            RATE_LIMIT_503,
            RATE_LIMIT_503,
            RATE_LIMIT_503,
            RATE_LIMIT_503,
        ];
        let (base, _received) = mock_server(responses);
        let err = rerank_with(&base, "test-key", "rerank-2.5", "q", &["doc"], 1).unwrap_err();
        assert!(format!("{err:#}").contains("retry budget exhausted"));
    }

    #[test]
    fn non_retriable_4xx_returns_immediately() {
        let (base, _received) = mock_server(vec![FATAL_400]);
        let err = rerank_with(&base, "test-key", "rerank-2.5", "q", &["doc"], 1).unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("HTTP 400"));
        assert!(!msg.contains("retry budget"));
    }

    #[test]
    fn empty_docs_returns_empty_without_network() {
        let out = rerank_with(
            "http://127.0.0.1:1", // would refuse to connect if hit
            "test-key",
            "rerank-2.5",
            "q",
            &[],
            1,
        )
        .unwrap();
        assert!(out.is_empty());
    }

    fn response(indices: &[usize]) -> Response {
        Response {
            data: indices
                .iter()
                .map(|&index| Entry {
                    index,
                    relevance_score: 0.5,
                })
                .collect(),
        }
    }

    #[test]
    fn items_from_response_accepts_in_range_unique_indices() {
        let items = items_from_response(response(&[2, 0, 1]), 3).unwrap();
        assert_eq!(
            items.iter().map(|i| i.index).collect::<Vec<_>>(),
            vec![2, 0, 1]
        );
    }

    #[test]
    fn items_from_response_rejects_out_of_range_index() {
        let err = items_from_response(response(&[0, 3]), 3).unwrap_err();
        assert!(format!("{err}").contains("out of range"), "{err}");
    }

    #[test]
    fn items_from_response_rejects_duplicate_index() {
        let err = items_from_response(response(&[1, 1]), 3).unwrap_err();
        assert!(format!("{err}").contains("duplicate"), "{err}");
    }

    #[test]
    fn out_of_range_index_in_200_surfaces_as_err() {
        // A 200 whose index addresses past the single-doc pool must fail (not
        // silently drop the hit) so the hybrid caller degrades to RRF order.
        let (base, _received) = mock_server(vec![OK_INDEX_OUT_OF_RANGE]);
        let err = rerank_with(&base, "test-key", "rerank-2.5", "q", &["doc"], 1).unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("out of range"), "{msg}");
        assert!(!msg.contains("retry budget"), "{msg}");
    }
}
