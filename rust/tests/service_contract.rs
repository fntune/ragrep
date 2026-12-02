//! All client implementations consume this same v1 fixture set.
use ragrep::service::types::*;
use serde::de::DeserializeOwned;
use serde_json::Value;

fn parse<T: DeserializeOwned>(value: &Value) {
    serde_json::from_value::<T>(value.clone()).unwrap();
}

#[test]
fn public_dtos_accept_shared_v1_wire_fixtures() {
    let fixture: Value =
        serde_json::from_str(include_str!("fixtures/knowledge-service-v1.json")).unwrap();
    assert_eq!(fixture["protocolVersion"], 1);
    for case in fixture["cases"].as_array().unwrap() {
        let value = &case["value"];
        match case["schema"].as_str().unwrap() {
            "SearchRequest" => parse::<SearchRequest>(value),
            "AskRequest" => parse::<AskRequest>(value),
            "ResultPage" => parse::<ResultPage>(value),
            "Evidence" => parse::<Evidence>(value),
            "Source" => parse::<SourceStatus>(value),
            "RecordBatch" => parse::<RecordBatch>(value),
            "WriteReceipt" => parse::<WriteReceipt>(value),
            "Feedback" => parse::<Feedback>(value),
            "RecordRef" => parse::<RecordRef>(value),
            "Settings" => parse::<Settings>(value),
            "OperationEvent" => parse::<OperationEvent>(value),
            _ => {} // Non-DTO projections are validated by the SDK JSON Schema suites.
        }
    }
    let cases = fixture["cases"].as_array().unwrap();
    let request = |name| {
        serde_json::from_value::<SearchRequest>(
            cases.iter().find(|case| case["name"] == name).unwrap()["value"].clone(),
        )
        .unwrap()
    };
    assert!(request("searchOmittedScope").source_ids.is_none());
    assert!(request("searchNullScope").source_ids.is_none());
    assert_eq!(request("searchEmptyScope").source_ids, Some(vec![]));
    let page = |name| {
        serde_json::from_value::<ResultPage>(
            cases.iter().find(|case| case["name"] == name).unwrap()["value"].clone(),
        )
        .unwrap()
    };
    let timed = page("resultPage");
    assert_eq!(timed.latency_ms, 24.75);
    assert_eq!(timed.results[0].latency_ms, 12.5);
    let legacy = page("resultPageWithoutLatency");
    assert_eq!(legacy.latency_ms, 0.0);
    assert_eq!(legacy.results[0].latency_ms, 0.0);
}

#[tokio::test]
async fn http_mcp_is_opt_in_authenticated_and_rejects_cross_origin_requests() {
    use axum::{
        body::{to_bytes, Body},
        http::{Request, StatusCode},
    };
    use ragrep::service::{http, mcp::ServiceClient, KnowledgeRuntime};
    use tower::ServiceExt;
    let root = tempfile::tempdir().unwrap();
    let runtime = KnowledgeRuntime::open(
        root.path().to_path_buf(),
        std::env::current_exe().unwrap(),
        root.path().join("plugins"),
        Some("contract-token".into()),
    )
    .unwrap();
    let build = |token: Option<&str>, origin: Option<&str>| {
        let mut request = Request::builder()
            .method("POST")
            .uri("/mcp")
            .header("content-type", "application/json")
            .header("host", "127.0.0.1:1234");
        if let Some(token) = token {
            request = request.header("authorization", format!("Bearer {token}"));
        }
        if let Some(origin) = origin {
            request = request.header("origin", origin);
        }
        request
            .body(Body::from(
                r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#,
            ))
            .unwrap()
    };
    assert_eq!(
        http::router(runtime.clone())
            .oneshot(build(Some("contract-token"), None))
            .await
            .unwrap()
            .status(),
        StatusCode::NOT_FOUND
    );
    let client = ServiceClient::new("http://127.0.0.1:1234", "contract-token").unwrap();
    let router = http::router_with_mcp(runtime, Some(client));
    assert_eq!(
        router
            .clone()
            .oneshot(build(None, None))
            .await
            .unwrap()
            .status(),
        StatusCode::UNAUTHORIZED
    );
    assert_eq!(
        router
            .clone()
            .oneshot(build(
                Some("contract-token"),
                Some("https://untrusted.example")
            ))
            .await
            .unwrap()
            .status(),
        StatusCode::FORBIDDEN
    );
    let mut spoofed = build(Some("contract-token"), Some("http://untrusted.example"));
    spoofed
        .headers_mut()
        .insert("host", "untrusted.example".parse().unwrap());
    assert_eq!(
        router.clone().oneshot(spoofed).await.unwrap().status(),
        StatusCode::FORBIDDEN
    );
    let mut initialize = build(Some("contract-token"), None);
    *initialize.body_mut() = Body::from(
        r#"{"jsonrpc":"2.0","id":0,"method":"initialize","params":{"protocolVersion":"2025-11-25"}}"#,
    );
    let initialized = router.clone().oneshot(initialize).await.unwrap();
    assert_eq!(initialized.status(), StatusCode::OK);
    let session = initialized.headers().get("mcp-session-id").unwrap().clone();
    let mut listing = build(Some("contract-token"), Some("http://127.0.0.1:1234"));
    listing
        .headers_mut()
        .insert("mcp-session-id", session.clone());
    let response = router.clone().oneshot(listing).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let value: Value =
        serde_json::from_slice(&to_bytes(response.into_body(), 100_000).await.unwrap()).unwrap();
    assert_eq!(value["result"]["tools"].as_array().unwrap().len(), 5);
    let feedback = value["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|tool| tool["name"] == "feedback")
        .unwrap();
    assert_eq!(feedback["annotations"]["readOnlyHint"], false);
    assert_eq!(
        feedback["inputSchema"]["required"],
        serde_json::json!(["citationId", "query", "verdict"])
    );
    let deleted = router
        .clone()
        .oneshot(
            Request::builder()
                .method("DELETE")
                .uri("/mcp")
                .header("authorization", "Bearer contract-token")
                .header("mcp-session-id", session.clone())
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(deleted.status(), StatusCode::OK);
    let mut expired = build(Some("contract-token"), None);
    expired.headers_mut().insert("mcp-session-id", session);
    assert_eq!(
        router.oneshot(expired).await.unwrap().status(),
        StatusCode::NOT_FOUND
    );
}

#[tokio::test]
async fn malformed_v1_input_always_has_the_service_error_envelope() {
    use axum::{
        body::{to_bytes, Body},
        http::{Request, StatusCode},
    };
    use ragrep::service::{http, KnowledgeRuntime};
    use tower::ServiceExt;
    let root = tempfile::tempdir().unwrap();
    let runtime = KnowledgeRuntime::open(
        root.path().to_path_buf(),
        std::env::current_exe().unwrap(),
        root.path().join("plugins"),
        Some("contract-token".into()),
    )
    .unwrap();
    let router = http::router(runtime);
    for body in [
        "{not json",
        r#"{"query":42}"#,
        r#"{"query":"x","sourceIds":false}"#,
    ] {
        let response = router
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/search")
                    .header("authorization", "Bearer contract-token")
                    .header("content-type", "application/json")
                    .body(Body::from(body))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let value: Value =
            serde_json::from_slice(&to_bytes(response.into_body(), 10_000).await.unwrap()).unwrap();
        assert_eq!(value["error"]["code"], "invalidRequest");
        assert!(value["error"]["message"].is_string());
    }
}
