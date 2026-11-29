//! Shared HTTP primitives reused across providers (embed and rerank).

pub mod breaker;
pub mod throttle;

/// A client builder for provider calls that follows no redirect. A provider
/// request carries the API key and document text or image bytes; for HTTP 307
/// and 308 a followed redirect sends both again to the host that `Location`
/// names. A redirect fails the call as an HTTP error instead.
pub fn client() -> reqwest::blocking::ClientBuilder {
    reqwest::blocking::Client::builder().redirect(reqwest::redirect::Policy::none())
}
