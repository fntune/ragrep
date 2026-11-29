//! Opaque pagination cursors for `/search` and `/search/batch` sections.
//!
//! A cursor encodes (a) the generation the prior page was served from and
//! (b) the position of the last hit returned. Encoding is base64url(JSON) so
//! it survives shell quoting and URL parsing without further escaping. Cursors
//! intentionally leak no internal state: clients should treat them as opaque
//! tokens and never construct them by hand.
//!
//! When a cursor's `generation_id` does not match the runtime's active
//! generation, callers should surface a `410 Gone` with the current
//! `generation_id` so the client can restart from page one.

use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine;
use serde::{Deserialize, Serialize};

/// Position within a search result list. `(score, order_key)` together form a
/// total order matching the stable tiebreaker used by retrieval: descending
/// score, then ascending chunk index within the active generation. `digest`
/// binds the cursor to its originating query/filter/mode/index (like
/// [`SnapshotCursor`]) so it can't be replayed against a different request and
/// silently skip valid results; `generation_id` pins the chunk array the
/// `order_key` indexes into.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Cursor {
    pub generation_id: String,
    pub digest: String,
    /// The caller's allow-list when the cursor was minted, as
    /// `search::scope_digest` gives it. Another list ends the pagination.
    #[serde(default)]
    pub scope: String,
    pub last_score: f64,
    pub last_order_key: usize,
    /// The page was ranked by BM25 because the embedder was unavailable, so
    /// `last_score` is a BM25 score and the next page is ranked by BM25 too.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub lexical: bool,
}

impl Cursor {
    /// Encode to a URL-safe base64 token. Never panics; the input is a small
    /// JSON document.
    pub fn encode(&self) -> String {
        let json = serde_json::to_vec(self).expect("cursor serialization");
        URL_SAFE_NO_PAD.encode(json)
    }

    /// Decode from a URL-safe base64 token. Returns an `Err` on malformed
    /// input — callers should map to `400 Bad Request`.
    pub fn decode(token: &str) -> Result<Self, CursorError> {
        let bytes = URL_SAFE_NO_PAD
            .decode(token.as_bytes())
            .map_err(|e| CursorError::Decode(format!("{e}")))?;
        serde_json::from_slice(&bytes).map_err(|e| CursorError::Decode(format!("{e}")))
    }
}

/// One entry of a reranked-hybrid result, carried verbatim in a snapshot cursor
/// so continuation pages are served without re-retrieving or re-reranking.
/// `order_key` indexes into the pinned generation's chunk array; the scores are
/// the page-1 values so the continuation response is identical.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TailEntry {
    pub order_key: usize,
    pub dense: f32,
    pub bm25: f32,
    pub rrf: f32,
    pub rerank: f32,
}

/// Cursor for reranked-hybrid pagination. Unlike the positional `Cursor`, it
/// carries the already-ranked remaining results so a continuation page slices
/// `tail` instead of calling the (non-deterministic) reranker again — the
/// reranker is not guaranteed to return identical scores across requests, so a
/// score-keyed cursor would drop/duplicate hits. `digest` binds the cursor to
/// the originating query/filter/mode/reranker so it cannot be replayed against
/// a different request; `generation_id` pins the chunk array the `order_key`s
/// index into.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SnapshotCursor {
    pub generation_id: String,
    pub digest: String,
    /// The caller's allow-list when the cursor was minted; see [`Cursor`].
    #[serde(default)]
    pub scope: String,
    /// Total filtered matches, echoed across pages when the caller opted into
    /// `total_matches` so continuation pages need not rescan the corpus.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_matches: Option<usize>,
    pub tail: Vec<TailEntry>,
}

impl SnapshotCursor {
    pub fn encode(&self) -> String {
        let json = serde_json::to_vec(self).expect("cursor serialization");
        URL_SAFE_NO_PAD.encode(json)
    }
}

/// A decoded cursor: either the positional `(score, order_key)` form used by
/// grep/semantic/non-reranked hybrid, or the snapshot form used by reranked
/// hybrid. `decode_any` distinguishes them by the presence of `tail`.
#[derive(Debug, Clone, PartialEq)]
pub enum Decoded {
    Positional(Cursor),
    Snapshot(SnapshotCursor),
}

impl Decoded {
    pub fn generation_id(&self) -> &str {
        match self {
            Decoded::Positional(c) => &c.generation_id,
            Decoded::Snapshot(s) => &s.generation_id,
        }
    }

    pub fn scope(&self) -> &str {
        match self {
            Decoded::Positional(c) => &c.scope,
            Decoded::Snapshot(s) => &s.scope,
        }
    }
}

/// Decode a token into whichever cursor shape it carries. A snapshot token has
/// a `tail` field; a positional token does not. Malformed input is an `Err`
/// that callers map to `400 Bad Request`.
pub fn decode_any(token: &str) -> Result<Decoded, CursorError> {
    let bytes = URL_SAFE_NO_PAD
        .decode(token.as_bytes())
        .map_err(|e| CursorError::Decode(format!("{e}")))?;
    let value: serde_json::Value =
        serde_json::from_slice(&bytes).map_err(|e| CursorError::Decode(format!("{e}")))?;
    if value.get("tail").is_some() {
        serde_json::from_value(value)
            .map(Decoded::Snapshot)
            .map_err(|e| CursorError::Decode(format!("{e}")))
    } else {
        serde_json::from_value(value)
            .map(Decoded::Positional)
            .map_err(|e| CursorError::Decode(format!("{e}")))
    }
}

#[derive(Debug, thiserror::Error)]
pub enum CursorError {
    #[error("invalid cursor: {0}")]
    Decode(String),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_preserves_fields() {
        let c = Cursor {
            generation_id: "0001234567890-abcd1234".into(),
            digest: "req-digest".into(),
            scope: String::new(),
            last_score: 0.873_456_78,
            last_order_key: 42,
            lexical: false,
        };
        let encoded = c.encode();
        let decoded = Cursor::decode(&encoded).unwrap();
        assert_eq!(c, decoded);
    }

    #[test]
    fn decode_rejects_garbage() {
        let err = Cursor::decode("not-a-real-cursor").unwrap_err();
        assert!(matches!(err, CursorError::Decode(_)));
    }

    #[test]
    fn decode_rejects_well_formed_base64_but_wrong_shape() {
        let token = URL_SAFE_NO_PAD.encode(b"{\"unexpected\":true}");
        let err = Cursor::decode(&token).unwrap_err();
        assert!(matches!(err, CursorError::Decode(_)));
    }

    #[test]
    fn encoded_token_is_url_safe() {
        let c = Cursor {
            generation_id: "a/b+c=d".into(),
            digest: "x/y+z=w".into(),
            scope: String::new(),
            last_score: 1.0,
            last_order_key: 9,
            lexical: false,
        };
        let encoded = c.encode();
        assert!(!encoded.contains('/'), "no slashes: {encoded}");
        assert!(!encoded.contains('+'), "no plus: {encoded}");
        assert!(!encoded.contains('='), "no padding: {encoded}");
    }

    #[test]
    fn snapshot_roundtrips_and_decode_any_routes_it() {
        let snap = SnapshotCursor {
            generation_id: "gen-1".into(),
            digest: "abc123".into(),
            scope: String::new(),
            total_matches: Some(7),
            tail: vec![
                TailEntry {
                    order_key: 3,
                    dense: 0.5,
                    bm25: 0.2,
                    rrf: 0.03,
                    rerank: 0.9,
                },
                TailEntry {
                    order_key: 1,
                    dense: 0.4,
                    bm25: 0.1,
                    rrf: 0.02,
                    rerank: 0.8,
                },
            ],
        };
        match decode_any(&snap.encode()).unwrap() {
            Decoded::Snapshot(s) => assert_eq!(s, snap),
            other => panic!("expected snapshot, got {other:?}"),
        }
    }

    #[test]
    fn decode_any_routes_positional_token() {
        let c = Cursor {
            generation_id: "g".into(),
            digest: "d".into(),
            scope: String::new(),
            last_score: 0.5,
            last_order_key: 2,
            lexical: false,
        };
        match decode_any(&c.encode()).unwrap() {
            Decoded::Positional(p) => assert_eq!(p, c),
            other => panic!("expected positional, got {other:?}"),
        }
    }
}
