//! Metadata filters + relative-date parsing.
//!
//! Metadata filters match by exact, type-aware value: strings compare
//! case-insensitively, ints/floats numerically — so `status=2` matches only
//! `2`, never `20`/`12`/`status_2`. Filters AND together; a missing key fails
//! the match.
//!
//! Date format is YYYY-MM-DD; relative shorthand `Nd`/`Nw`/`Nm`/`Ny` resolves
//! against today. `--after`/`--before` test the first present of the
//! [`DATE_KEYS`] (`date`, then the connector timestamps), not only `date`.

use std::collections::BTreeMap;

use anyhow::{anyhow, bail, Result};
use serde::{Deserialize, Serialize};
use time::macros::format_description;
use time::{Date, Duration, OffsetDateTime};

use crate::index::chunks::{Meta, Value};
use crate::models::MetaValue;

const DAYS_IN_MONTH: i64 = 30;
const DAYS_IN_YEAR: i64 = 365;

/// Metadata keys consulted for `--after`/`--before`, first present wins: an
/// explicit `date`, then the timestamps the shipped connectors emit (freshdesk
/// `updated_at`/`created_at`, youtube `published_at`/`updated_at`). The value's
/// first 10 chars must be `YYYY-MM-DD`.
const DATE_KEYS: [&str; 4] = ["date", "updated_at", "created_at", "published_at"];

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ValueKey {
    Str(String),
    Int(i64),
}

/// A typed metadata clause. Clauses AND together with each other and with the
/// legacy `filter`/`after`/`before` fields; a missing key fails the match.
///
/// JSON shape, tagged by `op`:
/// `{"op":"eq","key":"kind","value":"note"}` (value is a string, integer or
/// float, compared with the same type only; strings case-insensitively),
/// `{"op":"contains","key":"site","needle":"git"}` (case-insensitive substring
/// of a string value), and `{"op":"range","key":"created","min":1,"max":2}`
/// (inclusive bounds on an integer value; either bound may be omitted).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum Clause {
    Eq {
        key: String,
        value: MetaValue,
    },
    Contains {
        key: String,
        needle: String,
    },
    Range {
        key: String,
        #[serde(default)]
        min: Option<i64>,
        #[serde(default)]
        max: Option<i64>,
    },
}

impl Clause {
    pub fn key(&self) -> &str {
        match self {
            Self::Eq { key, .. } | Self::Contains { key, .. } | Self::Range { key, .. } => key,
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.key().is_empty() {
            bail!("invalid query: filter clause key is required");
        }
        if let Self::Range {
            key,
            min: None,
            max: None,
        } = self
        {
            bail!("invalid query: range clause on {key:?} needs min or max");
        }
        Ok(())
    }

    /// The accelerator term for this clause, when the metadata equality index
    /// can answer it exactly.
    pub fn term(&self) -> Option<Term> {
        let Self::Eq { key, value } = self else {
            return None;
        };
        index_value_key(value.into()).map(|value| Term {
            key: key.clone(),
            values: vec![value],
        })
    }

    fn matches(&self, metadata: Meta<'_>) -> bool {
        let Some(stored) = metadata.get(self.key()) else {
            return false;
        };
        match (self, stored) {
            (Self::Eq { value, .. }, stored) => typed_eq(stored, value),
            (Self::Contains { needle, .. }, Value::Str(s)) => {
                if s.is_ascii() && needle.is_ascii() {
                    s.to_ascii_lowercase()
                        .contains(&needle.to_ascii_lowercase())
                } else {
                    s.to_lowercase().contains(&needle.to_lowercase())
                }
            }
            (Self::Range { min, max, .. }, Value::Int(i)) => {
                min.is_none_or(|min| i >= min) && max.is_none_or(|max| i <= max)
            }
            _ => false,
        }
    }
}

/// One equality term the metadata accelerator answers: the stored value keys,
/// any of which satisfies `key`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Term {
    pub key: String,
    pub values: Vec<ValueKey>,
}

impl Term {
    /// The term for a legacy `key=needle` filter.
    pub fn parsed(key: &str, needle: &str) -> Self {
        Self {
            key: key.to_string(),
            values: lookup_value_keys(needle),
        }
    }
}

pub fn clauses_match(metadata: Meta<'_>, clauses: &[Clause]) -> bool {
    clauses.iter().all(|clause| clause.matches(metadata))
}

/// Canonical text of a clause list, for cache keys and cursor digests.
pub fn clauses_key(clauses: &[Clause]) -> String {
    serde_json::to_string(clauses).expect("clauses serialize to JSON")
}

fn typed_eq(stored: Value<'_>, value: &MetaValue) -> bool {
    match (stored, value) {
        (Value::Str(s), MetaValue::Str(v)) => {
            if s.is_ascii() && v.is_ascii() {
                s.eq_ignore_ascii_case(v)
            } else {
                s.to_lowercase() == v.to_lowercase()
            }
        }
        (Value::Int(s), MetaValue::Int(v)) => s == *v,
        (Value::Float(s), MetaValue::Float(v)) => {
            (s - v).abs() <= f64::EPSILON * s.abs().max(v.abs()).max(1.0)
        }
        _ => false,
    }
}

pub fn parse_filters(raw: &[String]) -> Result<BTreeMap<String, String>> {
    let mut out = BTreeMap::new();
    for item in raw {
        let (k, v) = item
            .split_once('=')
            .ok_or_else(|| anyhow!("invalid filter {item:?} (expected key=value)"))?;
        out.insert(k.trim().to_string(), v.trim().to_string());
    }
    Ok(out)
}

/// An `after`/`before` value that is not a `YYYY-MM-DD` date or a relative
/// date inside the supported date range. The server answers it with HTTP 400.
#[derive(Debug, thiserror::Error)]
#[error("invalid date {input:?}: {reason}")]
pub struct InvalidDate {
    pub input: String,
    pub reason: String,
}

pub fn parse_date(s: &str) -> Result<String> {
    let s = s.trim().to_lowercase();
    if let Some(rel) = parse_relative(&s) {
        return rel.map_err(|reason| {
            InvalidDate {
                input: s.clone(),
                reason,
            }
            .into()
        });
    }
    let fmt = format_description!("[year]-[month]-[day]");
    Date::parse(&s, &fmt).map_err(|e| InvalidDate {
        input: s.clone(),
        reason: e.to_string(),
    })?;
    Ok(s)
}

/// `None` when `s` is not the relative form `N` + `d`/`w`/`m`/`y`; else the
/// date `N` units before today, or why that date does not exist.
fn parse_relative(s: &str) -> Option<std::result::Result<String, String>> {
    let mut iter = s.chars();
    let unit = iter.next_back()?;
    let n_str: String = iter.collect();
    let n: i64 = n_str.parse().ok()?;
    let per_unit = match unit {
        'd' => 1,
        'w' => 7,
        'm' => DAYS_IN_MONTH,
        'y' => DAYS_IN_YEAR,
        _ => return None,
    };
    // UTC: the server is containerized (UTC), and `time::now_local` is unsound
    // in a multithreaded process anyway (it already fell back to UTC here).
    let today = OffsetDateTime::now_utc().date();
    let target = n
        .checked_mul(per_unit)
        // `Duration::days` panics when the seconds overflow an i64.
        .filter(|days| days.checked_mul(86_400).is_some())
        .and_then(|days| today.checked_sub(Duration::days(days)));
    let Some(target) = target else {
        return Some(Err(format!(
            "outside the supported dates {} to {}",
            Date::MIN,
            Date::MAX
        )));
    };
    let fmt = format_description!("[year]-[month]-[day]");
    Some(target.format(&fmt).map_err(|e| e.to_string()))
}

pub fn matches(
    metadata: Meta<'_>,
    filters: &BTreeMap<String, String>,
    after: Option<&str>,
    before: Option<&str>,
) -> bool {
    for (k, needle) in filters {
        let Some(chunk_val) = metadata.get(k) else {
            return false;
        };
        if !value_matches(chunk_val, needle) {
            return false;
        }
    }

    if after.is_some() || before.is_some() {
        let date_str = match DATE_KEYS.iter().find_map(|k| metadata.get(k)) {
            Some(Value::Str(s)) => s.to_string(),
            Some(Value::Int(i)) => i.to_string(),
            _ => return false,
        };
        // `get`, not `[..10]`: external metadata can carry an `updated_at`/
        // `published_at` whose 10th byte splits a multibyte char, and a raw
        // slice there would panic. A short or non-`YYYY-MM-DD` value yields
        // None and is treated as no match.
        let Some(prefix) = date_str.get(..10) else {
            return false;
        };
        if let Some(a) = after {
            if prefix < a {
                return false;
            }
        }
        if let Some(b) = before {
            if prefix >= b {
                return false;
            }
        }
    }
    true
}

/// Exact, type-aware match of a parsed filter `needle` against a stored metadata
/// `value`. Strings compare case-insensitively; ints/floats compare numerically
/// (a non-numeric needle never matches a numeric field). Exact, NOT substring —
/// so `status=2` matches only `2`, never `20`/`12`/`status_2`.
fn value_matches(value: Value<'_>, needle: &str) -> bool {
    match value {
        Value::Str(s) => {
            if s.is_ascii() && needle.is_ascii() {
                s.eq_ignore_ascii_case(needle)
            } else {
                s.to_lowercase() == needle.to_lowercase()
            }
        }
        Value::Int(i) => needle.trim().parse::<i64>().is_ok_and(|n| n == i),
        Value::Float(f) => needle
            .trim()
            .parse::<f64>()
            .is_ok_and(|n| (n - f).abs() <= f64::EPSILON * n.abs().max(f.abs()).max(1.0)),
    }
}

pub fn index_value_key(value: Value<'_>) -> Option<ValueKey> {
    match value {
        Value::Str(s) => Some(ValueKey::Str(s.to_lowercase())),
        Value::Int(i) => Some(ValueKey::Int(i)),
        // Float filters use tolerant equality in `value_matches`, so exact-bit
        // buckets are not a safe candidate accelerator.
        Value::Float(_) => None,
    }
}

pub fn lookup_value_keys(needle: &str) -> Vec<ValueKey> {
    let mut keys = vec![ValueKey::Str(needle.to_lowercase())];
    let trimmed = needle.trim();
    if let Ok(i) = trimmed.parse::<i64>() {
        keys.push(ValueKey::Int(i));
    }
    keys.sort();
    keys.dedup();
    keys
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::chunks::Chunks;
    use crate::models::Chunk;

    #[test]
    fn parse_filters_basic() {
        let r = parse_filters(&["channel=eng".into(), "user=Naoki".into()]).unwrap();
        assert_eq!(r.get("channel").map(String::as_str), Some("eng"));
        assert_eq!(r.get("user").map(String::as_str), Some("Naoki"));
    }

    #[test]
    fn parse_filters_invalid() {
        assert!(parse_filters(&["no-equals".into()]).is_err());
    }

    #[test]
    fn parse_date_iso() {
        assert_eq!(parse_date("2025-01-15").unwrap(), "2025-01-15");
    }

    #[test]
    fn parse_date_relative_units() {
        // We can't assert the exact value (depends on today), but format must be YYYY-MM-DD.
        for s in ["7d", "2w", "3m", "1y"] {
            let out = parse_date(s).unwrap();
            assert_eq!(out.len(), 10, "got: {out}");
            assert_eq!(out.chars().nth(4), Some('-'));
        }
    }

    #[test]
    fn parse_date_invalid() {
        assert!(parse_date("garbage").is_err());
        assert!(parse_date("2025-13-99").is_err());
    }

    #[test]
    fn relative_date_outside_the_date_range_is_an_error_not_a_panic() {
        for input in ["99999999d", "9223372036854775807y", "-9223372036854775808d"] {
            let err = parse_date(input).unwrap_err();
            assert!(
                err.downcast_ref::<InvalidDate>().is_some(),
                "{input}: {err:#}"
            );
            assert!(format!("{err}").starts_with("invalid date"), "{err}");
        }
        // The earliest date is the last relative date that exists.
        let today = OffsetDateTime::now_utc().date();
        let days = (today - Date::MIN).whole_days();
        let fmt = format_description!("[year]-[month]-[day]");
        assert_eq!(
            parse_date(&format!("{days}d")).unwrap(),
            Date::MIN.format(&fmt).unwrap()
        );
        assert!(parse_date(&format!("{}d", days + 1)).is_err());
    }

    /// One stored chunk carrying `pairs`, read back through the chunk store.
    fn md(pairs: Vec<(&str, MetaValue)>) -> Chunks {
        Chunks::encode(&[Chunk {
            id: "history:a:0".into(),
            doc_id: "history:a".into(),
            content: String::new(),
            title: String::new(),
            index_id: "history".into(),
            record_id: "a".into(),
            metadata: pairs.into_iter().map(|(k, v)| (k.to_string(), v)).collect(),
            asset: None,
        }])
        .unwrap()
    }

    fn matches(
        stored: &Chunks,
        filters: &BTreeMap<String, String>,
        after: Option<&str>,
        before: Option<&str>,
    ) -> bool {
        super::matches(stored.at(0).metadata, filters, after, before)
    }

    fn clauses_match(stored: &Chunks, clauses: &[Clause]) -> bool {
        super::clauses_match(stored.at(0).metadata, clauses)
    }

    fn filt(pairs: Vec<(&str, &str)>) -> BTreeMap<String, String> {
        pairs
            .into_iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
    }

    #[test]
    fn str_exact_case_insensitive_not_substring() {
        let m = md(vec![("folder_name", MetaValue::Str("Account".into()))]);
        assert!(matches(
            &m,
            &filt(vec![("folder_name", "account")]),
            None,
            None
        ));
        // Prefix/substring must NOT match — exact only.
        assert!(!matches(
            &m,
            &filt(vec![("folder_name", "acc")]),
            None,
            None
        ));
        assert!(!matches(
            &m,
            &filt(vec![("folder_name", "ccount")]),
            None,
            None
        ));
    }

    #[test]
    fn int_numeric_equality_not_substring() {
        assert!(matches(
            &md(vec![("status", MetaValue::Int(2))]),
            &filt(vec![("status", "2")]),
            None,
            None
        ));
        // Leading zero still parses to the same int.
        assert!(matches(
            &md(vec![("status", MetaValue::Int(2))]),
            &filt(vec![("status", "02")]),
            None,
            None
        ));
        assert!(!matches(
            &md(vec![("status", MetaValue::Int(2))]),
            &filt(vec![("status", "3")]),
            None,
            None
        ));
        // The headline bug: `status=2` must NOT match 20 or 12.
        assert!(!matches(
            &md(vec![("status", MetaValue::Int(20))]),
            &filt(vec![("status", "2")]),
            None,
            None
        ));
        assert!(!matches(
            &md(vec![("status", MetaValue::Int(12))]),
            &filt(vec![("status", "2")]),
            None,
            None
        ));
    }

    #[test]
    fn value_keys_follow_filter_equality_shape() {
        assert_eq!(
            index_value_key(Value::Str("AbC")),
            Some(ValueKey::Str("abc".into()))
        );
        assert_eq!(
            lookup_value_keys("02"),
            vec![ValueKey::Str("02".into()), ValueKey::Int(2)]
        );
        assert!(index_value_key(Value::Float(0.3)).is_none());
    }

    #[test]
    fn exact_match_kills_substringy_collisions() {
        // status stored as a string: "status_2" must not match needle "2".
        assert!(!matches(
            &md(vec![("status", MetaValue::Str("status_2".into()))]),
            &filt(vec![("status", "2")]),
            None,
            None
        ));
        // portal_id is an opaque id: "5" must not match "15".
        assert!(!matches(
            &md(vec![("portal_id", MetaValue::Str("15".into()))]),
            &filt(vec![("portal_id", "5")]),
            None,
            None
        ));
        // A non-numeric needle against an Int field is a clean miss, no panic.
        assert!(!matches(
            &md(vec![("status", MetaValue::Int(2))]),
            &filt(vec![("status", "two")]),
            None,
            None
        ));
    }

    #[test]
    fn portal_id_exact_match() {
        let m = md(vec![("portal_id", MetaValue::Str("800".into()))]);
        assert!(matches(&m, &filt(vec![("portal_id", "800")]), None, None));
        assert!(!matches(&m, &filt(vec![("portal_id", "8000")]), None, None));
        assert!(!matches(&m, &filt(vec![("portal_id", "80")]), None, None));
    }

    #[test]
    fn missing_key_does_not_match() {
        assert!(!matches(
            &md(vec![("status", MetaValue::Int(2))]),
            &filt(vec![("portal_id", "5")]),
            None,
            None
        ));
    }

    #[test]
    fn filters_and_together() {
        let m = md(vec![
            ("portal_id", MetaValue::Str("800".into())),
            ("status", MetaValue::Int(2)),
        ]);
        assert!(matches(
            &m,
            &filt(vec![("portal_id", "800"), ("status", "2")]),
            None,
            None
        ));
        // One miss fails the conjunction.
        assert!(!matches(
            &m,
            &filt(vec![("portal_id", "800"), ("status", "3")]),
            None,
            None
        ));
        assert!(!matches(
            &m,
            &filt(vec![("portal_id", "801"), ("status", "2")]),
            None,
            None
        ));
    }

    #[test]
    fn float_numeric_equality() {
        let m = md(vec![("score", MetaValue::Float(0.3))]);
        assert!(matches(&m, &filt(vec![("score", "0.3")]), None, None));
        assert!(!matches(&m, &filt(vec![("score", "0.4")]), None, None));
        assert!(!matches(&m, &filt(vec![("score", "x")]), None, None));
    }

    #[test]
    fn matches_date_window() {
        let md = md(vec![("date", MetaValue::Str("2025-06-01".into()))]);
        let empty = BTreeMap::new();
        assert!(matches(&md, &empty, Some("2025-01-01"), Some("2025-12-31")));
        assert!(!matches(&md, &empty, Some("2025-12-31"), None));
        assert!(!matches(&md, &empty, None, Some("2025-01-01")));
    }

    #[test]
    fn date_window_uses_connector_date_keys() {
        let empty = BTreeMap::new();
        // No explicit "date" key — freshdesk emits updated_at/created_at,
        // youtube published_at. The window must still apply (first key present).
        let updated = md(vec![(
            "updated_at",
            MetaValue::Str("2026-05-16T00:00:00Z".into()),
        )]);
        assert!(matches(
            &updated,
            &empty,
            Some("2026-01-01"),
            Some("2026-12-31")
        ));
        assert!(!matches(&updated, &empty, Some("2026-06-01"), None));

        let created = md(vec![("created_at", MetaValue::Str("2024-02-02".into()))]);
        assert!(matches(&created, &empty, Some("2024-01-01"), None));

        let published = md(vec![("published_at", MetaValue::Str("2025-03-03".into()))]);
        assert!(matches(&published, &empty, None, Some("2025-12-31")));

        // No date key at all → a date-filtered search excludes the record.
        let none = md(vec![("portal_id", MetaValue::Str("800".into()))]);
        assert!(!matches(&none, &empty, Some("2020-01-01"), None));
    }

    #[test]
    fn clause_json_shape_is_tagged_by_op() {
        let clauses: Vec<Clause> = serde_json::from_value(serde_json::json!([
            {"op": "eq", "key": "kind", "value": "note"},
            {"op": "eq", "key": "created", "value": 1700000000},
            {"op": "contains", "key": "site", "needle": "a,b=c"},
            {"op": "range", "key": "created", "min": 10},
            {"op": "range", "key": "created", "min": 10, "max": 20},
        ]))
        .unwrap();
        assert_eq!(
            clauses,
            vec![
                Clause::Eq {
                    key: "kind".into(),
                    value: MetaValue::Str("note".into())
                },
                Clause::Eq {
                    key: "created".into(),
                    value: MetaValue::Int(1_700_000_000)
                },
                Clause::Contains {
                    key: "site".into(),
                    needle: "a,b=c".into()
                },
                Clause::Range {
                    key: "created".into(),
                    min: Some(10),
                    max: None
                },
                Clause::Range {
                    key: "created".into(),
                    min: Some(10),
                    max: Some(20)
                },
            ]
        );
        assert_eq!(
            clauses_key(&clauses[2..4]),
            r#"[{"op":"contains","key":"site","needle":"a,b=c"},{"op":"range","key":"created","min":10,"max":null}]"#
        );
        assert!(serde_json::from_value::<Clause>(
            serde_json::json!({"op": "eq", "key": "k", "value": "v", "extra": 1})
        )
        .is_err());
        assert!(serde_json::from_value::<Clause>(
            serde_json::json!({"op": "regex", "key": "k", "needle": "v"})
        )
        .is_err());
    }

    #[test]
    fn eq_clause_compares_the_same_type_only() {
        let m = md(vec![
            ("kind", MetaValue::Str("Note".into())),
            ("created", MetaValue::Int(150)),
            ("score", MetaValue::Float(0.3)),
        ]);
        let eq = |key: &str, value: MetaValue| Clause::Eq {
            key: key.into(),
            value,
        };
        assert!(clauses_match(
            &m,
            &[eq("kind", MetaValue::Str("note".into()))]
        ));
        assert!(!clauses_match(
            &m,
            &[eq("kind", MetaValue::Str("not".into()))]
        ));
        assert!(clauses_match(&m, &[eq("created", MetaValue::Int(150))]));
        assert!(!clauses_match(
            &m,
            &[eq("created", MetaValue::Str("150".into()))]
        ));
        assert!(clauses_match(&m, &[eq("score", MetaValue::Float(0.3))]));
        assert!(!clauses_match(&m, &[eq("missing", MetaValue::Int(1))]));
    }

    #[test]
    fn contains_clause_is_case_insensitive_substring_of_strings() {
        let contains = |needle: &str| Clause::Contains {
            key: "site".into(),
            needle: needle.into(),
        };
        let m = md(vec![("site", MetaValue::Str("Docs.GitHub.com".into()))]);
        assert!(clauses_match(&m, &[contains("github")]));
        assert!(!clauses_match(&m, &[contains("gitlab")]));
        let unicode = md(vec![("site", MetaValue::Str("CAFÉ.example".into()))]);
        assert!(clauses_match(&unicode, &[contains("café")]));
        let number = md(vec![("site", MetaValue::Int(42))]);
        assert!(!clauses_match(&number, &[contains("4")]));
    }

    #[test]
    fn range_clause_is_inclusive_on_integers_only() {
        let range = |min: Option<i64>, max: Option<i64>| Clause::Range {
            key: "created".into(),
            min,
            max,
        };
        let m = md(vec![("created", MetaValue::Int(150))]);
        assert!(clauses_match(&m, &[range(Some(150), Some(150))]));
        assert!(clauses_match(&m, &[range(None, Some(150))]));
        assert!(!clauses_match(&m, &[range(Some(151), None)]));
        assert!(!clauses_match(&m, &[range(None, Some(149))]));
        let float = md(vec![("created", MetaValue::Float(150.0))]);
        assert!(!clauses_match(&float, &[range(Some(0), None)]));
        let text = md(vec![("created", MetaValue::Str("150".into()))]);
        assert!(!clauses_match(&text, &[range(Some(0), None)]));
    }

    #[test]
    fn clause_validation_and_accelerator_terms() {
        assert!(Clause::Range {
            key: "created".into(),
            min: None,
            max: None
        }
        .validate()
        .is_err());
        assert!(Clause::Contains {
            key: String::new(),
            needle: "x".into()
        }
        .validate()
        .is_err());
        assert_eq!(
            Clause::Eq {
                key: "kind".into(),
                value: MetaValue::Str("Note".into())
            }
            .term(),
            Some(Term {
                key: "kind".into(),
                values: vec![ValueKey::Str("note".into())]
            })
        );
        assert!(Clause::Eq {
            key: "score".into(),
            value: MetaValue::Float(0.3)
        }
        .term()
        .is_none());
        assert!(Clause::Contains {
            key: "site".into(),
            needle: "git".into()
        }
        .term()
        .is_none());
    }

    #[test]
    fn date_filter_does_not_panic_on_non_ascii_boundary() {
        // External metadata whose 10th byte splits a multibyte char: "2026-01-0"
        // (9 ASCII bytes) + 'é' (2 bytes) → byte 10 is mid-char. A raw `[..10]`
        // slice would panic; it must be treated as no-match instead.
        let s = "2026-01-0é".to_string();
        assert!(s.len() >= 10 && !s.is_char_boundary(10));
        let m = md(vec![("updated_at", MetaValue::Str(s))]);
        let empty = BTreeMap::new();
        assert!(!matches(&m, &empty, Some("2020-01-01"), None));
        assert!(!matches(&m, &empty, None, Some("2030-01-01")));
    }
}
