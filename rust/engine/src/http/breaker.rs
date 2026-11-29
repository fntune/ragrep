//! Generic circuit breaker for an external HTTP dependency.
//!
//! A provider's failures should not be paid in full by every caller. When a
//! dependency is down or slow, a breaker trips after `failure_threshold`
//! consecutive failures and then *fails fast*: [`CircuitBreaker::allow`] returns
//! `false` with no call made, so the caller degrades immediately (embed → BM25,
//! rerank → RRF order) instead of each request paying the client timeout on a
//! blocking thread and exhausting the pool. After `cooldown` it admits a single
//! probe (half-open); the probe's success closes the breaker, its failure
//! re-opens it with a fresh cooldown.
//!
//! The state machine is a deterministic, side-effect-free core (mirroring
//! [`crate::http::throttle`]); time enters through an injected [`Clock`] so the
//! transitions are unit-tested without sleeping. It records no metrics and knows
//! no env var names — the per-domain facades ([`crate::embed::breaker`],
//! [`crate::query::rerank::breaker`]) supply the `RAGREP_*` names, and the serve
//! layer samples [`CircuitBreaker::state`] and owns the metric taxonomy.

use std::sync::{Mutex, PoisonError};
use std::time::Instant;

/// Default consecutive-failure threshold and cooldown, shared by every domain
/// facade unless its `RAGREP_*_BREAKER_*` vars override them.
pub const DEFAULT_FAILURES: u32 = 5;
pub const DEFAULT_COOLDOWN_MS: u64 = 15_000;

/// Monotonic millisecond clock. Production uses [`SystemClock`]; tests inject a
/// hand-advanced fake so cooldown transitions are deterministic.
pub trait Clock: Send + Sync {
    fn now_ms(&self) -> u64;
}

struct SystemClock {
    start: Instant,
}

impl Clock for SystemClock {
    fn now_ms(&self) -> u64 {
        self.start.elapsed().as_millis() as u64
    }
}

/// Public breaker state, encoded by the serve layer into a `*_breaker_state`
/// gauge (0 closed, 1 half-open, 2 open).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BreakerState {
    Closed,
    HalfOpen,
    Open,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Admission {
    Call,
    Probe,
}

struct Inner {
    state: BreakerState,
    consecutive_failures: u32,
    opened_at_ms: u64,
}

pub struct CircuitBreaker {
    enabled: bool,
    failure_threshold: u32,
    cooldown_ms: u64,
    clock: Box<dyn Clock>,
    inner: Mutex<Inner>,
}

impl CircuitBreaker {
    /// Build from the given env var names (a domain facade passes its
    /// `RAGREP_<DOMAIN>_BREAKER_*` names): enabled (default true), failure
    /// threshold (default 5), cooldown ms (default 15s). `enabled=false` makes
    /// [`Self::allow`] always return `true` — an instant kill-switch.
    pub fn from_env(enabled_var: &str, failures_var: &str, cooldown_var: &str) -> Self {
        let enabled = std::env::var(enabled_var)
            .map(|v| v != "false" && v != "0")
            .unwrap_or(true);
        let failure_threshold = std::env::var(failures_var)
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|n| *n > 0)
            .unwrap_or(DEFAULT_FAILURES);
        let cooldown_ms = std::env::var(cooldown_var)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(DEFAULT_COOLDOWN_MS);
        Self::with_clock(
            enabled,
            failure_threshold,
            cooldown_ms,
            Box::new(SystemClock {
                start: Instant::now(),
            }),
        )
    }

    fn with_clock(
        enabled: bool,
        failure_threshold: u32,
        cooldown_ms: u64,
        clock: Box<dyn Clock>,
    ) -> Self {
        Self {
            enabled,
            failure_threshold,
            cooldown_ms,
            clock,
            inner: Mutex::new(Inner {
                state: BreakerState::Closed,
                consecutive_failures: 0,
                opened_at_ms: 0,
            }),
        }
    }

    /// Test-only constructor with explicit thresholds and a real monotonic
    /// clock, so serve-layer tests can trip the breaker at a low threshold
    /// without mutating (and racing on) process env.
    #[cfg(test)]
    pub(crate) fn for_test(failure_threshold: u32, cooldown_ms: u64) -> Self {
        Self::with_clock(
            true,
            failure_threshold,
            cooldown_ms,
            Box::new(SystemClock {
                start: Instant::now(),
            }),
        )
    }

    /// Whether to issue the call. `false` means the breaker is open — fail fast
    /// without calling the provider. Open→half-open admits exactly one probe
    /// (the caller that observes the cooldown elapsed); concurrent callers see
    /// half-open and are rejected.
    pub fn allow(&self) -> bool {
        self.admit().is_some()
    }

    pub(crate) fn admit(&self) -> Option<Admission> {
        if !self.enabled {
            return Some(Admission::Call);
        }
        let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        match inner.state {
            BreakerState::Closed => Some(Admission::Call),
            BreakerState::HalfOpen => None,
            BreakerState::Open => {
                let now = self.clock.now_ms();
                if now.saturating_sub(inner.opened_at_ms) >= self.cooldown_ms {
                    inner.state = BreakerState::HalfOpen;
                    Some(Admission::Probe)
                } else {
                    None
                }
            }
        }
    }

    /// A caller that did not reach the provider leaves the failure count and
    /// cooldown intact. Release an unused probe so the next call can try it.
    pub(crate) fn on_skip(&self, admission: Admission) {
        if admission == Admission::Probe {
            let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            if inner.state == BreakerState::HalfOpen {
                inner.state = BreakerState::Open;
            }
        }
    }

    /// Report a successful call: closes the breaker and clears the failure count
    /// (whether it was half-open probing or already closed).
    pub fn on_success(&self) {
        if !self.enabled {
            return;
        }
        let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        inner.state = BreakerState::Closed;
        inner.consecutive_failures = 0;
    }

    /// Report a failed call. A half-open probe failure re-opens with a fresh
    /// cooldown; a closed-state failure trips open at the threshold; a straggler
    /// failure observed while already open leaves the cooldown intact.
    pub fn on_failure(&self) {
        if !self.enabled {
            return;
        }
        let now = self.clock.now_ms();
        let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        match inner.state {
            BreakerState::HalfOpen => {
                inner.state = BreakerState::Open;
                inner.opened_at_ms = now;
            }
            BreakerState::Closed => {
                inner.consecutive_failures += 1;
                if inner.consecutive_failures >= self.failure_threshold {
                    inner.state = BreakerState::Open;
                    inner.opened_at_ms = now;
                }
            }
            BreakerState::Open => {}
        }
    }

    pub fn state(&self) -> BreakerState {
        self.inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .state
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Arc;

    #[derive(Clone, Default)]
    struct FakeClock(Arc<AtomicU64>);
    impl FakeClock {
        fn advance(&self, ms: u64) {
            self.0.fetch_add(ms, Ordering::SeqCst);
        }
    }
    impl Clock for FakeClock {
        fn now_ms(&self) -> u64 {
            self.0.load(Ordering::SeqCst)
        }
    }

    fn breaker(threshold: u32, cooldown_ms: u64) -> (CircuitBreaker, FakeClock) {
        let clock = FakeClock::default();
        let cb = CircuitBreaker::with_clock(true, threshold, cooldown_ms, Box::new(clock.clone()));
        (cb, clock)
    }

    #[test]
    fn closed_allows_and_stays_closed_below_threshold() {
        let (cb, _clk) = breaker(3, 1000);
        assert!(cb.allow());
        cb.on_failure();
        cb.on_failure();
        assert_eq!(cb.state(), BreakerState::Closed);
        assert!(cb.allow());
    }

    #[test]
    fn opens_after_consecutive_failures_and_blocks() {
        let (cb, _clk) = breaker(3, 1000);
        for _ in 0..3 {
            cb.on_failure();
        }
        assert_eq!(cb.state(), BreakerState::Open);
        assert!(!cb.allow(), "open breaker must fail fast");
    }

    #[test]
    fn success_resets_failure_streak() {
        let (cb, _clk) = breaker(3, 1000);
        cb.on_failure();
        cb.on_failure();
        cb.on_success();
        cb.on_failure();
        cb.on_failure();
        // Only two failures since the reset → still closed.
        assert_eq!(cb.state(), BreakerState::Closed);
    }

    #[test]
    fn open_admits_single_probe_after_cooldown() {
        let (cb, clk) = breaker(1, 1000);
        cb.on_failure(); // trips open (threshold 1)
        assert_eq!(cb.state(), BreakerState::Open);
        assert!(!cb.allow(), "still in cooldown");
        clk.advance(1000);
        assert!(cb.allow(), "cooldown elapsed → admit one probe");
        assert_eq!(cb.state(), BreakerState::HalfOpen);
        assert!(
            !cb.allow(),
            "second caller blocked while a probe is in flight"
        );
    }

    #[test]
    fn half_open_success_closes() {
        let (cb, clk) = breaker(1, 1000);
        cb.on_failure();
        clk.advance(1000);
        assert!(cb.allow()); // half-open probe
        cb.on_success();
        assert_eq!(cb.state(), BreakerState::Closed);
        assert!(cb.allow());
    }

    #[test]
    fn half_open_failure_reopens_with_fresh_cooldown() {
        let (cb, clk) = breaker(1, 1000);
        cb.on_failure();
        clk.advance(1000);
        assert!(cb.allow()); // half-open probe
        cb.on_failure(); // probe fails → reopen at now
        assert_eq!(cb.state(), BreakerState::Open);
        assert!(!cb.allow(), "fresh cooldown, blocked again");
        clk.advance(999);
        assert!(!cb.allow());
        clk.advance(1);
        assert!(cb.allow(), "cooldown elapsed again → next probe");
    }

    #[test]
    fn disabled_breaker_always_allows() {
        let cb = CircuitBreaker::with_clock(false, 1, 1000, Box::new(FakeClock::default()));
        cb.on_failure();
        cb.on_failure();
        assert!(cb.allow());
        assert_eq!(cb.state(), BreakerState::Closed);
    }
}
