//! Lock-free atomic Prometheus metrics for the Quraq gateway.

use std::fmt::Write as _;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// Lock-free Prometheus metric registry backed by relaxed atomics.
#[derive(Debug, Default)]
pub struct Metrics {
    requests_total: AtomicU64,
    escalations_total: AtomicU64,
    fallbacks_total: AtomicU64,
    errors_total: AtomicU64,
    ws_active_sessions: AtomicU64,
    ws_utterances_total: AtomicU64,
    latency_ms_sum: AtomicU64,
    latency_ms_count: AtomicU64,
}

/// Immutable point-in-time snapshot of [`Metrics`] values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MetricsSnapshot {
    /// Total transcription requests handled.
    pub requests_total: u64,
    /// Total cascade escalations to the flagship backend.
    pub escalations_total: u64,
    /// Total graceful fallbacks to the stream draft after flagship errors.
    pub fallbacks_total: u64,
    /// Total gateway and backend errors.
    pub errors_total: u64,
    /// Currently active WebSocket streaming sessions.
    pub ws_active_sessions: u64,
    /// Total finalized WebSocket utterances transcribed.
    pub ws_utterances_total: u64,
    /// Cumulative transcription latency in milliseconds.
    pub latency_ms_sum: u64,
    /// Number of latency observations recorded.
    pub latency_ms_count: u64,
}

/// RAII guard that decrements `quraq_ws_active_sessions` on drop.
#[derive(Debug)]
pub struct WsSessionGuard {
    metrics: Arc<Metrics>,
}

impl Drop for WsSessionGuard {
    fn drop(&mut self) {
        self.metrics
            .ws_active_sessions
            .fetch_sub(1, Ordering::Relaxed);
    }
}

impl Metrics {
    /// Creates a new zero-initialized metric registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Increments `quraq_requests_total`.
    pub fn inc_requests(&self) {
        self.requests_total.fetch_add(1, Ordering::Relaxed);
    }

    /// Increments `quraq_escalations_total`.
    pub fn inc_escalations(&self) {
        self.escalations_total.fetch_add(1, Ordering::Relaxed);
    }

    /// Increments `quraq_fallbacks_total`.
    pub fn inc_fallbacks(&self) {
        self.fallbacks_total.fetch_add(1, Ordering::Relaxed);
    }

    /// Increments `quraq_errors_total`.
    pub fn inc_errors(&self) {
        self.errors_total.fetch_add(1, Ordering::Relaxed);
    }

    /// Increments `quraq_ws_utterances_total`.
    pub fn inc_ws_utterances(&self) {
        self.ws_utterances_total.fetch_add(1, Ordering::Relaxed);
    }

    /// Records a single end-to-end transcription latency observation in milliseconds.
    pub fn record_latency_ms(&self, latency_ms: u64) {
        self.latency_ms_sum.fetch_add(latency_ms, Ordering::Relaxed);
        self.latency_ms_count.fetch_add(1, Ordering::Relaxed);
    }

    /// Increments `quraq_ws_active_sessions` and returns an RAII guard that
    /// decrements it automatically when the WebSocket session terminates.
    #[must_use]
    pub fn track_ws_session(self: &Arc<Self>) -> WsSessionGuard {
        self.ws_active_sessions.fetch_add(1, Ordering::Relaxed);
        WsSessionGuard {
            metrics: Arc::clone(self),
        }
    }

    /// Captures a relaxed point-in-time snapshot of all counters and gauges.
    #[must_use]
    pub fn snapshot(&self) -> MetricsSnapshot {
        MetricsSnapshot {
            requests_total: self.requests_total.load(Ordering::Relaxed),
            escalations_total: self.escalations_total.load(Ordering::Relaxed),
            fallbacks_total: self.fallbacks_total.load(Ordering::Relaxed),
            errors_total: self.errors_total.load(Ordering::Relaxed),
            ws_active_sessions: self.ws_active_sessions.load(Ordering::Relaxed),
            ws_utterances_total: self.ws_utterances_total.load(Ordering::Relaxed),
            latency_ms_sum: self.latency_ms_sum.load(Ordering::Relaxed),
            latency_ms_count: self.latency_ms_count.load(Ordering::Relaxed),
        }
    }

    /// Renders all metrics in Prometheus text exposition format (`0.0.4`).
    #[must_use]
    pub fn render_prometheus(&self) -> String {
        let s = self.snapshot();
        let mut out = String::with_capacity(1024);
        let _ = writeln!(
            out,
            "# HELP quraq_requests_total Total ASR transcription requests handled."
        );
        let _ = writeln!(out, "# TYPE quraq_requests_total counter");
        let _ = writeln!(out, "quraq_requests_total {}", s.requests_total);

        let _ = writeln!(
            out,
            "# HELP quraq_escalations_total Total cascade escalations to flagship backend."
        );
        let _ = writeln!(out, "# TYPE quraq_escalations_total counter");
        let _ = writeln!(out, "quraq_escalations_total {}", s.escalations_total);

        let _ = writeln!(
            out,
            "# HELP quraq_fallbacks_total Total graceful fallbacks to stream draft."
        );
        let _ = writeln!(out, "# TYPE quraq_fallbacks_total counter");
        let _ = writeln!(out, "quraq_fallbacks_total {}", s.fallbacks_total);

        let _ = writeln!(
            out,
            "# HELP quraq_errors_total Total failed requests or backend errors."
        );
        let _ = writeln!(out, "# TYPE quraq_errors_total counter");
        let _ = writeln!(out, "quraq_errors_total {}", s.errors_total);

        let _ = writeln!(
            out,
            "# HELP quraq_ws_active_sessions Currently active WebSocket streaming sessions."
        );
        let _ = writeln!(out, "# TYPE quraq_ws_active_sessions gauge");
        let _ = writeln!(out, "quraq_ws_active_sessions {}", s.ws_active_sessions);

        let _ = writeln!(
            out,
            "# HELP quraq_ws_utterances_total Total finalized utterances over WebSocket."
        );
        let _ = writeln!(out, "# TYPE quraq_ws_utterances_total counter");
        let _ = writeln!(out, "quraq_ws_utterances_total {}", s.ws_utterances_total);

        let _ = writeln!(
            out,
            "# HELP quraq_latency_ms_sum Sum of transcription latencies in milliseconds."
        );
        let _ = writeln!(out, "# TYPE quraq_latency_ms_sum counter");
        let _ = writeln!(out, "quraq_latency_ms_sum {}", s.latency_ms_sum);

        let _ = writeln!(
            out,
            "# HELP quraq_latency_ms_count Number of transcription latency observations."
        );
        let _ = writeln!(out, "# TYPE quraq_latency_ms_count counter");
        let _ = writeln!(out, "quraq_latency_ms_count {}", s.latency_ms_count);

        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ws_guard_tracks_active_sessions_and_prometheus_format() {
        let metrics = Arc::new(Metrics::new());
        metrics.inc_requests();
        metrics.inc_escalations();
        metrics.inc_fallbacks();
        metrics.inc_errors();
        metrics.inc_ws_utterances();
        metrics.record_latency_ms(42);

        {
            let _guard = metrics.track_ws_session();
            assert_eq!(metrics.snapshot().ws_active_sessions, 1);
        }
        assert_eq!(metrics.snapshot().ws_active_sessions, 0);

        let text = metrics.render_prometheus();
        assert!(text.contains("quraq_requests_total 1"));
        assert!(text.contains("quraq_escalations_total 1"));
        assert!(text.contains("quraq_fallbacks_total 1"));
        assert!(text.contains("quraq_errors_total 1"));
        assert!(text.contains("quraq_ws_active_sessions 0"));
        assert!(text.contains("quraq_ws_utterances_total 1"));
        assert!(text.contains("quraq_latency_ms_sum 42"));
        assert!(text.contains("quraq_latency_ms_count 1"));
    }
}
