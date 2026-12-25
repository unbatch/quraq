//! Dual-engine cascade routing (`Quraq-Stream-0.6B` draft + `Quraq-1.7B` flagship refinement).

use std::str::FromStr;
use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use tracing::{debug, warn};
use unicode_normalization::UnicodeNormalization;

use crate::backend::{AsrBackend, TranscriptionRequest, TranscriptionResult};
use crate::config::CascadePolicy;
use crate::error::ServeError;
use crate::metrics::Metrics;

/// Minimum consecutive repeats required to flag a single-token stutter loop (aligned with `quraq-text`).
pub const SINGLE_TOKEN_MIN_REPEATS: usize = 6;

/// Routing mode requested by a client for a transcription call.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CascadeMode {
    /// Run the fast stream backend first and escalate to flagship per [`CascadePolicy`].
    #[default]
    Auto,
    /// Run only the fast stream backend without escalation.
    Stream,
    /// Bypass the stream draft and run the flagship backend directly.
    Flagship,
}

impl FromStr for CascadeMode {
    type Err = ServeError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "stream" => Ok(Self::Stream),
            "flagship" => Ok(Self::Flagship),
            _ => Err(ServeError::BadRequest(
                "invalid cascade_mode; expected one of: auto, stream, flagship".to_owned(),
            )),
        }
    }
}

/// Reason why a draft transcription was escalated to the flagship engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EscalationReason {
    /// Policy requires refining every finished phrase of a live WebSocket session.
    AlwaysRefineFinal,
    /// Stream draft confidence is missing or below `CascadePolicy::confidence_threshold`.
    LowConfidence,
    /// Mixed-script KK/RU/EN code-switching was detected in the draft.
    CodeSwitching,
    /// A decoder repetition loop was detected in the draft.
    RepetitionLoop,
}

impl EscalationReason {
    /// Returns a compact snake-case label suitable for structured logging.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AlwaysRefineFinal => "always_refine_final",
            Self::LowConfidence => "low_confidence",
            Self::CodeSwitching => "code_switching",
            Self::RepetitionLoop => "repetition_loop",
        }
    }
}

/// Readiness probe summary across configured upstream backends.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct ReadinessReport {
    /// Overall gateway readiness.
    pub ready: bool,
    /// Readiness of the primary streaming backend.
    pub stream: bool,
    /// Readiness of the optional flagship backend (`None` if not configured).
    pub flagship: Option<bool>,
}

/// Dual-engine cascade orchestrator managing draft inference, silence-skip gating,
/// policy-based escalation, selective transient fallback, and Prometheus metrics.
pub struct CascadeRouter {
    stream_backend: Arc<dyn AsrBackend>,
    flagship_backend: Option<Arc<dyn AsrBackend>>,
    policy: CascadePolicy,
    graceful_fallback: bool,
    metrics: Arc<Metrics>,
}

impl CascadeRouter {
    /// Creates a new [`CascadeRouter`].
    #[must_use]
    pub fn new(
        stream_backend: Arc<dyn AsrBackend>,
        flagship_backend: Option<Arc<dyn AsrBackend>>,
        policy: CascadePolicy,
        graceful_fallback: bool,
        metrics: Arc<Metrics>,
    ) -> Self {
        Self {
            stream_backend,
            flagship_backend,
            policy,
            graceful_fallback,
            metrics,
        }
    }

    /// Returns the active [`CascadePolicy`].
    #[must_use]
    pub const fn policy(&self) -> &CascadePolicy {
        &self.policy
    }

    /// Returns whether a flagship refinement backend is configured.
    #[must_use]
    pub const fn has_flagship(&self) -> bool {
        self.flagship_backend.is_some()
    }

    /// Evaluates whether `draft` should be escalated to the flagship backend.
    ///
    /// Confirmed empty stream drafts (`draft.text.trim().is_empty() && draft.confidence.is_none()`)
    /// are **never** escalated, preventing expensive flagship inference and LLM hallucinations on
    /// silent audio segments.
    #[must_use]
    pub fn should_escalate(
        &self,
        draft: &TranscriptionResult,
        is_final: bool,
    ) -> Option<EscalationReason> {
        self.flagship_backend.as_ref()?;
        if draft.text.trim().is_empty() && draft.confidence.is_none() {
            return None;
        }
        if is_final && self.policy.always_refine_final {
            return Some(EscalationReason::AlwaysRefineFinal);
        }
        // The model server reports a confidence for every non-empty draft, long clips included.
        // A draft without one comes from a backend that cannot rate its output: treat it as low.
        if draft
            .confidence
            .is_none_or(|conf| conf < self.policy.confidence_threshold)
        {
            return Some(EscalationReason::LowConfidence);
        }
        if self.policy.escalate_on_code_switch && detect_code_switching(&draft.text) {
            return Some(EscalationReason::CodeSwitching);
        }
        if self.policy.escalate_on_repetition_loop && detect_repetition_loop(&draft.text) {
            return Some(EscalationReason::RepetitionLoop);
        }
        None
    }

    /// Executes a transcription request according to `mode` and [`CascadePolicy`].
    ///
    /// In [`CascadeMode::Auto`], the fast stream backend runs first even when
    /// `is_final && always_refine_final` so silent/empty segments are cheaply gated (~20 ms)
    /// without wasting flagship GPU time or hallucinating text.
    ///
    /// # Errors
    ///
    /// Returns [`ServeError::ServiceUnavailable`] if `CascadeMode::Flagship` is requested without
    /// a configured flagship backend, or propagates backend errors when selective transient
    /// fallback does not apply.
    pub async fn transcribe(
        &self,
        req: TranscriptionRequest,
        mode: CascadeMode,
        is_final: bool,
    ) -> Result<TranscriptionResult, ServeError> {
        let started = Instant::now();
        self.metrics.inc_requests();

        let outcome = match mode {
            CascadeMode::Stream => self
                .stream_backend
                .transcribe(req)
                .await
                .map(sanitize_result),
            CascadeMode::Flagship => {
                let Some(flagship) = &self.flagship_backend else {
                    self.metrics.inc_errors();
                    return Err(ServeError::ServiceUnavailable(
                        "flagship backend is not configured".to_owned(),
                    ));
                };
                self.metrics.inc_escalations();
                flagship.transcribe(req).await.map(|res| {
                    let mut res = sanitize_result(res);
                    res.escalated = true;
                    res.fallback_used = false;
                    res
                })
            }
            CascadeMode::Auto => self.transcribe_auto(req, is_final).await,
        };

        let total_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        match outcome {
            Ok(mut result) => {
                result.duration_ms = total_ms;
                self.metrics.record_latency_ms(total_ms);
                Ok(result)
            }
            Err(err) => {
                self.metrics.inc_errors();
                Err(err)
            }
        }
    }

    async fn transcribe_auto(
        &self,
        req: TranscriptionRequest,
        is_final: bool,
    ) -> Result<TranscriptionResult, ServeError> {
        // `TranscriptionRequest::audio_bytes` is a ref-counted `Bytes`, so cloning is O(1).
        // Running the fast stream engine first also gates confirmed silence before flagship.
        let mut draft = sanitize_result(self.stream_backend.transcribe(req.clone()).await?);
        draft.escalated = false;
        draft.fallback_used = false;

        let Some(reason) = self.should_escalate(&draft, is_final) else {
            return Ok(draft);
        };

        let Some(flagship) = &self.flagship_backend else {
            return Ok(draft);
        };

        self.metrics.inc_escalations();
        debug!(
            reason = reason.as_str(),
            stream_engine = %draft.engine,
            flagship_engine = flagship.name(),
            "escalating transcription to flagship backend"
        );

        match flagship.transcribe(req).await {
            Ok(refined) => {
                let mut refined = sanitize_result(refined);
                if refined.text.trim().is_empty() && !draft.text.trim().is_empty() {
                    self.metrics.inc_fallbacks();
                    warn!(
                        reason = reason.as_str(),
                        flagship_engine = flagship.name(),
                        "flagship returned empty transcript for non-empty stream draft; keeping draft"
                    );
                    draft.escalated = false;
                    draft.fallback_used = true;
                    return Ok(draft);
                }
                refined.escalated = true;
                refined.fallback_used = false;
                Ok(refined)
            }
            Err(err) if self.graceful_fallback && err.is_transient_for_fallback() => {
                self.metrics.inc_fallbacks();
                warn!(
                    reason = reason.as_str(),
                    flagship_engine = flagship.name(),
                    error_code = err.error_code(),
                    "flagship backend failed transiently; falling back to stream draft"
                );
                draft.escalated = false;
                draft.fallback_used = true;
                Ok(draft)
            }
            Err(err) => Err(err),
        }
    }

    /// Probes upstream backends in parallel and returns a [`ReadinessReport`].
    pub async fn readiness(&self) -> ReadinessReport {
        if let Some(flagship) = &self.flagship_backend {
            let (stream_ok, flagship_ok) =
                tokio::join!(self.stream_backend.health_check(), flagship.health_check());
            ReadinessReport {
                ready: stream_ok && flagship_ok,
                stream: stream_ok,
                flagship: Some(flagship_ok),
            }
        } else {
            let stream_ok = self.stream_backend.health_check().await;
            ReadinessReport {
                ready: stream_ok,
                stream: stream_ok,
                flagship: None,
            }
        }
    }
}

fn sanitize_result(mut result: TranscriptionResult) -> TranscriptionResult {
    if result.confidence.is_some_and(|c| !c.is_finite()) {
        result.confidence = None;
    }
    result
}

/// Detects mixed-script Kazakh/Russian Cyrillic and Latin code-switching in a transcript.
///
/// Triggers when either:
/// - Any single token contains both Cyrillic and Latin characters (e.g. `Kubernetes-те`, `Kaspi-ден`), or
/// - The transcript mixes at least one Cyrillic-script token and at least one Latin-script token.
#[must_use]
pub fn detect_code_switching(text: &str) -> bool {
    let mut saw_cyrillic = false;
    let mut saw_latin = false;

    for token in text.split_whitespace() {
        let mut token_cyrillic = false;
        let mut token_latin = false;
        for ch in token.chars() {
            if is_cyrillic(ch) {
                token_cyrillic = true;
            } else if is_latin(ch) {
                token_latin = true;
            }
            if token_cyrillic && token_latin {
                return true;
            }
        }
        saw_cyrillic |= token_cyrillic;
        saw_latin |= token_latin;
        if saw_cyrillic && saw_latin {
            return true;
        }
    }
    false
}

/// Detects common autoregressive ASR decoder repetition loops in a transcript.
///
/// Aligned with `quraq-text` hyphen-aware tokenization (`[^\W_]+(?:-[^\W_]+)*`):
/// - Any single character repeated 10 or more consecutive times,
/// - Any single normalized word repeated [`SINGLE_TOKEN_MIN_REPEATS`] (`6`) or more consecutive
///   times (avoiding false positives on natural `"да, да, да, да"` backchannels), or
/// - Any 2- to 6-word phrase containing at least 2 distinct words repeated 3 or more consecutive
///   times.
#[must_use]
pub fn detect_repetition_loop(text: &str) -> bool {
    let nfc = text.nfc().collect::<String>();
    if has_long_char_run(&nfc, 10) {
        return true;
    }

    let folded = nfc.to_lowercase().nfc().collect::<String>();
    let tokens = tokenize_hyphen_aware(&folded);

    if tokens.len() < SINGLE_TOKEN_MIN_REPEATS {
        return false;
    }

    // Consecutive identical word run >= SINGLE_TOKEN_MIN_REPEATS (6).
    let mut run = 1usize;
    for pair in tokens.windows(2) {
        if pair[0] == pair[1] {
            run += 1;
            if run >= SINGLE_TOKEN_MIN_REPEATS {
                return true;
            }
        } else {
            run = 1;
        }
    }

    // Consecutive n-gram run >= 3 for n in 2..=6 (requiring >= 2 distinct tokens inside the n-gram
    // so repeated single words never bypass the single-token threshold).
    for n in 2..=6 {
        if tokens.len() < n * 3 {
            continue;
        }
        for start in 0..=tokens.len() - (n * 3) {
            let first = &tokens[start..start + n];
            if !first.iter().any(|tok| *tok != first[0]) {
                continue;
            }
            let second = &tokens[start + n..start + (n * 2)];
            let third = &tokens[start + (n * 2)..start + (n * 3)];
            if first == second && second == third {
                return true;
            }
        }
    }

    false
}

/// Hyphen-aware word tokenizer matching `quraq-text` (`[^\W_]+(?:-[^\W_]+)*`).
fn tokenize_hyphen_aware(normalized: &str) -> Vec<&str> {
    let mut tokens = Vec::new();
    let bytes = normalized.as_bytes();
    let mut cursor = 0usize;

    while cursor < bytes.len() {
        let Some(ch) = normalized[cursor..].chars().next() else {
            break;
        };
        if !ch.is_alphanumeric() {
            cursor += ch.len_utf8();
            continue;
        }

        let start = cursor;
        let mut end = cursor + ch.len_utf8();

        loop {
            while end < bytes.len() {
                let Some(next_ch) = normalized[end..].chars().next() else {
                    break;
                };
                if next_ch.is_alphanumeric() {
                    end += next_ch.len_utf8();
                } else {
                    break;
                }
            }

            if end < bytes.len()
                && bytes[end] == b'-'
                && let Some(after_ch) = normalized[end + 1..].chars().next()
                && after_ch.is_alphanumeric()
            {
                end += 1 + after_ch.len_utf8();
                continue;
            }
            break;
        }

        tokens.push(&normalized[start..end]);
        cursor = end;
    }

    tokens
}

const fn is_cyrillic(ch: char) -> bool {
    matches!(ch, '\u{0400}'..='\u{04FF}' | '\u{0500}'..='\u{052F}')
}

const fn is_latin(ch: char) -> bool {
    ch.is_ascii_alphabetic() || matches!(ch, '\u{00C0}'..='\u{024F}')
}

fn has_long_char_run(text: &str, min_run: usize) -> bool {
    let mut prev: Option<char> = None;
    let mut count = 0usize;
    for ch in text.chars() {
        if ch.is_whitespace() {
            prev = None;
            count = 0;
            continue;
        }
        if prev == Some(ch) {
            count += 1;
            if count >= min_run {
                return true;
            }
        } else {
            prev = Some(ch);
            count = 1;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn code_switch_detects_hyphenated_hybrids_and_mixed_sentences() {
        assert!(detect_code_switching(
            "Біз Kubernetes-те кластер іске қостық"
        ));
        assert!(detect_code_switching("Төлем Kaspi-ден түсті"));
        assert!(detect_code_switching("Бүгін deploy жасаймыз"));
        assert!(!detect_code_switching(
            "Сәлем, қалайсың? Бүгін ауа райы жақсы."
        ));
        assert!(!detect_code_switching(
            "Hello world, this is English only 2026."
        ));
    }

    #[test]
    fn repetition_loop_aligns_with_quraq_text_and_allows_natural_backchannels() {
        // Natural 4x backchannel must NOT false-trigger (threshold raised to 6).
        assert!(!detect_repetition_loop("да, да, да, да"));
        assert!(!detect_repetition_loop("иә иә иә иә иә"));
        // 6x single-token stutter (even with commas/punctuation) triggers.
        assert!(detect_repetition_loop("да, да, да, да, да, да"));
        assert!(detect_repetition_loop("иә,иә,иә,иә,иә,иә"));
        // Multi-word phrase loop triggers.
        assert!(detect_repetition_loop("мен айттым мен айттым мен айттым"));
        // Hyphenated word loop triggers.
        assert!(detect_repetition_loop(
            "Kaspi-ден Kaspi-ден Kaspi-ден Kaspi-ден Kaspi-ден Kaspi-ден"
        ));
        // Long character run triggers.
        assert!(detect_repetition_loop("сәлем аааааааааа"));
        assert!(!detect_repetition_loop(
            "мен оны бүгін көрдім және сәлемдестім"
        ));

        // NFD-decomposed Kazakh `қайда` (`и` + U+0306 combining breve) matches NFC after normalization.
        let nfd_qaida = "\u{049b}\u{0430}\u{0438}\u{0306}\u{0434}\u{0430}";
        let three_times = format!("{nfd_qaida} қайда {nfd_qaida}");
        assert!(!detect_repetition_loop(&three_times));
        let six_times = format!("{nfd_qaida} қайда {nfd_qaida} қайда {nfd_qaida} қайда");
        assert!(detect_repetition_loop(&six_times));
    }

    #[test]
    fn cascade_mode_parsing_rejects_unknown_modes_without_reflecting_input()
    -> Result<(), ServeError> {
        assert_eq!("auto".parse::<CascadeMode>()?, CascadeMode::Auto);
        assert_eq!("STREAM".parse::<CascadeMode>()?, CascadeMode::Stream);
        assert_eq!("flagship".parse::<CascadeMode>()?, CascadeMode::Flagship);
        let err = "secret-bad-input".parse::<CascadeMode>();
        assert!(err.is_err());
        if let Err(e) = err {
            assert!(!e.to_string().contains("secret-bad-input"));
        }
        Ok(())
    }

    #[test]
    fn sanitize_result_strips_non_finite_confidence() {
        let base = TranscriptionResult {
            text: "ok".to_owned(),
            language: None,
            confidence: Some(f32::NAN),
            engine: "mock".to_owned(),
            escalated: false,
            fallback_used: false,
            duration_ms: 1,
        };
        assert_eq!(sanitize_result(base.clone()).confidence, None);

        let mut inf_res = base;
        inf_res.confidence = Some(f32::INFINITY);
        assert_eq!(sanitize_result(inf_res).confidence, None);
    }
}
