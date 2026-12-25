//! Constant-time Bearer token authentication middleware and WebSocket subprotocol auth.

use std::sync::Arc;

use axum::{
    extract::{Request, State},
    http::{HeaderMap, header},
    middleware::Next,
    response::Response,
};
use subtle::ConstantTimeEq;

use crate::error::ServeError;
use crate::router::AppState;

/// Safe non-secret WebSocket subprotocol echoed back to browsers authenticating via
/// `Sec-WebSocket-Protocol: quraq-v1, bearer.<token>`.
pub const WS_AUTH_SUBPROTOCOL: &str = "quraq-v1";

/// Subprotocol prefix carrying a Bearer token on browser WebSocket handshakes.
pub const WS_BEARER_SUBPROTOCOL_PREFIX: &str = "bearer.";

/// Compares two token byte slices in constant time via fixed-length SHA-256
/// digest comparison using [`subtle::ConstantTimeEq`].
///
/// Hashing both inputs to 32-byte digests eliminates secret-length branching
/// and prevents dead-code elimination of comparison work.
#[must_use]
pub fn constant_time_token_eq(expected: &[u8], provided: &[u8]) -> bool {
    let expected_digest = sha256_digest(expected);
    let provided_digest = sha256_digest(provided);
    bool::from(expected_digest.ct_eq(&provided_digest))
}

const SHA256_K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

fn sha256_compress(state: &mut [u32; 8], block: &[u8; 64]) {
    let mut schedule = [0u32; 64];
    for (idx, chunk) in block.as_chunks::<4>().0.iter().enumerate() {
        schedule[idx] = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    for idx in 16..64 {
        let s0 = schedule[idx - 15].rotate_right(7)
            ^ schedule[idx - 15].rotate_right(18)
            ^ (schedule[idx - 15] >> 3);
        let s1 = schedule[idx - 2].rotate_right(17)
            ^ schedule[idx - 2].rotate_right(19)
            ^ (schedule[idx - 2] >> 10);
        schedule[idx] = schedule[idx - 16]
            .wrapping_add(s0)
            .wrapping_add(schedule[idx - 7])
            .wrapping_add(s1);
    }

    let [
        mut h0,
        mut h1,
        mut h2,
        mut h3,
        mut h4,
        mut h5,
        mut h6,
        mut h7,
    ] = *state;
    for idx in 0..64 {
        let s1 = h4.rotate_right(6) ^ h4.rotate_right(11) ^ h4.rotate_right(25);
        let ch = (h4 & h5) ^ ((!h4) & h6);
        let temp1 = h7
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(SHA256_K[idx])
            .wrapping_add(schedule[idx]);
        let s0 = h0.rotate_right(2) ^ h0.rotate_right(13) ^ h0.rotate_right(22);
        let maj = (h0 & h1) ^ (h0 & h2) ^ (h1 & h2);
        let temp2 = s0.wrapping_add(maj);

        h7 = h6;
        h6 = h5;
        h5 = h4;
        h4 = h3.wrapping_add(temp1);
        h3 = h2;
        h2 = h1;
        h1 = h0;
        h0 = temp1.wrapping_add(temp2);
    }

    state[0] = state[0].wrapping_add(h0);
    state[1] = state[1].wrapping_add(h1);
    state[2] = state[2].wrapping_add(h2);
    state[3] = state[3].wrapping_add(h3);
    state[4] = state[4].wrapping_add(h4);
    state[5] = state[5].wrapping_add(h5);
    state[6] = state[6].wrapping_add(h6);
    state[7] = state[7].wrapping_add(h7);
}

/// FIPS 180-4 SHA-256 digest over arbitrary byte slices using pure safe Rust.
#[must_use]
fn sha256_digest(input: &[u8]) -> [u8; 32] {
    let mut state: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];

    let (blocks, rem) = input.as_chunks::<64>();
    for block in blocks {
        sha256_compress(&mut state, block);
    }

    let bit_len = (input.len() as u64).wrapping_mul(8);
    let mut final_block = [0u8; 64];
    final_block[..rem.len()].copy_from_slice(rem);
    final_block[rem.len()] = 0x80;

    if rem.len() >= 56 {
        sha256_compress(&mut state, &final_block);
        final_block = [0u8; 64];
    }
    final_block[56..64].copy_from_slice(&bit_len.to_be_bytes());
    sha256_compress(&mut state, &final_block);

    let mut out = [0u8; 32];
    for (idx, word) in state.iter().enumerate() {
        out[idx * 4..(idx + 1) * 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

/// Extracts a single `Authorization: Bearer <token>` value from HTTP headers.
///
/// Rejects requests containing multiple `Authorization` headers to prevent
/// proxy/middleware header-smuggling ambiguities.
#[must_use]
pub fn extract_bearer_token(headers: &HeaderMap) -> Option<&[u8]> {
    let mut values = headers.get_all(header::AUTHORIZATION).iter();
    let first = values.next()?;
    if values.next().is_some() {
        return None;
    }
    let header_str = first.to_str().ok()?;
    let (scheme, token) = header_str.split_once(' ')?;
    if !scheme.eq_ignore_ascii_case("bearer") {
        return None;
    }
    let trimmed = token.trim();
    if trimmed.is_empty() {
        return None;
    }
    Some(trimmed.as_bytes())
}

/// Returns `true` if `Sec-WebSocket-Protocol` offers the [`WS_AUTH_SUBPROTOCOL`] (`quraq-v1`).
#[must_use]
pub fn offers_ws_subprotocol(headers: &HeaderMap) -> bool {
    headers
        .get_all(header::SEC_WEBSOCKET_PROTOCOL)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .flat_map(|s| s.split(','))
        .any(|proto| proto.trim() == WS_AUTH_SUBPROTOCOL)
}

/// Extracts a browser WebSocket Bearer token from `Sec-WebSocket-Protocol: quraq-v1, bearer.<token>`.
///
/// Requires [`WS_AUTH_SUBPROTOCOL`] (`quraq-v1`) to also be offered so the server always echoes
/// only `quraq-v1` in `Sec-WebSocket-Protocol` and never reflects the secret token back.
/// Rejects duplicate `bearer.<token>` entries or empty tokens.
#[must_use]
pub fn extract_ws_subprotocol_token(headers: &HeaderMap) -> Option<&[u8]> {
    let mut saw_v1 = false;
    let mut found_token: Option<&[u8]> = None;

    for raw in headers.get_all(header::SEC_WEBSOCKET_PROTOCOL) {
        let header_str = raw.to_str().ok()?;
        for item in header_str.split(',') {
            let trimmed = item.trim();
            if trimmed == WS_AUTH_SUBPROTOCOL {
                saw_v1 = true;
            } else if let Some(tok) = trimmed.strip_prefix(WS_BEARER_SUBPROTOCOL_PREFIX) {
                if tok.is_empty() || found_token.is_some() {
                    return None;
                }
                found_token = Some(tok.as_bytes());
            }
        }
    }

    if saw_v1 { found_token } else { None }
}

/// Axum middleware enforcing Bearer token authentication on HTTP `/v1/*` routes
/// whenever `ServeConfig::api_key` is configured.
///
/// # Errors
///
/// Returns [`ServeError::Unauthorized`] when an API key is configured and the
/// request lacks a matching Bearer token.
pub async fn require_bearer_auth(
    State(state): State<Arc<AppState>>,
    request: Request,
    next: Next,
) -> Result<Response, ServeError> {
    if let Some(expected) = state.config().api_key() {
        let Some(provided) = extract_bearer_token(request.headers()) else {
            return Err(ServeError::Unauthorized);
        };
        if !constant_time_token_eq(expected.as_bytes(), provided) {
            return Err(ServeError::Unauthorized);
        }
    }
    Ok(next.run(request).await)
}

/// Axum middleware enforcing Bearer authentication on `/v1/stream` WebSocket upgrades.
///
/// Accepts either standard `Authorization: Bearer <token>` OR browser-compatible
/// `Sec-WebSocket-Protocol: quraq-v1, bearer.<token>` (when `Authorization` is absent).
/// If `Authorization` is present, it is validated strictly and cannot be bypassed via subprotocol.
///
/// # Errors
///
/// Returns [`ServeError::Unauthorized`] when an API key is configured and neither valid
/// credential is supplied.
pub async fn require_ws_bearer_auth(
    State(state): State<Arc<AppState>>,
    request: Request,
    next: Next,
) -> Result<Response, ServeError> {
    if let Some(expected) = state.config().api_key() {
        let headers = request.headers();
        let provided = if headers.contains_key(header::AUTHORIZATION) {
            extract_bearer_token(headers)
        } else {
            extract_ws_subprotocol_token(headers)
        };
        let Some(token) = provided else {
            return Err(ServeError::Unauthorized);
        };
        if !constant_time_token_eq(expected.as_bytes(), token) {
            return Err(ServeError::Unauthorized);
        }
    }
    Ok(next.run(request).await)
}

/// Axum middleware enforcing Bearer token authentication on `/metrics` when
/// both `api_key` is configured and `protect_metrics` is enabled.
///
/// # Errors
///
/// Returns [`ServeError::Unauthorized`] when metrics protection is active and
/// the request lacks a matching Bearer token.
pub async fn require_metrics_auth(
    State(state): State<Arc<AppState>>,
    request: Request,
    next: Next,
) -> Result<Response, ServeError> {
    if state.config().protect_metrics()
        && let Some(expected) = state.config().api_key()
    {
        let Some(provided) = extract_bearer_token(request.headers()) else {
            return Err(ServeError::Unauthorized);
        };
        if !constant_time_token_eq(expected.as_bytes(), provided) {
            return Err(ServeError::Unauthorized);
        }
    }
    Ok(next.run(request).await)
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::HeaderValue;

    fn hex_digest(bytes: &[u8]) -> String {
        let digest = sha256_digest(bytes);
        let mut out = String::with_capacity(64);
        for b in digest {
            use std::fmt::Write as _;
            let _ = write!(out, "{b:02x}");
        }
        out
    }

    #[test]
    fn sha256_matches_nist_fips_180_4_vectors() {
        assert_eq!(
            hex_digest(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hex_digest(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            hex_digest(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        assert_eq!(
            hex_digest(
                b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmn\
                  hijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu"
            ),
            "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1"
        );
    }

    #[test]
    fn constant_time_eq_handles_equal_and_unequal_lengths() {
        assert!(constant_time_token_eq(b"secret-token", b"secret-token"));
        assert!(!constant_time_token_eq(b"secret-token", b"secret-tokeX"));
        assert!(!constant_time_token_eq(b"secret-token", b"short"));
        assert!(!constant_time_token_eq(b"secret-token", b""));
    }

    #[test]
    fn extract_bearer_rejects_duplicate_and_malformed_headers() {
        let mut headers = HeaderMap::new();
        assert_eq!(extract_bearer_token(&headers), None);

        headers.insert(
            header::AUTHORIZATION,
            HeaderValue::from_static("Basic dXNlcjpwYXNz"),
        );
        assert_eq!(extract_bearer_token(&headers), None);

        headers.insert(header::AUTHORIZATION, HeaderValue::from_static("Bearer "));
        assert_eq!(extract_bearer_token(&headers), None);

        headers.insert(
            header::AUTHORIZATION,
            HeaderValue::from_static("bearer my-token"),
        );
        assert_eq!(extract_bearer_token(&headers), Some(b"my-token".as_slice()));

        headers.append(
            header::AUTHORIZATION,
            HeaderValue::from_static("Bearer second-token"),
        );
        assert_eq!(extract_bearer_token(&headers), None);
    }

    #[test]
    fn extract_ws_subprotocol_requires_quraq_v1_and_single_bearer() {
        let mut headers = HeaderMap::new();
        assert_eq!(extract_ws_subprotocol_token(&headers), None);

        // Missing `quraq-v1` is rejected so server never has to echo bearer token.
        headers.insert(
            header::SEC_WEBSOCKET_PROTOCOL,
            HeaderValue::from_static("bearer.secret-123"),
        );
        assert_eq!(extract_ws_subprotocol_token(&headers), None);

        // Valid `quraq-v1, bearer.<token>`.
        headers.insert(
            header::SEC_WEBSOCKET_PROTOCOL,
            HeaderValue::from_static("quraq-v1, bearer.secret-123"),
        );
        assert_eq!(
            extract_ws_subprotocol_token(&headers),
            Some(b"secret-123".as_slice())
        );
        assert!(offers_ws_subprotocol(&headers));

        // Duplicate `bearer.` rejected.
        headers.insert(
            header::SEC_WEBSOCKET_PROTOCOL,
            HeaderValue::from_static("quraq-v1, bearer.a, bearer.b"),
        );
        assert_eq!(extract_ws_subprotocol_token(&headers), None);

        // Empty bearer token rejected.
        headers.insert(
            header::SEC_WEBSOCKET_PROTOCOL,
            HeaderValue::from_static("quraq-v1, bearer."),
        );
        assert_eq!(extract_ws_subprotocol_token(&headers), None);
    }
}
