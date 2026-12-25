# Security Policy

## Supported Versions

Security fixes apply to the latest `1.x` release on `main`.

## Reporting a Vulnerability

If you find a security issue in `quraq` (such as path traversal in manifests or checkpoints, unsafe parsing, authentication bypass in `quraq-serve`, unbounded resource use, or a bypass of the licence gate), do not open a public issue.

Report it privately via [GitHub Private Vulnerability Reporting](https://github.com/unbatch/quraq/security/advisories/new) with:

1. A description of the issue and the affected component (Python package, Rust crate or script).
2. Minimal reproduction steps or a proof-of-concept file or request.
3. Impact assessment and any suggested fix.

Reports are acknowledged within 72 hours, and fixes are coordinated prior to public disclosure.

## Hardening Controls

- **Untrusted manifests and recipes:** YAML is read with `yaml.safe_load`. JSONL manifests are validated for encoding, size, finite durations and ordered timestamps.
- **Paths:** audio and output paths are resolved against a configured root; `..`, absolute overrides and links that leave the root are rejected.
- **Model files:** checkpoints use `safetensors`. `quraq release` checks SHA-256 sums and scans release folders for credentials and private addresses before an upload.
- **Bounded work:** alignment, resampling, uploads, WebSocket buffers and request queues have explicit limits.
- **Gateway:** `quraq-serve` compares API keys in constant time, keeps them out of logs and leaves CORS off by default. Set `QURAQ_API_KEY` before you expose it beyond localhost, and put TLS in front of it. The model servers (`quraq.serve_bridge`) are meant for localhost only.

## Voice Data

Voice recordings can identify a person. If you process speech of real people, you are responsible for a legal basis, storage rules and retention. In Kazakhstan, Law No. 94-V "On Personal Data and Their Protection" applies, including the requirement to store personal data of citizens inside the country.

`quraq-serve` and `quraq.serve_bridge` do not store audio.
