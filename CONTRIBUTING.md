# Contributing to `quraq`

Contributions are welcome. Keep pull requests small and focused.

## Rules

1. **Data licences.** Do not add non-commercial, ShareAlike or terms-restricted datasets or models to the commercial recipes. Every new dataset or model needs a verified licence in `src/quraq/data/license_gate.py` and a line in [`NOTICE`](NOTICE).
2. **Light core.** The base package depends only on `PyYAML`. GPU libraries stay in the `stream` and `train` extras and are imported lazily.
3. **Reproducible numbers.** Publish a WER or CER only with the dataset split, commit and decoding settings that produced it.
4. **No secrets or personal data.** No keys, credentials, private recordings or transcripts in code, tests or issues.

## Setup

You need Python 3.11+, [`uv`](https://docs.astral.sh/uv/) and, for the Rust crates, Rust 1.88+.

```bash
uv sync --extra dev
```

## Checks

CI runs the same commands:

```bash
uv run ruff check src tests
uv run ruff format --check src tests
uv run ty check src
uv run pytest

cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked

bash -n scripts/gpu_node_check.sh
shellcheck -S warning scripts/gpu_node_check.sh
```

On Windows, one script runs everything except the shell script checks, plus a scan for secrets:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/prepush-check.ps1
```

## Pull requests

- Add a test for every behaviour change, including the failure case.
- Update [`CHANGELOG.md`](CHANGELOG.md) when users will notice the change.
