"""Clean-Room Hugging Face release packager and fail-closed security gate for Quraq.

Stages verified model checkpoints into a clean-room release directory via atomic
staging, renders a Hugging Face model card with YAML frontmatter and strictly
verified benchmark metrics, writes cryptographic SHA-256 integrity manifests,
and enforces a fail-closed IP/secret/symlink/Clean-Room audit before packaging
completes or any network upload occurs.

``huggingface_hub`` is imported lazily only inside ``upload_release_to_hf`` when
``dry_run=False`` so all packaging, auditing, and dry-run planning require only
the Python standard library, PyYAML, and core Quraq modules.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import importlib
import json
import math
import os
import re
import shutil
import stat
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, NoReturn

import yaml

from quraq.data.license_gate import (
    DatasetLicenseInfo,
    LicenseTier,
    PolicyMode,
    lookup_dataset_license,
    lookup_model_license,
    validate_base_model,
)

ArchitectureTrack = Literal["qwen3_asr", "salm", "stream"]
LicenseSPDX = Literal["apache-2.0", "cc-by-4.0"]

_VALID_TRACKS: frozenset[str] = frozenset({"qwen3_asr", "salm", "stream"})
_VALID_LICENSES: frozenset[str] = frozenset({"apache-2.0", "cc-by-4.0"})

_REPO_ID_RE = re.compile(r"^[a-zA-Z0-9._-]+/[a-zA-Z0-9._-]+$")
_VERSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]{0,63}$")
_SHA256_LINE_RE = re.compile(r"^([0-9a-f]{64})  (.+)$")
_UNICODE_LINE_BREAKS: frozenset[str] = frozenset({"\u0085", "\u2028", "\u2029"})

_MAX_REPORT_BYTES: int = 16 * 1024 * 1024  # 16 MiB
_MAX_SAFETENSORS_HEADER_BYTES: int = 16 * 1024 * 1024  # 16 MiB
_SMALL_BINARY_TEXT_CHECK_BYTES: int = 256 * 1024  # 256 KiB
_MAX_TEXT_SCAN_BYTES: int = 32 * 1024 * 1024  # 32 MiB
_LARGE_FILE_PROBE_BYTES: int = 64 * 1024  # 64 KiB
_STREAM_SCAN_CHUNK_BYTES: int = 1024 * 1024  # 1 MiB
_STREAM_SCAN_OVERLAP_BYTES: int = 512
_HASH_CHUNK_BYTES: int = 1024 * 1024  # 1 MiB
_UTF16_PROBE_BYTES: int = 4096

# Generated root-level files authored by ``package_hf_release``.
_GENERATED_RELEASE_FILES: frozenset[str] = frozenset(
    {
        "README.md",
        "LICENSE",
        "SHA256SUMS.txt",
        "release_manifest.json",
    }
)
_GENERATED_RELEASE_FILES_LOWER: frozenset[str] = frozenset(
    name.lower() for name in _GENERATED_RELEASE_FILES
)

# Extensions treated as binary model/media weights whose raw payloads are skipped
# during text content scanning (forbidden filename checks, safetensors JSON header
# inspection, and small disguised-text checks still run first).
_BINARY_SKIP_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".safetensors",
        ".bin",
        ".model",
        ".pt",
        ".pth",
        ".ckpt",
        ".onnx",
        ".gguf",
        ".wav",
        ".flac",
        ".mp3",
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".ico",
        ".pdf",
        ".zip",
        ".gz",
        ".tar",
    }
)

# Extensions always decoded and scanned as text regardless of embedded NUL bytes.
_ALWAYS_TEXT_EXTENSIONS: frozenset[str] = frozenset(
    {
        "",
        ".md",
        ".txt",
        ".json",
        ".jsonl",
        ".yaml",
        ".yml",
        ".toml",
        ".py",
        ".sh",
        ".ps1",
        ".cfg",
        ".ini",
        ".conf",
        ".xml",
        ".html",
        ".csv",
        ".tsv",
        ".vocab",
        ".merges",
        ".tiktoken",
        ".sentencepiece",
    }
)

# Files/extensions indicating that a checkpoint directory holds real model artifacts.
_MODEL_ARTIFACT_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".safetensors",
        ".bin",
        ".pt",
        ".pth",
        ".model",
        ".onnx",
        ".gguf",
    }
)
_MODEL_CONFIG_FILENAMES: frozenset[str] = frozenset(
    {
        "config.json",
        "adapter_config.json",
        "generation_config.json",
        "preprocessor_config.json",
        "tokenizer_config.json",
        "model.safetensors.index.json",
        "pytorch_model.bin.index.json",
    }
)

# Training-only optimizer/scheduler/RNG state patterns excluded from release staging.
_SKIP_TRAINING_STATE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^optimizer(?:[._-].*)?\.(?:pt|pth|bin|safetensors)$", re.IGNORECASE),
    re.compile(r"^scheduler(?:[._-].*)?\.(?:pt|pth|bin|safetensors)$", re.IGNORECASE),
    re.compile(r"^rng_state.*$", re.IGNORECASE),
    re.compile(r"^scaler\.(?:pt|pth|bin)$", re.IGNORECASE),
    re.compile(r"^zero_pp_rank_.*$", re.IGNORECASE),
    re.compile(r"^mp_rank_\d+_optim_states\.pt$", re.IGNORECASE),
    re.compile(r"^\.ds_store$", re.IGNORECASE),
)

_FORBIDDEN_DIR_NAMES: frozenset[str] = frozenset({"__pycache__", ".git"})

# Forbidden filenames rejected by the fail-closed leak audit and skipped during staging.
_FORBIDDEN_FILENAME_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("dotenv", re.compile(r"^\.env(?:\..+)?$", re.IGNORECASE)),
    ("dotenv_suffix", re.compile(r"\.env$", re.IGNORECASE)),
    ("envrc", re.compile(r"^\.envrc$", re.IGNORECASE)),
    ("ssh_private_key", re.compile(r"^id_(?:rsa|dsa|ecdsa|ed25519)$", re.IGNORECASE)),
    ("private_key_ext", re.compile(r"\.key$", re.IGNORECASE)),
    ("private_json_key", re.compile(r"\.priv\.json$", re.IGNORECASE)),
    ("pkcs12_cert", re.compile(r"\.(?:p12|pfx)$", re.IGNORECASE)),
    ("pem_cert", re.compile(r"\.pem$", re.IGNORECASE)),
    ("contacts_file", re.compile(r"^contacts\.json$", re.IGNORECASE)),
    ("license_blob", re.compile(r"\.lic$", re.IGNORECASE)),
    ("train_speakers", re.compile(r"^train_speakers(?:\..+)?$", re.IGNORECASE)),
    ("python_bytecode", re.compile(r"\.pyc$", re.IGNORECASE)),
)

# Construct forbidden content regexes dynamically so static repository leak
# scanners never self-trigger on this security gate module.
_IPV4_OCTET = r"(?:25[0-5]|2[0-4]\d|1?\d?\d)"

_LEAK_DENYLIST_ENV = "QURAQ_LEAK_DENYLIST"

_FORBIDDEN_CONTENT_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "cgnat_ip",
        re.compile(
            rf"(?<![0-9.])100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.{_IPV4_OCTET}\.{_IPV4_OCTET}(?![0-9.])",
        ),
    ),
    (
        "rfc1918_10_ip",
        re.compile(
            rf"(?<![0-9.])10\.{_IPV4_OCTET}\.{_IPV4_OCTET}\.{_IPV4_OCTET}(?![0-9.])",
        ),
    ),
    (
        "rfc1918_192_168_ip",
        re.compile(
            rf"(?<![0-9.])192\.168\.{_IPV4_OCTET}\.{_IPV4_OCTET}(?![0-9.])",
        ),
    ),
    (
        "rfc1918_172_16_ip",
        re.compile(
            rf"(?<![0-9.])172\.(?:1[6-9]|2\d|3[01])\.{_IPV4_OCTET}\.{_IPV4_OCTET}(?![0-9.])",
        ),
    ),
    (
        "hf_access_credential",
        re.compile(r"(?<![A-Za-z0-9_])" + "hf" + r"_[A-Za-z0-9]{20,}"),
    ),
    (
        "github_credential",
        re.compile(
            r"(?<![A-Za-z0-9_])(?:" + "ghp" + r"_[A-Za-z0-9]+|" + "github_pat" + r"_[A-Za-z0-9_]+)",
        ),
    ),
    (
        "pem_private_key",
        re.compile(
            "-----BE" + "GIN " + r"(?:[A-Z0-9 ]* )?" + "PRIVATE " + "KEY-----",
        ),
    ),
)

_APACHE_2_0_TERMS: str = """\
                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS
"""


class ReleaseValidationError(ValueError):
    """Raised when release metadata, Clean-Room gates, checkpoints, or reports are invalid."""


class ReleaseSecurityError(RuntimeError):
    """Raised when the fail-closed release leak audit detects any security or IP violation."""

    def __init__(self, message: str, *, violations: Sequence[str] = ()) -> None:
        super().__init__(message)
        self.violations: tuple[str, ...] = tuple(violations)


def _reject_json_constant(token: str) -> Any:
    raise ReleaseValidationError(f"Non-standard JSON constant {token!r} is not permitted.")


def _loads_strict_json(raw_text: str, context: str) -> Any:
    try:
        return json.loads(raw_text, parse_constant=_reject_json_constant)
    except json.JSONDecodeError as exc:
        raise ReleaseValidationError(f"Failed to parse JSON in {context}: {exc}") from exc


def _validate_repo_id(repo_id: str) -> str:
    if not isinstance(repo_id, str) or not _REPO_ID_RE.fullmatch(repo_id):
        raise ReleaseValidationError(
            f"Invalid Hugging Face repo_id {repo_id!r}; expected '<owner>/<name>' matching "
            r"'^[a-zA-Z0-9._-]+/[a-zA-Z0-9._-]+$'."
        )
    owner, name = repo_id.split("/", 1)
    for segment in (owner, name):
        if (
            segment in (".", "..")
            or ".." in segment
            or "--" in segment
            or segment.startswith((".", "-"))
            or segment.endswith((".", "-"))
            or segment.lower().endswith(".git")
        ):
            raise ReleaseValidationError(
                f"Invalid Hugging Face repo_id segment {segment!r} in {repo_id!r}."
            )
    return repo_id


def _validate_clean_string(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ReleaseValidationError(f"{field_name} must be a non-empty string.")
    for ch in value:
        code = ord(ch)
        if code < 32 or code == 127 or ch in _UNICODE_LINE_BREAKS:
            raise ReleaseValidationError(
                f"{field_name} must not contain control characters or Unicode line breaks."
            )
    return value.strip()


_BASE_MODEL_FORBIDDEN_CHARS: frozenset[str] = frozenset({"@", ":", "#", "?", "`"})
_BASE_MODEL_SUBPATH_MARKERS: tuple[str, ...] = ("//", "/tree/", "/blob/", "/resolve/", "/raw/")
_BASE_MODEL_TRAILING_SUBPATHS: tuple[str, ...] = ("/tree", "/blob", "/resolve", "/raw")


def _validate_base_model_id(value: object) -> str:
    if not isinstance(value, str) or not value:
        raise ReleaseValidationError("base_model must be a non-empty string.")
    if any(ch.isspace() for ch in value):
        raise ReleaseValidationError("base_model must not contain whitespace.")
    cleaned = _validate_clean_string(value, "base_model")
    if any(ch in cleaned for ch in _BASE_MODEL_FORBIDDEN_CHARS):
        raise ReleaseValidationError(
            "base_model must not contain '@', ':', '#', '?', or backtick characters."
        )
    lowered = cleaned.lower()
    if any(marker in lowered for marker in _BASE_MODEL_SUBPATH_MARKERS) or lowered.endswith(
        _BASE_MODEL_TRAILING_SUBPATHS
    ):
        raise ReleaseValidationError(
            "base_model must not contain URL or repository subpath markers."
        )
    model_report = validate_base_model(
        cleaned,
        policy_mode=PolicyMode.COMMERCIAL_CLEAN,
        require_non_sanctioned=True,
    )
    if not model_report.passed:
        reasons = "; ".join(f"[{v.code}] {v.message}" for v in model_report.violations)
        raise ReleaseValidationError(
            f"base_model {cleaned!r} failed Clean-Room non-sanctioned gate: {reasons}"
        )
    info = lookup_model_license(cleaned)
    if info is None:
        raise ReleaseValidationError(
            f"base_model {cleaned!r} is not present in Quraq's verified MODEL_LICENSE_REGISTRY."
        )
    allowed_exact = {info.model_id.lower(), *(alias.lower() for alias in info.aliases)}
    if lowered not in allowed_exact:
        raise ReleaseValidationError(
            f"base_model {cleaned!r} must exactly match canonical ID {info.model_id!r} "
            "or a verified registry alias."
        )
    return info.model_id


def _validate_path_obj(value: object, field_name: str) -> Path:
    if not isinstance(value, Path):
        raise ReleaseValidationError(f"{field_name} must be a pathlib.Path, got {type(value)}.")
    raw = str(value)
    if not raw.strip() or "\x00" in raw:
        raise ReleaseValidationError(f"{field_name} contains an invalid path: {value!r}.")
    return value


def _validate_training_dataset_clean_room(dataset_id: str) -> DatasetLicenseInfo:
    """Validate a single training dataset strictly under PolicyMode.COMMERCIAL_CLEAN."""
    cleaned = _validate_clean_string(dataset_id, "training_datasets[]")
    info = lookup_dataset_license(cleaned)
    if info is None:
        raise ReleaseValidationError(
            f"Training dataset {cleaned!r} is not in Quraq's verified DATASET_REGISTRY "
            "(fail-closed under PolicyMode.COMMERCIAL_CLEAN)."
        )
    if info.is_eval_only:
        raise ReleaseValidationError(
            f"Dataset {info.dataset_id!r} is designated eval-only and must not appear in "
            "training_datasets."
        )
    if info.dataset_id == "InflexionLab/Aralas":
        raise ReleaseValidationError(
            "InflexionLab/Aralas is blocked from commercial training releases "
            "(CC-BY-NC-4.0 license; transcripts generated by a third-party ASR service)."
        )
    if (
        info.tier is not LicenseTier.GREEN
        or not info.commercial_allowed
        or info.is_non_commercial
        or info.is_share_alike
        or info.requires_legal_signoff
    ):
        raise ReleaseValidationError(
            f"Training dataset {info.dataset_id!r} (tier={info.tier.value}, "
            f"license={info.license_spdx}) failed Clean-Room gate under "
            f"PolicyMode.{PolicyMode.COMMERCIAL_CLEAN.name}."
        )
    return info


class _FrozenBenchmarkReports(dict[str, Path]):
    """Immutable ``dict[str, Path]`` supporting ``dataclasses.asdict`` and ``copy.deepcopy``."""

    def __setitem__(self, key: str, value: Path, /) -> NoReturn:
        raise TypeError("HFReleaseSpec.benchmark_reports is immutable.")

    def __delitem__(self, key: str, /) -> NoReturn:
        raise TypeError("HFReleaseSpec.benchmark_reports is immutable.")

    def pop(self, *args: Any, **kwargs: Any) -> NoReturn:
        raise TypeError("HFReleaseSpec.benchmark_reports is immutable.")

    def popitem(self) -> NoReturn:
        raise TypeError("HFReleaseSpec.benchmark_reports is immutable.")

    def clear(self) -> NoReturn:
        raise TypeError("HFReleaseSpec.benchmark_reports is immutable.")

    def update(self, *args: Any, **kwargs: Any) -> NoReturn:
        raise TypeError("HFReleaseSpec.benchmark_reports is immutable.")

    def setdefault(self, *args: Any, **kwargs: Any) -> NoReturn:
        raise TypeError("HFReleaseSpec.benchmark_reports is immutable.")

    def __ior__(self, other: Any) -> NoReturn:
        raise TypeError("HFReleaseSpec.benchmark_reports is immutable.")

    def __copy__(self) -> _FrozenBenchmarkReports:
        return _FrozenBenchmarkReports(dict.items(self))

    def __deepcopy__(self, memo: dict[int, Any]) -> _FrozenBenchmarkReports:
        copied = {copy.deepcopy(k, memo): copy.deepcopy(v, memo) for k, v in dict.items(self)}
        return _FrozenBenchmarkReports(copied)


def _validate_spec_fields(
    spec: HFReleaseSpec,
) -> tuple[str, str, tuple[str, ...], tuple[str, ...], dict[str, Path]]:
    _validate_repo_id(spec.repo_id)
    clean_model_name = _validate_clean_string(spec.model_name, "model_name")

    if spec.architecture_track not in _VALID_TRACKS:
        raise ReleaseValidationError(
            f"Unsupported architecture_track {spec.architecture_track!r}; "
            f"expected one of {sorted(_VALID_TRACKS)}."
        )

    clean_base_model = _validate_base_model_id(spec.base_model)

    if spec.license_spdx not in _VALID_LICENSES:
        raise ReleaseValidationError(
            f"Unsupported license_spdx {spec.license_spdx!r}; "
            f"expected one of {sorted(_VALID_LICENSES)}."
        )

    _validate_path_obj(spec.checkpoint_dir, "checkpoint_dir")
    _validate_path_obj(spec.output_dir, "output_dir")

    if not isinstance(spec.benchmark_reports, Mapping):
        raise ReleaseValidationError(
            f"benchmark_reports must be a mapping[str, Path], got {type(spec.benchmark_reports)}."
        )
    cleaned_reports: dict[str, Path] = {}
    for suite_name, report_path in spec.benchmark_reports.items():
        clean_suite = _validate_clean_string(suite_name, "benchmark_reports key")
        clean_path = _validate_path_obj(report_path, f"benchmark_reports[{clean_suite!r}]")
        if clean_suite in cleaned_reports:
            raise ReleaseValidationError(
                f"Duplicate benchmark_reports suite name after normalization: {clean_suite!r}."
            )
        cleaned_reports[clean_suite] = clean_path

    if not isinstance(spec.training_datasets, tuple) or len(spec.training_datasets) == 0:
        raise ReleaseValidationError(
            "training_datasets must be a non-empty tuple of verified Clean-Room dataset IDs."
        )

    canonical_train: list[str] = []
    seen_train_canonical: set[str] = set()
    for ds_id in spec.training_datasets:
        info = _validate_training_dataset_clean_room(ds_id)
        if info.dataset_id in seen_train_canonical:
            raise ReleaseValidationError(
                f"Duplicate training dataset detected: {info.dataset_id!r}."
            )
        seen_train_canonical.add(info.dataset_id)
        canonical_train.append(info.dataset_id)

    if not isinstance(spec.eval_only_datasets, tuple):
        raise ReleaseValidationError("eval_only_datasets must be a tuple of strings.")
    canonical_eval_list: list[str] = []
    seen_eval_canonical: set[str] = set()
    for eval_ds in spec.eval_only_datasets:
        cleaned_eval = _validate_clean_string(eval_ds, "eval_only_datasets[]")
        eval_info = lookup_dataset_license(cleaned_eval)
        canonical_eval = eval_info.dataset_id if eval_info is not None else cleaned_eval
        if canonical_eval in seen_train_canonical:
            raise ReleaseValidationError(
                f"Dataset {canonical_eval!r} cannot appear in both training_datasets "
                "and eval_only_datasets."
            )
        if canonical_eval in seen_eval_canonical:
            raise ReleaseValidationError(
                f"Duplicate eval_only_datasets entry detected: {canonical_eval!r}."
            )
        seen_eval_canonical.add(canonical_eval)
        canonical_eval_list.append(canonical_eval)

    if spec.training_hours is not None and (
        isinstance(spec.training_hours, bool)
        or not isinstance(spec.training_hours, (int, float))
        or not math.isfinite(spec.training_hours)
        or spec.training_hours <= 0.0
    ):
        raise ReleaseValidationError(
            f"training_hours must be a finite positive number, got {spec.training_hours!r}."
        )

    if not isinstance(spec.version, str) or not _VERSION_RE.fullmatch(spec.version):
        raise ReleaseValidationError(
            f"Invalid release version {spec.version!r}; expected semver-like identifier."
        )

    if not isinstance(spec.copy_weights, bool):
        raise ReleaseValidationError(
            f"copy_weights must be a bool, got {type(spec.copy_weights).__name__}."
        )

    if spec.model_card is not None:
        _validate_path_obj(spec.model_card, "model_card")

    return (
        clean_model_name,
        clean_base_model,
        tuple(canonical_train),
        tuple(canonical_eval_list),
        cleaned_reports,
    )


@dataclass(frozen=True)
class HFReleaseSpec:
    """Validated Clean-Room specification for packaging a Quraq Hugging Face release."""

    repo_id: str
    model_name: str
    architecture_track: ArchitectureTrack
    base_model: str
    license_spdx: LicenseSPDX
    checkpoint_dir: Path
    output_dir: Path
    benchmark_reports: dict[str, Path] = field(default_factory=_FrozenBenchmarkReports)
    training_datasets: tuple[str, ...] = ()
    eval_only_datasets: tuple[str, ...] = ()
    training_hours: float | None = None
    version: str = "1.0.1"
    copy_weights: bool = False
    model_card: Path | None = None

    def __post_init__(self) -> None:
        (
            clean_model_name,
            clean_base_model,
            canonical_train,
            canonical_eval,
            cleaned_reports,
        ) = _validate_spec_fields(self)
        object.__setattr__(self, "model_name", clean_model_name)
        object.__setattr__(self, "base_model", clean_base_model)
        object.__setattr__(self, "training_datasets", canonical_train)
        object.__setattr__(self, "eval_only_datasets", canonical_eval)
        object.__setattr__(self, "benchmark_reports", _FrozenBenchmarkReports(cleaned_reports))


def _is_within(child: Path, parent: Path) -> bool:
    """Return True if ``child`` is equal to or strictly inside ``parent``."""
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


def _is_symlink_or_junction(path: Path) -> bool:
    """Return True if ``path`` is a symlink or a Windows NTFS junction/reparse point."""
    if path.is_symlink():
        return True
    isjunction = getattr(os.path, "isjunction", None)
    if callable(isjunction):
        with contextlib.suppress(OSError):
            if bool(isjunction(path)):
                return True
    try:
        lst = os.lstat(path)
    except OSError:
        return False
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    file_attrs = getattr(lst, "st_file_attributes", 0)
    return bool(reparse_flag and (file_attrs & reparse_flag))


def _match_forbidden_filename(filename: str) -> str | None:
    """Return the violated rule name if ``filename`` is forbidden in releases."""
    for rule_name, pattern in _FORBIDDEN_FILENAME_RULES:
        if pattern.search(filename):
            return rule_name
    return None


def _is_training_state_file(filename: str) -> bool:
    """Return True if ``filename`` is a training-only optimizer/scheduler/RNG artifact."""
    return any(pattern.search(filename) for pattern in _SKIP_TRAINING_STATE_PATTERNS)


def _detect_bom_encoding(raw: bytes) -> tuple[str, int] | None:
    """Detect UTF-32, UTF-16, or UTF-8 BOMs (checking 4-byte UTF-32 before 2-byte UTF-16)."""
    if raw.startswith(b"\xff\xfe\x00\x00"):
        return ("utf-32-le", 4)
    if raw.startswith(b"\x00\x00\xfe\xff"):
        return ("utf-32-be", 4)
    if raw.startswith(b"\xff\xfe"):
        return ("utf-16-le", 2)
    if raw.startswith(b"\xfe\xff"):
        return ("utf-16-be", 2)
    if raw.startswith(b"\xef\xbb\xbf"):
        return ("utf-8", 3)
    return None


def _detect_bomless_utf16(raw: bytes) -> str | None:
    """Detect BOM-less UTF-16LE/BE text via alternating NUL-byte distribution."""
    probe = raw[:_UTF16_PROBE_BYTES]
    even_len = len(probe) - (len(probe) % 2)
    if even_len < 4:
        return None
    sample = probe[:even_len]
    half = even_len // 2
    even_nuls = sum(1 for i in range(0, even_len, 2) if sample[i] == 0)
    odd_nuls = sum(1 for i in range(1, even_len, 2) if sample[i] == 0)
    if odd_nuls / half >= 0.35 and even_nuls / half <= 0.10:
        return "utf-16-le"
    if even_nuls / half >= 0.35 and odd_nuls / half <= 0.10:
        return "utf-16-be"
    return None


def _decode_bytes_candidates(raw: bytes) -> list[str]:
    """Decode raw bytes into one or more text representations for leak scanning."""
    if not raw:
        return [""]

    bom = _detect_bom_encoding(raw)
    if bom is not None:
        enc, offset = bom
        return [raw[offset:].decode(enc, errors="replace")]

    bomless_utf16 = _detect_bomless_utf16(raw)
    if bomless_utf16 is not None:
        return [raw.decode(bomless_utf16, errors="replace")]

    utf8_text = raw.decode("utf-8", errors="replace")
    if b"\x00" in raw:
        # Also scan NUL-stripped payload so NUL-byte smuggling cannot evade regexes.
        stripped_text = raw.replace(b"\x00", b"").decode("utf-8", errors="replace")
        return [utf8_text, stripped_text]
    return [utf8_text]


def _extract_safetensors_header_text(file_path: Path, file_size: int) -> list[str]:
    """Extract UTF-8 JSON metadata header (or disguised small text) from a ``.safetensors`` file."""
    texts: list[str] = []
    if file_size >= 8:
        with file_path.open("rb") as fh:
            len_bytes = fh.read(8)
            header_len = int.from_bytes(len_bytes, byteorder="little", signed=False)
            max_allowed = min(file_size - 8, _MAX_SAFETENSORS_HEADER_BYTES)
            if 0 < header_len <= max_allowed:
                header_bytes = fh.read(header_len)
                texts.extend(_decode_bytes_candidates(header_bytes))

    if file_size <= _SMALL_BINARY_TEXT_CHECK_BYTES:
        raw = file_path.read_bytes()
        if _detect_bom_encoding(raw) is not None or _detect_bomless_utf16(raw) is not None:
            texts.extend(_decode_bytes_candidates(raw))
        elif b"\x00" not in raw:
            with contextlib.suppress(UnicodeDecodeError):
                texts.append(raw.decode("utf-8"))
    return texts


def _load_private_denylist() -> tuple[tuple[str, re.Pattern[str]], ...]:
    """Load maintainer-private leak patterns from the file named by ``QURAQ_LEAK_DENYLIST``.

    One regular expression per line; blank lines and ``#`` comments are ignored. Patterns
    match case-insensitively. Rule names carry only the line number so the patterns never
    appear in audit output. An unset variable yields no extra rules; a set variable that
    points to a missing/unreadable file or contains an invalid regex fails closed.
    """
    location = os.environ.get(_LEAK_DENYLIST_ENV)
    if location is None:
        return ()
    if not location.strip():
        raise ReleaseSecurityError(f"{_LEAK_DENYLIST_ENV} is set but empty.")
    try:
        raw_text = Path(location).read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        raise ReleaseSecurityError(
            f"{_LEAK_DENYLIST_ENV} file {location!r} is missing or unreadable: {exc}"
        ) from exc

    rules: list[tuple[str, re.Pattern[str]]] = []
    for line_no, line in enumerate(raw_text.splitlines(), start=1):
        entry = line.strip()
        if not entry or entry.startswith("#"):
            continue
        try:
            compiled = re.compile(entry, re.IGNORECASE)
        except re.error:
            # The regex error text can quote the private pattern.
            raise ReleaseSecurityError(
                f"{_LEAK_DENYLIST_ENV} file {location!r} line {line_no} is not a valid regex."
            ) from None
        rules.append((f"private_denylist:{line_no}", compiled))
    return tuple(rules)


def _scan_text_for_content_rules(
    text: str,
    rel_posix: str,
    matched_rules: set[str],
    rules: Sequence[tuple[str, re.Pattern[str]]],
) -> list[str]:
    found: list[str] = []
    for rule_name, pattern in rules:
        if rule_name in matched_rules:
            continue
        if pattern.search(text):
            matched_rules.add(rule_name)
            found.append(f"[FORBIDDEN_CONTENT:{rule_name}] {rel_posix}: matched forbidden pattern")
    return found


def _scan_file_content_for_leaks(
    file_path: Path,
    rel_posix: str,
    file_size: int,
    rules: Sequence[tuple[str, re.Pattern[str]]],
) -> list[str]:
    """Scan a regular file for forbidden patterns with bounded memory and bypass resistance."""
    ext = file_path.suffix.lower()
    matched_rules: set[str] = set()
    violations: list[str] = []

    if ext == ".safetensors":
        for text in _extract_safetensors_header_text(file_path, file_size):
            violations.extend(_scan_text_for_content_rules(text, rel_posix, matched_rules, rules))
        return violations

    if ext in _BINARY_SKIP_EXTENSIONS:
        if file_size > _SMALL_BINARY_TEXT_CHECK_BYTES:
            return []
        raw = file_path.read_bytes()
        if _detect_bom_encoding(raw) is not None or _detect_bomless_utf16(raw) is not None:
            for text in _decode_bytes_candidates(raw):
                violations.extend(
                    _scan_text_for_content_rules(text, rel_posix, matched_rules, rules)
                )
        elif b"\x00" not in raw:
            with contextlib.suppress(UnicodeDecodeError):
                decoded = raw.decode("utf-8")
                violations.extend(
                    _scan_text_for_content_rules(decoded, rel_posix, matched_rules, rules)
                )
        return violations

    if file_size <= _MAX_TEXT_SCAN_BYTES:
        raw = file_path.read_bytes()
        for text in _decode_bytes_candidates(raw):
            violations.extend(_scan_text_for_content_rules(text, rel_posix, matched_rules, rules))
        return violations

    # Bounded-memory scan for files exceeding _MAX_TEXT_SCAN_BYTES.
    if ext in _ALWAYS_TEXT_EXTENSIONS:
        with file_path.open("rb") as fh:
            head = fh.read(_LARGE_FILE_PROBE_BYTES)
            bom = _detect_bom_encoding(head)
            bomless = None if bom is not None else _detect_bomless_utf16(head)
            for text in _decode_bytes_candidates(head):
                violations.extend(
                    _scan_text_for_content_rules(text, rel_posix, matched_rules, rules)
                )
            tail_carry = head[-_STREAM_SCAN_OVERLAP_BYTES:]
            while True:
                chunk = fh.read(_STREAM_SCAN_CHUNK_BYTES)
                if not chunk:
                    break
                combined = tail_carry + chunk
                if bom is not None:
                    enc, _ = bom
                    candidates = [combined.decode(enc, errors="replace")]
                elif bomless is not None:
                    candidates = [combined.decode(bomless, errors="replace")]
                else:
                    candidates = _decode_bytes_candidates(combined)
                for text in candidates:
                    violations.extend(
                        _scan_text_for_content_rules(text, rel_posix, matched_rules, rules)
                    )
                tail_carry = chunk[-_STREAM_SCAN_OVERLAP_BYTES:]
        return violations

    # Unlisted large file with unknown extension: probe bounded head + tail without full RAM load.
    with file_path.open("rb") as fh:
        head = fh.read(_LARGE_FILE_PROBE_BYTES)
        for text in _decode_bytes_candidates(head):
            violations.extend(_scan_text_for_content_rules(text, rel_posix, matched_rules, rules))
        if file_size > _LARGE_FILE_PROBE_BYTES:
            fh.seek(max(0, file_size - _LARGE_FILE_PROBE_BYTES))
            tail = fh.read(_LARGE_FILE_PROBE_BYTES)
            for text in _decode_bytes_candidates(tail):
                violations.extend(
                    _scan_text_for_content_rules(text, rel_posix, matched_rules, rules)
                )
    return violations


def _audit_release_manifest_clean_room(manifest_path: Path) -> list[str]:
    """Validate ``release_manifest.json`` for strict PolicyMode.COMMERCIAL_CLEAN compliance."""
    violations: list[str] = []
    try:
        raw_text = manifest_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return [f"[CLEAN_ROOM_MANIFEST] release_manifest.json: unreadable UTF-8 ({exc})"]

    try:
        parsed = _loads_strict_json(raw_text, "release_manifest.json")
    except ReleaseValidationError as exc:
        return [f"[CLEAN_ROOM_MANIFEST] release_manifest.json: {exc}"]

    if not isinstance(parsed, dict):
        return ["[CLEAN_ROOM_MANIFEST] release_manifest.json: root must be a JSON object"]

    policy_mode = parsed.get("policy_mode")
    if policy_mode != PolicyMode.COMMERCIAL_CLEAN.value:
        violations.append(
            "[CLEAN_ROOM_MANIFEST] release_manifest.json: policy_mode must be "
            f"{PolicyMode.COMMERCIAL_CLEAN.value!r}, got {policy_mode!r}"
        )

    license_spdx = parsed.get("license_spdx")
    if not isinstance(license_spdx, str) or license_spdx not in _VALID_LICENSES:
        violations.append(
            "[CLEAN_ROOM_MANIFEST] release_manifest.json: license_spdx must be one of "
            f"{sorted(_VALID_LICENSES)}, got {license_spdx!r}"
        )

    base_model = parsed.get("base_model")
    try:
        _validate_base_model_id(base_model)
    except ReleaseValidationError as exc:
        violations.append(f"[CLEAN_ROOM_MANIFEST] release_manifest.json: {exc}")

    training_datasets = parsed.get("training_datasets")
    if not isinstance(training_datasets, list) or len(training_datasets) == 0:
        violations.append(
            "[CLEAN_ROOM_MANIFEST] release_manifest.json: training_datasets "
            "must be a non-empty list"
        )
    else:
        for idx, ds_item in enumerate(training_datasets):
            if not isinstance(ds_item, str):
                violations.append(
                    f"[CLEAN_ROOM_MANIFEST] release_manifest.json: training_datasets[{idx}] "
                    f"must be a string, got {type(ds_item).__name__}"
                )
                continue
            try:
                _validate_training_dataset_clean_room(ds_item)
            except ReleaseValidationError as exc:
                violations.append(f"[CLEAN_ROOM_MANIFEST] release_manifest.json: {exc}")

    return violations


def _extract_readme_frontmatter_dict(readme_path: Path) -> tuple[dict[str, Any] | None, str | None]:
    """Parse YAML frontmatter from ``README.md``, returning ``(frontmatter_or_none, error)``."""
    try:
        raw_text = readme_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return None, f"unreadable UTF-8 in README.md: {exc}"

    normalized = raw_text.replace("\r\n", "\n")
    if not normalized.startswith("---\n"):
        return None, "README.md is missing YAML frontmatter header"
    end_idx = normalized.find("\n---\n", 4)
    if end_idx == -1:
        return None, "README.md has an unterminated YAML frontmatter block"

    frontmatter_raw = normalized[4:end_idx]
    try:
        parsed = yaml.safe_load(frontmatter_raw)
    except yaml.YAMLError as exc:
        return None, f"invalid YAML frontmatter in README.md: {exc}"
    if not isinstance(parsed, dict):
        return None, "YAML frontmatter in README.md must be a mapping"
    return parsed, None


def _audit_readme_frontmatter_clean_room(
    readme_path: Path,
    *,
    require_all_keys: bool,
) -> list[str]:
    """Audit ``README.md`` YAML frontmatter for Clean-Room compliance."""
    try:
        raw_text = readme_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return [f"[CLEAN_ROOM_README] README.md: unreadable UTF-8 ({exc})"]

    normalized = raw_text.replace("\r\n", "\n")
    if not normalized.startswith("---\n"):
        if require_all_keys:
            return ["[CLEAN_ROOM_README] README.md: missing YAML frontmatter header"]
        return []

    frontmatter, err = _extract_readme_frontmatter_dict(readme_path)
    if err is not None or frontmatter is None:
        return [f"[CLEAN_ROOM_README] {err}"]

    violations: list[str] = []

    if require_all_keys or "license" in frontmatter:
        lic = frontmatter.get("license")
        if not isinstance(lic, str) or lic not in _VALID_LICENSES:
            violations.append(
                f"[CLEAN_ROOM_README] README.md frontmatter license must be one of "
                f"{sorted(_VALID_LICENSES)}, got {lic!r}"
            )

    if require_all_keys or "base_model" in frontmatter:
        base_model = frontmatter.get("base_model")
        try:
            _validate_base_model_id(base_model)
        except ReleaseValidationError as exc:
            violations.append(f"[CLEAN_ROOM_README] README.md frontmatter: {exc}")

    if require_all_keys:
        pipeline_tag = frontmatter.get("pipeline_tag")
        if pipeline_tag != "automatic-speech-recognition":
            violations.append(
                "[CLEAN_ROOM_README] README.md frontmatter pipeline_tag must be "
                f"'automatic-speech-recognition', got {pipeline_tag!r}"
            )

        language = frontmatter.get("language")
        if (
            not isinstance(language, list)
            or not language
            or not all(isinstance(item, str) and item.strip() for item in language)
        ):
            violations.append(
                "[CLEAN_ROOM_README] README.md frontmatter language "
                "must be a non-empty list of strings"
            )

    if "datasets" in frontmatter and frontmatter["datasets"] is not None:
        datasets_raw = frontmatter["datasets"]
        if not isinstance(datasets_raw, list):
            violations.append(
                "[CLEAN_ROOM_README] README.md frontmatter datasets must be a list when provided"
            )
        else:
            for idx, ds_item in enumerate(datasets_raw):
                if not isinstance(ds_item, str):
                    violations.append(
                        f"[CLEAN_ROOM_README] README.md frontmatter "
                        f"datasets[{idx}] must be a string"
                    )
                    continue
                try:
                    _validate_training_dataset_clean_room(ds_item)
                except ReleaseValidationError as exc:
                    violations.append(f"[CLEAN_ROOM_README] README.md frontmatter: {exc}")

    return violations


def audit_release_directory_for_leaks(release_dir: Path) -> list[str]:
    """Fail-closed IP, secret, forbidden-filename, symlink/junction, and Clean-Room audit.

    Returns a deterministic list of human-readable violation strings. An empty
    list indicates that the release directory passed all security and Clean-Room
    checks. Raises ``ReleaseSecurityError`` when ``QURAQ_LEAK_DENYLIST`` is set but its file
    is missing, unreadable, or holds an invalid regex.
    """
    rules = (*_FORBIDDEN_CONTENT_RULES, *_load_private_denylist())
    root = Path(release_dir)
    if _is_symlink_or_junction(root):
        return [f"[SYMLINK_ROOT] Release directory must not be a symlink or junction: {root}"]
    if not root.exists():
        return [f"[MISSING_DIR] Release directory does not exist: {root}"]
    if not root.is_dir():
        return [f"[NOT_A_DIR] Release path is not a directory: {root}"]

    resolved_root = root.resolve()
    violations: list[str] = []

    for dirpath_str, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames.sort()
        filenames.sort()
        current_dir = Path(dirpath_str)

        safe_subdirs: list[str] = []
        for dirname in dirnames:
            subdir_path = current_dir / dirname
            rel_posix = subdir_path.relative_to(root).as_posix()

            if _is_symlink_or_junction(subdir_path):
                target = subdir_path.resolve(strict=False)
                if not _is_within(target, resolved_root):
                    violations.append(
                        f"[SYMLINK_ESCAPE] {rel_posix}: directory symlink/junction points "
                        "outside release directory"
                    )
                elif not target.exists():
                    violations.append(
                        f"[SYMLINK_DANGLING] {rel_posix}: dangling directory symlink inside "
                        "release directory"
                    )
                else:
                    violations.append(
                        f"[SYMLINK_DISALLOWED] {rel_posix}: directory symlinks/junctions are "
                        "not permitted in clean-room releases"
                    )
                continue

            resolved_sub = subdir_path.resolve(strict=False)
            if not _is_within(resolved_sub, resolved_root):
                violations.append(
                    f"[PATH_ESCAPE] {rel_posix}: directory resolves outside release directory"
                )
                continue

            if dirname.lower() in _FORBIDDEN_DIR_NAMES:
                violations.append(
                    f"[FORBIDDEN_DIR] {rel_posix}: forbidden directory in release package"
                )
                continue

            safe_subdirs.append(dirname)
        dirnames[:] = safe_subdirs

        for filename in filenames:
            file_path = current_dir / filename
            rel_posix = file_path.relative_to(root).as_posix()

            if _is_symlink_or_junction(file_path):
                target = file_path.resolve(strict=False)
                if not _is_within(target, resolved_root):
                    violations.append(
                        f"[SYMLINK_ESCAPE] {rel_posix}: symlink/junction points outside "
                        "release directory"
                    )
                elif not target.exists():
                    violations.append(
                        f"[SYMLINK_DANGLING] {rel_posix}: dangling symlink inside release directory"
                    )
                else:
                    violations.append(
                        f"[SYMLINK_DISALLOWED] {rel_posix}: file symlinks/junctions are not "
                        "permitted in clean-room releases"
                    )
                continue

            resolved_file = file_path.resolve(strict=False)
            if not _is_within(resolved_file, resolved_root):
                violations.append(
                    f"[PATH_ESCAPE] {rel_posix}: file resolves outside release directory"
                )
                continue

            forbidden_rule = _match_forbidden_filename(filename)
            if forbidden_rule is not None:
                violations.append(
                    f"[FORBIDDEN_FILENAME:{forbidden_rule}] {rel_posix}: forbidden release artifact"
                )

            try:
                st = file_path.lstat()
            except OSError as exc:
                violations.append(f"[UNREADABLE_FILE] {rel_posix}: {exc}")
                continue

            if not stat.S_ISREG(st.st_mode):
                violations.append(f"[NON_REGULAR_FILE] {rel_posix}: expected a regular file")
                continue

            try:
                violations.extend(
                    _scan_file_content_for_leaks(file_path, rel_posix, st.st_size, rules)
                )
            except OSError as exc:
                violations.append(f"[UNREADABLE_FILE] {rel_posix}: {exc}")
                continue

    # Clean-Room metadata gate on release_manifest.json and README.md frontmatter when present.
    manifest_path = root / "release_manifest.json"
    if (
        manifest_path.exists()
        and not _is_symlink_or_junction(manifest_path)
        and stat.S_ISREG(manifest_path.lstat().st_mode)
    ):
        violations.extend(_audit_release_manifest_clean_room(manifest_path))

    readme_path = root / "README.md"
    if (
        readme_path.exists()
        and not _is_symlink_or_junction(readme_path)
        and stat.S_ISREG(readme_path.lstat().st_mode)
    ):
        violations.extend(_audit_readme_frontmatter_clean_room(readme_path, require_all_keys=False))

    return violations


def _require_optional_finite_float(
    mapping: Mapping[str, Any],
    key: str,
    context: str,
    *,
    max_value: float | None = None,
) -> float | None:
    if key not in mapping or mapping[key] is None:
        return None
    raw = mapping[key]
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw):
        raise ReleaseValidationError(f"{context}.{key} must be a finite number or null.")
    val = float(raw)
    if val < 0.0:
        raise ReleaseValidationError(f"{context}.{key} must be >= 0.0, got {val}.")
    if max_value is not None and val > max_value:
        raise ReleaseValidationError(f"{context}.{key} must be <= {max_value}, got {val}.")
    return val


def _require_finite_float(mapping: Mapping[str, Any], key: str, context: str) -> float:
    val = _require_optional_finite_float(mapping, key, context)
    if val is None:
        raise ReleaseValidationError(f"{context}.{key} is required and must be a finite number.")
    return val


def _validate_benchmark_report_mapping(suite_name: str, parsed: object) -> Mapping[str, Any]:
    """Validate an in-memory benchmark report mapping against Quraq's schema."""
    if not isinstance(parsed, Mapping):
        raise ReleaseValidationError(
            f"Benchmark report for suite {suite_name!r} must be a JSON object."
        )

    strict = parsed.get("strict")
    if not isinstance(strict, Mapping):
        raise ReleaseValidationError(
            f"Benchmark report for suite {suite_name!r} is missing required 'strict' object."
        )

    ctx = f"benchmark_reports[{suite_name!r}]"
    _require_finite_float(strict, "wer", f"{ctx}.strict")
    _require_finite_float(strict, "cer", f"{ctx}.strict")
    _require_finite_float(strict, "ms_wer", f"{ctx}.strict")
    _require_optional_finite_float(strict, "sp_wer_w1", f"{ctx}.strict")
    _require_optional_finite_float(strict, "iw_wer", f"{ctx}.strict")
    _require_optional_finite_float(parsed, "script_accuracy", ctx, max_value=1.0)

    pc_f1 = parsed.get("pc_f1")
    if pc_f1 is not None:
        if not isinstance(pc_f1, Mapping):
            raise ReleaseValidationError(f"{ctx}.pc_f1 must be an object or null.")
        _require_optional_finite_float(pc_f1, "combined_f1", f"{ctx}.pc_f1", max_value=1.0)

    benchmark_meta = parsed.get("benchmark")
    if benchmark_meta is not None:
        if not isinstance(benchmark_meta, Mapping):
            raise ReleaseValidationError(f"{ctx}.benchmark must be an object or null.")
        _require_optional_finite_float(benchmark_meta, "rtfx", f"{ctx}.benchmark")

    raw_samples = parsed.get("num_samples")
    if raw_samples is None and isinstance(benchmark_meta, Mapping):
        raw_samples = benchmark_meta.get("num_samples")
    if isinstance(raw_samples, bool) or not isinstance(raw_samples, int) or raw_samples < 0:
        raise ReleaseValidationError(f"{ctx}.num_samples must be a non-negative integer.")

    return parsed


def _load_and_validate_benchmark_report(suite_name: str, report_path: Path) -> dict[str, Any]:
    """Load and strictly validate a ``quraq benchmark`` JSON report."""
    if not report_path.exists():
        raise ReleaseValidationError(
            f"Benchmark report for suite {suite_name!r} does not exist: {report_path}"
        )
    st = report_path.stat()
    if not stat.S_ISREG(st.st_mode):
        raise ReleaseValidationError(
            f"Benchmark report for suite {suite_name!r} must be a regular file: {report_path}"
        )
    if st.st_size > _MAX_REPORT_BYTES:
        raise ReleaseValidationError(
            f"Benchmark report for suite {suite_name!r} exceeds {_MAX_REPORT_BYTES} bytes."
        )

    try:
        raw_text = report_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ReleaseValidationError(
            f"Failed to read benchmark report for suite {suite_name!r} ({report_path}): {exc}"
        ) from exc

    parsed = _loads_strict_json(raw_text, f"benchmark_reports[{suite_name!r}] ({report_path})")
    _validate_benchmark_report_mapping(suite_name, parsed)
    assert isinstance(parsed, dict)
    return parsed


def _escape_md_cell(text: str) -> str:
    return text.replace("\r", " ").replace("\n", " ").replace("|", "\\|").replace("`", "'")


def _escape_md_inline(text: str) -> str:
    return text.replace("\r", " ").replace("\n", " ").replace("`", "'")


def _fmt_pct(value: object) -> str:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0.0
    ):
        return "N/A"
    return f"{float(value) * 100:.2f}%"


def _fmt_rtfx(value: object) -> str:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0.0
    ):
        return "N/A"
    return f"{float(value):.2f}x"


def _render_quickstart_snippet(spec: HFReleaseSpec) -> str:
    repo_literal = json.dumps(spec.repo_id, ensure_ascii=False)
    if spec.architecture_track == "qwen3_asr":
        return "\n".join(
            [
                "```python",
                "import soundfile as sf",
                "import torch",
                "from qwen_asr import Qwen3ASRModel",
                "from quraq.speech_segmentation import cut_long_audio",
                "",
                "# Avoids very slow first calls on audio of new lengths:",
                "torch.backends.cuda.enable_cudnn_sdp(False)",
                "model = Qwen3ASRModel.from_pretrained(",
                f"    {repo_literal},",
                "    dtype=torch.bfloat16,",
                '    device_map="auto",',
                ")",
                'audio, rate = sf.read("sample.wav", dtype="float32")',
                "# Cut at pauses and drop non-speech (needs: pip install silero-vad onnxruntime).",
                "pieces = cut_long_audio(audio, rate)",
                "results = (",
                "    model.transcribe([(p, rate) for p in pieces]) if pieces else []",
                ")",
                'print(" ".join(r.text for r in results))',
                "```",
            ]
        )
    if spec.architecture_track == "salm":
        return "\n".join(
            [
                "```python",
                "import soundfile as sf",
                "import torch",
                "from quraq.training.salm_model import QuraqSALMRuntime",
                "",
                "runtime = QuraqSALMRuntime.from_pretrained(",
                f"    {repo_literal},",
                '    device="cuda",',
                "    dtype=torch.bfloat16,",
                ")",
                'waveform, sr = sf.read("sample.wav", dtype="float32")',
                "transcripts = runtime.generate_batch(",
                "    [waveform],",
                "    sample_rate=sr,",
                "    max_new_tokens=256,",
                ")",
                "print(transcripts[0])",
                "```",
            ]
        )
    return "\n".join(
        [
            "```python",
            "import soundfile as sf",
            "import torch",
            "from quraq.speech_segmentation import cut_long_audio",
            "from quraq.training.stream_trainer import QuraqStreamModelRuntime",
            "",
            "runtime = QuraqStreamModelRuntime.from_pretrained(",
            f"    {repo_literal},",
            '    device="cuda",',
            "    dtype=torch.float32,",
            ")",
            'waveform, sr = sf.read("sample.wav", dtype="float32")',
            "# Cut at pauses and drop non-speech (needs: pip install silero-vad onnxruntime).",
            'pieces = cut_long_audio(waveform, sr, model="stream")',
            "transcripts = runtime.transcribe_batch(pieces, sample_rate=sr)",
            'print(" ".join(transcripts))',
            "```",
        ]
    )


def render_hf_model_card(
    spec: HFReleaseSpec,
    parsed_benchmarks: Mapping[str, Mapping[str, Any]],
) -> str:
    """Render a valid Hugging Face ``README.md`` model card with YAML frontmatter.

    All benchmark cells are validated and rendered strictly from
    ``parsed_benchmarks``; missing optional metrics render as ``N/A`` and
    numbers are never fabricated.
    """
    if not isinstance(parsed_benchmarks, Mapping):
        raise ReleaseValidationError(
            f"parsed_benchmarks must be a mapping, got {type(parsed_benchmarks).__name__}."
        )
    for suite_name, report in parsed_benchmarks.items():
        _validate_clean_string(suite_name, "parsed_benchmarks key")
        _validate_benchmark_report_mapping(suite_name, report)

    frontmatter_payload: dict[str, Any] = {
        "language": ["kk", "ru", "en"],
        "license": spec.license_spdx,
        "base_model": spec.base_model,
        "pipeline_tag": "automatic-speech-recognition",
        "tags": [
            "quraq",
            "speech-to-text",
            "code-switching",
            "kazakh",
            "russian",
            "english",
            "clean-room",
        ],
    }
    frontmatter_yaml = yaml.safe_dump(
        frontmatter_payload,
        sort_keys=False,
        allow_unicode=True,
        width=4096,
    ).strip()

    base_model_info = lookup_model_license(spec.base_model)
    base_license_label = (
        base_model_info.license_spdx if base_model_info is not None else "Verified Permissive"
    )
    hours_line = (
        f"- **Training Hours:** {spec.training_hours:.1f} h"
        if spec.training_hours is not None
        else "- **Training Hours:** Not reported"
    )

    safe_model_name = _escape_md_inline(spec.model_name)
    safe_repo_id = _escape_md_inline(spec.repo_id)
    safe_base_model = _escape_md_inline(spec.base_model)
    safe_version = _escape_md_inline(spec.version)

    lines: list[str] = [
        "---",
        frontmatter_yaml,
        "---",
        "",
        f"# {safe_model_name}",
        "",
        "## Overview",
        "",
        (
            f"**{safe_model_name}** (`{safe_repo_id}`, v{safe_version}) is a trilingual "
            "Kazakh-Russian-English (`kk` / `ru` / `en`) code-switching Speech-to-Text model "
            "trained under the **Quraq** Clean-Room framework by Unbatch."
        ),
        "",
        f"- **Repository:** `{safe_repo_id}`",
        f"- **Architecture Track:** `{spec.architecture_track}`",
        f"- **Base Model:** `{safe_base_model}` ({base_license_label})",
        f"- **License:** `{spec.license_spdx}`",
        hours_line,
        "",
        "### Canon B Mixed-Script Orthography",
        "",
        (
            "Outputs follow Quraq **Canon B Mixed-Script** orthography: Kazakh and Russian "
            "words are transcribed in native Cyrillic (preserving Kazakh-specific letters "
            "`ә, ғ, қ, ң, ө, ұ, ү, һ, і`), English stems and technical/brand terms are kept "
            "in Latin script, and intra-word morphological code-switches use hyphenated suffixes "
            "(for example, `deploy-ды`, `TikTok-та`, `API-лар`) with restored punctuation and "
            "capitalization."
        ),
        "",
        "## Benchmarks",
        "",
    ]

    if parsed_benchmarks:
        lines.extend(
            [
                (
                    "| Suite | WER Strict | CER | MS-WER | SP-WER ±1 | IW-WER | "
                    "Script Acc | P&C F1 | RTFx | Samples |"
                ),
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for suite_name in sorted(parsed_benchmarks):
            report = parsed_benchmarks[suite_name]
            strict = report.get("strict")
            strict_map: Mapping[str, Any] = strict if isinstance(strict, Mapping) else {}
            pc_f1 = report.get("pc_f1")
            pc_map: Mapping[str, Any] = pc_f1 if isinstance(pc_f1, Mapping) else {}
            bench = report.get("benchmark")
            bench_map: Mapping[str, Any] = bench if isinstance(bench, Mapping) else {}

            raw_samples = report.get("num_samples")
            if raw_samples is None:
                raw_samples = bench_map.get("num_samples")
            samples_str = (
                str(raw_samples)
                if isinstance(raw_samples, int)
                and not isinstance(raw_samples, bool)
                and raw_samples >= 0
                else "N/A"
            )

            lines.append(
                f"| **{_escape_md_cell(suite_name)}** "
                f"| {_fmt_pct(strict_map.get('wer'))} "
                f"| {_fmt_pct(strict_map.get('cer'))} "
                f"| {_fmt_pct(strict_map.get('ms_wer'))} "
                f"| {_fmt_pct(strict_map.get('sp_wer_w1'))} "
                f"| {_fmt_pct(strict_map.get('iw_wer'))} "
                f"| {_fmt_pct(report.get('script_accuracy'))} "
                f"| {_fmt_pct(pc_map.get('combined_f1'))} "
                f"| {_fmt_rtfx(bench_map.get('rtfx'))} "
                f"| {samples_str} |"
            )
    else:
        lines.append("No verified benchmark reports were attached to this release package.")

    lines.extend(
        [
            "",
            "## Training data",
            "",
            (
                "Every training corpus listed below passed Quraq's fail-closed "
                "`PolicyMode.COMMERCIAL_CLEAN` license gate (GREEN tier, commercially "
                "permissive, non-ShareAlike, non-eval-only)."
            ),
            "",
            "| Dataset | Role | License (SPDX) | Governance Tier |",
            "|---|---|---|---|",
        ]
    )

    for ds_id in spec.training_datasets:
        info = _validate_training_dataset_clean_room(ds_id)
        spdx_display = info.license_spdx
        if info.requires_shard_filter:
            spdx_display = f"{spdx_display} ({info.requires_shard_filter} shards only)"
        lines.append(
            f"| `{_escape_md_cell(info.dataset_id)}` "
            f"| Training "
            f"| {_escape_md_cell(spdx_display)} "
            f"| GREEN (Commercial Clean) |"
        )

    if spec.eval_only_datasets:
        lines.extend(
            [
                "",
                "### Evaluation-only corpora",
                "",
                (
                    "The following datasets are strictly segregated for speaker-disjoint "
                    "benchmarking and R&D diagnostics only. Zero audio or transcript tokens "
                    "from these corpora were used during training."
                ),
                "",
                "| Dataset | Role | License / Status |",
                "|---|---|---|",
            ]
        )
        for eval_ds in spec.eval_only_datasets:
            eval_info = lookup_dataset_license(eval_ds)
            canonical_eval = eval_info.dataset_id if eval_info is not None else eval_ds
            eval_spdx = eval_info.license_spdx if eval_info is not None else "Segregated Eval-Only"
            lines.append(
                f"| `{_escape_md_cell(canonical_eval)}` "
                f"| Eval-only "
                f"| {_escape_md_cell(eval_spdx)} |"
            )

    license_upper = "Apache-2.0" if spec.license_spdx == "apache-2.0" else "CC-BY-4.0"
    lines.extend(
        [
            "",
            "## Quickstart",
            "",
            _render_quickstart_snippet(spec),
            "",
            "## Compliance & Attribution",
            "",
            (
                f"- **License:** Released under **{license_upper}** (see `LICENSE` in this "
                f"repository). Derived from `{safe_base_model}` ({base_license_label}); "
                "upstream notices and attribution requirements apply."
            ),
            (
                "- **Regulatory Notice:** This software and model weights implement automated "
                "Speech-to-Text recognition only. They are **not** cryptographic information "
                "protection tools (не являются СКЗИ / not SKZI)."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def _render_license_text(spec: HFReleaseSpec) -> str:
    base_info = lookup_model_license(spec.base_model)
    base_spdx = base_info.license_spdx if base_info is not None else "Verified Permissive"
    if spec.license_spdx == "apache-2.0":
        return (
            _APACHE_2_0_TERMS
            + "\n"
            + "   APPENDIX: Copyright & Upstream Attribution Notice\n"
            + "\n"
            + f"   Copyright 2026 Unbatch — {spec.model_name} ({spec.repo_id})\n"
            + "\n"
            + '   Licensed under the Apache License, Version 2.0 (the "License");\n'
            + "   you may not use this file except in compliance with the License.\n"
            + "   You may obtain a copy of the License at\n"
            + "\n"
            + "       http://www.apache.org/licenses/LICENSE-2.0\n"
            + "\n"
            + "   Unless required by applicable law or agreed to in writing, software\n"
            + '   distributed under the License is distributed on an "AS IS" BASIS,\n'
            + "   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.\n"
            + "   See the License for the specific language governing permissions and\n"
            + "   limitations under the License.\n"
            + "\n"
            + f"   Upstream base model attribution: {spec.base_model} ({base_spdx}).\n"
        )
    return (
        "Creative Commons Attribution 4.0 International (CC-BY-4.0)\n"
        "===========================================================\n"
        "\n"
        "Full Legal Code: https://creativecommons.org/licenses/by/4.0/legalcode\n"
        "\n"
        f"Licensed Material: {spec.model_name} ({spec.repo_id})\n"
        "Licensor / Attribution: Unbatch (https://unbatch.dev)\n"
        f"Upstream Base Model Attribution: {spec.base_model} ({base_spdx})\n"
        "\n"
        "1. Permissions (You are free to):\n"
        "   - Share: copy and redistribute the material in any medium or format\n"
        "     for any purpose, even commercially.\n"
        "   - Adapt: remix, transform, and build upon the material for any\n"
        "     purpose, even commercially.\n"
        "   The licensor cannot revoke these freedoms as long as you follow the\n"
        "   license terms.\n"
        "\n"
        "2. Conditions (Under the following terms):\n"
        "   - Attribution: You must give appropriate credit to Unbatch and\n"
        "     upstream model/corpus contributors, provide a link to the license\n"
        "     (https://creativecommons.org/licenses/by/4.0/legalcode), and\n"
        "     indicate if changes were made. You may do so in any reasonable\n"
        "     manner, but not in any way that suggests the licensor endorses you\n"
        "     or your use.\n"
        "   - No additional restrictions: You may not apply legal terms or\n"
        "     technological measures that legally restrict others from doing\n"
        "     anything the license permits.\n"
        "\n"
        "3. Notices:\n"
        "   - You do not have to comply with the license for elements of the\n"
        "     material in the public domain or where your use is permitted by an\n"
        "     applicable exception or limitation.\n"
        "   - No warranties are given. The license may not give you all of the\n"
        "     permissions necessary for your intended use (for example, publicity,\n"
        "     privacy, or moral rights may limit how you use the material).\n"
        "\n"
        "4. Disclaimer of Warranties and Limitation of Liability:\n"
        "   Unless otherwise separately undertaken by the Licensor, to the extent\n"
        "   possible, the Licensor offers the Licensed Material as-is and\n"
        "   as-available, and makes no representations or warranties of any kind\n"
        "   concerning the Licensed Material, whether express, implied, statutory,\n"
        "   or other. In no event will the Licensor be liable to You on any legal\n"
        "   theory for any direct, special, indirect, incidental, consequential,\n"
        "   punitive, exemplary, or other losses, costs, expenses, or damages\n"
        "   arising out of this Public License or use of the Licensed Material.\n"
    )


def _atomic_write_text(target_path: Path, content: str) -> None:
    """Atomically write UTF-8 text to ``target_path``, refusing symlinks/junctions."""
    if _is_symlink_or_junction(target_path):
        raise ReleaseSecurityError(
            f"Refusing to overwrite symlink/junction target: {target_path}",
            violations=(f"[SYMLINK_TARGET] {target_path}",),
        )
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=target_path.parent,
            prefix=f".{target_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_fh:
            tmp_path = Path(tmp_fh.name)
            tmp_fh.write(content)
            tmp_fh.flush()
        if _is_symlink_or_junction(target_path):
            raise ReleaseSecurityError(
                f"Refusing to overwrite symlink/junction target: {target_path}",
                violations=(f"[SYMLINK_TARGET] {target_path}",),
            )
        os.replace(tmp_path, target_path)
    except BaseException:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink()
        raise


def _sha256_file(file_path: Path) -> str:
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        while True:
            chunk = fh.read(_HASH_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _is_model_weight_or_config(filename: str) -> bool:
    lower = filename.lower()
    if lower in _MODEL_CONFIG_FILENAMES:
        return True
    return Path(lower).suffix in _MODEL_ARTIFACT_EXTENSIONS


def _stage_file(src: Path, dst: Path, *, copy_weights: bool) -> None:
    """Stage ``src`` into ``dst``; hardlink only binary weights when ``copy_weights=False``."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or _is_symlink_or_junction(dst):
        if dst.is_dir() and not _is_symlink_or_junction(dst):
            raise ReleaseValidationError(f"Cannot overwrite directory {dst} with file {src}.")
        dst.unlink()

    allow_hardlink = (not copy_weights) and (src.suffix.lower() in _MODEL_ARTIFACT_EXTENSIONS)
    if not allow_hardlink:
        shutil.copy2(src, dst)
        return

    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _collect_release_files(release_dir: Path) -> list[tuple[str, Path]]:
    """Return sorted ``(rel_posix, path)`` pairs for all regular files in ``release_dir``."""
    entries: list[tuple[str, Path]] = []
    for dirpath_str, dirnames, filenames in os.walk(release_dir, followlinks=False):
        dirnames.sort()
        filenames.sort()
        current_dir = Path(dirpath_str)
        for filename in filenames:
            file_path = current_dir / filename
            rel_posix = file_path.relative_to(release_dir).as_posix()
            entries.append((rel_posix, file_path))
    entries.sort(key=lambda item: item[0])
    return entries


def _load_custom_model_card(spec: HFReleaseSpec) -> str | None:
    """Return the text of ``spec.model_card`` after validating it, or ``None`` if unset."""
    card_path = spec.model_card
    if card_path is None:
        return None
    if _is_symlink_or_junction(card_path):
        raise ReleaseValidationError(f"model_card must not be a symlink or junction: {card_path}")
    try:
        is_regular = stat.S_ISREG(card_path.lstat().st_mode)
    except OSError as exc:
        raise ReleaseValidationError(f"model_card is not readable: {card_path} ({exc})") from exc
    if not is_regular:
        raise ReleaseValidationError(f"model_card must be a regular file: {card_path}")

    violations = _audit_readme_frontmatter_clean_room(card_path, require_all_keys=True)
    if violations:
        raise ReleaseValidationError(
            "model_card failed Clean-Room frontmatter validation: " + "; ".join(violations)
        )
    frontmatter, err = _extract_readme_frontmatter_dict(card_path)
    if frontmatter is None:
        raise ReleaseValidationError(f"model_card frontmatter is invalid: {err}")
    for key, expected in (("license", spec.license_spdx), ("base_model", spec.base_model)):
        if frontmatter.get(key) != expected:
            raise ReleaseValidationError(
                f"model_card frontmatter {key} {frontmatter.get(key)!r} does not match "
                f"the release spec ({expected!r})."
            )
    try:
        return card_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ReleaseValidationError(f"model_card is not readable UTF-8: {card_path}") from exc


def package_hf_release(spec: HFReleaseSpec) -> dict[str, Any]:
    """Package a validated Quraq checkpoint into a Clean-Room Hugging Face release directory.

    Stages into a temporary sibling directory, validates every staged artifact
    with ``audit_release_directory_for_leaks``, and atomically promotes to
    ``spec.output_dir`` only after all security and Clean-Room gates pass.
    """
    if not isinstance(spec, HFReleaseSpec):
        raise ReleaseValidationError(f"spec must be an HFReleaseSpec, got {type(spec).__name__}.")
    # Re-validate all spec invariants in case caller bypassed __post_init__.
    _validate_spec_fields(spec)

    if _is_symlink_or_junction(spec.checkpoint_dir):
        raise ReleaseSecurityError(
            f"checkpoint_dir must not be a symlink or junction: {spec.checkpoint_dir}",
            violations=(f"[SYMLINK_CHECKPOINT] {spec.checkpoint_dir}",),
        )
    if not spec.checkpoint_dir.exists() or not spec.checkpoint_dir.is_dir():
        raise ReleaseValidationError(
            f"checkpoint_dir does not exist or is not a directory: {spec.checkpoint_dir}"
        )

    if _is_symlink_or_junction(spec.output_dir):
        raise ReleaseSecurityError(
            f"output_dir must not be a symlink or junction: {spec.output_dir}",
            violations=(f"[SYMLINK_OUTPUT] {spec.output_dir}",),
        )
    if spec.output_dir.exists() and not spec.output_dir.is_dir():
        raise ReleaseValidationError(f"output_dir exists and is not a directory: {spec.output_dir}")

    checkpoint_root = spec.checkpoint_dir.resolve()
    output_root = spec.output_dir.resolve()
    if (
        output_root == checkpoint_root
        or _is_within(output_root, checkpoint_root)
        or _is_within(checkpoint_root, output_root)
    ):
        raise ReleaseValidationError(
            "output_dir and checkpoint_dir must be distinct, non-nested directories."
        )

    if spec.output_dir.exists() and any(spec.output_dir.iterdir()):
        raise ReleaseValidationError(
            f"output_dir already exists and is not empty: {spec.output_dir}"
        )

    # Load and strictly validate every benchmark report before touching the filesystem.
    parsed_benchmarks: dict[str, dict[str, Any]] = {}
    for suite_name in sorted(spec.benchmark_reports):
        parsed_benchmarks[suite_name] = _load_and_validate_benchmark_report(
            suite_name,
            spec.benchmark_reports[suite_name],
        )

    custom_model_card = _load_custom_model_card(spec)

    # Discover stageable checkpoint files; reject ALL symlinks/junctions fail-closed.
    stage_plan: list[tuple[Path, Path]] = []
    has_model_artifact = False

    for dirpath_str, dirnames, filenames in os.walk(checkpoint_root, followlinks=False):
        dirnames.sort()
        filenames.sort()
        current_dir = Path(dirpath_str)

        filtered_dirs: list[str] = []
        for dirname in dirnames:
            subdir_path = current_dir / dirname
            rel_sub = subdir_path.relative_to(checkpoint_root).as_posix()
            if _is_symlink_or_junction(subdir_path):
                raise ReleaseSecurityError(
                    f"Symlink or junction directory inside checkpoint_dir is disallowed: {rel_sub}",
                    violations=(f"[SYMLINK_CHECKPOINT_DIR] {rel_sub}",),
                )
            if not _is_within(subdir_path.resolve(strict=False), checkpoint_root):
                raise ReleaseSecurityError(
                    f"Directory inside checkpoint_dir resolves outside root: {rel_sub}",
                    violations=(f"[PATH_ESCAPE] {rel_sub}",),
                )
            if dirname.lower() in _FORBIDDEN_DIR_NAMES:
                continue
            filtered_dirs.append(dirname)
        dirnames[:] = filtered_dirs

        for filename in filenames:
            src_path = current_dir / filename
            rel_path = src_path.relative_to(checkpoint_root)
            rel_posix = rel_path.as_posix()

            # Reject ALL file symlinks/junctions inside checkpoint_dir (never follow links).
            if _is_symlink_or_junction(src_path):
                raise ReleaseSecurityError(
                    f"Symlink or junction file inside checkpoint_dir is disallowed: {rel_posix}",
                    violations=(f"[SYMLINK_CHECKPOINT_FILE] {rel_posix}",),
                )
            if not _is_within(src_path.resolve(strict=False), checkpoint_root):
                raise ReleaseSecurityError(
                    f"File inside checkpoint_dir resolves outside root: {rel_posix}",
                    violations=(f"[PATH_ESCAPE] {rel_posix}",),
                )

            # Skip root-level release metadata files (case-insensitive) authored by packager.
            if len(rel_path.parts) == 1 and filename.lower() in _GENERATED_RELEASE_FILES_LOWER:
                continue

            # Skip training-only optimizer/scheduler/RNG state files and forbidden secret files.
            if _is_training_state_file(filename) or _match_forbidden_filename(filename) is not None:
                continue

            st = src_path.lstat()
            if not stat.S_ISREG(st.st_mode):
                raise ReleaseValidationError(f"Non-regular file inside checkpoint_dir: {rel_posix}")

            if _is_model_weight_or_config(filename):
                has_model_artifact = True

            stage_plan.append((src_path, rel_path))

    if not has_model_artifact:
        raise ReleaseValidationError(
            f"checkpoint_dir {checkpoint_root} does not contain any model weight or config file."
        )

    # Stage everything into an isolated temporary sibling directory and promote atomically.
    output_parent = output_root.parent
    output_parent.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(
        tempfile.mkdtemp(
            dir=str(output_parent),
            prefix=f".{output_root.name}.staging.",
        )
    )
    promoted = False
    try:
        staging_root = staging_dir.resolve()
        for src_path, rel_path in stage_plan:
            dst_path = staging_root / rel_path
            if not _is_within(dst_path.resolve(strict=False), staging_root):
                raise ReleaseSecurityError(
                    f"Path traversal detected while staging {rel_path.as_posix()}",
                    violations=(f"[PATH_TRAVERSAL] {rel_path.as_posix()}",),
                )
            _stage_file(src_path, dst_path, copy_weights=spec.copy_weights)

        readme_text = (
            custom_model_card
            if custom_model_card is not None
            else render_hf_model_card(spec, parsed_benchmarks)
        )
        _atomic_write_text(staging_root / "README.md", readme_text)
        _atomic_write_text(staging_root / "LICENSE", _render_license_text(spec))

        pre_manifest_files = [
            (rel, path)
            for rel, path in _collect_release_files(staging_root)
            if rel not in ("SHA256SUMS.txt", "release_manifest.json")
        ]
        manifest_file_entries: dict[str, dict[str, Any]] = {}
        for rel_posix, file_path in pre_manifest_files:
            manifest_file_entries[rel_posix] = {
                "size_bytes": file_path.lstat().st_size,
                "sha256": _sha256_file(file_path),
            }

        release_manifest: dict[str, Any] = {
            "schema_version": "1.0.0",
            "repo_id": spec.repo_id,
            "model_name": spec.model_name,
            "version": spec.version,
            "architecture_track": spec.architecture_track,
            "base_model": spec.base_model,
            "license_spdx": spec.license_spdx,
            "policy_mode": PolicyMode.COMMERCIAL_CLEAN.value,
            "training_datasets": list(spec.training_datasets),
            "eval_only_datasets": list(spec.eval_only_datasets),
            "training_hours": spec.training_hours,
            "benchmarks_included": sorted(parsed_benchmarks),
            "sha256sums_file": "SHA256SUMS.txt",
            "files": manifest_file_entries,
        }
        _atomic_write_text(
            staging_root / "release_manifest.json",
            json.dumps(release_manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        )

        sha256_manifest: dict[str, str] = {}
        for rel_posix, file_path in _collect_release_files(staging_root):
            if rel_posix == "SHA256SUMS.txt":
                continue
            sha256_manifest[rel_posix] = _sha256_file(file_path)

        sha256_lines = [f"{digest}  {rel_posix}" for rel_posix, digest in sha256_manifest.items()]
        _atomic_write_text(staging_root / "SHA256SUMS.txt", "\n".join(sha256_lines) + "\n")

        # Fail-closed security & Clean-Room audit BEFORE promoting to output_dir.
        violations = audit_release_directory_for_leaks(staging_root)
        if violations:
            raise ReleaseSecurityError(
                f"Release leak audit failed with {len(violations)} violation(s): "
                + "; ".join(violations),
                violations=violations,
            )

        final_files = _collect_release_files(staging_root)
        total_bytes = sum(path.lstat().st_size for _, path in final_files)

        # Atomically promote staging_dir -> output_root.
        if output_root.exists():
            if _is_symlink_or_junction(output_root):
                raise ReleaseSecurityError(
                    f"output_dir became a symlink or junction: {output_root}",
                    violations=(f"[SYMLINK_OUTPUT] {output_root}",),
                )
            try:
                output_root.rmdir()
            except OSError as exc:
                raise ReleaseValidationError(
                    f"output_dir already exists and is not empty: {output_root}"
                ) from exc

        os.rename(staging_root, output_root)
        promoted = True
    finally:
        if not promoted:
            shutil.rmtree(staging_dir, ignore_errors=True)

    return {
        "repo_id": spec.repo_id,
        "output_dir": str(output_root),
        "num_files": len(final_files),
        "total_bytes": total_bytes,
        "sha256_manifest": sha256_manifest,
        "benchmarks_included": sorted(parsed_benchmarks),
        "leak_audit_passed": True,
    }


def _validate_readme_frontmatter(readme_path: Path) -> None:
    if _is_symlink_or_junction(readme_path):
        raise ReleaseSecurityError(
            f"Model card must not be a symlink or junction: {readme_path}",
            violations=(f"[SYMLINK_README] {readme_path}",),
        )
    if not readme_path.exists() or not stat.S_ISREG(readme_path.lstat().st_mode):
        raise ReleaseValidationError(f"Missing required model card: {readme_path}")

    violations = _audit_readme_frontmatter_clean_room(readme_path, require_all_keys=True)
    if violations:
        raise ReleaseSecurityError(
            "Model card failed Clean-Room frontmatter validation: " + "; ".join(violations),
            violations=violations,
        )


def _validate_required_license_file(license_path: Path) -> None:
    if _is_symlink_or_junction(license_path):
        raise ReleaseSecurityError(
            f"LICENSE must not be a symlink or junction: {license_path}",
            violations=(f"[SYMLINK_LICENSE] {license_path}",),
        )
    if not license_path.exists() or not stat.S_ISREG(license_path.lstat().st_mode):
        raise ReleaseValidationError(f"Missing required LICENSE file: {license_path}")
    try:
        text = license_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ReleaseValidationError(f"Failed to read LICENSE ({license_path}): {exc}") from exc
    if not text.strip():
        raise ReleaseValidationError(f"LICENSE file is empty: {license_path}")


def _validate_required_release_manifest(manifest_path: Path, expected_repo_id: str) -> None:
    if _is_symlink_or_junction(manifest_path):
        raise ReleaseSecurityError(
            f"release_manifest.json must not be a symlink or junction: {manifest_path}",
            violations=(f"[SYMLINK_MANIFEST] {manifest_path}",),
        )
    if not manifest_path.exists() or not stat.S_ISREG(manifest_path.lstat().st_mode):
        raise ReleaseValidationError(f"Missing required release_manifest.json: {manifest_path}")

    violations = _audit_release_manifest_clean_room(manifest_path)
    if violations:
        raise ReleaseSecurityError(
            "release_manifest.json failed Clean-Room validation: " + "; ".join(violations),
            violations=violations,
        )

    try:
        raw_text = manifest_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ReleaseValidationError(
            f"Failed to read release_manifest.json ({manifest_path}): {exc}"
        ) from exc
    parsed = _loads_strict_json(raw_text, "release_manifest.json")
    manifest_repo_id = parsed.get("repo_id") if isinstance(parsed, dict) else None
    if manifest_repo_id != expected_repo_id:
        raise ReleaseValidationError(
            f"release_manifest.json repo_id {manifest_repo_id!r} does not match "
            f"upload target repo_id {expected_repo_id!r}."
        )


def _verify_sha256sums(release_dir: Path) -> dict[str, str]:
    sums_path = release_dir / "SHA256SUMS.txt"
    if _is_symlink_or_junction(sums_path):
        raise ReleaseSecurityError(
            f"SHA256SUMS.txt must not be a symlink or junction: {sums_path}",
            violations=(f"[SYMLINK_SHA256SUMS] {sums_path}",),
        )
    if not sums_path.exists() or not stat.S_ISREG(sums_path.lstat().st_mode):
        raise ReleaseValidationError(f"Missing required checksum manifest: {sums_path}")

    try:
        raw_text = sums_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ReleaseValidationError(
            f"Failed to read checksum manifest {sums_path}: {exc}"
        ) from exc

    resolved_root = release_dir.resolve()
    verified: dict[str, str] = {}
    lines = raw_text.splitlines()
    if not lines:
        raise ReleaseValidationError(f"Checksum manifest {sums_path} is empty.")

    for line_no, line in enumerate(lines, start=1):
        match = _SHA256_LINE_RE.fullmatch(line)
        if not match:
            raise ReleaseValidationError(
                f"Malformed SHA256SUMS.txt entry at line {line_no}: {line!r}"
            )
        expected_digest, rel_posix = match.group(1), match.group(2)
        if (
            "\\" in rel_posix
            or rel_posix.startswith("/")
            or rel_posix.endswith("/")
            or Path(rel_posix).is_absolute()
            or any(part in ("", ".", "..") for part in rel_posix.split("/"))
        ):
            raise ReleaseSecurityError(
                f"Unsafe path in SHA256SUMS.txt line {line_no}: {rel_posix!r}",
                violations=(f"[SHA256_PATH_TRAVERSAL] {rel_posix}",),
            )
        if rel_posix in verified:
            raise ReleaseValidationError(
                f"Duplicate entry in SHA256SUMS.txt at line {line_no}: {rel_posix!r}"
            )

        # Reject symlinks/junctions on any path segment from resolved_root to target.
        walk_path = resolved_root
        for part in rel_posix.split("/"):
            walk_path = walk_path / part
            if _is_symlink_or_junction(walk_path):
                raise ReleaseSecurityError(
                    f"SHA256SUMS.txt references symlink/junction path: {rel_posix}",
                    violations=(f"[SHA256_SYMLINK] {rel_posix}",),
                )

        target_path = walk_path
        resolved_target = target_path.resolve(strict=False)
        if not _is_within(resolved_target, resolved_root) or not target_path.exists():
            raise ReleaseValidationError(
                f"SHA256SUMS.txt references missing or escaping file: {rel_posix}"
            )
        if not stat.S_ISREG(target_path.lstat().st_mode):
            raise ReleaseValidationError(f"SHA256SUMS.txt entry is not a regular file: {rel_posix}")

        actual_digest = _sha256_file(target_path)
        if actual_digest != expected_digest:
            raise ReleaseValidationError(
                f"SHA-256 mismatch for {rel_posix}: expected {expected_digest}, got {actual_digest}"
            )
        verified[rel_posix] = expected_digest

    actual_files = {
        rel for rel, _ in _collect_release_files(resolved_root) if rel != "SHA256SUMS.txt"
    }
    unlisted = sorted(actual_files - set(verified))
    if unlisted:
        raise ReleaseValidationError(
            f"Unlisted files in release_dir not covered by SHA256SUMS.txt: {', '.join(unlisted)}"
        )
    return verified


def upload_release_to_hf(
    release_dir: Path,
    repo_id: str,
    *,
    private: bool = False,
    commit_message: str | None = None,
    dry_run: bool = True,
) -> dict[str, Any]:
    """Upload a verified Clean-Room release directory to Hugging Face Hub.

    Always runs ``audit_release_directory_for_leaks(release_dir)``, verifies
    ``README.md`` frontmatter, ``LICENSE``, ``release_manifest.json`` (including
    ``repo_id`` match and Clean-Room policy), and ``SHA256SUMS.txt`` BEFORE
    touching the network.
    """
    _validate_repo_id(repo_id)
    if not isinstance(private, bool):
        raise ReleaseValidationError(f"private must be a bool, got {type(private).__name__}.")
    if not isinstance(dry_run, bool):
        raise ReleaseValidationError(f"dry_run must be a bool, got {type(dry_run).__name__}.")
    if commit_message is not None:
        effective_commit_message = _validate_clean_string(commit_message, "commit_message")
    else:
        effective_commit_message = f"Release {repo_id} via Quraq clean-room packager"

    root = Path(release_dir)
    if _is_symlink_or_junction(root):
        raise ReleaseSecurityError(
            f"release_dir must not be a symlink or junction: {release_dir}",
            violations=(f"[SYMLINK_ROOT] {release_dir}",),
        )
    if not root.exists() or not root.is_dir():
        raise ReleaseValidationError(
            f"release_dir does not exist or is not a directory: {release_dir}"
        )

    # Mandatory fail-closed leak & Clean-Room audit BEFORE any integrity check or network call.
    violations = audit_release_directory_for_leaks(root)
    if violations:
        raise ReleaseSecurityError(
            f"Upload blocked: release leak audit failed with {len(violations)} violation(s): "
            + "; ".join(violations),
            violations=violations,
        )

    resolved_dir = root.resolve()
    _validate_readme_frontmatter(resolved_dir / "README.md")
    _validate_required_license_file(resolved_dir / "LICENSE")
    _validate_required_release_manifest(resolved_dir / "release_manifest.json", repo_id)
    verified_checksums = _verify_sha256sums(resolved_dir)

    all_files = _collect_release_files(resolved_dir)
    rel_files = [rel for rel, _ in all_files]
    total_bytes = sum(path.lstat().st_size for _, path in all_files)

    plan: dict[str, Any] = {
        "repo_id": repo_id,
        "release_dir": str(resolved_dir),
        "private": private,
        "commit_message": effective_commit_message,
        "dry_run": dry_run,
        "uploaded": False,
        "leak_audit_passed": True,
        "sha256_verified": True,
        "verified_files": len(verified_checksums),
        "num_files": len(all_files),
        "total_bytes": total_bytes,
        "files": rel_files,
    }

    if dry_run:
        return plan

    try:
        hf_hub = importlib.import_module("huggingface_hub")
    except ImportError as exc:
        raise RuntimeError(
            "Uploading releases to Hugging Face Hub requires 'huggingface_hub'. "
            "Install it with: pip install huggingface_hub"
        ) from exc

    api = hf_hub.HfApi()
    api.create_repo(
        repo_id=repo_id,
        repo_type="model",
        private=private,
        exist_ok=True,
    )
    commit_info = api.upload_folder(
        folder_path=str(resolved_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message=effective_commit_message,
    )

    plan["uploaded"] = True
    commit_url = getattr(commit_info, "commit_url", None)
    if commit_url is not None:
        plan["commit_url"] = str(commit_url)
    elif isinstance(commit_info, str):
        plan["commit_url"] = commit_info
    return plan


__all__ = [
    "ArchitectureTrack",
    "HFReleaseSpec",
    "LicenseSPDX",
    "ReleaseSecurityError",
    "ReleaseValidationError",
    "audit_release_directory_for_leaks",
    "package_hf_release",
    "render_hf_model_card",
    "upload_release_to_hf",
]
