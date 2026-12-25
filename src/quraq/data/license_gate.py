"""Clean-Room Data & Model License Gate for Quraq (fail-closed registry & mix validator)."""

from __future__ import annotations

import math
import re
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

import yaml

from quraq.data.manifest import ManifestValidationError, validate_safe_audio_path

WEIGHT_SUM_TOLERANCE: float = 1e-4
MAX_SYNTHETIC_TTS_SHARE: float = 0.20

_URL_PREFIXES: tuple[str, ...] = (
    "https://huggingface.co/datasets/",
    "http://huggingface.co/datasets/",
    "https://www.huggingface.co/datasets/",
    "http://www.huggingface.co/datasets/",
    "huggingface.co/datasets/",
    "www.huggingface.co/datasets/",
    "hf://datasets/",
    "https://huggingface.co/",
    "http://huggingface.co/",
    "https://www.huggingface.co/",
    "http://www.huggingface.co/",
    "huggingface.co/",
    "www.huggingface.co/",
    "hf://",
)

_NC_SPDX_RE = re.compile(r"(?:^|[^a-z])(?:nc|non[\s_-]?commercial)(?:$|[^a-z])")
_SA_SPDX_RE = re.compile(r"(?:^|[^a-z])(?:sa|share[\s_-]?alike)(?:$|[^a-z])")
_GPL_SPDX_RE = re.compile(r"(?:^|[^a-z])(?:a?gpl|copyleft)(?:$|[^a-z])")
_SEP_COLLAPSE_RE = re.compile(r"[-_.\s]+")


class LicenseTier(StrEnum):
    """Commercial viability classification for datasets and base model weights."""

    GREEN = "green"
    YELLOW = "yellow"
    RED = "red"


class PolicyMode(StrEnum):
    """Data governance policy mode enforced by the license gate."""

    COMMERCIAL_CLEAN = "commercial_clean"
    COMMERCIAL_CLOSED = "commercial_closed"
    OPEN_SA = "open_sa"
    RD_ONLY = "rd_only"


@dataclass(frozen=True, slots=True)
class DatasetLicenseInfo:
    """Verified license and compliance metadata for a speech dataset."""

    dataset_id: str
    tier: LicenseTier
    license_spdx: str
    commercial_allowed: bool
    aliases: tuple[str, ...] = ()
    is_synthetic: bool = False
    is_eval_only: bool = False
    is_share_alike: bool = False
    is_non_commercial: bool = False
    requires_legal_signoff: bool = False
    requires_shard_filter: str | None = None
    legal_blockers: tuple[str, ...] = ()
    notes: str = ""


@dataclass(frozen=True, slots=True)
class ModelLicenseInfo:
    """Verified license and vendor-screening metadata for base/TTS/teacher models."""

    model_id: str
    tier: LicenseTier
    license_spdx: str
    commercial_allowed: bool
    vendor: str
    aliases: tuple[str, ...] = ()
    is_share_alike: bool = False
    is_non_commercial: bool = False
    sanctions_screening_risk: bool = False
    requires_legal_signoff: bool = False
    is_gpl_offline_only: bool = False
    notes: str = ""


@dataclass(frozen=True, slots=True)
class LicenseViolation:
    """Single policy error or warning produced by the license gate."""

    severity: Literal["error", "warning"]
    code: str
    subject: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {
            "severity": self.severity,
            "code": self.code,
            "subject": self.subject,
            "message": self.message,
        }


@dataclass(frozen=True, slots=True)
class LicenseAuditReport:
    """Structured result of auditing a dataset mix or base model selection."""

    passed: bool
    policy_mode: PolicyMode
    violations: tuple[LicenseViolation, ...]
    warnings: tuple[LicenseViolation, ...]
    total_weight: float
    synthetic_weight: float
    checked_datasets: tuple[str, ...]
    checked_models: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "policy_mode": self.policy_mode.value,
            "violations": [v.to_dict() for v in self.violations],
            "warnings": [w.to_dict() for w in self.warnings],
            "total_weight": self.total_weight,
            "synthetic_weight": self.synthetic_weight,
            "checked_datasets": list(self.checked_datasets),
            "checked_models": list(self.checked_models),
        }


# ---------------------------------------------------------------------------
# Verified Clean-Room Dataset License Registry
# ---------------------------------------------------------------------------

DATASET_REGISTRY: dict[str, DatasetLicenseInfo] = {
    # --- GREEN: Commercial Clean ---
    "issai/Kazakh_Speech_Corpus_2": DatasetLicenseInfo(
        dataset_id="issai/Kazakh_Speech_Corpus_2",
        tier=LicenseTier.GREEN,
        license_spdx="MIT / CC-BY-4.0",
        commercial_allowed=True,
        aliases=("KSC2", "openslr/SLR102", "KSC"),
        notes=(
            "Primary commercial KK foundation (~1,200 h). Encompasses KSC and KazakhTTS2; "
            "do not duplicate with KSC2 derivatives."
        ),
    ),
    "govnejri/kazakh_speech_mfa_punctuation": DatasetLicenseInfo(
        dataset_id="govnejri/kazakh_speech_mfa_punctuation",
        tier=LicenseTier.GREEN,
        license_spdx="MIT",
        commercial_allowed=True,
        aliases=("MFA-Punctuation", "kazakh_speech_mfa_punctuation"),
        notes=(
            "KSC2 derivative with punctuation and MFA word timestamps. Single 'train' split "
            "has 408,010 rows (README's 595,690 is outdated); verify KSC2 test hash exclusion."
        ),
    ),
    "issai/KazakhTTS2": DatasetLicenseInfo(
        dataset_id="issai/KazakhTTS2",
        tier=LicenseTier.GREEN,
        license_spdx="CC-BY-4.0",
        commercial_allowed=True,
        aliases=("KazakhTTS2",),
        notes=(
            "271 h studio KK TTS corpus (verified CC-BY-4.0 at ISSAI portal). Primary clean "
            "base for KK TTS fine-tuning; already included in KSC2 for ASR."
        ),
    ),
    "espnet/yodas-granary": DatasetLicenseInfo(
        dataset_id="espnet/yodas-granary",
        tier=LicenseTier.GREEN,
        license_spdx="CC-BY-3.0",
        commercial_allowed=True,
        aliases=("Granary-RU", "yodas-granary"),
        notes=(
            "Cleaned YODAS2 subset (CC-BY-3.0 audio / CC-BY-4.0 manifests). Must deduplicate "
            "by original_audio_id if mixed with raw espnet/yodas2."
        ),
    ),
    "espnet/yodas2": DatasetLicenseInfo(
        dataset_id="espnet/yodas2",
        tier=LicenseTier.GREEN,
        license_spdx="CC-BY-3.0",
        commercial_allowed=True,
        aliases=("YODAS2-RU", "yodas2"),
        notes=(
            "Raw YODAS2 corpus. Requires original_audio_id deduplication when combined with "
            "espnet/yodas-granary or nvidia/Granary."
        ),
    ),
    "nvidia/Granary": DatasetLicenseInfo(
        dataset_id="nvidia/Granary",
        tier=LicenseTier.GREEN,
        license_spdx="CC-BY-4.0",
        commercial_allowed=True,
        aliases=("Granary", "Granary-EN"),
        notes="CC-BY-4.0 manifests over CC-BY/CC0 audio. Deduplicate with yodas2 if mixed.",
    ),
    "Vikhrmodels/ToneBooks": DatasetLicenseInfo(
        dataset_id="Vikhrmodels/ToneBooks",
        tier=LicenseTier.GREEN,
        license_spdx="Apache-2.0",
        commercial_allowed=True,
        aliases=("ToneBooks",),
        notes="~188 h expressive Russian audiobooks with punctuation; suitable for ASR & TTS.",
    ),
    "SLR96/RuLS": DatasetLicenseInfo(
        dataset_id="SLR96/RuLS",
        tier=LicenseTier.GREEN,
        license_spdx="CC0-1.0",
        commercial_allowed=True,
        aliases=("RuLS", "openslr/SLR96", "bond005/rulibrispeech", "rulibrispeech"),
        notes="~98 h Russian LibriSpeech (Public Domain / CC0).",
    ),
    "openslr/librispeech_asr": DatasetLicenseInfo(
        dataset_id="openslr/librispeech_asr",
        tier=LicenseTier.GREEN,
        license_spdx="CC-BY-4.0",
        commercial_allowed=True,
        aliases=("LibriSpeech", "librispeech"),
        notes="~960 h English audiobooks (16 kHz).",
    ),
    "openslr/libritts_r": DatasetLicenseInfo(
        dataset_id="openslr/libritts_r",
        tier=LicenseTier.GREEN,
        license_spdx="CC-BY-4.0",
        commercial_allowed=True,
        aliases=("LibriTTS-R", "libritts_r"),
        notes="Restored English multi-speaker studio TTS corpus (CC-BY-4.0).",
    ),
    "edinburghcstr/ami": DatasetLicenseInfo(
        dataset_id="edinburghcstr/ami",
        tier=LicenseTier.GREEN,
        license_spdx="CC-BY-4.0",
        commercial_allowed=True,
        aliases=("AMI", "ami"),
        notes="~100 h meeting speech with diverse non-native English accents.",
    ),
    "facebook/voxpopuli": DatasetLicenseInfo(
        dataset_id="facebook/voxpopuli",
        tier=LicenseTier.GREEN,
        license_spdx="CC0-1.0",
        commercial_allowed=True,
        aliases=("VoxPopuli", "voxpopuli"),
        notes="~543 h transcribed European Parliament EN speech (non-native accents).",
    ),
    "LibriHeavy": DatasetLicenseInfo(
        dataset_id="LibriHeavy",
        tier=LicenseTier.GREEN,
        license_spdx="CC-BY-4.0",
        commercial_allowed=True,
        aliases=("pkufool/libriheavy", "libriheavy"),
        notes="50,000 h EN audiobooks with punctuation, casing, and context.",
    ),
    "MLCommons/peoples_speech": DatasetLicenseInfo(
        dataset_id="MLCommons/peoples_speech",
        tier=LicenseTier.GREEN,
        license_spdx="CC-BY-4.0",
        commercial_allowed=True,
        aliases=("peoples_speech", "People's Speech"),
        requires_shard_filter="cc_by_only",
        notes=(
            "Contains both CC-BY and CC-BY-SA shards. Must filter strictly to CC-BY shards "
            "(shard_filter='cc_by_only', cc_by_only=True, or subset='clean_cc_by')."
        ),
    ),
    "Mozilla Common Voice": DatasetLicenseInfo(
        dataset_id="Mozilla Common Voice",
        tier=LicenseTier.GREEN,
        license_spdx="CC0-1.0",
        commercial_allowed=True,
        aliases=(
            "mozilla-foundation/common_voice",
            "mozilla-foundation/common_voice_kk",
            "mozilla-foundation/common_voice_ru",
            "mozilla-foundation/common_voice_en",
            "Common Voice",
            "common_voice_kk",
            "common_voice_ru",
            "common_voice_en",
        ),
        notes="Public Domain (CC0-1.0) crowdsourced speech.",
    ),
    "FLEURS": DatasetLicenseInfo(
        dataset_id="FLEURS",
        tier=LicenseTier.GREEN,
        license_spdx="CC-BY-4.0",
        commercial_allowed=True,
        aliases=("google/fleurs", "fleurs"),
        is_eval_only=True,
        notes="Multilingual parallel evaluation benchmark (kk_kz, ru_ru, en_us). Eval only.",
    ),
    "Tim2190/kazakh-codeswitch-asr": DatasetLicenseInfo(
        dataset_id="Tim2190/kazakh-codeswitch-asr",
        tier=LicenseTier.GREEN,
        license_spdx="CC-BY-4.0 / MIT",
        commercial_allowed=True,
        aliases=("kazakh-codeswitch-asr",),
        is_eval_only=True,
        notes="31-clip spontaneous KK-RU CS diagnostic eval set (CC-BY audio + MIT annotations).",
    ),
    "issai/PersonaMix": DatasetLicenseInfo(
        dataset_id="issai/PersonaMix",
        tier=LicenseTier.GREEN,
        license_spdx="CC-BY-4.0",
        commercial_allowed=True,
        aliases=("PersonaMix",),
        notes="9,978 overlapping KK-EN target-speaker speech mixes.",
    ),
    "bond005/sova_rudevices": DatasetLicenseInfo(
        dataset_id="bond005/sova_rudevices",
        tier=LicenseTier.GREEN,
        license_spdx="CC-BY-4.0",
        commercial_allowed=True,
        aliases=("sova_rudevices",),
        notes=(
            "Commercial-clean noisy-device Russian speech corpus (CC-BY-4.0, unpunctuated, "
            "16 kHz). Columns: audio, transcription; splits: train, validation, test."
        ),
    ),
    "farabi-lab/kazakh-stt": DatasetLicenseInfo(
        dataset_id="farabi-lab/kazakh-stt",
        tier=LicenseTier.GREEN,
        license_spdx="AFL-3.0",
        commercial_allowed=True,
        aliases=("kazakh-stt",),
        notes=(
            "554 h mobile-phone Kazakh speech corpus (98.8 h used for Quraq 1.0), AFL-3.0 on "
            "Hugging Face (gated=auto); the same corpus is CC BY-SA 3.0 on OpenSLR (SLR140)."
        ),
    ),
    "fsicoli/common_voice_17_0": DatasetLicenseInfo(
        dataset_id="fsicoli/common_voice_17_0",
        tier=LicenseTier.GREEN,
        license_spdx="CC0-1.0",
        commercial_allowed=True,
        aliases=("common_voice_17_0",),
        notes="Public Domain (CC0-1.0) Common Voice 17.0 mirror.",
    ),
    "quraq/long_form_stitch_tier2": DatasetLicenseInfo(
        dataset_id="quraq/long_form_stitch_tier2",
        tier=LicenseTier.GREEN,
        license_spdx="MIT AND CC-BY-3.0",
        commercial_allowed=True,
        is_synthetic=True,
        notes=(
            "Long-form 12-26s same-speaker/same-video stitches derived exclusively from "
            "Clean-Room GREEN parent corpora (govnejri/kazakh_speech_mfa_punctuation [MIT], "
            "espnet/yodas-granary [CC-BY-3.0]); inherits upstream MIT and CC-BY-3.0 "
            "attribution obligations and is counted conservatively under "
            "max_synthetic_share <= 0.20."
        ),
    ),
    "quraq/mfa_splice_cs_tier1": DatasetLicenseInfo(
        dataset_id="quraq/mfa_splice_cs_tier1",
        tier=LicenseTier.GREEN,
        license_spdx="MIT AND Apache-2.0 AND CC-BY-3.0",
        commercial_allowed=True,
        is_synthetic=True,
        notes=(
            "Bidirectional clause-boundary code-switching splices and 1:1 monolingual controls "
            "derived exclusively from Clean-Room GREEN parent corpora "
            "(govnejri/kazakh_speech_mfa_punctuation [MIT], Vikhrmodels/ToneBooks [Apache-2.0], "
            "espnet/yodas-granary [CC-BY-3.0]); inherits upstream MIT, Apache-2.0, and "
            "CC-BY-3.0 attribution obligations."
        ),
    ),
    "quraq/synth_tts_cs_tier1": DatasetLicenseInfo(
        dataset_id="quraq/synth_tts_cs_tier1",
        tier=LicenseTier.GREEN,
        license_spdx="Apache-2.0 AND MIT",
        commercial_allowed=True,
        is_synthetic=True,
        notes=(
            "Dual-text intra-word hybrid code-switching utterances synthesized locally with "
            "Apache-2.0 Qwen/Qwen3-TTS-12Hz-1.7B-Base using Clean-Room speaker references from "
            "govnejri/kazakh_speech_mfa_punctuation (MIT), filtered by roundtrip SA-CER; "
            "inherits Apache-2.0 and MIT attribution obligations."
        ),
    ),
    # --- YELLOW: Legal Review / ShareAlike / Gated / Metadata Conflict ---
    "openslr/SLR140": DatasetLicenseInfo(
        dataset_id="openslr/SLR140",
        tier=LicenseTier.YELLOW,
        license_spdx="CC-BY-SA-3.0-US",
        commercial_allowed=False,
        aliases=("SLR140", "KSD", "openslr.org/140"),
        is_share_alike=True,
        requires_legal_signoff=True,
        legal_blockers=("share_alike_copyleft_cc_by_sa_3_0_us",),
        notes=(
            "554 h regional/mobile KK speech (KSD; 98.8 h used for Quraq 1.0). Blocked in "
            "commercial_closed/commercial_clean; allowed only in open_sa with explicit "
            "allow_share_alike=True."
        ),
    ),
    "SberDevices/Golos": DatasetLicenseInfo(
        dataset_id="SberDevices/Golos",
        tier=LicenseTier.YELLOW,
        license_spdx="Golos-Public-License",
        commercial_allowed=False,
        aliases=("Golos",),
        requires_legal_signoff=True,
        legal_blockers=("custom_golos_public_license_legal_review_required",),
        notes="Custom Golos Public License (not CC-BY). Requires legal review before training.",
    ),
    "TilQazyna/Til-Audio": DatasetLicenseInfo(
        dataset_id="TilQazyna/Til-Audio",
        tier=LicenseTier.YELLOW,
        license_spdx="CC-BY-4.0",
        commercial_allowed=False,
        aliases=("Til-Audio",),
        requires_legal_signoff=True,
        legal_blockers=("gated_manual_access_and_dedup_verification_required",),
        notes="Gated manual CC-BY-4.0 KK dataset; requires approval and KSC2 overlap audit.",
    ),
    "InflexionLab/ISSAI-KSC2-Structured": DatasetLicenseInfo(
        dataset_id="InflexionLab/ISSAI-KSC2-Structured",
        tier=LicenseTier.YELLOW,
        license_spdx="Apache-2.0 / CC-BY-4.0 (conflict)",
        commercial_allowed=False,
        aliases=("ISSAI-KSC2-Structured",),
        requires_legal_signoff=True,
        legal_blockers=("license_metadata_conflict_and_gemma_tos",),
        notes="License conflict between HF metadata (Apache-2.0), README (CC-BY-4.0), and KSC2.",
    ),
    "issai/KazMix-3": DatasetLicenseInfo(
        dataset_id="issai/KazMix-3",
        tier=LicenseTier.YELLOW,
        license_spdx="CC-BY-4.0 / upstream CC-BY-SA-3.0-US",
        commercial_allowed=False,
        aliases=("KazMix-3",),
        is_share_alike=True,
        requires_legal_signoff=True,
        legal_blockers=("upstream_ksd_share_alike_inheritance",),
        notes="Derived from KSD (SLR140, CC-BY-SA-3.0-US); ShareAlike inheritance risk.",
    ),
    # --- RED: Blocked in Commercial Training ---
    "InflexionLab/Aralas": DatasetLicenseInfo(
        dataset_id="InflexionLab/Aralas",
        tier=LicenseTier.RED,
        license_spdx="CC-BY-NC-4.0",
        commercial_allowed=False,
        aliases=("Aralas",),
        is_non_commercial=True,
        legal_blockers=(
            "non_commercial_cc_by_nc_4_0",
            "third_party_asr_generated_transcripts",
        ),
        notes=(
            "Non-commercial license; transcripts are generated by a third-party ASR service. "
            "Allowed only in policy_mode='rd_only' with allow_rd_only_aralas=True."
        ),
    ),
    "baisalovar/Tynda-Synth-kk-ru": DatasetLicenseInfo(
        dataset_id="baisalovar/Tynda-Synth-kk-ru",
        tier=LicenseTier.RED,
        license_spdx="CC-BY-NC-4.0",
        commercial_allowed=False,
        aliases=("Tynda-Synth-kk-ru",),
        is_synthetic=True,
        is_non_commercial=True,
        legal_blockers=("non_commercial_cc_by_nc_4_0", "boson_higgs_audio_community_license"),
        notes="Strictly non-commercial synthetic KK-RU corpus.",
    ),
    "gtroiani/MultCorSKL": DatasetLicenseInfo(
        dataset_id="gtroiani/MultCorSKL",
        tier=LicenseTier.RED,
        license_spdx="CC-BY-NC-SA-4.0",
        commercial_allowed=False,
        aliases=("MultCorSKL",),
        is_share_alike=True,
        is_non_commercial=True,
        legal_blockers=("non_commercial_share_alike_cc_by_nc_sa_4_0",),
        notes="Strictly non-commercial spoken corpus.",
    ),
    "OpenSTT": DatasetLicenseInfo(
        dataset_id="OpenSTT",
        tier=LicenseTier.RED,
        license_spdx="CC-BY-NC",
        commercial_allowed=False,
        aliases=("snakers4/open_stt", "open_stt"),
        is_non_commercial=True,
        legal_blockers=("non_commercial_cc_by_nc",),
        notes="Non-commercial Russian STT corpus.",
    ),
    "speechcolab/gigaspeech": DatasetLicenseInfo(
        dataset_id="speechcolab/gigaspeech",
        tier=LicenseTier.RED,
        license_spdx="Non-Commercial-Terms-of-Access",
        commercial_allowed=False,
        aliases=("GigaSpeech", "gigaspeech"),
        is_non_commercial=True,
        legal_blockers=("gigaspeech_non_commercial_terms_of_access",),
        notes="HF Apache-2.0 tag covers loader code only; Terms of Access prohibit commercial use.",
    ),
    "amphion/Emilia-Dataset": DatasetLicenseInfo(
        dataset_id="amphion/Emilia-Dataset",
        tier=LicenseTier.RED,
        license_spdx="CC-BY-NC-4.0",
        commercial_allowed=False,
        aliases=("Emilia-Dataset", "Emilia"),
        is_non_commercial=True,
        legal_blockers=("non_commercial_cc_by_nc_4_0", "unverified_in_the_wild_audio_rights"),
        notes="Base Emilia is CC-BY-NC-4.0; use Granary/YODAS instead.",
    ),
    "NCSpeech/YO-CPT-kk": DatasetLicenseInfo(
        dataset_id="NCSpeech/YO-CPT-kk",
        tier=LicenseTier.RED,
        license_spdx="Custom-yo-cpt-kk (YouTube + NC components)",
        commercial_allowed=False,
        aliases=("YO-CPT-kk",),
        is_non_commercial=True,
        legal_blockers=(
            "youtube_audio_copyright_not_transferred",
            "nc_pipeline_components_lvface_voxblink2",
        ),
        notes="YouTube audio without rights transfer plus NC-derived speaker/text metadata.",
    ),
    "SWivid/F5-TTS": DatasetLicenseInfo(
        dataset_id="SWivid/F5-TTS",
        tier=LicenseTier.RED,
        license_spdx="CC-BY-NC-4.0",
        commercial_allowed=False,
        aliases=("F5-TTS",),
        is_synthetic=True,
        is_non_commercial=True,
        legal_blockers=("non_commercial_weights_trained_on_emilia",),
        notes="Code is MIT, but pretrained weights are CC-BY-NC-4.0 (trained on Emilia).",
    ),
    "facebook/mms-tts-kaz": DatasetLicenseInfo(
        dataset_id="facebook/mms-tts-kaz",
        tier=LicenseTier.RED,
        license_spdx="CC-BY-NC-4.0",
        commercial_allowed=False,
        aliases=("mms-tts-kaz",),
        is_synthetic=True,
        is_non_commercial=True,
        legal_blockers=("non_commercial_cc_by_nc_4_0",),
        notes="Non-commercial TTS weights.",
    ),
    "Joarnixon/open-stt-calls": DatasetLicenseInfo(
        dataset_id="Joarnixon/open-stt-calls",
        tier=LicenseTier.RED,
        license_spdx="UNKNOWN",
        commercial_allowed=False,
        aliases=("open-stt-calls", "open_stt_calls"),
        is_eval_only=True,
        legal_blockers=(
            "unlicensed_unknown_upstream_rights",
            "open_stt_calls_eval_only_rd_segregated",
        ),
        notes=(
            "Unlicensed Russian phone-call corpus (12,950 clips, 16 kHz). Strictly blocked "
            "from commercial training; permitted ONLY for segregated rd_only/ call evaluation."
        ),
    ),
}

# ---------------------------------------------------------------------------
# Verified Base / TTS / Teacher Model Weights Registry
# ---------------------------------------------------------------------------

MODEL_LICENSE_REGISTRY: dict[str, ModelLicenseInfo] = {
    "nvidia/parakeet-tdt-0.6b-v3": ModelLicenseInfo(
        model_id="nvidia/parakeet-tdt-0.6b-v3",
        tier=LicenseTier.GREEN,
        license_spdx="CC-BY-4.0",
        commercial_allowed=True,
        vendor="NVIDIA",
        aliases=("parakeet-tdt-0.6b-v3",),
        notes="Non-sanctioned FastConformer-TDT 0.6B base (requires KK vocabulary expansion).",
    ),
    "nvidia/canary-1b-v2": ModelLicenseInfo(
        model_id="nvidia/canary-1b-v2",
        tier=LicenseTier.GREEN,
        license_spdx="CC-BY-4.0",
        commercial_allowed=True,
        vendor="NVIDIA",
        aliases=("canary-1b-v2",),
        notes="Permissive RU/EN AED teacher/base.",
    ),
    "openai/whisper-large-v3": ModelLicenseInfo(
        model_id="openai/whisper-large-v3",
        tier=LicenseTier.GREEN,
        license_spdx="MIT",
        commercial_allowed=True,
        vendor="OpenAI",
        aliases=("whisper-large-v3", "openai/whisper-large-v3-turbo"),
        notes="Permissive MIT baseline/teacher.",
    ),
    "Qwen/Qwen3-ASR-1.7B": ModelLicenseInfo(
        model_id="Qwen/Qwen3-ASR-1.7B",
        tier=LicenseTier.GREEN,
        license_spdx="Apache-2.0",
        commercial_allowed=True,
        vendor="Alibaba Qwen",
        aliases=("Qwen3-ASR-1.7B",),
        notes="Apache-2.0 Speech-LLM base.",
    ),
    "Qwen/Qwen3-TTS-12Hz-1.7B-Base": ModelLicenseInfo(
        model_id="Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        tier=LicenseTier.GREEN,
        license_spdx="Apache-2.0",
        commercial_allowed=True,
        vendor="Alibaba Qwen",
        aliases=("Qwen3-TTS",),
        notes="Commercial clean TTS base; fine-tune on KazakhTTS2 + 30-50% RU/EN replay.",
    ),
    "FunAudioLLM/CosyVoice2-0.5B": ModelLicenseInfo(
        model_id="FunAudioLLM/CosyVoice2-0.5B",
        tier=LicenseTier.GREEN,
        license_spdx="Apache-2.0",
        commercial_allowed=True,
        vendor="FunAudioLLM",
        aliases=("CosyVoice2",),
        notes="Commercial clean cross-lingual TTS base.",
    ),
    "ResembleAI/chatterbox": ModelLicenseInfo(
        model_id="ResembleAI/chatterbox",
        tier=LicenseTier.GREEN,
        license_spdx="MIT",
        commercial_allowed=True,
        vendor="ResembleAI",
        aliases=("chatterbox",),
        notes="MIT TTS base (no native KK zero-shot; fine-tune or restrict to RU/EN).",
    ),
    "issai/Qwen3.5-4B-Kazakh-OptimizedTokenizer": ModelLicenseInfo(
        model_id="issai/Qwen3.5-4B-Kazakh-OptimizedTokenizer",
        tier=LicenseTier.GREEN,
        license_spdx="Apache-2.0",
        commercial_allowed=True,
        vendor="ISSAI",
        notes="Apache-2.0 LLM with Kazakh-optimized tokenizer (1.76 tok/word fertility).",
    ),
    "mistralai/Voxtral-Mini-4B-Realtime": ModelLicenseInfo(
        model_id="mistralai/Voxtral-Mini-4B-Realtime",
        tier=LicenseTier.GREEN,
        license_spdx="Apache-2.0",
        commercial_allowed=True,
        vendor="Mistral AI",
        aliases=("Voxtral-Mini-4B-RT", "mistralai/Voxtral-Mini-4B-Realtime-2602"),
        notes="Apache-2.0 streaming Speech-LLM.",
    ),
    "ai-sage/GigaAM-Multilingual-v2": ModelLicenseInfo(
        model_id="ai-sage/GigaAM-Multilingual-v2",
        tier=LicenseTier.YELLOW,
        license_spdx="MIT",
        commercial_allowed=True,
        vendor="Sber / SaluteDevices",
        aliases=("GigaAM-Multilingual-v2", "GigaAM-v2"),
        sanctions_screening_risk=True,
        notes=(
            "MIT license, but originated from Sber/SaluteDevices. Blocked when "
            "require_non_sanctioned=True due to OFAC/EU/UK vendor-screening risk."
        ),
    ),
    "k5": ModelLicenseInfo(
        model_id="k5",
        tier=LicenseTier.YELLOW,
        license_spdx="CC-BY-SA-4.0",
        commercial_allowed=False,
        vendor="Community",
        aliases=("k5-kazakh-russian-stt",),
        is_share_alike=True,
        requires_legal_signoff=True,
        notes="CC-BY-SA-4.0 copyleft weights; blocked in commercial_closed/commercial_clean.",
    ),
    "Nemotron-3.5-Transcribe": ModelLicenseInfo(
        model_id="Nemotron-3.5-Transcribe",
        tier=LicenseTier.YELLOW,
        license_spdx="OpenMDW-1.1",
        commercial_allowed=True,
        vendor="NVIDIA",
        aliases=("nvidia/Nemotron-3.5-Transcribe", "nvidia/Nemotron-3.5-30B-A4B"),
        requires_legal_signoff=True,
        notes="OpenMDW-1.1 requires legal sign-off on broad patent+copyright termination clause.",
    ),
    "ai4kazakh/qwen3-asr": ModelLicenseInfo(
        model_id="ai4kazakh/qwen3-asr",
        tier=LicenseTier.RED,
        license_spdx="CC-BY-NC-4.0",
        commercial_allowed=False,
        vendor="ai4kazakh",
        aliases=("ai4kazakh/qwen3-asr-0.6b-kazakh",),
        is_non_commercial=True,
        notes="Non-commercial CC-BY-NC-4.0 weights.",
    ),
    "CrisperWhisper": ModelLicenseInfo(
        model_id="CrisperWhisper",
        tier=LicenseTier.RED,
        license_spdx="CC-BY-NC-4.0",
        commercial_allowed=False,
        vendor="nyrahealth",
        aliases=("nyrahealth/CrisperWhisper",),
        is_non_commercial=True,
        notes="Non-commercial CC-BY-NC-4.0 weights.",
    ),
    "SWivid/F5-TTS": ModelLicenseInfo(
        model_id="SWivid/F5-TTS",
        tier=LicenseTier.RED,
        license_spdx="CC-BY-NC-4.0",
        commercial_allowed=False,
        vendor="SWivid",
        aliases=("F5-TTS",),
        is_non_commercial=True,
        notes="Pretrained weights are CC-BY-NC-4.0 (trained on Emilia).",
    ),
    "facebook/mms-tts-kaz": ModelLicenseInfo(
        model_id="facebook/mms-tts-kaz",
        tier=LicenseTier.RED,
        license_spdx="CC-BY-NC-4.0",
        commercial_allowed=False,
        vendor="Meta",
        aliases=("mms-tts-kaz",),
        is_non_commercial=True,
        notes="Non-commercial CC-BY-NC-4.0 TTS weights.",
    ),
    "apertium/apertium-kaz": ModelLicenseInfo(
        model_id="apertium/apertium-kaz",
        tier=LicenseTier.RED,
        license_spdx="GPL-3.0",
        commercial_allowed=False,
        vendor="Apertium",
        aliases=("apertium-kaz",),
        is_gpl_offline_only=True,
        notes=(
            "GNU GPL-3.0 strong copyleft. Must NEVER be linked or imported into Apache-2.0 "
            "or commercial runtime; permitted only as an isolated offline subprocess."
        ),
    ),
}


def _normalize_key(identifier: str) -> str:
    """Normalize a dataset/model identifier, stripping HF URL/subpath/revision wrappers."""
    key = identifier.replace("\\", "/").strip().lower()
    # Strip query strings and fragments.
    key = re.split(r"[?#]", key, maxsplit=1)[0]
    key = re.sub(r"\s*/\s*", "/", key)
    # Normalize scheme slashes cleanly (e.g., https:///... or hf:///... -> https://... / hf://...).
    key = re.sub(r"^(https?|hf):/+", r"\1://", key)
    scheme_match = re.match(r"^(https?|hf)://", key)
    if scheme_match:
        scheme = scheme_match.group(0)
        key = scheme + re.sub(r"/+", "/", key[len(scheme) :])
    else:
        key = re.sub(r"/+", "/", key)
    # Strip URL / scheme prefixes.
    for prefix in _URL_PREFIXES:
        if key.startswith(prefix):
            key = key[len(prefix) :]
            break
    # Strip Hugging Face browser/file subpaths (/tree/..., /blob/..., /resolve/..., /raw/...).
    key = re.split(r"/(?:tree|blob|resolve|raw)(?:/|$)", key, maxsplit=1)[0]
    # Strip revision/split qualifiers (@main, :train, etc.) after scheme stripping.
    key = re.split(r"[@:]", key, maxsplit=1)[0]
    # Strip trailing '.git', collapse slashes/whitespace, and trim edges.
    key = key.strip("/ ")
    if key.endswith(".git"):
        key = key[:-4]
    key = re.sub(r"\s*/\s*", "/", key)
    key = re.sub(r"/+", "/", key)
    return key.strip("/ ")


def _build_dataset_lookup() -> dict[str, DatasetLicenseInfo]:
    lookup: dict[str, DatasetLicenseInfo] = {}
    for canonical, info in DATASET_REGISTRY.items():
        lookup[_normalize_key(canonical)] = info
        for alias in info.aliases:
            lookup[_normalize_key(alias)] = info
    return lookup


def _build_blocked_dataset_basenames() -> dict[str, DatasetLicenseInfo]:
    blocked: dict[str, DatasetLicenseInfo] = {}
    for canonical, info in DATASET_REGISTRY.items():
        if info.tier is LicenseTier.RED or info.is_non_commercial:
            for candidate in (canonical, *info.aliases):
                norm = _normalize_key(candidate)
                blocked[norm] = info
                collapsed_norm = _SEP_COLLAPSE_RE.sub("", norm)
                if collapsed_norm:
                    blocked[collapsed_norm] = info
                basename = norm.rsplit("/", 1)[-1]
                if basename:
                    blocked[basename] = info
                    collapsed_base = _SEP_COLLAPSE_RE.sub("", basename)
                    if collapsed_base:
                        blocked[collapsed_base] = info
    return blocked


def _build_model_lookup() -> dict[str, ModelLicenseInfo]:
    lookup: dict[str, ModelLicenseInfo] = {}
    for canonical, info in MODEL_LICENSE_REGISTRY.items():
        lookup[_normalize_key(canonical)] = info
        for alias in info.aliases:
            lookup[_normalize_key(alias)] = info
    return lookup


_DATASET_LOOKUP: dict[str, DatasetLicenseInfo] = _build_dataset_lookup()
_BLOCKED_DATASET_BASENAMES: dict[str, DatasetLicenseInfo] = _build_blocked_dataset_basenames()
_MODEL_LOOKUP: dict[str, ModelLicenseInfo] = _build_model_lookup()


def lookup_dataset_license(dataset_id: str) -> DatasetLicenseInfo | None:
    """Resolve a dataset ID, URL, or known alias against ``DATASET_REGISTRY``."""
    return _DATASET_LOOKUP.get(_normalize_key(dataset_id))


def lookup_model_license(model_id: str) -> ModelLicenseInfo | None:
    """Resolve a model ID, URL, or known alias against ``MODEL_LICENSE_REGISTRY``."""
    return _MODEL_LOOKUP.get(_normalize_key(model_id))


def _coerce_policy_mode(raw_mode: str | PolicyMode) -> PolicyMode:
    if isinstance(raw_mode, PolicyMode):
        return raw_mode
    if not isinstance(raw_mode, str):
        raise ValueError(
            f"policy_mode must be a string or PolicyMode, got {type(raw_mode).__name__}"
        )
    try:
        return PolicyMode(raw_mode.strip().lower())
    except ValueError as exc:
        valid = ", ".join(m.value for m in PolicyMode)
        raise ValueError(f"Unsupported policy_mode {raw_mode!r}; expected one of: {valid}") from exc


def _parse_bool_flag(
    mapping: Mapping[str, Any],
    key: str,
    default: bool,
    violations: list[LicenseViolation],
    subject: str,
) -> bool:
    """Strictly parse a boolean flag, failing closed on non-bool values like 'false' or 1."""
    if key not in mapping:
        return default
    raw = mapping[key]
    if isinstance(raw, bool):
        return raw
    violations.append(
        LicenseViolation(
            severity="error",
            code="INVALID_CONFIG",
            subject=f"{subject}.{key}" if subject else key,
            message=(
                f"Flag '{key}' must be a boolean (True/False), got {type(raw).__name__}: {raw!r}."
            ),
        )
    )
    return default


def _parse_str_collection(
    mapping: Mapping[str, Any],
    key: str,
    violations: list[LicenseViolation],
    subject: str,
) -> set[str]:
    """Strictly parse a list/tuple/set of non-empty strings (rejecting raw str or None)."""
    if key not in mapping:
        return set()
    raw = mapping[key]
    if not isinstance(raw, (list, tuple, set, frozenset)):
        violations.append(
            LicenseViolation(
                severity="error",
                code="INVALID_CONFIG",
                subject=f"{subject}.{key}" if subject else key,
                message=(f"Field '{key}' must be a list of strings, got {type(raw).__name__}."),
            )
        )
        return set()

    out: set[str] = set()
    for idx, item in enumerate(raw):
        if not isinstance(item, str) or not item.strip():
            violations.append(
                LicenseViolation(
                    severity="error",
                    code="INVALID_CONFIG",
                    subject=f"{subject}.{key}[{idx}]" if subject else f"{key}[{idx}]",
                    message=f"Entries in '{key}' must be non-empty strings.",
                )
            )
            continue
        out.add(_normalize_key(item))
    return out


def _audit_single_model(
    model_id: str,
    *,
    policy_mode: PolicyMode,
    require_non_sanctioned: bool,
    allow_share_alike: bool,
    allow_non_commercial_rd: bool,
    approved_models: set[str],
) -> tuple[list[LicenseViolation], list[LicenseViolation]]:
    violations: list[LicenseViolation] = []
    warnings: list[LicenseViolation] = []

    info = lookup_model_license(model_id)
    if info is None:
        violations.append(
            LicenseViolation(
                severity="error",
                code="UNKNOWN_MODEL",
                subject=model_id,
                message=(
                    f"Model '{model_id}' is not in MODEL_LICENSE_REGISTRY (fail-closed policy)."
                ),
            )
        )
        return violations, warnings

    canonical_norm = _normalize_key(info.model_id)
    is_approved = canonical_norm in approved_models or _normalize_key(model_id) in approved_models

    if info.is_gpl_offline_only:
        violations.append(
            LicenseViolation(
                severity="error",
                code="GPL_RUNTIME_FORBIDDEN",
                subject=info.model_id,
                message=(
                    f"'{info.model_id}' ({info.license_spdx}) is GPL-3.0 strong copyleft and "
                    "cannot be linked/loaded as a model dependency (offline subprocess only)."
                ),
            )
        )

    if info.sanctions_screening_risk and require_non_sanctioned:
        violations.append(
            LicenseViolation(
                severity="error",
                code="SANCTIONS_VENDOR_RISK",
                subject=info.model_id,
                message=(
                    f"Model '{info.model_id}' ({info.vendor}) is blocked when "
                    "require_non_sanctioned=True due to vendor-screening risk."
                ),
            )
        )
    elif info.sanctions_screening_risk:
        warnings.append(
            LicenseViolation(
                severity="warning",
                code="SANCTIONS_VENDOR_RISK_ACCEPTED",
                subject=info.model_id,
                message=(
                    f"Model '{info.model_id}' ({info.vendor}) has vendor-screening risk; "
                    "accepted because require_non_sanctioned=False."
                ),
            )
        )

    if info.is_non_commercial:
        if policy_mode is PolicyMode.RD_ONLY and allow_non_commercial_rd:
            warnings.append(
                LicenseViolation(
                    severity="warning",
                    code="NON_COMMERCIAL_MODEL_RD_ONLY",
                    subject=info.model_id,
                    message=(
                        f"Non-commercial model '{info.model_id}' ({info.license_spdx}) allowed "
                        "strictly in rd_only mode."
                    ),
                )
            )
        else:
            violations.append(
                LicenseViolation(
                    severity="error",
                    code="NON_COMMERCIAL_MODEL_BLOCKED",
                    subject=info.model_id,
                    message=(
                        f"Model '{info.model_id}' ({info.license_spdx}) is non-commercial "
                        f"and blocked in policy_mode='{policy_mode.value}'."
                    ),
                )
            )

    if info.is_share_alike:
        if policy_mode in (PolicyMode.COMMERCIAL_CLEAN, PolicyMode.COMMERCIAL_CLOSED):
            violations.append(
                LicenseViolation(
                    severity="error",
                    code="SHARE_ALIKE_MODEL_BLOCKED",
                    subject=info.model_id,
                    message=(
                        f"ShareAlike model '{info.model_id}' ({info.license_spdx}) is blocked "
                        f"in policy_mode='{policy_mode.value}'."
                    ),
                )
            )
        elif not allow_share_alike:
            violations.append(
                LicenseViolation(
                    severity="error",
                    code="SHARE_ALIKE_OPT_IN_REQUIRED",
                    subject=info.model_id,
                    message=(
                        f"ShareAlike model '{info.model_id}' ({info.license_spdx}) requires "
                        "allow_share_alike=True."
                    ),
                )
            )

    if info.requires_legal_signoff and not info.is_share_alike and not is_approved:
        violations.append(
            LicenseViolation(
                severity="error",
                code="MODEL_LEGAL_SIGNOFF_REQUIRED",
                subject=info.model_id,
                message=(
                    f"Model '{info.model_id}' ({info.license_spdx}) requires explicit legal "
                    "sign-off in approved_models."
                ),
            )
        )

    # Catch-all enforcement of commercial_allowed in commercial modes.
    if (
        policy_mode in (PolicyMode.COMMERCIAL_CLEAN, PolicyMode.COMMERCIAL_CLOSED)
        and not info.commercial_allowed
        and not violations
    ):
        violations.append(
            LicenseViolation(
                severity="error",
                code="COMMERCIAL_NOT_ALLOWED",
                subject=info.model_id,
                message=(
                    f"Model '{info.model_id}' ({info.license_spdx}) is not approved for "
                    f"commercial use in policy_mode='{policy_mode.value}'."
                ),
            )
        )

    return violations, warnings


def validate_base_model(
    model_id: str,
    *,
    policy_mode: str | PolicyMode = PolicyMode.COMMERCIAL_CLEAN,
    require_non_sanctioned: bool = True,
    allow_share_alike: bool = False,
    allow_non_commercial_rd: bool = False,
    approved_models: Collection[str] = (),
) -> LicenseAuditReport:
    """Audit a single base, TTS, or teacher model against policy constraints."""
    mode = _coerce_policy_mode(policy_mode)
    approved_norm = {_normalize_key(m) for m in approved_models}
    violations, warnings = _audit_single_model(
        model_id,
        policy_mode=mode,
        require_non_sanctioned=require_non_sanctioned,
        allow_share_alike=allow_share_alike,
        allow_non_commercial_rd=allow_non_commercial_rd,
        approved_models=approved_norm,
    )
    return LicenseAuditReport(
        passed=len(violations) == 0,
        policy_mode=mode,
        violations=tuple(violations),
        warnings=tuple(warnings),
        total_weight=0.0,
        synthetic_weight=0.0,
        checked_datasets=(),
        checked_models=(model_id,),
    )


def _info_from_declared_license(
    dataset_id: str,
    declared: Mapping[str, Any],
    violations: list[LicenseViolation],
) -> DatasetLicenseInfo | None:
    """Construct a ``DatasetLicenseInfo`` from explicit verified config metadata.

    Blocks spoofing of any RED/blocked registry entry (by normalized ID or basename)
    and derives NC/SA/GPL flags monotonically from SPDX strings.
    """
    if not isinstance(declared, Mapping):
        violations.append(
            LicenseViolation(
                severity="error",
                code="INVALID_CONFIG",
                subject=f"{dataset_id}.declared_license",
                message="declared_license must be a mapping.",
            )
        )
        return None

    # Reject spoofing of RED / non-commercial registry entries under alternate orgs or subpaths.
    norm_id = _normalize_key(dataset_id)
    parts = [p for p in norm_id.split("/") if p]
    candidates: list[str] = [norm_id]
    if len(parts) >= 2:
        candidates.append("/".join(parts[:2]))
    candidates.extend(parts)

    blocked_match: DatasetLicenseInfo | None = None
    for cand in candidates:
        blocked_match = _BLOCKED_DATASET_BASENAMES.get(cand)
        if blocked_match is None:
            collapsed = _SEP_COLLAPSE_RE.sub("", cand)
            if collapsed:
                blocked_match = _BLOCKED_DATASET_BASENAMES.get(collapsed)
        if blocked_match is not None:
            break
        reg_hit = _DATASET_LOOKUP.get(cand)
        if reg_hit is not None and (reg_hit.tier is LicenseTier.RED or reg_hit.is_non_commercial):
            blocked_match = reg_hit
            break

    if blocked_match is not None:
        violations.append(
            LicenseViolation(
                severity="error",
                code="DECLARED_LICENSE_SPOOF_BLOCKED",
                subject=dataset_id,
                message=(
                    f"Dataset '{dataset_id}' matches blocked registry entry "
                    f"'{blocked_match.dataset_id}' and cannot be overridden via declared_license."
                ),
            )
        )
        return None

    subj = f"{dataset_id}.declared_license"
    verified = _parse_bool_flag(declared, "verified", False, violations, subj)
    if not verified:
        return None

    spdx = declared.get("spdx")
    if not isinstance(spdx, str) or not spdx.strip():
        violations.append(
            LicenseViolation(
                severity="error",
                code="INVALID_CONFIG",
                subject=f"{subj}.spdx",
                message="declared_license.spdx must be a non-empty string.",
            )
        )
        return None

    tier_raw = declared.get("tier", "yellow")
    if not isinstance(tier_raw, str):
        violations.append(
            LicenseViolation(
                severity="error",
                code="INVALID_CONFIG",
                subject=f"{subj}.tier",
                message="declared_license.tier must be a string.",
            )
        )
        return None
    try:
        tier = LicenseTier(tier_raw.strip().lower())
    except ValueError:
        violations.append(
            LicenseViolation(
                severity="error",
                code="INVALID_CONFIG",
                subject=f"{subj}.tier",
                message=f"Unsupported declared_license.tier: {tier_raw!r}.",
            )
        )
        return None

    spdx_clean = spdx.strip()
    spdx_lower = spdx_clean.lower()

    commercial_allowed = _parse_bool_flag(declared, "commercial_allowed", False, violations, subj)
    is_synth = _parse_bool_flag(declared, "is_synthetic", False, violations, subj)
    declared_sa = _parse_bool_flag(declared, "is_share_alike", False, violations, subj)
    declared_nc = _parse_bool_flag(declared, "is_non_commercial", False, violations, subj)
    declared_gpl = _parse_bool_flag(declared, "is_gpl", False, violations, subj)
    requires_signoff = _parse_bool_flag(
        declared, "requires_legal_signoff", tier is LicenseTier.YELLOW, violations, subj
    )

    # Monotonic derivation: callers can NEVER clear NC/SA/GPL restrictions on matching SPDX text.
    is_nc = declared_nc or bool(_NC_SPDX_RE.search(spdx_lower))
    is_sa = declared_sa or bool(_SA_SPDX_RE.search(spdx_lower))
    is_gpl = declared_gpl or bool(_GPL_SPDX_RE.search(spdx_lower))

    if is_nc or is_gpl:
        tier = LicenseTier.RED
        commercial_allowed = False
        is_nc = True
    elif is_sa:
        if tier is LicenseTier.GREEN:
            tier = LicenseTier.YELLOW
        commercial_allowed = False

    return DatasetLicenseInfo(
        dataset_id=dataset_id,
        tier=tier,
        license_spdx=spdx_clean,
        commercial_allowed=commercial_allowed,
        is_synthetic=is_synth,
        is_share_alike=is_sa,
        is_non_commercial=is_nc,
        requires_legal_signoff=requires_signoff,
        notes="Explicitly declared verified dataset license metadata.",
    )


def _resolve_inherited_base_yaml(
    inherits_path: str,
    *,
    base_dir: Path | None,
    violations: list[LicenseViolation],
    visited: set[Path],
) -> Mapping[str, Any] | None:
    """Safely load ``sources.inherits_clean_base`` strictly confined to ``base_dir``."""
    try:
        validate_safe_audio_path(inherits_path)
    except ManifestValidationError as exc:
        violations.append(
            LicenseViolation(
                severity="error",
                code="UNSAFE_INHERIT_PATH",
                subject="sources.inherits_clean_base",
                message=f"Unsafe inherits_clean_base path {inherits_path!r}: {exc}",
            )
        )
        return None

    rel = Path(inherits_path)
    if rel.is_absolute():
        violations.append(
            LicenseViolation(
                severity="error",
                code="UNSAFE_INHERIT_PATH",
                subject="sources.inherits_clean_base",
                message="inherits_clean_base must be a relative path.",
            )
        )
        return None

    if base_dir is None:
        violations.append(
            LicenseViolation(
                severity="error",
                code="MISSING_BASE_DIR",
                subject="sources.inherits_clean_base",
                message="base_dir is required to resolve inherits_clean_base.",
            )
        )
        return None

    root_resolved = base_dir.resolve()
    candidate = (root_resolved / rel).resolve()
    if not candidate.exists() and rel.parts and rel.parts[0] == root_resolved.name:
        alt = (root_resolved.parent / rel).resolve()
        if alt.is_relative_to(root_resolved):
            candidate = alt

    if not candidate.is_relative_to(root_resolved):
        violations.append(
            LicenseViolation(
                severity="error",
                code="UNSAFE_INHERIT_PATH",
                subject="sources.inherits_clean_base",
                message=(
                    f"Resolved inherits_clean_base {str(candidate)!r} escapes config directory."
                ),
            )
        )
        return None

    if not candidate.is_file():
        violations.append(
            LicenseViolation(
                severity="error",
                code="MISSING_INHERIT_FILE",
                subject="sources.inherits_clean_base",
                message=f"Inherited base config not found: {candidate}",
            )
        )
        return None

    if candidate in visited:
        violations.append(
            LicenseViolation(
                severity="error",
                code="CIRCULAR_INHERITANCE",
                subject="sources.inherits_clean_base",
                message=f"Circular inherits_clean_base reference detected: {candidate}",
            )
        )
        return None

    visited.add(candidate)
    with candidate.open("r", encoding="utf-8") as fh:
        loaded = yaml.safe_load(fh)
    if not isinstance(loaded, Mapping):
        violations.append(
            LicenseViolation(
                severity="error",
                code="INVALID_CONFIG",
                subject="sources.inherits_clean_base",
                message=f"Inherited YAML {candidate} must deserialize to a mapping.",
            )
        )
        return None
    return loaded


def _distribute_group_entries(
    group_entries: list[Any],
    group_weight: float,
    *,
    role: str = "train",
    is_synthetic: bool = False,
) -> list[dict[str, Any]]:
    """Expand a Track-3 grouped source list into weighted flat dataset entries."""
    valid_items = [item for item in group_entries if isinstance(item, Mapping)]
    if not valid_items:
        return []

    hours: list[float] = []
    for item in valid_items:
        raw_h = item.get("approx_hours", 0.0)
        if isinstance(raw_h, (int, float)) and not isinstance(raw_h, bool) and raw_h > 0.0:
            hours.append(float(raw_h))
        else:
            hours.append(0.0)

    total_h = sum(hours)
    expanded: list[dict[str, Any]] = []
    for idx, item in enumerate(valid_items):
        share = (hours[idx] / total_h) if total_h > 0.0 else (1.0 / len(valid_items))
        entry = dict(item)
        entry["weight"] = group_weight * share
        entry.setdefault("role", role)
        if is_synthetic:
            entry["is_synthetic"] = True
        expanded.append(entry)
    return expanded


def _expand_grouped_sources(
    config: Mapping[str, Any],
    *,
    base_dir: Path | None,
    violations: list[LicenseViolation],
    visited: set[Path],
) -> tuple[list[dict[str, Any]], list[str], list[dict[str, Any]]]:
    """Convert Track-3 grouped ``sources`` + ``sampling_weights`` into flat entries + models.

    Returns:
        ``(train_entries, extra_models, auxiliary_tts_sources)``
    """
    sources_raw = config.get("sources")
    weights_raw = config.get("sampling_weights")
    if not isinstance(sources_raw, Mapping) or not isinstance(weights_raw, Mapping):
        return [], [], []

    merged_sources: dict[str, Any] = {}
    inherits = sources_raw.get("inherits_clean_base")
    if inherits is not None:
        if not isinstance(inherits, str) or not inherits.strip():
            violations.append(
                LicenseViolation(
                    severity="error",
                    code="INVALID_CONFIG",
                    subject="sources.inherits_clean_base",
                    message="inherits_clean_base must be a non-empty string.",
                )
            )
        else:
            base_cfg = _resolve_inherited_base_yaml(
                inherits.strip(),
                base_dir=base_dir,
                violations=violations,
                visited=visited,
            )
            if base_cfg is not None and isinstance(base_cfg.get("sources"), Mapping):
                merged_sources.update(base_cfg["sources"])

    for k, v in sources_raw.items():
        if k != "inherits_clean_base":
            merged_sources[k] = v

    # Validate sampling_weights entries.
    group_weights: dict[str, float] = {}
    for gname, gval in weights_raw.items():
        if (
            not isinstance(gval, (int, float))
            or isinstance(gval, bool)
            or not math.isfinite(gval)
            or gval < 0.0
            or gval > 1.0
        ):
            violations.append(
                LicenseViolation(
                    severity="error",
                    code="INVALID_WEIGHT",
                    subject=f"sampling_weights.{gname}",
                    message=f"Invalid sampling weight {gval!r} for group '{gname}'.",
                )
            )
            continue
        group_weights[str(gname)] = float(gval)

    flat_entries: list[dict[str, Any]] = []
    extra_models: list[str] = []
    aux_tts_sources: list[dict[str, Any]] = []

    # Map known language & real-CS groups to their sampling weight keys.
    group_to_weight_key: dict[str, str] = {
        "kk": "kk",
        "ru": "ru",
        "en": "en",
        "cs_real_rd_only": "cs_real_aralas",
        "cs_real": "cs_real_aralas",
    }

    for src_key, weight_key in group_to_weight_key.items():
        grp = merged_sources.get(src_key)
        gw = group_weights.get(weight_key, 0.0)
        if isinstance(grp, list) and gw > 0.0:
            flat_entries.extend(_distribute_group_entries(grp, gw))

    # Handle synthetic TTS + splice CS group.
    synth_weight = group_weights.get("cs_synth_and_splice", 0.0)
    synth_tts = merged_sources.get("cs_synth_tts")
    if isinstance(synth_tts, Mapping):
        backbones = synth_tts.get("tts_backbones", ())
        if isinstance(backbones, list):
            for bb in backbones:
                if isinstance(bb, Mapping) and isinstance(bb.get("repo"), str):
                    extra_models.append(bb["repo"].strip())
                elif isinstance(bb, str):
                    extra_models.append(bb.strip())

        qgates = synth_tts.get("quality_gates")
        if isinstance(qgates, Mapping):
            teachers = qgates.get("dual_independent_teachers", ())
            if isinstance(teachers, list):
                for teacher in teachers:
                    if isinstance(teacher, str) and teacher.strip():
                        extra_models.append(teacher.strip())

        studio_base = synth_tts.get("kk_studio_base")
        if isinstance(studio_base, Mapping) and isinstance(studio_base.get("id"), str):
            aux_tts_sources.append(dict(studio_base))

        replay = synth_tts.get("multilingual_replay")
        if isinstance(replay, Mapping) and isinstance(replay.get("sources"), list):
            for rsrc in replay["sources"]:
                if isinstance(rsrc, Mapping) and isinstance(rsrc.get("id"), str):
                    aux_tts_sources.append(dict(rsrc))

    if synth_weight > 0.0:
        flat_entries.append(
            {
                "id": "quraq/clean-synth-and-splice-cs",
                "weight": synth_weight,
                "role": "train",
                "is_synthetic": True,
                "declared_license": {
                    "spdx": "Apache-2.0",
                    "tier": "green",
                    "commercial_allowed": True,
                    "verified": True,
                },
            }
        )

    return flat_entries, extra_models, aux_tts_sources


def _audit_dataset_policy(
    dataset_id: str,
    item: Mapping[str, Any],
    info: DatasetLicenseInfo,
    *,
    role: str,
    mode: PolicyMode,
    allow_share_alike: bool,
    allow_rd_only_aralas: bool,
    allow_non_commercial_rd: bool,
    approved_yellow: set[str],
    violations: list[LicenseViolation],
    warnings: list[LicenseViolation],
) -> None:
    """Enforce dataset-level license rules for both primary train/eval and auxiliary TTS sources."""
    canonical_id = info.dataset_id

    if info.is_eval_only and role == "train":
        violations.append(
            LicenseViolation(
                severity="error",
                code="EVAL_ONLY_DATASET_IN_TRAIN",
                subject=canonical_id,
                message=(
                    f"Dataset '{canonical_id}' is designated eval-only and must not be "
                    "included in training splits."
                ),
            )
        )

    # Special gate for InflexionLab/Aralas (non-commercial license, generated transcripts).
    if canonical_id == "InflexionLab/Aralas":
        if mode is PolicyMode.RD_ONLY and allow_rd_only_aralas:
            warnings.append(
                LicenseViolation(
                    severity="warning",
                    code="ARALAS_RD_ONLY_ACTIVE",
                    subject=canonical_id,
                    message=(
                        "InflexionLab/Aralas permitted strictly for R&D diagnostics "
                        "(CC-BY-NC-4.0 non-commercial license; transcripts generated by a "
                        "third-party ASR service)."
                    ),
                )
            )
        else:
            violations.append(
                LicenseViolation(
                    severity="error",
                    code="ARALAS_COMMERCIAL_BLOCKED",
                    subject=canonical_id,
                    message=(
                        "InflexionLab/Aralas is blocked: CC-BY-NC-4.0 non-commercial license and "
                        "transcripts generated by a third-party ASR service. Allowed only in "
                        "policy_mode='rd_only' with allow_rd_only_aralas=True."
                    ),
                )
            )
        return

    # Non-commercial / RED datasets.
    if info.tier is LicenseTier.RED or info.is_non_commercial:
        if mode is PolicyMode.RD_ONLY and allow_non_commercial_rd:
            warnings.append(
                LicenseViolation(
                    severity="warning",
                    code="RED_DATASET_RD_ONLY",
                    subject=canonical_id,
                    message=(
                        f"RED/non-commercial dataset '{canonical_id}' ({info.license_spdx}) "
                        "allowed only because policy_mode='rd_only' and "
                        "allow_non_commercial_rd=True."
                    ),
                )
            )
        else:
            violations.append(
                LicenseViolation(
                    severity="error",
                    code="RED_DATASET_BLOCKED",
                    subject=canonical_id,
                    message=(
                        f"Dataset '{canonical_id}' ({info.license_spdx}) is RED / "
                        f"non-commercial and blocked in policy_mode='{mode.value}'."
                    ),
                )
            )
        return

    # ShareAlike (CC-BY-SA) datasets (e.g., openslr/SLR140, issai/KazMix-3).
    if info.is_share_alike:
        if mode in (PolicyMode.COMMERCIAL_CLEAN, PolicyMode.COMMERCIAL_CLOSED):
            violations.append(
                LicenseViolation(
                    severity="error",
                    code="SHARE_ALIKE_BLOCKED",
                    subject=canonical_id,
                    message=(
                        f"ShareAlike dataset '{canonical_id}' ({info.license_spdx}) is "
                        f"blocked in policy_mode='{mode.value}'. Use policy_mode='open_sa' "
                        "with allow_share_alike=True only for ShareAlike-compatible releases."
                    ),
                )
            )
        elif not allow_share_alike:
            violations.append(
                LicenseViolation(
                    severity="error",
                    code="SHARE_ALIKE_OPT_IN_REQUIRED",
                    subject=canonical_id,
                    message=(
                        f"ShareAlike dataset '{canonical_id}' ({info.license_spdx}) requires "
                        "explicit allow_share_alike=True."
                    ),
                )
            )
        else:
            warnings.append(
                LicenseViolation(
                    severity="warning",
                    code="SHARE_ALIKE_ALLOWED_OPEN_SA",
                    subject=canonical_id,
                    message=(
                        f"ShareAlike dataset '{canonical_id}' ({info.license_spdx}) enabled "
                        f"under policy_mode='{mode.value}'."
                    ),
                )
            )
        return

    # Other YELLOW datasets requiring legal sign-off / manual gating verification.
    if info.tier is LicenseTier.YELLOW or info.requires_legal_signoff:
        is_approved = (
            _normalize_key(canonical_id) in approved_yellow
            or _normalize_key(dataset_id) in approved_yellow
        )
        if not is_approved:
            violations.append(
                LicenseViolation(
                    severity="error",
                    code="YELLOW_LEGAL_REVIEW_REQUIRED",
                    subject=canonical_id,
                    message=(
                        f"YELLOW dataset '{canonical_id}' ({info.license_spdx}) requires "
                        "legal review/sign-off and explicit listing in "
                        "'approved_yellow_datasets'."
                    ),
                )
            )
        else:
            warnings.append(
                LicenseViolation(
                    severity="warning",
                    code="YELLOW_LEGAL_APPROVED",
                    subject=canonical_id,
                    message=(
                        f"YELLOW dataset '{canonical_id}' ({info.license_spdx}) approved "
                        "via approved_yellow_datasets."
                    ),
                )
            )
        return

    # Catch-all enforcement of commercial_allowed in commercial modes (e.g., declared_license).
    if (
        mode in (PolicyMode.COMMERCIAL_CLEAN, PolicyMode.COMMERCIAL_CLOSED)
        and not info.commercial_allowed
    ):
        violations.append(
            LicenseViolation(
                severity="error",
                code="COMMERCIAL_NOT_ALLOWED",
                subject=canonical_id,
                message=(
                    f"Dataset '{canonical_id}' ({info.license_spdx}) has commercial_allowed=False "
                    f"and is blocked in policy_mode='{mode.value}'."
                ),
            )
        )
        return

    # Shard filter requirement (e.g., MLCommons/peoples_speech CC-BY-only filter).
    if info.requires_shard_filter is not None:
        actual_filter = str(item.get("shard_filter", "")).strip().lower()
        subset_val = str(item.get("subset", "")).strip().lower()
        cc_by_flag = _parse_bool_flag(item, "cc_by_only", False, violations, dataset_id)
        cc_by_ok = info.requires_shard_filter == "cc_by_only" and (
            cc_by_flag or subset_val == "clean_cc_by"
        )
        if actual_filter != info.requires_shard_filter and not cc_by_ok:
            violations.append(
                LicenseViolation(
                    severity="error",
                    code="REQUIRED_SHARD_FILTER_MISSING",
                    subject=canonical_id,
                    message=(
                        f"Dataset '{canonical_id}' contains ShareAlike shards and requires "
                        f"shard_filter='{info.requires_shard_filter}' (or subset='clean_cc_by')."
                    ),
                )
            )


def validate_data_mix_config(
    config: Mapping[str, Any],
    *,
    base_dir: Path | None = None,
    _visited: set[Path] | None = None,
) -> LicenseAuditReport:
    """Validate a YAML/dict training data mix against Quraq's Clean-Room License Gate.

    Supports both the flat ``datasets:`` schema and Track 3's grouped ``sources:`` +
    ``sampling_weights:`` schema (including safe resolution of ``inherits_clean_base``).
    """
    if not isinstance(config, Mapping):
        raise ValueError("Data mix config must be a mapping.")

    mode = _coerce_policy_mode(config.get("policy_mode", PolicyMode.COMMERCIAL_CLEAN))
    violations: list[LicenseViolation] = []
    warnings: list[LicenseViolation] = []
    checked_datasets: list[str] = []
    checked_models: list[str] = []

    allow_share_alike = _parse_bool_flag(config, "allow_share_alike", False, violations, "config")
    allow_rd_only_aralas = _parse_bool_flag(
        config, "allow_rd_only_aralas", False, violations, "config"
    )
    allow_non_commercial_rd = _parse_bool_flag(
        config, "allow_non_commercial_rd", False, violations, "config"
    )
    require_non_sanctioned = _parse_bool_flag(
        config, "require_non_sanctioned", True, violations, "config"
    )
    require_dedup_flag = _parse_bool_flag(
        config, "require_original_audio_id_dedup", False, violations, "config"
    )

    if "max_synthetic_share" in config:
        raw_cap = config["max_synthetic_share"]
        if (
            not isinstance(raw_cap, (int, float))
            or isinstance(raw_cap, bool)
            or not math.isfinite(raw_cap)
            or raw_cap < 0.0
            or raw_cap > MAX_SYNTHETIC_TTS_SHARE + 1e-9
        ):
            violations.append(
                LicenseViolation(
                    severity="error",
                    code="INVALID_CONFIG",
                    subject="config.max_synthetic_share",
                    message=(
                        f"max_synthetic_share must be in [0.0, {MAX_SYNTHETIC_TTS_SHARE:.2f}], "
                        f"got {raw_cap!r}."
                    ),
                )
            )
            effective_synth_cap = MAX_SYNTHETIC_TTS_SHARE
        else:
            effective_synth_cap = float(raw_cap)
    else:
        effective_synth_cap = MAX_SYNTHETIC_TTS_SHARE

    approved_yellow = _parse_str_collection(
        config, "approved_yellow_datasets", violations, "config"
    )
    approved_models = _parse_str_collection(config, "approved_models", violations, "config")

    # Determine dataset list from flat `datasets:` or grouped `sources:` + `sampling_weights:`.
    extra_models: list[str] = []
    aux_tts_sources: list[dict[str, Any]] = []
    datasets_raw = config.get("datasets")
    if datasets_raw is None and "sources" in config and "sampling_weights" in config:
        datasets_raw, extra_models, aux_tts_sources = _expand_grouped_sources(
            config,
            base_dir=base_dir,
            violations=violations,
            visited=_visited if _visited is not None else set(),
        )
    elif isinstance(config.get("sources"), Mapping):
        # Even when flat `datasets:` is present, still audit TTS backbones/teachers/sources.
        _, extra_models, aux_tts_sources = _expand_grouped_sources(
            config,
            base_dir=base_dir,
            violations=violations,
            visited=_visited if _visited is not None else set(),
        )

    # Audit base_model / base_models / grouped TTS backbones & teachers.
    models_to_check: list[str] = list(extra_models)
    if "base_model" in config and config["base_model"] is not None:
        if isinstance(config["base_model"], str) and config["base_model"].strip():
            models_to_check.append(config["base_model"].strip())
        else:
            violations.append(
                LicenseViolation(
                    severity="error",
                    code="INVALID_CONFIG",
                    subject="config.base_model",
                    message="'base_model' must be a non-empty string.",
                )
            )
    if "base_models" in config:
        raw_models = config["base_models"]
        if isinstance(raw_models, (list, tuple)) and all(
            isinstance(m, str) and m.strip() for m in raw_models
        ):
            models_to_check.extend(m.strip() for m in raw_models)
        else:
            violations.append(
                LicenseViolation(
                    severity="error",
                    code="INVALID_CONFIG",
                    subject="config.base_models",
                    message="'base_models' must be a list of non-empty strings.",
                )
            )

    for model_id in dict.fromkeys(models_to_check):
        checked_models.append(model_id)
        m_viol, m_warn = _audit_single_model(
            model_id,
            policy_mode=mode,
            require_non_sanctioned=require_non_sanctioned,
            allow_share_alike=allow_share_alike,
            allow_non_commercial_rd=allow_non_commercial_rd,
            approved_models=approved_models,
        )
        violations.extend(m_viol)
        warnings.extend(m_warn)

    # Audit auxiliary TTS fine-tuning sources (e.g., KazakhTTS2, ToneBooks, LibriTTS-R).
    for aux_item in aux_tts_sources:
        aux_id = str(aux_item["id"]).strip()
        checked_datasets.append(aux_id)
        aux_info = lookup_dataset_license(aux_id)
        if aux_info is None:
            violations.append(
                LicenseViolation(
                    severity="error",
                    code="UNKNOWN_DATASET",
                    subject=aux_id,
                    message=(
                        f"Auxiliary TTS source '{aux_id}' is not in DATASET_REGISTRY (fail-closed)."
                    ),
                )
            )
            continue
        _audit_dataset_policy(
            aux_id,
            aux_item,
            aux_info,
            role="tts_source",
            mode=mode,
            allow_share_alike=allow_share_alike,
            allow_rd_only_aralas=allow_rd_only_aralas,
            allow_non_commercial_rd=allow_non_commercial_rd,
            approved_yellow=approved_yellow,
            violations=violations,
            warnings=warnings,
        )

    if not isinstance(datasets_raw, list) or len(datasets_raw) == 0:
        violations.append(
            LicenseViolation(
                severity="error",
                code="EMPTY_DATASETS",
                subject="datasets",
                message="Config must define a non-empty 'datasets' list (or grouped 'sources').",
            )
        )
        return LicenseAuditReport(
            passed=False,
            policy_mode=mode,
            violations=tuple(violations),
            warnings=tuple(warnings),
            total_weight=0.0,
            synthetic_weight=0.0,
            checked_datasets=tuple(checked_datasets),
            checked_models=tuple(checked_models),
        )

    total_train_weight = 0.0
    synthetic_train_weight = 0.0
    train_canonical_ids: set[str] = set()

    for idx, item in enumerate(datasets_raw):
        if not isinstance(item, Mapping):
            violations.append(
                LicenseViolation(
                    severity="error",
                    code="INVALID_DATASET_ENTRY",
                    subject=f"datasets[{idx}]",
                    message="Each entry in 'datasets' must be a mapping.",
                )
            )
            continue

        raw_id = item.get("id", item.get("name"))
        if not isinstance(raw_id, str) or not raw_id.strip():
            violations.append(
                LicenseViolation(
                    severity="error",
                    code="MISSING_DATASET_ID",
                    subject=f"datasets[{idx}]",
                    message="Dataset entry must provide a non-empty 'id'.",
                )
            )
            continue
        dataset_id = raw_id.strip()
        checked_datasets.append(dataset_id)

        role_raw = item.get("role", "train")
        if not isinstance(role_raw, str):
            violations.append(
                LicenseViolation(
                    severity="error",
                    code="INVALID_DATASET_ROLE",
                    subject=dataset_id,
                    message=f"Dataset role must be a string, got {type(role_raw).__name__}.",
                )
            )
            continue
        role = role_raw.strip().lower()
        if role not in ("train", "eval"):
            violations.append(
                LicenseViolation(
                    severity="error",
                    code="INVALID_DATASET_ROLE",
                    subject=dataset_id,
                    message=f"Dataset role must be 'train' or 'eval', got {role!r}.",
                )
            )
            continue

        weight_raw = item.get("weight", 0.0 if role == "eval" else None)
        if (
            not isinstance(weight_raw, (int, float))
            or isinstance(weight_raw, bool)
            or not math.isfinite(weight_raw)
            or (role == "train" and weight_raw <= 0.0)
            or weight_raw < 0.0
            or weight_raw > 1.0
        ):
            violations.append(
                LicenseViolation(
                    severity="error",
                    code="INVALID_WEIGHT",
                    subject=dataset_id,
                    message=(
                        f"Dataset '{dataset_id}' has invalid weight {weight_raw!r} for "
                        f"role '{role}'."
                    ),
                )
            )
            weight = 0.0
        else:
            weight = float(weight_raw)

        # Optional TTS model check for synthetic datasets.
        tts_model = item.get("tts_model")
        if tts_model is not None:
            if not isinstance(tts_model, str) or not tts_model.strip():
                violations.append(
                    LicenseViolation(
                        severity="error",
                        code="INVALID_CONFIG",
                        subject=f"{dataset_id}.tts_model",
                        message="tts_model must be a non-empty string.",
                    )
                )
            else:
                tts_model_str = tts_model.strip()
                checked_models.append(tts_model_str)
                tm_viol, tm_warn = _audit_single_model(
                    tts_model_str,
                    policy_mode=mode,
                    require_non_sanctioned=require_non_sanctioned,
                    allow_share_alike=allow_share_alike,
                    allow_non_commercial_rd=allow_non_commercial_rd,
                    approved_models=approved_models,
                )
                violations.extend(tm_viol)
                warnings.extend(tm_warn)

        info = lookup_dataset_license(dataset_id)
        if info is None and "declared_license" in item:
            info = _info_from_declared_license(dataset_id, item["declared_license"], violations)
        if info is None:
            if not any(
                v.subject == dataset_id and v.code == "DECLARED_LICENSE_SPOOF_BLOCKED"
                for v in violations
            ):
                violations.append(
                    LicenseViolation(
                        severity="error",
                        code="UNKNOWN_DATASET",
                        subject=dataset_id,
                        message=(
                            f"Dataset '{dataset_id}' is not in DATASET_REGISTRY and lacks "
                            "verified 'declared_license' metadata (fail-closed)."
                        ),
                    )
                )
            continue

        canonical_id = info.dataset_id
        item_is_synth = _parse_bool_flag(item, "is_synthetic", False, violations, dataset_id)
        is_synthetic = item_is_synth or info.is_synthetic
        if role == "train":
            total_train_weight += weight
            if is_synthetic:
                synthetic_train_weight += weight
            train_canonical_ids.add(canonical_id)

        _audit_dataset_policy(
            dataset_id,
            item,
            info,
            role=role,
            mode=mode,
            allow_share_alike=allow_share_alike,
            allow_rd_only_aralas=allow_rd_only_aralas,
            allow_non_commercial_rd=allow_non_commercial_rd,
            approved_yellow=approved_yellow,
            violations=violations,
            warnings=warnings,
        )

    # Check sampling weight sum invariant for train splits.
    if abs(total_train_weight - 1.0) > WEIGHT_SUM_TOLERANCE:
        violations.append(
            LicenseViolation(
                severity="error",
                code="INVALID_WEIGHT_SUM",
                subject="datasets",
                message=(
                    f"Training dataset weights must sum to 1.0 (+/- {WEIGHT_SUM_TOLERANCE}), "
                    f"got {total_train_weight:.6f}."
                ),
            )
        )

    # Check anti-TTS-overfitting invariant (<= 20% synthetic share).
    if synthetic_train_weight > effective_synth_cap + 1e-9:
        violations.append(
            LicenseViolation(
                severity="error",
                code="SYNTHETIC_SHARE_EXCEEDED",
                subject="datasets",
                message=(
                    f"Total synthetic TTS/augmentation share ({synthetic_train_weight:.4f}) "
                    f"exceeds maximum allowed {effective_synth_cap:.2f} "
                    "(anti-TTS-overfitting invariant)."
                ),
            )
        )

    # Deduplication gate: Granary-RU + YODAS2-RU require original_audio_id deduplication.
    has_granary = bool(train_canonical_ids & {"espnet/yodas-granary", "nvidia/Granary"})
    has_yodas2 = "espnet/yodas2" in train_canonical_ids
    if has_granary and has_yodas2 and not require_dedup_flag:
        violations.append(
            LicenseViolation(
                severity="error",
                code="MISSING_YODAS_GRANARY_DEDUP",
                subject="espnet/yodas-granary+espnet/yodas2",
                message=(
                    "Mixing Granary-RU (espnet/yodas-granary or nvidia/Granary) with raw "
                    "espnet/yodas2 requires require_original_audio_id_dedup=True."
                ),
            )
        )

    # Warn if KSC2 and its derivatives are mixed together in ASR train.
    ksc2_family = train_canonical_ids & {
        "issai/Kazakh_Speech_Corpus_2",
        "govnejri/kazakh_speech_mfa_punctuation",
        "InflexionLab/ISSAI-KSC2-Structured",
        "issai/KazakhTTS2",
    }
    if len(ksc2_family) > 1:
        warnings.append(
            LicenseViolation(
                severity="warning",
                code="KSC2_FAMILY_DUPLICATION_RISK",
                subject=",".join(sorted(ksc2_family)),
                message=(
                    "Multiple KSC2-family datasets detected in train; select only one version "
                    "or deduplicate by audio/text hash."
                ),
            )
        )

    return LicenseAuditReport(
        passed=len(violations) == 0,
        policy_mode=mode,
        violations=tuple(violations),
        warnings=tuple(warnings),
        total_weight=round(total_train_weight, 6),
        synthetic_weight=round(synthetic_train_weight, 6),
        checked_datasets=tuple(checked_datasets),
        checked_models=tuple(checked_models),
    )


def load_and_validate_mix_yaml(path: Path | str) -> LicenseAuditReport:
    """Load a YAML data mix configuration safely and run ``validate_data_mix_config``."""
    yaml_path = Path(path).resolve()
    with yaml_path.open("r", encoding="utf-8") as fh:
        loaded = yaml.safe_load(fh)
    if not isinstance(loaded, Mapping):
        raise ValueError(f"YAML config at {yaml_path} must deserialize to a mapping.")
    return validate_data_mix_config(
        loaded,
        base_dir=yaml_path.parent,
        _visited={yaml_path},
    )
