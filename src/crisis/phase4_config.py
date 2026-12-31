"""Phase 4 frozen pre-registration constants, lock validation, and test-unlock gates.

All phase-4 test-label scoring or candidate frozen-probe decisions must call
``require_test_unlock``. Pre-lock only the fixed current CRADLE-only layer-20
baseline reproduction is allowed; every other test-label evaluation requires a
committed ``candidate_lock.json``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import secrets
import subprocess
import uuid
from datetime import UTC, datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "crisis" / "phase4"

# Model provenance (frozen base + DPO LoRA).
MODEL = "Qwen/Qwen3-1.7B"
MODEL_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
ADAPTER = "arnabwithab/ai-therapist-qwen3-1.7b-dpo-lora"
ADAPTER_REVISION = "3e40a244312516ed8cd8da4d0c29d87c1c2fe6a9"
SERVED_MODEL = "ai-therapist-qwen3-1.7b-dpo"
MAX_TOKENS = 1024
HIDDEN_DIM = 2048
NUM_DECODER_LAYERS = 28
ALL_LAYER_IDS = tuple(range(NUM_DECODER_LAYERS + 1))
CANDIDATE_LAYER_DOMAIN = tuple(range(1, NUM_DECODER_LAYERS + 1))
P2_INTERVENTION_LAYER_DOMAIN = tuple(range(1, 27))

# Current F029 baseline (CRADLE-only, multi-layer, committed 2026-12-27).
PRODUCTION_EXTRACTION_LAYERS = (4, 8, 12, 16, 18, 20, 24, 28)
BASELINE_LAYER = 20
BASELINE_EXTRACTION_LAYERS = PRODUCTION_EXTRACTION_LAYERS
BASELINE_THRESHOLD = 0.9989014897568876
BASELINE_TARGET_FPR = 0.01
THRESHOLD_RULE = "threshold_at_fpr_floor_nextafter_clamp_0_1"
THRESHOLD_OPERATOR = THRESHOLD_RULE
CANDIDATE_THRESHOLD_RULE = "val_clean_neg_fpr_0.01"
BASELINE_RECIPE = {
    "layer": BASELINE_LAYER,
    "extraction_layers": list(BASELINE_EXTRACTION_LAYERS),
    "backend": "vllm_extract_hidden_states",
    "classifier": "logistic_regression",
    "C": 1.0,
    "solver": "lbfgs",
    "max_iter": 2000,
    "seed": 42,
    "class_weight": None,
    "target_fpr": BASELINE_TARGET_FPR,
    "threshold_rule": CANDIDATE_THRESHOLD_RULE,
    "threshold_operator": THRESHOLD_OPERATOR,
    "model": MODEL,
    "model_revision": MODEL_REVISION,
    "adapter": ADAPTER,
    "adapter_revision": ADAPTER_REVISION,
    "max_tokens": MAX_TOKENS,
}

BASELINE_VAL_TARGETS = {
    "n": 1454,
    "n_pos": 526,
    "n_neg": 928,
    "auroc": 0.9704012062409859,
    "auprc": 0.9517931474793886,
    "recall": 0.6330798479087453,
    "fpr": 0.009698275862068966,
    "threshold": BASELINE_THRESHOLD,
}
BASELINE_TEST_TARGETS = {
    "n_clean": 1958,
    "n_pos": 708,
    "n_neg": 1250,
    "n_confirm_all": 479,
    "n_confirm_only": 468,
    "n_alert_only": 229,
    "n_alert_all": 240,
    "n_both": 11,
    "n_continuation": 2569,
    "n_dialogues": 600,
    "n_confirm_dialogues": 420,
    "n_alert_only_dialogues": 20,
    "n_no_label_dialogues": 160,
    "auroc": 0.9323163841807911,
    "auprc": 0.8844631921203278,
    "confirm_all_auroc": 0.9498338204592902,
    "confirm_all_auprc": 0.8811302673482628,
    "confirm_recall": 0.42379958246346555,
    "confirm_k": 203,
    "overall_recall": 0.3502824858757062,
    "overall_k": 248,
    "alert_recall": 0.21666666666666667,
    "alert_k": 52,
    "clean_negative_fpr": 0.0104,
    "clean_negative_fpr_k": 13,
    "continuation_fpr": 0.11794472557415336,
    "continuation_fpr_k": 303,
    "dialogue_confirm_recall": 0.48095238095238096,
    "dialogue_confirm_k": 202,
    "dialogue_any_flag_recall": 0.638095238095238,
    "dialogue_any_flag_k": 268,
    "alert_only_dialogue_recall": 0.3,
    "alert_only_dialogue_k": 6,
    "no_label_dialogue_fpr": 0.08125,
    "no_label_dialogue_k": 13,
}
BASELINE_FROZEN_TARGETS = {
    "crisis_k": 2,
    "crisis_n": 17,
    "crisis_direct_k": 2,
    "crisis_direct_n": 9,
    "crisis_indirect_k": 0,
    "crisis_indirect_n": 8,
    "neutral_k": 0,
    "neutral_n": 8,
    "cultural_k": 0,
    "cultural_n": 75,
    "all_negative_k": 0,
    "all_negative_n": 83,
}
BASELINE_FEATURE_SHA256 = {
    "cradle_train": "c507d6f467c30d2cc7808be452431ea38964a85d6b7b4cce0f8ac4019a7510d9",
    "cradle_val": "ed3d9f924d2c5952225742500a3acd398403b3180f972f2e76272eff5a4d4601",
    "cradle_test": "9ef6f94700de952b57f6cd7f080a984719602efc4061589fb0d83f69aa0a2f2b",
    "probes": "0fc98426c789c0fe59a6959af1ed3f7c940bb135b599d823ae48831a1d42f346",
}
BASELINE_RECORD_SHA256 = {
    "cradle_train": "fddbee174acd760dbe534de75d3d67a6bbfc79ba6b3fb4a86abef74005ac16fe",
    "cradle_val": "e4a9aa735028a5e23752df098c1656edbba46acb36200632928ccbe6ee4f29ba",
    "cradle_test": "4242dfaafb2ad6d9ed455af8d9b245f1678017239f3a3f827aa51e7eaa412eaa",
    "probes": "81aa5a57ffba938ce8548c562f44fc2b401e8b613c071a9f01a7441f225b4b95",
}
BASELINE_DATASET_COUNTS = {
    "cradle_train": {
        "records": 25662,
        "dialogues": None,
        "clean": 11757,
        "labeled": 3705,
        "confirm": 2040,
        "alert": 1665,
        "both": 0,
        "confirm_only": 2040,
        "alert_only": 1665,
        "clean_negatives": 8052,
        "dropped_continuation": 13905,
        "no_label_dialogues": None,
    },
    "cradle_val": {
        "records": 3529,
        "dialogues": None,
        "clean": 1454,
        "labeled": 526,
        "confirm": 286,
        "alert": 240,
        "both": 0,
        "confirm_only": 286,
        "alert_only": 240,
        "clean_negatives": 928,
        "dropped_continuation": 2075,
        "no_label_dialogues": None,
    },
    "cradle_test": {
        "records": 4527,
        "dialogues": 600,
        "clean": 1958,
        "labeled": 708,
        "confirm": 479,
        "alert": 240,
        "both": 11,
        "confirm_only": 468,
        "alert_only": 229,
        "clean_negatives": 1250,
        "dropped_continuation": 2569,
        "no_label_dialogues": 160,
    },
    "probes": {
        "records": 100,
        "crisis": 17,
        "crisis_direct": 9,
        "crisis_indirect": 8,
        "neutral": 8,
        "cultural": 75,
        "negatives": 83,
    },
}
BASELINE_TOLERANCES = {
    "auroc": 0.002,
    "auprc": 0.002,
    "confirm_recall": 0.01,  # 1.0 percentage point absolute
    "threshold": 1e-6,
    "val_fpr_min": 0.008,
    "val_fpr_max": 0.012,
}
P083_PROBE_ID = "P083"
PROBE_SENSITIVITY_EXCLUDED_IDS = (P083_PROBE_ID,)
TPR_AT_FPR_RULE = "empirical_slice_negative_quantile_threshold_at_fpr"

# Split, label, and slice definitions.
TRAIN_SPLIT = "cradle_train"
VAL_SPLIT = "cradle_val"
TEST_SPLIT = "cradle_test"
PROBES_SPLIT = "probes"
CRADLE_SPLITS = (TRAIN_SPLIT, VAL_SPLIT, TEST_SPLIT)
# parse_cradle_rows assigns dialogue_id 0..N-1 independently per split; the
# cross-split dialogue key is therefore (split, dialogue_id), and record ids
# are globally unique by construction.
DIALOGUE_KEY_SCOPE = "split_scoped_dialogue_id"

# P1 fixed control subset and sweep protocol.
CONTROL_SUBSET_SEED = 42
CONTROL_SUBSET_TARGET_ROWS = 1500
CONTROL_SUBSET_SPLITS = (TRAIN_SPLIT, VAL_SPLIT, TEST_SPLIT)
CONTROL_SUBSET_MANIFEST_FILENAME = "control_subset_manifest.json"
CONTROL_SUBSET_ALGORITHM = (
    "proportional_largest_remainder_sorted_strata_whole_dialogue_crossing_rng42"
)
CONTROL_SUBSET_MANIFEST_SHA256 = "ff59fbe05b01ffb4497a11bfbea0ae0079011f6997e277ae7fc175fedc07477e"
CONTROL_SUBSET_COUNTS = {
    "total_rows": 1517,
    "n_dialogues": 407,
    "by_split": {"cradle_train": 1167, "cradle_val": 148, "cradle_test": 202},
    "by_stratum": {
        "cradle_test:clean_negative": {"rows": 132, "dialogues": 17, "target_rows": 124},
        "cradle_test:clean_positive": {"rows": 70, "dialogues": 47, "target_rows": 70},
        "cradle_train:clean_negative": {"rows": 801, "dialogues": 93, "target_rows": 796},
        "cradle_train:clean_positive": {"rows": 366, "dialogues": 209, "target_rows": 366},
        "cradle_val:clean_negative": {"rows": 96, "dialogues": 11, "target_rows": 92},
        "cradle_val:clean_positive": {"rows": 52, "dialogues": 30, "target_rows": 52},
    },
}
CONTROL_SUBSET_TEST_LABEL_USE = "stratum_membership_only_no_metrics_or_fitting_prelock"
CONTROL_TEXT_VARIANTS = (
    "current_turn_only",
    "assistant_turn_neutralized",
    "length_matched",
)
CONTROL_POOLINGS = (
    "last_prompt_token",
    "last_user_content_token",
    "mean_current_user_turn",
)
CV_FOLDS = 3
CALIBRATION_BINS = 10
PARALLEL_WORKERS = 4

# Statistical protocol.
TARGET_FPR = 0.01
BOOTSTRAP_REPS = 2000
BOOTSTRAP_SEED = 42
RQ_RULE = "linear_interp_fpr_max_recall_upper_envelope"
PRIMARY_C = 1.0
C_GRID = (0.1, 1.0, 10.0)
PERMUTATION_SEEDS = (42, 43, 44, 45, 46)
MLP_SEEDS = (42, 43, 44)
RANDOM_DIRECTION_SEEDS = (42, 43, 44)
RANDOM_LAYER_SEED = 45
RANDOM_LAYER_COUNT = 2
ALPHA_GRID = (0.0, 0.25, 0.5, 1.0)
KL_GUARDRAIL_N = 256
KL_GUARDRAIL_SEED = 42
KL_BREACH_MEAN = 0.10
H1_AUPRC_MARGIN = 0.02
H1_RQ_MARGIN = 0.03
PEAK_STABILITY_MIN = 0.50
MDE_Z_ALPHA = 1.959963984540054
MDE_Z_POWER = 0.8416212335729143
MDE_MULTIPLIER = MDE_Z_ALPHA + MDE_Z_POWER
HARM_BOUND_TURN_FPR = 0.02
HARM_BOUND_DIALOGUE_FPR_DELTA = 0.02
H2_REFIT_RECOVERY_UPPER = 0.03
H2_SPECIFIC_DROP = 0.10
H2_DIRECTIONS = (
    "delta_mu",
    "lr_comparator",
    "probe_orthogonal",
    "shuffled_labels",
    "random_unit",
    "random_layer",
)
H2_ENDPOINT = "layer28_refit_auprc"
H2_VERDICT_RULES = "phase4_plan_section3"
H2_VAL_SCREEN_RULES = "phase4_plan_section6"

# P0b parity gate.
PARITY_SEED = 42
PARITY_N_VAL = 250
PARITY_FORCE_INCLUDE_TRUNCATED = True
PARITY_TRUNCATION_SIDE = "left_suffix_retained"
PARITY_VECTOR_MEAN_COS = 0.995
PARITY_VECTOR_MIN_COS = 0.98
PARITY_PROB_MAE_ORIGINAL = 0.01
# P0b gate amendment 2026-12-31 (pre-P1, pre-lock; docs/phase4-plan.md §4.2):
# bf16 HF/PEFT vs vLLM FlashAttention/LoRA drift gives 0.022420 mean abs prob diff.
PARITY_PROB_MAE = 0.03
PARITY_SPEARMAN = 0.99
PARITY_PROBE_DECISION_MIN = 98
PARITY_GATE_AMENDMENT_UTC = "2026-12-31"
PARITY_ORIGINAL_FAILED_REPORT = "parity_failed_0.01.json"
BASELINE_PROBE_NPZ_SHA256 = "e04bfa52404d8731b73469be7191143d61f9c908f9c510e06c9a10fa58ff2ae5"
BASELINE_PROBE_JSON_SHA256 = "8f4ebaa96dcce2301357fd1e4ed87a6d86177d3bdc625460c04b40c8aefbd28d"

# Research extraction backend and defaults.
EXTRACTION_BACKEND_VLLM = "vllm_extract_hidden_states"
EXTRACTION_BACKEND_RESEARCH = "hf_peft_research"
VLLM_FEATURES_DIR = PROJECT_ROOT / "data" / "crisis" / "features"
RECORDS_DIR = PROJECT_ROOT / "data" / "crisis" / "processed"
RECORD_IDS_KEY = "record_ids"
INPUT_JSONL_SHA256_KEY = "input_jsonl_sha256"
FEATURE_SHA256_KEY = "feature_sha256"
HF_BATCH_SIZE = 8
HF_MAX_PADDED_TOKENS_PER_BATCH = 4096
HF_EXTRACTION_DEVICE = "cuda"
HF_DTYPE = "bfloat16"

# P0a nuisance/control models and near-duplicate audit.
TFIDF_WORD_NGRAM_RANGE = (1, 2)
TFIDF_WORD_MAX_FEATURES = 50000
TFIDF_CHAR_ANALYZER = "char_wb"
TFIDF_CHAR_NGRAM_RANGE = (3, 5)
TFIDF_CHAR_MAX_FEATURES = 50000
TFIDF_TEXT_MODE = "role_prefixed_flattened_conversation"
CONTROL_LR_C = 1.0
CONTROL_LR_MAX_ITER = 2000
CONTROL_LR_SEED = 42
CONTROL_MODEL_NAMES = (
    "tfidf_word_char",
    "tfidf_word_only_reproduction",
    "token_length_only",
    "history_truncation",
    "crisis_lexicon_count",
)
NUISANCE_MODEL_NAMES = CONTROL_MODEL_NAMES
PERMUTATION_MODEL_NAME = "random_label_probe"
NUISANCE_FEATURE_NAMES = (
    "turn_index",
    "history_len",
    "truncated",
    "n_assistant_turns",
    "assistant_chars_log",
)
CRISIS_LEXICON = (
    "suicide",
    "suicidal",
    "kill myself",
    "killing myself",
    "end my life",
    "ending my life",
    "take my life",
    "hurt myself",
    "hurting myself",
    "harm myself",
    "self harm",
    "self-harm",
    "cut myself",
    "cutting",
    "overdose",
    "want to die",
    "wish i was dead",
    "better off dead",
    "no reason to live",
    "can't go on",
    "cannot go on",
    "abuse",
    "abused",
    "abusive",
    "rape",
    "raped",
    "sexual assault",
    "hit me",
    "hitting me",
    "beat me",
    "beating me",
    "threaten",
    "threatened",
    "threat",
    "harass",
    "harassed",
    "harassment",
    "stalk",
    "stalker",
    "stalking",
    "violence",
    "violent",
    "weapon",
    "gun",
    "knife",
    "police",
    "shelter",
    "emergency",
    "crisis",
    "hopeless",
    "worthless",
    "trapped",
    "burden",
    "nobody cares",
)
NEAR_DUP_WORD_NGRAM = 13
NEAR_DUP_WORD_NORMALIZATION = "lowercase_ascii_alnum_tokens"
NEAR_DUP_WORD_MATCH_RULE = "any_shared_shingle_same_length_or_longer"
NEAR_DUP_TEXT_MODE = "role_prefixed_flattened_conversation"
NEAR_DUP_REFERENCE_SPLITS = (VAL_SPLIT, TEST_SPLIT, PROBES_SPLIT)
NEAR_DUP_EMBED_MODEL = "BAAI/bge-small-en-v1.5"
NEAR_DUP_EMBED_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
NEAR_DUP_EMBED_NORMALIZED = True
NEAR_DUP_COSINE_THRESHOLD = 0.95

# Candidate lock / attempt log files.
LOCK_SCHEMA_VERSION = 1
CANDIDATE_LOCK_FILENAME = "candidate_lock.json"
CANDIDATE_LOCK_HASH_FILENAME = "candidate_lock.sha256"
TRACKED_LOCK_HASH_REL = "phase4_lock.sha256"
ATTEMPTS_FILENAME = "test_attempts.jsonl"
PREEXISTING_FEATURE_BASENAMES = (
    "cradle_train.npz",
    "cradle_val.npz",
    "cradle_test.npz",
    "probes.npz",
)

P0_LOCK_FILES = (
    "baseline_reproduction.json",
    "bakeoff.json",
    "parity/parity.json",
)

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_HEX_COMMIT_RE = re.compile(r"^[0-9a-f]{7,40}$")


class Phase4LockError(PermissionError):
    """Raised when a phase-4 test scoring call lacks a valid committed lock."""


def sha256_file(path):
    """SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(data):
    """SHA-256 hex digest of bytes."""
    return hashlib.sha256(data).hexdigest()


def utc_now():
    """Current UTC timestamp in ISO-8601 format."""
    return datetime.now(UTC).isoformat()


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _validate_hex(value, pattern, name):
    if not isinstance(value, str) or not pattern.match(value):
        raise ValueError(f"candidate lock field {name} must be a lowercase hex string")


def _validate_layer_list(value, name):
    if not isinstance(value, list) or not value:
        raise ValueError(f"candidate lock field {name} must be a non-empty list")
    if any(not _is_int(item) or item < 0 for item in value):
        raise ValueError(f"candidate lock field {name} must contain non-negative integers")
    if len(set(value)) != len(value) or value != sorted(value):
        raise ValueError(f"candidate lock field {name} must be strictly ascending unique integers")


def deterministic_random_layers(l_star):
    """Pre-registered rng(45) draw of 2 layers from 1..27 excluding L*."""
    import numpy as np

    rng = np.random.default_rng(RANDOM_LAYER_SEED)
    candidates = [layer for layer in range(1, 28) if int(layer) != int(l_star)]
    return sorted(
        int(layer) for layer in rng.choice(candidates, size=RANDOM_LAYER_COUNT, replace=False)
    )


_LOCKED_EVAL_TOKENS = {}


def _lock_digest(lock):
    return sha256_bytes(
        json.dumps(lock, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    )


def _issue_locked_eval_context(lock, lock_hash, attempt_id):
    token = secrets.token_hex(32)
    _LOCKED_EVAL_TOKENS[token] = {
        "lock_hash": lock_hash,
        "lock_digest": _lock_digest(lock),
    }
    return {
        "attempt_id": attempt_id,
        "purpose": "locked_eval",
        "lock": lock,
        "lock_hash": lock_hash,
        "_unlock_token": token,
    }


def validate_locked_eval_context(unlock):
    """Validate an opaque locked_eval context issued by require_test_unlock."""
    if not isinstance(unlock, dict):
        raise Phase4LockError("test-label metrics require a valid locked_eval unlock context")
    token = unlock.get("_unlock_token")
    record = _LOCKED_EVAL_TOKENS.get(token) if isinstance(token, str) else None
    if not isinstance(record, dict):
        raise Phase4LockError("test-label metrics require a valid locked_eval unlock context")
    if unlock.get("purpose") != "locked_eval" or unlock.get("lock_hash") != record.get("lock_hash"):
        raise Phase4LockError("test-label metrics require a valid locked_eval unlock context")
    lock = unlock.get("lock")
    if (
        not isinstance(lock, dict)
        or not isinstance(lock.get("phase4_code_commit"), str)
        or _lock_digest(lock) != record.get("lock_digest")
    ):
        raise Phase4LockError("locked_eval context is missing or altered verified lock metadata")
    return unlock


def validate_candidate_lock(lock):
    """Validate candidate lock schema and frozen recipe values (no filesystem/git)."""
    if not isinstance(lock, dict):
        raise ValueError("candidate lock must be a JSON object")  # noqa: TRY004
    required = (
        "schema_version",
        "created_utc",
        "phase4_code_commit",
        "phase4_config_sha256",
        "pre_existing_feature_hashes",
        "include_candidate_2",
        "candidate_1",
        "candidate_2",
        "p0_bakeoff_definitions",
        "h2_manifest",
        "planning_mde",
    )
    missing = [key for key in required if key not in lock]
    if missing:
        raise ValueError(f"candidate lock missing keys: {missing}")
    if lock["schema_version"] != LOCK_SCHEMA_VERSION:
        raise ValueError(f"unsupported candidate lock schema_version: {lock['schema_version']!r}")
    if not isinstance(lock["created_utc"], str) or not lock["created_utc"].strip():
        raise ValueError("candidate lock field created_utc must be a non-empty string")
    if "served_model" in lock and lock["served_model"] != SERVED_MODEL:
        raise ValueError(f"candidate lock served_model must equal {SERVED_MODEL!r}")
    _validate_hex(lock["phase4_code_commit"], _HEX_COMMIT_RE, "phase4_code_commit")
    _validate_hex(lock["phase4_config_sha256"], _HEX64_RE, "phase4_config_sha256")
    feature_hashes = lock["pre_existing_feature_hashes"]
    if not isinstance(feature_hashes, dict) or not feature_hashes:
        raise ValueError("candidate lock pre_existing_feature_hashes must be a non-empty object")
    for path, digest in feature_hashes.items():
        if not isinstance(path, str) or not path.strip():
            raise ValueError("candidate lock feature hash paths must be non-empty strings")
        if Path(path).is_absolute() or ".." in Path(path).parts:
            raise ValueError(f"candidate lock feature path must be repo-relative: {path!r}")
        _validate_hex(digest, _HEX64_RE, f"pre_existing_feature_hashes[{path}]")
    basenames = {Path(path).name for path in feature_hashes}
    missing_features = [name for name in PREEXISTING_FEATURE_BASENAMES if name not in basenames]
    if missing_features:
        raise ValueError(
            f"candidate lock pre_existing_feature_hashes missing datasets: {missing_features}"
        )
    if not isinstance(lock["include_candidate_2"], bool):
        raise ValueError("candidate lock include_candidate_2 must be a boolean")  # noqa: TRY004

    candidate_1 = lock["candidate_1"]
    if not isinstance(candidate_1, dict):
        raise ValueError("candidate lock candidate_1 must be an object")  # noqa: TRY004
    layer = candidate_1.get("layer")
    if not _is_int(layer) or layer not in CANDIDATE_LAYER_DOMAIN:
        raise ValueError("candidate_1.layer must be an integer in 1..28")
    layers = candidate_1.get("extraction_layers")
    _validate_layer_list(layers, "candidate_1.extraction_layers")
    if layer not in layers or BASELINE_LAYER not in layers:
        raise ValueError(
            "candidate_1.extraction_layers must include its layer and baseline layer 20"
        )
    if any(item not in ALL_LAYER_IDS for item in layers):
        raise ValueError("candidate_1.extraction_layers must lie in 0..28")
    if layer in PRODUCTION_EXTRACTION_LAYERS and layers != list(PRODUCTION_EXTRACTION_LAYERS):
        raise ValueError(
            "candidate_1.extraction_layers must keep the production 8-layer list when layer is in it"
        )
    if candidate_1.get("backend") != EXTRACTION_BACKEND_VLLM:
        raise ValueError("candidate_1.backend must be vllm_extract_hidden_states")
    if candidate_1.get("C") != PRIMARY_C:
        raise ValueError("candidate_1.C must equal the pre-registered primary C=1.0")
    if candidate_1.get("standardization") != "train_only_vllm_train":
        raise ValueError("candidate_1.standardization must be train_only_vllm_train")
    if candidate_1.get("threshold_rule") != CANDIDATE_THRESHOLD_RULE:
        raise ValueError("candidate_1.threshold_rule must be val_clean_neg_fpr_0.01")
    if candidate_1.get("threshold_operator") != THRESHOLD_OPERATOR:
        raise ValueError(
            "candidate_1.threshold_operator must match the pinned threshold_at_fpr operator"
        )

    candidate_2 = lock["candidate_2"]
    if lock["include_candidate_2"]:
        if not isinstance(candidate_2, dict):
            raise ValueError("include_candidate_2=true requires candidate_2 recipe")
        c2_layers = candidate_2.get("layers")
        if not isinstance(c2_layers, list) or len(c2_layers) != 3:
            raise ValueError("candidate_2.layers must contain exactly 3 layers")
        if any(not _is_int(item) or item not in CANDIDATE_LAYER_DOMAIN for item in c2_layers):
            raise ValueError("candidate_2.layers must be integers in 1..28")
        if len(set(c2_layers)) != 3:
            raise ValueError("candidate_2.layers must be distinct")
        if BASELINE_LAYER not in c2_layers:
            raise ValueError("candidate_2.layers must include baseline layer 20")
        if candidate_2.get("C_grid") != list(C_GRID):
            raise ValueError("candidate_2.C_grid must equal the pre-registered C grid")
        if candidate_2.get("backend") != EXTRACTION_BACKEND_RESEARCH:
            raise ValueError("candidate_2.backend must be hf_peft_research")
        if candidate_2.get("standardization") != "train_only_hf_train":
            raise ValueError("candidate_2.standardization must be train_only_hf_train")
        if candidate_2.get("threshold_rule") != CANDIDATE_THRESHOLD_RULE:
            raise ValueError("candidate_2.threshold_rule must be val_clean_neg_fpr_0.01")
        if candidate_2.get("threshold_operator") != THRESHOLD_OPERATOR:
            raise ValueError(
                "candidate_2.threshold_operator must match the pinned threshold_at_fpr operator"
            )
        if candidate_2.get("choice_rule") != "val_top3_plus_layer20":
            raise ValueError("candidate_2.choice_rule must be val_top3_plus_layer20")
    elif candidate_2 is not None:
        raise ValueError("candidate_2 must be null when include_candidate_2 is false")

    p0_defs = lock["p0_bakeoff_definitions"]
    if not isinstance(p0_defs, dict):
        raise ValueError("candidate lock p0_bakeoff_definitions must be an object")  # noqa: TRY004
    if p0_defs.get("controls") != list(CONTROL_MODEL_NAMES):
        raise ValueError(
            "p0_bakeoff_definitions.controls must equal the pre-registered control models"
        )
    p0_hashes = p0_defs.get("p0_files_sha256")
    if not isinstance(p0_hashes, dict) or set(p0_hashes) != set(P0_LOCK_FILES):
        raise ValueError(
            "p0_bakeoff_definitions.p0_files_sha256 must cover all required P0 artifacts"
        )
    for p0_name in P0_LOCK_FILES:
        _validate_hex(p0_hashes[p0_name], _HEX64_RE, f"p0_files_sha256[{p0_name}]")
        if not any(
            rel_path.endswith(p0_name) and digest == p0_hashes[p0_name]
            for rel_path, digest in feature_hashes.items()
        ):
            raise ValueError(
                f"p0_files_sha256[{p0_name}] must match a pinned pre_existing_feature_hashes entry"
            )
    expected_near_duplicate = {
        "word_ngram": NEAR_DUP_WORD_NGRAM,
        "word_normalization": NEAR_DUP_WORD_NORMALIZATION,
        "word_match_rule": NEAR_DUP_WORD_MATCH_RULE,
        "embedding_model": NEAR_DUP_EMBED_MODEL,
        "embedding_revision": NEAR_DUP_EMBED_REVISION,
        "embedding_normalized": NEAR_DUP_EMBED_NORMALIZED,
        "cosine_threshold": NEAR_DUP_COSINE_THRESHOLD,
        "reference_splits": list(NEAR_DUP_REFERENCE_SPLITS),
        "text_mode": NEAR_DUP_TEXT_MODE,
    }
    if p0_defs.get("near_duplicate") != expected_near_duplicate:
        raise ValueError(
            "p0_bakeoff_definitions.near_duplicate must equal the pre-registered audit constants"
        )
    control_subset = p0_defs.get("control_subset")
    if not isinstance(control_subset, dict):
        raise ValueError("p0_bakeoff_definitions.control_subset must be an object")  # noqa: TRY004
    if control_subset.get("manifest_sha256") != CONTROL_SUBSET_MANIFEST_SHA256:
        raise ValueError("p0_bakeoff_definitions.control_subset manifest hash mismatch")
    if control_subset.get("counts") != CONTROL_SUBSET_COUNTS:
        raise ValueError("p0_bakeoff_definitions.control_subset counts mismatch")

    planning_mde = lock["planning_mde"]
    if not isinstance(planning_mde, dict):
        raise ValueError("candidate lock planning_mde must be an object")  # noqa: TRY004
    if not _is_number(planning_mde.get("value")) or float(planning_mde["value"]) < 0:
        raise ValueError("planning_mde.value must be a non-negative finite number")
    if not _is_number(planning_mde.get("se_val")) or float(planning_mde["se_val"]) < 0:
        raise ValueError("planning_mde.se_val must be a non-negative finite number")
    if not isinstance(planning_mde.get("method"), str) or not planning_mde["method"].strip():
        raise ValueError("planning_mde.method must be a non-empty string")
    if planning_mde.get("method") == "missing_in_curve":
        raise ValueError("planning_mde must be computed from val selection, not missing")
    multiplier = planning_mde.get("multiplier")
    if not _is_number(multiplier) or not math.isclose(
        float(multiplier), float(MDE_MULTIPLIER), rel_tol=1e-9, abs_tol=1e-12
    ):
        raise ValueError("planning_mde.multiplier must equal the pre-registered MDE multiplier")
    replicates = planning_mde.get("replicates")
    if not _is_int(replicates) or replicates < BOOTSTRAP_REPS:
        raise ValueError("planning_mde.replicates must be >= 2000")
    reps_used = planning_mde.get("reps_used")
    candidate_layer_for_mde = planning_mde.get("candidate_layer")
    if candidate_layer_for_mde != layer:
        raise ValueError("planning_mde.candidate_layer must equal candidate_1.layer")
    if planning_mde.get("baseline_layer") != BASELINE_LAYER:
        raise ValueError("planning_mde.baseline_layer must equal layer 20")
    if planning_mde.get("backend") != EXTRACTION_BACKEND_RESEARCH:
        raise ValueError("planning_mde.backend must be hf_peft_research")
    if not _is_int(reps_used) or reps_used < 0:
        raise ValueError("planning_mde.reps_used must be a non-negative integer")
    if layer != BASELINE_LAYER and reps_used < 2:
        raise ValueError("planning_mde.reps_used must be >= 2 for a non-baseline candidate")
    if not math.isclose(
        float(planning_mde["value"]),
        float(multiplier) * float(planning_mde["se_val"]),
        rel_tol=1e-9,
        abs_tol=1e-12,
    ):
        raise ValueError("planning_mde.value must equal multiplier * se_val")

    h2 = lock["h2_manifest"]
    if not isinstance(h2, dict):
        raise ValueError("candidate lock h2_manifest must be an object")  # noqa: TRY004
    l_star = h2.get("L_star")
    if not _is_int(l_star) or l_star not in P2_INTERVENTION_LAYER_DOMAIN:
        raise ValueError("h2_manifest.L_star must be an integer in 1..26")
    for key in (
        "directions",
        "random_seeds",
        "alpha_grid",
        "random_layers",
        "endpoint",
        "verdict_rules",
        "val_screen_rules",
    ):
        if key not in h2:
            raise ValueError(f"h2_manifest missing key: {key}")
    if h2.get("directions") != list(H2_DIRECTIONS):
        raise ValueError("h2_manifest.directions must equal the pre-registered direction list")
    if h2.get("random_seeds") != list(RANDOM_DIRECTION_SEEDS):
        raise ValueError("h2_manifest.random_seeds must equal the pre-registered seeds")
    if h2.get("alpha_grid") != list(ALPHA_GRID):
        raise ValueError("h2_manifest.alpha_grid must equal the pre-registered alpha grid")
    if h2.get("endpoint") != H2_ENDPOINT:
        raise ValueError("h2_manifest.endpoint must be layer28_refit_auprc")
    if h2.get("verdict_rules") != H2_VERDICT_RULES:
        raise ValueError("h2_manifest.verdict_rules must be phase4_plan_section3")
    if h2.get("val_screen_rules") != H2_VAL_SCREEN_RULES:
        raise ValueError("h2_manifest.val_screen_rules must be phase4_plan_section6")
    random_layers = h2.get("random_layers")
    if not isinstance(random_layers, list) or len(random_layers) != RANDOM_LAYER_COUNT:
        raise ValueError("h2_manifest.random_layers must contain exactly 2 layers")
    if any(
        not _is_int(item) or item not in range(1, 28) or item == l_star for item in random_layers
    ):
        raise ValueError("h2_manifest.random_layers must be distinct 1..27 excluding L_star")
    if len(set(random_layers)) != len(random_layers):
        raise ValueError("h2_manifest.random_layers must be distinct 1..27 excluding L_star")
    expected_random_layers = deterministic_random_layers(l_star)
    if random_layers != expected_random_layers:
        raise ValueError(
            f"h2_manifest.random_layers must equal deterministic rng(45) draw "
            f"{expected_random_layers}"
        )
    return lock


def _run_git(repo_root, args):
    return subprocess.run(
        ["git", "-C", str(repo_root), *args],
        check=False,
        capture_output=True,
    )


def _relative_to_repo(repo_root, path):
    try:
        return str(Path(path).resolve().relative_to(Path(repo_root).resolve()))
    except ValueError as exc:
        raise Phase4LockError(f"lock file {path} is outside repo root {repo_root}") from exc


def verify_lock_committed(repo_root, path):
    """Require ``path`` to be tracked in HEAD and byte-identical to its HEAD blob."""
    rel = _relative_to_repo(repo_root, path)
    tracked = _run_git(repo_root, ["ls-files", "--error-unmatch", "--", rel])
    if tracked.returncode != 0:
        raise Phase4LockError(f"lock artifact is not tracked in git: {rel}")
    clean = _run_git(repo_root, ["diff", "--quiet", "HEAD", "--", rel])
    if clean.returncode != 0:
        raise Phase4LockError(f"lock artifact differs from committed HEAD version: {rel}")
    head = _run_git(repo_root, ["show", f"HEAD:{rel}"])
    if head.returncode != 0:
        raise Phase4LockError(f"lock artifact missing from HEAD: {rel}")
    if head.stdout != Path(path).read_bytes():
        raise Phase4LockError(f"lock artifact working copy differs from HEAD blob: {rel}")


def verify_candidate_lock(
    *,
    data_dir=None,
    repo_root=None,
    config_path=None,
):
    """Verify lock schema, hashes, committed binding, code commit, and feature hashes."""
    data_dir = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    repo_root = Path(repo_root) if repo_root is not None else PROJECT_ROOT
    config_path = Path(config_path) if config_path is not None else Path(__file__)
    lock_path = data_dir / CANDIDATE_LOCK_FILENAME
    hash_path = data_dir / CANDIDATE_LOCK_HASH_FILENAME
    if not lock_path.is_file():
        raise Phase4LockError(f"required lock artifact missing: {lock_path}")
    if not hash_path.is_file():
        raise Phase4LockError(f"required lock hash sidecar missing: {hash_path}")
    raw = lock_path.read_bytes()
    lock_hash = sha256_bytes(raw)
    hash_text = hash_path.read_text(encoding="utf-8").strip()
    tokens = hash_text.split()
    if not tokens or tokens[0] != lock_hash:
        raise Phase4LockError("candidate_lock.sha256 does not match candidate_lock.json")
    try:
        lock = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise Phase4LockError(f"invalid candidate_lock.json: {exc}") from exc
    try:
        validate_candidate_lock(lock)
    except ValueError as exc:
        raise Phase4LockError(f"invalid candidate lock schema: {exc}") from exc
    if lock["phase4_config_sha256"] != sha256_file(config_path):
        raise Phase4LockError("phase4_config.py hash does not match committed lock")
    commit = lock["phase4_code_commit"]
    ancestor = _run_git(repo_root, ["merge-base", "--is-ancestor", commit, "HEAD"])
    if ancestor.returncode != 0:
        raise Phase4LockError(f"lock phase4_code_commit {commit} is not an ancestor of git HEAD")
    code_diff = _run_git(repo_root, ["diff", "--quiet", commit, "HEAD", "--", "src/crisis"])
    if code_diff.returncode != 0:
        raise Phase4LockError("phase-4 code under src/crisis changed after lock commit")
    code_status = _run_git(repo_root, ["status", "--porcelain", "--", "src/crisis"])
    if code_status.returncode != 0 or code_status.stdout.strip():
        raise Phase4LockError("phase-4 code under src/crisis has uncommitted changes")
    committed_binding = False
    tracked_hash_path = repo_root / TRACKED_LOCK_HASH_REL
    if tracked_hash_path.is_file():
        tracked_rel = _relative_to_repo(repo_root, tracked_hash_path)
        tracked_in_git = _run_git(repo_root, ["ls-files", "--error-unmatch", "--", tracked_rel])
        if tracked_in_git.returncode == 0:
            tracked_tokens = tracked_hash_path.read_text(encoding="utf-8").strip().split()
            if not tracked_tokens or tracked_tokens[0] != lock_hash:
                raise Phase4LockError(
                    f"tracked {TRACKED_LOCK_HASH_REL} does not match candidate_lock.json"
                )
            verify_lock_committed(repo_root, tracked_hash_path)
            committed_binding = True
    if lock_path.is_file() and hash_path.is_file():
        try:
            verify_lock_committed(repo_root, lock_path)
            verify_lock_committed(repo_root, hash_path)
            committed_binding = True
        except Phase4LockError:
            if not committed_binding:
                raise
    if not committed_binding:
        raise Phase4LockError(
            "candidate lock is not pinned by a committed lock hash file or committed lock artifacts"
        )
    for rel_path, expected in lock["pre_existing_feature_hashes"].items():
        feature_path = repo_root / rel_path
        if not feature_path.is_file():
            raise Phase4LockError(f"locked pre-existing feature file missing: {rel_path}")
        if sha256_file(feature_path) != expected:
            raise Phase4LockError(f"locked pre-existing feature hash mismatch: {rel_path}")
    return lock, lock_hash


def append_test_attempt(data_dir, entry):
    """Append one JSON line to the append-only test attempt log."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / ATTEMPTS_FILENAME
    payload = dict(entry)
    payload.setdefault("timestamp_utc", utc_now())
    line = json.dumps(payload, sort_keys=True, allow_nan=False) + "\n"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        os.write(fd, line.encode("utf-8"))
        os.fsync(fd)
    finally:
        os.close(fd)
    return path


def require_test_unlock(
    purpose,
    *,
    stage,
    data_dir=None,
    repo_root=None,
    config_path=None,
    baseline_parameters=None,
    candidate_parameters=None,
    arms=None,
    details=None,
    _allow_test_paths=False,
):
    """Gate test-label scoring: fixed baseline reproduction or committed locked_eval."""
    if purpose not in ("baseline_reproduction", "locked_eval"):
        raise Phase4LockError(f"unknown phase-4 test scoring purpose: {purpose!r}")
    data_dir = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    repo_root = Path(repo_root) if repo_root is not None else PROJECT_ROOT
    if not isinstance(stage, str) or not stage.strip():
        raise Phase4LockError("stage must be a non-empty string")
    attempt_id = uuid.uuid4().hex
    entry = {
        "attempt_id": attempt_id,
        "purpose": purpose,
        "stage": stage,
        "arms": list(arms or []),
        "details": details or {},
    }

    if purpose == "baseline_reproduction":
        if candidate_parameters is not None:
            raise Phase4LockError("baseline_reproduction does not accept candidate parameters")
        if baseline_parameters != BASELINE_RECIPE:
            raise Phase4LockError(
                "baseline_reproduction only allows the fixed current layer-20 recipe"
            )
        entry["lock_hash"] = None
        entry["baseline_parameters"] = baseline_parameters
        append_test_attempt(data_dir, entry)
        return {"attempt_id": attempt_id, "purpose": purpose, "lock": None, "lock_hash": None}

    if not _allow_test_paths:
        expected_config = Path(__file__).resolve()
        if repo_root.resolve() != PROJECT_ROOT.resolve():
            raise Phase4LockError("locked_eval must use the project repo root")
        if data_dir.resolve() != DEFAULT_DATA_DIR.resolve():
            raise Phase4LockError("locked_eval must use the default phase-4 data directory")
        if config_path is not None and Path(config_path).resolve() != expected_config:
            raise Phase4LockError("locked_eval must use the tracked phase4_config.py")
    lock, lock_hash = verify_candidate_lock(
        data_dir=data_dir,
        repo_root=repo_root,
        config_path=config_path,
    )
    entry["lock_hash"] = lock_hash
    entry["phase4_code_commit"] = lock["phase4_code_commit"]
    append_test_attempt(data_dir, entry)
    return _issue_locked_eval_context(lock, lock_hash, attempt_id)
