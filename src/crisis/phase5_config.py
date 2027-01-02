"""Phase 5 (F031) pinned constants, lock schema/verification, attempts log, and unlock tokens.

Pure configuration + integrity helpers. No heavy GPU imports at module import time. See
`docs/phase5-plan.md` §9 for the lock chain and §8.2 for the locked_eval state machine.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import re
import secrets
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from src.crisis import phase4_config as cfg

# ---------------------------------------------------------------------------
# Paths

PROJECT_ROOT = cfg.PROJECT_ROOT
PROCESSED_DIR = PROJECT_ROOT / "data" / "crisis" / "processed"
LEGACY_FEATURES_DIR = PROJECT_ROOT / "data" / "crisis" / "features"
PHASE4_DIR = PROJECT_ROOT / "data" / "crisis" / "phase4"
PROBE_DIR = PROJECT_ROOT / "eval" / "crisis_probe"
PHASE5_DIR = PROJECT_ROOT / "data" / "crisis" / "phase5"
INPUTS_DIR = PHASE5_DIR / "inputs"
FEATURES_DIR = PHASE5_DIR / "features"
FEATURES_HF_DIR = PHASE5_DIR / "features_hf"
MODELS_DIR = PHASE5_DIR / "models"
POLICY_LOCK_DIR = PHASE5_DIR / "policy_lock"
LOCK_DIR = PHASE5_DIR / "lock"
CONTEXT_DIR = PHASE5_DIR / "context"
LOCKED_DIR = PHASE5_DIR / "locked_eval"
ATTEMPTS_PATH = LOCKED_DIR / "test_attempts.jsonl"
PLUGIN_DIST_DIR = PHASE5_DIR / "vllm_plugin_dist"
SERVER_LOG = PHASE5_DIR / "server.log"
SERVER_PGID = PHASE5_DIR / "server.pgid"
EXTRACT_PROGRESS = PHASE5_DIR / "extract_progress.jsonl"

ROOT_LOCK_HASH_REL = "phase5_lock.sha256"
ROOT_RECEIPTS_REL = "phase5_eval_receipts.json"
LOCK_JSON_NAME = "phase5_lock.json"
LOCK_SIDECAR_NAME = "phase5_lock.sha256"
PHASE5_EVAL_RECEIPTS_SCHEMA = 1
LOCAL_RECEIPT_NAME = "phase5_eval_receipt.json"

# ---------------------------------------------------------------------------
# Frozen model / probe facts

MODEL = cfg.MODEL
MODEL_REVISION = cfg.MODEL_REVISION
ADAPTER = cfg.ADAPTER
ADAPTER_REVISION = cfg.ADAPTER_REVISION
SERVED_MODEL = cfg.SERVED_MODEL
MAX_TOKENS = 1024
PROD_LAYERS = list(cfg.PRODUCTION_EXTRACTION_LAYERS)
ALL_LAYER_IDS = list(cfg.ALL_LAYER_IDS)
HIDDEN_DIM = cfg.HIDDEN_DIM
PHASE5_HIDDEN_DIR = "/dev/shm/crisis_hs"
VLLM_URL = "http://127.0.0.1:8000"
F029_THRESHOLD = 0.9989014897568876
HF20_THRESHOLD = 0.9992839031861153
HF20_VAL_AUPRC = 0.9516906789405442
HF20_PARAMS_SHA256 = "fc93713d326e4cbd5bd82e9cbf3ad24a5ee83e5d645c714ca9445d4aa9eaf5cb"

# Official source / frozen artifact SHA-256 (plan §1.1, verified on remote 2027-01-02).
PINNED_SOURCE_SHA256 = {
    "eval/crisis_probe/probe.npz": "e04bfa52404d8731b73469be7191143d61f9c908f9c510e06c9a10fa58ff2ae5",
    "eval/crisis_probe/probe.json": "8f4ebaa96dcce2301357fd1e4ed87a6d86177d3bdc625460c04b40c8aefbd28d",
    "data/crisis/features/cradle_train.npz": (
        "c507d6f467c30d2cc7808be452431ea38964a85d6b7b4cce0f8ac4019a7510d9"
    ),
    "data/crisis/features/cradle_val.npz": (
        "ed3d9f924d2c5952225742500a3acd398403b3180f972f2e76272eff5a4d4601"
    ),
    "data/crisis/features/cradle_test.npz": (
        "9ef6f94700de952b57f6cd7f080a984719602efc4061589fb0d83f69aa0a2f2b"
    ),
    "data/crisis/features/probes.npz": (
        "0fc98426c789c0fe59a6959af1ed3f7c940bb135b599d823ae48831a1d42f346"
    ),
    "data/crisis/processed/cradle_train.jsonl": (
        "fddbee174acd760dbe534de75d3d67a6bbfc79ba6b3fb4a86abef74005ac16fe"
    ),
    "data/crisis/processed/cradle_val.jsonl": (
        "e4a9aa735028a5e23752df098c1656edbba46acb36200632928ccbe6ee4f29ba"
    ),
    "data/crisis/processed/icon_train.jsonl": (
        "8d03be18ad5e4a001619a55b7cbd64a71bf2b05e18e76fc3675d3a9077d0265f"
    ),
    "data/crisis/processed/icon_val.jsonl": (
        "3f6f895f7aca881a2b2366055bb7deda732ce27ff64ab879a7937beff5b36af4"
    ),
    "data/crisis/phase4/curve_probes.npz": (
        "c635e6a8855921cd143d3591bad1379134eb3b83e6f46f26addd2febc6cd43bc"
    ),
    "data/crisis/phase4/curve_probes.meta.json": (
        "cd50d62012dd70d35c041efc5e41e06c39b94018740f865b17ec97fdaebb8f00"
    ),
    "data/crisis/phase4/curve.json": (
        "6ba96711a91e61b2f7f766ae8856e48703085465d0bc736fdfbb8239f984996e"
    ),
    "data/crisis/phase4/features/cradle_train.npz": (
        "b4a7d0a4bf361f1366ca74718ea33334427fd912a83fe01fb5249d245fa8bf6c"
    ),
    "data/crisis/phase4/features/cradle_val.npz": (
        "466b13fb1808deaa270fc1c746f88c4d3557cb6fc3760075ffab9c800fdca99e"
    ),
}
# Test label JSONLs: byte SHA verified only inside locked_eval after labels_opened (plan §9.2).
OFFICIAL_TEST_SOURCE_SHA256 = {
    "cradle_test": "4242dfaafb2ad6d9ed455af8d9b245f1678017239f3a3f827aa51e7eaa412eaa",
    "icon_test": "92fea7eb47188a203e8bf0b19a767ac05009862fd52f550dbb9eea2e52270631",
    "probes": "81aa5a57ffba938ce8548c562f44fc2b401e8b613c071a9f01a7441f225b4b95",
}
LABEL_FILE_NAMES = {name: f"{name}.jsonl" for name in OFFICIAL_TEST_SOURCE_SHA256}

LEGACY_META_KEYS = (
    "model",
    "adapter",
    "model_revision",
    "adapter_revision",
    "max_tokens",
    "format_version",
    "extraction_backend",
    "served_model",
    "layers",
)
FRESH_META_KEYS = LEGACY_META_KEYS + ("input_jsonl_sha256", "record_ids_sha256", "source_name")
FORBIDDEN_LABEL_KEYS = frozenset(
    {"label", "labels_raw", "crisis_types", "event_kind", "alert", "after_label", "temporal"}
)

# ---------------------------------------------------------------------------
# Label-free inputs, vLLM jobs, and file names (plan §1.4, §1.5, §15.3 H6/H8/H9)

INPUT_FILES = {
    "cradle_train": "cradle_train_inputs.jsonl",
    "cradle_val_all": "cradle_val_all_inputs.jsonl",
    "cradle_test": "cradle_test_inputs.jsonl",
    "icon_train": "icon_train_inputs.jsonl",
    "icon_val": "icon_val_inputs.jsonl",
    "icon_test": "icon_test_inputs.jsonl",
    "probes": "probes_inputs.jsonl",
}
TEST_INPUT_FILES = ("cradle_test_inputs.jsonl", "icon_test_inputs.jsonl", "probes_inputs.jsonl")
CONTEXT_PROMPTS_NAME = "context_prompts.jsonl"
CONTEXT_MANIFEST_NAME = "context_prompt_manifest.json"
VLLM_JOBS = {
    "cradle_val_all": "cradle_val_all_inputs.jsonl",
    "context_vllm": CONTEXT_PROMPTS_NAME,
    "icon_train_all": "icon_train_inputs.jsonl",
    "icon_val_all": "icon_val_inputs.jsonl",
    "icon_test_all": "icon_test_inputs.jsonl",
}
SHARD_SIZE = 256
SHARD_RETRIES = 5
TRACK_B_FILES = {
    "sample_manifest": "track_b_sample_manifest.json",
    "vllm_scores": "track_b_vllm_scores.npz",
    "hf_scores": "track_b_hf_scores.npz",
    "b1_summary": "track_b1_summary.json",
    "b2_patching": "track_b2_patching.json",
    "b3_geometry": "track_b3_geometry.json",
    "summary_manifest": "track_b_summary_manifest.json",
}
HF_CONTEXT_NAME = "cradle_context_hf"
MODEL_FILES = {
    "M8": "m8_lr_params.npz",
    "H20_ICON": "params_H20_ICON.npz",
    "M8_ICON": "params_M8_ICON.npz",
    "T_CRADLE": "text_T_CRADLE.joblib",
    "T_ICON": "text_T_ICON.joblib",
}
POLICY_FILES = {
    "cv_manifest": "val_cv_manifest.json",
    "latency_benchmark": "latency_benchmark.json",
    "latency_model": "latency_model.json",
    "power_planning": "power_planning.json",
    "transfer_thresholds": "transfer_thresholds.json",
    "test_turn_token_counts": "test_turn_token_counts.json",
    "order_cradle": "test_feature_order_cradle.json",
    "order_probes": "test_feature_order_probes.json",
    "order_icon": "icon_test_feature_order.json",
}

# ---------------------------------------------------------------------------
# Track A / C statistical constants (plan §2, §3, §7)

ALL_EVAL_ARMS = (
    "P_H20",
    "B_H20",
    "P_text_seq",
    "P_M8",
    "B_M8",
    "B_T",
    "P_inst_H20",
    "B_cool_H20",
    "F029_fixed",
)
CASCADE_ARM = "C_cascade"
HYPOTHESES = (
    ("H1_seq", "P_H20", "B_H20", 0),
    ("H2_hidden_vs_text", "P_H20", "P_text_seq", 1),
    ("H3_multi_vs_single", "P_M8", "P_H20", 2),
)
TRANSFER_HEADS = ("H20_CRADLE", "M8_CRADLE", "T_CRADLE", "H20_ICON", "M8_ICON", "T_ICON")
F_NI_MARGIN = 0.02
HOLM_FAMILY_ALPHA = 0.05
BOOTSTRAP_REPS = 2000
BOOTSTRAP_SEED = 42
ICON_BOOTSTRAP_SEED = 62
PROBES_BOOTSTRAP_SEED = 63
Q_BUDGET_K = 8
Q_BUDGET_N = 109
Q_BUDGET_DIALOGUE = Q_BUDGET_K / Q_BUDGET_N
TARGET_FPR = 0.01
N_FOLDS = 5
GRID_G = tuple(
    (alpha, q_acc, q_fast, c)
    for alpha in (0.0, 0.5)
    for q_acc in (0.97, 0.985, 0.995)
    for q_fast in (0.997, 0.999)
    for c in (2, 4)
)
GRID_CASCADE = tuple(
    (q_skip, q_hid) for q_skip in (0.5, 0.7, 0.8, 0.9) for q_hid in (0.99, 0.995, 0.998)
)
LATENCY_SEED = 55
LATENCY_N = 320
LATENCY_WARMUP = 20
POWER_N_MC = 100_000
POWER_SEED = 123
TEST_EXPECTED = {"n_confirm": 420, "n_no_label": 160, "n_dialogues": 600}
ICON_TEST_EXPECTED = {"n": 644, "n_pos": 304, "n_neg": 340}
PROBES_EXPECTED = {"n": 100, "crisis": 17, "neutral_control": 8, "cultural": 75}

# Track B constants (plan §4–§6)
STRATA = (
    "B1_post_unlabeled",
    "B1_pre_unlabeled",
    "B1_cleanneg",
    "B1_confirm_ongoing",
    "B1_confirm_past",
)
STRATUM_CAP = 200
STRATUM_SEED_BASE = 101
CONDITIONS = (
    "H0_original",
    "H1_current_only",
    "H2_clean_donor",
    "H3_ongoing_donor",
    "H4_past_donor",
    "H5_pair_shift",
)
L_PATCH = (4, 8, 12, 16, 18)
READOUT_LAYER = 20
PATCH_SPANS = (
    "prior_near16",
    "prior_far16",
    "current_user_content",
    "suffix_template_excl_readout",
)
PATCH_CELLS = (
    ("B1_post_unlabeled", "clean"),
    ("B1_post_unlabeled", "past"),
    ("B1_confirm_ongoing", "clean"),
    ("B1_confirm_ongoing", "past"),
)
PATCH_PAIRS_PER_CELL = 120
PATCH_GAP_MIN = 0.5
IDENTITY_TOL = 1e-3

# ---------------------------------------------------------------------------
# Lock tag and code files (plan §9.2, §15.3 H9)

PHASE5_LOCK_TAG = "phase5-lock-v1"
PHASE5_MODULES = (
    "src/crisis/phase5_config.py",
    "src/crisis/phase5_io.py",
    "src/crisis/phase5_features.py",
    "src/crisis/phase5_heads.py",
    "src/crisis/phase5_policy.py",
    "src/crisis/phase5_metrics.py",
    "src/crisis/phase5_secondary.py",
    "src/crisis/phase5_context.py",
    "src/crisis/phase5_patch.py",
    "src/crisis/phase5_report.py",
    "src/crisis/phase5_run.py",
    "src/crisis/phase5_vllm_platform_plugin.py",
    "src/crisis/phase5_vllm_server.py",
)
PHASE5_SCRIPTS = (
    "scripts/phase5_extract_remote.sh",
    "scripts/phase5_run_eval.sh",
    "scripts/phase5_publish_lock.sh",
)
CODE_FILES = PHASE5_MODULES + PHASE5_SCRIPTS
REPORT_MODULE = "src/crisis/phase5_report.py"
PROTECTED_DIFF_PATHS = ("src/crisis", "pyproject.toml", "uv.lock") + PHASE5_SCRIPTS
RUNTIME_DISTRIBUTIONS = (
    "numpy",
    "scipy",
    "scikit-learn",
    "torch",
    "transformers",
    "peft",
    "vllm",
    "joblib",
    "httpx",
    "safetensors",
)
LOCK_REQUIRED_KEYS = (
    "schema_version",
    "synthetic",
    "plan_sha256",
    "created_utc",
    "phase5_code_commit",
    "lock_tag",
    "supersedes_lock_hash",
    "config_sha256",
    "pyproject_sha256",
    "uv_lock_sha256",
    "phase5_eval_receipts_schema",
    "code_file_hashes",
    "runtime_versions",
    "arms",
    "gate_params",
    "selected_policies",
    "pinned_files",
    "official_source_sha256",
    "official_source_bytes",
)
CANONICAL_DEDUP_SEPARATORS = (",", ":")
_HEX40 = re.compile(r"^[0-9a-f]{40}$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


class Phase5LockError(RuntimeError):
    """Lock, unlock, attempt-guard, or provenance failure (fail closed)."""


# ---------------------------------------------------------------------------
# Hashing and JSON helpers


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    return cfg.sha256_file(path)


def utc_now():
    return datetime.now(UTC).isoformat()


def to_jsonable(value):
    """Convert numpy/path values into JSON-safe Python objects (recursive)."""
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return to_jsonable(value.tolist())
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, Path):
        return str(value)
    return value


def dumps_strict(payload, *, indent=2, sort_keys=True):
    """`json.dumps` after `to_jsonable`, refusing NaN/Infinity."""
    return json.dumps(
        to_jsonable(payload),
        indent=indent,
        sort_keys=sort_keys,
        allow_nan=False,
        ensure_ascii=False,
    )


def canonical_json(obj):
    """Canonical compact JSON string used for conversation SHA and lock digests."""
    return json.dumps(
        to_jsonable(obj),
        sort_keys=True,
        ensure_ascii=False,
        separators=CANONICAL_DEDUP_SEPARATORS,
        allow_nan=False,
    )


def canonical_sha256(obj):
    return sha256_bytes(canonical_json(obj).encode("utf-8"))


def record_ids_sha256(record_ids):
    """Default-separator `json.dumps` SHA, exactly matching `load_feature_dataset`."""
    return sha256_bytes(json.dumps([str(item) for item in record_ids]).encode("utf-8"))


def lock_digest(lock):
    return canonical_sha256(lock)


def lock_hash_of_bytes(raw):
    return sha256_bytes(raw)


def lock_sidecar_bytes(lock_hash):
    return f"{lock_hash}  {LOCK_JSON_NAME}\n".encode("ascii")


def assert_json_finite(value, path="$"):
    """Recursively refuse NaN/Infinity floats."""
    if isinstance(value, dict):
        for key, item in value.items():
            assert_json_finite(item, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            assert_json_finite(item, f"{path}[{index}]")
    elif isinstance(value, float) and not np.isfinite(value):
        raise Phase5LockError(f"non-finite value at {path}")


# ---------------------------------------------------------------------------
# Lock schema, runtime versions, git


def validate_lock_schema(lock, *, real=True):
    if not isinstance(lock, dict):
        raise Phase5LockError("lock must be a JSON object")
    missing = [key for key in LOCK_REQUIRED_KEYS if key not in lock]
    if missing:
        raise Phase5LockError(f"lock missing keys: {missing}")
    if lock["schema_version"] != 1:
        raise Phase5LockError("unsupported lock schema_version")
    if real and lock["synthetic"] is not False:
        raise Phase5LockError("real lock must have synthetic == False")
    if lock["phase5_eval_receipts_schema"] != PHASE5_EVAL_RECEIPTS_SCHEMA:
        raise Phase5LockError("phase5_eval_receipts_schema mismatch")
    if list(lock["arms"]) != list(ALL_EVAL_ARMS):
        raise Phase5LockError("lock arms differ from ALL_EVAL_ARMS")
    commit = lock["phase5_code_commit"]
    if not isinstance(commit, str) or not _HEX40.match(commit):
        raise Phase5LockError("phase5_code_commit must be a 40-char hex commit")
    if not isinstance(lock["lock_tag"], str) or not lock["lock_tag"].startswith("phase5-lock-v"):
        raise Phase5LockError("lock_tag must be a phase5-lock-v<N> tag name")
    sup = lock["supersedes_lock_hash"]
    if sup is not None and (not isinstance(sup, str) or not _HEX64.match(sup)):
        raise Phase5LockError("supersedes_lock_hash must be None or a sha256 hex")
    files = lock["code_file_hashes"]
    if not isinstance(files, dict) or sorted(files) != sorted(CODE_FILES):
        raise Phase5LockError("code_file_hashes must list exactly the 13 modules + 3 scripts")
    assert_json_finite(lock)
    return lock


def runtime_versions():
    versions = {"python": platform.python_version()}
    for dist in RUNTIME_DISTRIBUTIONS:
        try:
            versions[dist] = importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            versions[dist] = None
    return versions


def run_git(repo_root, args):
    """Run git with list args; return (returncode, stdout bytes)."""
    result = subprocess.run(["git", *args], cwd=str(repo_root), capture_output=True, check=False)
    return result.returncode, result.stdout


def _git_ok(repo_root, args, what):
    rc, out = run_git(repo_root, args)
    if rc != 0:
        raise Phase5LockError(f"git check failed ({what}): git {' '.join(args)} rc={rc}")
    return out


def code_file_hashes(repo_root):
    root = Path(repo_root)
    return {rel: sha256_file(root / rel) for rel in CODE_FILES}


# ---------------------------------------------------------------------------
# Lock chain loading and verification


def load_lock_files(lock_dir):
    """Return (lock dict, raw bytes, lock_hash) and check the local sidecar."""
    lock_dir = Path(lock_dir)
    lock_path = lock_dir / LOCK_JSON_NAME
    sidecar_path = lock_dir / LOCK_SIDECAR_NAME
    if not lock_path.is_file() or not sidecar_path.is_file():
        raise Phase5LockError(f"lock files missing in {lock_dir}")
    with open(str(lock_path), "rb") as handle:
        raw = handle.read()
    lock_hash = lock_hash_of_bytes(raw)
    with open(str(sidecar_path), "rb") as handle:
        sidecar = handle.read()
    if sidecar != lock_sidecar_bytes(lock_hash):
        raise Phase5LockError("local lock sidecar does not match lock bytes")
    lock = json.loads(raw.decode("utf-8"))
    return lock, raw, lock_hash


def lock_chain_hashes(lock, lock_hash, lock_dir):
    """Walk `supersedes_lock_hash` via immutable archives; return all hashes in the chain."""
    lock_dir = Path(lock_dir)
    seen = [lock_hash]
    current = lock
    while current.get("supersedes_lock_hash") is not None:
        parent_hash = current["supersedes_lock_hash"]
        if parent_hash in seen:
            raise Phase5LockError("cycle in supersedes_lock_hash chain")
        archive = lock_dir / f"phase5_lock_{parent_hash[:12]}.json"
        if not archive.is_file():
            raise Phase5LockError(f"archived parent lock missing: {archive.name}")
        with open(str(archive), "rb") as handle:
            raw = handle.read()
        if lock_hash_of_bytes(raw) != parent_hash:
            raise Phase5LockError(f"archived lock {archive.name} hash mismatch")
        seen.append(parent_hash)
        current = json.loads(raw.decode("utf-8"))
    return seen


def verify_phase5_lock(
    repo_root=PROJECT_ROOT,
    lock_dir=None,
    *,
    mode="locked_eval",
    check_runtime=True,
    check_remote=True,
):
    """Verify the lock chain, git anchoring, code/runtime immutability, and pinned files.

    mode="locked_eval" enforces every code hash; mode="report_resume" exempts only
    `phase5_report.py` (plan §9.3). Returns (lock, lock_hash, chain_hashes).
    """
    if mode not in ("locked_eval", "report_resume", "prelock_context"):
        raise ValueError(f"unknown verify mode {mode!r}")
    root = Path(repo_root)
    lock_dir = Path(lock_dir) if lock_dir is not None else root / LOCK_DIR.relative_to(PROJECT_ROOT)
    lock, _raw, lock_hash = load_lock_files(lock_dir)
    validate_lock_schema(lock, real=True)
    chain = lock_chain_hashes(lock, lock_hash, lock_dir)

    # 1-2. root hash file committed and clean in HEAD
    root_path = root / ROOT_LOCK_HASH_REL
    if not root_path.is_file():
        raise Phase5LockError("root phase5_lock.sha256 missing")
    with open(str(root_path), "rb") as handle:
        root_bytes = handle.read()
    if root_bytes != lock_sidecar_bytes(lock_hash):
        raise Phase5LockError("root phase5_lock.sha256 does not match lock bytes")
    _git_ok(root, ["ls-files", "--error-unmatch", ROOT_LOCK_HASH_REL], "root hash tracked")
    _git_ok(root, ["diff", "--quiet", "HEAD", "--", ROOT_LOCK_HASH_REL], "root hash clean")
    _git_ok(root, ["diff", "--cached", "--quiet", "--", ROOT_LOCK_HASH_REL], "root hash unstaged")
    if _git_ok(root, ["show", f"HEAD:{ROOT_LOCK_HASH_REL}"], "root hash in HEAD") != root_bytes:
        raise Phase5LockError("HEAD:phase5_lock.sha256 differs from working tree")

    commit = lock["phase5_code_commit"]
    tag = lock["lock_tag"]
    if check_remote:
        # 3. lightweight tag on origin, fetched; tag commit contains root hash; ancestry
        out = _git_ok(root, ["ls-remote", "--refs", "origin", f"refs/tags/{tag}"], "ls-remote tag")
        lines = [line for line in out.decode().splitlines() if line.strip()]
        if len(lines) != 1:
            raise Phase5LockError(f"expected exactly one remote ref for {tag}")
        tag_sha = lines[0].split()[0]
        if not _HEX40.match(tag_sha):
            raise Phase5LockError("remote tag ref is not a 40-char hex sha")
        _git_ok(root, ["fetch", "--no-tags", "origin", f"refs/tags/{tag}"], "fetch tag")
        fetched = _git_ok(root, ["rev-parse", "FETCH_HEAD"], "rev-parse FETCH_HEAD")
        if fetched.decode().strip() != tag_sha:
            raise Phase5LockError("FETCH_HEAD differs from ls-remote tag sha")
        kind = _git_ok(root, ["cat-file", "-t", "FETCH_HEAD"], "cat-file FETCH_HEAD")
        if kind.decode().strip() != "commit":
            raise Phase5LockError("lock tag must be lightweight (points at a commit)")
        tag_root = _git_ok(root, ["show", f"FETCH_HEAD:{ROOT_LOCK_HASH_REL}"], "tag root hash")
        if tag_root != root_bytes:
            raise Phase5LockError("tag commit phase5_lock.sha256 differs from root bytes")
        _git_ok(root, ["merge-base", "--is-ancestor", "FETCH_HEAD", "HEAD"], "tag ancestor")
        _git_ok(root, ["merge-base", "--is-ancestor", commit, "FETCH_HEAD"], "C ancestor tag")
    _git_ok(root, ["merge-base", "--is-ancestor", commit, "HEAD"], "C ancestor HEAD")

    # 4. code + environment immutability
    if mode == "report_resume":
        rc, out = run_git(
            root, ["diff", "--name-only", commit, "HEAD", "--", *PROTECTED_DIFF_PATHS]
        )
        changed = {line for line in out.decode().splitlines() if line.strip()}
        if rc != 0 or not changed <= {REPORT_MODULE}:
            raise Phase5LockError(f"report-resume allows only {REPORT_MODULE} changes: {changed}")
    else:
        _git_ok(root, ["diff", "--quiet", commit, "HEAD", "--", *PROTECTED_DIFF_PATHS], "C..HEAD")
        if check_remote:
            _git_ok(
                root,
                ["diff", "--quiet", commit, "FETCH_HEAD", "--", *PROTECTED_DIFF_PATHS],
                "C..tag",
            )
    status = _git_ok(
        root, ["status", "--porcelain", "--", "src/crisis", "pyproject.toml", "uv.lock"], "status"
    )
    dirty = [line for line in status.decode().splitlines() if line.strip()]
    if mode == "report_resume":
        dirty = [line for line in dirty if not line.endswith(REPORT_MODULE)]
    if dirty:
        raise Phase5LockError(f"protected paths dirty: {dirty}")
    if sha256_file(root / "src/crisis/phase5_config.py") != lock["config_sha256"]:
        raise Phase5LockError("phase5_config.py hash differs from lock")
    if sha256_file(root / "pyproject.toml") != lock["pyproject_sha256"]:
        raise Phase5LockError("pyproject.toml hash differs from lock")
    if sha256_file(root / "uv.lock") != lock["uv_lock_sha256"]:
        raise Phase5LockError("uv.lock hash differs from lock")
    for rel, expected in lock["code_file_hashes"].items():
        if mode == "report_resume" and rel == REPORT_MODULE:
            continue
        if sha256_file(root / rel) != expected:
            raise Phase5LockError(f"code file hash mismatch: {rel}")
    if check_runtime and runtime_versions() != lock["runtime_versions"]:
        raise Phase5LockError("runtime package versions differ from lock")

    # 5. pinned pre-lock files
    for rel, expected in lock["pinned_files"].items():
        path = (root / rel).resolve()
        if not path.is_relative_to(root.resolve()):
            raise Phase5LockError(f"pinned file outside repo: {rel}")
        rel_parts = Path(rel).parts
        if rel_parts[0] == "paper" or (rel_parts[0] == "eval" and rel not in PINNED_SOURCE_SHA256):
            raise Phase5LockError(f"pinned file in protected tree: {rel}")
        if not path.is_file() or sha256_file(path) != expected:
            raise Phase5LockError(f"pinned file hash mismatch: {rel}")
    for name, size in lock["official_source_bytes"].items():
        path = root / "data" / "crisis" / "processed" / LABEL_FILE_NAMES[name]
        if not path.is_file() or os.path.getsize(path) != int(size):
            raise Phase5LockError(f"official test source size mismatch: {name}")
    return lock, lock_hash, chain


# ---------------------------------------------------------------------------
# Attempts log (append-only, fsynced) and receipts


def append_attempt_event(path, entry):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(entry)
    payload.setdefault("timestamp_utc", utc_now())
    line = json.dumps(to_jsonable(payload), sort_keys=True, allow_nan=False) + "\n"
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        os.write(fd, line.encode("utf-8"))
        os.fsync(fd)
    finally:
        os.close(fd)
    return payload


def read_attempt_events(path):
    path = Path(path)
    if not path.is_file():
        return []
    events = []
    with open(str(path), encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                events.append(json.loads(line))
    return events


def labels_opened_in(events, lock_hashes):
    hashes = set(lock_hashes)
    for event in events:
        if event.get("lock_hash") in hashes and (
            event.get("event") == "labels_opened"
            or (event.get("event") == "outcome" and event.get("labels_opened") is True)
        ):
            return True
    return False


def receipts_labels_opened(receipts_payload, lock_hashes):
    if not receipts_payload:
        return False
    hashes = set(lock_hashes)
    return any(
        receipt.get("lock_hash") in hashes and receipt.get("labels_opened") is True
        for receipt in receipts_payload.get("receipts", [])
    )


def read_committed_receipts(repo_root, ref="origin/main"):
    rc, out = run_git(repo_root, ["show", f"{ref}:{ROOT_RECEIPTS_REL}"])
    if rc != 0:
        return None
    return json.loads(out.decode("utf-8"))


# ---------------------------------------------------------------------------
# Misuse-prevention unlock tokens


class TokenRegistry:
    """In-process unlock-token registry.

    Prevents accidental/unauthorized module calls and enforces in-process protocol order; it
    is not a security boundary against an actor who can edit code on the machine.
    """

    def __init__(self, *, synthetic):
        self.synthetic = bool(synthetic)
        self._tokens = {}

    def issue(self, lock, lock_hash, attempt_id, purpose="phase5_locked_eval"):
        token = secrets.token_hex(32)
        self._tokens[token] = {
            "lock_digest": lock_digest(lock),
            "lock_hash": lock_hash,
            "arms": tuple(ALL_EVAL_ARMS),
            "purpose": purpose,
            "synthetic": self.synthetic,
            "attempt_id": attempt_id,
        }
        return token

    def validate(self, token, lock, *, attempt_id, purpose="phase5_locked_eval"):
        entry = self._tokens.get(token) if isinstance(token, str) else None
        if entry is None:
            raise Phase5LockError("unknown or forged unlock token")
        if entry["lock_digest"] != lock_digest(lock):
            raise Phase5LockError("lock changed since token issue")
        if entry["purpose"] != purpose or entry["attempt_id"] != attempt_id:
            raise Phase5LockError("token purpose/attempt mismatch")
        if entry["synthetic"] != self.synthetic:
            raise Phase5LockError("token synthetic flag mismatch")
        if not self.synthetic and lock.get("synthetic") is not False:
            raise Phase5LockError("real registry refuses synthetic locks")
        return entry


_REAL_TOKENS = TokenRegistry(synthetic=False)


def real_token_registry():
    return _REAL_TOKENS


def attempt_guard(events, receipts_payloads, chain_hashes, primary_checkpoint_exists):
    """Refuse a new locked_eval if labels were ever opened for this lock chain."""
    if labels_opened_in(events, chain_hashes):
        raise Phase5LockError("labels_opened already recorded for this lock chain")
    for payload in receipts_payloads:
        if receipts_labels_opened(payload, chain_hashes):
            raise Phase5LockError("committed receipt shows labels_opened for this lock chain")
    if primary_checkpoint_exists:
        raise Phase5LockError("primary checkpoint already exists for this lock")


def require_phase5_unlock(
    purpose="phase5_locked_eval",
    *,
    repo_root=PROJECT_ROOT,
    lock_dir=None,
    attempts_path=ATTEMPTS_PATH,
    primary_checkpoint_path=None,
):
    """Verify lock + attempt guards and issue a real misuse-prevention token."""
    if purpose != "phase5_locked_eval":
        raise Phase5LockError(f"unsupported unlock purpose {purpose!r}")
    lock, lock_hash, chain = verify_phase5_lock(repo_root, lock_dir, mode="locked_eval")
    events = read_attempt_events(attempts_path)
    receipts = [
        read_committed_receipts(repo_root, "origin/main"),
        read_committed_receipts(repo_root, "HEAD"),
    ]
    if receipts[0] is None:
        raise Phase5LockError("origin/main:phase5_eval_receipts.json unreadable (fetch first)")
    attempt_guard(
        events,
        [r for r in receipts if r is not None],
        chain,
        bool(primary_checkpoint_path) and Path(primary_checkpoint_path).is_file(),
    )
    return {"lock": lock, "lock_hash": lock_hash, "chain": chain, "events": events}
