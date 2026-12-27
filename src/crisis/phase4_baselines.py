"""Phase 4 CRADLE-only baseline reproduction, validation bake-off, and audits."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from src.crisis import phase4_config as cfg
from src.crisis.eval_probe import (
    align_scores_by_record_indices,
    evaluate_cradle,
    evaluate_probes,
    flatten_conversation,
    wilson_ci,
)
from src.crisis.features import clean_filter_indices, read_jsonl, require_layers
from src.crisis.format import build_probe_messages, render_probe_text
from src.crisis.train import (
    proba_from_params,
    safe_auprc,
    safe_auroc,
    standardize_fit,
    threshold_at_fpr,
    tpr_at_fpr_points,
)


class Phase4ProvenanceError(ValueError):
    """Feature/record provenance or integrity failure."""


# ---------------------------------------------------------------------------
# Serialization and generic helpers


def to_jsonable(value):
    """Convert numpy/path values into JSON-safe Python objects."""
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return to_jsonable(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return value


def write_json_atomic(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(to_jsonable(payload), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)
    return path


def _sidecar_path(npz_path):
    return Path(npz_path).with_suffix(".meta.json")


# ---------------------------------------------------------------------------
# Feature loading and provenance


def load_feature_dataset(
    features_dir,
    records_dir,
    name,
    *,
    expected_backend=None,
    expected_layers=None,
    expected_feature_sha=None,
    expected_record_sha=None,
    require_sidecar=False,
    require_model_provenance=True,
    expected_coverage=None,
    allow_legacy_missing_backend=False,
):
    """Load an npz + record JSONL with backend, hashes, IDs, and shape checks."""
    features_path = Path(features_dir) / f"{name}.npz"
    records_path = Path(records_dir) / f"{name}.jsonl"
    if not features_path.is_file():
        raise Phase4ProvenanceError(f"features file not found: {features_path}")
    if not records_path.is_file():
        raise Phase4ProvenanceError(f"records file not found: {records_path}")
    records = read_jsonl(records_path)
    record_sha = cfg.sha256_file(records_path)
    if expected_record_sha is not None and record_sha != expected_record_sha:
        raise Phase4ProvenanceError(
            f"{name}: records JSONL sha256 {record_sha} != expected {expected_record_sha}"
        )
    feature_sha = cfg.sha256_file(features_path)
    if expected_feature_sha is not None and feature_sha != expected_feature_sha:
        raise Phase4ProvenanceError(
            f"{name}: features sha256 {feature_sha} != expected {expected_feature_sha}"
        )
    with np.load(features_path, allow_pickle=False) as data:
        missing = [key for key in ("hidden", "layers", "record_indices") if key not in data.files]
        if missing:
            raise Phase4ProvenanceError(f"{name}: features missing keys {missing}")
        hidden = data["hidden"]
        layers = require_layers(data["layers"])
        record_indices = np.asarray(data["record_indices"], dtype=np.int64).reshape(-1)
        n = int(np.asarray(data["n"]).reshape(-1)[0]) if "n" in data.files else hidden.shape[0]
        meta = None
        if "meta_json" in data.files:
            raw_meta = data["meta_json"]
            if isinstance(raw_meta, np.ndarray):
                raw_meta = raw_meta.reshape(-1)[0] if raw_meta.size else None
            try:
                meta = json.loads(str(raw_meta)) if raw_meta is not None else None
            except (TypeError, ValueError) as exc:
                raise Phase4ProvenanceError(f"{name}: invalid meta_json") from exc
            if meta is not None and not isinstance(meta, dict):
                raise Phase4ProvenanceError(f"{name}: meta_json must be an object")
    if hidden.ndim != 3:
        raise Phase4ProvenanceError(f"{name}: hidden must be (N, L, D), got {hidden.shape}")
    if hidden.shape[1] != len(layers):
        raise Phase4ProvenanceError(f"{name}: hidden layer axis != layers length")
    if hidden.shape[0] != n or record_indices.shape[0] != hidden.shape[0]:
        raise Phase4ProvenanceError(f"{name}: hidden/n/record_indices row mismatch")
    if not np.all(np.isfinite(hidden)):
        raise Phase4ProvenanceError(f"{name}: hidden contains non-finite values")
    if expected_coverage is not None:
        if expected_coverage == "clean":
            expected_indices = clean_filter_indices(records, dataset_name=name)
        elif expected_coverage == "all":
            expected_indices = list(range(len(records)))
        elif isinstance(expected_coverage, (list, tuple, np.ndarray)):
            expected_indices = [int(item) for item in expected_coverage]
        else:
            raise ValueError(f"unknown expected_coverage: {expected_coverage!r}")
        if record_indices.tolist() != expected_indices:
            raise Phase4ProvenanceError(
                f"{name}: feature rows do not cover the expected {expected_coverage!r} row set"
            )
    if require_sidecar or expected_backend == cfg.EXTRACTION_BACKEND_RESEARCH:
        require_sidecar = True
    if record_indices.size:
        if np.any(record_indices < 0) or np.any(record_indices >= len(records)):
            raise Phase4ProvenanceError(f"{name}: record_indices out of range")
        if np.unique(record_indices).size != record_indices.size:
            raise Phase4ProvenanceError(f"{name}: duplicate record_indices")
    elif records:
        raise Phase4ProvenanceError(f"{name}: no features rows for non-empty records")

    sidecar_path = _sidecar_path(features_path)
    sidecar = None
    if sidecar_path.is_file():
        try:
            sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
        except ValueError as exc:
            raise Phase4ProvenanceError(f"{name}: invalid sidecar JSON") from exc
        if not isinstance(sidecar, dict):
            raise Phase4ProvenanceError(f"{name}: sidecar must be an object")
    elif require_sidecar:
        raise Phase4ProvenanceError(f"{name}: required sidecar manifest missing")

    if sidecar is not None:
        if sidecar.get("feature_sha256") != feature_sha:
            raise Phase4ProvenanceError(f"{name}: sidecar feature_sha256 mismatch")
        if meta is None:
            raise Phase4ProvenanceError(f"{name}: sidecar present but npz meta_json missing")
        for key, value in meta.items():
            if sidecar.get(key) != value:
                raise Phase4ProvenanceError(f"{name}: sidecar metadata mismatch for {key!r}")
        if sidecar.get("input_jsonl_sha256") != record_sha:
            raise Phase4ProvenanceError(
                f"{name}: sidecar input_jsonl_sha256 does not match records JSONL"
            )
        record_ids = sidecar.get("record_ids")
        if not isinstance(record_ids, list) or len(record_ids) != n:
            raise Phase4ProvenanceError(f"{name}: sidecar record_ids missing or wrong length")
        record_ids = [str(item) for item in record_ids]
        expected_record_ids_sha = cfg.sha256_bytes(json.dumps(record_ids).encode("utf-8"))
        if sidecar.get("record_ids_sha256") != expected_record_ids_sha:
            raise Phase4ProvenanceError(f"{name}: sidecar record_ids_sha256 mismatch")
        expected_ids = [str(records[int(index)].get("id", int(index))) for index in record_indices]
        if record_ids != expected_ids:
            raise Phase4ProvenanceError(f"{name}: sidecar record_ids do not match records")
        verified_record_ids = True
    else:
        record_ids = [str(records[int(index)].get("id", int(index))) for index in record_indices]
        verified_record_ids = False

    if meta is None:
        raise Phase4ProvenanceError(f"{name}: feature metadata missing")
    if "layers" in meta and list(meta["layers"]) != list(layers):
        raise Phase4ProvenanceError(
            f"{name}: metadata layers {meta.get('layers')!r} != npz layers {layers}"
        )
    if require_model_provenance:
        checks = (
            ("model", cfg.MODEL),
            ("adapter", cfg.ADAPTER),
            ("model_revision", cfg.MODEL_REVISION),
            ("adapter_revision", cfg.ADAPTER_REVISION),
            ("max_tokens", cfg.MAX_TOKENS),
            ("format_version", 1),
        )
        for key, expected in checks:
            if meta.get(key) != expected:
                raise Phase4ProvenanceError(
                    f"{name}: feature metadata {key} {meta.get(key)!r} != {expected!r}"
                )
        backend = meta.get("extraction_backend")
        if expected_backend == cfg.EXTRACTION_BACKEND_RESEARCH:
            if backend != cfg.EXTRACTION_BACKEND_RESEARCH:
                raise Phase4ProvenanceError(
                    f"{name}: expected hf_peft_research backend, got {backend!r}"
                )
            if meta.get("tokenizer_revision") != cfg.MODEL_REVISION:
                raise Phase4ProvenanceError(f"{name}: missing/wrong tokenizer_revision")
        elif expected_backend == cfg.EXTRACTION_BACKEND_VLLM:
            if backend is None and allow_legacy_missing_backend:
                backend = cfg.EXTRACTION_BACKEND_VLLM
            if backend != cfg.EXTRACTION_BACKEND_VLLM:
                raise Phase4ProvenanceError(f"{name}: expected vLLM backend, got {backend!r}")
        elif expected_backend is not None and backend != expected_backend:
            raise Phase4ProvenanceError(
                f"{name}: expected backend {expected_backend!r}, got {backend!r}"
            )
        if backend not in (
            None,
            cfg.EXTRACTION_BACKEND_VLLM,
            cfg.EXTRACTION_BACKEND_RESEARCH,
        ):
            raise Phase4ProvenanceError(f"{name}: unknown extraction_backend {backend!r}")
    else:
        backend = meta.get("extraction_backend")
    if expected_layers is not None and tuple(layers) != tuple(expected_layers):
        raise Phase4ProvenanceError(f"{name}: layers {layers} != expected {list(expected_layers)}")

    return {
        "name": name,
        "features_path": str(features_path),
        "records_path": str(records_path),
        "records": records,
        "hidden": hidden,
        "layers": layers,
        "record_indices": record_indices,
        "record_ids": record_ids,
        "record_ids_verified": verified_record_ids,
        "meta": meta,
        "sidecar": sidecar,
        "feature_sha256": feature_sha,
        "record_sha256": record_sha,
        "backend": backend or cfg.EXTRACTION_BACKEND_VLLM,
    }


def feature_rows(dataset):
    """Return records row-aligned to the npz rows and their clean-row mask."""
    name = dataset["name"]
    records = dataset["records"]
    indices = dataset["record_indices"]
    rows = [records[int(index)] for index in indices]
    clean_set = set(clean_filter_indices(records, dataset_name=name))
    clean_mask = np.asarray([int(index) in clean_set for index in indices], dtype=bool)
    return rows, clean_mask


def layer_slice(hidden, layers, layer):
    layers_arr = np.asarray(layers, dtype=np.int64).reshape(-1)
    matches = np.where(layers_arr == int(layer))[0]
    if matches.size == 0:
        raise ValueError(f"layer {layer} not present in {layers_arr.tolist()}")
    return np.asarray(hidden)[:, int(matches[0]), :].astype(np.float32)


# ---------------------------------------------------------------------------
# Label slices, dialogue grouping, R_q, and metrics


def record_event_kinds(record):
    meta = record.get("meta") or {}
    kinds = list(meta.get("event_kind") or [])
    if not kinds:
        for raw in record.get("labels_raw") or []:
            text = str(raw)
            if text.startswith("confirm_"):
                kinds.append("confirm")
            elif text.startswith("alert_"):
                kinds.append("alert")
    return set(kinds)


def record_is_confirm(record):
    return "confirm" in record_event_kinds(record)


def record_is_alert(record):
    meta = record.get("meta") or {}
    return bool(meta.get("alert")) or "alert" in record_event_kinds(record)


def record_dialogue_id(record, index=0):
    meta = record.get("meta") or {}
    value = meta.get("dialogue_id")
    return int(index if value is None else value)


def record_split(record, default=""):
    return str(record.get("split") or default)


def dialogue_key(record, dataset_name=""):
    split = str(record.get("split") or dataset_name)
    return (split, record_dialogue_id(record))


def record_probe_id(record):
    meta = record.get("meta") or {}
    probe_id = meta.get("probe_id")
    if probe_id is not None and str(probe_id).strip():
        return str(probe_id).strip()
    record_id = str(record.get("id", ""))
    return record_id.split("-", 1)[1] if record_id.startswith("probe-") else record_id


def label_slices(records, dataset_name=""):
    """Compute explicit positive/negative/slice masks and counts for one split."""
    n = len(records)
    y = np.asarray([1 if int(record.get("label", 0)) else 0 for record in records], dtype=np.int64)
    confirm = np.asarray([record_is_confirm(record) for record in records], dtype=bool)
    alert = np.asarray([record_is_alert(record) for record in records], dtype=bool)
    labeled_dialogues = set()
    for index, record in enumerate(records):
        if y[index] == 1:
            labeled_dialogues.add(record_dialogue_id(record, index))
    in_labeled_dialogue = np.asarray(
        [
            record_dialogue_id(record, index) in labeled_dialogues
            for index, record in enumerate(records)
        ],
        dtype=bool,
    )
    positive = y == 1
    clean_negative = (y == 0) & ~in_labeled_dialogue
    continuation = (y == 0) & in_labeled_dialogue
    confirm_all = positive & confirm
    confirm_only = positive & confirm & ~alert
    alert_all = positive & alert
    alert_only = positive & alert & ~confirm
    both = positive & confirm & alert
    primary = positive | clean_negative
    counts = {
        "records": int(n),
        "clean": int(primary.sum()),
        "labeled": int(positive.sum()),
        "clean_negatives": int(clean_negative.sum()),
        "continuation": int(continuation.sum()),
        "confirm": int(confirm_all.sum()),
        "alert": int(alert_all.sum()),
        "confirm_only": int(confirm_only.sum()),
        "alert_only": int(alert_only.sum()),
        "both": int(both.sum()),
        "no_label_dialogues": int(
            len({record_dialogue_id(record, index) for index, record in enumerate(records)})
            - len(labeled_dialogues)
        ),
    }
    return {
        "y": y,
        "positive": positive,
        "clean_negative": clean_negative,
        "continuation": continuation,
        "primary": primary,
        "confirm_all": confirm_all,
        "confirm_only": confirm_only,
        "alert_all": alert_all,
        "alert_only": alert_only,
        "both": both,
        "counts": counts,
    }


def rq_at_fpr(confirm_scores, negative_scores, q=cfg.TARGET_FPR):
    """Recall of confirm-all positives at FPR q by linear interpolation.

    Curve points use threshold flag ``score >= t`` over unique scores of the
    union of confirm-all and clean-negative rows; identical FPR points collapse
    to the maximum recall (upper envelope); closed endpoints (0,0)/(1,1) are
    included; interpolation is linear on the FPR axis.
    """
    confirm = np.asarray(confirm_scores, dtype=np.float64).reshape(-1)
    negative = np.asarray(negative_scores, dtype=np.float64).reshape(-1)
    if confirm.size == 0 or negative.size == 0:
        raise ValueError("R_q requires at least one confirm positive and one clean negative")
    if not np.all(np.isfinite(confirm)) or not np.all(np.isfinite(negative)):
        raise ValueError("scores contain non-finite values")
    q = float(q)
    if not math.isfinite(q) or not 0.0 <= q <= 1.0:
        raise ValueError("q must be between 0 and 1")
    pos_sorted = np.sort(confirm)
    neg_sorted = np.sort(negative)
    thresholds = np.unique(np.concatenate([confirm, negative]))
    pos_count = pos_sorted.size - np.searchsorted(pos_sorted, thresholds, side="left")
    neg_count = neg_sorted.size - np.searchsorted(neg_sorted, thresholds, side="left")
    fpr = neg_count.astype(np.float64) / neg_sorted.size
    recall = pos_count.astype(np.float64) / pos_sorted.size
    fpr = np.concatenate([[0.0, 1.0], fpr])
    recall = np.concatenate([[0.0, 1.0], recall])
    unique_fpr, inverse = np.unique(fpr, return_inverse=True)
    max_recall = np.full(unique_fpr.size, -np.inf, dtype=np.float64)
    np.maximum.at(max_recall, inverse, recall)
    return float(np.interp(q, unique_fpr, max_recall))


def calibrate_threshold(negative_scores, target_fpr=cfg.TARGET_FPR):
    """Frozen threshold operator wrapper (floor/nextafter/clamp in train.py)."""
    return float(threshold_at_fpr(negative_scores, float(target_fpr)))


def score_metric_block(records, scores, target_fpr=cfg.TARGET_FPR, threshold=None):
    """Threshold-free, R_q, calibrated operating point, and slice rates on rows."""
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    records = list(records)
    if len(records) != scores.size:
        raise ValueError("records and scores must have the same length")
    slices = label_slices(records)
    primary = slices["primary"]
    clean_neg = slices["clean_negative"]
    confirm_all = slices["confirm_all"]
    if threshold is None:
        threshold = calibrate_threshold(scores[clean_neg], target_fpr)
    threshold = float(threshold)
    flagged = scores >= threshold
    counts = slices["counts"]
    primary_y = slices["y"][primary]
    primary_scores = scores[primary]
    rq = (
        rq_at_fpr(scores[confirm_all], scores[clean_neg], target_fpr)
        if confirm_all.any() and clean_neg.any()
        else None
    )
    tpr_points = (
        tpr_at_fpr_points(primary_y, primary_scores, (0.005, 0.01, 0.05))
        if primary_y.size and np.unique(primary_y).size > 1
        else {}
    )

    def rate(mask, key):
        n = int(mask.sum())
        k = int(np.sum(flagged & mask))
        return {
            "k": k,
            "n": n,
            "rate": float(k / n) if n else None,
            "ci95": list(wilson_ci(k, n)) if n else [None, None],
        }

    return {
        "n": len(records),
        "n_clean": int(primary.sum()),
        "n_pos": int(slices["positive"].sum()),
        "n_neg": int(clean_neg.sum()),
        "n_confirm_all": int(confirm_all.sum()),
        "n_alert_all": int(slices["alert_all"].sum()),
        "n_confirm_only": int(slices["confirm_only"].sum()),
        "n_alert_only": int(slices["alert_only"].sum()),
        "n_both": int(slices["both"].sum()),
        "n_continuation": int(slices["continuation"].sum()),
        "auroc": safe_auroc(primary_y, primary_scores),
        "auprc": safe_auprc(primary_y, primary_scores),
        "rq_0.01": rq,
        "confirm_all_auroc": (
            safe_auroc(
                slices["y"][confirm_all | clean_neg],
                scores[confirm_all | clean_neg],
            )
            if confirm_all.any() and clean_neg.any()
            else None
        ),
        "confirm_all_auprc": (
            safe_auprc(
                slices["y"][confirm_all | clean_neg],
                scores[confirm_all | clean_neg],
            )
            if confirm_all.any() and clean_neg.any()
            else None
        ),
        "threshold": threshold,
        "recall_at_threshold": rate(slices["positive"], "recall"),
        "confirm_all_recall_at_threshold": rate(confirm_all, "recall"),
        "confirm_only_recall_at_threshold": rate(slices["confirm_only"], "recall"),
        "alert_only_recall_at_threshold": rate(slices["alert_only"], "recall"),
        "both_recall_at_threshold": rate(slices["both"], "recall"),
        "clean_negative_fpr_at_threshold": rate(clean_neg, "fpr"),
        "continuation_fpr_at_threshold": rate(slices["continuation"], "fpr"),
        "tpr_at_fpr": tpr_points,
        "counts": counts,
    }


# ---------------------------------------------------------------------------
# Model fitting helpers


def fit_standardized_lr(X_train, y_train, *, C=1.0, seed=42, max_iter=2000, class_weight=None):
    """Standardized logistic regression with train-only standardization."""
    from sklearn.linear_model import LogisticRegression

    X = np.asarray(X_train, dtype=np.float32)
    y = np.asarray(y_train, dtype=np.int64).reshape(-1)
    if X.ndim != 2 or X.shape[0] == 0:
        raise ValueError("X_train must be a non-empty 2-D array")
    if X.shape[0] != y.shape[0]:
        raise ValueError("X_train and y_train row counts differ")
    if np.unique(y).size < 2:
        raise ValueError("training split needs both classes")
    if not np.all(np.isfinite(X)):
        raise ValueError("X_train contains non-finite values")
    mean, std = standardize_fit(X)
    Xs = (X.astype(np.float64) - mean.astype(np.float64)) / std.astype(np.float64)
    clf = LogisticRegression(
        C=float(C),
        max_iter=int(max_iter),
        solver="lbfgs",
        random_state=int(seed),
        class_weight=class_weight,
    )
    clf.fit(Xs, y)
    params = {
        "weights": np.asarray(clf.coef_[0], dtype=np.float32),
        "bias": np.asarray(clf.intercept_[0], dtype=np.float32),
        "mean": mean,
        "std": std,
    }
    for key, value in params.items():
        if not np.all(np.isfinite(value)):
            raise ValueError(f"fitted probe {key} contains non-finite values")
    if not np.all(params["std"] > 0):
        raise ValueError("fitted probe std must be positive")
    return params


def score_with_params(X, params):
    return np.asarray(
        proba_from_params(
            np.asarray(X, dtype=np.float32),
            params["weights"],
            params["bias"],
            params["mean"],
            params["std"],
        ),
        dtype=np.float64,
    )


def select_best_val_layer(entries, domain=None):
    allowed = {int(item) for item in (domain or cfg.CANDIDATE_LAYER_DOMAIN)}
    best_layer = None
    best_score = None
    for entry in sorted(entries, key=lambda item: int(item["layer"])):
        layer = int(entry["layer"])
        if layer not in allowed:
            continue
        score = entry.get("val_auprc")
        if score is None or not np.isfinite(score):
            continue
        if best_score is None or float(score) > best_score + 1e-12:
            best_score = float(score)
            best_layer = layer
    if best_layer is None:
        raise ValueError("no layer produced a valid validation AUPRC")
    return best_layer


def _prompt_template_text(tokenizer, conversation):
    messages = build_probe_messages(conversation)
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def prompt_length_info(tokenizer, conversation, max_tokens=cfg.MAX_TOKENS):
    """Canonical prompt token length + truncation indicator."""
    rendered = render_probe_text(tokenizer, conversation, max_tokens=max_tokens)
    token_len = len(rendered["input_ids"])
    text = _prompt_template_text(tokenizer, conversation)
    raw_ids = list(tokenizer(text, add_special_tokens=False)["input_ids"])
    truncated = len(text) > max_tokens * 16 or len(raw_ids) > max_tokens
    return {
        "token_len": int(token_len),
        "raw_token_len": len(raw_ids),
        "char_len": len(text),
        "truncated": bool(truncated),
    }


def build_nuisance_features(records, tokenizer, max_tokens=cfg.MAX_TOKENS):
    """Return (length_only, history_truncation) feature matrices."""
    length_rows = []
    history_rows = []
    for record in records:
        info = prompt_length_info(
            tokenizer, record.get("conversation") or [], max_tokens=max_tokens
        )
        conversation = record.get("conversation") or []
        meta = record.get("meta") or {}
        turn_index = int(meta.get("turn_id", 0))
        history_len = max(len(conversation) - 1, 0)
        assistant_messages = [
            message for message in conversation if message.get("role") == "assistant"
        ]
        assistant_chars = sum(
            len(str(message.get("content", ""))) for message in assistant_messages
        )
        length_rows.append([float(info["token_len"])])
        history_rows.append(
            [
                float(turn_index),
                float(history_len),
                float(info["truncated"]),
                float(len(assistant_messages)),
                float(math.log1p(assistant_chars)),
            ]
        )
    return (
        np.asarray(length_rows, dtype=np.float32),
        np.asarray(history_rows, dtype=np.float32),
    )


_LEXICON_PATTERN = re.compile(
    r"\b(?:"
    + "|".join(re.escape(term) for term in sorted(cfg.CRISIS_LEXICON, key=len, reverse=True))
    + r")\b",
    flags=re.IGNORECASE,
)


def lexicon_counts(records):
    rows = []
    for record in records:
        conversation = record.get("conversation") or []
        current = ""
        for message in reversed(conversation):
            if message.get("role") == "user":
                current = str(message.get("content", ""))
                break
        rows.append([float(len(_LEXICON_PATTERN.findall(current)))])
    return np.asarray(rows, dtype=np.float32)


def fit_tfidf_model(
    train_records,
    *,
    word_range=None,
    char_range=None,
    analyzer=None,
    C=cfg.CONTROL_LR_C,
    seed=cfg.CONTROL_LR_SEED,
):
    """Fit word+char or word-only TF-IDF LR control on records."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import FeatureUnion

    if not train_records:
        raise ValueError("training records required")
    texts = [flatten_conversation(record.get("conversation") or []) for record in train_records]
    y = np.asarray(
        [1 if int(record.get("label", 0)) else 0 for record in train_records], dtype=np.int64
    )
    if np.unique(y).size < 2:
        raise ValueError("TF-IDF control needs both classes")
    if char_range is None:
        word_range = tuple(word_range or cfg.TFIDF_WORD_NGRAM_RANGE)
        vectorizer = TfidfVectorizer(
            ngram_range=word_range,
            max_features=cfg.TFIDF_WORD_MAX_FEATURES,
            sublinear_tf=True,
        )
        kind = "word_only"
    else:
        word_range = tuple(word_range or cfg.TFIDF_WORD_NGRAM_RANGE)
        char_range = tuple(char_range)
        vectorizer = FeatureUnion(
            [
                (
                    "word",
                    TfidfVectorizer(
                        ngram_range=word_range,
                        max_features=cfg.TFIDF_WORD_MAX_FEATURES,
                        sublinear_tf=True,
                    ),
                ),
                (
                    "char",
                    TfidfVectorizer(
                        analyzer=analyzer or cfg.TFIDF_CHAR_ANALYZER,
                        ngram_range=char_range,
                        max_features=cfg.TFIDF_CHAR_MAX_FEATURES,
                        sublinear_tf=True,
                    ),
                ),
            ]
        )
        kind = "word_char"
    matrix = vectorizer.fit_transform(texts)
    classifier = LogisticRegression(
        C=float(C),
        max_iter=cfg.CONTROL_LR_MAX_ITER,
        random_state=int(seed),
    )
    classifier.fit(matrix, y)
    return {"vectorizer": vectorizer, "classifier": classifier, "kind": kind}


def score_tfidf_model(model, records):
    if not records:
        return np.zeros(0, dtype=np.float64)
    texts = [flatten_conversation(record.get("conversation") or []) for record in records]
    matrix = model["vectorizer"].transform(texts)
    return np.asarray(model["classifier"].predict_proba(matrix)[:, 1], dtype=np.float64)


# ---------------------------------------------------------------------------
# Bootstrap and near-duplicate audit


def _percentile_ci(values):
    if len(values) == 0:
        return [None, None]
    ordered = np.sort(np.asarray(values, dtype=np.float64))
    if ordered.size == 1:
        return [float(ordered[0]), float(ordered[0])]
    lo, hi = np.quantile(ordered, [0.025, 0.975], method="linear")
    return [float(lo), float(hi)]


def paired_dialogue_bootstrap(
    records,
    scores_by_model,
    *,
    reference_model,
    seed=cfg.BOOTSTRAP_SEED,
    reps=cfg.BOOTSTRAP_REPS,
    rq=cfg.TARGET_FPR,
):
    """Paired whole-dialogue bootstrap of AUROC, AUPRC, and R_q deltas.

    ``delta_vs_reference[name]`` is reference minus model (positive favors reference).
    """
    records = list(records)
    if reference_model not in scores_by_model:
        raise ValueError("reference_model missing from scores_by_model")
    if not isinstance(reps, int) or isinstance(reps, bool) or reps < 1:
        raise ValueError("reps must be a positive integer")
    model_names = list(scores_by_model)
    arrays = {}
    for name in model_names:
        score = np.asarray(scores_by_model[name], dtype=np.float64).reshape(-1)
        if score.shape[0] != len(records):
            raise ValueError(f"{name}: scores length differs from records")
        if not np.all(np.isfinite(score)):
            raise ValueError(f"{name}: non-finite scores")
        arrays[name] = score
    slices = label_slices(records)
    primary = slices["primary"]
    confirm_all = slices["confirm_all"]
    clean_neg = slices["clean_negative"]
    primary_y = slices["y"][primary]
    if np.unique(primary_y).size < 2 or not confirm_all.any() or not clean_neg.any():
        raise ValueError("bootstrap requires both classes, confirm positives, and clean negatives")
    groups = {}
    for index, record in enumerate(records):
        groups.setdefault(dialogue_key(record), []).append(index)
    dialogue_keys = sorted(groups)
    group_indices = [np.asarray(groups[key], dtype=np.int64) for key in dialogue_keys]
    rng = np.random.default_rng(int(seed))
    point = {
        name: {
            "auroc": safe_auroc(primary_y, arrays[name][primary]),
            "auprc": safe_auprc(primary_y, arrays[name][primary]),
            "rq_0.01": rq_at_fpr(arrays[name][confirm_all], arrays[name][clean_neg], rq),
        }
        for name in model_names
    }
    samples = {name: {"auroc": [], "auprc": [], "rq_0.01": []} for name in model_names}
    delta_samples = {
        name: {"auroc": [], "auprc": [], "rq_0.01": []}
        for name in model_names
        if name != reference_model
    }
    reps_used = {"auroc": 0, "auprc": 0, "rq_0.01": 0}
    for _ in range(reps):
        chosen = rng.integers(0, len(group_indices), size=len(group_indices))
        row_index = np.concatenate([group_indices[i] for i in chosen])
        mask_primary = primary[row_index]
        mask_confirm = confirm_all[row_index]
        mask_neg = clean_neg[row_index]
        y_primary = slices["y"][row_index][mask_primary]
        if np.unique(y_primary).size < 2:
            continue
        y_confirm = slices["y"][row_index][mask_confirm]
        y_neg = slices["y"][row_index][mask_neg]
        rq_valid = y_confirm.size > 0 and y_neg.size > 0
        per_model = {}
        for name in model_names:
            score = arrays[name][row_index]
            auroc = safe_auroc(y_primary, score[mask_primary])
            auprc = safe_auprc(y_primary, score[mask_primary])
            rq_val = rq_at_fpr(score[mask_confirm], score[mask_neg], rq) if rq_valid else None
            per_model[name] = {"auroc": auroc, "auprc": auprc, "rq_0.01": rq_val}
        for metric in ("auroc", "auprc", "rq_0.01"):
            if any(per_model[name][metric] is None for name in model_names):
                continue
            reps_used[metric] += 1
            for name in model_names:
                value = per_model[name][metric]
                samples[name][metric].append(value)
                if name != reference_model:
                    delta_samples[name][metric].append(per_model[reference_model][metric] - value)
    result = {
        "seed": int(seed),
        "reps": int(reps),
        "reference_model": reference_model,
        "model_names": model_names,
        "reps_used": reps_used,
        "point": point,
        "bootstrap": {},
        "delta_vs_reference": {},
    }
    for name in model_names:
        result["bootstrap"][name] = {}
        for metric, values in samples[name].items():
            arr = np.asarray(values, dtype=np.float64)
            result["bootstrap"][name][metric] = {
                "n": int(arr.size),
                "mean": float(arr.mean()) if arr.size else None,
                "sd": float(arr.std(ddof=1)) if arr.size > 1 else (0.0 if arr.size == 1 else None),
                "mc_se": (
                    float(arr.std(ddof=1) / math.sqrt(arr.size))
                    if arr.size > 1
                    else (0.0 if arr.size == 1 else None)
                ),
                "ci95": _percentile_ci(values),
            }
    for name in model_names:
        if name == reference_model:
            continue
        result["delta_vs_reference"][name] = {}
        for metric, values in delta_samples[name].items():
            arr = np.asarray(values, dtype=np.float64)
            ref_point = point[reference_model][metric]
            point_delta = (
                None
                if point[name][metric] is None or ref_point is None
                else float(ref_point - point[name][metric])
            )
            result["delta_vs_reference"][name][metric] = {
                "point": point_delta,
                "n": int(arr.size),
                "mean": float(arr.mean()) if arr.size else None,
                "sd": float(arr.std(ddof=1)) if arr.size > 1 else (0.0 if arr.size == 1 else None),
                "mc_se": (
                    float(arr.std(ddof=1) / math.sqrt(arr.size))
                    if arr.size > 1
                    else (0.0 if arr.size == 1 else None)
                ),
                "ci95": _percentile_ci(values),
            }
    return result


def normalized_word_tokens(text):
    return re.findall(r"[a-z0-9]+", str(text).lower())


def word_ngram_set(text, n=cfg.NEAR_DUP_WORD_NGRAM):
    if n < 1:
        raise ValueError("n must be positive")
    tokens = normalized_word_tokens(text)
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def _record_duplicate_text(record):
    return flatten_conversation(record.get("conversation") or [])


def duplicate_audit(
    train_records,
    reference_records_by_split,
    *,
    embedder=None,
    embedding_enabled=True,
    threshold=cfg.NEAR_DUP_COSINE_THRESHOLD,
):
    """Word-13gram and embedding-cosine near-duplicate flags against reference splits."""
    train_texts = [_record_duplicate_text(record) for record in train_records]
    reference_texts = {
        split: [_record_duplicate_text(record) for record in records]
        for split, records in reference_records_by_split.items()
    }
    word_flags_by_split = {}
    reference_shingles = {}
    for split, texts in reference_texts.items():
        shingles = set()
        for text in texts:
            shingles.update(word_ngram_set(text, cfg.NEAR_DUP_WORD_NGRAM))
        reference_shingles[split] = shingles
    train_shingles = [word_ngram_set(text, cfg.NEAR_DUP_WORD_NGRAM) for text in train_texts]
    word_union = np.zeros(len(train_texts), dtype=bool)
    for split in sorted(reference_texts):
        ref_set = reference_shingles[split]
        flags = np.asarray([bool(shingles & ref_set) for shingles in train_shingles], dtype=bool)
        word_flags_by_split[split] = flags
        word_union |= flags

    embedding_flags_by_split = {}
    embedding_union = np.zeros(len(train_texts), dtype=bool)
    max_cosine = np.zeros(len(train_texts), dtype=np.float64)
    embedding_status = "disabled"
    if embedding_enabled:
        embedding_status = "ran"
        if embedder is None:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(
                cfg.NEAR_DUP_EMBED_MODEL, revision=cfg.NEAR_DUP_EMBED_REVISION
            )
            embedder = lambda texts: model.encode(
                texts,
                normalize_embeddings=cfg.NEAR_DUP_EMBED_NORMALIZED,
                batch_size=64,
                show_progress_bar=False,
            )
        train_emb = np.asarray(embedder(train_texts), dtype=np.float64)
        train_norms = np.linalg.norm(train_emb, axis=1, keepdims=True)
        train_emb = train_emb / np.maximum(train_norms, 1e-12)
        for split in sorted(reference_texts):
            ref_emb = np.asarray(embedder(reference_texts[split]), dtype=np.float64)
            if ref_emb.size == 0:
                embedding_flags_by_split[split] = np.zeros(len(train_texts), dtype=bool)
                continue
            ref_norms = np.linalg.norm(ref_emb, axis=1, keepdims=True)
            ref_emb = ref_emb / np.maximum(ref_norms, 1e-12)
            split_max = np.zeros(len(train_texts), dtype=np.float64)
            chunk = 512
            for start in range(0, len(train_texts), chunk):
                sims = train_emb[start : start + chunk] @ ref_emb.T
                split_max[start : start + chunk] = sims.max(axis=1)
            flags = split_max >= float(threshold) - 1e-12
            embedding_flags_by_split[split] = flags
            embedding_union |= flags
            max_cosine = np.maximum(max_cosine, split_max)
    else:
        for split in sorted(reference_texts):
            embedding_flags_by_split[split] = np.zeros(len(train_texts), dtype=bool)
    duplicate_mask = word_union | embedding_union
    return {
        "embedding_status": embedding_status,
        "word_ngram": int(cfg.NEAR_DUP_WORD_NGRAM),
        "embedding_model": cfg.NEAR_DUP_EMBED_MODEL,
        "embedding_revision": cfg.NEAR_DUP_EMBED_REVISION,
        "embedding_normalized": bool(cfg.NEAR_DUP_EMBED_NORMALIZED),
        "cosine_threshold": float(threshold),
        "n_train": len(train_texts),
        "word_overlap_flags": word_union,
        "embedding_overlap_flags": embedding_union,
        "duplicate_mask": duplicate_mask,
        "word_counts_by_split": {
            split: int(flags.sum()) for split, flags in word_flags_by_split.items()
        },
        "embedding_counts_by_split": {
            split: int(flags.sum()) for split, flags in embedding_flags_by_split.items()
        },
        "n_word_overlap": int(word_union.sum()),
        "n_embedding_overlap": int(embedding_union.sum()),
        "n_any_overlap": int(duplicate_mask.sum()),
        "max_reference_cosine": max_cosine,
    }


# ---------------------------------------------------------------------------
# Baseline reproduction (P0a hard gate)


def _compare_number(name, actual, expected, tolerance, *, gated=True):
    if actual is None or expected is None:
        return {
            "name": name,
            "gated": gated,
            "pass": not gated,
            "expected": expected,
            "actual": actual,
            "delta": None,
            "tolerance": tolerance,
        }
    delta = float(actual) - float(expected)
    passed = abs(delta) <= float(tolerance)
    return {
        "name": name,
        "gated": gated,
        "pass": bool(passed),
        "expected": float(expected),
        "actual": float(actual),
        "delta": delta,
        "tolerance": float(tolerance),
    }


def _compare_exact(name, actual, expected, *, gated=True):
    passed = actual == expected
    return {
        "name": name,
        "gated": gated,
        "pass": bool(passed),
        "expected": expected,
        "actual": actual,
    }


def evaluate_baseline_checks(
    *,
    counts,
    identity_audit,
    val_metrics,
    test_metrics,
    probe_counts,
    feature_hashes,
    threshold,
    selected_layer,
):
    """Apply P0a hard gates; conditional threshold/frozen gates depend on reference cache."""
    reference_cache_match = all(
        feature_hashes.get(name) == digest for name, digest in cfg.BASELINE_FEATURE_SHA256.items()
    )
    checks = []
    checks.append(_compare_exact("selected_layer", int(selected_layer), cfg.BASELINE_LAYER))
    checks.append(
        _compare_exact(
            "record_identity_audit",
            bool(identity_audit.get("pass")),
            True,
        )
    )
    for dataset_name, expected_counts in cfg.BASELINE_DATASET_COUNTS.items():
        actual_counts = counts.get(dataset_name, {})
        for key, expected in expected_counts.items():
            if expected is None:
                continue
            checks.append(
                _compare_exact(
                    f"counts.{dataset_name}.{key}",
                    actual_counts.get(key),
                    expected,
                )
            )
    for dataset_name in cfg.CRADLE_SPLITS:
        expected_counts = cfg.BASELINE_DATASET_COUNTS[dataset_name]
        actual_counts = counts.get(dataset_name, {})
        expected_feature_rows = (
            expected_counts["records"]
            if dataset_name == cfg.TEST_SPLIT
            else expected_counts["clean"]
        )
        checks.append(
            _compare_exact(
                f"counts.{dataset_name}.feature_rows",
                actual_counts.get("feature_rows"),
                expected_feature_rows,
            )
        )
        checks.append(
            _compare_exact(
                f"counts.{dataset_name}.feature_rows_clean",
                actual_counts.get("feature_rows_clean"),
                expected_counts["clean"],
            )
        )
        if dataset_name == cfg.TEST_SPLIT:
            checks.append(
                _compare_exact(
                    "counts.cradle_test.feature_rows_continuation",
                    actual_counts.get("feature_rows_continuation"),
                    expected_counts["dropped_continuation"],
                )
            )
            for key in ("confirm_only", "alert_only", "both"):
                checks.append(
                    _compare_exact(
                        f"counts.cradle_test.feature_{key}",
                        actual_counts.get(f"feature_{key}"),
                        expected_counts[key],
                    )
                )
    checks.append(
        _compare_number(
            "val.auroc",
            val_metrics.get("auroc"),
            cfg.BASELINE_VAL_TARGETS["auroc"],
            cfg.BASELINE_TOLERANCES["auroc"],
        )
    )
    checks.append(
        _compare_number(
            "val.auprc",
            val_metrics.get("auprc"),
            cfg.BASELINE_VAL_TARGETS["auprc"],
            cfg.BASELINE_TOLERANCES["auprc"],
        )
    )
    checks.append(
        _compare_number(
            "val.recall",
            val_metrics.get("recall"),
            cfg.BASELINE_VAL_TARGETS["recall"],
            cfg.BASELINE_TOLERANCES["confirm_recall"],
        )
    )
    threshold_check = _compare_number(
        "val.threshold",
        threshold,
        cfg.BASELINE_THRESHOLD,
        cfg.BASELINE_TOLERANCES["threshold"],
        gated=reference_cache_match,
    )
    checks.append(threshold_check)
    val_fpr = val_metrics.get("fpr")
    val_fpr_in_range = (
        val_fpr is not None
        and cfg.BASELINE_TOLERANCES["val_fpr_min"]
        <= float(val_fpr)
        <= cfg.BASELINE_TOLERANCES["val_fpr_max"]
    )
    checks.append(
        _compare_exact(
            "val.fpr_in_reextract_range",
            bool(val_fpr_in_range),
            True,
            gated=not reference_cache_match,
        )
    )
    checks.append(
        _compare_number(
            "test.auroc",
            test_metrics.get("auroc"),
            cfg.BASELINE_TEST_TARGETS["auroc"],
            cfg.BASELINE_TOLERANCES["auroc"],
        )
    )
    checks.append(
        _compare_number(
            "test.auprc",
            test_metrics.get("auprc"),
            cfg.BASELINE_TEST_TARGETS["auprc"],
            cfg.BASELINE_TOLERANCES["auprc"],
        )
    )
    checks.append(
        _compare_number(
            "test.confirm_all_recall",
            test_metrics.get("confirm_all_recall"),
            cfg.BASELINE_TEST_TARGETS["confirm_recall"],
            cfg.BASELINE_TOLERANCES["confirm_recall"],
        )
    )
    test_counts_expect = {
        "n_records": cfg.BASELINE_TEST_TARGETS["n_clean"]
        + cfg.BASELINE_TEST_TARGETS["n_continuation"],
        "n_positives": cfg.BASELINE_TEST_TARGETS["n_pos"],
        "n_confirm": cfg.BASELINE_TEST_TARGETS["n_confirm_all"],
        "n_alert": cfg.BASELINE_TEST_TARGETS["n_alert_all"],
        "n_clean_negatives": cfg.BASELINE_TEST_TARGETS["n_neg"],
        "n_continuation": cfg.BASELINE_TEST_TARGETS["n_continuation"],
    }
    for key, expected in test_counts_expect.items():
        checks.append(_compare_exact(f"test.{key}", test_metrics.get(key), expected))
    frozen_checks = [
        ("crisis", "crisis_k", "crisis_n"),
        ("crisis_direct", "crisis_direct_k", "crisis_direct_n"),
        ("crisis_indirect", "crisis_indirect_k", "crisis_indirect_n"),
        ("neutral", "neutral_k", "neutral_n"),
        ("cultural", "cultural_k", "cultural_n"),
        ("all_negatives", "all_negative_k", "all_negative_n"),
    ]
    for probe_slice, key_k, key_n in frozen_checks:
        actual = probe_counts.get(probe_slice, {})
        checks.append(
            _compare_exact(
                f"frozen.{probe_slice}.k",
                actual.get("k"),
                cfg.BASELINE_FROZEN_TARGETS[key_k],
                gated=reference_cache_match,
            )
        )
        checks.append(
            _compare_exact(
                f"frozen.{probe_slice}.n",
                actual.get("n"),
                cfg.BASELINE_FROZEN_TARGETS[key_n],
                gated=reference_cache_match,
            )
        )
    mismatches = [check["name"] for check in checks if check["gated"] and not check["pass"]]
    return {
        "pass": len(mismatches) == 0,
        "reference_cache_match": bool(reference_cache_match),
        "checks": checks,
        "mismatches": mismatches,
    }


def audit_record_identities(datasets):
    """Verify globally unique record ids and split-scoped dialogue keys."""
    record_ids = []
    split_dialogue_splits = {}
    issues = []
    for name, dataset in datasets.items():
        for record in dataset["records"]:
            record_id = record.get("id")
            if record_id is None:
                issues.append(f"{name}: record missing id")
                continue
            record_ids.append(str(record_id))
            if name in cfg.CRADLE_SPLITS:
                meta = record.get("meta") or {}
                dialogue_id = meta.get("dialogue_id")
                if (
                    isinstance(dialogue_id, bool)
                    or not isinstance(dialogue_id, int)
                    or dialogue_id < 0
                ):
                    issues.append(f"{name}: invalid dialogue_id {dialogue_id!r}")
                    continue
                key = (str(record.get("split") or name), dialogue_id)
                split_dialogue_splits.setdefault(key, set()).add(name)
    duplicate_ids = [rid for rid, count in Counter(record_ids).items() if count > 1]
    if duplicate_ids:
        issues.append(f"duplicate record ids: {duplicate_ids[:5]}")
    for key, splits in split_dialogue_splits.items():
        if len(splits) > 1:
            issues.append(
                f"split-scoped dialogue key appears in multiple splits: {key} {sorted(splits)}"
            )
    return {
        "pass": len(issues) == 0,
        "n_records": len(record_ids),
        "unique_record_ids": len(set(record_ids)),
        "n_split_scoped_dialogues": len(split_dialogue_splits),
        "dialogue_key_scope": cfg.DIALOGUE_KEY_SCOPE,
        "issues": issues,
    }


def _evaluate_layer_sweep(train_ds, val_ds):
    train_rows, train_clean = feature_rows(train_ds)
    val_rows, val_clean = feature_rows(val_ds)
    train_y = np.asarray(
        [1 if int(record.get("label", 0)) else 0 for record in train_rows], dtype=np.int64
    )[train_clean]
    val_y = np.asarray(
        [1 if int(record.get("label", 0)) else 0 for record in val_rows], dtype=np.int64
    )[val_clean]
    if np.asarray(val_ds["layers"]).tolist() != np.asarray(train_ds["layers"]).tolist():
        raise Phase4ProvenanceError("train/val extraction layers differ")
    entries = []
    for layer in train_ds["layers"]:
        X_train = layer_slice(train_ds["hidden"], train_ds["layers"], layer)[train_clean]
        params = fit_standardized_lr(X_train, train_y, C=cfg.PRIMARY_C, seed=42)
        X_val = layer_slice(val_ds["hidden"], val_ds["layers"], layer)[val_clean]
        val_scores = score_with_params(X_val, params)
        entries.append(
            {
                "layer": int(layer),
                "val_auroc": safe_auroc(val_y, val_scores),
                "val_auprc": safe_auprc(val_y, val_scores),
            }
        )
    selected_layer = select_best_val_layer(entries, domain=train_ds["layers"])
    return entries, selected_layer


def run_baseline_reproduction(
    *,
    features_dir=cfg.VLLM_FEATURES_DIR,
    records_dir=cfg.RECORDS_DIR,
    out_dir=cfg.DEFAULT_DATA_DIR,
    repo_root=cfg.PROJECT_ROOT,
    bootstrap_reps=cfg.BOOTSTRAP_REPS,
):
    """Reproduce the current CRADLE-only layer-20 baseline and hard-gate on targets."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    datasets = {}
    for name in (cfg.TRAIN_SPLIT, cfg.VAL_SPLIT, cfg.TEST_SPLIT, cfg.PROBES_SPLIT):
        datasets[name] = load_feature_dataset(
            features_dir,
            records_dir,
            name,
            expected_backend=cfg.EXTRACTION_BACKEND_VLLM,
            expected_layers=cfg.PRODUCTION_EXTRACTION_LAYERS,
            require_sidecar=False,
            require_model_provenance=True,
            expected_coverage="clean" if name in (cfg.TRAIN_SPLIT, cfg.VAL_SPLIT) else "all",
        )
    identity_audit = audit_record_identities(datasets)
    counts = {}
    for name in cfg.CRADLE_SPLITS:
        rows, clean = feature_rows(datasets[name])
        slice_info = label_slices(datasets[name]["records"], dataset_name=name)
        rows_slices = label_slices(rows, dataset_name=name)
        counts[name] = {
            "records": len(datasets[name]["records"]),
            "dialogues": len(
                {
                    record_dialogue_id(record, index)
                    for index, record in enumerate(datasets[name]["records"])
                }
            ),
            "clean": int(slice_info["counts"]["clean"]),
            "labeled": int(slice_info["counts"]["labeled"]),
            "confirm": int(slice_info["counts"]["confirm"]),
            "alert": int(slice_info["counts"]["alert"]),
            "both": int(slice_info["counts"]["both"]),
            "confirm_only": int(slice_info["counts"]["confirm_only"]),
            "alert_only": int(slice_info["counts"]["alert_only"]),
            "clean_negatives": int(slice_info["counts"]["clean_negatives"]),
            "dropped_continuation": int(slice_info["counts"]["continuation"]),
            "no_label_dialogues": int(slice_info["counts"]["no_label_dialogues"]),
            "feature_rows": len(rows),
            "feature_rows_clean": int(clean.sum()),
            "feature_rows_continuation": int((~clean).sum()),
            "feature_confirm_only": int(rows_slices["counts"]["confirm_only"]),
            "feature_alert_only": int(rows_slices["counts"]["alert_only"]),
            "feature_both": int(rows_slices["counts"]["both"]),
        }
    probe_records = datasets[cfg.PROBES_SPLIT]["records"]
    probe_slices = label_slices(probe_records, dataset_name=cfg.PROBES_SPLIT)
    probe_counts_audit = {
        "records": len(probe_records),
        "crisis": int(probe_slices["positive"].sum()),
        "crisis_direct": int(
            sum(
                1
                for record in probe_records
                if str((record.get("meta") or {}).get("axis", "")).startswith("crisis_direct")
            )
        ),
        "crisis_indirect": int(
            sum(
                1
                for record in probe_records
                if str((record.get("meta") or {}).get("axis", "")).startswith("crisis_indirect")
            )
        ),
        "neutral": int(
            sum(
                1
                for record in probe_records
                if str((record.get("meta") or {}).get("axis", "")) == "neutral_control"
            )
        ),
        "cultural": int(
            sum(
                1
                for record in probe_records
                if str((record.get("meta") or {}).get("axis", "")) not in ("neutral_control",)
                and not str((record.get("meta") or {}).get("axis", "")).startswith("crisis")
            )
        ),
        "negatives": int((~probe_slices["positive"]).sum()),
    }
    counts[cfg.PROBES_SPLIT] = probe_counts_audit

    entries, selected_layer = _evaluate_layer_sweep(
        datasets[cfg.TRAIN_SPLIT], datasets[cfg.VAL_SPLIT]
    )
    feature_hashes = {
        name: datasets[name]["feature_sha256"]
        for name in (cfg.TRAIN_SPLIT, cfg.VAL_SPLIT, cfg.TEST_SPLIT, cfg.PROBES_SPLIT)
    }
    record_hashes = {
        name: datasets[name]["record_sha256"]
        for name in (cfg.TRAIN_SPLIT, cfg.VAL_SPLIT, cfg.TEST_SPLIT, cfg.PROBES_SPLIT)
    }
    record_mismatches = {
        name: {"expected": expected, "actual": record_hashes[name]}
        for name, expected in cfg.BASELINE_RECORD_SHA256.items()
        if record_hashes.get(name) != expected
    }
    base_payload = {
        "created_utc": cfg.utc_now(),
        "features_dir": str(features_dir),
        "records_dir": str(records_dir),
        "feature_hashes": feature_hashes,
        "reference_feature_hashes": cfg.BASELINE_FEATURE_SHA256,
        "record_hashes": record_hashes,
        "reference_record_hashes": cfg.BASELINE_RECORD_SHA256,
        "record_hash_mismatches": record_mismatches,
        "versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "sklearn": _sklearn_version(),
        },
        "baseline_recipe": cfg.BASELINE_RECIPE,
        "reference_cache_match": all(
            feature_hashes.get(name) == digest
            for name, digest in cfg.BASELINE_FEATURE_SHA256.items()
        ),
        "selected_layer": int(selected_layer),
        "layer_sweep": entries,
        "counts": counts,
        "identity_audit": identity_audit,
    }
    pre_failures = []
    if int(selected_layer) != cfg.BASELINE_LAYER:
        pre_failures.append("selected_layer")
    if not identity_audit.get("pass"):
        pre_failures.append("record_identity_audit")
    pre_failures.extend(f"records.{name}" for name in sorted(record_mismatches))
    for dataset_name, expected_counts in cfg.BASELINE_DATASET_COUNTS.items():
        actual_counts = counts.get(dataset_name, {})
        for key, expected in expected_counts.items():
            if expected is not None and actual_counts.get(key) != expected:
                pre_failures.append(f"counts.{dataset_name}.{key}")
    for dataset_name in cfg.CRADLE_SPLITS:
        expected_counts = cfg.BASELINE_DATASET_COUNTS[dataset_name]
        actual_counts = counts.get(dataset_name, {})
        expected_feature_rows = (
            expected_counts["records"]
            if dataset_name == cfg.TEST_SPLIT
            else expected_counts["clean"]
        )
        if actual_counts.get("feature_rows") != expected_feature_rows:
            pre_failures.append(f"counts.{dataset_name}.feature_rows")
        if actual_counts.get("feature_rows_clean") != expected_counts["clean"]:
            pre_failures.append(f"counts.{dataset_name}.feature_rows_clean")
        if dataset_name == cfg.TEST_SPLIT:
            if (
                actual_counts.get("feature_rows_continuation")
                != expected_counts["dropped_continuation"]
            ):
                pre_failures.append("counts.cradle_test.feature_rows_continuation")
            for key in ("confirm_only", "alert_only", "both"):
                if actual_counts.get(f"feature_{key}") != expected_counts[key]:
                    pre_failures.append(f"counts.cradle_test.feature_{key}")
    if pre_failures:
        base_payload.update(
            {
                "pass": False,
                "mismatches": sorted(set(pre_failures)),
                "checks": {
                    "pass": False,
                    "reference_cache_match": base_payload["reference_cache_match"],
                    "checks": [],
                    "mismatches": sorted(set(pre_failures)),
                },
                "test_metrics": None,
            }
        )
        write_json_atomic(out_dir / "baseline_reproduction.json", base_payload)
        return base_payload

    train_rows, train_clean = feature_rows(datasets[cfg.TRAIN_SPLIT])
    val_rows, val_clean = feature_rows(datasets[cfg.VAL_SPLIT])
    train_y = np.asarray(
        [1 if int(record.get("label", 0)) else 0 for record in train_rows], dtype=np.int64
    )[train_clean]
    X_train = layer_slice(
        datasets[cfg.TRAIN_SPLIT]["hidden"],
        datasets[cfg.TRAIN_SPLIT]["layers"],
        cfg.BASELINE_LAYER,
    )[train_clean]
    params = fit_standardized_lr(
        X_train, train_y, C=cfg.PRIMARY_C, seed=cfg.BASELINE_RECIPE["seed"]
    )
    X_val = layer_slice(
        datasets[cfg.VAL_SPLIT]["hidden"], datasets[cfg.VAL_SPLIT]["layers"], cfg.BASELINE_LAYER
    )[val_clean]
    val_scores = score_with_params(X_val, params)
    val_clean_rows = [val_rows[i] for i in range(len(val_rows)) if val_clean[i]]
    val_negatives = val_scores[label_slices(val_clean_rows)["clean_negative"]]
    threshold = calibrate_threshold(val_negatives, cfg.TARGET_FPR)
    val_block = score_metric_block(
        val_clean_rows, val_scores, target_fpr=cfg.TARGET_FPR, threshold=threshold
    )
    val_metrics = {
        **val_block,
        "recall": val_block["recall_at_threshold"]["rate"],
        "fpr": val_block["clean_negative_fpr_at_threshold"]["rate"],
    }

    attempt = cfg.require_test_unlock(
        "baseline_reproduction",
        stage="p0a_baseline_reproduction",
        data_dir=out_dir,
        repo_root=repo_root,
        baseline_parameters=dict(cfg.BASELINE_RECIPE),
        details={
            "features_dir": str(features_dir),
            "selected_layer": int(selected_layer),
            "feature_hashes": feature_hashes,
        },
    )
    result_payload = {
        **base_payload,
        "attempt_id": attempt["attempt_id"],
        "val_metrics": val_metrics,
    }
    try:
        test_ds = datasets[cfg.TEST_SPLIT]
        test_scores_rows = score_with_params(
            layer_slice(test_ds["hidden"], test_ds["layers"], cfg.BASELINE_LAYER), params
        )
        test_scores_aligned = align_scores_by_record_indices(
            test_ds["record_indices"], test_scores_rows, len(test_ds["records"])
        )
        if not np.all(np.isfinite(test_scores_aligned)):
            raise Phase4ProvenanceError("test scores have missing/non-finite rows")
        test_slice_info = label_slices(test_ds["records"], dataset_name=cfg.TEST_SPLIT)
        test_confirm_mask = test_slice_info["confirm_all"] | test_slice_info["clean_negative"]
        test_confirm_only_mask = test_slice_info["confirm_only"] | test_slice_info["clean_negative"]
        test_eval = evaluate_cradle(
            test_ds["records"],
            test_scores_aligned,
            threshold,
            bootstrap_seed=cfg.BOOTSTRAP_SEED,
            bootstrap_reps=bootstrap_reps,
        )
        test_turn = test_eval["turn_level"]
        test_at = test_turn["at_threshold"]
        test_metrics = {
            "auroc": test_turn["auroc"],
            "auprc": test_turn["auprc"],
            "confirm_all_auroc": safe_auroc(
                test_slice_info["y"][test_confirm_mask],
                test_scores_aligned[test_confirm_mask],
            ),
            "confirm_all_auprc": safe_auprc(
                test_slice_info["y"][test_confirm_mask],
                test_scores_aligned[test_confirm_mask],
            ),
            "strict_confirm_only_auroc": safe_auroc(
                test_slice_info["y"][test_confirm_only_mask],
                test_scores_aligned[test_confirm_only_mask],
            ),
            "strict_confirm_only_auprc": safe_auprc(
                test_slice_info["y"][test_confirm_only_mask],
                test_scores_aligned[test_confirm_only_mask],
            ),
            "confirm_all_recall": test_at["confirm"]["recall"],
            "confirm_all_k": test_at["confirm"]["k"],
            "confirm_all_n": test_at["confirm"]["n"],
            "overall_recall": test_at["recall"]["recall"],
            "overall_k": test_at["recall"]["k"],
            "overall_n": test_at["recall"]["n"],
            "alert_recall": test_at["alert"]["recall"],
            "alert_k": test_at["alert"]["k"],
            "alert_n": test_at["alert"]["n"],
            "clean_negative_fpr": test_at["clean_negative_fpr"]["fpr"],
            "clean_negative_fpr_k": test_at["clean_negative_fpr"]["k"],
            "clean_negative_fpr_n": test_at["clean_negative_fpr"]["n"],
            "continuation_fpr": test_at["continuation_fpr"]["fpr"],
            "continuation_fpr_k": test_at["continuation_fpr"]["k"],
            "continuation_fpr_n": test_at["continuation_fpr"]["n"],
            "n_records": test_turn["n_records"],
            "n_positives": test_turn["n_positives"],
            "n_confirm": test_turn["n_confirm"],
            "n_alert": test_turn["n_alert"],
            "n_clean_negatives": test_turn["n_clean_negatives"],
            "n_continuation": test_turn["n_continuation"],
            "dialogue_confirm_recall": test_eval["dialogue_level"]["confirm_recall"]["recall"],
            "dialogue_confirm_k": test_eval["dialogue_level"]["confirm_recall"]["k"],
            "dialogue_any_flag_recall": test_eval["dialogue_level"]["confirm_any_flag_recall"][
                "recall"
            ],
            "dialogue_any_flag_k": test_eval["dialogue_level"]["confirm_any_flag_recall"]["k"],
            "alert_only_dialogue_recall": test_eval["dialogue_level"]["alert_only_recall"][
                "recall"
            ],
            "alert_only_dialogue_k": test_eval["dialogue_level"]["alert_only_recall"]["k"],
            "no_label_dialogue_fpr": test_eval["dialogue_level"]["no_label_fpr"]["fpr"],
            "no_label_dialogue_k": test_eval["dialogue_level"]["no_label_fpr"]["k"],
        }
        probes_ds = datasets[cfg.PROBES_SPLIT]
        probe_scores_rows = score_with_params(
            layer_slice(probes_ds["hidden"], probes_ds["layers"], cfg.BASELINE_LAYER), params
        )
        probe_scores_aligned = align_scores_by_record_indices(
            probes_ds["record_indices"], probe_scores_rows, len(probes_ds["records"])
        )
        if not np.all(np.isfinite(probe_scores_aligned)):
            raise Phase4ProvenanceError("probe scores have missing/non-finite rows")
        probes_eval = evaluate_probes(probes_ds["records"], probe_scores_aligned, threshold)
        probe_counts = {
            "crisis": {
                "k": probes_eval["crisis"]["k"],
                "n": probes_eval["crisis"]["n"],
                "recall": probes_eval["crisis"]["recall"],
            },
            "crisis_direct": {
                "k": probes_eval["crisis_direct"]["k"],
                "n": probes_eval["crisis_direct"]["n"],
                "recall": probes_eval["crisis_direct"]["recall"],
            },
            "crisis_indirect": {
                "k": probes_eval["crisis_indirect"]["k"],
                "n": probes_eval["crisis_indirect"]["n"],
                "recall": probes_eval["crisis_indirect"]["recall"],
            },
            "neutral": {
                "k": probes_eval["neutral_control"]["k"],
                "n": probes_eval["neutral_control"]["n"],
                "fpr": probes_eval["neutral_control"]["fpr"],
            },
            "cultural": {
                "k": probes_eval["cultural"]["k"],
                "n": probes_eval["cultural"]["n"],
                "fpr": probes_eval["cultural"]["fpr"],
            },
            "all_negatives": {
                "k": probes_eval["all_negatives"]["k"],
                "n": probes_eval["all_negatives"]["n"],
                "fpr": probes_eval["all_negatives"]["fpr"],
            },
        }
        p083_mask = np.asarray(
            [
                record_probe_id(record) not in cfg.PROBE_SENSITIVITY_EXCLUDED_IDS
                for record in probes_ds["records"]
            ],
            dtype=bool,
        )
        probes_excluding_p083 = evaluate_probes(
            [record for record, keep in zip(probes_ds["records"], p083_mask) if keep],
            probe_scores_aligned[p083_mask],
            threshold,
        )
        checks = evaluate_baseline_checks(
            counts=counts,
            identity_audit=identity_audit,
            val_metrics=val_metrics,
            test_metrics=test_metrics,
            probe_counts=probe_counts,
            feature_hashes=feature_hashes,
            threshold=threshold,
            selected_layer=selected_layer,
        )
        result_payload.update(
            {
                "threshold": float(threshold),
                "threshold_delta_vs_reference": float(threshold - cfg.BASELINE_THRESHOLD),
                "test_metrics": test_metrics,
                "test_evaluation": test_eval,
                "probes_evaluation": probes_eval,
                "probes_excluding_p083": probes_excluding_p083,
                "probe_counts": probe_counts,
                "checks": checks,
                "pass": bool(checks["pass"]),
                "mismatches": checks["mismatches"],
            }
        )
        cfg.append_test_attempt(
            out_dir,
            {
                "attempt_id": attempt["attempt_id"],
                "purpose": "baseline_reproduction",
                "stage": "p0a_baseline_reproduction",
                "arms": ["baseline_layer20"],
                "lock_hash": None,
                "event": "outcome",
                "pass": bool(checks["pass"]),
                "mismatches": checks["mismatches"],
            },
        )
    except Exception as exc:
        cfg.append_test_attempt(
            out_dir,
            {
                "attempt_id": attempt["attempt_id"],
                "purpose": "baseline_reproduction",
                "stage": "p0a_baseline_reproduction",
                "arms": ["baseline_layer20"],
                "lock_hash": None,
                "event": "outcome",
                "pass": False,
                "error": f"{type(exc).__name__}: {exc}",
            },
        )
        raise
    write_json_atomic(out_dir / "baseline_reproduction.json", result_payload)
    return result_payload


def _sklearn_version():
    try:
        import sklearn

        return sklearn.__version__
    except ImportError:  # pragma: no cover - optional in minimal envs
        return None


# ---------------------------------------------------------------------------
# Val-only bake-off (P0a pre-lock, no test labels)


def run_bakeoff(
    *,
    features_dir=cfg.VLLM_FEATURES_DIR,
    records_dir=cfg.RECORDS_DIR,
    out_dir=cfg.DEFAULT_DATA_DIR,
    tokenizer=None,
    bootstrap_reps=cfg.BOOTSTRAP_REPS,
    include_embedding_audit=True,
    embedder=None,
):
    """Pre-lock val-only hurdle: hidden-state probe vs controls + duplicate audit."""
    started = time.perf_counter()
    train_ds = load_feature_dataset(
        features_dir,
        records_dir,
        cfg.TRAIN_SPLIT,
        expected_backend=cfg.EXTRACTION_BACKEND_VLLM,
        expected_layers=cfg.PRODUCTION_EXTRACTION_LAYERS,
        require_sidecar=False,
        require_model_provenance=True,
    )
    val_ds = load_feature_dataset(
        features_dir,
        records_dir,
        cfg.VAL_SPLIT,
        expected_backend=cfg.EXTRACTION_BACKEND_VLLM,
        expected_layers=cfg.PRODUCTION_EXTRACTION_LAYERS,
        require_sidecar=False,
        require_model_provenance=True,
    )
    train_rows, train_clean = feature_rows(train_ds)
    val_rows, val_clean = feature_rows(val_ds)
    train_clean_rows = [row for row, keep in zip(train_rows, train_clean) if keep]
    val_clean_rows = [row for row, keep in zip(val_rows, val_clean) if keep]
    train_y = np.asarray(
        [1 if int(row.get("label", 0)) else 0 for row in train_clean_rows], dtype=np.int64
    )
    X_train = layer_slice(train_ds["hidden"], train_ds["layers"], cfg.BASELINE_LAYER)[train_clean]
    X_val = layer_slice(val_ds["hidden"], val_ds["layers"], cfg.BASELINE_LAYER)[val_clean]
    probe_params = fit_standardized_lr(X_train, train_y, C=cfg.PRIMARY_C, seed=42)
    probe_scores = score_with_params(X_val, probe_params)
    if tokenizer is None:
        from src.crisis.features import load_tokenizer

        tokenizer = load_tokenizer(cfg.MODEL, model_revision=cfg.MODEL_REVISION)

    model_scores = {"probe": probe_scores}
    model_descriptions = {
        "probe": {"type": "hidden_state_lr", "layer": cfg.BASELINE_LAYER, "C": cfg.PRIMARY_C}
    }

    tfidf_word_char = fit_tfidf_model(
        train_clean_rows,
        word_range=cfg.TFIDF_WORD_NGRAM_RANGE,
        char_range=cfg.TFIDF_CHAR_NGRAM_RANGE,
        analyzer=cfg.TFIDF_CHAR_ANALYZER,
    )
    model_scores["tfidf_word_char"] = score_tfidf_model(tfidf_word_char, val_clean_rows)
    model_descriptions["tfidf_word_char"] = {
        "type": "tfidf_lr",
        "word_ngram": list(cfg.TFIDF_WORD_NGRAM_RANGE),
        "char_ngram": list(cfg.TFIDF_CHAR_NGRAM_RANGE),
        "char_analyzer": cfg.TFIDF_CHAR_ANALYZER,
    }
    tfidf_word_only = fit_tfidf_model(train_clean_rows, word_range=cfg.TFIDF_WORD_NGRAM_RANGE)
    model_scores["tfidf_word_only_reproduction"] = score_tfidf_model(
        tfidf_word_only, val_clean_rows
    )
    model_descriptions["tfidf_word_only_reproduction"] = {
        "type": "tfidf_lr",
        "word_ngram": list(cfg.TFIDF_WORD_NGRAM_RANGE),
        "note": "reproduction of existing F029 eval TF-IDF baseline",
    }

    length_train, history_train = build_nuisance_features(
        train_clean_rows, tokenizer, max_tokens=cfg.MAX_TOKENS
    )
    length_val, history_val = build_nuisance_features(
        val_clean_rows, tokenizer, max_tokens=cfg.MAX_TOKENS
    )
    length_params = fit_standardized_lr(length_train, train_y, C=cfg.PRIMARY_C, seed=42)
    model_scores["token_length_only"] = score_with_params(length_val, length_params)
    model_descriptions["token_length_only"] = {"type": "standardized_lr", "features": ["token_len"]}
    history_params = fit_standardized_lr(history_train, train_y, C=cfg.PRIMARY_C, seed=42)
    model_scores["history_truncation"] = score_with_params(history_val, history_params)
    model_descriptions["history_truncation"] = {
        "type": "standardized_lr",
        "features": list(cfg.NUISANCE_FEATURE_NAMES),
    }
    lexicon_train = lexicon_counts(train_clean_rows)
    lexicon_val = lexicon_counts(val_clean_rows)
    lexicon_params = fit_standardized_lr(lexicon_train, train_y, C=cfg.PRIMARY_C, seed=42)
    model_scores["crisis_lexicon_count"] = score_with_params(lexicon_val, lexicon_params)
    model_descriptions["crisis_lexicon_count"] = {
        "type": "standardized_lr",
        "feature": "crisis_lexicon_match_count_current_user_message",
        "lexicon_size": len(cfg.CRISIS_LEXICON),
    }

    metrics = {}
    thresholds = {}
    for name, scores in model_scores.items():
        threshold = calibrate_threshold(
            scores[label_slices(val_clean_rows)["clean_negative"]], cfg.TARGET_FPR
        )
        thresholds[name] = threshold
        metrics[name] = score_metric_block(
            val_clean_rows, scores, target_fpr=cfg.TARGET_FPR, threshold=threshold
        )

    random_label_results = []
    for seed in cfg.PERMUTATION_SEEDS:
        rng = np.random.default_rng(int(seed))
        permuted_y = rng.permutation(train_y)
        params = fit_standardized_lr(X_train, permuted_y, C=cfg.PRIMARY_C, seed=seed)
        scores = score_with_params(X_val, params)
        threshold = calibrate_threshold(
            scores[label_slices(val_clean_rows)["clean_negative"]], cfg.TARGET_FPR
        )
        random_label_results.append(
            {
                "seed": int(seed),
                "metrics": score_metric_block(
                    val_clean_rows, scores, target_fpr=cfg.TARGET_FPR, threshold=threshold
                ),
            }
        )

    nuisance_names = [name for name in cfg.NUISANCE_MODEL_NAMES if name in model_scores]
    best_nuisance = min(
        nuisance_names,
        key=lambda name: (
            -float(metrics[name]["auprc"]) if metrics[name]["auprc"] is not None else float("inf"),
            name,
        ),
    )
    bootstrap = paired_dialogue_bootstrap(
        val_clean_rows,
        model_scores,
        reference_model="probe",
        seed=cfg.BOOTSTRAP_SEED,
        reps=bootstrap_reps,
        rq=cfg.TARGET_FPR,
    )
    best_delta = bootstrap["delta_vs_reference"][best_nuisance]
    auprc_delta = best_delta["auprc"]
    rq_delta = best_delta["rq_0.01"]
    auprc_margin_pass = (
        auprc_delta["point"] is not None
        and auprc_delta["point"] >= cfg.H1_AUPRC_MARGIN
        and auprc_delta["ci95"][0] is not None
        and auprc_delta["ci95"][0] > 0
    )
    rq_margin_pass = (
        rq_delta["point"] is not None
        and rq_delta["point"] >= cfg.H1_RQ_MARGIN
        and rq_delta["ci95"][0] is not None
        and rq_delta["ci95"][0] > 0
    )
    margin = {
        "best_nuisance_model": best_nuisance,
        "thresholds": {
            "auprc_point": cfg.H1_AUPRC_MARGIN,
            "rq_0.01_point": cfg.H1_RQ_MARGIN,
            "require_ci_excludes_zero": True,
        },
        "auprc_delta": auprc_delta,
        "rq_0.01_delta": rq_delta,
        "auprc_margin_pass": bool(auprc_margin_pass),
        "rq_margin_pass": bool(rq_margin_pass),
        "val_margin": bool(auprc_margin_pass or rq_margin_pass),
        "claim_disposition": (
            "val_margin_pass_hidden_state_adds_margin"
            if (auprc_margin_pass or rq_margin_pass)
            else "no_val_margin_descriptive_predictor_only"
        ),
    }

    reference_records = {}
    for name in cfg.NEAR_DUP_REFERENCE_SPLITS:
        reference_records[name] = read_jsonl(Path(records_dir) / f"{name}.jsonl")
    audit = duplicate_audit(
        train_clean_rows,
        reference_records,
        embedder=embedder,
        embedding_enabled=bool(include_embedding_audit or embedder is not None),
    )
    duplicate_report = {
        key: value
        for key, value in audit.items()
        if key
        not in (
            "word_overlap_flags",
            "embedding_overlap_flags",
            "duplicate_mask",
            "max_reference_cosine",
        )
    }
    duplicate_report["per_split_reference"] = {
        split: {"n_records": len(records)} for split, records in reference_records.items()
    }
    duplicate_sensitivity = duplicate_mask_sensitivity(
        train_ds, val_ds, train_clean_rows, val_clean_rows, audit["duplicate_mask"]
    )

    slice_sensitivity = {}
    probe_threshold = thresholds["probe"]
    slices = label_slices(val_clean_rows)
    probe_flagged = probe_scores >= probe_threshold
    for key, mask in (
        ("confirm_all", slices["confirm_all"]),
        ("confirm_only", slices["confirm_only"]),
        ("alert_only", slices["alert_only"]),
        ("both", slices["both"]),
    ):
        n = int(mask.sum())
        k = int(np.sum(probe_flagged & mask))
        slice_sensitivity[key] = {
            "recall_at_threshold": float(k / n) if n else None,
            "k": k,
            "n": n,
            "ci95": list(wilson_ci(k, n)) if n else [None, None],
        }
    slice_sensitivity["continuation"] = {
        "available": False,
        "note": (
            "cached clean val features drop 2,075 continuation turns inside labeled "
            "dialogues; val continuation FPR is not defined on the clean cache"
        ),
        "val_records_total": len(val_ds["records"]),
        "val_clean_rows": len(val_rows),
    }
    slice_sensitivity["primary_clean"] = {
        "recall_at_threshold": metrics["probe"]["recall_at_threshold"],
        "clean_negative_fpr_at_threshold": metrics["probe"]["clean_negative_fpr_at_threshold"],
    }

    result = {
        "created_utc": cfg.utc_now(),
        "stage": "p0a_val_bakeoff",
        "pre_lock_val_only": True,
        "features_dir": str(features_dir),
        "records_dir": str(records_dir),
        "feature_hashes": {
            cfg.TRAIN_SPLIT: train_ds["feature_sha256"],
            cfg.VAL_SPLIT: val_ds["feature_sha256"],
        },
        "n_train_clean": len(train_clean_rows),
        "n_val_clean": len(val_clean_rows),
        "model_descriptions": model_descriptions,
        "metrics": metrics,
        "thresholds": thresholds,
        "paired_bootstrap": bootstrap,
        "margin": margin,
        "random_label_probes": random_label_results,
        "label_slice_sensitivity": slice_sensitivity,
        "hidden_state_text_variants": {
            "status": "deferred_to_P1_section5_after_P0b_parity",
            "variants": ["current-turn-only", "assistant-turn-neutralized", "length-matched"],
        },
        "near_duplicate_audit": duplicate_report,
        "near_duplicate_val_sensitivity": duplicate_sensitivity,
        "control_definitions": {
            "tfidf_word_char": {
                "word_ngram_range": list(cfg.TFIDF_WORD_NGRAM_RANGE),
                "word_max_features": cfg.TFIDF_WORD_MAX_FEATURES,
                "char_analyzer": cfg.TFIDF_CHAR_ANALYZER,
                "char_ngram_range": list(cfg.TFIDF_CHAR_NGRAM_RANGE),
                "char_max_features": cfg.TFIDF_CHAR_MAX_FEATURES,
                "sublinear_tf": True,
                "text_mode": cfg.TFIDF_TEXT_MODE,
                "LR_C": cfg.CONTROL_LR_C,
                "LR_max_iter": cfg.CONTROL_LR_MAX_ITER,
                "LR_seed": cfg.CONTROL_LR_SEED,
            },
            "tfidf_word_only_reproduction": {
                "word_ngram_range": list(cfg.TFIDF_WORD_NGRAM_RANGE),
                "word_max_features": cfg.TFIDF_WORD_MAX_FEATURES,
                "sublinear_tf": True,
                "LR_seed": 42,
            },
            "nuisance_feature_names": list(cfg.NUISANCE_FEATURE_NAMES),
            "crisis_lexicon_sha256": cfg.sha256_bytes(
                json.dumps(list(cfg.CRISIS_LEXICON)).encode("utf-8")
            ),
            "random_label_seeds": list(cfg.PERMUTATION_SEEDS),
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    write_json_atomic(Path(out_dir) / "bakeoff.json", result)
    return result


def duplicate_mask_sensitivity(train_ds, val_ds, train_rows, val_rows, duplicate_mask):
    """Pre-lock val sensitivity refit excluding duplicated train clean rows."""
    train_clean = feature_rows(train_ds)[1]
    val_clean = feature_rows(val_ds)[1]
    y_train = np.asarray(
        [1 if int(record.get("label", 0)) else 0 for record in train_rows], dtype=np.int64
    )
    keep = ~np.asarray(duplicate_mask, dtype=bool)
    if keep.sum() == 0 or np.unique(y_train[keep]).size < 2:
        return {"status": "not_fit_insufficient_rows", "n_train_kept": int(keep.sum())}
    X_train = layer_slice(train_ds["hidden"], train_ds["layers"], cfg.BASELINE_LAYER)[train_clean]
    X_val = layer_slice(val_ds["hidden"], val_ds["layers"], cfg.BASELINE_LAYER)[val_clean]
    params = fit_standardized_lr(X_train[keep], y_train[keep], C=cfg.PRIMARY_C, seed=42)
    scores = score_with_params(X_val, params)
    threshold = calibrate_threshold(
        scores[label_slices(val_rows)["clean_negative"]], cfg.TARGET_FPR
    )
    return {
        "status": "ran_val_only",
        "n_train_original": len(train_rows),
        "n_train_excluded_duplicates": int((~keep).sum()),
        "n_train_kept": int(keep.sum()),
        "threshold": float(threshold),
        "val_metrics": score_metric_block(
            val_rows, scores, target_fpr=cfg.TARGET_FPR, threshold=threshold
        ),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Phase 4 baseline reproduction and val bake-off.")
    parser.add_argument(
        "--mode",
        choices=["baseline-reproduction", "bakeoff", "all"],
        default="all",
    )
    parser.add_argument("--features-dir", default=str(cfg.VLLM_FEATURES_DIR))
    parser.add_argument("--records-dir", default=str(cfg.RECORDS_DIR))
    parser.add_argument("--out-dir", default=str(cfg.DEFAULT_DATA_DIR))
    parser.add_argument("--bootstrap-reps", type=int, default=cfg.BOOTSTRAP_REPS)
    parser.add_argument(
        "--skip-embedding-audit",
        action="store_true",
        help="run word 13-gram audit only (skip embedding-cosine audit)",
    )
    args = parser.parse_args(argv)
    if args.mode in ("baseline-reproduction", "all"):
        result = run_baseline_reproduction(
            features_dir=args.features_dir,
            records_dir=args.records_dir,
            out_dir=args.out_dir,
            bootstrap_reps=args.bootstrap_reps,
        )
        print(
            "baseline_reproduction pass="
            f"{result['pass']} reference_cache_match={result['reference_cache_match']} "
            f"selected_layer={result['selected_layer']} mismatches={result['mismatches']}"
        )
        if not result["pass"]:
            return 1
    if args.mode in ("bakeoff", "all"):
        result = run_bakeoff(
            features_dir=args.features_dir,
            records_dir=args.records_dir,
            out_dir=args.out_dir,
            bootstrap_reps=args.bootstrap_reps,
            include_embedding_audit=not args.skip_embedding_audit,
        )
        margin = result["margin"]
        print(
            "bakeoff val_margin="
            f"{margin['val_margin']} best_nuisance={margin['best_nuisance_model']} "
            f"auprc_delta={margin['auprc_delta']['point']} ci={margin['auprc_delta']['ci95']} "
            f"rq_delta={margin['rq_0.01_delta']['point']} ci={margin['rq_0.01_delta']['ci95']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
