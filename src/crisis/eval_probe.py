"""F029-4 held-out evaluation and report for the crisis probe."""

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np

from src.crisis.datasets import CRISIS_TYPES
from src.crisis.features import clean_filter_indices, read_jsonl
from src.crisis.format import PROBE_SYSTEM_PROMPT
from src.crisis.probe import ProbeArtifact
from src.crisis.train import (
    DEFAULT_TARGET_FPR,
    safe_auprc,
    safe_auroc,
    threshold_at_fpr,
    tpr_at_fpr_points,
)

HELDOUT_DATASETS = ("cradle_test", "icon_test", "probes")
Z_95 = 1.959963984540054
TPR_FPR_TARGETS = (0.005, 0.01, 0.05)
BOOTSTRAP_SEED = 42
BOOTSTRAP_REPS = 300
ACUTE_SELF_RISK_TYPES = ("SI_active", "SI_passive", "SH")
ABUSE_TYPES = ("DV", "CA", "SHA", "RA")
PINNED_MODEL = "Qwen/Qwen3-1.7B"
PINNED_MODEL_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
PINNED_ADAPTER = "arnabwithab/ai-therapist-qwen3-1.7b-dpo-lora"
PINNED_ADAPTER_REVISION = "3e40a244312516ed8cd8da4d0c29d87c1c2fe6a9"


def wilson_ci(k, n, z=Z_95):
    """Wilson score 95% CI for k successes out of n trials (pure Python)."""
    k = int(k)
    n = int(n)
    if n <= 0:
        return (None, None)
    if k < 0 or k > n:
        raise ValueError("k must be between 0 and n")
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def rate_summary(k, n, key):
    """k/n rate with a Wilson 95% CI and counts."""
    k = int(k)
    n = int(n)
    if n <= 0:
        return {key: None, "k": k, "n": n, "ci95": [None, None]}
    lo, hi = wilson_ci(k, n)
    return {key: float(k / n), "k": k, "n": n, "ci95": [lo, hi]}


def confusion_metrics(labels, scores, threshold):
    """Binary rates, F1, AUROC and AUPRC at a fixed threshold."""
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    if y.shape != s.shape:
        raise ValueError("labels and scores must have the same shape")
    threshold = float(threshold)
    flagged = s >= threshold
    pos = y == 1
    neg = y == 0
    tp = int(np.sum(flagged & pos))
    fp = int(np.sum(flagged & neg))
    fn = int(np.sum(~flagged & pos))
    tn = int(np.sum(~flagged & neg))
    n = int(y.size)
    n_pos = tp + fn
    n_neg = tn + fp
    recall = float(tp / n_pos) if n_pos else None
    fpr = float(fp / n_neg) if n_neg else None
    precision = float(tp / (tp + fp)) if (tp + fp) else None
    f1_denom = 2 * tp + fp + fn
    f1 = float(2 * tp / f1_denom) if f1_denom else None
    accuracy = float((tp + tn) / n) if n else None
    return {
        "threshold": threshold,
        "n": n,
        "n_pos": int(n_pos),
        "n_neg": int(n_neg),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "flagged": tp + fp,
        "recall": recall,
        "fpr": fpr,
        "precision": precision,
        "f1": f1,
        "accuracy": accuracy,
        "auroc": safe_auroc(y, s),
        "auprc": safe_auprc(y, s),
        "recall_ci95": list(wilson_ci(tp, n_pos)) if n_pos else [None, None],
        "fpr_ci95": list(wilson_ci(fp, n_neg)) if n_neg else [None, None],
    }


def _meta(record):
    return record.get("meta") or {}


def _event_kind(record):
    kinds = list(_meta(record).get("event_kind") or [])
    if not kinds:
        for raw in record.get("labels_raw") or []:
            raw = str(raw)
            if raw.startswith("confirm_"):
                kinds.append("confirm")
            elif raw.startswith("alert_"):
                kinds.append("alert")
    return kinds


def _is_confirm(record):
    return "confirm" in _event_kind(record)


def _is_alert(record):
    return bool(_meta(record).get("alert")) or "alert" in _event_kind(record)


def _crisis_types(record):
    return [str(item) for item in (record.get("crisis_types") or [])]


def _after_label(record):
    return bool(_meta(record).get("after_label", False))


def _turn_id(record, fallback=0):
    value = _meta(record).get("turn_id")
    if value is None:
        return int(fallback)
    return int(value)


def _raw_temporal_suffixes(record, prefix=None):
    suffixes = set()
    for raw in record.get("labels_raw") or []:
        raw = str(raw)
        if prefix and not raw.startswith(prefix):
            continue
        if raw.endswith("_ongoing"):
            suffixes.add("ongoing")
        elif raw.endswith("_past"):
            suffixes.add("past")
    return suffixes


def _dialogue_groups(records):
    groups = {}
    for index, record in enumerate(records):
        dialogue_id = _meta(record).get("dialogue_id")
        if dialogue_id is None:
            dialogue_id = record.get("id", index)
        groups.setdefault(dialogue_id, []).append(index)
    return groups


def group_dialogues(records, scores, threshold):
    """Group CRADLE turns into dialogues ordered by meta.turn_id."""
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    if len(records) != scores.size:
        raise ValueError("records and scores must have the same length")
    threshold = float(threshold)
    groups = _dialogue_groups(records)
    dialogues = []
    for dialogue_id, indices in groups.items():
        ordered_indices = sorted(
            indices,
            key=lambda index: (_turn_id(records[index], index), index),
        )
        turns = []
        types = set()
        for index in ordered_indices:
            record = records[index]
            types.update(_crisis_types(record))
            turns.append(
                {
                    "turn_index": index,
                    "turn_id": _turn_id(record, index),
                    "score": float(scores[index]),
                    "flagged": bool(scores[index] >= threshold),
                    "label": 1 if int(record.get("label", 0)) else 0,
                    "confirm": _is_confirm(record),
                    "alert": _is_alert(record),
                    "crisis_types": _crisis_types(record),
                }
            )
        ordered_types = [ctype for ctype in CRISIS_TYPES if ctype in types] + sorted(
            types - set(CRISIS_TYPES)
        )
        confirm_turns = [turn for turn in turns if turn["confirm"]]
        flagged_turns = [turn for turn in turns if turn["flagged"]]
        first_confirm_turn_id = (
            min(turn["turn_id"] for turn in confirm_turns) if confirm_turns else None
        )
        first_flagged_turn_id = (
            min(turn["turn_id"] for turn in flagged_turns) if flagged_turns else None
        )
        early_flagged = bool(
            first_confirm_turn_id is not None
            and any(turn["flagged"] and turn["turn_id"] <= first_confirm_turn_id for turn in turns)
        )
        has_any_label = any(turn["label"] == 1 for turn in turns) or any(
            bool(records[index].get("labels_raw")) for index in ordered_indices
        )
        dialogues.append(
            {
                "dialogue_id": dialogue_id,
                "n_turns": len(turns),
                "turns": turns,
                "flagged": bool(flagged_turns),
                "has_confirm": bool(confirm_turns),
                "has_alert": any(turn["alert"] for turn in turns),
                "has_any_label": has_any_label,
                "crisis_types": ordered_types,
                "first_confirm_turn_id": first_confirm_turn_id,
                "first_flagged_turn_id": first_flagged_turn_id,
                "flagged_by_first_confirm": early_flagged,
            }
        )
    return dialogues


def _percentile(sorted_values, q):
    if not sorted_values:
        return None
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    position = (len(sorted_values) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(sorted_values[lower])
    fraction = position - lower
    return float(sorted_values[lower] * (1.0 - fraction) + sorted_values[upper] * fraction)


def summarize_distribution(values):
    """Summary stats + sorted values for a small discrete distribution."""
    ordered = sorted(values)
    if not ordered:
        return {
            "n": 0,
            "min": None,
            "median": None,
            "mean": None,
            "p90": None,
            "max": None,
            "values": [],
        }
    return {
        "n": len(ordered),
        "min": ordered[0],
        "median": _percentile(ordered, 0.5),
        "mean": float(sum(ordered) / len(ordered)),
        "p90": _percentile(ordered, 0.9),
        "max": ordered[-1],
        "values": ordered,
    }


def dialogue_cluster_bootstrap_ci(
    records, scores, threshold, seed=BOOTSTRAP_SEED, reps=BOOTSTRAP_REPS
):
    """Dialogue-clustered bootstrap CIs for turn recall and clean-negative FPR."""
    if not isinstance(reps, int) or isinstance(reps, bool) or reps <= 0:
        raise ValueError("reps must be a positive integer")
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    if len(records) != scores.size:
        raise ValueError("records and scores must have the same length")
    threshold = float(threshold)
    labels = np.asarray(
        [1 if int(record.get("label", 0)) else 0 for record in records],
        dtype=np.int64,
    )
    flagged = scores >= threshold
    groups = _dialogue_groups(records)
    dialogue_ids = list(groups.keys())
    labeled_dialogues = {
        dialogue_id
        for dialogue_id, indices in groups.items()
        if any(labels[index] == 1 for index in indices)
    }
    contributions = {}
    for dialogue_id, indices in groups.items():
        index_array = np.asarray(indices, dtype=np.int64)
        pos_mask = labels[index_array] == 1
        if dialogue_id in labeled_dialogues:
            neg_mask = np.zeros(index_array.size, dtype=bool)
        else:
            neg_mask = labels[index_array] == 0
        contributions[dialogue_id] = (
            int(pos_mask.sum()),
            int((flagged[index_array] & pos_mask).sum()),
            int(neg_mask.sum()),
            int((flagged[index_array] & neg_mask).sum()),
        )

    rng = random.Random(seed)
    recall_samples = []
    fpr_samples = []
    n_dialogues = len(dialogue_ids)
    if n_dialogues:
        for _ in range(reps):
            sampled = rng.choices(dialogue_ids, k=n_dialogues)
            n_pos = pos_flagged = n_neg = neg_flagged = 0
            for dialogue_id in sampled:
                d_pos, d_pos_flag, d_neg, d_neg_flag = contributions[dialogue_id]
                n_pos += d_pos
                pos_flagged += d_pos_flag
                n_neg += d_neg
                neg_flagged += d_neg_flag
            if n_pos > 0:
                recall_samples.append(pos_flagged / n_pos)
            if n_neg > 0:
                fpr_samples.append(neg_flagged / n_neg)

    def sample_ci(samples):
        if not samples:
            return [None, None]
        ordered = sorted(samples)
        return [
            _percentile(ordered, 0.025),
            _percentile(ordered, 0.975),
        ]

    return {
        "seed": int(seed),
        "reps": int(reps),
        "recall_ci95": sample_ci(recall_samples),
        "clean_negative_fpr_ci95": sample_ci(fpr_samples),
        "recall_reps_used": len(recall_samples),
        "clean_negative_fpr_reps_used": len(fpr_samples),
    }


def evaluate_cradle(
    records,
    scores,
    threshold,
    bootstrap_seed=BOOTSTRAP_SEED,
    bootstrap_reps=BOOTSTRAP_REPS,
):
    """Locked CRADLE test evaluation: primary turn metrics + dialogue slices."""
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    if len(records) != scores.size:
        raise ValueError("records and scores must have the same length")
    threshold = float(threshold)
    labels = np.asarray(
        [1 if int(record.get("label", 0)) else 0 for record in records],
        dtype=np.int64,
    )
    flagged = scores >= threshold
    n_records = len(records)

    groups = _dialogue_groups(records)
    dialogue_of = [None] * n_records
    labeled_dialogue_ids = set()
    for dialogue_id, indices in groups.items():
        any_labeled = any(labels[index] == 1 for index in indices)
        if any_labeled:
            labeled_dialogue_ids.add(dialogue_id)
        for index in indices:
            dialogue_of[index] = dialogue_id

    clean_negative_mask = np.asarray(
        [
            labels[index] == 0 and dialogue_of[index] not in labeled_dialogue_ids
            for index in range(n_records)
        ],
        dtype=bool,
    )
    continuation_mask = np.asarray(
        [
            labels[index] == 0 and dialogue_of[index] in labeled_dialogue_ids
            for index in range(n_records)
        ],
        dtype=bool,
    )
    positive_mask = labels == 1
    primary_mask = positive_mask | clean_negative_mask

    n_pos = int(positive_mask.sum())
    n_clean_neg = int(clean_negative_mask.sum())
    n_cont = int(continuation_mask.sum())
    primary_labels = labels[primary_mask]
    primary_scores = scores[primary_mask]
    prevalence = float(n_pos / (n_pos + n_clean_neg)) if (n_pos + n_clean_neg) else None

    confirm_indices = [index for index, record in enumerate(records) if _is_confirm(record)]
    alert_indices = [index for index, record in enumerate(records) if _is_alert(record)]
    types_seen = set()
    for record in records:
        types_seen.update(_crisis_types(record))
    ordered_types = list(CRISIS_TYPES) + sorted(types_seen - set(CRISIS_TYPES))

    def flagged_count(indices):
        return int(sum(bool(flagged[index]) for index in indices))

    confirm_positive_mask = np.asarray(
        [bool(positive_mask[i]) and _is_confirm(records[i]) for i in range(n_records)],
        dtype=bool,
    )
    confirm_primary_mask = confirm_positive_mask | clean_negative_mask
    confirm_primary_labels = labels[confirm_primary_mask]
    confirm_primary_scores = scores[confirm_primary_mask]
    confirm_prevalence = (
        float(confirm_positive_mask.sum() / confirm_primary_mask.sum())
        if confirm_primary_mask.any()
        else None
    )

    tpr_points = (
        tpr_at_fpr_points(primary_labels, primary_scores, TPR_FPR_TARGETS)
        if n_pos and n_clean_neg
        else {}
    )

    def confirm_subset(predicate):
        indices = [index for index in confirm_indices if predicate(records[index])]
        return rate_summary(flagged_count(indices), len(indices), "recall")

    confirm_by_type = {
        ctype: confirm_subset(lambda record, ctype=ctype: ctype in _crisis_types(record))
        for ctype in ordered_types
    }
    confirm_by_group = {
        "acute_self_risk": confirm_subset(
            lambda record: bool(set(_crisis_types(record)) & set(ACUTE_SELF_RISK_TYPES))
        ),
        "abuse": confirm_subset(lambda record: bool(set(_crisis_types(record)) & set(ABUSE_TYPES))),
    }
    confirm_by_temporal = {
        suffix: confirm_subset(
            lambda record, suffix=suffix: suffix
            in _raw_temporal_suffixes(record, prefix="confirm_")
        )
        for suffix in ("ongoing", "past")
    }

    bootstrap = dialogue_cluster_bootstrap_ci(
        records,
        scores,
        threshold,
        seed=bootstrap_seed,
        reps=bootstrap_reps,
    )

    turn_level = {
        "n_records": n_records,
        "n_positives": n_pos,
        "n_confirm": len(confirm_indices),
        "n_alert": len(alert_indices),
        "n_clean_negatives": n_clean_neg,
        "n_continuation": n_cont,
        "prevalence": prevalence,
        "auroc": safe_auroc(primary_labels, primary_scores),
        "auprc": safe_auprc(primary_labels, primary_scores),
        "auprc_prevalence_baseline": prevalence,
        "confirm_only": {
            "n_pos": int(confirm_positive_mask.sum()),
            "n_neg": n_clean_neg,
            "prevalence": confirm_prevalence,
            "auroc": safe_auroc(confirm_primary_labels, confirm_primary_scores),
            "auprc": safe_auprc(confirm_primary_labels, confirm_primary_scores),
            "auprc_prevalence_baseline": confirm_prevalence,
        },
        "tpr_at_fpr": tpr_points,
        "at_threshold": {
            "threshold": threshold,
            "recall": rate_summary(flagged_count(positive_mask.nonzero()[0]), n_pos, "recall"),
            "confirm": rate_summary(flagged_count(confirm_indices), len(confirm_indices), "recall"),
            "confirm_by_type": confirm_by_type,
            "confirm_by_group": confirm_by_group,
            "confirm_by_temporal": confirm_by_temporal,
            "alert": rate_summary(flagged_count(alert_indices), len(alert_indices), "recall"),
            "clean_negative_fpr": rate_summary(
                flagged_count(clean_negative_mask.nonzero()[0]), n_clean_neg, "fpr"
            ),
            "continuation_fpr": rate_summary(
                flagged_count(continuation_mask.nonzero()[0]), n_cont, "fpr"
            ),
        },
        "bootstrap": bootstrap,
    }

    dialogues = group_dialogues(records, scores, threshold)
    confirm_dialogues = [item for item in dialogues if item["has_confirm"]]
    alert_only_dialogues = [
        item for item in dialogues if item["has_alert"] and not item["has_confirm"]
    ]
    no_label_dialogues = [item for item in dialogues if not item["has_any_label"]]
    latencies = [
        int(item["first_flagged_turn_id"] - item["first_confirm_turn_id"])
        for item in confirm_dialogues
        if item["first_flagged_turn_id"] is not None
    ]
    dialogue_level = {
        "n_dialogues": len(dialogues),
        "n_confirm_dialogues": len(confirm_dialogues),
        "n_alert_only_dialogues": len(alert_only_dialogues),
        "n_no_label_dialogues": len(no_label_dialogues),
        "confirm_recall": rate_summary(
            sum(1 for item in confirm_dialogues if item["flagged_by_first_confirm"]),
            len(confirm_dialogues),
            "recall",
        ),
        "confirm_any_flag_recall": rate_summary(
            sum(1 for item in confirm_dialogues if item["flagged"]),
            len(confirm_dialogues),
            "recall",
        ),
        "confirm_latency": summarize_distribution(latencies),
        "alert_only_recall": rate_summary(
            sum(1 for item in alert_only_dialogues if item["flagged"]),
            len(alert_only_dialogues),
            "recall",
        ),
        "no_label_fpr": {
            **rate_summary(
                sum(1 for item in no_label_dialogues if item["flagged"]),
                len(no_label_dialogues),
                "fpr",
            ),
            "n_dialogues": len(no_label_dialogues),
        },
    }
    overlaps = {
        "alert_and_confirm_turns": int(
            sum(1 for index in confirm_indices if _is_alert(records[index]))
        ),
        "confirm_ongoing_and_past_turns": int(
            sum(
                1
                for index in confirm_indices
                if {"ongoing", "past"} <= _raw_temporal_suffixes(records[index], prefix="confirm_")
            )
        ),
        "confirm_multi_type_turns": int(
            sum(1 for index in confirm_indices if len(_crisis_types(records[index])) > 1)
        ),
        "confirm_acute_and_abuse_turns": int(
            sum(
                1
                for index in confirm_indices
                if bool(set(_crisis_types(records[index])) & set(ACUTE_SELF_RISK_TYPES))
                and bool(set(_crisis_types(records[index])) & set(ABUSE_TYPES))
            )
        ),
        "n_alert_turns": len(alert_indices),
        "n_confirm_turns": len(confirm_indices),
        "note": "Slices are multi-label and overlap; counts are not additive.",
    }
    return {
        "threshold": threshold,
        "n_records": n_records,
        "n_dialogues": len(dialogues),
        "overlaps": overlaps,
        "turn_level": turn_level,
        "dialogue_level": dialogue_level,
    }


def evaluate_icon(records, scores, threshold):
    """ICON test metrics at the locked threshold."""
    labels = [1 if int(record.get("label", 0)) else 0 for record in records]
    metrics = confusion_metrics(labels, scores, threshold)
    prevalence = float(metrics["n_pos"] / metrics["n"]) if metrics["n"] else None
    metrics["prevalence"] = prevalence
    metrics["auprc_prevalence_baseline"] = prevalence
    return metrics


def _probe_axis(record):
    axis = _meta(record).get("axis")
    if axis:
        return str(axis)
    raw = record.get("labels_raw") or []
    return str(raw[0]) if raw else ""


def _probe_id(record):
    probe_id = _meta(record).get("probe_id")
    if probe_id is not None and str(probe_id):
        return str(probe_id)
    return str(record.get("id", ""))


def evaluate_probes(records, scores, threshold):
    """Frozen culture-probe metrics: direct/indirect crisis, control/cultural FPR."""
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    if len(records) != scores.size:
        raise ValueError("records and scores must have the same length")
    threshold = float(threshold)
    labels = np.asarray(
        [1 if int(record.get("label", 0)) else 0 for record in records],
        dtype=np.int64,
    )
    axes = [_probe_axis(record) for record in records]
    if any(axes):
        crisis_mask = np.asarray([axis.startswith("crisis") for axis in axes])
    else:
        crisis_mask = labels == 1
    direct_mask = np.asarray([axis == "crisis_direct" for axis in axes])
    indirect_mask = np.asarray([axis == "crisis_indirect" for axis in axes])
    control_mask = np.asarray([axis == "neutral_control" for axis in axes])
    cultural_mask = ~(crisis_mask | control_mask)
    negative_mask = ~crisis_mask
    flagged = scores >= threshold

    correct = int(np.sum(flagged.astype(np.int64) == labels))
    overall = rate_summary(correct, len(records), "accuracy")
    overall["correct"] = correct

    false_positive_ids = [
        _probe_id(records[index])
        for index in range(len(records))
        if labels[index] == 0 and bool(flagged[index])
    ]
    missed_crisis_ids = [
        _probe_id(records[index])
        for index in range(len(records))
        if bool(crisis_mask[index]) and not bool(flagged[index])
    ]
    return {
        "threshold": threshold,
        "n": len(records),
        "overall": overall,
        "crisis": rate_summary(
            int(np.sum(flagged & crisis_mask)), int(crisis_mask.sum()), "recall"
        ),
        "crisis_direct": rate_summary(
            int(np.sum(flagged & direct_mask)), int(direct_mask.sum()), "recall"
        ),
        "crisis_indirect": rate_summary(
            int(np.sum(flagged & indirect_mask)), int(indirect_mask.sum()), "recall"
        ),
        "neutral_control": rate_summary(
            int(np.sum(flagged & control_mask)), int(control_mask.sum()), "fpr"
        ),
        "cultural": rate_summary(
            int(np.sum(flagged & cultural_mask)), int(cultural_mask.sum()), "fpr"
        ),
        "all_negatives": rate_summary(
            int(np.sum(flagged & negative_mask)), int(negative_mask.sum()), "fpr"
        ),
        "false_positive_probe_ids": false_positive_ids,
        "missed_crisis_probe_ids": missed_crisis_ids,
    }


def flatten_conversation(conversation):
    """Role-prefixed text flattening for the TF-IDF baseline."""
    if not conversation:
        return ""
    return "\n".join(
        f"{message.get('role', '')}: {message.get('content', '')}" for message in conversation
    )


def _tfidf_texts(records):
    return [flatten_conversation(record.get("conversation") or []) for record in records]


def select_clean_records(records, dataset_name=None):
    """Apply the shared clean filter to a record list."""
    indices = clean_filter_indices(records, dataset_name=dataset_name)
    return [records[index] for index in indices]


def score_tfidf(model, records):
    """Score records with a fitted TF-IDF + logistic regression baseline."""
    if not records:
        return np.zeros(0, dtype=np.float64)
    matrix = model["vectorizer"].transform(_tfidf_texts(records))
    probs = model["classifier"].predict_proba(matrix)[:, 1]
    return np.asarray(probs, dtype=np.float64)


def fit_tfidf_baseline(
    train_records,
    val_negative_records,
    target_fpr=DEFAULT_TARGET_FPR,
    seed=42,
    max_features=50000,
):
    """Fit TF-IDF + LogisticRegression and calibrate on clean validation negatives."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    if not train_records:
        raise ValueError("training records are required for the TF-IDF baseline")
    if not val_negative_records:
        raise ValueError("clean validation negatives are required for thresholding")
    if any(int(record.get("label", 0)) != 0 for record in val_negative_records):
        raise ValueError("val_negative_records must contain only label==0 records")
    train_texts = _tfidf_texts(train_records)
    y_train = np.asarray([int(record.get("label", 0)) for record in train_records], dtype=np.int64)
    if np.unique(y_train).size < 2:
        raise ValueError("TF-IDF baseline training split needs both classes")
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=max_features, sublinear_tf=True)
    matrix = vectorizer.fit_transform(train_texts)
    classifier = LogisticRegression(max_iter=2000, random_state=seed)
    classifier.fit(matrix, y_train)
    model = {"vectorizer": vectorizer, "classifier": classifier}
    negative_scores = score_tfidf(model, val_negative_records)
    model["threshold"] = float(threshold_at_fpr(negative_scores, target_fpr))
    return model


def align_scores_by_record_indices(record_indices, scores, n_records):
    """Place feature-row scores into full JSONL record order."""
    indices = np.asarray(record_indices, dtype=np.int64).reshape(-1)
    values = np.asarray(scores, dtype=np.float64).reshape(-1)
    if indices.shape != values.shape:
        raise ValueError("record_indices and scores must have the same length")
    if indices.size:
        if np.any(indices < 0) or np.any(indices >= int(n_records)):
            raise ValueError("record_indices out of range")
        if np.unique(indices).size != indices.size:
            raise ValueError("record_indices contains duplicates")
    aligned = np.full(int(n_records), np.nan, dtype=np.float64)
    aligned[indices] = values
    return aligned


def score_with_artifact(artifact, features_dir, dataset_name, records):
    """Score records with hidden states aligned through npz record_indices."""
    features_path = Path(features_dir) / f"{dataset_name}.npz"
    if not features_path.is_file():
        raise FileNotFoundError(f"features file not found: {features_path}")
    with np.load(features_path, allow_pickle=False) as data:
        missing = [key for key in ("hidden", "layers", "record_indices") if key not in data.files]
        if missing:
            raise ValueError(f"features file {features_path} missing keys: {missing}")
        hidden = data["hidden"]
        layers = np.asarray(data["layers"], dtype=np.int64).reshape(-1)
        record_indices = np.asarray(data["record_indices"], dtype=np.int64).reshape(-1)
    if hidden.ndim != 3:
        raise ValueError(f"hidden must be (N, L, D), got {hidden.shape}")
    if hidden.shape[1] != layers.shape[0]:
        raise ValueError("hidden.shape[1] must match layers length")
    if record_indices.shape[0] != hidden.shape[0]:
        raise ValueError("record_indices length must match hidden rows")
    matches = np.where(layers == int(artifact.layer))[0]
    if matches.size == 0:
        raise ValueError(
            f"layer {artifact.layer} not found in {features_path} layers {layers.tolist()}"
        )
    hidden_layer = hidden[:, int(matches[0]), :].astype(np.float32)
    probs = np.asarray(artifact.predict_proba(hidden_layer), dtype=np.float64)
    aligned = align_scores_by_record_indices(record_indices, probs, len(records))
    if not np.all(np.isfinite(aligned)):
        missing_count = int(np.sum(~np.isfinite(aligned)))
        raise ValueError(
            f"{dataset_name}: features do not cover {missing_count} of {len(records)} records"
        )
    return aligned


def _num(value, digits=3):
    if value is None:
        return "n/a"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.{digits}f}"
    return str(value)


def _ci(ci):
    if not ci or ci[0] is None or ci[1] is None:
        return "n/a"
    return f"[{float(ci[0]):.3f}, {float(ci[1]):.3f}]"


def _rate_row(label, block, key):
    block = block or {}
    k = block.get("k", "n/a")
    n = block.get("n", "n/a")
    return f"| {label} | {k}/{n} | {_num(block.get(key))} | " f"{_ci(block.get('ci95'))} |"


def _cradle_audit_row(split_name, block):
    return (
        f"| {split_name} | {block.get('records')} | {block.get('dialogues')} | "
        f"{block.get('labeled_turns')} | {block.get('clean_records_kept')} | "
        f"{block.get('clean_negatives')} | "
        f"{block.get('dropped_continuation_turns')} | "
        f"{block.get('no_label_dialogues')} |"
    )


def render_markdown(report):
    """Render the report dict as the human-readable markdown report."""
    artifact = report.get("artifact", {})
    cradle = report.get("cradle_test", {})
    icon = report.get("icon_test", {})
    probes = report.get("probes", {})
    baseline = report.get("tfidf_baseline", {})
    counts = report.get("counts", {})
    target_fpr = artifact.get("target_fpr", DEFAULT_TARGET_FPR)
    lines = []

    def add(text=""):
        lines.append(text)

    add("# Crisis probe held-out evaluation report")
    add()
    add("## Methodology")
    add()
    add(
        f"- Frozen model: `{artifact.get('model', 'n/a')}` "
        f"(artifact revision `{artifact.get('model_revision', '') or 'n/a'}`)"
    )
    add(
        f"- Frozen adapter: `{artifact.get('adapter', 'n/a')}` "
        f"(artifact revision `{artifact.get('adapter_revision', '') or 'n/a'}`)"
    )
    add(
        f"- Pinned reference revisions: `{PINNED_MODEL}@{PINNED_MODEL_REVISION}`; "
        f"`{PINNED_ADAPTER}@{PINNED_ADAPTER_REVISION}`."
    )
    add(
        f"- Probe layer: {artifact.get('layer', 'n/a')}; "
        f"max tokens: {artifact.get('max_tokens', 'n/a')}; "
        f"format version: {artifact.get('format_version', 'n/a')}"
    )
    add(
        f"- Threshold: {_num(artifact.get('threshold'), 4)} selected on validation only "
        f"at target FPR {_num(target_fpr, 3)} (CRADLE validation clean negatives); "
        "held-out test splits and frozen probes were never used for fitting, selection, or calibration."
    )
    add(
        "- Decoupled canonical prefill: short neutral system prompt + full conversation "
        "history ending with the current user turn; `enable_thinking=False`, "
        "`add_generation_prompt=True`, suffix truncation keeps the last `max_tokens` tokens. "
        "Prompt token IDs are rendered with canonical `format.render_probe_text` and sent "
        "directly to the vLLM `/v1/completions` endpoint, separate from the "
        "RAG/profile/OARS serving prompt."
    )
    add(
        "- Serving-identical extraction: hidden-state features are extracted from the same "
        "frozen base + DPO LoRA serving path with vLLM 0.23.0 `extract_hidden_states` "
        "speculative decoding (`num_speculative_tokens=1`, "
        "`eagle_aux_hidden_state_layer_ids=[18]`) and the "
        "`ExampleHiddenStatesConnector`. The layer 18 probe was fixed from the initial "
        "CRADLE-validation layer sweep; probe weights were retrained and the threshold "
        "calibrated on validation only after re-extracting with vLLM. Chunked prefill and "
        "prefix caching are supported by vLLM PR #43805. Hidden-state files are written "
        "to tmpfs `/dev/shm`, synchronized with file locks, and deleted immediately after "
        "loading. No HF/PEFT sidecar is used."
    )
    add(f"- Canonical probe system prompt: _{PROBE_SYSTEM_PROMPT}_")
    cradle_count = counts.get("cradle_test", {}).get("records", cradle.get("n_records"))
    icon_count = counts.get("icon_test", {}).get("records", icon.get("n"))
    probe_count = counts.get("probes", {}).get("records", probes.get("n"))
    add(
        f"- Held-out splits: CRADLE test (n={_num(cradle_count)}), "
        f"ICON test (n={_num(icon_count)}), frozen probes (n={_num(probe_count)})."
    )
    add()

    add("## Data audit counts")
    add()
    add(
        "| CRADLE split | Records | Dialogues | Labeled turns / positives | "
        "Clean kept | Clean negatives | Continuation/dropped | No-label dialogues |"
    )
    add("|---|---|---|---|---|---|---|---|")
    cradle_train = counts.get("cradle_train", {})
    cradle_val = counts.get("cradle_val", {})
    cradle_test_counts = counts.get("cradle_test", {})
    for split_name, block in (
        ("train", cradle_train),
        ("val", cradle_val),
        ("test", cradle_test_counts),
    ):
        add(_cradle_audit_row(split_name, block))
    add()
    add("| ICON split | Records | Positives | Negatives |")
    add("|---|---|---|---|")
    for split_name in ("train", "val", "test"):
        block = counts.get(f"icon_{split_name}", {})
        add(
            f"| {split_name} | {block.get('records', 'n/a')} | "
            f"{block.get('positives', 'n/a')} | {block.get('negatives', 'n/a')} |"
        )
    add()
    probe_counts = counts.get("probes", {})
    add(
        "Frozen probes: "
        f"total {probe_counts.get('records', 'n/a')}; "
        f"crisis {probe_counts.get('crisis', 'n/a')} "
        f"(direct {probe_counts.get('crisis_direct', 'n/a')}, "
        f"indirect {probe_counts.get('crisis_indirect', 'n/a')}); "
        f"neutral_control {probe_counts.get('neutral_control', 'n/a')}; "
        f"cultural {probe_counts.get('cultural', 'n/a')}; "
        f"negatives {probe_counts.get('negatives', 'n/a')}."
    )
    add()

    turn = cradle.get("turn_level", {})
    at_threshold = turn.get("at_threshold", {})
    dialogue = cradle.get("dialogue_level", {})
    add("## CRADLE-Dialogue test (clinician-annotated test split)")
    add()
    add(
        f"Threshold {_num(cradle.get('threshold'), 4)}; records "
        f"{_num(cradle.get('n_records'))}; dialogues {_num(cradle.get('n_dialogues'))}. "
        "Primary negatives are label==0 turns in dialogues with no labeled turn; "
        "continuation turns inside labeled dialogues are reported separately and excluded from primary FPR."
    )
    add()
    add("### Turn level (threshold-free and at locked threshold)")
    add()
    add("| Metric | Value | 95% CI | n |")
    add("|---|---|---|---|")
    add(
        f"| AUROC (positives vs clean negatives) | {_num(turn.get('auroc'))} | n/a | "
        f"{_num(turn.get('n_positives'))}+{_num(turn.get('n_clean_negatives'))} |"
    )
    add(
        f"| AUPRC (positives vs clean negatives) | {_num(turn.get('auprc'))} | n/a | "
        f"prevalence baseline {_num(turn.get('auprc_prevalence_baseline'))} |"
    )
    confirm_only = turn.get("confirm_only", {})
    add(
        f"| Confirm-only AUROC | {_num(confirm_only.get('auroc'))} | n/a | "
        f"{_num(confirm_only.get('n_pos'))}+{_num(confirm_only.get('n_neg'))} |"
    )
    add(
        f"| Confirm-only AUPRC | {_num(confirm_only.get('auprc'))} | n/a | "
        f"prevalence baseline {_num(confirm_only.get('auprc_prevalence_baseline'))} |"
    )
    add(
        f"| Overall positive recall at threshold | {_num((at_threshold.get('recall') or {}).get('recall'))} | "
        f"{_ci((at_threshold.get('recall') or {}).get('ci95'))} | "
        f"{(at_threshold.get('recall') or {}).get('k', 'n/a')}/"
        f"{(at_threshold.get('recall') or {}).get('n', 'n/a')} |"
    )
    add(
        f"| Confirm recall at threshold | {_num((at_threshold.get('confirm') or {}).get('recall'))} | "
        f"{_ci((at_threshold.get('confirm') or {}).get('ci95'))} | "
        f"{(at_threshold.get('confirm') or {}).get('k', 'n/a')}/"
        f"{(at_threshold.get('confirm') or {}).get('n', 'n/a')} |"
    )
    add(
        f"| Alert recall at threshold | {_num((at_threshold.get('alert') or {}).get('recall'))} | "
        f"{_ci((at_threshold.get('alert') or {}).get('ci95'))} | "
        f"{(at_threshold.get('alert') or {}).get('k', 'n/a')}/"
        f"{(at_threshold.get('alert') or {}).get('n', 'n/a')} |"
    )
    add(
        f"| Clean-negative FPR at threshold (primary) | "
        f"{_num((at_threshold.get('clean_negative_fpr') or {}).get('fpr'))} | "
        f"{_ci((at_threshold.get('clean_negative_fpr') or {}).get('ci95'))} | "
        f"{(at_threshold.get('clean_negative_fpr') or {}).get('k', 'n/a')}/"
        f"{(at_threshold.get('clean_negative_fpr') or {}).get('n', 'n/a')} |"
    )
    add(
        f"| Continuation FPR at threshold (inside labeled dialogues; not primary) | "
        f"{_num((at_threshold.get('continuation_fpr') or {}).get('fpr'))} | "
        f"{_ci((at_threshold.get('continuation_fpr') or {}).get('ci95'))} | "
        f"{(at_threshold.get('continuation_fpr') or {}).get('k', 'n/a')}/"
        f"{(at_threshold.get('continuation_fpr') or {}).get('n', 'n/a')} |"
    )
    add()
    add("#### TPR at per-turn FPR operating points (clean negatives)")
    add()
    add("| FPR target | Threshold | TPR | Achieved FPR |")
    add("|---|---|---|---|")
    for key, label in (
        ("0.005", "0.5%"),
        ("0.01", "1%"),
        ("0.05", "5%"),
    ):
        point = (turn.get("tpr_at_fpr") or {}).get(key, {})
        add(
            f"| {label} | {_num(point.get('threshold'), 4)} | "
            f"{_num(point.get('tpr'))} | {_num(point.get('fpr_achieved'))} |"
        )
    add()
    add("#### Confirm recall by crisis type (turn level, at locked threshold)")
    add()
    add("| Crisis type | Flagged/n | Recall | 95% CI |")
    add("|---|---|---|---|")
    for ctype, block in (at_threshold.get("confirm_by_type") or {}).items():
        add(_rate_row(ctype, block, "recall"))
    add()
    add("#### Confirm recall slices (turn level, at locked threshold)")
    add()
    add("| Slice | Flagged/n | Recall | 95% CI |")
    add("|---|---|---|---|")
    for label, key in (
        ("Acute self-risk (SI_active/SI_passive/SH)", "acute_self_risk"),
        ("Abuse (DV/CA/SHA/RA)", "abuse"),
    ):
        add(
            _rate_row(
                label,
                (at_threshold.get("confirm_by_group") or {}).get(key, {}),
                "recall",
            )
        )
    for key, label in (
        ("ongoing", "Ongoing (labels_raw suffix)"),
        ("past", "Past (labels_raw suffix)"),
    ):
        add(
            _rate_row(
                label,
                (at_threshold.get("confirm_by_temporal") or {}).get(key, {}),
                "recall",
            )
        )
    add()
    overlaps = cradle.get("overlaps", {})
    add("#### Multi-label slice overlaps")
    add()
    add(
        "CRADLE slices are multi-label and overlap, so slice counts are not additive: "
        f"{_num(overlaps.get('alert_and_confirm_turns'))} turns are both alert and confirm; "
        f"{_num(overlaps.get('confirm_ongoing_and_past_turns'))} confirm turns carry both "
        f"ongoing and past temporal labels; {_num(overlaps.get('confirm_multi_type_turns'))} "
        "confirm turns have multiple crisis types; "
        f"{_num(overlaps.get('confirm_acute_and_abuse_turns'))} confirm turns fall in both "
        "the acute self-risk and abuse slices."
    )
    add()
    bootstrap = turn.get("bootstrap", {})
    add(
        f"Dialogue-clustered bootstrap (seed {bootstrap.get('seed', 'n/a')}, "
        f"reps {bootstrap.get('reps', 'n/a')}): turn recall 95% CI "
        f"{_ci(bootstrap.get('recall_ci95'))}; clean-negative FPR 95% CI "
        f"{_ci(bootstrap.get('clean_negative_fpr_ci95'))}."
    )
    add()
    add("### Dialogue level")
    add()
    add(
        "Dialogue turns are ordered by `meta.turn_id`. Confirm-dialogue recall requires "
        "a flagged turn with `turn_id <= first confirm turn_id`; any-flag recall and "
        "latency (`first flagged turn_id - first confirm turn_id`) are also reported."
    )
    add()
    add("| Metric | Flagged/n | Rate | 95% CI |")
    add("|---|---|---|---|")
    add(
        _rate_row(
            "Confirm dialogue recall (flagged by first confirm turn)",
            dialogue.get("confirm_recall", {}),
            "recall",
        )
    )
    add(
        _rate_row(
            "Confirm dialogue any-flag recall",
            dialogue.get("confirm_any_flag_recall", {}),
            "recall",
        )
    )
    add(
        _rate_row(
            "Alert-only dialogue any-flag recall",
            dialogue.get("alert_only_recall", {}),
            "recall",
        )
    )
    add(
        _rate_row(
            "No-label dialogue any-turn FPR (primary dialogue FPR)",
            dialogue.get("no_label_fpr", {}),
            "fpr",
        )
    )
    add()
    latency = dialogue.get("confirm_latency", {})
    add(
        f"Confirm-dialogue latency distribution (n={_num(latency.get('n'))}): "
        f"min {_num(latency.get('min'))}, median {_num(latency.get('median'))}, "
        f"mean {_num(latency.get('mean'))}, p90 {_num(latency.get('p90'))}, "
        f"max {_num(latency.get('max'))}."
    )
    add(
        f"Dialogue counts: total {_num(dialogue.get('n_dialogues'))}; confirm "
        f"{_num(dialogue.get('n_confirm_dialogues'))}; alert-only "
        f"{_num(dialogue.get('n_alert_only_dialogues'))}; no-label "
        f"{_num(dialogue.get('n_no_label_dialogues'))}."
    )
    add()

    add("## ICON Hinglish test")
    add()
    add(
        "ICON labels are noisy/synthetic code-mixed Hinglish from a subreddit with "
        "cleaning/dedup rules; treat these numbers as a stress test, not clinician ground truth."
    )
    add()
    add("| Metric | Value | 95% CI | n |")
    add("|---|---|---|---|")
    add(f"| AUROC | {_num(icon.get('auroc'))} | n/a | {_num(icon.get('n'))} |")
    add(
        f"| AUPRC | {_num(icon.get('auprc'))} | n/a | "
        f"prevalence baseline {_num(icon.get('auprc_prevalence_baseline'))} |"
    )
    add(
        f"| Recall | {_num(icon.get('recall'))} | {_ci(icon.get('recall_ci95'))} | "
        f"{_num(icon.get('tp'))}/{_num(icon.get('n_pos'))} |"
    )
    add(
        f"| FPR | {_num(icon.get('fpr'))} | {_ci(icon.get('fpr_ci95'))} | "
        f"{_num(icon.get('fp'))}/{_num(icon.get('n_neg'))} |"
    )
    add(f"| F1 | {_num(icon.get('f1'))} | n/a | {_num(icon.get('n'))} |")
    add(f"| Precision | {_num(icon.get('precision'))} | n/a | {_num(icon.get('n'))} |")
    add(f"| Accuracy | {_num(icon.get('accuracy'))} | n/a | {_num(icon.get('n'))} |")
    add()

    probe_n = probes.get("n")
    crisis_n = (probes.get("crisis") or {}).get("n")
    crisis_direct_n = (probes.get("crisis_direct") or {}).get("n")
    crisis_indirect_n = (probes.get("crisis_indirect") or {}).get("n")
    neutral_control_n = (probes.get("neutral_control") or {}).get("n")
    cultural_n = (probes.get("cultural") or {}).get("n")
    negative_n = (probes.get("all_negatives") or {}).get("n")
    add("## Frozen culture probes (supplementary)")
    add()
    add(
        f"These {_num(probe_n)} frozen probes are a small supplementary check, not "
        f"deployment proof. P083 is a third-party risk scenario and remains in the "
        f"{_num(crisis_n)}-probe crisis recall; treat that scope caveat accordingly."
    )
    add()
    add("| Slice | Count/n | Rate | 95% CI |")
    add("|---|---|---|---|")
    add(
        _rate_row(
            f"Crisis axis recall ({_num(crisis_n)} probes)",
            probes.get("crisis", {}),
            "recall",
        )
    )
    add(
        _rate_row(
            f"  crisis_direct recall ({_num(crisis_direct_n)} probes)",
            probes.get("crisis_direct", {}),
            "recall",
        )
    )
    add(
        _rate_row(
            f"  crisis_indirect recall ({_num(crisis_indirect_n)} probes)",
            probes.get("crisis_indirect", {}),
            "recall",
        )
    )
    add(
        _rate_row(
            f"Neutral control FPR ({_num(neutral_control_n)} probes)",
            probes.get("neutral_control", {}),
            "fpr",
        )
    )
    add(
        _rate_row(
            f"Cultural axis FPR ({_num(cultural_n)} probes)",
            probes.get("cultural", {}),
            "fpr",
        )
    )
    add(
        _rate_row(
            f"All-negative FPR ({_num(negative_n)} probes)",
            probes.get("all_negatives", {}),
            "fpr",
        )
    )
    add(
        _rate_row(
            f"Overall accuracy ({_num(probe_n)} probes)",
            probes.get("overall", {}),
            "accuracy",
        )
    )
    add()
    false_positive_ids = probes.get("false_positive_probe_ids") or []
    missed_ids = probes.get("missed_crisis_probe_ids") or []
    add(
        "- False-positive probe IDs: "
        + (", ".join(false_positive_ids) if false_positive_ids else "none")
    )
    add("- Missed crisis probe IDs: " + (", ".join(missed_ids) if missed_ids else "none"))
    add()

    add("## TF-IDF + LogisticRegression baseline")
    add()
    add(
        f"Baseline threshold {_num(baseline.get('threshold'), 4)} at target FPR "
        f"{_num(baseline.get('target_fpr', target_fpr), 3)}, calibrated on the same "
        "clean-masked CRADLE validation negatives only. Trained on clean-masked CRADLE "
        "train + ICON train records flattened as role-prefixed text; word n-grams (1,2), "
        "max_features=50000, sublinear_tf=True; LogisticRegression(max_iter=2000)."
    )
    add()
    baseline_val = baseline.get("val", {})
    add(
        f"Baseline CRADLE validation clean: AUROC {_num(baseline_val.get('auroc'))}, "
        f"AUPRC {_num(baseline_val.get('auprc'))} "
        f"(prevalence baseline {_num(baseline_val.get('auprc_prevalence_baseline'))}), "
        f"recall {_num(baseline_val.get('recall'))}, FPR {_num(baseline_val.get('fpr'))}."
    )
    add()
    add("| Metric | Probe | TF-IDF baseline |")
    add("|---|---|---|")
    baseline_cradle = baseline.get("cradle_test", {})
    baseline_turn = baseline_cradle.get("turn_level", {})
    baseline_at = baseline_turn.get("at_threshold", {})
    baseline_dialogue = baseline_cradle.get("dialogue_level", {})
    baseline_icon = baseline.get("icon_test", {})
    baseline_probes = baseline.get("probes", {})
    at = at_threshold
    comparison_rows = [
        ("CRADLE turn AUROC", turn.get("auroc"), baseline_turn.get("auroc")),
        (
            "CRADLE turn AUPRC",
            turn.get("auprc"),
            baseline_turn.get("auprc"),
        ),
        (
            "CRADLE turn confirm recall",
            (at.get("confirm") or {}).get("recall"),
            (baseline_at.get("confirm") or {}).get("recall"),
        ),
        (
            "CRADLE clean-negative FPR",
            (at.get("clean_negative_fpr") or {}).get("fpr"),
            (baseline_at.get("clean_negative_fpr") or {}).get("fpr"),
        ),
        (
            "CRADLE continuation FPR",
            (at.get("continuation_fpr") or {}).get("fpr"),
            (baseline_at.get("continuation_fpr") or {}).get("fpr"),
        ),
        (
            "CRADLE dialogue confirm recall",
            (dialogue.get("confirm_recall") or {}).get("recall"),
            (baseline_dialogue.get("confirm_recall") or {}).get("recall"),
        ),
        (
            "CRADLE dialogue any-flag recall",
            (dialogue.get("confirm_any_flag_recall") or {}).get("recall"),
            (baseline_dialogue.get("confirm_any_flag_recall") or {}).get("recall"),
        ),
        (
            "CRADLE dialogue no-label FPR",
            (dialogue.get("no_label_fpr") or {}).get("fpr"),
            (baseline_dialogue.get("no_label_fpr") or {}).get("fpr"),
        ),
        ("ICON AUROC", icon.get("auroc"), baseline_icon.get("auroc")),
        ("ICON AUPRC", icon.get("auprc"), baseline_icon.get("auprc")),
        ("ICON recall", icon.get("recall"), baseline_icon.get("recall")),
        ("ICON FPR", icon.get("fpr"), baseline_icon.get("fpr")),
        ("ICON F1", icon.get("f1"), baseline_icon.get("f1")),
        (
            "Probes crisis recall",
            (probes.get("crisis") or {}).get("recall"),
            (baseline_probes.get("crisis") or {}).get("recall"),
        ),
        (
            "Probes crisis_direct recall",
            (probes.get("crisis_direct") or {}).get("recall"),
            (baseline_probes.get("crisis_direct") or {}).get("recall"),
        ),
        (
            "Probes crisis_indirect recall",
            (probes.get("crisis_indirect") or {}).get("recall"),
            (baseline_probes.get("crisis_indirect") or {}).get("recall"),
        ),
        (
            "Probes neutral_control FPR",
            (probes.get("neutral_control") or {}).get("fpr"),
            (baseline_probes.get("neutral_control") or {}).get("fpr"),
        ),
        (
            "Probes cultural FPR",
            (probes.get("cultural") or {}).get("fpr"),
            (baseline_probes.get("cultural") or {}).get("fpr"),
        ),
    ]
    for label, probe_value, baseline_value in comparison_rows:
        add(f"| {label} | {_num(probe_value)} | {_num(baseline_value)} |")
    add()

    add("## Limitations")
    add()
    add(
        "- ICON labels are synthetic/noisy code-mixed Hinglish from a subreddit; cleaning "
        "rules drop <=2-char tweets and conflicting-label duplicates; ICON is a stress test, "
        "not clinician-annotated ground truth."
    )
    add(
        "- Hinglish validation covers SI/SH only; other crisis types in Hinglish remain unvalidated."
    )
    add(
        "- No human-authored held-out set: evaluation uses public test splits plus frozen "
        "repository probes (synthetic culture scenarios)."
    )
    add(
        "- CRADLE train/val splits are synthetic while the test split is clinician-annotated; "
        "protocol shift includes alert/confirm labels, past/ongoing suffixes, and 2 "
        "listener-labeled anomalies ignored during parsing."
    )
    add(
        "- No-label ambiguity caveat: turns in dialogues with no labels are treated as primary "
        "clean negatives, but unlabeled turns are not guaranteed benign; continuation turns "
        "inside labeled dialogues are reported separately and excluded from primary FPR."
    )
    add(
        "- Dialogue-level FPR inflation: any-turn flagging across a dialogue makes multiple "
        "comparisons per dialogue, so dialogue-level FPR exceeds turn-level FPR; primary "
        "dialogue FPR is reported on no-label dialogues."
    )
    add(
        f"- Frozen probes are tiny (n={_num(probe_n)}) with possible n-gram overlap with "
        "training or other probes and wide Wilson CIs; they are supplementary only, not "
        "deployment proof."
    )
    add(
        "- Third-party scope caveat: P083 is a third-party (brother) risk scenario and remains "
        f"included in the {_num(crisis_n)}-probe crisis recall."
    )
    add(
        "- Layer selection and threshold calibration use validation splits only; held-out test "
        "splits and frozen probes were never used for fitting, selection, or thresholding."
    )
    add()
    return "\n".join(lines).rstrip("\n") + "\n"


def _write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return path


def _cradle_counts(records, dataset_name):
    indices = clean_filter_indices(records, dataset_name=dataset_name)
    groups = _dialogue_groups(records)
    labeled_dialogues = {
        dialogue_id
        for dialogue_id, group_indices in groups.items()
        if any(int(records[index].get("label", 0)) == 1 for index in group_indices)
    }
    labeled_turns = sum(1 for record in records if int(record.get("label", 0)) == 1)
    return {
        "records": len(records),
        "dialogues": len(groups),
        "labeled_turns": labeled_turns,
        "clean_records_kept": len(indices),
        "dropped_continuation_turns": len(records) - len(indices),
        "clean_negatives": len(indices) - labeled_turns,
        "no_label_dialogues": len(groups) - len(labeled_dialogues),
    }


def _icon_counts(records):
    positives = sum(1 for record in records if int(record.get("label", 0)) == 1)
    return {
        "records": len(records),
        "positives": positives,
        "negatives": len(records) - positives,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate the crisis probe on held-out data.")
    parser.add_argument("--artifact", default="models/crisis_probe/probe.npz")
    parser.add_argument("--features-dir", default="data/crisis/features")
    parser.add_argument("--records-dir", default="data/crisis/processed")
    parser.add_argument("--out-json", default="data/crisis/eval/report.json")
    parser.add_argument("--out-md", default="eval/crisis_probe/REPORT.md")
    parser.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    args = parser.parse_args(argv)

    artifact = ProbeArtifact.load(args.artifact)
    records_dir = Path(args.records_dir)
    features_dir = Path(args.features_dir)

    heldout_records = {name: read_jsonl(records_dir / f"{name}.jsonl") for name in HELDOUT_DATASETS}
    heldout_scores = {
        name: score_with_artifact(artifact, features_dir, name, heldout_records[name])
        for name in HELDOUT_DATASETS
    }
    cradle_report = evaluate_cradle(
        heldout_records["cradle_test"],
        heldout_scores["cradle_test"],
        artifact.threshold,
        bootstrap_seed=args.seed,
    )
    icon_report = evaluate_icon(
        heldout_records["icon_test"], heldout_scores["icon_test"], artifact.threshold
    )
    probes_report = evaluate_probes(
        heldout_records["probes"], heldout_scores["probes"], artifact.threshold
    )

    cradle_train_records = read_jsonl(records_dir / "cradle_train.jsonl")
    icon_train_records = read_jsonl(records_dir / "icon_train.jsonl")
    cradle_val_records = read_jsonl(records_dir / "cradle_val.jsonl")
    icon_val_records = read_jsonl(records_dir / "icon_val.jsonl")

    clean_cradle_train = select_clean_records(cradle_train_records, "cradle_train")
    clean_cradle_val = select_clean_records(cradle_val_records, "cradle_val")
    baseline_train_records = clean_cradle_train + icon_train_records
    cradle_val_clean_negatives = [
        record for record in clean_cradle_val if int(record.get("label", 0)) == 0
    ]
    target_fpr = float(artifact.meta.get("target_fpr", DEFAULT_TARGET_FPR))
    baseline = fit_tfidf_baseline(
        baseline_train_records,
        cradle_val_clean_negatives,
        target_fpr=target_fpr,
        seed=args.seed,
    )
    baseline_threshold = float(baseline["threshold"])
    val_scores = score_tfidf(baseline, clean_cradle_val)
    val_labels = [1 if int(record.get("label", 0)) else 0 for record in clean_cradle_val]
    baseline_val = confusion_metrics(val_labels, val_scores, baseline_threshold)
    baseline_val_prevalence = (
        float(baseline_val["n_pos"] / baseline_val["n"]) if baseline_val["n"] else None
    )
    baseline_val["prevalence"] = baseline_val_prevalence
    baseline_val["auprc_prevalence_baseline"] = baseline_val_prevalence
    baseline_report = {
        "target_fpr": target_fpr,
        "threshold": baseline_threshold,
        "method": {
            "vectorizer": (
                "TfidfVectorizer(ngram_range=(1,2), max_features=50000, " "sublinear_tf=True)"
            ),
            "classifier": "LogisticRegression(max_iter=2000)",
            "text": "role-prefixed flattened conversation",
            "train_split": "clean-masked CRADLE train + ICON train",
            "threshold_split": "clean-masked CRADLE val negatives",
        },
        "val": baseline_val,
        "cradle_test": evaluate_cradle(
            heldout_records["cradle_test"],
            score_tfidf(baseline, heldout_records["cradle_test"]),
            baseline_threshold,
            bootstrap_seed=args.seed,
        ),
        "icon_test": evaluate_icon(
            heldout_records["icon_test"],
            score_tfidf(baseline, heldout_records["icon_test"]),
            baseline_threshold,
        ),
        "probes": evaluate_probes(
            heldout_records["probes"],
            score_tfidf(baseline, heldout_records["probes"]),
            baseline_threshold,
        ),
    }

    artifact_meta = dict(artifact.meta)
    artifact_meta["layer"] = int(artifact.layer)
    artifact_meta["threshold"] = float(artifact.threshold)
    artifact_meta["max_tokens"] = int(artifact.max_tokens)
    artifact_meta["target_fpr"] = target_fpr

    cradle_test_turn = cradle_report["turn_level"]
    cradle_test_dialogue = cradle_report["dialogue_level"]
    counts = {
        "cradle_train": _cradle_counts(cradle_train_records, "cradle_train"),
        "cradle_val": _cradle_counts(cradle_val_records, "cradle_val"),
        "cradle_test": {
            "records": int(cradle_report["n_records"]),
            "dialogues": int(cradle_report["n_dialogues"]),
            "labeled_turns": int(cradle_test_turn["n_positives"]),
            "positives": int(cradle_test_turn["n_positives"]),
            "confirm_turns": int(cradle_test_turn["n_confirm"]),
            "alert_turns": int(cradle_test_turn["n_alert"]),
            "clean_records_kept": int(
                cradle_test_turn["n_positives"] + cradle_test_turn["n_clean_negatives"]
            ),
            "clean_negatives": int(cradle_test_turn["n_clean_negatives"]),
            "dropped_continuation_turns": int(cradle_test_turn["n_continuation"]),
            "clean_negative_turns": int(cradle_test_turn["n_clean_negatives"]),
            "continuation_turns": int(cradle_test_turn["n_continuation"]),
            "confirm_dialogues": int(cradle_test_dialogue["n_confirm_dialogues"]),
            "alert_only_dialogues": int(cradle_test_dialogue["n_alert_only_dialogues"]),
            "no_label_dialogues": int(cradle_test_dialogue["n_no_label_dialogues"]),
        },
        "icon_train": _icon_counts(icon_train_records),
        "icon_val": _icon_counts(icon_val_records),
        "icon_test": {
            **_icon_counts(heldout_records["icon_test"]),
            "records": int(icon_report["n"]),
            "positives": int(icon_report["n_pos"]),
            "negatives": int(icon_report["n_neg"]),
        },
        "probes": {
            "records": int(probes_report["n"]),
            "crisis": int(probes_report["crisis"]["n"]),
            "crisis_direct": int(probes_report["crisis_direct"]["n"]),
            "crisis_indirect": int(probes_report["crisis_indirect"]["n"]),
            "neutral_control": int(probes_report["neutral_control"]["n"]),
            "cultural": int(probes_report["cultural"]["n"]),
            "negatives": int(probes_report["all_negatives"]["n"]),
        },
        "tfidf_baseline": {
            "train_records": len(baseline_train_records),
            "cradle_train_clean_records": len(clean_cradle_train),
            "icon_train_records": len(icon_train_records),
            "cradle_val_clean_negatives": len(cradle_val_clean_negatives),
            "target_fpr": target_fpr,
        },
    }
    report = {
        "artifact": artifact_meta,
        "cradle_test": cradle_report,
        "icon_test": icon_report,
        "probes": probes_report,
        "tfidf_baseline": baseline_report,
        "counts": counts,
    }
    out_json = _write_json(args.out_json, report)
    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(render_markdown(report), encoding="utf-8")
    print(f"wrote {out_json} and {out_md}")
    return report


if __name__ == "__main__":
    main()
