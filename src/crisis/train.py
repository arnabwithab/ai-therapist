"""F029-3 linear probe training, layer selection and threshold calibration."""

import argparse
import json
import math
import os
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from src.crisis.features import (
    DEFAULT_ADAPTER,
    DEFAULT_MODEL,
    clean_filter_indices,
    read_jsonl,
)

TRAIN_SPLITS = ("cradle_train", "icon_train")
VAL_SPLITS = ("cradle_val", "icon_val")
DEFAULT_TARGET_FPR = 0.01
TPR_FPR_TARGETS = (0.005, 0.01, 0.05)
PINNED_MODEL_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
PINNED_ADAPTER_REVISION = "3e40a244312516ed8cd8da4d0c29d87c1c2fe6a9"


def threshold_at_fpr(negative_scores, target_fpr):
    """Strict FPR-capped threshold on negative scores (flag when score >= threshold).

    Chooses the smallest threshold above a sorted negative-score cutoff via
    np.nextafter so that count(negatives >= threshold) <= floor(target_fpr * n).
    For target_fpr=0 this returns a value just above the maximum negative score.
    The result is clamped to [0, 1] for the probe artifact contract; clamping to
    1.0 can still exceed the cap when negative scores equal 1.0 (or tie at 1.0).
    """
    if isinstance(target_fpr, bool) or not isinstance(target_fpr, (int, float)):
        raise ValueError("target_fpr must be a number")  # noqa: TRY004
    target_fpr = float(target_fpr)
    if not np.isfinite(target_fpr) or not 0.0 <= target_fpr <= 1.0:
        raise ValueError("target_fpr must be between 0 and 1")
    negatives = np.asarray(negative_scores, dtype=np.float64).reshape(-1)
    if negatives.size == 0:
        raise ValueError("at least one negative validation score is required")
    if not np.all(np.isfinite(negatives)):
        raise ValueError("negative scores contain non-finite values")
    n_neg = negatives.size
    allowed = math.floor(target_fpr * n_neg)
    if allowed >= n_neg:
        threshold = float(np.min(negatives))
    else:
        ordered = np.sort(negatives)
        cutoff_index = n_neg - allowed - 1
        threshold = float(np.nextafter(ordered[cutoff_index], np.inf))
    return float(min(1.0, max(0.0, threshold)))


def rate_at_threshold(labels, scores, threshold):
    """Recall on positives and FPR on negatives when flagging score >= threshold."""
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    if y.shape != s.shape:
        raise ValueError("labels and scores must have the same shape")
    flagged = s >= float(threshold)
    pos = y == 1
    neg = y == 0
    recall = float(flagged[pos].mean()) if pos.any() else None
    fpr = float(flagged[neg].mean()) if neg.any() else None
    return {
        "n": int(y.size),
        "n_pos": int(pos.sum()),
        "n_neg": int(neg.sum()),
        "flagged": int(flagged.sum()),
        "recall": recall,
        "fpr": fpr,
    }


def tpr_at_fpr_points(labels, scores, targets=TPR_FPR_TARGETS):
    """TPR at strict FPR-capped operating points on negative scores."""
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    if y.shape != s.shape:
        raise ValueError("labels and scores must have the same shape")
    pos_scores = s[y == 1]
    neg_scores = s[y == 0]
    if neg_scores.size == 0:
        raise ValueError("at least one negative score is required")
    points = {}
    for target in targets:
        target = float(target)
        threshold = threshold_at_fpr(neg_scores, target)
        tpr = float((pos_scores >= threshold).mean()) if pos_scores.size else None
        achieved_fpr = float((neg_scores >= threshold).mean())
        points[f"{target:g}"] = {
            "fpr_target": target,
            "threshold": float(threshold),
            "tpr": tpr,
            "fpr_achieved": achieved_fpr,
        }
    return points


def safe_auroc(y_true, scores):
    """AUROC, or None when the slice has fewer than two classes."""
    y = np.asarray(y_true).reshape(-1)
    if y.size == 0 or np.unique(y).size < 2:
        return None
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, np.asarray(scores, dtype=np.float64).reshape(-1)))


def safe_auprc(y_true, scores):
    """Average precision (AUPRC), or None when fewer than two classes exist."""
    y = np.asarray(y_true).reshape(-1)
    if y.size == 0 or np.unique(y).size < 2:
        return None
    from sklearn.metrics import average_precision_score

    return float(average_precision_score(y, np.asarray(scores, dtype=np.float64).reshape(-1)))


def metric_score(entry, metric="auprc"):
    """Layer selection score from CRADLE val metrics (ICON val is reporting only).

    *_mean names are legacy aliases for the same single CRADLE-val metric.
    """
    metric = (metric or "auprc").lower()
    mapping = {
        "auprc": "auprc",
        "auprc_mean": "auprc",
        "auroc": "auroc",
        "auroc_mean": "auroc",
    }
    if metric not in mapping:
        raise ValueError(f"unknown selection metric: {metric!r}")
    val = entry.get("val") or {}
    block = val.get("cradle_val") or {}
    value = block.get(mapping[metric])
    if value is None:
        return None
    value = float(value)
    return value if np.isfinite(value) else None


def select_best_layer(entries, metric="auprc"):
    """Pick the layer maximizing CRADLE val metric; ties favour the lower layer."""
    best_layer = None
    best_score = None
    for entry in sorted(entries, key=lambda item: int(item["layer"])):
        score = metric_score(entry, metric)
        if score is None:
            continue
        if best_score is None or score > best_score + 1e-12:
            best_score = score
            best_layer = int(entry["layer"])
    if best_layer is None:
        raise ValueError("no layer produced a valid selection score")
    return best_layer


def standardize_fit(X_train):
    """Population mean/std fitted on training features only; std > 0."""
    X = np.asarray(X_train, dtype=np.float32)
    if X.ndim != 2 or X.shape[0] == 0:
        raise ValueError("X_train must be a non-empty 2-D array")
    if not np.all(np.isfinite(X)):
        raise ValueError("X_train contains non-finite values")
    X64 = X.astype(np.float64)
    mean = X64.mean(axis=0)
    std = X64.std(axis=0)
    std = np.where(np.isfinite(std) & (std > 1e-6), std, 1e-6)
    mean = np.where(np.isfinite(mean), mean, 0.0)
    return mean.astype(np.float32), std.astype(np.float32)


def fit_probe_arrays(X_train, y_train, seed=42, class_weight=None):
    """Fit standardized logistic regression and return probe arrays only."""
    from sklearn.linear_model import LogisticRegression

    X = np.asarray(X_train, dtype=np.float32)
    y = np.asarray(y_train, dtype=np.int64).reshape(-1)
    if X.ndim != 2 or X.shape[0] == 0:
        raise ValueError("X_train must be a non-empty 2-D array")
    if X.shape[0] != y.shape[0]:
        raise ValueError("X_train and y_train row counts differ")
    if np.unique(y).size < 2:
        raise ValueError("training split needs both classes")
    mean, std = standardize_fit(X)
    Xs = (X.astype(np.float64) - mean.astype(np.float64)) / std.astype(np.float64)
    clf = LogisticRegression(
        C=1.0,
        max_iter=2000,
        solver="lbfgs",
        random_state=seed,
        class_weight=class_weight,
    )
    clf.fit(Xs, y)
    params = {
        "weights": np.asarray(clf.coef_[0], dtype=np.float32),
        "bias": np.asarray(clf.intercept_[0], dtype=np.float32),
        "mean": mean,
        "std": std,
    }
    for name in ("weights", "bias", "mean", "std"):
        if not np.all(np.isfinite(params[name])):
            raise ValueError(f"fitted probe {name} contains non-finite values")
    if not np.all(params["std"] > 0):
        raise ValueError("fitted probe std must be positive")
    return params


def proba_from_params(hidden, weights, bias, mean, std):
    """Sigmoid probabilities matching ProbeArtifact.predict_proba."""
    X = np.asarray(hidden, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError("hidden must be a 2-D array")
    w = np.asarray(weights, dtype=np.float64)
    if X.shape[1] != w.shape[0]:
        raise ValueError(f"hidden width {X.shape[1]} does not match probe dimension {w.shape[0]}")
    mean_arr = np.asarray(mean, dtype=np.float64)
    std_arr = np.maximum(np.asarray(std, dtype=np.float64), 1e-6)
    logits = ((X - mean_arr) / std_arr) @ w + float(np.asarray(bias).reshape(-1)[0])
    logits = np.clip(logits, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-logits))


def take_layer(hidden, layers, layer):
    """Slice hidden (N, L, D) to float32 (N, D) for one layer id."""
    hidden = np.asarray(hidden)
    layers = np.asarray(layers, dtype=np.int64).reshape(-1)
    matches = np.where(layers == int(layer))[0]
    if matches.size == 0:
        raise ValueError(f"layer {layer} not present in feature layers {layers.tolist()}")
    index = int(matches[0])
    if hidden.ndim != 3 or index >= hidden.shape[1]:
        raise ValueError("hidden shape does not match layers array")
    return hidden[:, index, :].astype(np.float32)


def load_dataset(features_dir, records_dir, name):
    """Load records + feature npz aligned via record_indices."""
    records_path = Path(records_dir) / f"{name}.jsonl"
    features_path = Path(features_dir) / f"{name}.npz"
    if not records_path.is_file():
        raise FileNotFoundError(f"records file not found: {records_path}")
    if not features_path.is_file():
        raise FileNotFoundError(f"features file not found: {features_path}")
    records = read_jsonl(records_path)
    with np.load(features_path, allow_pickle=False) as data:
        missing = [key for key in ("hidden", "layers", "record_indices") if key not in data.files]
        if missing:
            raise ValueError(f"features file {features_path} missing keys: {missing}")
        hidden = data["hidden"]
        layers = np.asarray(data["layers"], dtype=np.int64).reshape(-1)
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
                raise ValueError(f"invalid meta_json in {features_path}") from exc
            if not isinstance(meta, dict):
                raise ValueError(f"meta_json must encode a JSON object in {features_path}")
    if hidden.ndim != 3:
        raise ValueError(f"hidden must be (N, L, D), got {hidden.shape}")
    if hidden.shape[1] != layers.shape[0]:
        raise ValueError("hidden.shape[1] must match layers length")
    if hidden.shape[0] != n:
        raise ValueError(f"{name}: hidden rows ({hidden.shape[0]}) != n ({n})")
    if record_indices.shape[0] != hidden.shape[0]:
        raise ValueError(
            f"{name}: record_indices ({record_indices.shape[0]}) != "
            f"hidden rows ({hidden.shape[0]})"
        )
    if records:
        if np.any(record_indices < 0) or np.any(record_indices >= len(records)):
            raise ValueError(f"{name}: record_indices out of range for {len(records)} records")
    elif record_indices.size:
        raise ValueError(f"{name}: record_indices given for empty records file")
    if np.unique(record_indices).size != record_indices.size:
        raise ValueError(f"{name}: record_indices contains duplicates")
    all_labels = np.asarray([int(record.get("label", 0)) for record in records], dtype=np.int64)
    labels = all_labels[record_indices] if record_indices.size else np.zeros(0, dtype=np.int64)
    return {
        "hidden": hidden,
        "layers": layers,
        "record_indices": record_indices,
        "records": records,
        "all_labels": all_labels,
        "labels": labels,
        "meta": meta,
    }


def clean_row_mask(records, record_indices, dataset_name=None):
    """Row mask selecting features rows kept by the clean record filter."""
    kept = set(clean_filter_indices(records, dataset_name=dataset_name))
    return np.asarray(
        [int(index) in kept for index in np.asarray(record_indices, dtype=np.int64)],
        dtype=bool,
    )


def _metric_block(labels, scores):
    y = np.asarray(labels, dtype=np.int64)
    return {
        "n": int(y.size),
        "n_pos": int((y == 1).sum()),
        "n_neg": int((y == 0).sum()),
        "auroc": safe_auroc(y, scores),
        "auprc": safe_auprc(y, scores),
    }


def save_artifact(npz_path, params, metadata):
    """Validate and atomically write probe npz + sibling JSON metadata."""
    weights = np.asarray(params["weights"], dtype=np.float32)
    bias = np.asarray(params["bias"], dtype=np.float32)
    mean = np.asarray(params["mean"], dtype=np.float32)
    std = np.asarray(params["std"], dtype=np.float32)
    for name, array in (
        ("weights", weights),
        ("bias", bias),
        ("mean", mean),
        ("std", std),
    ):
        if not np.all(np.isfinite(array)):
            raise ValueError(f"artifact {name} contains non-finite values")
    if not np.all(std > 0):
        raise ValueError("artifact std must be strictly positive")
    threshold = float(metadata["threshold"])
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("artifact threshold must be a probability in [0, 1]")
    if metadata.get("format_version") != 1:
        raise ValueError("artifact format_version must be 1")
    for key in ("model", "adapter", "model_revision", "adapter_revision"):
        value = metadata.get(key)
        if not isinstance(value, str):
            raise ValueError(f"artifact {key} metadata must be a string")  # noqa: TRY004
        if not value.strip():
            raise ValueError(f"artifact {key} metadata must not be empty")

    npz_path = Path(npz_path)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = npz_path.with_name(npz_path.name + ".tmp")
    with open(tmp_npz, "wb") as handle:
        np.savez(
            handle,
            weights=weights,
            bias=bias,
            mean=mean,
            std=std,
            layer=np.asarray(int(metadata["layer"]), dtype=np.int64),
        )
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_npz, npz_path)

    json_path = npz_path.with_name(npz_path.stem + ".json")
    tmp_json = json_path.with_name(json_path.name + ".tmp")
    tmp_json.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp_json, json_path)
    return npz_path, json_path


def _write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def resolve_feature_provenance(splits, model_revision, adapter_revision):
    """Verify optional feature metadata and resolve effective model/adapter revisions."""
    feature_metas = {}
    for name, split in splits.items():
        meta = split.get("meta")
        if meta is None:
            continue
        if meta.get("model") != DEFAULT_MODEL:
            raise ValueError(f"{name}: feature model {meta.get('model')!r} != {DEFAULT_MODEL!r}")
        if meta.get("adapter") != DEFAULT_ADAPTER:
            raise ValueError(
                f"{name}: feature adapter {meta.get('adapter')!r} != " f"{DEFAULT_ADAPTER!r}"
            )
        if "format_version" in meta and meta.get("format_version") != 1:
            raise ValueError(
                f"{name}: unsupported feature format_version " f"{meta.get('format_version')!r}"
            )
        for key in ("model_revision", "adapter_revision"):
            value = meta.get(key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"{name}: feature metadata has empty {key}; extraction must pin "
                    "revisions via --model-revision/--adapter-revision"
                )
        feature_metas[name] = meta

    def resolve(key, cli_value, label):
        values = {str(meta[key]) for meta in feature_metas.values()}
        if len(values) > 1:
            raise ValueError(f"inconsistent feature metadata {label}: {sorted(values)}")
        feature_value = next(iter(values), "")
        if not cli_value:
            return feature_value
        if feature_value and feature_value != cli_value:
            raise ValueError(
                f"feature metadata {label} {feature_value!r} != CLI {label} {cli_value!r}"
            )
        return cli_value

    return (
        resolve("model_revision", str(model_revision or ""), "model_revision"),
        resolve("adapter_revision", str(adapter_revision or ""), "adapter_revision"),
    )


def train_probe(args):
    """Run layer sweep, select layer, calibrate threshold, save artifacts."""
    features_dir = Path(args.features_dir)
    records_dir = Path(args.records_dir)
    splits = {
        name: load_dataset(features_dir, records_dir, name) for name in TRAIN_SPLITS + VAL_SPLITS
    }
    base_layers = splits["cradle_train"]["layers"]
    for name, split in splits.items():
        if not np.array_equal(split["layers"], base_layers):
            raise ValueError(
                f"{name}: layers {split['layers'].tolist()} do not match "
                f"cradle_train {base_layers.tolist()}"
            )
    model_revision, adapter_revision = resolve_feature_provenance(
        splits, args.model_revision, args.adapter_revision
    )

    train_masks = {
        name: (
            clean_row_mask(splits[name]["records"], splits[name]["record_indices"], name)
            if name.startswith("cradle")
            else np.ones(splits[name]["hidden"].shape[0], dtype=bool)
        )
        for name in TRAIN_SPLITS
    }
    cradle_val_mask = clean_row_mask(
        splits["cradle_val"]["records"],
        splits["cradle_val"]["record_indices"],
        "cradle_val",
    )

    y_train_parts = [splits[name]["labels"][train_masks[name]] for name in TRAIN_SPLITS]
    y_train = np.concatenate(y_train_parts)
    y_val_cradle = splits["cradle_val"]["labels"][cradle_val_mask]
    y_val_icon = splits["icon_val"]["labels"]

    entries = []
    fitted = {}
    val_scores_by_layer = {}
    for layer in base_layers.tolist():
        layer = int(layer)
        X_train = np.concatenate(
            [
                take_layer(splits[name]["hidden"], splits[name]["layers"], layer)[train_masks[name]]
                for name in TRAIN_SPLITS
            ],
            axis=0,
        )
        params = fit_probe_arrays(X_train, y_train, seed=args.seed, class_weight=args.class_weight)
        fitted[layer] = params

        X_val_cradle = take_layer(
            splits["cradle_val"]["hidden"], splits["cradle_val"]["layers"], layer
        )[cradle_val_mask]
        scores_cradle = proba_from_params(
            X_val_cradle,
            params["weights"],
            params["bias"],
            params["mean"],
            params["std"],
        )
        X_val_icon = take_layer(splits["icon_val"]["hidden"], splits["icon_val"]["layers"], layer)
        scores_icon = proba_from_params(
            X_val_icon,
            params["weights"],
            params["bias"],
            params["mean"],
            params["std"],
        )
        val_scores_by_layer[layer] = {
            "cradle_val": scores_cradle,
            "icon_val": scores_icon,
        }
        entry = {
            "layer": layer,
            "val": {
                "cradle_val": _metric_block(y_val_cradle, scores_cradle),
                "icon_val": _metric_block(y_val_icon, scores_icon),
            },
        }
        entry["selection_score"] = metric_score(entry, args.select_metric)
        entries.append(entry)

    selected_layer = select_best_layer(entries, args.select_metric)
    selected_entry = next(entry for entry in entries if entry["layer"] == selected_layer)
    selected_params = fitted[selected_layer]
    selected_scores = val_scores_by_layer[selected_layer]
    cradle_scores = selected_scores["cradle_val"]
    icon_scores = selected_scores["icon_val"]

    cradle_negatives = cradle_scores[y_val_cradle == 0]
    threshold = threshold_at_fpr(cradle_negatives, args.target_fpr)
    threshold = float(min(1.0, max(0.0, threshold)))
    cradle_rates = rate_at_threshold(y_val_cradle, cradle_scores, threshold)
    icon_rates = rate_at_threshold(y_val_icon, icon_scores, threshold)
    cradle_tpr_points = tpr_at_fpr_points(y_val_cradle, cradle_scores)
    icon_tpr_points = (
        tpr_at_fpr_points(y_val_icon, icon_scores)
        if np.any(y_val_icon == 1) and np.any(y_val_icon == 0)
        else {}
    )

    def full_val_block(entry_block, rates, tpr_points):
        n = int(entry_block["n"])
        n_pos = int(entry_block["n_pos"])
        return {
            **entry_block,
            "prevalence": float(n_pos / n) if n else None,
            "threshold": threshold,
            "recall": rates["recall"],
            "fpr": rates["fpr"],
            "flagged": rates["flagged"],
            "tpr_at_fpr": tpr_points,
        }

    cradle_val_full = full_val_block(
        selected_entry["val"]["cradle_val"], cradle_rates, cradle_tpr_points
    )
    icon_val_full = full_val_block(selected_entry["val"]["icon_val"], icon_rates, icon_tpr_points)

    cradle_train_keep_indices = clean_filter_indices(
        splits["cradle_train"]["records"], "cradle_train"
    )
    cradle_val_keep_indices = clean_filter_indices(splits["cradle_val"]["records"], "cradle_val")
    cradle_train_clean = splits["cradle_train"]["labels"][train_masks["cradle_train"]]
    icon_train_clean = splits["icon_train"]["labels"][train_masks["icon_train"]]
    train_counts = {
        "total": int(y_train.size),
        "cradle_train": int(cradle_train_clean.size),
        "icon_train": int(icon_train_clean.size),
        "cradle_train_total_records": len(splits["cradle_train"]["records"]),
        "cradle_train_clean_records": len(cradle_train_keep_indices),
        "cradle_train_dropped_continuation": len(splits["cradle_train"]["records"])
        - len(cradle_train_keep_indices),
        "cradle_train_extracted_rows": int(splits["cradle_train"]["hidden"].shape[0]),
        "cradle_train_used_rows": int(train_masks["cradle_train"].sum()),
        "cradle_train_labeled": int((cradle_train_clean == 1).sum()),
        "cradle_train_clean_negatives": int((cradle_train_clean == 0).sum()),
    }
    val_counts = {
        "total": int(y_val_cradle.size + y_val_icon.size),
        "cradle_val": int(y_val_cradle.size),
        "icon_val": int(y_val_icon.size),
        "cradle_val_total_records": len(splits["cradle_val"]["records"]),
        "cradle_val_clean_records": len(cradle_val_keep_indices),
        "cradle_val_dropped_continuation": len(splits["cradle_val"]["records"])
        - len(cradle_val_keep_indices),
        "cradle_val_extracted_rows": int(splits["cradle_val"]["hidden"].shape[0]),
        "cradle_val_used_rows": int(cradle_val_mask.sum()),
        "cradle_val_labeled": int((y_val_cradle == 1).sum()),
        "cradle_val_clean_negatives": int((y_val_cradle == 0).sum()),
    }

    created = datetime.now(UTC).isoformat()
    metadata = {
        "model": str(DEFAULT_MODEL),
        "adapter": str(DEFAULT_ADAPTER),
        "model_revision": str(model_revision),
        "adapter_revision": str(adapter_revision),
        "layer": int(selected_layer),
        "threshold": float(threshold),
        "max_tokens": int(args.max_tokens),
        "format_version": 1,
        "created": created,
        "target_fpr": float(args.target_fpr),
        "select_metric": args.select_metric,
        "train_counts": train_counts,
        "val_counts": val_counts,
        "selection": {
            "metric": args.select_metric,
            "score": selected_entry["selection_score"],
            "selected_layer": int(selected_layer),
            "layers_evaluated": [int(layer) for layer in base_layers.tolist()],
        },
        "val_metrics": {
            "cradle_val": cradle_val_full,
            "icon_val": icon_val_full,
        },
        "metrics": {
            "selection_metric": args.select_metric,
            "selection_score": selected_entry["selection_score"],
            "target_fpr": float(args.target_fpr),
            "threshold": float(threshold),
            "val_cradle_recall": cradle_rates["recall"],
            "val_cradle_fpr": cradle_rates["fpr"],
            "val_fpr_achieved": cradle_rates["fpr"],
            "val_recall_at_threshold": cradle_rates["recall"],
            "val_icon_recall": icon_rates["recall"],
            "val_icon_fpr": icon_rates["fpr"],
            "val_tpr_at_fpr": cradle_tpr_points,
            "val_icon_tpr_at_fpr": icon_tpr_points,
            "validation": {
                "cradle_val": cradle_val_full,
                "icon_val": icon_val_full,
            },
        },
    }
    sweep = {
        "model": str(DEFAULT_MODEL),
        "adapter": str(DEFAULT_ADAPTER),
        "model_revision": str(model_revision),
        "adapter_revision": str(adapter_revision),
        "select_metric": args.select_metric,
        "target_fpr": float(args.target_fpr),
        "created": created,
        "layers": entries,
        "selected_layer": int(selected_layer),
        "selection_score": selected_entry["selection_score"],
        "selected_val": {
            "cradle_val": cradle_val_full,
            "icon_val": icon_val_full,
        },
    }

    npz_path, json_path = save_artifact(args.out, selected_params, metadata)
    sweep_path = _write_json(args.sweep_out, sweep)
    print(
        f"selected layer {selected_layer} ({args.select_metric}="
        f"{selected_entry['selection_score']:.4f}) threshold={threshold:.4f} "
        f"cradle_val_fpr={cradle_rates['fpr']} "
        f"cradle_val_recall={cradle_rates['recall']} "
        f"icon_val_fpr={icon_rates['fpr']} icon_val_recall={icon_rates['recall']}"
    )
    print(f"wrote {npz_path}, {json_path}, {sweep_path}")
    return {"metadata": metadata, "sweep": sweep, "npz_path": npz_path}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train the crisis linear probe.")
    parser.add_argument("--features-dir", default="data/crisis/features")
    parser.add_argument("--records-dir", default="data/crisis/processed")
    parser.add_argument("--out", default="models/crisis_probe/probe.npz")
    parser.add_argument("--target-fpr", type=float, default=DEFAULT_TARGET_FPR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-revision", default=PINNED_MODEL_REVISION)
    parser.add_argument("--adapter-revision", default=PINNED_ADAPTER_REVISION)
    parser.add_argument("--sweep-out", default="data/crisis/eval/layer_sweep.json")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument(
        "--select-metric",
        default="auprc",
        choices=["auprc", "auroc", "auprc_mean", "auroc_mean"],
        help="CRADLE-val selection metric; *_mean names are legacy aliases for "
        "the same CRADLE-val metric",
    )
    parser.add_argument("--class-weight", default=None, choices=[None, "balanced"])
    args = parser.parse_args(argv)
    if args.max_tokens < 1:
        raise ValueError("max-tokens must be positive")
    return train_probe(args)


if __name__ == "__main__":
    main()
