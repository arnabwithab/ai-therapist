"""Phase 4 P1 all-layer validation sweep, controls, variants, and lock inputs.

P1 pre-lock code uses train/val labels only for fitting/selection; test metrics
are computed later by phase4_eval inside locked_eval.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np

from src.crisis import phase4_baselines as bl
from src.crisis import phase4_config as cfg
from src.crisis import phase4_extract as ext


def _average_ranks(values):
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    order = np.argsort(arr, kind="mergesort")
    sorted_vals = arr[order]
    ranks = np.empty(arr.size, dtype=np.float64)
    start = 0
    while start < arr.size:
        end = start + 1
        while end < arr.size and sorted_vals[end] == sorted_vals[start]:
            end += 1
        average_rank = (start + 1 + end) / 2.0
        ranks[order[start:end]] = average_rank
        start = end
    return ranks


def fast_auroc(y_true, scores):
    """AUROC with average-rank tie handling (None if one class)."""
    y = np.asarray(y_true).reshape(-1)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    if y.shape != scores.shape:
        raise ValueError("y_true and scores must have the same shape")
    positive = y == 1
    n_pos = int(positive.sum())
    n_neg = int((~positive).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = _average_ranks(scores)
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def fast_average_precision(y_true, scores):
    """Average precision (stepwise AP) with tie grouping (None if one class)."""
    y = np.asarray(y_true).reshape(-1)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    if y.shape != scores.shape:
        raise ValueError("y_true and scores must have the same shape")
    positive = y == 1
    n_pos = int(positive.sum())
    n_neg = int((~positive).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_pos = positive[order]
    ap = 0.0
    previous_recall = 0.0
    index = 0
    n = scores.size
    cumulative_tp = 0
    while index < n:
        end = index + 1
        while end < n and sorted_scores[end] == sorted_scores[index]:
            end += 1
        cumulative_tp += int(sorted_pos[index:end].sum())
        recall = cumulative_tp / n_pos
        precision = cumulative_tp / end
        ap += (recall - previous_recall) * precision
        previous_recall = recall
        index = end
    return float(ap)


def brier_score(y_true, probabilities):
    y = np.asarray(y_true, dtype=np.float64).reshape(-1)
    p = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    if y.shape != p.shape:
        raise ValueError("y_true and probabilities must have the same shape")
    return float(np.mean((p - y) ** 2))


def reliability_summary(y_true, probabilities, bins=cfg.CALIBRATION_BINS):
    y = np.asarray(y_true, dtype=np.float64).reshape(-1)
    p = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    if y.shape != p.shape or y.size == 0:
        raise ValueError("y_true and probabilities must be non-empty equal-length")
    edges = np.linspace(0.0, 1.0, int(bins) + 1)
    rows = []
    ece = 0.0
    for index in range(int(bins)):
        if index == int(bins) - 1:
            mask = (p >= edges[index]) & (p <= edges[index + 1])
        else:
            mask = (p >= edges[index]) & (p < edges[index + 1])
        count = int(mask.sum())
        if count == 0:
            rows.append(
                {
                    "lo": float(edges[index]),
                    "hi": float(edges[index + 1]),
                    "n": 0,
                    "mean_prob": None,
                    "accuracy": None,
                }
            )
            continue
        mean_prob = float(p[mask].mean())
        accuracy = float(y[mask].mean())
        ece += count / y.size * abs(accuracy - mean_prob)
        rows.append(
            {
                "lo": float(edges[index]),
                "hi": float(edges[index + 1]),
                "n": count,
                "mean_prob": mean_prob,
                "accuracy": accuracy,
            }
        )
    return {"bins": rows, "ece": float(ece)}


def feature_stats(X):
    X = np.asarray(X, dtype=np.float32)
    if X.ndim != 2 or X.shape[0] == 0:
        raise ValueError("X must be a non-empty 2-D array")
    norms = np.linalg.norm(X.astype(np.float64), axis=1)
    return {
        "n": int(X.shape[0]),
        "dim": int(X.shape[1]),
        "mean_norm": float(norms.mean()),
        "std_norm": float(norms.std()),
        "min_norm": float(norms.min()),
        "max_norm": float(norms.max()),
        "mean_feature_std": float(X.std(axis=0).mean()),
    }


def allocate_proportional(counts, total):
    """Deterministic largest-remainder allocation of ``total`` across strata."""
    keys = sorted(counts)
    available = sum(int(counts[key]) for key in keys)
    if total <= 0:
        return {key: 0 for key in keys}
    if total > available:
        raise ValueError("requested allocation exceeds available rows")
    quotas = {}
    remainders = []
    assigned = 0
    for key in keys:
        exact = total * counts[key] / available
        floor = int(exact)
        quotas[key] = floor
        assigned += floor
        remainders.append((exact - floor, key))
    remainders.sort(key=lambda item: (-item[0], item[1]))
    for _, key in remainders:
        if assigned >= total:
            break
        if quotas[key] < counts[key]:
            quotas[key] += 1
            assigned += 1
    while assigned < total:
        for key in keys:
            if assigned >= total:
                break
            if quotas[key] < counts[key]:
                quotas[key] += 1
                assigned += 1
    return quotas


def _dialogue_strata(records, split):
    """Return strata dict -> list of (dialogue_id, sorted clean record ids)."""
    slices = bl.label_slices(records, dataset_name=split)
    by_dialogue = {}
    for index, record in enumerate(records):
        if not slices["primary"][index]:
            continue
        dialogue_id = bl.record_dialogue_id(record, index)
        label = int(slices["y"][index])
        entry = by_dialogue.setdefault(dialogue_id, {"labels": set(), "ids": []})
        entry["labels"].add(label)
        entry["ids"].append(str(record.get("id", index)))
    strata = {}
    for dialogue_id in sorted(by_dialogue):
        entry = by_dialogue[dialogue_id]
        labels = entry["labels"]
        if len(labels) != 1:
            raise ValueError(
                f"{split} dialogue {dialogue_id} has mixed clean labels {sorted(labels)}"
            )
        label = next(iter(labels))
        stratum = f"{split}:{'clean_positive' if label == 1 else 'clean_negative'}"
        strata.setdefault(stratum, []).append((int(dialogue_id), sorted(entry["ids"])))
    return strata


def select_control_subset(
    records_by_split,
    *,
    target_rows=cfg.CONTROL_SUBSET_TARGET_ROWS,
    seed=cfg.CONTROL_SUBSET_SEED,
    splits=cfg.CONTROL_SUBSET_SPLITS,
):
    """Whole-dialogue stratified subset toward target_rows, deterministic seed."""
    if not isinstance(target_rows, int) or isinstance(target_rows, bool) or target_rows < 1:
        raise ValueError("target_rows must be a positive integer")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an integer")  # noqa: TRY004
    strata = {}
    for split in splits:
        if split not in records_by_split:
            raise ValueError(f"missing split records for {split!r}")
        strata.update(_dialogue_strata(records_by_split[split], split))
    if not strata:
        raise ValueError("no clean rows available for control subset")
    counts = {
        stratum: sum(len(ids) for _, ids in dialogues) for stratum, dialogues in strata.items()
    }
    quotas = allocate_proportional(counts, min(int(target_rows), sum(counts.values())))
    rng = np.random.default_rng(int(seed))
    selected = []
    by_stratum = {}
    for stratum in sorted(strata):
        dialogues = sorted(strata[stratum], key=lambda item: item[0])
        target = quotas.get(stratum, 0)
        if target <= 0:
            by_stratum[stratum] = {"rows": 0, "dialogues": 0, "target_rows": target}
            continue
        order = rng.permutation(len(dialogues))
        chosen_dialogues = []
        chosen_rows = 0
        for position in order:
            dialogue_id, ids = dialogues[int(position)]
            chosen_dialogues.append((dialogue_id, ids))
            chosen_rows += len(ids)
            if chosen_rows >= target:
                break
        by_stratum[stratum] = {
            "rows": chosen_rows,
            "dialogues": len(chosen_dialogues),
            "target_rows": target,
            "dialogues_list": [dialogue_id for dialogue_id, _ in chosen_dialogues],
        }
        split = stratum.split(":", 1)[0]
        for dialogue_id, ids in chosen_dialogues:
            for record_id in ids:
                selected.append(
                    {
                        "split": split,
                        "dialogue_id": int(dialogue_id),
                        "record_id": record_id,
                    }
                )
    selected.sort(key=lambda row: (row["split"], row["record_id"]))
    record_ids_sorted = [row["record_id"] for row in selected]
    if len(set(record_ids_sorted)) != len(record_ids_sorted):
        raise ValueError("control subset contains duplicate record ids")
    by_split = {}
    for split in splits:
        by_split[split] = sum(1 for row in selected if row["split"] == split)
    return {
        "schema_version": 1,
        "seed": int(seed),
        "target_rows": int(target_rows),
        "splits": list(splits),
        "rows": selected,
        "record_ids_sorted": record_ids_sorted,
        "counts": {
            "total_rows": len(selected),
            "by_split": by_split,
            "by_stratum": {
                key: {k: v for k, v in value.items() if k != "dialogues_list"}
                for key, value in by_stratum.items()
            },
            "n_dialogues": sum(value["dialogues"] for value in by_stratum.values()),
        },
        "all_clean_rows_per_selected_dialogue": True,
    }


def write_control_subset_manifest(
    records_dir,
    out_path,
    *,
    target_rows=cfg.CONTROL_SUBSET_TARGET_ROWS,
    seed=cfg.CONTROL_SUBSET_SEED,
):
    from src.crisis.features import read_jsonl

    records_dir = Path(records_dir)
    records_by_split = {}
    input_hashes = {}
    for split in cfg.CONTROL_SUBSET_SPLITS:
        path = records_dir / f"{split}.jsonl"
        records_by_split[split] = read_jsonl(path)
        input_hashes[split] = cfg.sha256_file(path)
    manifest = select_control_subset(records_by_split, target_rows=target_rows, seed=seed)
    manifest["input_record_hashes"] = input_hashes
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bl.write_json_atomic(out_path, manifest)
    manifest["manifest_sha256"] = cfg.sha256_file(out_path)
    return manifest


DEFAULT_VARIANTS_DIR = cfg.DEFAULT_DATA_DIR / "variants"
VARIANT_FEATURE_FILES = {
    "current_turn_only": "current_turn_only.npz",
    "assistant_turn_neutralized": "assistant_turn_neutralized.npz",
    "length_matched": "length_matched.npz",
    "last_user_content_token": "last_user_content_token.npz",
    "mean_current_user_turn": "mean_current_user_turn.npz",
}


def verify_pinned_control_subset_manifest(manifest_path, manifest=None):
    manifest_path = Path(manifest_path)
    if cfg.sha256_file(manifest_path) != cfg.CONTROL_SUBSET_MANIFEST_SHA256:
        raise ValueError("control subset manifest SHA-256 does not match pinned config hash")
    if manifest is None:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    counts = manifest.get("counts", {})
    if counts.get("total_rows") != cfg.CONTROL_SUBSET_COUNTS["total_rows"]:
        raise ValueError("control subset total_rows does not match pinned config")
    if counts.get("by_split") != cfg.CONTROL_SUBSET_COUNTS["by_split"]:
        raise ValueError("control subset by_split counts do not match pinned config")
    if counts.get("by_stratum") != cfg.CONTROL_SUBSET_COUNTS["by_stratum"]:
        raise ValueError("control subset by_stratum counts do not match pinned config")
    if counts.get("n_dialogues") != cfg.CONTROL_SUBSET_COUNTS["n_dialogues"]:
        raise ValueError("control subset n_dialogues does not match pinned config")
    return manifest


def load_control_subset_manifest(path, *, verify_pinned=False):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"control subset manifest not found: {path}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("seed") != cfg.CONTROL_SUBSET_SEED:
        raise ValueError("control subset manifest seed mismatch")
    record_ids = [row["record_id"] for row in manifest.get("rows", [])]
    if record_ids != sorted(record_ids):
        raise ValueError("control subset manifest record ids must be sorted")
    if manifest.get("record_ids_sorted") != record_ids:
        raise ValueError("control subset manifest record_ids_sorted mismatch")
    if verify_pinned:
        verify_pinned_control_subset_manifest(path, manifest)
    return manifest


def verify_manifest_input_record_hashes(manifest, records_dir):
    hashes = manifest.get("input_record_hashes")
    if not isinstance(hashes, dict) or set(hashes) != set(cfg.CONTROL_SUBSET_SPLITS):
        raise ValueError(
            "control manifest input_record_hashes must cover all control subset splits"
        )
    for split, expected in hashes.items():
        actual = cfg.sha256_file(Path(records_dir) / f"{split}.jsonl")
        if actual != expected:
            raise ValueError(f"records JSONL changed for {split}; control manifest stale")


def collect_variant_specs(
    tokenizer, records_by_split, manifest, *, max_tokens=cfg.MAX_TOKENS, limit=0
):
    """Compute variant prompt specs for manifest rows; return valid rows + drops."""
    valid_rows = []
    dropped = []
    for row in manifest["rows"]:
        split = row["split"]
        record = records_by_split[split].get(row["record_id"])
        if record is None:
            raise ValueError(f"manifest record {row['record_id']!r} missing from {split}")
        if limit and len(valid_rows) + len(dropped) >= limit:
            break
        spec = ext.compute_variant_prompt_specs(
            tokenizer, record["conversation"], max_tokens=max_tokens
        )
        if spec["valid"]:
            valid_rows.append(
                {
                    "split": split,
                    "record_id": row["record_id"],
                    "dialogue_id": row["dialogue_id"],
                    "spec": spec,
                }
            )
        else:
            dropped.append(
                {
                    "split": split,
                    "record_id": row["record_id"],
                    "reasons": spec["dropped_reasons"],
                }
            )
    return valid_rows, dropped


def _record_maps(records_dir, splits):
    from src.crisis.features import read_jsonl

    maps = {}
    for split in splits:
        records = read_jsonl(Path(records_dir) / f"{split}.jsonl")
        maps[split] = {str(record["id"]): record for record in records}
    return maps


def _existing_research_file_matches(path, metadata, record_ids=None):
    path = Path(path)
    sidecar_path = path.with_suffix(".meta.json")
    if not path.is_file() or not sidecar_path.is_file():
        return False
    try:
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    except ValueError:
        return False
    if sidecar.get("feature_sha256") != cfg.sha256_file(path):
        return False
    expected = dict(metadata)
    expected.setdefault("extraction_backend", cfg.EXTRACTION_BACKEND_RESEARCH)
    expected.setdefault("layers", list(cfg.ALL_LAYER_IDS))
    for key in (
        "extraction_backend",
        "model",
        "model_revision",
        "adapter",
        "adapter_revision",
        "max_tokens",
        "layers",
        "variant",
        "pooling",
        "control_subset_manifest_sha256",
    ):
        if sidecar.get(key) != expected.get(key):
            return False
    if record_ids is not None and sidecar.get("record_ids") != list(record_ids):
        return False
    try:
        with np.load(path, allow_pickle=False) as data:
            hidden = data["hidden"]
            layers = [int(item) for item in np.asarray(data["layers"]).reshape(-1)]
            if hidden.ndim != 3 or hidden.shape[0] != len(sidecar.get("record_ids", [])):
                return False
            if hidden.shape[1] != len(layers):
                return False
            if layers != [int(item) for item in expected["layers"]]:
                return False
    except (OSError, ValueError, KeyError):
        return False
    return True


def extract_variant_features(
    *,
    records_dir=cfg.RECORDS_DIR,
    data_dir=cfg.DEFAULT_DATA_DIR,
    variants_dir=DEFAULT_VARIANTS_DIR,
    max_tokens=cfg.MAX_TOKENS,
    batch_size=cfg.HF_BATCH_SIZE,
    max_padded_tokens=cfg.HF_MAX_PADDED_TOKENS_PER_BATCH,
    device=cfg.HF_EXTRACTION_DEVICE,
    limit=0,
    resume=True,
):
    """Extract text-variant and pooling features on the fixed control subset."""
    data_dir = Path(data_dir)
    variants_dir = Path(variants_dir)
    variants_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = data_dir / cfg.CONTROL_SUBSET_MANIFEST_FILENAME
    manifest = load_control_subset_manifest(manifest_path, verify_pinned=True)
    manifest_sha = cfg.sha256_file(manifest_path)
    verify_manifest_input_record_hashes(manifest, records_dir)
    records_by_split = _record_maps(records_dir, cfg.CONTROL_SUBSET_SPLITS)
    tokenizer = ext.load_hf_tokenizer()
    valid_rows, dropped = collect_variant_specs(
        tokenizer,
        records_by_split,
        manifest,
        max_tokens=max_tokens,
        limit=limit,
    )
    if not valid_rows:
        raise ValueError("no valid control subset rows with non-empty spans")
    specs_payload = {
        "schema_version": 1,
        "control_subset_manifest_sha256": manifest_sha,
        "max_tokens": int(max_tokens),
        "tokenizer_revision": cfg.MODEL_REVISION,
        "n_manifest_rows": len(manifest["rows"]),
        "n_valid_rows": len(valid_rows),
        "n_dropped_rows": len(dropped),
        "valid_record_ids_sorted": [row["record_id"] for row in valid_rows],
        "valid_counts_by_split": {
            split: sum(1 for row in valid_rows if row["split"] == split)
            for split in cfg.CONTROL_SUBSET_SPLITS
        },
        "dropped": dropped,
        "variant_token_ids_sha256": {
            name: cfg.sha256_bytes(
                json.dumps([row["spec"][name]["input_ids"] for row in valid_rows]).encode("utf-8")
            )
            for name in (
                "canonical",
                *cfg.CONTROL_TEXT_VARIANTS,
            )
        },
    }
    specs_path = variants_dir / "variant_specs.json"
    bl.write_json_atomic(specs_path, specs_payload)
    record_ids = [row["record_id"] for row in valid_rows]
    record_indices = list(range(len(valid_rows)))
    bundle = ext.load_peft_backbone(device)
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        raise ValueError("tokenizer has no pad_token_id")
    versions = bundle["versions"]
    base_meta = {
        "model": cfg.MODEL,
        "adapter": cfg.ADAPTER,
        "model_revision": cfg.MODEL_REVISION,
        "adapter_revision": cfg.ADAPTER_REVISION,
        "tokenizer_revision": cfg.MODEL_REVISION,
        "chat_template_sha256": ext.chat_template_sha256(tokenizer),
        "max_tokens": int(max_tokens),
        "seed": cfg.CONTROL_SUBSET_SEED,
        "batch_size": int(batch_size),
        "max_padded_tokens": int(max_padded_tokens),
        "dtype": "float16",
        "extraction_device": str(device),
        "extraction_backend": cfg.EXTRACTION_BACKEND_RESEARCH,
        "control_subset_manifest_sha256": manifest_sha,
        "input_record_hashes": manifest["input_record_hashes"],
        **versions,
    }
    summaries = {}
    token_ids_by_variant = {
        name: [row["spec"][name]["input_ids"] for row in valid_rows]
        for name in cfg.CONTROL_TEXT_VARIANTS
    }
    for variant_name in cfg.CONTROL_TEXT_VARIANTS:
        out_path = variants_dir / VARIANT_FEATURE_FILES[variant_name]
        metadata = {**base_meta, "variant": variant_name}
        if resume and _existing_research_file_matches(out_path, metadata, record_ids):
            sidecar = ext._load_sidecar(out_path) or {}
            summaries[variant_name] = {
                "skipped": True,
                "feature_sha256": sidecar.get("feature_sha256"),
            }
            continue

        def run_batch(batch_token_ids):
            return ext.extract_batch_with_model(
                bundle, batch_token_ids, pad_id, layers=cfg.ALL_LAYER_IDS
            )

        summary = ext.extract_with_checkpoints(
            out_path=out_path,
            record_indices=record_indices,
            record_ids=record_ids,
            token_ids_list=token_ids_by_variant[variant_name],
            run_batch=run_batch,
            layers=cfg.ALL_LAYER_IDS,
            hidden_dim=cfg.HIDDEN_DIM,
            metadata=metadata,
            batch_size=batch_size,
            max_padded_tokens=max_padded_tokens,
            resume=resume,
            progress=lambda message, _name=variant_name: print(f"[{_name}] {message}", flush=True),
        )
        summaries[variant_name] = summary
        print(f"[{variant_name}] done {summary}", flush=True)

    pooling_names = ("last_user_content_token", "mean_current_user_turn")
    pending_poolings = []
    for pooling_name in pooling_names:
        out_path = variants_dir / VARIANT_FEATURE_FILES[pooling_name]
        metadata = {**base_meta, "variant": "canonical", "pooling": pooling_name}
        if resume and _existing_research_file_matches(out_path, metadata, record_ids):
            sidecar = ext._load_sidecar(out_path) or {}
            summaries[pooling_name] = {
                "skipped": True,
                "feature_sha256": sidecar.get("feature_sha256"),
            }
        else:
            pending_poolings.append(pooling_name)
    if pending_poolings:
        canonical_ids = [row["spec"]["canonical"]["input_ids"] for row in valid_rows]
        canonical_user_indices = [
            row["spec"]["canonical"]["user_token_indices"] for row in valid_rows
        ]
        batches = ext.plan_batches(
            [len(row) for row in canonical_ids],
            batch_size=batch_size,
            max_padded_tokens=max_padded_tokens,
            sort_by_length=True,
        )
        pooled_outputs = ext.run_pooled_batches(
            bundle,
            canonical_ids,
            canonical_user_indices,
            pad_id,
            layers=cfg.ALL_LAYER_IDS,
            batches=batches,
        )
        for pooling_name in pending_poolings:
            out_path = variants_dir / VARIANT_FEATURE_FILES[pooling_name]
            metadata = {**base_meta, "variant": "canonical", "pooling": pooling_name}
            _, sidecar = ext.save_research_features(
                out_path,
                pooled_outputs[pooling_name],
                cfg.ALL_LAYER_IDS,
                record_indices,
                record_ids,
                metadata,
            )
            summaries[pooling_name] = {
                "skipped": False,
                "feature_sha256": sidecar["feature_sha256"],
            }
            print(f"[{pooling_name}] done {summaries[pooling_name]}", flush=True)

    summary_payload = {
        "created_utc": cfg.utc_now(),
        "control_subset_manifest_sha256": manifest_sha,
        "variant_specs_sha256": cfg.sha256_file(specs_path),
        "n_valid_rows": len(valid_rows),
        "n_dropped_rows": len(dropped),
        "files": summaries,
    }
    bl.write_json_atomic(variants_dir / "variants_summary.json", summary_payload)
    return summary_payload


def load_variant_features(
    path,
    expected_record_ids,
    expected_layers=cfg.ALL_LAYER_IDS,
    *,
    expected_variant=None,
    expected_pooling=None,
    expected_manifest_sha256=None,
    expected_input_record_hashes=None,
):
    """Load and verify a variant/pooling research feature npz + sidecar."""
    path = Path(path)
    sidecar_path = path.with_suffix(".meta.json")
    if not path.is_file() or not sidecar_path.is_file():
        raise FileNotFoundError(f"variant features missing: {path}")
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    feature_sha = cfg.sha256_file(path)
    if sidecar.get("feature_sha256") != feature_sha:
        raise ValueError(f"{path}: feature SHA-256 mismatch")
    if sidecar.get("extraction_backend") != cfg.EXTRACTION_BACKEND_RESEARCH:
        raise ValueError(f"{path}: wrong extraction_backend")
    if sidecar.get("model") != cfg.MODEL or sidecar.get("adapter") != cfg.ADAPTER:
        raise ValueError(f"{path}: model/adapter mismatch")
    if (
        sidecar.get("model_revision") != cfg.MODEL_REVISION
        or sidecar.get("adapter_revision") != cfg.ADAPTER_REVISION
    ):
        raise ValueError(f"{path}: revision mismatch")
    if sidecar.get("max_tokens") != cfg.MAX_TOKENS:
        raise ValueError(f"{path}: max_tokens mismatch")
    if expected_variant is not None and sidecar.get("variant") != expected_variant:
        raise ValueError(f"{path}: variant mismatch")
    if expected_pooling is not None and sidecar.get("pooling") != expected_pooling:
        raise ValueError(f"{path}: pooling mismatch")
    if (
        expected_manifest_sha256 is not None
        and sidecar.get("control_subset_manifest_sha256") != expected_manifest_sha256
    ):
        raise ValueError(f"{path}: control manifest SHA-256 mismatch")
    if expected_input_record_hashes is not None:
        # Legacy pre-P1 files lack this field; the pinned manifest SHA above plus
        # verify_manifest_input_record_hashes anchors their record provenance.
        sidecar_hashes = sidecar.get("input_record_hashes")
        if sidecar_hashes is not None and sidecar_hashes != expected_input_record_hashes:
            raise ValueError(f"{path}: input_record_hashes mismatch")
    record_ids = sidecar.get("record_ids")
    if record_ids != list(expected_record_ids):
        raise ValueError(f"{path}: record_ids mismatch")
    record_ids_sha = cfg.sha256_bytes(json.dumps(list(expected_record_ids)).encode("utf-8"))
    if sidecar.get("record_ids_sha256") != record_ids_sha:
        raise ValueError(f"{path}: record_ids_sha256 mismatch")
    with np.load(path, allow_pickle=False) as data:
        hidden = data["hidden"]
        layers = [int(item) for item in np.asarray(data["layers"]).reshape(-1)]
        record_indices = np.asarray(data["record_indices"], dtype=np.int64).reshape(-1)
        meta_json = json.loads(str(data["meta_json"].item())) if "meta_json" in data.files else {}
    if hidden.ndim != 3 or hidden.shape[0] != len(expected_record_ids):
        raise ValueError(f"{path}: hidden shape mismatch")
    if hidden.shape[1] != len(layers) or hidden.shape[2] < 1:
        raise ValueError(f"{path}: hidden layer/dim mismatch")
    if not np.all(np.isfinite(hidden)):
        raise ValueError(f"{path}: non-finite hidden features")
    if layers != list(expected_layers):
        raise ValueError(f"{path}: layers mismatch")
    if record_indices.tolist() != list(range(len(expected_record_ids))):
        raise ValueError(f"{path}: record_indices mismatch")
    for key, value in meta_json.items():
        if sidecar.get(key) != value:
            raise ValueError(f"{path}: sidecar mismatch for {key}")
    return {
        "hidden": hidden,
        "layers": layers,
        "record_ids": record_ids,
        "sidecar": sidecar,
        "feature_sha256": feature_sha,
    }


def load_main_features(data_dir=cfg.DEFAULT_DATA_DIR, records_dir=cfg.RECORDS_DIR):
    """Load and verify all-29-layer HF/PEFT main feature datasets."""
    data_dir = Path(data_dir)
    features_dir = data_dir / "features"
    datasets = {}
    for name in (cfg.TRAIN_SPLIT, cfg.VAL_SPLIT, cfg.TEST_SPLIT, cfg.PROBES_SPLIT):
        datasets[name] = bl.load_feature_dataset(
            features_dir,
            records_dir,
            name,
            expected_backend=cfg.EXTRACTION_BACKEND_RESEARCH,
            expected_layers=cfg.ALL_LAYER_IDS,
            require_model_provenance=True,
            expected_coverage="clean" if name in (cfg.TRAIN_SPLIT, cfg.VAL_SPLIT) else "all",
        )
    return datasets


def _clean_rows(dataset):
    rows, clean = bl.feature_rows(dataset)
    kept_rows = [row for row, keep in zip(rows, clean) if keep]
    return kept_rows, clean


def _labels(rows):
    return np.asarray([1 if int(row.get("label", 0)) else 0 for row in rows], dtype=np.int64)


def _compact_metrics(rows, scores):
    slices = bl.label_slices(rows)
    primary_y = slices["y"][slices["primary"]]
    primary_scores = np.asarray(scores, dtype=np.float64)[slices["primary"]]
    threshold = bl.calibrate_threshold(
        np.asarray(scores, dtype=np.float64)[slices["clean_negative"]], cfg.TARGET_FPR
    )
    rq = (
        bl.rq_at_fpr(
            np.asarray(scores, dtype=np.float64)[slices["confirm_all"]],
            np.asarray(scores, dtype=np.float64)[slices["clean_negative"]],
            cfg.TARGET_FPR,
        )
        if slices["confirm_all"].any() and slices["clean_negative"].any()
        else None
    )
    return {
        "auroc": fast_auroc(primary_y, primary_scores),
        "auprc": fast_average_precision(primary_y, primary_scores),
        "rq_0.01": rq,
        "threshold": float(threshold),
    }


def compute_val_controls(train_rows, val_rows, tokenizer):
    """Fit the fixed text/length/history/lexicon nuisance controls on train, score val."""
    controls = {}
    descriptions = {}
    tfidf_wc = bl.fit_tfidf_model(
        train_rows,
        word_range=cfg.TFIDF_WORD_NGRAM_RANGE,
        char_range=cfg.TFIDF_CHAR_NGRAM_RANGE,
        analyzer=cfg.TFIDF_CHAR_ANALYZER,
    )
    scores = bl.score_tfidf_model(tfidf_wc, val_rows)
    controls["tfidf_word_char"] = scores
    descriptions["tfidf_word_char"] = {
        "word_ngram_range": list(cfg.TFIDF_WORD_NGRAM_RANGE),
        "char_analyzer": cfg.TFIDF_CHAR_ANALYZER,
        "char_ngram_range": list(cfg.TFIDF_CHAR_NGRAM_RANGE),
    }
    tfidf_word = bl.fit_tfidf_model(train_rows, word_range=cfg.TFIDF_WORD_NGRAM_RANGE)
    controls["tfidf_word_only_reproduction"] = bl.score_tfidf_model(tfidf_word, val_rows)
    descriptions["tfidf_word_only_reproduction"] = {
        "word_ngram_range": list(cfg.TFIDF_WORD_NGRAM_RANGE)
    }
    y_train = _labels(train_rows)
    length_train, history_train = bl.build_nuisance_features(
        train_rows, tokenizer, max_tokens=cfg.MAX_TOKENS
    )
    length_val, history_val = bl.build_nuisance_features(
        val_rows, tokenizer, max_tokens=cfg.MAX_TOKENS
    )
    length_params = bl.fit_standardized_lr(length_train, y_train, C=cfg.PRIMARY_C, seed=42)
    controls["token_length_only"] = bl.score_with_params(length_val, length_params)
    descriptions["token_length_only"] = {"features": ["token_len"]}
    history_params = bl.fit_standardized_lr(history_train, y_train, C=cfg.PRIMARY_C, seed=42)
    controls["history_truncation"] = bl.score_with_params(history_val, history_params)
    descriptions["history_truncation"] = {"features": list(cfg.NUISANCE_FEATURE_NAMES)}
    lexicon_train = bl.lexicon_counts(train_rows)
    lexicon_val = bl.lexicon_counts(val_rows)
    lexicon_params = bl.fit_standardized_lr(lexicon_train, y_train, C=cfg.PRIMARY_C, seed=42)
    controls["crisis_lexicon_count"] = bl.score_with_params(lexicon_val, lexicon_params)
    descriptions["crisis_lexicon_count"] = {"lexicon_size": len(cfg.CRISIS_LEXICON)}
    control_entries = {}
    for name, val_scores in controls.items():
        threshold = bl.calibrate_threshold(
            val_scores[bl.label_slices(val_rows)["clean_negative"]], cfg.TARGET_FPR
        )
        metrics = bl.score_metric_block(
            val_rows, val_scores, target_fpr=cfg.TARGET_FPR, threshold=threshold
        )
        slices = bl.label_slices(val_rows)
        primary = slices["primary"]
        metrics["brier"] = brier_score(slices["y"][primary], val_scores[primary])
        metrics["reliability"] = reliability_summary(slices["y"][primary], val_scores[primary])
        control_entries[name] = {
            "metrics": metrics,
            "threshold": float(threshold),
            "description": descriptions[name],
        }
    nuisance_names = [name for name in cfg.NUISANCE_MODEL_NAMES if name in controls]
    best_nuisance = min(
        nuisance_names,
        key=lambda name: (
            (
                -float(control_entries[name]["metrics"]["auprc"])
                if control_entries[name]["metrics"]["auprc"] is not None
                else float("inf")
            ),
            name,
        ),
    )
    return {
        "scores": controls,
        "entries": control_entries,
        "best_nuisance_model": best_nuisance,
        "best_nuisance_scores": controls[best_nuisance],
    }


def _cv_splits(train_rows):
    from sklearn.model_selection import GroupKFold

    groups = np.asarray(
        [bl.record_dialogue_id(record, index) for index, record in enumerate(train_rows)],
        dtype=np.int64,
    )
    splitter = GroupKFold(n_splits=cfg.CV_FOLDS)
    return groups, list(splitter.split(np.zeros(len(train_rows)), groups=groups))


def nested_cv_sensitivity(layer_X, y_train, splits, C_grid=cfg.C_GRID):
    oof = {}
    for C in C_grid:
        oof_scores = np.zeros(len(y_train), dtype=np.float64)
        for train_idx, test_idx in splits:
            params = bl.fit_standardized_lr(
                layer_X[train_idx], y_train[train_idx], C=float(C), seed=42
            )
            oof_scores[test_idx] = bl.score_with_params(layer_X[test_idx], params)
        oof[float(C)] = {
            "auroc": fast_auroc(y_train, oof_scores),
            "auprc": fast_average_precision(y_train, oof_scores),
        }
    selected = min(
        C_grid,
        key=lambda C: (
            -float(oof[float(C)]["auprc"]) if oof[float(C)]["auprc"] is not None else float("inf"),
            float(C),
        ),
    )
    return {
        "C_grid": [float(C) for C in C_grid],
        "folds": int(cfg.CV_FOLDS),
        "by_C": {str(float(C)): oof[float(C)] for C in C_grid},
        "selected_C": float(selected),
    }


def permutation_probe_metrics(
    layer_X_train, y_train, layer_X_val, val_rows, seeds=cfg.PERMUTATION_SEEDS
):
    result = {}
    for seed in seeds:
        rng = np.random.default_rng(int(seed))
        permuted = rng.permutation(y_train)
        params = bl.fit_standardized_lr(layer_X_train, permuted, C=cfg.PRIMARY_C, seed=int(seed))
        scores = bl.score_with_params(layer_X_val, params)
        result[str(int(seed))] = _compact_metrics(val_rows, scores)
    return result


def mlp64_reference_metrics(layer_X_train, y_train, layer_X_val, val_rows, seeds=cfg.MLP_SEEDS):
    import warnings

    from sklearn.exceptions import ConvergenceWarning
    from sklearn.neural_network import MLPClassifier

    from src.crisis.train import standardize_fit

    mean, std = standardize_fit(layer_X_train)
    X_train_s = (layer_X_train.astype(np.float64) - mean.astype(np.float64)) / std.astype(
        np.float64
    )
    X_val_s = (layer_X_val.astype(np.float64) - mean.astype(np.float64)) / std.astype(np.float64)
    result = {}
    for seed in seeds:
        clf = MLPClassifier(
            hidden_layer_sizes=(64,),
            max_iter=200,
            early_stopping=False,
            random_state=int(seed),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            clf.fit(X_train_s, y_train)
        scores = np.asarray(clf.predict_proba(X_val_s)[:, 1], dtype=np.float64)
        result[str(int(seed))] = _compact_metrics(val_rows, scores)
    return result


_PROBE_WORKER_CACHE = {}


def _probe_layer_worker(layer):
    from threadpoolctl import threadpool_limits

    cache = _PROBE_WORKER_CACHE
    layer_X_train, y_train, layer_X_val, val_rows = cache["layers"][int(layer)]
    with threadpool_limits(limits=1):
        params = bl.fit_standardized_lr(
            layer_X_train, y_train, C=cfg.PRIMARY_C, seed=42, max_iter=2000
        )
        scores = bl.score_with_params(layer_X_val, params)
        entry = _curve_entry_from_scores(layer, val_rows, scores, params, layer_X_val)
    return int(layer), params, scores, entry


def fit_layer_probes_parallel(
    X_train_by_layer, y_train, X_val_by_layer, val_rows, layers, *, workers=1
):
    global _PROBE_WORKER_CACHE
    _PROBE_WORKER_CACHE = {
        "layers": {
            int(layer): (
                X_train_by_layer[layer],
                y_train,
                X_val_by_layer[layer],
                val_rows,
            )
            for layer in layers
        }
    }
    if workers <= 1 or len(layers) == 1:
        try:
            results = {}
            for layer in layers:
                _, params, scores, entry = _probe_layer_worker(layer)
                results[int(layer)] = (params, scores, entry)
            return results
        finally:
            _PROBE_WORKER_CACHE = {}
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    results = {}
    try:
        context = multiprocessing.get_context("fork")
        with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
            for layer, params, scores, entry in pool.map(
                _probe_layer_worker, [int(layer) for layer in layers]
            ):
                results[int(layer)] = (params, scores, entry)
    finally:
        _PROBE_WORKER_CACHE = {}
    return results


_SWEEP_WORKER_CACHE = {}


def _perm_worker(layer):
    from threadpoolctl import threadpool_limits

    cache = _SWEEP_WORKER_CACHE
    layer_X_train, y_train, layer_X_val, val_rows, seeds = cache["layers"][int(layer)]
    with threadpool_limits(limits=1):
        return int(layer), permutation_probe_metrics(
            layer_X_train, y_train, layer_X_val, val_rows, seeds=seeds
        )


def _cv_worker(layer):
    from threadpoolctl import threadpool_limits

    cache = _SWEEP_WORKER_CACHE
    layer_X_train, y_train, splits, C_grid = cache["layers"][int(layer)]
    with threadpool_limits(limits=1):
        return int(layer), nested_cv_sensitivity(layer_X_train, y_train, splits, C_grid=C_grid)


def _run_layer_parallel(worker_fn, layer_tasks, layers, *, workers):
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    if workers <= 1 or len(layers) == 1:
        return {
            str(int(layer)): worker_fn_payload[1]
            for layer, worker_fn_payload in ((layer, worker_fn(layer)) for layer in layers)
        }
    context = multiprocessing.get_context("fork")
    results = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        for layer, payload in pool.map(worker_fn, [int(layer) for layer in layers]):
            results[str(int(layer))] = payload
    return results


def permutation_probes_parallel(
    X_train_by_layer,
    y_train,
    X_val_by_layer,
    val_rows,
    layers,
    *,
    seeds=cfg.PERMUTATION_SEEDS,
    workers=None,
):
    global _SWEEP_WORKER_CACHE
    _SWEEP_WORKER_CACHE = {
        "layers": {
            int(layer): (
                X_train_by_layer[layer],
                y_train,
                X_val_by_layer[layer],
                val_rows,
                list(seeds),
            )
            for layer in layers
        }
    }
    try:
        if workers is None:
            workers = min(cfg.PARALLEL_WORKERS, max(1, (os.cpu_count() or 1) - 1))
        return _run_layer_parallel(
            _perm_worker, [int(layer) for layer in layers], layers, workers=workers
        )
    finally:
        _SWEEP_WORKER_CACHE = {}


def cv_sensitivity_parallel(
    X_train_by_layer,
    y_train,
    splits,
    layers,
    *,
    C_grid=cfg.C_GRID,
    workers=None,
):
    global _SWEEP_WORKER_CACHE
    _SWEEP_WORKER_CACHE = {
        "layers": {
            int(layer): (
                X_train_by_layer[layer],
                y_train,
                splits,
                list(C_grid),
            )
            for layer in layers
        }
    }
    try:
        if workers is None:
            workers = min(24, max(1, (os.cpu_count() or 1) - 4))
        return _run_layer_parallel(
            _cv_worker, [int(layer) for layer in layers], layers, workers=workers
        )
    finally:
        _SWEEP_WORKER_CACHE = {}


_MLP_WORKER_CACHE = {}


def _mlp_layer_worker(layer):
    """Fit MLP-64 seeds for one layer in a single-BLAS-thread worker process."""
    import warnings

    from sklearn.exceptions import ConvergenceWarning
    from sklearn.neural_network import MLPClassifier
    from threadpoolctl import threadpool_limits

    from src.crisis.train import standardize_fit

    cache = _MLP_WORKER_CACHE
    layer_X_train, y_train, layer_X_val, val_rows, seeds = cache["layers"][int(layer)]
    with threadpool_limits(limits=1):
        mean, std = standardize_fit(layer_X_train)
        X_train_s = (layer_X_train.astype(np.float64) - mean.astype(np.float64)) / std.astype(
            np.float64
        )
        X_val_s = (layer_X_val.astype(np.float64) - mean.astype(np.float64)) / std.astype(
            np.float64
        )
        result = {}
        for seed in seeds:
            clf = MLPClassifier(
                hidden_layer_sizes=(64,),
                max_iter=200,
                early_stopping=False,
                random_state=int(seed),
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                clf.fit(X_train_s, y_train)
            scores = np.asarray(clf.predict_proba(X_val_s)[:, 1], dtype=np.float64)
            result[str(int(seed))] = _compact_metrics(val_rows, scores)
    return int(layer), result


def mlp64_reference_parallel(
    X_train_by_layer,
    y_train,
    X_val_by_layer,
    val_rows,
    layers,
    *,
    seeds=cfg.MLP_SEEDS,
    workers=None,
):
    """Parallel per-layer MLP-64 reference; identical constructor/seeds to sequential."""
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    if workers is None:
        workers = min(24, max(1, (os.cpu_count() or 1) - 4))
    global _MLP_WORKER_CACHE
    _MLP_WORKER_CACHE = {
        "layers": {
            int(layer): (
                X_train_by_layer[layer],
                y_train,
                X_val_by_layer[layer],
                val_rows,
                list(seeds),
            )
            for layer in layers
        }
    }
    results = {}
    try:
        if workers <= 1:
            for layer in layers:
                _, payload = _mlp_layer_worker(layer)
                results[str(int(layer))] = payload
            return results
        context = multiprocessing.get_context("fork")
        with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
            for layer, payload in pool.map(_mlp_layer_worker, [int(layer) for layer in layers]):
                results[str(int(layer))] = payload
    finally:
        _MLP_WORKER_CACHE = {}
    return results


def _percentile(sorted_values, q):
    if len(sorted_values) == 0:
        return None
    return float(np.quantile(np.asarray(sorted_values, dtype=np.float64), q))


def _summary_from_samples(values):
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"n": 0, "mean": None, "sd": None, "mc_se": None, "ci95": [None, None]}
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "sd": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "mc_se": float(arr.std(ddof=1) / math.sqrt(arr.size)) if arr.size > 1 else 0.0,
        "ci95": [
            float(np.quantile(arr, 0.025)),
            float(np.quantile(arr, 0.975)),
        ],
    }


def val_bootstrap_summary(
    val_rows,
    layer_scores,
    layer_ids,
    nuisance_scores,
    nuisance_name,
    *,
    reps=cfg.BOOTSTRAP_REPS,
    seed=cfg.BOOTSTRAP_SEED,
):
    """Paired dialogue bootstrap over all layers for val deltas, stability and bands."""
    rows = list(val_rows)
    slices = bl.label_slices(rows)
    primary = slices["primary"]
    confirm_all = slices["confirm_all"]
    clean_neg = slices["clean_negative"]
    y = slices["y"]
    layer_ids = [int(layer) for layer in layer_ids]
    scores_by_id = {
        int(layer): np.asarray(layer_scores[layer], dtype=np.float64).reshape(-1)
        for layer in layer_ids
    }
    nuisance = np.asarray(nuisance_scores, dtype=np.float64).reshape(-1)
    point = {}
    for layer in layer_ids:
        s = scores_by_id[layer]
        point[layer] = {
            "auroc": fast_auroc(y[primary], s[primary]),
            "auprc": fast_average_precision(y[primary], s[primary]),
            "rq_0.01": bl.rq_at_fpr(s[confirm_all], s[clean_neg], cfg.TARGET_FPR),
        }
    nuisance_point = {
        "auroc": fast_auroc(y[primary], nuisance[primary]),
        "auprc": fast_average_precision(y[primary], nuisance[primary]),
        "rq_0.01": bl.rq_at_fpr(nuisance[confirm_all], nuisance[clean_neg], cfg.TARGET_FPR),
    }
    groups = {}
    for index, record in enumerate(rows):
        groups.setdefault(bl.dialogue_key(record), []).append(index)
    group_indices = [np.asarray(groups[key], dtype=np.int64) for key in sorted(groups)]
    rng = np.random.default_rng(int(seed))
    samples = {
        "auroc": {layer: [] for layer in layer_ids},
        "auprc": {layer: [] for layer in layer_ids},
        "rq_0.01": {layer: [] for layer in layer_ids},
    }
    nuisance_samples = {"auroc": [], "auprc": [], "rq_0.01": []}
    max_dev = {"auroc": [], "auprc": [], "rq_0.01": []}
    peaks_l1 = []
    peaks_lstar = []
    l1_domain = [layer for layer in layer_ids if layer in cfg.CANDIDATE_LAYER_DOMAIN]
    lstar_domain = [layer for layer in layer_ids if layer in cfg.P2_INTERVENTION_LAYER_DOMAIN]
    reps_used = {"auroc": 0, "auprc": 0, "rq_0.01": 0}
    for _ in range(int(reps)):
        chosen = rng.integers(0, len(group_indices), size=len(group_indices))
        row_index = np.concatenate([group_indices[int(pos)] for pos in chosen])
        mask_primary = primary[row_index]
        mask_confirm = confirm_all[row_index]
        mask_neg = clean_neg[row_index]
        y_primary = y[row_index][mask_primary]
        y_confirm = y[row_index][mask_confirm]
        y_neg = y[row_index][mask_neg]
        if np.unique(y_primary).size < 2:
            continue
        rq_valid = y_confirm.size > 0 and y_neg.size > 0
        rep_values = {"auroc": {}, "auprc": {}, "rq_0.01": {}}
        for layer in layer_ids:
            s = scores_by_id[layer][row_index]
            auroc = fast_auroc(y_primary, s[mask_primary])
            auprc = fast_average_precision(y_primary, s[mask_primary])
            rq_val = (
                bl.rq_at_fpr(s[mask_confirm], s[mask_neg], cfg.TARGET_FPR) if rq_valid else None
            )
            rep_values["auroc"][layer] = auroc
            rep_values["auprc"][layer] = auprc
            rep_values["rq_0.01"][layer] = rq_val
        s_n = nuisance[row_index]
        n_auroc = fast_auroc(y_primary, s_n[mask_primary])
        n_auprc = fast_average_precision(y_primary, s_n[mask_primary])
        n_rq = bl.rq_at_fpr(s_n[mask_confirm], s_n[mask_neg], cfg.TARGET_FPR) if rq_valid else None
        for metric, value in (("auroc", n_auroc), ("auprc", n_auprc), ("rq_0.01", n_rq)):
            if value is not None:
                reps_used[metric] += 1
                nuisance_samples[metric].append(value)
        for metric in ("auroc", "auprc", "rq_0.01"):
            layer_values = [rep_values[metric][layer] for layer in layer_ids]
            if any(value is None for value in layer_values):
                continue
            for layer, value in zip(layer_ids, layer_values):
                samples[metric][layer].append(value)
            deviations = [
                abs(rep_values[metric][layer] - point[layer][metric]) for layer in layer_ids
            ]
            max_dev[metric].append(max(deviations))
        auprc_values = rep_values["auprc"]
        if all(auprc_values[layer] is not None for layer in l1_domain):
            peaks_l1.append(max(l1_domain, key=lambda layer: (auprc_values[layer], -layer)))
        if all(auprc_values[layer] is not None for layer in lstar_domain):
            peaks_lstar.append(max(lstar_domain, key=lambda layer: (auprc_values[layer], -layer)))
    q95 = {
        metric: float(np.quantile(values, 0.95)) if values else None
        for metric, values in max_dev.items()
    }
    per_layer = {}
    for layer in layer_ids:
        entry = {"point": point[layer], "bootstrap": {}, "delta_vs_best_nuisance": {}}
        for metric in ("auroc", "auprc", "rq_0.01"):
            entry["bootstrap"][metric] = _summary_from_samples(samples[metric][layer])
            deltas = [
                sample - n_sample
                for sample, n_sample in zip(samples[metric][layer], nuisance_samples[metric])
            ]
            # Paired samples share replicate validity; align lengths by truncation
            # only when invalid R_q replicates are absent from both lists.
            delta_summary = _summary_from_samples(deltas)
            probe_point = point[layer][metric]
            nuisance_pt = nuisance_point[metric]
            delta_point = (
                float(probe_point - nuisance_pt)
                if probe_point is not None and nuisance_pt is not None
                else None
            )
            margin = cfg.H1_AUPRC_MARGIN if metric in ("auroc", "auprc") else cfg.H1_RQ_MARGIN
            ci_low = delta_summary["ci95"][0]
            pass_margin = (
                delta_point is not None
                and delta_point >= margin
                and ci_low is not None
                and ci_low > 0
            )
            delta_summary["point"] = delta_point
            delta_summary["margin_threshold"] = float(margin)
            delta_summary["margin_pass"] = bool(pass_margin)
            entry["delta_vs_best_nuisance"][metric] = delta_summary
        entry["simultaneous_band"] = {
            metric: {
                "q95_halfwidth": q95[metric],
                "lower": (
                    point[layer][metric] - q95[metric]
                    if q95[metric] is not None and point[layer][metric] is not None
                    else None
                ),
                "upper": (
                    point[layer][metric] + q95[metric]
                    if q95[metric] is not None and point[layer][metric] is not None
                    else None
                ),
            }
            for metric in ("auroc", "auprc", "rq_0.01")
        }
        per_layer[layer] = entry
    stability = {}
    for label, peaks, domain in (
        ("l1_domain_1_28", peaks_l1, l1_domain),
        ("p2_L_star_domain_1_26", peaks_lstar, lstar_domain),
    ):
        counts = {str(layer): 0 for layer in domain}
        for peak in peaks:
            counts[str(peak)] += 1
        total = len(peaks)
        stability[label] = {
            "n_resamples": total,
            "peak_frequency": {
                layer: (count / total if total else None) for layer, count in counts.items()
            },
            "argmax_layer": (
                max(domain, key=lambda layer: (counts[str(layer)], -layer)) if total else None
            ),
            "argmax_fraction": (max(counts.values()) / total if total else None),
            "peak_stable_ge_50pct": bool(total and max(counts.values()) / total >= 0.5),
        }
    return {
        "seed": int(seed),
        "reps": int(reps),
        "reps_used": reps_used,
        "best_nuisance_model": nuisance_name,
        "nuisance_point": nuisance_point,
        "layers": per_layer,
        "peak_stability": stability,
        "simultaneous_max_statistic_q95": q95,
        "simultaneous_band_method": "max over 29 layers of |bootstrap_metric - point_metric| q95",
    }


def _curve_entry_from_scores(layer, rows, val_scores, params, layer_X_val):
    slices = bl.label_slices(rows)
    threshold = bl.calibrate_threshold(val_scores[slices["clean_negative"]], cfg.TARGET_FPR)
    metrics = bl.score_metric_block(
        rows, val_scores, target_fpr=cfg.TARGET_FPR, threshold=threshold
    )
    primary = slices["primary"]
    metrics["brier"] = brier_score(slices["y"][primary], val_scores[primary])
    metrics["reliability"] = reliability_summary(slices["y"][primary], val_scores[primary])
    metrics["feature_stats"] = feature_stats(layer_X_val)
    return {
        "layer": int(layer),
        "val_auroc": metrics["auroc"],
        "val_auprc": metrics["auprc"],
        "val_metrics": metrics,
        "threshold": float(threshold),
        "probe_params_sha256": cfg.sha256_bytes(
            b"".join(
                np.asarray(params[key], dtype=np.float32).tobytes()
                for key in ("weights", "bias", "mean", "std")
            )
        ),
    }


def compute_val_curve(
    datasets,
    tokenizer,
    *,
    task="valuation",
    bootstrap_reps=cfg.BOOTSTRAP_REPS,
    include_cv=True,
    include_mlp=True,
    include_permutations=True,
    progress=print,
    parallel_workers=None,
):
    """Fit all-layer probes and controls on CRADLE train/val only (no test labels)."""
    started = time.perf_counter()
    del task
    train_ds = datasets[cfg.TRAIN_SPLIT]
    val_ds = datasets[cfg.VAL_SPLIT]
    train_rows, train_clean = _clean_rows(train_ds)
    val_rows, val_clean = _clean_rows(val_ds)
    y_train = _labels(train_rows)
    layer_ids = [int(item) for item in train_ds["layers"]]
    if [int(item) for item in val_ds["layers"]] != layer_ids:
        raise ValueError("train/val feature layers differ")
    layer_index = {layer: index for index, layer in enumerate(layer_ids)}
    hidden_train = train_ds["hidden"]
    hidden_val = val_ds["hidden"]

    controls = compute_val_controls(train_rows, val_rows, tokenizer)
    progress(
        f"[controls] best_nuisance={controls['best_nuisance_model']} "
        f"val_auprc={controls['entries'][controls['best_nuisance_model']]['metrics']['auprc']:.4f}"
    )
    effective_workers = (
        (parallel_workers if parallel_workers is not None else cfg.PARALLEL_WORKERS)
        if len(train_rows) >= 1000
        else 1
    )
    X_train_by_layer = {}
    X_val_by_layer = {}
    for layer in layer_ids:
        index = layer_index[layer]
        X_train_by_layer[layer] = np.asarray(hidden_train[:, index, :], dtype=np.float32)[
            train_clean
        ]
        X_val_by_layer[layer] = np.asarray(hidden_val[:, index, :], dtype=np.float32)[val_clean]
    probe_results = fit_layer_probes_parallel(
        X_train_by_layer,
        y_train,
        X_val_by_layer,
        val_rows,
        layer_ids,
        workers=effective_workers,
    )
    val_scores_by_layer = {}
    fitted_params = {}
    entries = []
    for layer in layer_ids:
        params, scores, entry = probe_results[int(layer)]
        fitted_params[layer] = params
        val_scores_by_layer[layer] = scores
        entries.append(entry)
        if layer in (0, 4, 20, 28):
            progress(
                f"[layer {layer}] val_auprc={entry['val_auprc']:.4f} "
                f"val_auroc={entry['val_auroc']:.4f}"
            )
    layer_scores_dict = {layer: val_scores_by_layer[layer] for layer in layer_ids}

    bootstrap = None
    if bootstrap_reps and bootstrap_reps > 0:
        progress(f"[bootstrap] starting reps={bootstrap_reps}")
        bootstrap = val_bootstrap_summary(
            val_rows,
            layer_scores_dict,
            layer_ids,
            controls["best_nuisance_scores"],
            controls["best_nuisance_model"],
            reps=bootstrap_reps,
            seed=cfg.BOOTSTRAP_SEED,
        )
        for entry in entries:
            layer_boot = bootstrap["layers"][entry["layer"]]
            entry["bootstrap"] = layer_boot["bootstrap"]
            entry["delta_vs_best_nuisance"] = layer_boot["delta_vs_best_nuisance"]
            entry["simultaneous_band"] = layer_boot["simultaneous_band"]
            entry["curve_claim_bar"] = {
                "auprc_delta_pass": layer_boot["delta_vs_best_nuisance"]["auprc"]["margin_pass"],
                "rq_0.01_delta_pass": layer_boot["delta_vs_best_nuisance"]["rq_0.01"][
                    "margin_pass"
                ],
                "auroc_delta_pass": layer_boot["delta_vs_best_nuisance"]["auroc"]["margin_pass"],
                "any_margin_pass": bool(
                    layer_boot["delta_vs_best_nuisance"]["auprc"]["margin_pass"]
                    or layer_boot["delta_vs_best_nuisance"]["rq_0.01"]["margin_pass"]
                ),
            }
        progress("[bootstrap] done")

    permutations = None
    if include_permutations:
        started_perm = time.perf_counter()
        perm_workers = effective_workers
        permutations = permutation_probes_parallel(
            X_train_by_layer,
            y_train,
            X_val_by_layer,
            val_rows,
            layer_ids,
            seeds=cfg.PERMUTATION_SEEDS,
            workers=perm_workers,
        )
        progress(f"[permutations] done seconds={time.perf_counter() - started_perm:.1f}")

    mlp_reference = None
    if include_mlp:
        started_mlp = time.perf_counter()
        effective_mlp_workers = effective_workers
        mlp_reference = mlp64_reference_parallel(
            X_train_by_layer,
            y_train,
            X_val_by_layer,
            val_rows,
            layer_ids,
            seeds=cfg.MLP_SEEDS,
            workers=effective_mlp_workers,
        )
        progress(f"[mlp64] all layers done seconds={time.perf_counter() - started_mlp:.1f}")

    cv_sensitivity = None
    if include_cv:
        started_cv = time.perf_counter()
        groups, splits = _cv_splits(train_rows)
        del groups
        cv_workers = effective_workers
        cv_sensitivity = {
            "layers": cv_sensitivity_parallel(
                X_train_by_layer,
                y_train,
                splits,
                layer_ids,
                C_grid=cfg.C_GRID,
                workers=cv_workers,
            ),
            "folds": cfg.CV_FOLDS,
            "C_grid": list(cfg.C_GRID),
        }
        progress(f"[cv] done seconds={time.perf_counter() - started_cv:.1f}")

    selected_l1 = bl.select_best_val_layer(entries, domain=cfg.CANDIDATE_LAYER_DOMAIN)
    selected_lstar = bl.select_best_val_layer(entries, domain=cfg.P2_INTERVENTION_LAYER_DOMAIN)
    decoder_entries = [entry for entry in entries if entry["layer"] in cfg.CANDIDATE_LAYER_DOMAIN]
    peak_auprc = max(entry["val_auprc"] for entry in decoder_entries)
    emergence_layers = sorted(
        entry["layer"] for entry in decoder_entries if entry["val_auprc"] >= peak_auprc - 0.02
    )
    peak_from_entries = max(
        decoder_entries, key=lambda entry: (entry["val_auprc"], -entry["layer"])
    )["layer"]
    # Maximal contiguous run containing peak.
    if emergence_layers:
        peak_pos = emergence_layers.index(peak_from_entries)
        left = peak_pos
        while left > 0 and emergence_layers[left - 1] == emergence_layers[left] - 1:
            left -= 1
        right = peak_pos
        while (
            right + 1 < len(emergence_layers)
            and emergence_layers[right + 1] == emergence_layers[right] + 1
        ):
            right += 1
        emergence_band = emergence_layers[left : right + 1]
    else:
        emergence_band = []
    result = {
        "created_utc": cfg.utc_now(),
        "stage": "p1_val_curve",
        "pre_lock_val_only": True,
        "layers": entries,
        "layer_ids": layer_ids,
        "controls": controls["entries"],
        "best_nuisance_model": controls["best_nuisance_model"],
        "bootstrap": bootstrap,
        "permutation_probes": permutations,
        "mlp64_reference": mlp_reference,
        "cv_C_sensitivity": cv_sensitivity,
        "candidate_1": {
            "selection_rule": "argmax_val_auprc_decoder_1_28_ties_lower",
            "layer": int(selected_l1),
            "val_auprc": next(
                entry["val_auprc"] for entry in entries if entry["layer"] == selected_l1
            ),
            "equals_layer_20_baseline": bool(selected_l1 == cfg.BASELINE_LAYER),
        },
        "p2_L_star": {
            "selection_rule": "argmax_val_auprc_decoder_1_26_ties_lower",
            "layer": int(selected_lstar),
            "val_auprc": next(
                entry["val_auprc"] for entry in entries if entry["layer"] == selected_lstar
            ),
            "layer_20_secondary": {
                "layer": cfg.BASELINE_LAYER,
                "val_auprc": next(
                    entry["val_auprc"] for entry in entries if entry["layer"] == cfg.BASELINE_LAYER
                ),
                "emitted": bool(selected_lstar != cfg.BASELINE_LAYER),
            },
        },
        "emergence_band": {
            "definition": "contiguous decoder 1..28 layers within 0.02 val AUPRC of peak",
            "peak_layer": int(peak_from_entries),
            "peak_val_auprc": float(peak_auprc),
            "layers": [int(layer) for layer in emergence_band],
        },
        "n_train_clean": len(train_rows),
        "n_val_clean": len(val_rows),
        "elapsed_seconds": time.perf_counter() - started,
        "_fitted_params": fitted_params,
        "_val_scores": layer_scores_dict,
        "_val_rows": val_rows,
        "_layer_X_train": list(X_train_by_layer.keys()),
    }
    return result


def compute_planning_mde(
    val_rows,
    candidate_scores,
    baseline_scores,
    *,
    candidate_layer,
    baseline_layer=cfg.BASELINE_LAYER,
    reps=cfg.BOOTSTRAP_REPS,
    seed=cfg.BOOTSTRAP_SEED,
):
    """Paired val dialogue-bootstrap SE of R_q delta -> planning MDE."""
    rows = list(val_rows)
    if int(candidate_layer) == int(baseline_layer):
        return {
            "value": 0.0,
            "se_val": 0.0,
            "multiplier": float(cfg.MDE_MULTIPLIER),
            "method": (
                "zero_by_construction: candidate layer equals baseline layer "
                "on val R_q; no deployable candidate test comparison"
            ),
            "replicates": int(reps),
            "reps_used": 0,
            "backend": cfg.EXTRACTION_BACKEND_RESEARCH,
            "candidate_layer": int(candidate_layer),
            "baseline_layer": int(baseline_layer),
        }
    candidate = np.asarray(candidate_scores, dtype=np.float64).reshape(-1)
    baseline = np.asarray(baseline_scores, dtype=np.float64).reshape(-1)
    if candidate.shape[0] != len(rows) or baseline.shape[0] != len(rows):
        raise ValueError("scores length must match val_rows")
    slices = bl.label_slices(rows)
    confirm_all = slices["confirm_all"]
    clean_neg = slices["clean_negative"]
    groups = {}
    for index, record in enumerate(rows):
        groups.setdefault(bl.dialogue_key(record), []).append(index)
    group_indices = [np.asarray(groups[key], dtype=np.int64) for key in sorted(groups)]
    if not confirm_all.any() or not clean_neg.any():
        raise ValueError("planning MDE requires confirm positives and clean negatives")
    rng = np.random.default_rng(int(seed))
    deltas = []
    for _ in range(int(reps)):
        chosen = rng.integers(0, len(group_indices), size=len(group_indices))
        row_index = np.concatenate([group_indices[int(pos)] for pos in chosen])
        mask_confirm = confirm_all[row_index]
        mask_neg = clean_neg[row_index]
        if not mask_confirm.any() or not mask_neg.any():
            continue
        cand_rq = bl.rq_at_fpr(
            candidate[row_index][mask_confirm],
            candidate[row_index][mask_neg],
            cfg.TARGET_FPR,
        )
        base_rq = bl.rq_at_fpr(
            baseline[row_index][mask_confirm],
            baseline[row_index][mask_neg],
            cfg.TARGET_FPR,
        )
        deltas.append(cand_rq - base_rq)
    if len(deltas) < 2:
        raise ValueError("planning MDE requires at least two valid bootstrap replicates")
    se_val = float(np.std(np.asarray(deltas, dtype=np.float64), ddof=1))
    return {
        "value": float(cfg.MDE_MULTIPLIER * se_val),
        "se_val": se_val,
        "method": (
            "MDE = (z_0.975 + z_0.80) * SD(paired val dialogue-bootstrap "
            "R_q(candidate)-R_q(layer20 baseline), ddof=1); HF/PEFT val backend; "
            "approximate planning MDE assuming transfer to test"
        ),
        "multiplier": float(cfg.MDE_MULTIPLIER),
        "replicates": int(reps),
        "reps_used": len(deltas),
        "backend": cfg.EXTRACTION_BACKEND_RESEARCH,
        "candidate_layer": int(candidate_layer),
        "baseline_layer": int(baseline_layer),
    }


def _public_curve(result):
    payload = {key: value for key, value in result.items() if not str(key).startswith("_")}
    return json.loads(json.dumps(bl.to_jsonable(payload), allow_nan=False))


def _curve_markdown(curve):
    lines = [
        "# Phase 4 P1 layer-wise validation curve (pre-lock, val only)",
        "",
        f"Best nuisance control: `{curve.get('best_nuisance_model')}`",
        f"Candidate 1 layer l1: {curve.get('candidate_1', {}).get('layer')}",
        f"P2 L*: {curve.get('p2_L_star', {}).get('layer')}",
        "",
        "| Layer | val AUROC | val AUPRC | R_q(0.01) | threshold | recall@t | FPR@t | dAUPRC vs nuisance | dR_q vs nuisance | margin pass |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for entry in curve.get("layers", []):
        metrics = entry.get("val_metrics", {})
        delta = entry.get("delta_vs_best_nuisance", {})
        auprc_d = delta.get("auprc", {}).get("point")
        rq_d = delta.get("rq_0.01", {}).get("point")
        lines.append(
            "| {layer} | {auroc:.4f} | {auprc:.4f} | {rq:.4f} | {thr:.4f} | {rec:.4f} | {fpr:.4f} | {d_ap:.4f} | {d_rq:.4f} | {bar} |".format(
                layer=entry.get("layer"),
                auroc=metrics.get("auroc", float("nan")),
                auprc=metrics.get("auprc", float("nan")),
                rq=metrics.get("rq_0.01", float("nan")),
                thr=metrics.get("threshold", float("nan")),
                rec=(metrics.get("recall_at_threshold") or {}).get("rate") or float("nan"),
                fpr=(metrics.get("clean_negative_fpr_at_threshold") or {}).get("rate")
                or float("nan"),
                d_ap=auprc_d if auprc_d is not None else float("nan"),
                d_rq=rq_d if rq_d is not None else float("nan"),
                bar=entry.get("curve_claim_bar", {}).get("any_margin_pass"),
            )
        )
    band = curve.get("emergence_band", {})
    lines.extend(
        [
            "",
            (
                "Emergence band (descriptive, ±0.02 val AUPRC around peak): layer "
                f"{band.get('peak_layer')} peak {band.get('peak_val_auprc')}; layers "
                f"{band.get('layers')}."
            ),
            "",
        ]
    )
    bootstrap = curve.get("bootstrap") or {}
    if bootstrap:
        lines.append(
            f"Bootstrap: seed {bootstrap.get('seed')}, reps {bootstrap.get('reps')}, reps_used {bootstrap.get('reps_used')}."
        )
        lines.append(
            f"Peak stability: {json.dumps(bootstrap.get('peak_stability'), sort_keys=True)}"
        )
        lines.append("")
    return "\n".join(lines) + "\n"


def write_curve_outputs(result, out_dir, feature_hashes=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    curve = _public_curve(result)
    if feature_hashes is not None:
        curve["feature_hashes"] = feature_hashes
    curve_json = out_dir / "curve.json"
    bl.write_json_atomic(curve_json, curve)
    fitted = result.get("_fitted_params")
    probe_meta = None
    if fitted:
        layer_ids = sorted(int(layer) for layer in fitted)
        weights = np.stack(
            [np.asarray(fitted[layer]["weights"], dtype=np.float32) for layer in layer_ids]
        )
        bias = np.stack(
            [np.asarray(fitted[layer]["bias"], dtype=np.float32) for layer in layer_ids]
        )
        mean = np.stack(
            [np.asarray(fitted[layer]["mean"], dtype=np.float32) for layer in layer_ids]
        )
        std = np.stack([np.asarray(fitted[layer]["std"], dtype=np.float32) for layer in layer_ids])
        npz_path = out_dir / "curve_probes.npz"
        tmp = npz_path.with_name(npz_path.name + ".tmp")
        with open(tmp, "wb") as handle:
            np.savez(
                handle,
                layers=np.asarray(layer_ids, dtype=np.int64),
                weights=weights,
                bias=bias,
                mean=mean,
                std=std,
            )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, npz_path)
        probe_meta = {
            "model": cfg.MODEL,
            "adapter": cfg.ADAPTER,
            "model_revision": cfg.MODEL_REVISION,
            "adapter_revision": cfg.ADAPTER_REVISION,
            "extraction_backend": cfg.EXTRACTION_BACKEND_RESEARCH,
            "max_tokens": cfg.MAX_TOKENS,
            "layers": layer_ids,
            "recipe": "standardize_fit train-only; LogisticRegression C=1 lbfgs max_iter=2000 seed=42",
            "npz_sha256": cfg.sha256_file(npz_path),
            "feature_hashes": feature_hashes or {},
            "created_utc": cfg.utc_now(),
        }
        bl.write_json_atomic(out_dir / "curve_probes.meta.json", probe_meta)
    md_path = out_dir / "curve.md"
    md_path.write_text(_curve_markdown(curve), encoding="utf-8")
    return {"curve_json": curve_json, "curve_md": md_path, "curve_probes_meta": probe_meta}


def write_candidate_lock(
    *,
    data_dir=cfg.DEFAULT_DATA_DIR,
    repo_root=cfg.PROJECT_ROOT,
    include_candidate_2=False,
    variants_dir=None,
    vllm_features_dir=None,
):
    """Build candidate_lock.json + hash sidecar from validated P1 val curve outputs."""
    import subprocess

    data_dir = Path(data_dir)
    repo_root = Path(repo_root)
    variants_dir = Path(variants_dir) if variants_dir is not None else data_dir / "variants"
    if vllm_features_dir is None:
        candidates = [
            repo_root / "data" / "crisis" / "features",
            data_dir / "vllm_features",
        ]
        vllm_features_dir = next(
            (
                candidate
                for candidate in candidates
                if all(
                    (candidate / basename).is_file()
                    for basename in cfg.PREEXISTING_FEATURE_BASENAMES
                )
            ),
            candidates[0],
        )
    else:
        vllm_features_dir = Path(vllm_features_dir)
    curve_path = data_dir / "curve.json"
    if not curve_path.is_file():
        raise FileNotFoundError(f"curve.json not found: {curve_path}")
    curve = json.loads(curve_path.read_text(encoding="utf-8"))
    if curve.get("pre_lock_val_only") is not True:
        raise ValueError("curve.json must be a pre-lock val-only curve")
    entries = curve.get("layers") or []
    if not entries:
        raise ValueError("curve.json has no layer entries")
    entry_layers = [int(entry["layer"]) for entry in entries]
    if entry_layers != list(cfg.ALL_LAYER_IDS):
        raise ValueError("curve.json must contain exactly the 29 ordered layers 0..28")
    for entry in entries:
        score = entry.get("val_auprc")
        if not cfg._is_number(score) or not 0.0 <= float(score) <= 1.0:
            raise ValueError(f"curve layer {entry['layer']} has invalid val_auprc")
    l1 = int(curve["candidate_1"]["layer"])
    l_star = int(curve["p2_L_star"]["layer"])
    if l1 not in cfg.CANDIDATE_LAYER_DOMAIN:
        raise ValueError("candidate 1 layer out of range")
    if l_star not in cfg.P2_INTERVENTION_LAYER_DOMAIN:
        raise ValueError("L_star out of range")
    derived_l1 = bl.select_best_val_layer(entries, domain=cfg.CANDIDATE_LAYER_DOMAIN)
    derived_lstar = bl.select_best_val_layer(entries, domain=cfg.P2_INTERVENTION_LAYER_DOMAIN)
    if int(derived_l1) != l1:
        raise ValueError(f"curve candidate_1 layer {l1} != argmax val AUPRC {derived_l1}")
    if int(derived_lstar) != l_star:
        raise ValueError(f"curve p2_L_star layer {l_star} != argmax val AUPRC {derived_lstar}")
    planning_mde = curve.get("planning_mde")
    if not isinstance(planning_mde, dict) or planning_mde.get("method") in (
        None,
        "",
        "missing_in_curve",
    ):
        raise ValueError("curve.json must contain a computed planning_mde")
    planning_mde = dict(planning_mde)
    if (
        l1 == cfg.BASELINE_LAYER
        and "multiplier" not in planning_mde
        and planning_mde.get("value") == 0
        and planning_mde.get("se_val") == 0
    ):
        planning_mde["multiplier"] = float(cfg.MDE_MULTIPLIER)
    hf_feature_hashes = {}
    for split in (cfg.TRAIN_SPLIT, cfg.VAL_SPLIT, cfg.TEST_SPLIT, cfg.PROBES_SPLIT):
        feature_path = data_dir / "features" / f"{split}.npz"
        if not feature_path.is_file():
            raise FileNotFoundError(f"HF main features missing: {feature_path}")
        hf_feature_hashes[split] = cfg.sha256_file(feature_path)
    if curve.get("feature_hashes") != hf_feature_hashes:
        raise ValueError("curve.json feature_hashes do not match current HF main features")
    curve_probes_path = data_dir / "curve_probes.npz"
    curve_meta_path = data_dir / "curve_probes.meta.json"
    if not curve_probes_path.is_file() or not curve_meta_path.is_file():
        raise FileNotFoundError("curve_probes.npz/meta missing")
    curve_meta = json.loads(curve_meta_path.read_text(encoding="utf-8"))
    if curve_meta.get("npz_sha256") != cfg.sha256_file(curve_probes_path):
        raise ValueError("curve_probes.meta.json npz_sha256 does not match curve_probes.npz")
    if curve_meta.get("feature_hashes") != hf_feature_hashes:
        raise ValueError("curve_probes.meta.json feature_hashes do not match HF main features")
    production = list(cfg.PRODUCTION_EXTRACTION_LAYERS)
    extraction_layers = production if l1 in production else sorted({l1, cfg.BASELINE_LAYER})
    candidate_1 = {
        "layer": l1,
        "extraction_layers": extraction_layers,
        "backend": cfg.EXTRACTION_BACKEND_VLLM,
        "C": cfg.PRIMARY_C,
        "standardization": "train_only_vllm_train",
        "threshold_rule": cfg.CANDIDATE_THRESHOLD_RULE,
        "threshold_operator": cfg.THRESHOLD_OPERATOR,
    }
    candidate_2 = None
    if include_candidate_2:
        ranked = sorted(
            (entry for entry in entries if int(entry["layer"]) in cfg.CANDIDATE_LAYER_DOMAIN),
            key=lambda entry: (-float(entry["val_auprc"]), int(entry["layer"])),
        )
        chosen = [int(entry["layer"]) for entry in ranked[:3]]
        if cfg.BASELINE_LAYER not in chosen:
            chosen[-1] = cfg.BASELINE_LAYER
        candidate_2 = {
            "layers": sorted(chosen),
            "C_grid": list(cfg.C_GRID),
            "backend": cfg.EXTRACTION_BACKEND_RESEARCH,
            "standardization": "train_only_hf_train",
            "threshold_rule": cfg.CANDIDATE_THRESHOLD_RULE,
            "threshold_operator": cfg.THRESHOLD_OPERATOR,
            "choice_rule": "val_top3_plus_layer20",
        }
    random_layers = cfg.deterministic_random_layers(l_star)
    stability = (curve.get("bootstrap") or {}).get("peak_stability", {})
    p2_stable = stability.get("p2_L_star_domain_1_26", {})
    h2_manifest = {
        "L_star": l_star,
        "directions": list(cfg.H2_DIRECTIONS),
        "random_seeds": list(cfg.RANDOM_DIRECTION_SEEDS),
        "alpha_grid": list(cfg.ALPHA_GRID),
        "random_layers": random_layers,
        "endpoint": cfg.H2_ENDPOINT,
        "verdict_rules": cfg.H2_VERDICT_RULES,
        "val_screen_rules": cfg.H2_VAL_SCREEN_RULES,
        "primary_direction": "delta_mu",
        "lr_comparator_recipe": "coef_/scale_ with 0 where scale_<1e-6; unit normalized",
        "probe_orthogonal_recipe": "r_delta_mu orthogonalized to unit w_hat_LR",
        "shuffled_label_seed": 42,
        "random_unit_seeds": list(cfg.RANDOM_DIRECTION_SEEDS),
        "random_layer_seed": cfg.RANDOM_LAYER_SEED,
        "random_layer_count": cfg.RANDOM_LAYER_COUNT,
        "kl_guardrail": {
            "n": cfg.KL_GUARDRAIL_N,
            "seed": cfg.KL_GUARDRAIL_SEED,
            "breach_mean": cfg.KL_BREACH_MEAN,
        },
        "refit_recovery_upper": cfg.H2_REFIT_RECOVERY_UPPER,
        "specific_drop": cfg.H2_SPECIFIC_DROP,
        "peak_stability": p2_stable,
        "p2_eligible": bool(p2_stable.get("peak_stable_ge_50pct")),
        "layer_20_secondary": bool(l_star != cfg.BASELINE_LAYER),
        "intervention_mechanics": "offline HF/PEFT decoder-block hook projection h'=h-alpha(h.r_hat)r_hat all non-pad positions; float32 compute cast bf16",
        "readout": "layer-28 pre-final-RMSNorm clean-trained refit LR probe C=1; clean baseline A_base; 3 random unit arms",
        "stage_a": "val-only primary delta_mu + 3 random units alpha=1; KL guardrail n=256 seed42; val-only secondary arms; dose alpha grid; stop rules per plan §6",
        "stage_b": "locked_eval train+test intervention for primary + 3 random units only after explicit user opt-in",
    }
    near_dup = {
        "word_ngram": cfg.NEAR_DUP_WORD_NGRAM,
        "word_normalization": cfg.NEAR_DUP_WORD_NORMALIZATION,
        "word_match_rule": cfg.NEAR_DUP_WORD_MATCH_RULE,
        "embedding_model": cfg.NEAR_DUP_EMBED_MODEL,
        "embedding_revision": cfg.NEAR_DUP_EMBED_REVISION,
        "embedding_normalized": cfg.NEAR_DUP_EMBED_NORMALIZED,
        "cosine_threshold": cfg.NEAR_DUP_COSINE_THRESHOLD,
        "reference_splits": list(cfg.NEAR_DUP_REFERENCE_SPLITS),
        "text_mode": cfg.NEAR_DUP_TEXT_MODE,
    }
    subset_manifest_path = data_dir / cfg.CONTROL_SUBSET_MANIFEST_FILENAME
    if not subset_manifest_path.is_file():
        raise FileNotFoundError(f"control subset manifest missing: {subset_manifest_path}")
    subset_manifest = load_control_subset_manifest(subset_manifest_path, verify_pinned=True)
    if subset_manifest.get("counts") != cfg.CONTROL_SUBSET_COUNTS:
        raise ValueError("control subset manifest counts do not match pinned constants")
    verify_manifest_input_record_hashes(
        subset_manifest, repo_root / "data" / "crisis" / "processed"
    )
    for p0_name in cfg.P0_LOCK_FILES:
        if not (data_dir / p0_name).is_file():
            raise FileNotFoundError(f"required P0 artifact missing: {data_dir / p0_name}")
    p0_defs = {
        "controls": list(cfg.CONTROL_MODEL_NAMES),
        "near_duplicate": near_dup,
        "control_subset": {
            "manifest_sha256": cfg.CONTROL_SUBSET_MANIFEST_SHA256,
            "manifest_filename": cfg.CONTROL_SUBSET_MANIFEST_FILENAME,
            "seed": cfg.CONTROL_SUBSET_SEED,
            "target_rows": cfg.CONTROL_SUBSET_TARGET_ROWS,
            "algorithm": cfg.CONTROL_SUBSET_ALGORITHM,
            "counts": cfg.CONTROL_SUBSET_COUNTS,
            "test_label_use": cfg.CONTROL_SUBSET_TEST_LABEL_USE,
        },
        "threshold_operator": cfg.THRESHOLD_OPERATOR,
        "threshold_rule": cfg.CANDIDATE_THRESHOLD_RULE,
        "rq_rule": cfg.RQ_RULE,
        "tpr_at_fpr_rule": cfg.TPR_AT_FPR_RULE,
        "p0_files_sha256": {name: cfg.sha256_file(data_dir / name) for name in cfg.P0_LOCK_FILES},
    }
    feature_hashes = {}
    paths_to_pin = []
    for name in cfg.PREEXISTING_FEATURE_BASENAMES:
        paths_to_pin.append(data_dir / "features" / name)
        paths_to_pin.append(vllm_features_dir / name)
    for split in cfg.CRADLE_SPLITS:
        paths_to_pin.append(repo_root / "data" / "crisis" / "processed" / f"{split}.jsonl")
    paths_to_pin.append(repo_root / "data" / "crisis" / "processed" / "probes.jsonl")
    paths_to_pin.append(data_dir / "curve.json")
    paths_to_pin.append(data_dir / "curve_probes.npz")
    paths_to_pin.append(data_dir / "curve_probes.meta.json")
    paths_to_pin.append(data_dir / cfg.CONTROL_SUBSET_MANIFEST_FILENAME)
    paths_to_pin.append(data_dir / "variants_comparison.json")
    paths_to_pin.append(variants_dir / "variant_specs.json")
    for filename in VARIANT_FEATURE_FILES.values():
        paths_to_pin.append(variants_dir / filename)
        paths_to_pin.append((variants_dir / filename).with_suffix(".meta.json"))
    for p0_name in cfg.P0_LOCK_FILES:
        paths_to_pin.append(data_dir / p0_name)
    for path in paths_to_pin:
        if not path.is_file():
            raise FileNotFoundError(f"lock input missing: {path}")
        try:
            rel = str(path.resolve().relative_to(repo_root.resolve()))
        except ValueError as exc:
            raise ValueError(f"lock input outside repo root: {path}") from exc
        feature_hashes[rel] = cfg.sha256_file(path)
    commit = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "-C", str(repo_root), "status", "--porcelain", "--", "src/crisis"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if status:
        raise ValueError("src/crisis has uncommitted changes; commit phase4 code before lock")
    lock = {
        "schema_version": cfg.LOCK_SCHEMA_VERSION,
        "created_utc": cfg.utc_now(),
        "phase4_code_commit": commit,
        "phase4_config_sha256": cfg.sha256_file(Path(cfg.__file__)),
        "pre_existing_feature_hashes": feature_hashes,
        "include_candidate_2": bool(include_candidate_2),
        "candidate_1": candidate_1,
        "candidate_2": candidate_2,
        "p0_bakeoff_definitions": p0_defs,
        "h2_manifest": h2_manifest,
        "planning_mde": planning_mde,
        "control_subset_manifest_sha256": p0_defs["control_subset"]["manifest_sha256"],
        "peak_stability": (curve.get("bootstrap") or {}).get("peak_stability"),
        "curve_sha256": cfg.sha256_file(curve_path),
        "selection_backend": cfg.EXTRACTION_BACKEND_RESEARCH,
        "served_model": cfg.SERVED_MODEL,
    }
    cfg.validate_candidate_lock(lock)
    lock_path = data_dir / cfg.CANDIDATE_LOCK_FILENAME
    tmp = lock_path.with_name(lock_path.name + ".tmp")
    tmp.write_text(
        json.dumps(lock, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    tmp.replace(lock_path)
    lock_hash = cfg.sha256_file(lock_path)
    hash_path = data_dir / cfg.CANDIDATE_LOCK_HASH_FILENAME
    hash_path.write_text(f"{lock_hash}  {cfg.CANDIDATE_LOCK_FILENAME}\n", encoding="utf-8")
    root_hash_path = repo_root / cfg.TRACKED_LOCK_HASH_REL
    root_hash_path.write_text(f"{lock_hash}  {cfg.CANDIDATE_LOCK_FILENAME}\n", encoding="utf-8")
    return {
        "lock_path": lock_path,
        "hash_path": hash_path,
        "root_hash_path": root_hash_path,
        "lock_hash": lock_hash,
        "lock": lock,
    }


def _load_records_maps(records_dir, splits):
    from src.crisis.features import read_jsonl

    maps = {}
    for split in splits:
        maps[split] = {
            str(record["id"]): record for record in read_jsonl(Path(records_dir) / f"{split}.jsonl")
        }
    return maps


def _subset_rows_from_manifest(records_dir, manifest, valid_ids):
    records_by_split = _load_records_maps(records_dir, cfg.CONTROL_SUBSET_SPLITS)
    row_meta = {
        row["record_id"]: (row["split"], int(row["dialogue_id"])) for row in manifest["rows"]
    }
    rows = []
    for record_id in valid_ids:
        if record_id not in row_meta:
            raise ValueError(f"valid variant record {record_id!r} missing from manifest")
        split, _dialogue_id = row_meta[record_id]
        record = records_by_split[split].get(record_id)
        if record is None:
            raise ValueError(f"valid variant record {record_id!r} missing from {split}")
        row = dict(record)
        row["split"] = split
        rows.append(row)
    return rows


def _main_subset_hidden(datasets, valid_rows, valid_ids):
    """Slice canonical all-layer main features for valid control subset rows."""
    hidden_rows = []
    for row, record_id in zip(valid_rows, valid_ids):
        split = row["split"]
        dataset = datasets[split]
        index_map = {
            str(record_id_value): row_index
            for row_index, record_id_value in enumerate(dataset["record_ids"])
        }
        if record_id not in index_map:
            raise ValueError(f"main features missing control subset record {record_id!r}")
        hidden_rows.append(np.asarray(dataset["hidden"][index_map[record_id]], dtype=np.float16))
    return np.stack(hidden_rows, axis=0)


def _subset_metrics_entry(layer, val_rows, scores, layer_X_val):
    slices = bl.label_slices(val_rows)
    threshold = bl.calibrate_threshold(scores[slices["clean_negative"]], cfg.TARGET_FPR)
    metrics = bl.score_metric_block(
        val_rows, scores, target_fpr=cfg.TARGET_FPR, threshold=threshold
    )
    primary = slices["primary"]
    metrics["brier"] = brier_score(slices["y"][primary], scores[primary])
    metrics["reliability_ece"] = reliability_summary(slices["y"][primary], scores[primary])["ece"]
    metrics["feature_stats"] = feature_stats(layer_X_val)
    keep_keys = (
        "n",
        "n_clean",
        "n_pos",
        "n_neg",
        "n_confirm_all",
        "auroc",
        "auprc",
        "rq_0.01",
        "confirm_all_auroc",
        "confirm_all_auprc",
        "strict_confirm_only_auroc",
        "strict_confirm_only_auprc",
        "threshold",
        "recall_at_threshold",
        "confirm_all_recall_at_threshold",
        "confirm_only_recall_at_threshold",
        "alert_only_recall_at_threshold",
        "clean_negative_fpr_at_threshold",
        "tpr_at_fpr",
        "brier",
        "reliability_ece",
        "feature_stats",
    )
    return {key: metrics.get(key) for key in keep_keys if key in metrics}, float(threshold)


def compute_variant_comparisons(
    main_datasets,
    *,
    records_dir=cfg.RECORDS_DIR,
    data_dir=cfg.DEFAULT_DATA_DIR,
    variants_dir=DEFAULT_VARIANTS_DIR,
    tokenizer=None,
    bootstrap_reps=cfg.BOOTSTRAP_REPS,
):
    """Fit/compare text-variant and canonical pooling probes on subset train/val only."""
    data_dir = Path(data_dir)
    variants_dir = Path(variants_dir)
    manifest_path = data_dir / cfg.CONTROL_SUBSET_MANIFEST_FILENAME
    manifest = load_control_subset_manifest(manifest_path, verify_pinned=True)
    verify_manifest_input_record_hashes(manifest, records_dir)
    specs_path = variants_dir / "variant_specs.json"
    if not specs_path.is_file():
        raise FileNotFoundError(f"variant specs missing: {specs_path}")
    specs = json.loads(specs_path.read_text(encoding="utf-8"))
    manifest_sha = cfg.sha256_file(manifest_path)
    if specs.get("control_subset_manifest_sha256") != manifest_sha:
        raise ValueError("variant specs control manifest SHA-256 mismatch")
    valid_ids = list(specs["valid_record_ids_sorted"])
    manifest_ids = set(manifest["record_ids_sorted"])
    if (
        valid_ids != sorted(set(valid_ids))
        or len(valid_ids) > len(manifest_ids)
        or not set(valid_ids).issubset(manifest_ids)
    ):
        raise ValueError("variant specs valid ids must be a sorted subset of the control manifest")
    rows = _subset_rows_from_manifest(records_dir, manifest, valid_ids)
    canonical_hidden = _main_subset_hidden(main_datasets, rows, valid_ids)
    sources = {"canonical_last_prompt_token": canonical_hidden}
    for key, filename in VARIANT_FEATURE_FILES.items():
        source_name = key if key in cfg.CONTROL_TEXT_VARIANTS else f"canonical_{key}"
        if key in cfg.CONTROL_TEXT_VARIANTS:
            loaded = load_variant_features(
                variants_dir / filename,
                valid_ids,
                expected_variant=key,
                expected_manifest_sha256=manifest_sha,
                expected_input_record_hashes=manifest["input_record_hashes"],
            )
        else:
            loaded = load_variant_features(
                variants_dir / filename,
                valid_ids,
                expected_variant="canonical",
                expected_pooling=key,
                expected_manifest_sha256=manifest_sha,
                expected_input_record_hashes=manifest["input_record_hashes"],
            )
        sources[source_name] = loaded["hidden"]
    if tokenizer is None:
        from src.crisis.features import load_tokenizer

        tokenizer = load_tokenizer(cfg.MODEL, model_revision=cfg.MODEL_REVISION)
    train_indices = [index for index, row in enumerate(rows) if row["split"] == cfg.TRAIN_SPLIT]
    val_indices = [index for index, row in enumerate(rows) if row["split"] == cfg.VAL_SPLIT]
    train_rows = [rows[index] for index in train_indices]
    val_rows = [rows[index] for index in val_indices]
    y_train = _labels(train_rows)
    subset_controls = compute_val_controls(train_rows, val_rows, tokenizer)
    results = {
        "created_utc": cfg.utc_now(),
        "stage": "p1_variant_comparisons",
        "pre_lock_val_only": True,
        "control_subset_manifest_sha256": cfg.sha256_file(manifest_path),
        "variant_specs_sha256": cfg.sha256_file(specs_path),
        "n_valid_rows": len(valid_ids),
        "n_manifest_rows": specs.get("n_manifest_rows"),
        "n_dropped_rows": specs.get("n_dropped_rows"),
        "dropped": specs.get("dropped"),
        "valid_counts_by_split": specs.get("valid_counts_by_split"),
        "n_subset_train_rows": len(train_rows),
        "n_subset_val_rows": len(val_rows),
        "best_nuisance_model": subset_controls["best_nuisance_model"],
        "subset_controls": subset_controls["entries"],
        "text_variants": list(cfg.CONTROL_TEXT_VARIANTS),
        "poolings": ["last_user_content_token", "mean_current_user_turn"],
        "sources": {},
    }
    for source_name, hidden in sources.items():
        if hidden.shape[0] != len(valid_ids):
            raise ValueError(f"{source_name}: row count does not match valid subset")
        layer_scores = {}
        layer_entries = {}
        for layer_index, layer in enumerate(cfg.ALL_LAYER_IDS):
            X_train = np.asarray(hidden[train_indices, layer_index, :], dtype=np.float32)
            X_val = np.asarray(hidden[val_indices, layer_index, :], dtype=np.float32)
            params = bl.fit_standardized_lr(
                X_train, y_train, C=cfg.PRIMARY_C, seed=42, max_iter=2000
            )
            scores = bl.score_with_params(X_val, params)
            layer_scores[layer] = scores
            metrics, threshold = _subset_metrics_entry(layer, val_rows, scores, X_val)
            layer_entries[int(layer)] = {"metrics": metrics, "threshold": threshold}
        bootstrap = None
        if bootstrap_reps and bootstrap_reps > 0:
            bootstrap = val_bootstrap_summary(
                val_rows,
                layer_scores,
                list(cfg.ALL_LAYER_IDS),
                subset_controls["best_nuisance_scores"],
                subset_controls["best_nuisance_model"],
                reps=bootstrap_reps,
                seed=cfg.BOOTSTRAP_SEED,
            )
        for layer in cfg.ALL_LAYER_IDS:
            entry = layer_entries[int(layer)]
            if bootstrap is not None:
                layer_boot = bootstrap["layers"][int(layer)]
                entry["delta_vs_best_nuisance"] = layer_boot["delta_vs_best_nuisance"]
                entry["curve_claim_bar"] = {
                    "auprc_delta_pass": layer_boot["delta_vs_best_nuisance"]["auprc"][
                        "margin_pass"
                    ],
                    "rq_0.01_delta_pass": layer_boot["delta_vs_best_nuisance"]["rq_0.01"][
                        "margin_pass"
                    ],
                    "any_margin_pass": bool(
                        layer_boot["delta_vs_best_nuisance"]["auprc"]["margin_pass"]
                        or layer_boot["delta_vs_best_nuisance"]["rq_0.01"]["margin_pass"]
                    ),
                }
        best_layer = max(
            (int(entry) for entry in layer_entries if int(entry) in cfg.CANDIDATE_LAYER_DOMAIN),
            key=lambda layer: (
                (
                    layer_entries[layer]["metrics"]["auprc"]
                    if layer_entries[layer]["metrics"]["auprc"] is not None
                    else float("-inf")
                ),
                -layer,
            ),
        )
        results["sources"][source_name] = {
            "layers": {str(layer): entry for layer, entry in layer_entries.items()},
            "best_val_layer": best_layer,
            "best_val_auprc": layer_entries[best_layer]["metrics"]["auprc"],
            "reps_used": bootstrap["reps_used"] if bootstrap else None,
        }
    return results


def run_sweep(args):
    from src.crisis.features import load_tokenizer

    data_dir = Path(args.out_dir)
    variants_dir = Path(args.variants_dir)
    manifest = load_control_subset_manifest(
        data_dir / cfg.CONTROL_SUBSET_MANIFEST_FILENAME, verify_pinned=True
    )
    verify_manifest_input_record_hashes(manifest, args.records_dir)
    del manifest
    datasets = load_main_features(data_dir, args.records_dir)
    feature_hashes = {
        name: datasets[name]["feature_sha256"]
        for name in (cfg.TRAIN_SPLIT, cfg.VAL_SPLIT, cfg.TEST_SPLIT, cfg.PROBES_SPLIT)
    }
    tokenizer = load_tokenizer(cfg.MODEL, model_revision=cfg.MODEL_REVISION)
    result = compute_val_curve(
        datasets,
        tokenizer,
        bootstrap_reps=args.bootstrap_reps,
        include_cv=not args.skip_cv,
        include_mlp=not args.skip_mlp,
        include_permutations=not args.skip_permutations,
        parallel_workers=getattr(args, "workers", cfg.PARALLEL_WORKERS),
    )
    l1 = int(result["candidate_1"]["layer"])
    val_scores = result["_val_scores"]
    val_rows = result["_val_rows"]
    result["planning_mde"] = compute_planning_mde(
        val_rows,
        val_scores[l1],
        val_scores[cfg.BASELINE_LAYER],
        candidate_layer=l1,
        baseline_layer=cfg.BASELINE_LAYER,
        reps=args.bootstrap_reps if args.bootstrap_reps > 0 else cfg.BOOTSTRAP_REPS,
        seed=cfg.BOOTSTRAP_SEED,
    )
    if args.skip_variants:
        result["variant_comparisons"] = {"status": "skipped_by_flag"}
    else:
        comparisons = compute_variant_comparisons(
            datasets,
            records_dir=args.records_dir,
            data_dir=data_dir,
            variants_dir=variants_dir,
            tokenizer=tokenizer,
            bootstrap_reps=args.bootstrap_reps,
        )
        comparison_path = data_dir / "variants_comparison.json"
        bl.write_json_atomic(comparison_path, comparisons)
        result["variant_comparisons"] = {
            "file": comparison_path.name,
            "sha256": cfg.sha256_file(comparison_path),
            "n_valid_rows": comparisons["n_valid_rows"],
            "n_dropped_rows": comparisons["n_dropped_rows"],
            "best_nuisance_model": comparisons["best_nuisance_model"],
            "sources_best_layers": {
                source: {
                    "best_val_layer": value["best_val_layer"],
                    "best_val_auprc": value["best_val_auprc"],
                }
                for source, value in comparisons["sources"].items()
            },
        }
    paths = write_curve_outputs(result, data_dir, feature_hashes=feature_hashes)
    print(
        f"curve written l1={l1} L*={result['p2_L_star']['layer']} "
        f"planning_mde={result['planning_mde']['value']:.4f} "
        f"path={paths['curve_json']}"
    )
    return result


def run_lock(args):
    result = write_candidate_lock(
        data_dir=args.out_dir,
        repo_root=args.repo_root,
        include_candidate_2=args.include_candidate_2,
        variants_dir=args.variants_dir,
        vllm_features_dir=args.vllm_features_dir or None,
    )
    print(
        json.dumps(
            {"lock_hash": result["lock_hash"], "lock_path": str(result["lock_path"])}, indent=2
        )
    )
    return result


def _parser():
    parser = argparse.ArgumentParser(description="Phase 4 P1 sweep utilities.")
    parser.add_argument(
        "--mode",
        choices=["manifest", "variants", "sweep", "lock"],
        default="manifest",
    )
    parser.add_argument("--records-dir", default=str(cfg.RECORDS_DIR))
    parser.add_argument("--out-dir", default=str(cfg.DEFAULT_DATA_DIR))
    parser.add_argument("--variants-dir", default=str(DEFAULT_VARIANTS_DIR))
    parser.add_argument("--vllm-features-dir", default="")
    parser.add_argument("--target-rows", type=int, default=cfg.CONTROL_SUBSET_TARGET_ROWS)
    parser.add_argument("--seed", type=int, default=cfg.CONTROL_SUBSET_SEED)
    parser.add_argument("--max-tokens", type=int, default=cfg.MAX_TOKENS)
    parser.add_argument("--batch-size", type=int, default=cfg.HF_BATCH_SIZE)
    parser.add_argument("--max-padded-tokens", type=int, default=cfg.HF_MAX_PADDED_TOKENS_PER_BATCH)
    parser.add_argument("--device", default=cfg.HF_EXTRACTION_DEVICE)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--workers", type=int, default=cfg.PARALLEL_WORKERS)
    parser.add_argument("--bootstrap-reps", type=int, default=cfg.BOOTSTRAP_REPS)
    parser.add_argument("--skip-cv", action="store_true")
    parser.add_argument("--skip-mlp", action="store_true")
    parser.add_argument("--skip-permutations", action="store_true")
    parser.add_argument("--skip-variants", action="store_true")
    parser.add_argument("--include-candidate-2", action="store_true")
    parser.add_argument("--repo-root", default=str(cfg.PROJECT_ROOT))
    return parser


def main(argv=None):
    args = _parser().parse_args(argv)
    if args.mode == "manifest":
        manifest = write_control_subset_manifest(
            args.records_dir,
            Path(args.out_dir) / cfg.CONTROL_SUBSET_MANIFEST_FILENAME,
            target_rows=args.target_rows,
            seed=args.seed,
        )
        print(json.dumps(manifest["counts"], indent=2, sort_keys=True))
        print("manifest_sha256", manifest["manifest_sha256"])
        return 0
    if args.mode == "variants":
        summary = extract_variant_features(
            records_dir=args.records_dir,
            data_dir=args.out_dir,
            variants_dir=args.variants_dir,
            max_tokens=args.max_tokens,
            batch_size=args.batch_size,
            max_padded_tokens=args.max_padded_tokens,
            device=args.device,
            limit=args.limit,
            resume=args.resume,
        )
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0
    if args.mode == "sweep":
        run_sweep(args)
        return 0
    if args.mode == "lock":
        run_lock(args)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
