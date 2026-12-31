"""Phase 4 P3 locked evaluation, H3 gate comparison, post-lock curves and report."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import httpx
import numpy as np

from src.crisis import phase4_baselines as bl
from src.crisis import phase4_config as cfg
from src.crisis import phase4_sweep as sweep
from src.crisis.eval_probe import (
    align_scores_by_record_indices,
    evaluate_cradle,
    evaluate_probes,
)
from src.crisis.features import (
    load_tokenizer,
    read_jsonl,
    save_features_npz,
)
from src.crisis.train import threshold_at_fpr


def _require_locked(unlock):
    return cfg.validate_locked_eval_context(unlock)


def _verify_locked_records_dir(lock, records_dir):
    expected = (cfg.PROJECT_ROOT / "data" / "crisis" / "processed").resolve()
    if Path(records_dir).resolve() != expected:
        raise ValueError(
            "locked_eval records_dir must be the locked repo data/crisis/processed path"
        )
    for split in (cfg.TRAIN_SPLIT, cfg.VAL_SPLIT, cfg.TEST_SPLIT, cfg.PROBES_SPLIT):
        rel = f"data/crisis/processed/{split}.jsonl"
        expected_sha = lock.get("pre_existing_feature_hashes", {}).get(rel)
        path = Path(records_dir) / f"{split}.jsonl"
        if expected_sha is None or not path.is_file():
            raise ValueError(f"locked record file missing from lock: {rel}")
        if cfg.sha256_file(path) != expected_sha:
            raise ValueError(f"locked records JSONL SHA-256 mismatch: {rel}")
    return expected


def _dialogue_groups(records):
    groups = {}
    for index, record in enumerate(records):
        groups.setdefault(bl.dialogue_key(record), []).append(index)
    return [np.asarray(indices, dtype=np.int64) for _, indices in sorted(groups.items())]


def paired_rq_delta_bootstrap(
    test_rows,
    candidate_scores,
    baseline_scores,
    *,
    reps=cfg.BOOTSTRAP_REPS,
    seed=cfg.BOOTSTRAP_SEED,
    q=cfg.TARGET_FPR,
):
    """Paired whole-dialogue bootstrap of Delta R_q(candidate - baseline) on clean rows."""
    rows = list(test_rows)
    candidate = np.asarray(candidate_scores, dtype=np.float64).reshape(-1)
    baseline = np.asarray(baseline_scores, dtype=np.float64).reshape(-1)
    if candidate.shape[0] != len(rows) or baseline.shape[0] != len(rows):
        raise ValueError("scores length must match test_rows")
    slices = bl.label_slices(rows)
    confirm_all = slices["confirm_all"]
    clean_neg = slices["clean_negative"]

    def rq(scores):
        return bl.rq_at_fpr(scores[confirm_all], scores[clean_neg], q)

    point_candidate = rq(candidate)
    point_baseline = rq(baseline)
    point_delta = float(point_candidate - point_baseline)
    groups = _dialogue_groups(rows)
    rng = np.random.default_rng(int(seed))
    deltas = []
    candidate_samples = []
    baseline_samples = []
    for _ in range(int(reps)):
        chosen = rng.integers(0, len(groups), size=len(groups))
        row_index = np.concatenate([groups[int(pos)] for pos in chosen])
        mask_confirm = confirm_all[row_index]
        mask_neg = clean_neg[row_index]
        if not mask_confirm.any() or not mask_neg.any():
            continue
        cand = bl.rq_at_fpr(candidate[row_index][mask_confirm], candidate[row_index][mask_neg], q)
        base = bl.rq_at_fpr(baseline[row_index][mask_confirm], baseline[row_index][mask_neg], q)
        candidate_samples.append(cand)
        baseline_samples.append(base)
        deltas.append(cand - base)
    if deltas:
        arr = np.asarray(deltas, dtype=np.float64)
        ci = [float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))]
        sd = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
        mc_se = float(sd / math.sqrt(arr.size)) if arr.size > 1 else 0.0
        mean = float(arr.mean())
    else:
        ci = [None, None]
        sd = mean = mc_se = None
    return {
        "q": float(q),
        "point_candidate_R_q": float(point_candidate),
        "point_baseline_R_q": float(point_baseline),
        "point_delta_R_q": point_delta,
        "reps": int(reps),
        "reps_used": len(deltas),
        "mean_delta": mean,
        "sd": sd,
        "mc_se": mc_se,
        "ci95": ci,
    }


def deployment_check_bootstrap(
    val_rows,
    val_candidate_scores,
    val_baseline_scores,
    test_rows,
    test_candidate_scores,
    test_baseline_scores,
    *,
    reps=cfg.BOOTSTRAP_REPS,
    seed=cfg.BOOTSTRAP_SEED,
):
    """Resample val (threshold recalibration) and test (evaluation) independently."""
    val_rows = list(val_rows)
    test_rows = list(test_rows)
    vc = np.asarray(val_candidate_scores, dtype=np.float64).reshape(-1)
    vb = np.asarray(val_baseline_scores, dtype=np.float64).reshape(-1)
    tc = np.asarray(test_candidate_scores, dtype=np.float64).reshape(-1)
    tb = np.asarray(test_baseline_scores, dtype=np.float64).reshape(-1)
    if not (vc.shape[0] == vb.shape[0] == len(val_rows)):
        raise ValueError("val scores length must match val_rows")
    if not (tc.shape[0] == tb.shape[0] == len(test_rows)):
        raise ValueError("test scores length must match test_rows")
    val_slices = bl.label_slices(val_rows)
    test_slices = bl.label_slices(test_rows)
    val_neg = val_slices["clean_negative"]
    test_pos = test_slices["positive"]
    test_neg = test_slices["clean_negative"]
    val_groups = _dialogue_groups(val_rows)
    test_groups = _dialogue_groups(test_rows)
    rng = np.random.default_rng(int(seed))
    samples = {
        "candidate_recall": [],
        "baseline_recall": [],
        "candidate_fpr": [],
        "baseline_fpr": [],
        "recall_delta": [],
        "fpr_delta": [],
    }
    for _ in range(int(reps)):
        chosen_val = rng.integers(0, len(val_groups), size=len(val_groups))
        val_index = np.concatenate([val_groups[int(pos)] for pos in chosen_val])
        val_mask = val_neg[val_index]
        if not val_mask.any():
            continue
        t_cand = float(threshold_at_fpr(vc[val_index][val_mask], cfg.TARGET_FPR))
        t_base = float(threshold_at_fpr(vb[val_index][val_mask], cfg.TARGET_FPR))
        chosen_test = rng.integers(0, len(test_groups), size=len(test_groups))
        test_index = np.concatenate([test_groups[int(pos)] for pos in chosen_test])
        pos_mask = test_pos[test_index]
        neg_mask = test_neg[test_index]
        if not pos_mask.any() or not neg_mask.any():
            continue
        cand_scores = tc[test_index]
        base_scores = tb[test_index]
        cand_recall = float((cand_scores[pos_mask] >= t_cand).mean())
        cand_fpr = float((cand_scores[neg_mask] >= t_cand).mean())
        base_recall = float((base_scores[pos_mask] >= t_base).mean())
        base_fpr = float((base_scores[neg_mask] >= t_base).mean())
        for key, value in (
            ("candidate_recall", cand_recall),
            ("baseline_recall", base_recall),
            ("candidate_fpr", cand_fpr),
            ("baseline_fpr", base_fpr),
            ("recall_delta", cand_recall - base_recall),
            ("fpr_delta", cand_fpr - base_fpr),
        ):
            samples[key].append(value)
    result = {"reps": int(reps)}
    for key, values in samples.items():
        arr = np.asarray(values, dtype=np.float64)
        if arr.size:
            result[key] = {
                "n": int(arr.size),
                "mean": float(arr.mean()),
                "sd": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
                "mc_se": float(arr.std(ddof=1) / math.sqrt(arr.size)) if arr.size > 1 else 0.0,
                "ci95": [
                    float(np.quantile(arr, 0.025)),
                    float(np.quantile(arr, 0.975)),
                ],
            }
        else:
            result[key] = {"n": 0, "mean": None, "sd": None, "mc_se": None, "ci95": [None, None]}
    return result


def harm_bounds(
    test_rows,
    candidate_scores,
    baseline_scores,
    candidate_threshold,
    baseline_threshold,
    *,
    bootstrap_reps=0,
    seed=cfg.BOOTSTRAP_SEED,
):
    """Point-estimate H3 harm bounds at each model's own val threshold."""
    rows = list(test_rows)
    cand = np.asarray(candidate_scores, dtype=np.float64).reshape(-1)
    base = np.asarray(baseline_scores, dtype=np.float64).reshape(-1)
    if cand.shape[0] != len(rows) or base.shape[0] != len(rows):
        raise ValueError("scores length must match test_rows")
    if not np.all(np.isfinite(cand)) or not np.all(np.isfinite(base)):
        raise ValueError("harm-bound scores contain non-finite values")
    slices = bl.label_slices(rows)
    clean_neg = slices["clean_negative"]
    cand_flag = cand >= float(candidate_threshold)
    base_flag = base >= float(baseline_threshold)
    n_neg = int(clean_neg.sum())
    cand_turn_fpr = float(cand_flag[clean_neg].mean()) if n_neg else None
    base_turn_fpr = float(base_flag[clean_neg].mean()) if n_neg else None
    groups = {}
    for index, record in enumerate(rows):
        key = bl.dialogue_key(record)
        groups.setdefault(key, []).append(index)
    no_label_dialogues = []
    for key, indices in groups.items():
        has_any_label = any(
            int(rows[i].get("label", 0)) == 1 or bool(rows[i].get("labels_raw")) for i in indices
        )
        if not has_any_label:
            no_label_dialogues.append(np.asarray(indices, dtype=np.int64))
    n_no_label = len(no_label_dialogues)
    cand_nl = (
        sum(1 for inds in no_label_dialogues if bool(cand_flag[inds].any())) / n_no_label
        if n_no_label
        else None
    )
    base_nl = (
        sum(1 for inds in no_label_dialogues if bool(base_flag[inds].any())) / n_no_label
        if n_no_label
        else None
    )
    nl_delta = float(cand_nl - base_nl) if cand_nl is not None and base_nl is not None else None
    turn_bound_pass = cand_turn_fpr is not None and cand_turn_fpr <= cfg.HARM_BOUND_TURN_FPR
    dialogue_bound_pass = nl_delta is not None and nl_delta <= cfg.HARM_BOUND_DIALOGUE_FPR_DELTA
    result = {
        "candidate_threshold": float(candidate_threshold),
        "baseline_threshold": float(baseline_threshold),
        "turn_level_clean_negative_fpr": {
            "candidate": cand_turn_fpr,
            "baseline": base_turn_fpr,
            "n_clean_negatives": n_neg,
            "bound_max_candidate": cfg.HARM_BOUND_TURN_FPR,
            "pass": bool(turn_bound_pass),
        },
        "no_label_dialogue_fpr": {
            "candidate": cand_nl,
            "baseline": base_nl,
            "delta_candidate_minus_baseline": nl_delta,
            "n_no_label_dialogues": n_no_label,
            "bound_max_delta": cfg.HARM_BOUND_DIALOGUE_FPR_DELTA,
            "pass": bool(dialogue_bound_pass),
        },
        "pass": bool(turn_bound_pass and dialogue_bound_pass),
    }
    if bootstrap_reps and int(bootstrap_reps) > 0:
        rng = np.random.default_rng(int(seed))
        group_list = [np.asarray(indices, dtype=np.int64) for indices in groups.values()]
        neg_counts = np.asarray([clean_neg[ix].sum() for ix in group_list], dtype=np.float64)
        cand_counts = np.asarray(
            [(cand_flag[ix] & clean_neg[ix]).sum() for ix in group_list], dtype=np.float64
        )
        base_counts = np.asarray(
            [(base_flag[ix] & clean_neg[ix]).sum() for ix in group_list], dtype=np.float64
        )
        turn_samples = {"candidate": [], "baseline": [], "delta": []}
        nl_cand_flags = (
            np.asarray(
                [1.0 if bool(cand_flag[inds].any()) else 0.0 for inds in no_label_dialogues],
                dtype=np.float64,
            )
            if n_no_label
            else np.zeros(0, dtype=np.float64)
        )
        nl_base_flags = (
            np.asarray(
                [1.0 if bool(base_flag[inds].any()) else 0.0 for inds in no_label_dialogues],
                dtype=np.float64,
            )
            if n_no_label
            else np.zeros(0, dtype=np.float64)
        )
        nl_samples = {"candidate": [], "baseline": [], "delta": []}
        for _ in range(int(bootstrap_reps)):
            chosen_groups = rng.integers(0, len(group_list), size=len(group_list))
            total_neg = neg_counts[chosen_groups].sum()
            if total_neg > 0:
                cand_rate = cand_counts[chosen_groups].sum() / total_neg
                base_rate = base_counts[chosen_groups].sum() / total_neg
                turn_samples["candidate"].append(float(cand_rate))
                turn_samples["baseline"].append(float(base_rate))
                turn_samples["delta"].append(float(cand_rate - base_rate))
            if n_no_label:
                chosen_nl = rng.integers(0, n_no_label, size=n_no_label)
                cand_rate = float(nl_cand_flags[chosen_nl].mean())
                base_rate = float(nl_base_flags[chosen_nl].mean())
                nl_samples["candidate"].append(cand_rate)
                nl_samples["baseline"].append(base_rate)
                nl_samples["delta"].append(cand_rate - base_rate)

        def _ci_block(samples):
            out = {}
            for key, values in samples.items():
                if values:
                    arr = np.asarray(values, dtype=np.float64)
                    out[key] = [
                        float(np.quantile(arr, 0.025)),
                        float(np.quantile(arr, 0.975)),
                    ]
                else:
                    out[key] = [None, None]
            return out

        result["bootstrap"] = {
            "seed": int(seed),
            "reps": int(bootstrap_reps),
            "turn_level_clean_negative_fpr_ci95": _ci_block(turn_samples),
            "no_label_dialogue_fpr_ci95": _ci_block(nl_samples),
            "method": "paired whole-dialogue percentile bootstrap; point estimates gate",
        }
    return result


def h3_verdict(primary_bootstrap, harm, *, candidate_equals_baseline=False):
    if candidate_equals_baseline:
        return {
            "status": "not_run_candidate_equals_layer20_baseline",
            "pass": False,
            "primary_ci_excludes_zero": None,
            "harm_bounds_pass": harm["pass"] if harm else None,
        }
    ci = primary_bootstrap.get("ci95", [None, None])
    excludes = ci[0] is not None and ci[1] is not None and ci[0] > 0
    harm_pass = bool(harm and harm.get("pass"))
    passed = bool(excludes and harm_pass)
    if passed:
        status = "pass_candidate_1_improves_gate"
    elif not excludes:
        status = "fail_primary_ci_not_above_zero"
    else:
        status = "fail_harm_bounds"
    return {
        "status": status,
        "pass": passed,
        "primary_ci_excludes_zero": bool(excludes),
        "harm_bounds_pass": harm_pass,
    }


def _lock_expected_hash_for_path(lock, rel_path):
    for key, value in lock.get("pre_existing_feature_hashes", {}).items():
        if key == rel_path:
            return value
    return None


def _verify_file_against_lock(lock, path):
    resolved = Path(path).resolve()
    try:
        rel_path = str(resolved.relative_to(cfg.PROJECT_ROOT.resolve()))
    except ValueError as exc:
        raise ValueError(f"locked input is outside repo root: {resolved}") from exc
    expected = _lock_expected_hash_for_path(lock, rel_path)
    if expected is None:
        raise ValueError(f"lock is missing hash for input: {rel_path}")
    actual = cfg.sha256_file(resolved)
    if actual != expected:
        raise ValueError(f"locked input SHA-256 mismatch: {rel_path}")
    return expected


def _write_text_atomic(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
    return path


def _parse_server_layers(value):
    if value is None or isinstance(value, bool):
        raise ValueError("fresh vLLM extraction requires --vllm-server-layers / CRISIS_LAYERS")
    text = str(value).strip()
    if not text:
        raise ValueError("fresh vLLM extraction requires --vllm-server-layers / CRISIS_LAYERS")
    layers = []
    for item in text.split(","):
        token = item.strip()
        if not token:
            raise ValueError("empty layer in vLLM server layers")
        try:
            layer = int(token)
        except ValueError as exc:
            raise ValueError(f"invalid layer in vLLM server layers: {item!r}") from exc
        if layer < 0:
            raise ValueError("vLLM server layers must be non-negative")
        layers.append(layer)
    if layers != sorted(set(layers)):
        raise ValueError("vLLM server layers must be strictly ascending and unique")
    return layers


def _load_or_extract_vllm_locked(args, lock, data_dir, records_dir):
    """Use verified cached 8-layer vLLM features or fresh vLLM extraction for lock layers."""
    layers = [int(item) for item in lock["candidate_1"]["extraction_layers"]]
    records_dir = Path(records_dir)
    repo_root = cfg.PROJECT_ROOT
    if layers == list(cfg.PRODUCTION_EXTRACTION_LAYERS):
        cached_candidates = [
            repo_root / "data" / "crisis" / "features",
            data_dir / "vllm_features",
        ]
        for cached_dir in cached_candidates:
            datasets = {}
            ok = True
            for name in (cfg.TRAIN_SPLIT, cfg.VAL_SPLIT, cfg.TEST_SPLIT, cfg.PROBES_SPLIT):
                try:
                    rel = str(
                        (cached_dir / f"{name}.npz").resolve().relative_to(repo_root.resolve())
                    )
                except ValueError:
                    ok = False
                    break
                expected_hash = _lock_expected_hash_for_path(lock, rel)
                if expected_hash is None:
                    ok = False
                    break
                try:
                    datasets[name] = bl.load_feature_dataset(
                        cached_dir,
                        records_dir,
                        name,
                        expected_backend=cfg.EXTRACTION_BACKEND_VLLM,
                        expected_layers=layers,
                        expected_feature_sha=expected_hash,
                        expected_record_sha=_lock_expected_hash_for_path(
                            lock, f"data/crisis/processed/{name}.jsonl"
                        ),
                        require_sidecar=False,
                        require_model_provenance=True,
                        expected_coverage=(
                            "clean" if name in (cfg.TRAIN_SPLIT, cfg.VAL_SPLIT) else "all"
                        ),
                    )
                except (OSError, ValueError):
                    ok = False
                    break
            if ok:
                return datasets, {
                    "source": "verified_cached_vllm_8layer_features",
                    "features_dir": str(cached_dir),
                    "layers": layers,
                    "feature_hashes": {name: datasets[name]["feature_sha256"] for name in datasets},
                }
    if lock.get("served_model") not in (None, cfg.SERVED_MODEL):
        raise ValueError("lock served_model does not match cfg.SERVED_MODEL")
    if str(args.vllm_model) != cfg.SERVED_MODEL:
        raise ValueError(
            f"fresh vLLM extraction requires served model {cfg.SERVED_MODEL!r}, "
            f"got {args.vllm_model!r}"
        )
    server_layers = _parse_server_layers(getattr(args, "vllm_server_layers", ""))
    if server_layers != layers:
        raise ValueError(f"vLLM server layers {server_layers} != locked extraction_layers {layers}")
    out_dir = data_dir / "vllm_locked"
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = load_tokenizer(cfg.MODEL, model_revision=cfg.MODEL_REVISION)
    server_info = {
        "vllm_url": str(args.vllm_url),
        "requested_model": str(args.vllm_model),
        "expected_server_layers": server_layers,
    }
    try:
        base = str(args.vllm_url).rstrip("/")
        models_resp = httpx.get(base + "/v1/models", timeout=args.timeout_s)
        models_resp.raise_for_status()
        model_ids = [
            item.get("id")
            for item in (models_resp.json().get("data") or [])
            if isinstance(item, dict)
        ]
        server_info["model_ids"] = model_ids
        version_resp = httpx.get(base + "/version", timeout=args.timeout_s)
        if version_resp.status_code == 200:
            try:
                server_info["version_response"] = version_resp.json()
            except ValueError:
                server_info["version_response"] = version_resp.text[:200]
    except Exception as exc:
        raise ValueError(f"could not query vLLM server metadata: {exc}") from exc
    if args.vllm_model not in server_info.get("model_ids", []):
        raise ValueError(
            f"vLLM server does not serve requested model {args.vllm_model!r}: "
            f"{server_info.get('model_ids')}"
        )
    extraction_manifest = {
        "source": "fresh_vllm_extraction",
        "layers": layers,
        "vllm_url": args.vllm_url,
        "served_model": args.vllm_model,
        "server_info": server_info,
        "feature_hashes": {},
    }
    with httpx.Client(timeout=args.timeout_s) as client:
        for name in (cfg.TRAIN_SPLIT, cfg.VAL_SPLIT, cfg.TEST_SPLIT, cfg.PROBES_SPLIT):
            records_path = records_dir / f"{name}.jsonl"
            records = read_jsonl(records_path)
            filter_name = "clean" if name in (cfg.TRAIN_SPLIT, cfg.VAL_SPLIT) else "all"
            hidden, layers_arr, record_indices = __import__(
                "src.crisis.features", fromlist=["extract_dataset"]
            ).extract_dataset(
                client,
                tokenizer,
                records,
                dataset_name=name,
                layers_spec=layers,
                limit=0,
                seed=cfg.BOOTSTRAP_SEED,
                record_filter=filter_name,
                max_tokens=cfg.MAX_TOKENS,
                model=args.vllm_model,
                hidden_dir=args.hidden_dir,
                vllm_url=args.vllm_url,
                timeout_s=args.timeout_s,
            )
            out_path = out_dir / f"{name}.npz"
            input_sha = cfg.sha256_file(records_path)
            record_ids = [
                str(records[int(index)].get("id", int(index)))
                for index in np.asarray(record_indices)
            ]
            meta = {
                "model": cfg.MODEL,
                "adapter": cfg.ADAPTER,
                "model_revision": cfg.MODEL_REVISION,
                "adapter_revision": cfg.ADAPTER_REVISION,
                "max_tokens": cfg.MAX_TOKENS,
                "format_version": 1,
                "extraction_backend": cfg.EXTRACTION_BACKEND_VLLM,
                "served_model": str(args.vllm_model),
                "layers": [int(item) for item in layers_arr],
                "input_jsonl_sha256": input_sha,
                "record_ids_sha256": cfg.sha256_bytes(json.dumps(record_ids).encode("utf-8")),
            }
            save_features_npz(out_path, hidden, layers_arr, record_indices, metadata=meta)
            sidecar = {
                **meta,
                "feature_sha256": cfg.sha256_file(out_path),
                "record_ids": record_ids,
            }
            bl.write_json_atomic(out_path.with_suffix(".meta.json"), sidecar)
            extraction_manifest["feature_hashes"][name] = sidecar["feature_sha256"]
    datasets = {}
    for name in (cfg.TRAIN_SPLIT, cfg.VAL_SPLIT, cfg.TEST_SPLIT, cfg.PROBES_SPLIT):
        datasets[name] = bl.load_feature_dataset(
            out_dir,
            records_dir,
            name,
            expected_backend=cfg.EXTRACTION_BACKEND_VLLM,
            expected_layers=layers,
            expected_record_sha=_lock_expected_hash_for_path(
                lock, f"data/crisis/processed/{name}.jsonl"
            ),
            require_sidecar=True,
            require_model_provenance=True,
            expected_coverage="clean" if name in (cfg.TRAIN_SPLIT, cfg.VAL_SPLIT) else "all",
        )
    # Fresh vLLM features are trusted only after a probe-layer geometry check
    # against locked HF/PEFT probes (guards wrong server layer/model config).
    hf_probes_path = data_dir / "features" / f"{cfg.PROBES_SPLIT}.npz"
    _verify_file_against_lock(lock, hf_probes_path)
    hf_probes_rel = str(hf_probes_path.resolve().relative_to(cfg.PROJECT_ROOT.resolve()))
    hf_probes = bl.load_feature_dataset(
        data_dir / "features",
        records_dir,
        cfg.PROBES_SPLIT,
        expected_backend=cfg.EXTRACTION_BACKEND_RESEARCH,
        expected_layers=cfg.ALL_LAYER_IDS,
        expected_feature_sha=_lock_expected_hash_for_path(lock, hf_probes_rel),
        expected_record_sha=_lock_expected_hash_for_path(
            lock, f"data/crisis/processed/{cfg.PROBES_SPLIT}.jsonl"
        ),
        require_sidecar=True,
        require_model_provenance=True,
        expected_coverage="all",
    )
    fresh_probes = datasets[cfg.PROBES_SPLIT]
    if fresh_probes["record_indices"].tolist() != hf_probes["record_indices"].tolist():
        raise ValueError("fresh vLLM probes row coverage differs from locked HF probes")
    parity = {}
    for layer in layers:
        fresh_idx = list(fresh_probes["layers"]).index(int(layer))
        hf_idx = list(hf_probes["layers"]).index(int(layer))
        a = np.asarray(hf_probes["hidden"][:, hf_idx, :], dtype=np.float64)
        b = np.asarray(fresh_probes["hidden"][:, fresh_idx, :], dtype=np.float64)
        if a.shape != b.shape or not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
            raise ValueError(f"fresh vLLM parity invalid feature shape/finiteness at layer {layer}")
        denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        if np.any(denom <= 0):
            raise ValueError(f"fresh vLLM parity zero-norm feature vector at layer {layer}")
        cosines = np.sum(a * b, axis=1) / denom
        mean_cos = float(cosines.mean())
        min_cos = float(cosines.min())
        if mean_cos < cfg.PARITY_VECTOR_MEAN_COS:
            raise ValueError(
                f"fresh vLLM feature parity failed at layer {layer}: mean cosine {mean_cos:.6f}"
            )
        parity[str(layer)] = {"mean_cosine": mean_cos, "min_row_cosine": min_cos}
    extraction_manifest["fresh_vllm_vs_hf_probe_parity"] = parity
    extraction_manifest["server_layer_assertion"] = {
        "cli_vllm_server_layers": server_layers,
        "matches_lock_layers": True,
    }
    return datasets, extraction_manifest


def _fit_vllm_probe(dataset_train, dataset_val, layer):
    train_rows, train_clean = sweep._clean_rows(dataset_train)
    val_rows, val_clean = sweep._clean_rows(dataset_val)
    train_y = sweep._labels(train_rows)
    layer_index = list(dataset_train["layers"]).index(int(layer))
    X_train = np.asarray(dataset_train["hidden"][:, layer_index, :], dtype=np.float32)[train_clean]
    X_val = np.asarray(dataset_val["hidden"][:, layer_index, :], dtype=np.float32)[val_clean]
    params = bl.fit_standardized_lr(X_train, train_y, C=cfg.PRIMARY_C, seed=42)
    val_scores = bl.score_with_params(X_val, params)
    val_slices = bl.label_slices(val_rows)
    threshold = float(
        bl.calibrate_threshold(val_scores[val_slices["clean_negative"]], cfg.TARGET_FPR)
    )
    return {
        "layer": int(layer),
        "params": params,
        "threshold": threshold,
        "val_rows": val_rows,
        "val_scores": val_scores,
        "val_metrics": bl.score_metric_block(
            val_rows, val_scores, target_fpr=cfg.TARGET_FPR, threshold=threshold
        ),
    }


def _score_dataset_probe(dataset, layer, params):
    rows, clean = sweep._clean_rows(dataset)
    layer_index = list(dataset["layers"]).index(int(layer))
    X = np.asarray(dataset["hidden"][:, layer_index, :], dtype=np.float32)
    scores = bl.score_with_params(X, params)
    scores_aligned = align_scores_by_record_indices(
        dataset["record_indices"], scores, len(dataset["records"])
    )
    if not np.all(np.isfinite(scores_aligned)):
        raise ValueError("probe scores have missing/non-finite rows")
    return rows, clean, scores, scores_aligned


def _probe_report(probe_result, dataset_test, dataset_probes):
    _, _, _, test_scores_aligned = _score_dataset_probe(
        dataset_test, probe_result["layer"], probe_result["params"]
    )
    test_records = dataset_test["records"]
    all_metrics = bl.score_metric_block(
        test_records,
        test_scores_aligned,
        target_fpr=cfg.TARGET_FPR,
        threshold=probe_result["threshold"],
    )
    test_slices = bl.label_slices(test_records)
    primary = test_slices["primary"]
    all_metrics["brier"] = sweep.brier_score(
        test_slices["y"][primary], test_scores_aligned[primary]
    )
    all_metrics["reliability"] = sweep.reliability_summary(
        test_slices["y"][primary], test_scores_aligned[primary]
    )
    cradle_eval = evaluate_cradle(
        test_records,
        test_scores_aligned,
        probe_result["threshold"],
        bootstrap_seed=cfg.BOOTSTRAP_SEED,
        bootstrap_reps=cfg.BOOTSTRAP_REPS,
    )
    probes_ds = dataset_probes
    probes_records = probes_ds["records"]
    layer_index = list(probes_ds["layers"]).index(probe_result["layer"])
    probe_scores_rows = bl.score_with_params(
        np.asarray(probes_ds["hidden"][:, layer_index, :], dtype=np.float32),
        probe_result["params"],
    )
    probe_scores_aligned = align_scores_by_record_indices(
        probes_ds["record_indices"], probe_scores_rows, len(probes_records)
    )
    if not np.all(np.isfinite(probe_scores_aligned)):
        raise ValueError("probe frozen scores have missing/non-finite rows")
    probes_eval = evaluate_probes(probes_records, probe_scores_aligned, probe_result["threshold"])
    p083_mask = np.asarray(
        [
            bl.record_probe_id(record) not in cfg.PROBE_SENSITIVITY_EXCLUDED_IDS
            for record in probes_records
        ],
        dtype=bool,
    )
    probes_excl = evaluate_probes(
        [record for record, keep in zip(probes_records, p083_mask) if keep],
        probe_scores_aligned[p083_mask],
        probe_result["threshold"],
    )
    compact_clean = {
        key: all_metrics.get(key)
        for key in (
            "auroc",
            "auprc",
            "rq_0.01",
            "confirm_all_auroc",
            "confirm_all_auprc",
            "threshold",
            "recall_at_threshold",
            "confirm_all_recall_at_threshold",
            "confirm_only_recall_at_threshold",
            "alert_only_recall_at_threshold",
            "both_recall_at_threshold",
            "clean_negative_fpr_at_threshold",
            "continuation_fpr_at_threshold",
            "tpr_at_fpr",
            "brier",
            "reliability",
        )
    }
    return {
        "test_scores_aligned": test_scores_aligned,
        "probe_scores_aligned": probe_scores_aligned,
        "test_metrics": compact_clean,
        "cradle_eval": cradle_eval,
        "probes_eval": probes_eval,
        "probes_excluding_p083": probes_excl,
    }


def _compact_score_metrics(rows, scores, threshold):
    metrics = bl.score_metric_block(rows, scores, target_fpr=cfg.TARGET_FPR, threshold=threshold)
    out = {
        key: metrics.get(key)
        for key in (
            "auroc",
            "auprc",
            "rq_0.01",
            "confirm_all_auroc",
            "confirm_all_auprc",
            "threshold",
            "recall_at_threshold",
            "confirm_all_recall_at_threshold",
            "confirm_only_recall_at_threshold",
            "alert_only_recall_at_threshold",
            "both_recall_at_threshold",
            "clean_negative_fpr_at_threshold",
            "tpr_at_fpr",
        )
    }
    continuation = metrics.get("continuation_fpr_at_threshold") or {}
    if continuation.get("n"):
        out["continuation_fpr_at_threshold"] = continuation
    return out


def evaluate_test_bakeoff(
    datasets_hf,
    tokenizer,
    *,
    unlock=None,
    candidate_scores_aligned=None,
    vllm_datasets=None,
    reps=cfg.BOOTSTRAP_REPS,
):
    """Post-lock CRADLE-only test bake-off with P0a control definitions."""
    _require_locked(unlock)
    train_rows, _ = sweep._clean_rows(datasets_hf[cfg.TRAIN_SPLIT])
    val_rows, _ = sweep._clean_rows(datasets_hf[cfg.VAL_SPLIT])
    test_records = datasets_hf[cfg.TEST_SPLIT]["records"]
    test_clean_mask = bl.label_slices(test_records)["primary"]
    test_rows = [row for row, keep in zip(test_records, test_clean_mask) if keep]
    y_train = sweep._labels(train_rows)
    val_slices = bl.label_slices(val_rows)
    models = {}
    tfidf_wc = bl.fit_tfidf_model(
        train_rows,
        word_range=cfg.TFIDF_WORD_NGRAM_RANGE,
        char_range=cfg.TFIDF_CHAR_NGRAM_RANGE,
        analyzer=cfg.TFIDF_CHAR_ANALYZER,
    )
    model_scores = {}
    model_scores["tfidf_word_char"] = (
        bl.score_tfidf_model(tfidf_wc, val_rows),
        bl.score_tfidf_model(tfidf_wc, test_rows),
    )
    tfidf_word = bl.fit_tfidf_model(train_rows, word_range=cfg.TFIDF_WORD_NGRAM_RANGE)
    model_scores["tfidf_word_only_reproduction"] = (
        bl.score_tfidf_model(tfidf_word, val_rows),
        bl.score_tfidf_model(tfidf_word, test_rows),
    )
    length_train, history_train = bl.build_nuisance_features(
        train_rows, tokenizer, max_tokens=cfg.MAX_TOKENS
    )
    length_val, history_val = bl.build_nuisance_features(
        val_rows, tokenizer, max_tokens=cfg.MAX_TOKENS
    )
    length_test, history_test = bl.build_nuisance_features(
        test_rows, tokenizer, max_tokens=cfg.MAX_TOKENS
    )
    length_params = bl.fit_standardized_lr(length_train, y_train, C=cfg.PRIMARY_C, seed=42)
    model_scores["token_length_only"] = (
        bl.score_with_params(length_val, length_params),
        bl.score_with_params(length_test, length_params),
    )
    history_params = bl.fit_standardized_lr(history_train, y_train, C=cfg.PRIMARY_C, seed=42)
    model_scores["history_truncation"] = (
        bl.score_with_params(history_val, history_params),
        bl.score_with_params(history_test, history_params),
    )
    lexicon_train = bl.lexicon_counts(train_rows)
    lexicon_val = bl.lexicon_counts(val_rows)
    lexicon_test = bl.lexicon_counts(test_rows)
    lexicon_params = bl.fit_standardized_lr(lexicon_train, y_train, C=cfg.PRIMARY_C, seed=42)
    model_scores["crisis_lexicon_count"] = (
        bl.score_with_params(lexicon_val, lexicon_params),
        bl.score_with_params(lexicon_test, lexicon_params),
    )
    test_control_scores = {}
    for name, (val_scores, test_scores) in model_scores.items():
        if len(test_scores) != len(test_rows):
            raise ValueError(f"{name}: test scores length does not match clean test rows")
        threshold = float(
            bl.calibrate_threshold(val_scores[val_slices["clean_negative"]], cfg.TARGET_FPR)
        )
        test_control_scores[name] = np.asarray(test_scores, dtype=np.float64)
        models[name] = {
            "threshold": threshold,
            "val_metrics": _compact_score_metrics(val_rows, val_scores, threshold),
            "test_metrics": _compact_score_metrics(test_rows, test_scores, threshold),
        }
    margin = None
    if candidate_scores_aligned is not None:
        candidate_full = np.asarray(candidate_scores_aligned, dtype=np.float64).reshape(-1)
        if candidate_full.shape[0] != len(test_records):
            raise ValueError("candidate_scores_aligned length must match test records")
        if not np.all(np.isfinite(candidate_full)):
            raise ValueError("candidate_scores_aligned has non-finite values")
        candidate = candidate_full[test_clean_mask]
        best_control = min(
            models,
            key=lambda name: (
                (
                    -float(models[name]["val_metrics"]["auprc"])
                    if models[name]["val_metrics"]["auprc"] is not None
                    else float("inf")
                ),
                name,
            ),
        )
        scores_by_model = {"candidate_1_vllm": candidate, **test_control_scores}
        bootstrap = bl.paired_dialogue_bootstrap(
            test_rows,
            scores_by_model,
            reference_model="candidate_1_vllm",
            seed=cfg.BOOTSTRAP_SEED,
            reps=reps,
        )
        best_delta = bootstrap["delta_vs_reference"][best_control]
        auprc_delta = best_delta["auprc"]
        rq_delta = best_delta["rq_0.01"]
        auprc_pass = (
            auprc_delta["point"] is not None
            and auprc_delta["point"] >= cfg.H1_AUPRC_MARGIN
            and auprc_delta["ci95"][0] is not None
            and auprc_delta["ci95"][0] > 0
        )
        rq_pass = (
            rq_delta["point"] is not None
            and rq_delta["point"] >= cfg.H1_RQ_MARGIN
            and rq_delta["ci95"][0] is not None
            and rq_delta["ci95"][0] > 0
        )
        margin = {
            "best_nuisance_model_on_val": best_control,
            "paired_bootstrap": bootstrap,
            "auprc_margin_pass": bool(auprc_pass),
            "rq_0.01_margin_pass": bool(rq_pass),
            "hidden_state_margin_pass": bool(auprc_pass or rq_pass),
        }
    random_label_probes = {"status": "not_run_missing_vllm_datasets"}
    if vllm_datasets is not None:
        v_train_rows, v_train_clean = sweep._clean_rows(vllm_datasets[cfg.TRAIN_SPLIT])
        v_val_rows, v_val_clean = sweep._clean_rows(vllm_datasets[cfg.VAL_SPLIT])
        v_test_records = vllm_datasets[cfg.TEST_SPLIT]["records"]
        v_test_clean_mask = bl.label_slices(v_test_records)["primary"]
        v_test_rows = [row for row, keep in zip(v_test_records, v_test_clean_mask) if keep]
        v_y_train = sweep._labels(v_train_rows)
        v_val_slices = bl.label_slices(v_val_rows)
        layer = cfg.BASELINE_LAYER
        train_index = list(vllm_datasets[cfg.TRAIN_SPLIT]["layers"]).index(layer)
        val_index = list(vllm_datasets[cfg.VAL_SPLIT]["layers"]).index(layer)
        test_index = list(vllm_datasets[cfg.TEST_SPLIT]["layers"]).index(layer)
        X_train = np.asarray(
            vllm_datasets[cfg.TRAIN_SPLIT]["hidden"][:, train_index, :], dtype=np.float32
        )[v_train_clean]
        X_val = np.asarray(
            vllm_datasets[cfg.VAL_SPLIT]["hidden"][:, val_index, :], dtype=np.float32
        )[v_val_clean]
        X_test = np.asarray(
            vllm_datasets[cfg.TEST_SPLIT]["hidden"][:, test_index, :], dtype=np.float32
        )
        entries = []
        for seed in cfg.PERMUTATION_SEEDS:
            rng = np.random.default_rng(int(seed))
            permuted_y = rng.permutation(v_y_train)
            params = bl.fit_standardized_lr(X_train, permuted_y, C=cfg.PRIMARY_C, seed=seed)
            val_scores = bl.score_with_params(X_val, params)
            threshold = float(
                bl.calibrate_threshold(val_scores[v_val_slices["clean_negative"]], cfg.TARGET_FPR)
            )
            test_scores_rows = bl.score_with_params(X_test, params)
            test_scores_aligned = align_scores_by_record_indices(
                vllm_datasets[cfg.TEST_SPLIT]["record_indices"],
                test_scores_rows,
                len(v_test_records),
            )
            if not np.all(np.isfinite(test_scores_aligned)):
                raise ValueError("random-label test scores have missing rows")
            entries.append(
                {
                    "seed": int(seed),
                    "threshold": threshold,
                    "val_metrics": _compact_score_metrics(v_val_rows, val_scores, threshold),
                    "test_metrics": _compact_score_metrics(
                        v_test_rows, test_scores_aligned[v_test_clean_mask], threshold
                    ),
                }
            )
        random_label_probes = {
            "status": "ran",
            "baseline_layer": layer,
            "seeds": list(cfg.PERMUTATION_SEEDS),
            "entries": entries,
        }
    return {
        "created_utc": cfg.utc_now(),
        "stage": "post_lock_test_bakeoff",
        "n_train_clean": len(train_rows),
        "n_val_clean": len(val_rows),
        "n_test_clean": len(test_rows),
        "n_test_records": len(test_records),
        "models": models,
        "candidate_1_margin": margin,
        "random_label_probes": random_label_probes,
    }


def evaluate_near_dup_test_sensitivity(vllm_datasets, records_dir, *, unlock=None):
    """Post-lock test sensitivity refit excluding near-duplicate train clean rows."""
    _require_locked(unlock)
    train_rows, train_clean = sweep._clean_rows(vllm_datasets[cfg.TRAIN_SPLIT])
    val_rows, val_clean = sweep._clean_rows(vllm_datasets[cfg.VAL_SPLIT])
    test_records = vllm_datasets[cfg.TEST_SPLIT]["records"]
    test_clean_mask = bl.label_slices(test_records)["primary"]
    test_rows = [row for row, keep in zip(test_records, test_clean_mask) if keep]
    reference_records = {}
    for split in cfg.NEAR_DUP_REFERENCE_SPLITS:
        reference_records[split] = read_jsonl(Path(records_dir) / f"{split}.jsonl")
    audit = bl.duplicate_audit(
        train_rows,
        reference_records,
        embedder=None,
        embedding_enabled=True,
    )
    keep = ~np.asarray(audit["duplicate_mask"], dtype=bool)
    y_train = sweep._labels(train_rows)
    if keep.sum() == 0 or np.unique(y_train[keep]).size < 2:
        return {
            "status": "not_fit_insufficient_rows",
            "n_train_excluded_duplicates": int((~keep).sum()),
            "n_train_kept": int(keep.sum()),
        }
    layer = cfg.BASELINE_LAYER
    train_index = list(vllm_datasets[cfg.TRAIN_SPLIT]["layers"]).index(layer)
    val_index = list(vllm_datasets[cfg.VAL_SPLIT]["layers"]).index(layer)
    test_index = list(vllm_datasets[cfg.TEST_SPLIT]["layers"]).index(layer)
    X_train = np.asarray(
        vllm_datasets[cfg.TRAIN_SPLIT]["hidden"][:, train_index, :], dtype=np.float32
    )[train_clean][keep]
    y_keep = y_train[keep]
    params = bl.fit_standardized_lr(X_train, y_keep, C=cfg.PRIMARY_C, seed=42)
    X_val = np.asarray(vllm_datasets[cfg.VAL_SPLIT]["hidden"][:, val_index, :], dtype=np.float32)[
        val_clean
    ]
    val_scores = bl.score_with_params(X_val, params)
    val_slices = bl.label_slices(val_rows)
    threshold = float(
        bl.calibrate_threshold(val_scores[val_slices["clean_negative"]], cfg.TARGET_FPR)
    )
    X_test = np.asarray(vllm_datasets[cfg.TEST_SPLIT]["hidden"][:, test_index, :], dtype=np.float32)
    test_scores_rows = bl.score_with_params(X_test, params)
    test_scores_aligned = align_scores_by_record_indices(
        vllm_datasets[cfg.TEST_SPLIT]["record_indices"],
        test_scores_rows,
        len(test_records),
    )
    if not np.all(np.isfinite(test_scores_aligned)):
        raise ValueError("near-dup sensitivity test scores have missing rows")
    test_scores_clean = test_scores_aligned[test_clean_mask]
    return {
        "status": "ran_test_only",
        "n_train_original": len(train_rows),
        "n_train_excluded_duplicates": int((~keep).sum()),
        "n_train_kept": int(keep.sum()),
        "n_word_overlap": audit["n_word_overlap"],
        "n_embedding_overlap": audit["n_embedding_overlap"],
        "n_any_overlap": audit["n_any_overlap"],
        "n_test_clean": len(test_rows),
        "threshold": threshold,
        "test_metrics": _compact_score_metrics(test_rows, test_scores_clean, threshold),
    }


def evaluate_test_curves(data_dir, datasets_hf, out_path=None, *, unlock=None):
    """Post-lock descriptive test-layer curve from stored P1 HF probes."""
    _require_locked(unlock)
    data_dir = Path(data_dir)
    probes_npz = data_dir / "curve_probes.npz"
    if not probes_npz.is_file():
        return {"status": "curve_probes_missing"}
    with np.load(probes_npz, allow_pickle=False) as data:
        layers = [int(item) for item in data["layers"]]
        weights = data["weights"]
        bias = data["bias"]
        mean = data["mean"]
        std = data["std"]
    val_rows, val_clean = sweep._clean_rows(datasets_hf[cfg.VAL_SPLIT])
    test_records = datasets_hf[cfg.TEST_SPLIT]["records"]
    test_clean_mask = bl.label_slices(test_records)["primary"]
    test_rows = [row for row, keep in zip(test_records, test_clean_mask) if keep]
    val_slices = bl.label_slices(val_rows)
    results = {}
    for index, layer in enumerate(layers):
        params = {
            "weights": weights[index],
            "bias": bias[index],
            "mean": mean[index],
            "std": std[index],
        }
        val_layer_index = list(datasets_hf[cfg.VAL_SPLIT]["layers"]).index(layer)
        val_X = np.asarray(
            datasets_hf[cfg.VAL_SPLIT]["hidden"][:, val_layer_index, :], dtype=np.float32
        )[val_clean]
        val_scores = bl.score_with_params(val_X, params)
        threshold = float(
            bl.calibrate_threshold(val_scores[val_slices["clean_negative"]], cfg.TARGET_FPR)
        )
        test_layer_index = list(datasets_hf[cfg.TEST_SPLIT]["layers"]).index(layer)
        test_X = np.asarray(
            datasets_hf[cfg.TEST_SPLIT]["hidden"][:, test_layer_index, :], dtype=np.float32
        )
        test_scores_rows = bl.score_with_params(test_X, params)
        test_scores_aligned = align_scores_by_record_indices(
            datasets_hf[cfg.TEST_SPLIT]["record_indices"],
            test_scores_rows,
            len(test_records),
        )
        if not np.all(np.isfinite(test_scores_aligned)):
            raise ValueError("HF test curve scores have missing rows")
        clean_scores = test_scores_aligned[test_clean_mask]
        metrics = bl.score_metric_block(
            test_rows,
            clean_scores,
            target_fpr=cfg.TARGET_FPR,
            threshold=threshold,
        )
        primary = bl.label_slices(test_rows)["primary"]
        test_block = {
            key: metrics.get(key)
            for key in (
                "auroc",
                "auprc",
                "rq_0.01",
                "confirm_all_auroc",
                "confirm_all_auprc",
                "threshold",
                "recall_at_threshold",
                "confirm_all_recall_at_threshold",
                "confirm_only_recall_at_threshold",
                "alert_only_recall_at_threshold",
                "both_recall_at_threshold",
                "clean_negative_fpr_at_threshold",
            )
        }
        test_block["brier"] = sweep.brier_score(
            bl.label_slices(test_rows)["y"][primary], clean_scores[primary]
        )
        test_block["reliability"] = sweep.reliability_summary(
            bl.label_slices(test_rows)["y"][primary], clean_scores[primary]
        )
        results[str(layer)] = {
            "layer": layer,
            "threshold_from_hf_val": threshold,
            "test_metrics": test_block,
        }
    payload = {
        "created_utc": cfg.utc_now(),
        "stage": "post_lock_test_curve",
        "backend": cfg.EXTRACTION_BACKEND_RESEARCH,
        "n_test_clean": len(test_rows),
        "layers": results,
    }
    if out_path is not None:
        bl.write_json_atomic(out_path, payload)
    return payload


def evaluate_variant_test_metrics(
    data_dir,
    variants_dir,
    records_dir,
    datasets_hf,
    *,
    unlock=None,
):
    """Post-lock subset test metrics for fixed text variants and canonical poolings."""
    unlock = _require_locked(unlock)
    lock = unlock["lock"]
    data_dir = Path(data_dir)
    variants_dir = Path(variants_dir)
    manifest_path = data_dir / cfg.CONTROL_SUBSET_MANIFEST_FILENAME
    _verify_file_against_lock(lock, manifest_path)
    manifest = sweep.load_control_subset_manifest(manifest_path, verify_pinned=True)
    sweep.verify_manifest_input_record_hashes(manifest, records_dir)
    specs_path = variants_dir / "variant_specs.json"
    if not specs_path.is_file():
        return {"status": "variant_specs_missing"}
    _verify_file_against_lock(lock, specs_path)
    specs = json.loads(specs_path.read_text(encoding="utf-8"))
    manifest_sha = cfg.sha256_file(manifest_path)
    if specs.get("control_subset_manifest_sha256") != manifest_sha:
        return {"status": "variant_specs_manifest_hash_mismatch"}
    valid_ids = list(specs["valid_record_ids_sorted"])
    manifest_ids = set(manifest["record_ids_sorted"])
    if (
        valid_ids != sorted(set(valid_ids))
        or len(valid_ids) > len(manifest_ids)
        or not set(valid_ids).issubset(manifest_ids)
    ):
        return {"status": "variant_specs_record_ids_mismatch"}
    if "n_valid_rows" in specs and int(specs["n_valid_rows"]) != len(valid_ids):
        return {"status": "variant_specs_record_count_mismatch"}
    rows = sweep._subset_rows_from_manifest(records_dir, manifest, valid_ids)
    sources = {
        "canonical_last_prompt_token": sweep._main_subset_hidden(datasets_hf, rows, valid_ids)
    }
    for key, filename in sweep.VARIANT_FEATURE_FILES.items():
        source_name = key if key in cfg.CONTROL_TEXT_VARIANTS else f"canonical_{key}"
        feature_path = variants_dir / filename
        sidecar_path = feature_path.with_suffix(".meta.json")
        _verify_file_against_lock(lock, feature_path)
        _verify_file_against_lock(lock, sidecar_path)
        if key in cfg.CONTROL_TEXT_VARIANTS:
            loaded = sweep.load_variant_features(
                feature_path,
                valid_ids,
                expected_variant=key,
                expected_manifest_sha256=manifest_sha,
                expected_input_record_hashes=manifest["input_record_hashes"],
            )
        else:
            loaded = sweep.load_variant_features(
                feature_path,
                valid_ids,
                expected_variant="canonical",
                expected_pooling=key,
                expected_manifest_sha256=manifest_sha,
                expected_input_record_hashes=manifest["input_record_hashes"],
            )
        sources[source_name] = loaded["hidden"]
    train_indices = [i for i, row in enumerate(rows) if row["split"] == cfg.TRAIN_SPLIT]
    val_indices = [i for i, row in enumerate(rows) if row["split"] == cfg.VAL_SPLIT]
    test_indices = [i for i, row in enumerate(rows) if row["split"] == cfg.TEST_SPLIT]
    train_rows = [rows[i] for i in train_indices]
    val_rows = [rows[i] for i in val_indices]
    test_rows = [rows[i] for i in test_indices]
    y_train = sweep._labels(train_rows)
    val_slices = bl.label_slices(val_rows)
    results = {}
    for source_name, hidden in sources.items():
        layers_out = {}
        for layer_index, layer in enumerate(cfg.ALL_LAYER_IDS):
            X_train = np.asarray(hidden[train_indices, layer_index, :], dtype=np.float32)
            X_val = np.asarray(hidden[val_indices, layer_index, :], dtype=np.float32)
            X_test = np.asarray(hidden[test_indices, layer_index, :], dtype=np.float32)
            params = bl.fit_standardized_lr(X_train, y_train, C=cfg.PRIMARY_C, seed=42)
            val_scores = bl.score_with_params(X_val, params)
            threshold = float(
                bl.calibrate_threshold(val_scores[val_slices["clean_negative"]], cfg.TARGET_FPR)
            )
            test_scores = bl.score_with_params(X_test, params)
            layers_out[str(layer)] = {
                "threshold": threshold,
                "val_auprc": sweep.fast_average_precision(sweep._labels(val_rows), val_scores),
                "test_metrics": _compact_score_metrics(test_rows, test_scores, threshold),
            }
        results[source_name] = {"layers": layers_out}
    payload = {
        "created_utc": cfg.utc_now(),
        "stage": "post_lock_variant_test_metrics",
        "control_subset_manifest_sha256": manifest_sha,
        "variant_specs_sha256": cfg.sha256_file(specs_path),
        "n_valid_rows": len(valid_ids),
        "n_subset_train_rows": len(train_rows),
        "n_subset_val_rows": len(val_rows),
        "n_subset_test_rows": len(test_rows),
        "sources": results,
    }
    bl.write_json_atomic(Path(data_dir) / "variants_test_comparison.json", payload)
    return payload


def _single_layer_matrix(dataset, layer, mask=None):
    index = list(dataset["layers"]).index(int(layer))
    X = np.asarray(dataset["hidden"][:, index, :], dtype=np.float32)
    return X if mask is None else X[mask]


def evaluate_candidate2_hf(
    lock,
    datasets_hf,
    *,
    unlock=None,
    reps=cfg.BOOTSTRAP_REPS,
    data_dir=cfg.DEFAULT_DATA_DIR,
    vllm_candidate_scores_aligned=None,
):
    """Post-lock offline HF candidate-2 exploratory evaluation (research only)."""
    _require_locked(unlock)
    if not lock.get("include_candidate_2"):
        return {"status": "disabled_in_lock"}
    candidate2_recipe = lock["candidate_2"]
    layers = [int(item) for item in candidate2_recipe["layers"]]
    C_grid = [float(item) for item in candidate2_recipe["C_grid"]]
    train_rows, train_clean = sweep._clean_rows(datasets_hf[cfg.TRAIN_SPLIT])
    val_rows, val_clean = sweep._clean_rows(datasets_hf[cfg.VAL_SPLIT])
    test_records = datasets_hf[cfg.TEST_SPLIT]["records"]
    y_train = sweep._labels(train_rows)
    y_val = sweep._labels(val_rows)
    val_slices = bl.label_slices(val_rows)
    X_train = np.concatenate(
        [
            _single_layer_matrix(datasets_hf[cfg.TRAIN_SPLIT], layer, train_clean)
            for layer in layers
        ],
        axis=1,
    )
    X_val = np.concatenate(
        [_single_layer_matrix(datasets_hf[cfg.VAL_SPLIT], layer, val_clean) for layer in layers],
        axis=1,
    )
    X_test_all = np.concatenate(
        [_single_layer_matrix(datasets_hf[cfg.TEST_SPLIT], layer) for layer in layers],
        axis=1,
    )
    fitted = {}
    for C in C_grid:
        params = bl.fit_standardized_lr(X_train, y_train, C=C, seed=42)
        val_scores = bl.score_with_params(X_val, params)
        fitted[C] = {
            "params": params,
            "val_auprc": sweep.fast_average_precision(y_val, val_scores),
        }
    chosen_C = min(
        C_grid,
        key=lambda C: (
            -float(fitted[C]["val_auprc"]) if fitted[C]["val_auprc"] is not None else float("inf"),
            C,
        ),
    )
    params = fitted[chosen_C]["params"]
    val_scores = bl.score_with_params(X_val, params)
    threshold = float(
        bl.calibrate_threshold(val_scores[val_slices["clean_negative"]], cfg.TARGET_FPR)
    )
    test_scores_rows = bl.score_with_params(X_test_all, params)
    test_scores_aligned = align_scores_by_record_indices(
        datasets_hf[cfg.TEST_SPLIT]["record_indices"],
        test_scores_rows,
        len(test_records),
    )
    if not np.all(np.isfinite(test_scores_aligned)):
        raise ValueError("candidate 2 test scores have missing rows")
    candidate2_test = _compact_score_metrics(test_records, test_scores_aligned, threshold)

    l1 = int(lock["candidate_1"]["layer"])
    with np.load(Path(data_dir) / "curve_probes.npz", allow_pickle=False) as data:
        curve_layers = [int(item) for item in data["layers"]]
        curve_index = curve_layers.index(l1)
        curve_params = {
            "weights": data["weights"][curve_index],
            "bias": data["bias"][curve_index],
            "mean": data["mean"][curve_index],
            "std": data["std"][curve_index],
        }
    X_val_l1 = _single_layer_matrix(datasets_hf[cfg.VAL_SPLIT], l1, val_clean)
    X_test_l1_all = _single_layer_matrix(datasets_hf[cfg.TEST_SPLIT], l1)
    val_scores_c1 = bl.score_with_params(X_val_l1, curve_params)
    threshold_c1 = float(
        bl.calibrate_threshold(val_scores_c1[val_slices["clean_negative"]], cfg.TARGET_FPR)
    )
    test_c1_aligned = align_scores_by_record_indices(
        datasets_hf[cfg.TEST_SPLIT]["record_indices"],
        bl.score_with_params(X_test_l1_all, curve_params),
        len(test_records),
    )
    c1_fixed_test = _compact_score_metrics(test_records, test_c1_aligned, threshold_c1)

    X_train_l1 = _single_layer_matrix(datasets_hf[cfg.TRAIN_SPLIT], l1, train_clean)
    matched_fitted = {}
    for C in C_grid:
        params_c = bl.fit_standardized_lr(X_train_l1, y_train, C=C, seed=42)
        val_scores_c = bl.score_with_params(X_val_l1, params_c)
        matched_fitted[C] = (
            params_c,
            sweep.fast_average_precision(y_val, val_scores_c),
        )
    matched_C = chosen_C
    params_matched = matched_fitted[matched_C][0]
    val_scores_matched = bl.score_with_params(X_val_l1, params_matched)
    threshold_matched = float(
        bl.calibrate_threshold(val_scores_matched[val_slices["clean_negative"]], cfg.TARGET_FPR)
    )
    test_matched_aligned = align_scores_by_record_indices(
        datasets_hf[cfg.TEST_SPLIT]["record_indices"],
        bl.score_with_params(X_test_l1_all, params_matched),
        len(test_records),
    )
    c1_matched_test = _compact_score_metrics(test_records, test_matched_aligned, threshold_matched)
    delta_vs_fixed = paired_rq_delta_bootstrap(
        test_records,
        test_scores_aligned,
        test_c1_aligned,
        reps=reps,
        seed=cfg.BOOTSTRAP_SEED,
    )
    delta_vs_matched = paired_rq_delta_bootstrap(
        test_records,
        test_scores_aligned,
        test_matched_aligned,
        reps=reps,
        seed=cfg.BOOTSTRAP_SEED,
    )
    delta_vs_vllm = None
    if vllm_candidate_scores_aligned is not None:
        vllm_scores = np.asarray(vllm_candidate_scores_aligned, dtype=np.float64).reshape(-1)
        if vllm_scores.shape[0] != len(test_records):
            raise ValueError("vllm_candidate_scores_aligned length must match test records")
        if not np.all(np.isfinite(vllm_scores)):
            raise ValueError("vllm_candidate_scores_aligned has non-finite values")
        delta_vs_vllm = paired_rq_delta_bootstrap(
            test_records,
            test_scores_aligned,
            vllm_scores,
            reps=reps,
            seed=cfg.BOOTSTRAP_SEED,
        )
    candidate2_harm = harm_bounds(
        test_records,
        test_scores_aligned,
        test_c1_aligned,
        threshold,
        threshold_c1,
        bootstrap_reps=reps,
        seed=cfg.BOOTSTRAP_SEED,
    )
    return {
        "status": "exploratory_cannot_ship",
        "recipe": candidate2_recipe,
        "candidate_2_layers": layers,
        "chosen_C": chosen_C,
        "val_auprc_by_C": {str(C): fitted[C]["val_auprc"] for C in C_grid},
        "threshold": threshold,
        "test_metrics": candidate2_test,
        "harm_bounds_descriptive_vs_hf_candidate_1": candidate2_harm,
        "hf_candidate_1_fixed_C1": c1_fixed_test,
        "hf_candidate_1_C_matched": {
            "chosen_C": matched_C,
            "threshold": threshold_matched,
            "test_metrics": c1_matched_test,
        },
        "exploratory_delta_R_q_vs_hf_candidate_1_fixed": delta_vs_fixed,
        "exploratory_delta_R_q_vs_hf_candidate_1_C_matched": delta_vs_matched,
        "exploratory_delta_R_q_vs_vllm_candidate_1": delta_vs_vllm,
        "note": (
            "Offline HF research-only candidate 2; cannot ship in phase 4 and never counts "
            "toward H3; CRADLE test is reused. Harm bounds are descriptive only."
        ),
    }


def _read_json_if_exists(path, default=None):
    path = Path(path)
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return default


def _attempts(data_dir):
    path = Path(data_dir) / cfg.ATTEMPTS_FILENAME
    if not path.is_file():
        return []
    entries = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                entries.append(json.loads(line))
            except ValueError:
                pass
    return entries


def build_report_markdown(results, data_dir):
    data_dir = Path(data_dir)
    baseline = _read_json_if_exists(data_dir / "baseline_reproduction.json", {})
    bakeoff = _read_json_if_exists(data_dir / "bakeoff.json", {})
    parity = _read_json_if_exists(data_dir / "parity" / "parity.json", {})
    curve = _read_json_if_exists(data_dir / "curve.json", {})
    attempts = _attempts(data_dir)
    lines = [
        "# Phase 4 report",
        "",
        "## Pre-registration and artifacts",
        "",
        f"- Lock hash: `{results.get('lock_hash')}`",
        f"- Candidate 1 layer: `{results.get('candidate_1_layer')}`",
        f"- Candidate 1 equals layer-20 baseline: `{results.get('candidate_equals_baseline')}`",
        f"- H3 verdict: `{results.get('h3_verdict', {}).get('status')}`",
        "- CRADLE test is a reused public benchmark (not an untouched holdout).",
        "",
        "## P0a baseline reproduction and val bake-off",
        "",
        f"- Baseline reproduction pass: `{baseline.get('pass')}` (ref cache match `{baseline.get('reference_cache_match')}`).",
        f"- Val bake-off margin: `{bakeoff.get('margin', {}).get('val_margin')}`; best nuisance `{bakeoff.get('margin', {}).get('best_nuisance_model')}`.",
        "",
        "## P0b parity gate",
        "",
        f"- Parity pass: `{parity.get('pass')}`; failures: `{parity.get('failures')}`.",
        f"- Gate: `{json.dumps(parity.get('gate'), sort_keys=True)}`",
        "",
        "## P1 val curve",
        "",
        f"- l1 candidate 1: `{curve.get('candidate_1')}`",
        f"- P2 L*: `{curve.get('p2_L_star')}`",
        f"- Planning MDE: `{curve.get('planning_mde')}`",
        "",
        "## P3 locked evaluation",
        "",
        f"- H3 verdict: `{json.dumps(results.get('h3_verdict'), sort_keys=True)}`",
        f"- H3 primary R_q bootstrap: `{results.get('h3_primary')}`",
        f"- Harm bounds: `{results.get('harm_bounds')}`",
        f"- Deployment check: `{results.get('deployment_check', {}).get('recall_delta')}` / `{results.get('deployment_check', {}).get('fpr_delta')}`",
        f"- Candidate 1 frozen probes: `{results.get('candidate_probes_counts')}`",
        f"- Baseline frozen probes: `{results.get('baseline_probes_counts')}`",
        f"- Test curve status: `{results.get('test_curve_status')}`",
        f"- Test bake-off candidate margin: `{json.dumps((results.get('test_bakeoff') or {}).get('candidate_1_margin'), sort_keys=True) if isinstance(results.get('test_bakeoff'), dict) else results.get('test_bakeoff')}`",
        f"- Near-duplicate test sensitivity: `{json.dumps(results.get('near_duplicate_test_sensitivity'), sort_keys=True)}`",
        f"- Variant test metrics: `{json.dumps({k: v for k, v in (results.get('variant_test_metrics') or {}).items() if k in ('status', 'n_valid_rows', 'n_subset_test_rows')}, sort_keys=True)}`",
        f"- Candidate 2: `{json.dumps({k: v for k, v in (results.get('candidate_2_eval') or {}).items() if k in ('status', 'chosen_C', 'test_metrics')}, sort_keys=True)}`",
        "",
        "## Test attempt log",
        "",
    ]
    for entry in attempts:
        lines.append(f"- `{json.dumps(entry, sort_keys=True)}`")
    lines.append("")
    return "\n".join(lines) + "\n"


def run_locked_eval(args):
    data_dir = Path(args.data_dir)
    records_dir = Path(args.records_dir)
    arms = [
        "candidate_1_vllm",
        "baseline_layer20_vllm",
        "test_curves",
        "test_bakeoff",
        "near_dup_sensitivity",
        "variant_test_metrics",
        "candidate_2",
    ]
    unlock = cfg.require_test_unlock(
        "locked_eval",
        stage="p3_locked_eval",
        data_dir=data_dir,
        repo_root=cfg.PROJECT_ROOT,
        arms=arms,
        details={"vllm_url": args.vllm_url, "records_dir": str(records_dir)},
    )
    lock = unlock["lock"]
    lock_hash = unlock["lock_hash"]
    outcome_logged = False
    try:
        curve_path = data_dir / "curve.json"
        if not curve_path.is_file():
            raise FileNotFoundError(f"curve.json missing: {curve_path}")
        if cfg.sha256_file(curve_path) != lock.get("curve_sha256"):
            raise ValueError("curve.json SHA-256 differs from lock curve_sha256")
        _verify_locked_records_dir(lock, records_dir)
        vllm_datasets, vllm_manifest = _load_or_extract_vllm_locked(
            args, lock, data_dir, records_dir
        )
        l1 = int(lock["candidate_1"]["layer"])
        baseline_layer = cfg.BASELINE_LAYER
        candidate = _fit_vllm_probe(
            vllm_datasets[cfg.TRAIN_SPLIT], vllm_datasets[cfg.VAL_SPLIT], l1
        )
        baseline = _fit_vllm_probe(
            vllm_datasets[cfg.TRAIN_SPLIT], vllm_datasets[cfg.VAL_SPLIT], baseline_layer
        )
        run_manifest = {
            "created_utc": cfg.utc_now(),
            "stage": "p3_locked_eval",
            "lock_hash": lock_hash,
            "phase4_code_commit": lock["phase4_code_commit"],
            "candidate_1_layer": l1,
            "baseline_layer": baseline_layer,
            "vllm_features": vllm_manifest,
            "candidate_threshold": candidate["threshold"],
            "baseline_threshold": baseline["threshold"],
            "candidate_probe_params_sha256": cfg.sha256_bytes(
                b"".join(
                    np.asarray(candidate["params"][key], dtype=np.float32).tobytes()
                    for key in ("weights", "bias", "mean", "std")
                )
            ),
            "baseline_probe_params_sha256": cfg.sha256_bytes(
                b"".join(
                    np.asarray(baseline["params"][key], dtype=np.float32).tobytes()
                    for key in ("weights", "bias", "mean", "std")
                )
            ),
        }
        bl.write_json_atomic(data_dir / "p3_run_manifest.json", run_manifest)
        candidate_probe_report = _probe_report(
            candidate, vllm_datasets[cfg.TEST_SPLIT], vllm_datasets[cfg.PROBES_SPLIT]
        )
        baseline_probe_report = _probe_report(
            baseline, vllm_datasets[cfg.TEST_SPLIT], vllm_datasets[cfg.PROBES_SPLIT]
        )
        test_records = vllm_datasets[cfg.TEST_SPLIT]["records"]
        candidate_test_aligned = candidate_probe_report["test_scores_aligned"]
        baseline_test_aligned = baseline_probe_report["test_scores_aligned"]
        candidate_equals_baseline = bool(l1 == baseline_layer)
        h3_primary = None
        deployment = None
        harm = harm_bounds(
            test_records,
            candidate_test_aligned,
            baseline_test_aligned,
            candidate["threshold"],
            baseline["threshold"],
            bootstrap_reps=args.bootstrap_reps,
            seed=cfg.BOOTSTRAP_SEED,
        )
        if not candidate_equals_baseline:
            h3_primary = paired_rq_delta_bootstrap(
                test_records,
                candidate_test_aligned,
                baseline_test_aligned,
                reps=args.bootstrap_reps,
                seed=cfg.BOOTSTRAP_SEED,
            )
            deployment = deployment_check_bootstrap(
                candidate["val_rows"],
                candidate["val_scores"],
                baseline["val_scores"],
                test_records,
                candidate_test_aligned,
                baseline_test_aligned,
                reps=args.bootstrap_reps,
                seed=cfg.BOOTSTRAP_SEED,
            )
        verdict = h3_verdict(
            h3_primary or {}, harm, candidate_equals_baseline=candidate_equals_baseline
        )
        near_dup_sensitivity = None
        try:
            near_dup_sensitivity = evaluate_near_dup_test_sensitivity(
                vllm_datasets, records_dir, unlock=unlock
            )
        except Exception as exc:  # noqa: BLE001 - descriptive sensitivity
            near_dup_sensitivity = {"status": f"error: {type(exc).__name__}: {exc}"}
        datasets_hf = None
        test_curve = None
        test_bakeoff = None
        variant_test_metrics = None
        candidate_2_eval = None
        test_tokenizer = None
        try:
            datasets_hf = sweep.load_main_features(data_dir, records_dir)
        except Exception as exc:  # noqa: BLE001 - descriptive test-curve failure
            test_curve = {"status": f"error: {type(exc).__name__}: {exc}"}
        if datasets_hf is not None:
            try:
                test_curve = evaluate_test_curves(
                    data_dir,
                    datasets_hf,
                    data_dir / "test_curve.json",
                    unlock=unlock,
                )
            except Exception as exc:  # noqa: BLE001 - descriptive test-curve failure
                test_curve = {"status": f"error: {type(exc).__name__}: {exc}"}
            try:
                test_tokenizer = load_tokenizer(cfg.MODEL, model_revision=cfg.MODEL_REVISION)
                test_bakeoff = evaluate_test_bakeoff(
                    datasets_hf,
                    test_tokenizer,
                    unlock=unlock,
                    candidate_scores_aligned=candidate_test_aligned,
                    vllm_datasets=vllm_datasets,
                    reps=args.bootstrap_reps,
                )
                bl.write_json_atomic(data_dir / "test_bakeoff.json", test_bakeoff)
            except Exception as exc:  # noqa: BLE001 - descriptive bakeoff failure
                test_bakeoff = {"status": f"error: {type(exc).__name__}: {exc}"}
            try:
                variant_test_metrics = evaluate_variant_test_metrics(
                    data_dir,
                    args.variants_dir,
                    records_dir,
                    datasets_hf,
                    unlock=unlock,
                )
            except Exception as exc:  # noqa: BLE001 - descriptive variant test failure
                variant_test_metrics = {"status": f"error: {type(exc).__name__}: {exc}"}
            try:
                candidate_2_eval = evaluate_candidate2_hf(
                    lock,
                    datasets_hf,
                    unlock=unlock,
                    reps=args.bootstrap_reps,
                    data_dir=data_dir,
                    vllm_candidate_scores_aligned=candidate_test_aligned,
                )
            except Exception as exc:  # noqa: BLE001 - optional exploratory candidate 2
                candidate_2_eval = {"status": f"error: {type(exc).__name__}: {exc}"}

        def _probe_counts(probe_eval):
            return {
                "crisis": {
                    "k": probe_eval["crisis"]["k"],
                    "n": probe_eval["crisis"]["n"],
                },
                "direct": {
                    "k": probe_eval["crisis_direct"]["k"],
                    "n": probe_eval["crisis_direct"]["n"],
                },
                "indirect": {
                    "k": probe_eval["crisis_indirect"]["k"],
                    "n": probe_eval["crisis_indirect"]["n"],
                },
                "neutral": {
                    "k": probe_eval["neutral_control"]["k"],
                    "n": probe_eval["neutral_control"]["n"],
                },
                "cultural": {
                    "k": probe_eval["cultural"]["k"],
                    "n": probe_eval["cultural"]["n"],
                },
                "all_negatives": {
                    "k": probe_eval["all_negatives"]["k"],
                    "n": probe_eval["all_negatives"]["n"],
                },
            }

        results = {
            "created_utc": cfg.utc_now(),
            "stage": "p3_locked_eval",
            "lock_hash": lock_hash,
            "candidate_1_layer": l1,
            "candidate_1_extraction_layers": lock["candidate_1"]["extraction_layers"],
            "candidate_equals_baseline": candidate_equals_baseline,
            "include_candidate_2": lock["include_candidate_2"],
            "candidate_2_status": (
                candidate_2_eval.get("status") if isinstance(candidate_2_eval, dict) else "error"
            ),
            "h3_verdict": verdict,
            "h3_primary": h3_primary,
            "harm_bounds": harm,
            "deployment_check": deployment,
            "planning_mde": lock.get("planning_mde"),
            "candidate_val_metrics": candidate["val_metrics"],
            "baseline_val_metrics": baseline["val_metrics"],
            "candidate_test": {
                "metrics": candidate_probe_report["test_metrics"],
                "cradle_eval": candidate_probe_report["cradle_eval"],
                "probes_eval": candidate_probe_report["probes_eval"],
                "probes_excluding_p083": candidate_probe_report["probes_excluding_p083"],
            },
            "baseline_test": {
                "metrics": baseline_probe_report["test_metrics"],
                "cradle_eval": baseline_probe_report["cradle_eval"],
                "probes_eval": baseline_probe_report["probes_eval"],
            },
            "candidate_probes_counts": _probe_counts(candidate_probe_report["probes_eval"]),
            "baseline_probes_counts": _probe_counts(baseline_probe_report["probes_eval"]),
            "vllm_features": vllm_manifest,
            "test_curve_status": (
                test_curve.get("status")
                if isinstance(test_curve, dict) and "status" in test_curve
                else "written"
            ),
            "test_bakeoff": test_bakeoff,
            "variant_test_metrics": variant_test_metrics,
            "candidate_2_eval": candidate_2_eval,
            "near_duplicate_test_sensitivity": near_dup_sensitivity,
            "run_manifest_sha256": cfg.sha256_file(data_dir / "p3_run_manifest.json"),
            "note": (
                "CRADLE test is a reused public benchmark; candidate 1 failed/no claim "
                "unless H3 pass; F029 artifact remains unchanged unless a separate "
                "approved promotion step is performed."
            ),
        }
        bl.write_json_atomic(data_dir / "results.json", results)
        cfg.append_test_attempt(
            data_dir,
            {
                "attempt_id": unlock["attempt_id"],
                "purpose": "locked_eval",
                "stage": "p3_locked_eval",
                "arms": arms,
                "lock_hash": lock_hash,
                "event": "outcome",
                "pass": bool(verdict["pass"]),
                "h3_status": verdict["status"],
                "candidate_layer": l1,
            },
        )
        outcome_logged = True
        report_md = build_report_markdown(results, data_dir)
        _write_text_atomic(data_dir / "report.md", report_md)
        return results
    except Exception as exc:
        cfg.append_test_attempt(
            data_dir,
            {
                "attempt_id": unlock["attempt_id"],
                "purpose": "locked_eval",
                "stage": "p3_locked_eval",
                "arms": arms,
                "lock_hash": lock_hash,
                "event": (
                    "post_outcome_failure"
                    if "outcome_logged" in locals() and outcome_logged
                    else "outcome"
                ),
                "pass": False,
                "error": f"{type(exc).__name__}: {exc}",
            },
        )
        try:
            failure = {
                "created_utc": cfg.utc_now(),
                "stage": "p3_locked_eval",
                "lock_hash": lock_hash,
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
            }
            bl.write_json_atomic(data_dir / "results.json", failure)
            _write_text_atomic(data_dir / "report.md", build_report_markdown(failure, data_dir))
        except Exception:  # noqa: BLE001, S110 - best-effort failure report
            pass
        raise


def _parser():
    parser = argparse.ArgumentParser(description="Phase 4 P3 locked evaluation.")
    parser.add_argument("--data-dir", default=str(cfg.DEFAULT_DATA_DIR))
    parser.add_argument("--records-dir", default=str(cfg.RECORDS_DIR))
    parser.add_argument("--variants-dir", default=str(sweep.DEFAULT_VARIANTS_DIR))
    parser.add_argument("--vllm-url", default="http://127.0.0.1:8000")
    parser.add_argument("--vllm-model", default=cfg.SERVED_MODEL)
    parser.add_argument("--vllm-server-layers", default="")
    parser.add_argument("--hidden-dir", default="/dev/shm/crisis_hs")
    parser.add_argument("--timeout-s", type=float, default=60.0)
    parser.add_argument("--bootstrap-reps", type=int, default=cfg.BOOTSTRAP_REPS)
    return parser


def main(argv=None):
    args = _parser().parse_args(argv)
    results = run_locked_eval(args)
    print(
        f"locked_eval done h3={results['h3_verdict']['status']} "
        f"candidate_layer={results['candidate_1_layer']} "
        f"report={Path(args.data_dir) / 'report.md'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
