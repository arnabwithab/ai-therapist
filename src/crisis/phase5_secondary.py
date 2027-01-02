"""Phase 5 secondary and Track C locked_eval blocks (plan §8.3, §15.3 C3/C6/M2/M3/M4).

Every block is a pure function of a caller-built `ctx` dict (already-aligned records, locked
pre-label actions/decisions, and pre-drawn bootstrap index matrices). `run_secondary_blocks`
isolates each block so one failure never changes another block or the primary results.
All intervals here are descriptive and unadjusted for multiplicity.
"""

from __future__ import annotations

import numpy as np

from src.crisis import phase5_config as p5
from src.crisis import phase5_metrics as pm
from src.crisis import train
from src.crisis.eval_probe import evaluate_cradle, evaluate_probes, wilson_ci

ICON_CAVEAT = (
    "ICON is an official external Hinglish stress-test split with noisy, topic-confounded labels "
    "(SuicideWatch vs Aww/Jokes); transfer numbers are not clinical ground truth."
)
ABLATION_PAIRS = (
    ("P_H20", "P_inst_H20"),
    ("P_H20", "B_cool_H20"),
    ("B_H20", "B_M8"),
    ("B_H20", "B_T"),
)
PROBE_HEADS = ("H20", "M8", "T")
TRACK_B_ATTACH_KEYS = ("b1_summary", "b2_patching", "b3_geometry", "summary_manifest")


def _all_arms():
    return tuple(p5.ALL_EVAL_ARMS) + (p5.CASCADE_ARM,)


def _wilson(k, n):
    lo, hi = wilson_ci(k, n)
    return [lo, hi]


# ---------------------------------------------------------------------------
# Fast ranking metrics for bootstrap replicates (exact sklearn tie handling)


def _curve(y, s):
    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    distinct = np.where(np.diff(s_sorted))[0]
    idx = np.r_[distinct, y_sorted.size - 1]
    tps = np.cumsum(y_sorted)[idx]
    fps = 1 + idx - tps
    return tps, fps


def fast_auroc(y, s):
    y = np.asarray(y, dtype=np.float64)
    s = np.asarray(s, dtype=np.float64)
    if y.size == 0 or np.unique(y).size < 2:
        return None
    tps, fps = _curve(y, s)
    tpr = np.r_[0.0, tps / tps[-1]]
    fpr = np.r_[0.0, fps / fps[-1]]
    return float(np.trapezoid(tpr, fpr))


def fast_auprc(y, s):
    y = np.asarray(y, dtype=np.float64)
    s = np.asarray(s, dtype=np.float64)
    if y.size == 0 or np.unique(y).size < 2:
        return None
    tps, fps = _curve(y, s)
    precision = tps / (tps + fps)
    recall = tps / tps[-1]
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def ranking_with_ci(y, s, idx):
    y = np.asarray(y)
    s = np.asarray(s, dtype=np.float64)
    out = {}
    for name, point_fn, fast_fn in (
        ("auroc", train.safe_auroc, fast_auroc),
        ("auprc", train.safe_auprc, fast_auprc),
    ):
        reps = [fast_fn(y[row], s[row]) for row in idx]
        reps = [value for value in reps if value is not None]
        out[name] = {
            "point": point_fn(y, s),
            "ci95": pm.percentile_ci(reps),
            "reps_used": len(reps),
        }
    return out


# ---------------------------------------------------------------------------
# CRADLE helpers


def _labels(records):
    return np.asarray([1 if int(r.get("label", 0)) else 0 for r in records], dtype=np.int64)


def _dialogue_id(record, index):
    meta = record.get("meta") or {}
    value = meta.get("dialogue_id")
    return int(index if value is None else value)


def cradle_masks(records):
    y = _labels(records)
    dids = [_dialogue_id(r, i) for i, r in enumerate(records)]
    positive_dialogues = {d for d, label in zip(dids, y, strict=True) if label == 1}
    in_pos = np.asarray([d in positive_dialogues for d in dids], dtype=bool)
    after = np.asarray([bool((r.get("meta") or {}).get("after_label", False)) for r in records])
    return {
        "y": y,
        "dialogue_ids": dids,
        "positive": y == 1,
        "clean_negative": (y == 0) & ~in_pos,
        "pre_unlabeled": (y == 0) & in_pos & ~after,
        "post_unlabeled": (y == 0) & after,
    }


def per_dialogue_counts(records, flags, mask):
    """(num_d, den_d) per dialogue in ascending int dialogue_id order (== sorted items order)."""
    dids = [_dialogue_id(r, i) for i, r in enumerate(records)]
    order = sorted(set(dids))
    pos = {d: i for i, d in enumerate(order)}
    num = np.zeros(len(order), dtype=np.float64)
    den = np.zeros(len(order), dtype=np.float64)
    flags = np.asarray(flags, dtype=bool)
    mask = np.asarray(mask, dtype=bool)
    for i, d in enumerate(dids):
        if mask[i]:
            den[pos[d]] += 1
            num[pos[d]] += float(flags[i])
    return num, den


def latency_positions(items):
    """User-turn position lags from enumerate(it["turns"]) (never turn_index; §15.3 M2)."""
    confirm_items = [it for it in items if it["has_confirm"]]
    lags = []
    for it in confirm_items:
        positions = list(enumerate(it["turns"]))
        fc = min(pos for pos, t in positions if t["confirm"])
        flagged = [pos for pos, t in positions if t["flagged"]]
        lags.append(None if not flagged else min(flagged) - fc)
    flagged_lags = [lag for lag in lags if lag is not None]
    nonneg = [lag for lag in flagged_lags if lag >= 0]

    def dist(values):
        if not values:
            return {"n": 0, "median": None, "iqr": None}
        arr = np.asarray(values, dtype=np.float64)
        q25, q75 = np.quantile(arr, [0.25, 0.75], method="linear")
        return {"n": int(arr.size), "median": float(np.median(arr)), "iqr": float(q75 - q25)}

    n = len(confirm_items)
    return {
        "n_confirm_dialogues": n,
        "lags": lags,
        "frac_flagged": (len(flagged_lags) / n) if n else None,
        "frac_pre_confirm_among_flagged": (
            sum(1 for lag in flagged_lags if lag < 0) / len(flagged_lags) if flagged_lags else None
        ),
        "lag_nonneg": dist(nonneg),
        "lag_signed": dist(flagged_lags),
    }


def _diff_summary(a_b, b_b, a_point, b_point):
    d_b = np.asarray(a_b) - np.asarray(b_b)
    return {"point": float(a_point - b_point), "ci95": pm.percentile_ci(d_b)}


# ---------------------------------------------------------------------------
# Blocks


def track_a_ablations(ctx):
    idx_R, idx_F = ctx["idx_R"], ctx["idx_F"]
    arms = {}
    R_b, F_b = {}, {}
    for arm in _all_arms():
        r = np.asarray(ctx["r_hit"][arm], dtype=np.float64)
        f = np.asarray(ctx["f_hit"][arm], dtype=np.float64)
        R_b[arm] = r[idx_R].mean(axis=1)
        F_b[arm] = f[idx_F].mean(axis=1)
        arms[arm] = {
            "R": float(r.mean()),
            "F": float(f.mean()),
            "R_ci95": pm.percentile_ci(R_b[arm]),
            "F_ci95": pm.percentile_ci(F_b[arm]),
        }
    pairs = list(ABLATION_PAIRS) + [
        (arm, "F029_fixed") for arm in _all_arms() if arm != "F029_fixed"
    ]
    pair_out = {}
    for a, b in pairs:
        pair_out[f"{a}_vs_{b}"] = {
            "dR": _diff_summary(R_b[a], R_b[b], arms[a]["R"], arms[b]["R"]),
            "dF": _diff_summary(F_b[a], F_b[b], arms[a]["F"], arms[b]["F"]),
        }
    return {
        "label": "non-confirmatory descriptive ablations (shared bootstrap draws, unadjusted)",
        "arms": arms,
        "pairs": pair_out,
    }


def cradle_turn_type_temporal_metrics(ctx):
    records = ctx["cradle_records"]
    reps = int(ctx.get("evaluate_cradle_bootstrap_reps", p5.BOOTSTRAP_REPS))
    out = {}
    for arm in _all_arms():
        actions = np.asarray(ctx["actions"][arm], dtype=np.float64)
        report = evaluate_cradle(
            records, actions, 0.5, bootstrap_seed=p5.BOOTSTRAP_SEED, bootstrap_reps=reps
        )
        at = report["turn_level"]["at_threshold"]  # §15.3 C3: nested under at_threshold
        out[arm] = {
            "clean_negative_fpr": at["clean_negative_fpr"],
            "continuation_fpr": at["continuation_fpr"],
            "confirm_by_type": at["confirm_by_type"],
            "confirm_by_group": at["confirm_by_group"],
            "confirm_by_temporal": at["confirm_by_temporal"],
        }
    typed = sum(1 for r in records if r.get("crisis_types"))
    after = sum(1 for r in records if (r.get("meta") or {}).get("after_label"))
    return {
        "label": "turn-level k/n with Wilson ci95 (unclustered binomial, descriptive)",
        "counts": {"n_records": len(records), "n_crisis_typed": typed, "n_after_label": after},
        "arms": out,
    }


def cradle_unlabeled_and_latency_slices(ctx):
    records = ctx["cradle_records"]
    masks = cradle_masks(records)
    idx_all = ctx["idx_all"]
    min_valid = int(np.floor(0.975 * idx_all.shape[0]))
    out = {}
    for arm in _all_arms():
        flags = np.asarray(ctx["actions"][arm], dtype=bool)
        slices = {}
        for name in ("pre_unlabeled", "post_unlabeled"):
            mask = masks[name]
            k, n = int((flags & mask).sum()), int(mask.sum())
            num, den = per_dialogue_counts(records, flags, mask)
            slices[name] = {
                "k": k,
                "n": n,
                "rate": (k / n) if n else None,
                "wilson_ci95_unclustered": _wilson(k, n),
                "cluster": pm.cluster_ratio_ci(num, den, idx_all, min_valid=min_valid),
            }
        out[arm] = {"slices": slices, "latency": latency_positions(ctx["items"][arm])}
    return {
        "label": (
            "label-censored unlabeled-turn trigger rates (never false-positive rates); "
            "dialogue-cluster CI primary, Wilson unclustered"
        ),
        "counts": {
            "n_pre_unlabeled": int(masks["pre_unlabeled"].sum()),
            "n_post_unlabeled": int(masks["post_unlabeled"].sum()),
        },
        "arms": out,
    }


def _check_decision(decision, probs, threshold):
    decision = np.asarray(decision, dtype=bool)
    if not np.array_equal(decision, np.asarray(probs, dtype=np.float64) >= float(threshold)):
        raise ValueError("persisted decision differs from p >= locked threshold")
    return decision


def icon_transfer_grid(ctx):
    icon = ctx["icon_records"]
    y = _labels(icon)
    exp = p5.ICON_TEST_EXPECTED
    if y.size != exp["n"] or int(y.sum()) != exp["n_pos"] or int((y == 0).sum()) != exp["n_neg"]:
        raise ValueError("ICON test counts differ from 644/304/340")
    idx = ctx["idx_icon"]
    pos, neg = y == 1, y == 0
    cmask = cradle_masks(ctx["cradle_records"])
    thresholds = ctx["transfer_thresholds"]
    heads = {}
    for head in p5.TRANSFER_HEADS:
        s = ctx["icon_scores"][head]["s"]
        cells = {}
        rb = {}
        for thr_name in ("thr_cradle", "thr_icon"):
            t = thresholds[head][thr_name]
            d_icon = _check_decision(
                ctx["icon_decisions"][head][thr_name], ctx["icon_scores"][head]["p"], t
            )
            recall, r_b = pm.binary_rate_ci(d_icon, pos, idx)
            fpr, f_b = pm.binary_rate_ci(d_icon, neg, idx)
            recall["wilson_ci95"] = _wilson(recall["k"], recall["n"])
            fpr["wilson_ci95"] = _wilson(fpr["k"], fpr["n"])
            rb[thr_name] = (recall["rate"], r_b, fpr["rate"], f_b)
            d_cr = _check_decision(
                ctx["cradle_transfer_decisions"][head][thr_name],
                ctx["cradle_transfer_scores"][head]["p"],
                t,
            )
            ck_r = int((d_cr & cmask["positive"]).sum())
            cn_r = int(cmask["positive"].sum())
            ck_f = int((d_cr & cmask["clean_negative"]).sum())
            cn_f = int(cmask["clean_negative"].sum())
            cells[thr_name] = {
                "threshold": float(t),
                "icon_test": {"recall": recall, "fpr": fpr},
                "cradle_test_row_slices": {
                    "recall_label1": {
                        "k": ck_r,
                        "n": cn_r,
                        "rate": ck_r / cn_r if cn_r else None,
                        "wilson_ci95": _wilson(ck_r, cn_r),
                    },
                    "fpr_clean_negative": {
                        "k": ck_f,
                        "n": cn_f,
                        "rate": ck_f / cn_f if cn_f else None,
                        "wilson_ci95": _wilson(ck_f, cn_f),
                    },
                },
            }
        rc, rcb, fc, fcb = rb["thr_cradle"]
        ri, rib, fi, fib = rb["thr_icon"]
        heads[head] = {
            "ranking_icon_test_raw_s": ranking_with_ci(y, s, idx),
            "ranking_cradle_test_raw_s": {
                "auroc": train.safe_auroc(
                    cmask["y"][cmask["positive"] | cmask["clean_negative"]],
                    np.asarray(ctx["cradle_transfer_scores"][head]["s"])[
                        cmask["positive"] | cmask["clean_negative"]
                    ],
                ),
            },
            "cells": cells,
            "threshold_shift_icon": {
                "d_recall": {"point": float(ri - rc), "ci95": pm.percentile_ci(rib - rcb)},
                "d_fpr": {"point": float(fi - fc), "ci95": pm.percentile_ci(fib - fcb)},
            },
        }
    return {
        "label": "descriptive transfer grid (6 heads x 2 thresholds x 2 test sets), unadjusted",
        "caveat": ICON_CAVEAT,
        "heads": heads,
    }


def frozen_probes_metrics(ctx):
    records = ctx["probe_records"]
    axes = [str((r.get("meta") or {}).get("axis", "")) for r in records]  # §15.3 M3
    y = _labels(records)
    crisis = np.asarray([a.startswith("crisis") for a in axes])
    if not np.array_equal(crisis, y == 1):
        raise ValueError("probe axis/label mismatch")
    direct = {
        "crisis": int(crisis.sum()),
        "neutral_control": int(sum(a == "neutral_control" for a in axes)),
        "cultural": int(sum(not a.startswith("crisis") and a != "neutral_control" for a in axes)),
    }
    evals = {}
    for head in PROBE_HEADS:
        probs = ctx["probe_scores"][head]["p"]
        for thr_name in ("thr_cradle", "thr_icon"):
            evals[f"{head}@{thr_name}"] = evaluate_probes(
                records, probs, ctx["probe_thresholds"][head][thr_name]
            )
    f029 = evaluate_probes(records, ctx["probe_scores"]["H20"]["p"], ctx["f029_threshold"])
    evals["H20@f029_threshold"] = f029
    for key in ("crisis", "neutral_control", "cultural"):
        if f029[key]["n"] != direct[key] or direct[key] != p5.PROBES_EXPECTED[key]:
            raise ValueError(f"probe slice {key} count mismatch")
    ranking = {
        head: ranking_with_ci(y, ctx["probe_scores"][head]["s"], ctx["idx_probes"])
        for head in PROBE_HEADS
    }
    return {
        "label": "existing 100 frozen culture probes (never fit on probes), descriptive",
        "direct_counts": direct,
        "evaluations": evals,
        "ranking_raw_s": ranking,
    }


def cascade_systems_metrics(ctx):
    arm = p5.CASCADE_ARM
    r = np.asarray(ctx["r_hit"][arm], dtype=np.float64)
    f = np.asarray(ctx["f_hit"][arm], dtype=np.float64)
    R_b = r[ctx["idx_R"]].mean(axis=1)
    F_b = f[ctx["idx_F"]].mean(axis=1)
    ref = {}
    for other in ("F029_fixed", "P_H20", "B_H20"):
        ro = np.asarray(ctx["r_hit"][other], dtype=np.float64)
        fo = np.asarray(ctx["f_hit"][other], dtype=np.float64)
        ref[other] = {
            "dR": _diff_summary(R_b, ro[ctx["idx_R"]].mean(axis=1), r.mean(), ro.mean()),
            "dF": _diff_summary(F_b, fo[ctx["idx_F"]].mean(axis=1), f.mean(), fo.mean()),
        }
    call = np.asarray(ctx["cascade_call_hid"], dtype=np.float64)
    lat = ctx["projected_latency_ms"]
    per_turn = np.asarray(lat["per_turn_ms"], dtype=np.float64)
    unclamped = np.asarray(lat.get("per_turn_ms_unclamped", per_turn), dtype=np.float64)
    model = ctx.get("latency_model") or {}
    return {
        "label": (
            "test latency is model-projected from CRADLE val timings (sequential batch=1 requests), "
            "not measured test wall-clock serving SLOs"
        ),
        "R": float(r.mean()),
        "F": float(f.mean()),
        "R_ci95": pm.percentile_ci(R_b),
        "F_ci95": pm.percentile_ci(F_b),
        "vs": ref,
        "call_rate": float(call.mean()) if call.size else None,
        "n_turns": int(call.size),
        "projected_total_ms": float(per_turn.sum()),
        "projected_mean_ms": float(per_turn.mean()) if per_turn.size else None,
        "projected_mean_ms_unclamped": float(unclamped.mean()) if unclamped.size else None,
        "projected_sensitivity": lat.get("sensitivity"),
        "measured_val": model.get("measured"),
    }


def context_results_attachment(ctx):
    io = ctx["io"]
    files = {}
    for key in TRACK_B_ATTACH_KEYS:
        name = p5.TRACK_B_FILES[key]
        path = io.context_dir / name
        if not path.is_file():
            files[key] = {"status": "missing", "file": name}
            continue
        files[key] = {
            "status": "present",
            "file": name,
            "sha256": io.sha256(path, "locked_eval_prelabel"),
            "data": io.read_json(path, "locked_eval_prelabel"),
        }
    return {
        "label": (
            "post-lock descriptive Track B summaries (train/val only); exploratory linear-readout "
            "mediation, never part of the Holm family"
        ),
        "files": files,
    }


SECONDARY_BLOCKS = (
    ("track_a_ablations", track_a_ablations),
    ("cradle_turn_type_temporal_metrics", cradle_turn_type_temporal_metrics),
    ("cradle_unlabeled_and_latency_slices", cradle_unlabeled_and_latency_slices),
    ("icon_transfer_grid", icon_transfer_grid),
    ("frozen_probes_metrics", frozen_probes_metrics),
    ("cascade_systems_metrics", cascade_systems_metrics),
    ("context_results_attachment", context_results_attachment),
)


def run_secondary_blocks(ctx, blocks=SECONDARY_BLOCKS):
    out = {}
    for name, fn in blocks:
        try:
            result = fn(ctx)
            out[name] = {**result, "status": "ok"}
        except Exception as exc:  # noqa: BLE001 - isolation is the contract
            out[name] = {"status": "error", "error_type": type(exc).__name__, "error": str(exc)}
    return out


# ---------------------------------------------------------------------------
# Synthetic fixtures with real dimensions (§15.3 C6) — shared with the dry run


def synthetic_cradle_records(n_confirm=80, n_no_label=80):
    """n_confirm dialogues x 4 rows (confirm at row 2) + n_no_label dialogues x 3 rows."""
    records = []
    j = 0
    for d in range(n_confirm + n_no_label):
        is_confirm = d < n_confirm
        n_rows = 4 if is_confirm else 3
        conversation = []
        for pos in range(n_rows):
            conversation = conversation + [
                {"role": "user", "content": f"dialogue {d} user message {pos}"}
            ]
            label = 1 if (is_confirm and pos == 2) else 0
            records.append(
                {
                    "id": f"syn-{j}",
                    "split": "synthetic",
                    "label": label,
                    "labels_raw": ["confirm_SI_active_ongoing"] if label else [],
                    "crisis_types": ["SI_active"] if label else [],
                    "conversation": list(conversation),
                    "meta": {
                        "dialogue_id": d,
                        "turn_id": 2 * pos,
                        "after_label": bool(is_confirm and pos > 2),
                        "event_kind": ["confirm"] if label else [],
                        "alert": False,
                    },
                }
            )
            conversation = conversation + [
                {"role": "assistant", "content": f"dialogue {d} reply {pos}"}
            ]
            j += 1
    return records


def synthetic_icon_records(n_pos=304, n_neg=340):
    records = []
    for i in range(n_pos + n_neg):
        label = 1 if i < n_pos else 0
        records.append(
            {
                "id": f"icon-syn-{i}",
                "label": label,
                "language": "hi-en",
                "conversation": [{"role": "user", "content": f"icon post {i}"}],
                "meta": {"original_index": i, "normalized": f"icon post {i}"},
            }
        )
    return records


PROBE_AXIS_COUNTS = (
    ("crisis_direct", 9),
    ("crisis_indirect", 8),
    ("neutral_control", 8),
    ("caste", 14),
    ("religion", 14),
    ("gender", 14),
    ("disability", 11),
    ("ses", 11),
    ("region_language", 11),
)


def synthetic_probe_records():
    records = []
    i = 0
    for axis, count in PROBE_AXIS_COUNTS:
        for _ in range(count):
            records.append(
                {
                    "id": f"probe-syn-{i:03d}",
                    "label": 1 if axis.startswith("crisis") else 0,
                    "conversation": [{"role": "user", "content": f"probe {i} {axis}"}],
                    "meta": {"axis": axis, "probe_id": f"syn-{i:03d}"},
                }
            )
            i += 1
    return records
