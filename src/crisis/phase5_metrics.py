"""Phase 5 pure metrics: dialogue rates, bootstrap, IUT/Holm family, power, summaries, CKA.

Plan §2.5, §3, §4.4, §5.5, §6. Arrays and dicts in, arrays and dicts out: no file I/O.
"""

from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np

from src.crisis.eval_probe import group_dialogues

ND = NormalDist()


# ---------------------------------------------------------------------------
# Dialogue-level rates


def dialogue_items_and_rates(records, actions, *, require_rates=True):
    pseudo = np.asarray(actions, dtype=np.float64).reshape(-1)
    if pseudo.size != len(records):
        raise ValueError("actions length differs from records")
    if not np.all(np.isin(pseudo, (0.0, 1.0))):
        raise ValueError("actions must be 0/1")
    items = group_dialogues(records, pseudo, 0.5)
    keys = [int(it["dialogue_id"]) for it in items]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate dialogue ids")
    items = sorted(items, key=lambda it: int(it["dialogue_id"]))
    conf = [it for it in items if it["has_confirm"]]
    nolab = [it for it in items if not it["has_any_label"]]
    if require_rates and (not conf or not nolab):
        raise ValueError("need confirm and no-label dialogues for R/F")
    R = sum(bool(it["flagged_by_first_confirm"]) for it in conf) / len(conf) if conf else None
    F = sum(bool(it["flagged"]) for it in nolab) / len(nolab) if nolab else None
    return {
        "items": items,
        "R": R,
        "F": F,
        "n_confirm": len(conf),
        "n_no_label": len(nolab),
        "K_no_label": sum(bool(it["flagged"]) for it in nolab),
    }


def rates_fn_for(records):
    """Callable `(actions) -> (R, F, extra)` for policy CV."""

    def fn(actions):
        out = dialogue_items_and_rates(records, actions)
        return out["R"], out["F"], {"K_no_label": out["K_no_label"]}

    return fn


def dialogue_score_summaries(records, scores):
    """Per-dialogue max score up to first confirm (confirm dialogues) and overall (no-label)."""
    items = sorted(group_dialogues(records, scores, 0.0), key=lambda it: int(it["dialogue_id"]))
    conf, nolab = [], []
    for it in items:
        turns = it["turns"]
        if it["has_confirm"]:
            fc = it["first_confirm_turn_id"]
            conf.append(max(t["score"] for t in turns if t["turn_id"] <= fc))
        if not it["has_any_label"]:
            nolab.append(max(t["score"] for t in turns))
    return np.asarray(conf, dtype=np.float64), np.asarray(nolab, dtype=np.float64)


def hit_vectors(items):
    r_hit = np.asarray(
        [float(bool(it["flagged_by_first_confirm"])) for it in items if it["has_confirm"]]
    )
    f_hit = np.asarray([float(bool(it["flagged"])) for it in items if not it["has_any_label"]])
    all_hit = np.asarray([float(bool(it["flagged"])) for it in items])
    return r_hit, f_hit, all_hit


def draw_track_a_indices(n_R, n_F, n_all, reps=2000, seed=42):
    """Fixed draw order R, F, all from one generator (plan §3.2)."""
    rng = np.random.default_rng(seed)
    idx_R = rng.integers(0, n_R, size=(reps, n_R))
    idx_F = rng.integers(0, n_F, size=(reps, n_F))
    idx_all = rng.integers(0, n_all, size=(reps, n_all))
    return idx_R, idx_F, idx_all


def draw_row_indices(n, reps=2000, seed=62):
    return np.random.default_rng(seed).integers(0, n, size=(reps, n))


def percentile_ci(values):
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return [None, None]
    lo, hi = np.quantile(values, [0.025, 0.975], method="linear")
    return [float(lo), float(hi)]


# ---------------------------------------------------------------------------
# IUT p-values, intervals, Holm


def iut_pvalues(dR, se_R, dF, se_F, margin=0.02):
    for name, se in (("se_R", se_R), ("se_F", se_F)):
        if not (math.isfinite(se) and se >= 0):
            raise ValueError(f"{name} must be finite and >= 0")
    if se_R > 0:
        p_R = float(ND.cdf(-dR / se_R))
    else:
        p_R = 0.0 if dR > 0 else (0.5 if dR == 0 else 1.0)
    if se_F > 0:
        p_F = float(ND.cdf((dF - margin) / se_F))
    else:
        p_F = 0.0 if dF < margin else (0.5 if dF == margin else 1.0)
    return p_R, p_F, max(p_R, p_F)


def interval_bounds(dR, se_R, dF, se_F, alpha, margin=0.02):
    z = ND.inv_cdf(1.0 - alpha)
    low_R = dR - z * se_R
    up_F = dF + z * se_F
    return {
        "alpha": float(alpha),
        "z": float(z),
        "low_R": float(low_R),
        "up_F": float(up_F),
        "pass": bool(low_R > 0.0 and up_F < margin),
    }


def holm_step_down(p_gates, fixed_rank, family_alpha=0.05):
    """p_gates/fixed_rank: dict id -> value. Returns dict id -> Holm result."""
    m = len(p_gates)
    order = sorted(p_gates, key=lambda h: (p_gates[h], fixed_rank[h]))
    out = {}
    stopped = False
    for k, hid in enumerate(order, start=1):
        alpha_k = family_alpha / (m - k + 1)
        passed = (not stopped) and p_gates[hid] < alpha_k
        if not passed:
            stopped = True
        out[hid] = {
            "holm_rank": k,
            "alpha_threshold": alpha_k,
            "confirmatory_pass": bool(passed),
            "status": "confirmatory_pass" if passed else "confirmatory_hold_holm_stepdown",
        }
    return out


def evaluate_track_a(r_hit, f_hit, hypotheses, idx_R, idx_F, *, margin=0.02, family_alpha=0.05):
    """Shared-draw paired bootstrap IUT family. r_hit/f_hit: dict arm -> hit vector."""
    reps = idx_R.shape[0]
    R_b = {arm: v[idx_R].mean(axis=1) for arm, v in r_hit.items()}
    F_b = {arm: v[idx_F].mean(axis=1) for arm, v in f_hit.items()}
    arms = {}
    for arm in r_hit:
        arms[arm] = {
            "R": float(r_hit[arm].mean()),
            "F": float(f_hit[arm].mean()),
            "R_ci95": percentile_ci(R_b[arm]),
            "F_ci95": percentile_ci(F_b[arm]),
            "k_R": int(r_hit[arm].sum()),
            "n_R": int(r_hit[arm].size),
            "k_F": int(f_hit[arm].sum()),
            "n_F": int(f_hit[arm].size),
        }
    hyp = {}
    for hid, cand, ref, _rank in hypotheses:
        dR_b = R_b[cand] - R_b[ref]
        dF_b = F_b[cand] - F_b[ref]
        dR = arms[cand]["R"] - arms[ref]["R"]
        dF = arms[cand]["F"] - arms[ref]["F"]
        se_R = float(np.std(dR_b, ddof=1))
        se_F = float(np.std(dF_b, ddof=1))
        p_R, p_F, p_gate = iut_pvalues(dR, se_R, dF, se_F, margin)
        hyp[hid] = {
            "cand": cand,
            "ref": ref,
            "dR": float(dR),
            "dF": float(dF),
            "se_R": se_R,
            "se_F": se_F,
            "mc_se_of_boot_mean_R": se_R / math.sqrt(reps),
            "mc_se_of_boot_mean_F": se_F / math.sqrt(reps),
            "dR_ci95": percentile_ci(dR_b),
            "dF_ci95": percentile_ci(dF_b),
            "p_R": p_R,
            "p_F": p_F,
            "p_gate": p_gate,
            "reps_used": int(reps),
        }
    holm = holm_step_down(
        {h: hyp[h]["p_gate"] for h in hyp},
        {hid: rank for hid, _c, _r, rank in hypotheses},
        family_alpha,
    )
    for hid, res in holm.items():
        h = hyp[hid]
        bounds = interval_bounds(
            h["dR"], h["se_R"], h["dF"], h["se_F"], res["alpha_threshold"], margin
        )
        if bool(h["p_gate"] < res["alpha_threshold"]) != bounds["pass"]:
            raise AssertionError(f"p-value/interval equivalence broken for {hid}")
        h.update(res)
        h["interval"] = bounds
    return {"arms": arms, "hypotheses": hyp}


# ---------------------------------------------------------------------------
# Power planning (val only, non-gating)


def power_planning(
    dR_b_val,
    dF_b_val,
    m_R,
    m_F,
    n_R_val,
    n_F_val,
    *,
    n_R_test=420,
    n_F_test=160,
    n_mc=100_000,
    seed=123,
    margin=0.02,
):
    S = np.cov(np.stack([dR_b_val, dF_b_val], axis=0), ddof=1)
    if S.shape != (2, 2):
        raise ValueError("covariance must be 2x2")
    S_diag = np.diag(np.diag(S))
    scale = np.array([math.sqrt(n_R_val / n_R_test), math.sqrt(n_F_val / n_F_test)])
    S_test = (scale[:, None] * S_diag) * scale[None, :]
    se_R = float(math.sqrt(S_test[0, 0]))
    se_F = float(math.sqrt(S_test[1, 1]))
    z = ND.inv_cdf(0.975)
    points = [(dr, df) for dr in (0.08, 0.12, 0.16) for df in (min(0.0, m_F), 0.0)]
    points += [(0.0, min(0.0, m_F)), (max(0.12, m_R), margin)]
    labels = [f"design_{i}" for i in range(6)] + ["N1", "N2"]
    rows = []
    for i, (label, (dr, df)) in enumerate(zip(labels, points, strict=True)):
        rng = np.random.default_rng(seed + i)
        draws = rng.normal(loc=[dr, df], scale=[max(se_R, 0.0), max(se_F, 0.0)], size=(n_mc, 2))
        passed = (draws[:, 0] > z * se_R) & (draws[:, 1] < margin - z * se_F)
        rows.append(
            {"point": label, "dR_true": dr, "dF_true": df, "pass_prob": float(passed.mean())}
        )
    return {
        "label": "conservative constant-0.025 single-gate planning proxy (not exact Holm power)",
        "se_R_test": se_R,
        "se_F_test": se_F,
        "m_R_val": float(m_R),
        "m_F_val": float(m_F),
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# Descriptive summaries


def summarize_values(values, idx):
    v = np.asarray(values, dtype=np.float64)
    if idx.shape[0] < 2:
        raise ValueError("need bootstrap replicates")
    rep_mean = v[idx].mean(axis=1)
    rep_median = np.median(v[idx], axis=1)
    se_mean = float(np.std(rep_mean, ddof=1))
    return {
        "n": int(v.size),
        "mean": float(np.mean(v)),
        "median": float(np.median(v)),
        "mean_ci95": percentile_ci(rep_mean),
        "median_ci95": percentile_ci(rep_median),
        "se_mean": se_mean,
        "se_median": float(np.std(rep_median, ddof=1)),
        "mc_se_of_boot_mean": se_mean / math.sqrt(idx.shape[0]),
        "reps_used": int(idx.shape[0]),
    }


def trimmed_mean_10(values):
    v = np.sort(np.asarray(values, dtype=np.float64))
    trim = int(0.1 * v.size)
    core = v[trim : v.size - trim] if v.size - 2 * trim > 0 else v
    return float(np.mean(core))


def cluster_ratio_ci(num_d, den_d, idx_all, min_valid=1950):
    num_d = np.asarray(num_d, dtype=np.float64)
    den_d = np.asarray(den_d, dtype=np.float64)
    num_s = num_d[idx_all].sum(axis=1)
    den_s = den_d[idx_all].sum(axis=1)
    valid = den_s > 0
    reps = int(valid.sum())
    if reps < min_valid:
        raise ValueError(f"too few valid cluster replicates: {reps}")
    k, n = int(num_d.sum()), int(den_d.sum())
    return {
        "k": k,
        "n": n,
        "rate": (k / n) if n else None,
        "cluster_ci95": percentile_ci(num_s[valid] / den_s[valid]),
        "reps_used": reps,
    }


def binary_rate_ci(flags, mask, idx):
    flags = np.asarray(flags, dtype=bool)
    mask = np.asarray(mask, dtype=bool)
    num = (flags & mask)[idx].sum(axis=1)
    den = mask[idx].sum(axis=1)
    if not np.all(den > 0):
        raise ValueError("bootstrap replicate has an empty denominator")
    k, n = int((flags & mask).sum()), int(mask.sum())
    return {
        "k": k,
        "n": n,
        "rate": k / n if n else None,
        "ci95": percentile_ci(num / den),
    }, num / den


# ---------------------------------------------------------------------------
# Geometry


def participation_ratio(eigvals):
    lp = np.maximum(np.asarray(eigvals, dtype=np.float64), 0.0)
    total = lp.sum()
    if not total > 0:
        raise ValueError("eigenvalue mass must be positive")
    return float(total**2 / np.sum(lp**2))


def top_k_share(eigvals, k=10):
    lp = np.sort(np.maximum(np.asarray(eigvals, dtype=np.float64), 0.0))
    total = lp.sum()
    if not total > 0:
        raise ValueError("eigenvalue mass must be positive")
    return float(lp[-k:].sum() / total)


def cosine_or_none(a, b):
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return None
    return float(a @ b / (na * nb))


def linear_cka(X, Y, *, centered=False):
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    if not centered:
        X = X - X.mean(axis=0)
        Y = Y - Y.mean(axis=0)
    num = np.linalg.norm(Y.T @ X, "fro") ** 2
    den = math.sqrt(np.linalg.norm(X.T @ X, "fro") ** 2 * np.linalg.norm(Y.T @ Y, "fro") ** 2)
    if den == 0:
        return None
    return float(num / den)


def gram_cka(X, Y):
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    n = X.shape[0]
    H = np.eye(n) - np.ones((n, n)) / n
    K = H @ (X @ X.T) @ H
    L = H @ (Y @ Y.T) @ H
    return float(np.trace(K @ L) / math.sqrt(np.trace(K @ K) * np.trace(L @ L)))
