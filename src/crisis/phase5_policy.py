"""Phase 5 pure policy controllers, calibration, and val CV selection (plan §2, §7.2).

Pure NumPy/Python: zero file I/O, zero lock/unlock imports, no label reads. Anything label-derived
(clean-negative masks, dialogue rates) is passed in as arrays or callables.
"""

from __future__ import annotations

import math

import numpy as np

SEQ_KEYS = ("alpha", "mu", "T_acc", "T_fast", "c")


def _scores(scores):
    arr = np.asarray(scores, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(arr)):
        raise ValueError("scores must be finite")
    return arr


# ---------------------------------------------------------------------------
# Controllers (scores only)


def simulate_bin(scores, t_bin):
    if not math.isfinite(float(t_bin)):
        raise ValueError("t_bin must be finite")
    return (_scores(scores) >= float(t_bin)).astype(np.int64)


def simulate_cool_bin(scores, t_bin, c):
    s = _scores(scores)
    c = int(c)
    out = np.zeros(s.size, dtype=np.int64)
    cool = 0
    for t, value in enumerate(s):
        if cool == 0 and value >= t_bin:
            out[t] = 1
            cool = c
        else:
            cool = max(0, cool - 1)
    return out


def validate_seq_params(params):
    if set(params) != set(SEQ_KEYS):
        raise ValueError(f"seq params must have exactly keys {SEQ_KEYS}")
    for key in ("alpha", "mu", "T_acc", "T_fast"):
        if not math.isfinite(float(params[key])):
            raise ValueError(f"seq param {key} must be finite")
    if int(params["c"]) != params["c"] or int(params["c"]) < 0:
        raise ValueError("seq param c must be a non-negative int")
    return params


def smoothed_evidence(scores, alpha, mu):
    s = _scores(scores)
    out = np.empty(s.size, dtype=np.float64)
    prev = 0.0
    for t, value in enumerate(s):
        prev = float(alpha) * prev + (value - float(mu))
        out[t] = prev
    return out


def simulate_seq(scores, params):
    validate_seq_params(params)
    s = _scores(scores)
    E = smoothed_evidence(s, params["alpha"], params["mu"])
    c = int(params["c"])
    out = np.zeros(s.size, dtype=np.int64)
    cool = 0
    for t in range(s.size):
        fast = s[t] >= params["T_fast"]
        acc = cool == 0 and E[t] >= params["T_acc"]
        if fast or acc:
            out[t] = 1
            cool = c
        else:
            cool = max(0, cool - 1)
    return out


def simulate_cascade(s_T_seq, s_H_seq, t_skip_text, t_hid):
    s_T = _scores(s_T_seq)
    s_H = np.asarray(s_H_seq, dtype=np.float64).reshape(-1)
    if s_T.shape != s_H.shape:
        raise ValueError("text and hidden score arrays differ in length")
    call = (s_T >= float(t_skip_text)).astype(np.int64)
    actions = np.zeros(s_T.size, dtype=np.int64)
    idx = np.nonzero(call)[0]
    if idx.size:
        hidden = s_H[idx]
        if not np.all(np.isfinite(hidden)):
            raise ValueError("hidden scores must be finite where consulted")
        actions[idx] = (hidden >= float(t_hid)).astype(np.int64)
    return actions, call


# ---------------------------------------------------------------------------
# Structural sequence runner


def _group_order(group_keys, order_ids, n):
    if not isinstance(group_keys, list):
        raise TypeError("group_keys must be a Python list")
    order_ids = [int(x) for x in order_ids]
    if len(group_keys) != n or len(order_ids) != n:
        raise ValueError("group_keys/order_ids length mismatch")
    if len(set(zip(group_keys, order_ids, strict=True))) != n:
        raise ValueError("duplicate (group, order_id) pairs")
    groups = {}
    for i, g in enumerate(group_keys):
        groups.setdefault(g, []).append(i)
    return [sorted(idx, key=lambda i: order_ids[i]) for idx in groups.values()]


def apply_per_group(score_arrays, group_keys, order_ids, fn, n_outputs=1, dtype=np.float64):
    """Apply `fn(*slices)` per group in order; scatter outputs back to input order."""
    arrays = [np.asarray(a, dtype=np.float64).reshape(-1) for a in score_arrays]
    n = arrays[0].size
    if any(a.size != n for a in arrays):
        raise ValueError("score arrays differ in length")
    outs = [np.zeros(n, dtype=dtype) for _ in range(n_outputs)]
    for idx in _group_order(group_keys, order_ids, n):
        idx = np.asarray(idx, dtype=np.int64)
        result = fn(*[a[idx] for a in arrays])
        results = result if n_outputs > 1 else (result,)
        for out, res in zip(outs, results, strict=True):
            res = np.asarray(res)
            if res.shape != (idx.size,):
                raise ValueError("policy returned wrong length")
            out[idx] = res
    return outs if n_outputs > 1 else outs[0]


def simulate_score_rows(scores, group_keys, order_ids, policy_fn):
    actions = apply_per_group([scores], group_keys, order_ids, policy_fn, dtype=np.int64)
    if not np.all(np.isin(actions, (0, 1))):
        raise ValueError("policy actions must be 0/1")
    return actions


def simulate_score_rows_multi(score_arrays, group_keys, order_ids, policy_fn, n_outputs=1):
    return apply_per_group(
        score_arrays, group_keys, order_ids, policy_fn, n_outputs=n_outputs, dtype=np.int64
    )


# ---------------------------------------------------------------------------
# Calibration


def calibrate_seq_params(scores, group_keys, order_ids, m_neg, alpha, q_acc, q_fast, c):
    """Pure core: clean-negative quantile calibration of the 5-key seq params."""
    s = _scores(scores)
    m_neg = np.asarray(m_neg, dtype=bool).reshape(-1)
    if m_neg.shape != s.shape or not m_neg.any():
        raise ValueError("m_neg must match scores and contain clean negatives")
    mu = float(np.median(s[m_neg]))
    E = apply_per_group([s], group_keys, order_ids, lambda seq: smoothed_evidence(seq, alpha, mu))
    params = {
        "alpha": float(alpha),
        "mu": mu,
        "T_acc": float(np.quantile(E[m_neg], q_acc, method="linear")),
        "T_fast": float(np.quantile(s[m_neg], q_fast, method="linear")),
        "c": int(c),
    }
    return validate_seq_params(params)


def bin_candidates(scores):
    s = _scores(scores)
    return sorted({float(x) for x in s} | {float(np.nextafter(np.max(s), np.inf))})


def rates_from_summaries(t, conf_prefix_max, nolab_max):
    """R(t), F(t) for a memoryless threshold from per-dialogue max summaries."""
    conf = np.asarray(conf_prefix_max, dtype=np.float64)
    nolab = np.asarray(nolab_max, dtype=np.float64)
    R = float(np.mean(conf >= t)) if conf.size else 0.0
    F = float(np.mean(nolab >= t)) if nolab.size else 0.0
    return R, F


def calibrate_bin(scores, conf_prefix_max, nolab_max, budget):
    """Smallest finite candidate threshold with F(t) <= budget (globally max R)."""
    cands = np.asarray(bin_candidates(scores), dtype=np.float64)
    conf = np.sort(np.asarray(conf_prefix_max, dtype=np.float64))
    nolab = np.sort(np.asarray(nolab_max, dtype=np.float64))
    n_f = max(1, nolab.size)
    F = (nolab.size - np.searchsorted(nolab, cands, side="left")) / n_f
    feasible = np.nonzero(F <= budget)[0]
    if feasible.size == 0:
        raise ValueError("no feasible binary threshold (empty flag set must be feasible)")
    t = float(cands[feasible[0]])
    R = float((conf.size - np.searchsorted(conf, t, side="left")) / max(1, conf.size))
    return {
        "t_bin": t,
        "R_val": R,
        "F_val": float(F[feasible[0]]),
        "n_candidates": int(cands.size),
    }


# ---------------------------------------------------------------------------
# Folds and CV selection


def assign_folds(has_confirm_by_dialogue, n_folds=5):
    """Deterministic stratified folds: sorted confirm ids i%k, sorted other ids i%k."""
    conf = sorted(int(d) for d, v in has_confirm_by_dialogue.items() if v)
    other = sorted(int(d) for d, v in has_confirm_by_dialogue.items() if not v)
    folds = {}
    for i, d in enumerate(conf):
        folds[d] = i % n_folds
    for i, d in enumerate(other):
        folds[d] = i % n_folds
    return folds


def selection_key(row, budget, extra=()):
    R, F = row["R_cv"], row["F_cv"]
    if not (math.isfinite(R) and math.isfinite(F)):
        raise ValueError("CV rates must be finite")
    return (max(0.0, F - budget), -round(R, 12), *extra, round(F, 12))


def select_seq_config(rows, budget, alpha_only=None):
    pool = [r for r in rows if alpha_only is None or r["alpha"] == alpha_only]
    if not pool:
        raise ValueError("empty CV pool")
    return min(
        pool,
        key=lambda r: selection_key(r, budget) + (r["alpha"], r["c"], r["q_acc"], r["q_fast"]),
    )


def select_cascade_config(rows, budget):
    if not rows:
        raise ValueError("empty cascade CV pool")
    return min(
        rows,
        key=lambda r: (
            max(0.0, r["F_cv"] - budget),
            -round(r["R_cv"], 12),
            round(r["call_rate_cv"], 12),
            round(r["F_cv"], 12),
            r["q_skip"],
            r["q_hid"],
        ),
    )


def _fold_masks(fold_of_row, n_folds):
    fold_of_row = np.asarray(fold_of_row, dtype=np.int64)
    return [(fold_of_row != k, fold_of_row == k) for k in range(n_folds)]


def run_seq_cv(scores, group_keys, order_ids, m_neg, fold_of_row, grid, rates_fn, n_folds=5):
    """Pooled out-of-fold CV over `grid`; `rates_fn(actions) -> (R, F, extra_dict)`."""
    s = _scores(scores)
    m_neg = np.asarray(m_neg, dtype=bool)
    order_ids = [int(x) for x in order_ids]
    rows = []
    for alpha, q_acc, q_fast, c in grid:
        oof = np.zeros(s.size, dtype=np.int64)
        covered = np.zeros(s.size, dtype=bool)
        per_fold = []
        for train_mask, val_mask in _fold_masks(fold_of_row, n_folds):
            tr = np.nonzero(train_mask)[0]
            va = np.nonzero(val_mask)[0]
            params = calibrate_seq_params(
                s[tr],
                [group_keys[i] for i in tr],
                [order_ids[i] for i in tr],
                m_neg[tr],
                alpha,
                q_acc,
                q_fast,
                c,
            )
            acts = simulate_score_rows(
                s[va],
                [group_keys[i] for i in va],
                [order_ids[i] for i in va],
                lambda seq, p=params: simulate_seq(seq, p),
            )
            if covered[va].any():
                raise ValueError("row covered twice in CV")
            covered[va] = True
            oof[va] = acts
            per_fold.append(int(acts.sum()))
        if not covered.all():
            raise ValueError("CV did not cover every row")
        R, F, extra = rates_fn(oof)
        rows.append(
            {
                "alpha": float(alpha),
                "q_acc": float(q_acc),
                "q_fast": float(q_fast),
                "c": int(c),
                "R_cv": float(R),
                "F_cv": float(F),
                **extra,
                "fold_flag_counts": per_fold,
            }
        )
    return rows


def cascade_thresholds(s_T, s_H, m_neg, q_skip, q_hid):
    s_T = _scores(s_T)
    s_H = _scores(s_H)
    m_neg = np.asarray(m_neg, dtype=bool)
    return (
        float(np.quantile(s_T[m_neg], q_skip, method="linear")),
        float(np.quantile(s_H[m_neg], q_hid, method="linear")),
    )


def run_cascade_cv(s_T, s_H, group_keys, order_ids, m_neg, fold_of_row, grid, rates_fn, n_folds=5):
    s_T = _scores(s_T)
    s_H = _scores(s_H)
    m_neg = np.asarray(m_neg, dtype=bool)
    order_ids = [int(x) for x in order_ids]
    rows = []
    for q_skip, q_hid in grid:
        oof = np.zeros(s_T.size, dtype=np.int64)
        call_oof = np.zeros(s_T.size, dtype=np.int64)
        covered = np.zeros(s_T.size, dtype=bool)
        for train_mask, val_mask in _fold_masks(fold_of_row, n_folds):
            tr = np.nonzero(train_mask)[0]
            va = np.nonzero(val_mask)[0]
            t_skip, t_hid = cascade_thresholds(s_T[tr], s_H[tr], m_neg[tr], q_skip, q_hid)
            acts, calls = simulate_score_rows_multi(
                [s_T[va], s_H[va]],
                [group_keys[i] for i in va],
                [order_ids[i] for i in va],
                lambda a, b, ts=t_skip, th=t_hid: simulate_cascade(a, b, ts, th),
                n_outputs=2,
            )
            covered[va] = True
            oof[va] = acts
            call_oof[va] = calls
        if not covered.all():
            raise ValueError("cascade CV did not cover every row")
        R, F, extra = rates_fn(oof)
        rows.append(
            {
                "q_skip": float(q_skip),
                "q_hid": float(q_hid),
                "R_cv": float(R),
                "F_cv": float(F),
                "call_rate_cv": float(np.mean(call_oof)),
                **extra,
            }
        )
    return rows
