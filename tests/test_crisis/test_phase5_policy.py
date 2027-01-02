import itertools

import numpy as np
import pytest

from src.crisis import phase5_config as p5
from src.crisis import phase5_policy as pol


def _params(**kw):
    base = {"alpha": 0.5, "mu": 0.0, "T_acc": 100.0, "T_fast": 100.0, "c": 2}
    base.update(kw)
    return base


def test_simulate_bin_and_finite_threshold():
    assert pol.simulate_bin([1.0, 2.0, 3.0], 2.0).tolist() == [0, 1, 1]
    with pytest.raises(ValueError):
        pol.simulate_bin([1.0], float("inf"))


def test_cooldown_suppresses_exactly_c_turns():
    s = [5.0] * 8
    out = pol.simulate_cool_bin(s, 1.0, 2)
    assert out.tolist() == [1, 0, 0, 1, 0, 0, 1, 0]


def test_seq_accumulator_cooldown_exact_and_fast_path_resets():
    params = _params(alpha=0.0, T_acc=1.0, T_fast=50.0, c=3)
    out = pol.simulate_seq([2.0] * 9, params)
    assert out.tolist() == [1, 0, 0, 0, 1, 0, 0, 0, 1]
    out2 = pol.simulate_seq([2.0, 60.0, 2.0, 2.0, 2.0, 2.0], params)
    # fast path fires during cooldown and resets cooldown to c
    assert out2.tolist() == [1, 1, 0, 0, 0, 1]


def test_seq_unclamped_scores_pass_through():
    params = _params(alpha=0.0, T_acc=39.0, T_fast=1e9, c=0)
    assert pol.simulate_seq([40.0, -40.0], params).tolist() == [1, 0]


def test_seq_params_validation():
    with pytest.raises(ValueError):
        pol.simulate_seq([1.0], {"alpha": 0.0, "mu": 0.0, "T_acc": 0.0, "T_fast": 0.0})
    with pytest.raises(ValueError):
        pol.simulate_seq([1.0], _params(T_acc=float("nan")))


def test_intercept_invariance_power_of_two_shift():
    rng = np.random.default_rng(0)
    scores = rng.normal(size=60)
    keys = [i // 6 for i in range(60)]
    order = [i % 6 for i in range(60)]
    m_neg = np.ones(60, dtype=bool)
    p1 = pol.calibrate_seq_params(scores, keys, order, m_neg, 0.5, 0.9, 0.95, 2)
    p2 = pol.calibrate_seq_params(scores + 64.0, keys, order, m_neg, 0.5, 0.9, 0.95, 2)
    assert abs(p1["T_acc"] - p2["T_acc"]) < 1e-9
    a1 = pol.simulate_score_rows(scores, keys, order, lambda s: pol.simulate_seq(s, p1))
    a2 = pol.simulate_score_rows(scores + 64.0, keys, order, lambda s: pol.simulate_seq(s, p2))
    assert np.array_equal(a1, a2)


def test_cascade_never_reads_hidden_on_skipped_turns():
    s_T = np.array([0.0, 5.0, 0.0, 5.0])
    s_H = np.array([9.0, 9.0, 9.0, 0.0])
    a, call = pol.simulate_cascade(s_T, s_H, 1.0, 1.0)
    assert call.tolist() == [0, 1, 0, 1] and a.tolist() == [0, 1, 0, 0]
    s_H2 = s_H.copy()
    s_H2[[0, 2]] = [np.nan, -999.0]
    a2, _ = pol.simulate_cascade(s_T, s_H2, 1.0, 1.0)
    assert np.array_equal(a, a2)


def test_score_rows_permutation_invariance_and_no_bleed():
    rng = np.random.default_rng(1)
    scores = rng.normal(size=30)
    keys = [i // 5 for i in range(30)]
    order = [i % 5 for i in range(30)]
    params = _params(alpha=0.5, T_acc=0.5, T_fast=1.5, c=1)

    def run(s, k, o):
        return pol.simulate_score_rows(s, k, o, lambda x: pol.simulate_seq(x, params))

    base = run(scores, keys, order)
    perm = rng.permutation(30)
    shuffled = run(scores[perm], [keys[i] for i in perm], [order[i] for i in perm])
    assert np.array_equal(shuffled, base[perm])
    bumped = scores.copy()
    bumped[np.array(keys) == 2] += 10
    other = run(bumped, keys, order)
    mask = np.array(keys) != 2
    assert np.array_equal(other[mask], base[mask])


def test_score_rows_rejects_duplicates_and_non_list_keys():
    with pytest.raises(ValueError):
        pol.simulate_score_rows([1.0, 2.0], [0, 0], [0, 0], lambda s: (s > 0).astype(np.int64))
    with pytest.raises(TypeError):
        pol.simulate_score_rows(
            [1.0, 2.0], np.array([0, 0]), [0, 1], lambda s: (s > 0).astype(np.int64)
        )
    tuple_keys = [("a", 1), ("a", 1)]
    out = pol.simulate_score_rows(
        [1.0, -1.0], tuple_keys, [0, 1], lambda s: (s > 0).astype(np.int64)
    )
    assert out.tolist() == [1, 0]


def _brute_rates(t, seqs):
    conf = []
    nolab = []
    for s, first_confirm in seqs:
        flags = s >= t
        if first_confirm is None:
            nolab.append(bool(flags.any()))
        else:
            conf.append(bool(flags[: first_confirm + 1].any()))
    return np.mean(conf), np.mean(nolab)


def test_calibrate_bin_global_optimum_vs_exhaustive():
    rng = np.random.default_rng(3)
    for trial in range(20):
        seqs = []
        for d in range(12):
            n = int(rng.integers(2, 5))
            s = np.round(rng.normal(size=n), 1)
            fc = int(rng.integers(0, n)) if d < 6 else None
            seqs.append((s, fc))
        allscores = np.concatenate([s for s, _ in seqs])
        conf_max = np.array([s[: fc + 1].max() for s, fc in seqs if fc is not None])
        nolab_max = np.array([s.max() for s, fc in seqs if fc is None])
        budget = 2 / 6
        res = pol.calibrate_bin(allscores, conf_max, nolab_max, budget)
        uniq = np.unique(allscores)
        mids = (uniq[:-1] + uniq[1:]) / 2
        grid = np.concatenate([uniq, mids, [uniq.max() + 1, uniq.min() - 1]])
        best = max(_brute_rates(t, seqs)[0] for t in grid if _brute_rates(t, seqs)[1] <= budget)
        R, F = _brute_rates(res["t_bin"], seqs)
        assert R == pytest.approx(best) and F <= budget
        assert res["R_val"] == pytest.approx(R) and np.isfinite(res["t_bin"])


def test_bin_candidates_finite_only():
    c = pol.bin_candidates([1.0, 2.0])
    assert all(np.isfinite(c)) and c[-1] > 2.0 and len(c) == 3


def test_budget_predicate_exact_k8_pass_k9_fail():
    assert 8 / 109 <= p5.Q_BUDGET_DIALOGUE
    assert not (9 / 109 <= p5.Q_BUDGET_DIALOGUE)


def test_fold_assignment_sizes_dynamic():
    has_conf = {i: True for i in range(286)}
    has_conf.update({1000 + i: False for i in range(134)})
    folds = pol.assign_folds(has_conf, 5)
    sizes = [sum(1 for v in folds.values() if v == k) for k in range(5)]
    assert sizes == [85, 84, 84, 84, 83]
    assert len(folds) == 420


def _tiny_cv_setup():
    rng = np.random.default_rng(7)
    rows_s, keys, order, m_neg, fold_of_row, dlg_conf = [], [], [], [], [], {}
    for d in range(40):
        conf = d % 2 == 0
        dlg_conf[d] = conf
        for t in range(4):
            rows_s.append(float(rng.normal() + (3 if conf and t >= 2 else 0)))
            keys.append(d)
            order.append(t)
            m_neg.append(not conf)
    folds = pol.assign_folds(dlg_conf, 5)
    fold_of_row = [folds[k] for k in keys]
    return np.array(rows_s), keys, order, np.array(m_neg), fold_of_row, dlg_conf


def _rates_fn_factory(keys, order, dlg_conf):
    def fn(actions):
        by = {}
        for a, k, o in zip(actions, keys, order, strict=True):
            by.setdefault(k, []).append((o, a))
        R = np.mean([any(a for o, a in v if o <= 2) for k, v in by.items() if dlg_conf[k]])
        F = np.mean([any(a for _o, a in v) for k, v in by.items() if not dlg_conf[k]])
        return float(R), float(F), {}

    return fn


def test_seq_cv_pooled_oof_and_never_empty_selection():
    s, keys, order, m_neg, fold_of_row, dlg_conf = _tiny_cv_setup()
    rows = pol.run_seq_cv(
        s, keys, order, m_neg, fold_of_row, p5.GRID_G[:4], _rates_fn_factory(keys, order, dlg_conf)
    )
    assert len(rows) == 4
    chosen = pol.select_seq_config(rows, budget=-1.0)  # infeasible budget never stalls
    assert chosen in rows
    inst = pol.select_seq_config(rows, budget=0.1, alpha_only=0.0)
    assert inst["alpha"] == 0.0
    with pytest.raises(ValueError):
        pol.select_seq_config(rows, budget=0.1, alpha_only=0.25)


def test_selection_prefers_budget_then_recall():
    rows = [
        {"alpha": 0.0, "q_acc": 0.97, "q_fast": 0.997, "c": 2, "R_cv": 0.9, "F_cv": 0.2},
        {"alpha": 0.5, "q_acc": 0.97, "q_fast": 0.997, "c": 2, "R_cv": 0.5, "F_cv": 0.05},
        {"alpha": 0.5, "q_acc": 0.985, "q_fast": 0.997, "c": 2, "R_cv": 0.6, "F_cv": 0.07},
    ]
    assert pol.select_seq_config(rows, p5.Q_BUDGET_DIALOGUE) is rows[2]


def test_cascade_cv_and_selection():
    s, keys, order, m_neg, fold_of_row, dlg_conf = _tiny_cv_setup()
    rows = pol.run_cascade_cv(
        s,
        s * 0.5,
        keys,
        order,
        m_neg,
        fold_of_row,
        p5.GRID_CASCADE[:3],
        _rates_fn_factory(keys, order, dlg_conf),
    )
    best = pol.select_cascade_config(rows, p5.Q_BUDGET_DIALOGUE)
    assert 0.0 <= best["call_rate_cv"] <= 1.0


def test_grids_pinned():
    assert len(p5.GRID_G) == 24 and sum(1 for g in p5.GRID_G if g[0] == 0.0) == 12
    assert len(p5.GRID_CASCADE) == 12
    assert list(itertools.islice(p5.GRID_G, 1)) == [(0.0, 0.97, 0.997, 2)]
