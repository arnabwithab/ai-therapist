import math

import numpy as np
import pytest

from src.crisis import phase5_config as p5
from src.crisis import phase5_metrics as pm
from src.crisis.eval_probe import evaluate_cradle


def _records():
    recs = []
    rid = 0
    for d in range(10):
        confirm = d < 6
        for t in range(4):
            is_conf = confirm and t == 2
            recs.append(
                {
                    "id": f"r{rid}",
                    "label": int(is_conf),
                    "labels_raw": ["confirm_SI_active_ongoing"] if is_conf else [],
                    "crisis_types": ["SI_active"] if is_conf else [],
                    "conversation": [{"role": "user", "content": f"m{rid}"}],
                    "meta": {"dialogue_id": 100 - d, "turn_id": 2 * t, "after_label": t > 2},
                }
            )
            rid += 1
    return recs


def test_dialogue_rates_parity_with_evaluate_cradle():
    recs = _records()
    rng = np.random.default_rng(0)
    for _ in range(5):
        actions = rng.integers(0, 2, size=len(recs))
        out = pm.dialogue_items_and_rates(recs, actions)
        ev = evaluate_cradle(recs, actions.astype(np.float64), 0.5, bootstrap_reps=10)
        assert out["R"] == pytest.approx(
            ev["dialogue_level"]["confirm_recall"]["recall"], abs=1e-12
        )
        assert out["F"] == pytest.approx(ev["dialogue_level"]["no_label_fpr"]["fpr"], abs=1e-12)
        ids = [int(it["dialogue_id"]) for it in out["items"]]
        assert ids == sorted(ids)


def test_dialogue_rates_rejects_non_binary():
    with pytest.raises(ValueError):
        pm.dialogue_items_and_rates(_records(), np.full(40, 0.5))


def test_score_summaries_match_rates():
    recs = _records()
    scores = np.random.default_rng(1).normal(size=len(recs))
    conf, nolab = pm.dialogue_score_summaries(recs, scores)
    t = 0.3
    out = pm.dialogue_items_and_rates(recs, (scores >= t).astype(int))
    assert np.mean(conf >= t) == pytest.approx(out["R"])
    assert np.mean(nolab >= t) == pytest.approx(out["F"])


def test_bootstrap_draw_order_fixed():
    a = pm.draw_track_a_indices(5, 4, 9, reps=3, seed=42)
    rng = np.random.default_rng(42)
    assert np.array_equal(a[0], rng.integers(0, 5, size=(3, 5)))
    assert np.array_equal(a[1], rng.integers(0, 4, size=(3, 4)))
    assert np.array_equal(a[2], rng.integers(0, 9, size=(3, 9)))


def test_multiplicity_mean_equals_bincount_weighting():
    v = np.random.default_rng(2).random(7)
    idx = np.random.default_rng(3).integers(0, 7, size=(4, 7))
    for b in range(4):
        w = np.bincount(idx[b], minlength=7)
        assert v[idx[b]].mean() == pytest.approx((w * v).sum() / 7)


def test_iut_interval_equivalence_random_and_boundaries():
    rng = np.random.default_rng(5)
    for _ in range(10000):
        dR, dF = rng.normal(0, 0.1), rng.normal(0, 0.03)
        se_R, se_F = abs(rng.normal(0, 0.05)), abs(rng.normal(0, 0.02))
        if rng.random() < 0.1:
            se_R = 0.0
        if rng.random() < 0.1:
            se_F = 0.0
        alpha = float(rng.choice([0.05 / 3, 0.025, 0.05]))
        _, _, p_gate = pm.iut_pvalues(dR, se_R, dF, se_F)
        assert (p_gate < alpha) == pm.interval_bounds(dR, se_R, dF, se_F, alpha)["pass"]
    for point in (-1.0, -0.02, 0.0, 0.02):
        for alpha in (0.05 / 3, 0.05):
            _, _, pg = pm.iut_pvalues(point, 0.0, point, 0.0)
            assert (pg < alpha) == pm.interval_bounds(point, 0.0, point, 0.0, alpha)["pass"]


def test_holm_all_three_pass_and_stepdown():
    ranks = {"a": 0, "b": 1, "c": 2}
    res = pm.holm_step_down({"a": 0.001, "b": 0.002, "c": 0.004}, ranks)
    assert all(r["confirmatory_pass"] for r in res.values())
    res = pm.holm_step_down({"a": 0.01, "b": 0.04, "c": 0.04}, ranks)
    assert res["a"]["confirmatory_pass"]
    assert not res["b"]["confirmatory_pass"] and not res["c"]["confirmatory_pass"]
    assert res["c"]["status"] == "confirmatory_hold_holm_stepdown"
    # ties broken by fixed rank; independent pass of c without a chain through b
    res = pm.holm_step_down({"a": 0.5, "b": 0.5, "c": 0.001}, ranks)
    assert res["c"]["holm_rank"] == 1 and res["c"]["confirmatory_pass"]
    assert res["a"]["holm_rank"] == 2 and not res["a"]["confirmatory_pass"]


def test_evaluate_track_a_zero_se_branches():
    n_R, n_F = 80, 80
    idx_R, idx_F, _ = pm.draw_track_a_indices(n_R, n_F, 160)
    ones, zeros = np.ones(n_R), np.zeros(n_R)
    r_hit = {"P_H20": ones, "B_H20": zeros, "P_text_seq": zeros, "P_M8": ones}
    f_hit = {k: np.zeros(n_F) for k in r_hit}
    out = pm.evaluate_track_a(r_hit, f_hit, p5.HYPOTHESES, idx_R, idx_F)
    h = out["hypotheses"]
    assert h["H1_seq"]["confirmatory_pass"] and h["H2_hidden_vs_text"]["confirmatory_pass"]
    assert h["H1_seq"]["se_R"] == 0.0 and h["H1_seq"]["p_gate"] == 0.0
    assert not h["H3_multi_vs_single"]["confirmatory_pass"]
    assert h["H3_multi_vs_single"]["p_R"] == 0.5


def test_power_planning_shapes_and_null_bound():
    rng = np.random.default_rng(0)
    dR_b = rng.normal(0.1, 0.03, size=2000)
    dF_b = rng.normal(0.0, 0.02, size=2000)
    out = pm.power_planning(dR_b, dF_b, 0.1, -0.01, 286, 109, n_mc=20000)
    assert len(out["rows"]) == 8
    null = [r for r in out["rows"] if r["point"] in ("N1", "N2")]
    assert all(r["pass_prob"] <= 0.03 for r in null)
    assert out["se_R_test"] == pytest.approx(0.03 * math.sqrt(286 / 420), rel=0.1)


def test_summaries_trimmed_mean_and_cluster_ci():
    v = np.arange(10, dtype=float)
    idx = pm.draw_row_indices(10, reps=2000, seed=700)
    s = pm.summarize_values(v, idx)
    assert s["mean"] == 4.5 and s["reps_used"] == 2000
    assert pm.trimmed_mean_10(np.array([100.0] + [1.0] * 8 + [-100.0])) == 1.0
    num = np.array([1, 0, 2, 0] * 50)
    den = np.array([2, 1, 2, 1] * 50)
    out = pm.cluster_ratio_ci(num, den, pm.draw_row_indices(200, seed=1))
    assert out["rate"] == pytest.approx(150 / 300) and out["reps_used"] == 2000


def test_geometry_helpers():
    ev = np.array([1.0, 1.0, 1.0, 1.0])
    assert pm.participation_ratio(ev) == pytest.approx(4.0)
    assert pm.top_k_share(np.arange(20, dtype=float), 10) == pytest.approx(
        sum(range(10, 20)) / sum(range(20))
    )
    assert pm.cosine_or_none([0, 0], [1, 0]) is None


def test_linear_cka_identities():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(20, 6))
    Y = rng.normal(size=(20, 5))
    assert pm.linear_cka(X, X) == pytest.approx(1.0, abs=1e-10)
    assert pm.linear_cka(X, Y) == pytest.approx(pm.linear_cka(Y, X), abs=1e-10)
    assert pm.linear_cka(X, Y) == pytest.approx(pm.gram_cka(X, Y), abs=1e-10)
    Q, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    assert pm.linear_cka(X @ Q, Y) == pytest.approx(pm.linear_cka(X, Y), abs=1e-10)
    assert 0.0 <= pm.linear_cka(X, Y) <= 1.0 + 1e-10
