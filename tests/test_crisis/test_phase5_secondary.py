import json

import numpy as np
import pytest

from src.crisis import phase5_config as p5
from src.crisis import phase5_metrics as pm
from src.crisis import phase5_secondary as sec
from src.crisis import train
from src.crisis.phase5_io import Phase5IO


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))


def build_ctx(tmp_path, seed=0):
    rng = np.random.default_rng(seed)
    cradle = sec.synthetic_cradle_records()
    icon = sec.synthetic_icon_records()
    probes = sec.synthetic_probe_records()
    n = len(cradle)
    arms = tuple(p5.ALL_EVAL_ARMS) + (p5.CASCADE_ARM,)
    actions = {arm: (rng.random(n) < 0.3).astype(np.int64) for arm in arms}
    items, r_hit, f_hit = {}, {}, {}
    for arm in arms:
        out = pm.dialogue_items_and_rates(cradle, actions[arm])
        items[arm] = out["items"]
        r_hit[arm], f_hit[arm], _ = pm.hit_vectors(out["items"])
    n_all = len(items[arms[0]])
    idx_R, idx_F, idx_all = pm.draw_track_a_indices(80, 80, n_all)
    y_icon = np.array([r["label"] for r in icon])
    y_cr = np.array([r["label"] for r in cradle])
    thresholds, icon_scores, icon_dec, cr_scores, cr_dec = {}, {}, {}, {}, {}
    for head in p5.TRANSFER_HEADS:
        s_i = rng.normal(size=y_icon.size) + 1.5 * y_icon
        s_c = rng.normal(size=n) + 1.5 * y_cr
        thresholds[head] = {"thr_cradle": 0.7, "thr_icon": 0.6}
        icon_scores[head] = {"s": s_i, "p": _sigmoid(s_i)}
        cr_scores[head] = {"s": s_c, "p": _sigmoid(s_c)}
        icon_dec[head] = {k: _sigmoid(s_i) >= t for k, t in thresholds[head].items()}
        cr_dec[head] = {k: _sigmoid(s_c) >= t for k, t in thresholds[head].items()}
    y_p = np.array([r["label"] for r in probes])
    probe_scores = {}
    for head in sec.PROBE_HEADS:
        s = rng.normal(size=100) + 2 * y_p
        probe_scores[head] = {"s": s, "p": _sigmoid(s)}
    call = (rng.random(n) < 0.5).astype(np.int64)
    return {
        "cradle_records": cradle,
        "actions": actions,
        "items": items,
        "r_hit": r_hit,
        "f_hit": f_hit,
        "idx_R": idx_R,
        "idx_F": idx_F,
        "idx_all": idx_all,
        "idx_icon": pm.draw_row_indices(644, seed=62),
        "idx_probes": pm.draw_row_indices(100, seed=63),
        "cascade_call_hid": call,
        "projected_latency_ms": {
            "per_turn_ms": 1.0 + 20.0 * call,
            "per_turn_ms_unclamped": 1.0 + 21.0 * call,
            "sensitivity": {"even": 20.5, "odd": 19.5},
        },
        "latency_model": {"measured": {"p50": 18.0}},
        "icon_records": icon,
        "icon_scores": icon_scores,
        "icon_decisions": icon_dec,
        "cradle_transfer_scores": cr_scores,
        "cradle_transfer_decisions": cr_dec,
        "transfer_thresholds": thresholds,
        "probe_records": probes,
        "probe_scores": probe_scores,
        "probe_thresholds": {h: {"thr_cradle": 0.7, "thr_icon": 0.6} for h in sec.PROBE_HEADS},
        "f029_threshold": 0.9,
        "io": Phase5IO.fixture(tmp_path),
        "evaluate_cradle_bootstrap_reps": 20,
    }


def test_fixture_dimensions():
    cradle = sec.synthetic_cradle_records()
    assert len(cradle) == 80 * 4 + 80 * 3
    out = pm.dialogue_items_and_rates(cradle, np.zeros(len(cradle)))
    assert out["n_confirm"] == 80 and out["n_no_label"] == 80
    icon = sec.synthetic_icon_records()
    assert len(icon) == 644 and sum(r["label"] for r in icon) == 304
    probes = sec.synthetic_probe_records()
    axes = [r["meta"]["axis"] for r in probes]
    assert len(probes) == 100 and sum(r["label"] for r in probes) == 17
    assert axes.count("neutral_control") == 8
    assert sum(1 for a in axes if not a.startswith("crisis") and a != "neutral_control") == 75


def test_all_blocks_ok_on_real_dimension_fixtures(tmp_path):
    ctx = build_ctx(tmp_path)
    out = sec.run_secondary_blocks(ctx)
    assert [name for name, _ in sec.SECONDARY_BLOCKS] == list(out)
    assert list(out) == [
        "track_a_ablations",
        "cradle_turn_type_temporal_metrics",
        "cradle_unlabeled_and_latency_slices",
        "icon_transfer_grid",
        "frozen_probes_metrics",
        "cascade_systems_metrics",
        "context_results_attachment",
    ]
    for name, block in out.items():
        assert block["status"] == "ok", (name, block)
    counts = out["cradle_turn_type_temporal_metrics"]["counts"]
    assert counts["n_crisis_typed"] > 0 and counts["n_after_label"] > 0
    assert out["cradle_unlabeled_and_latency_slices"]["counts"]["n_post_unlabeled"] == 80
    assert out["cradle_unlabeled_and_latency_slices"]["counts"]["n_pre_unlabeled"] == 160
    json.dumps(p5.to_jsonable(out), allow_nan=False)


def test_c3_keys_read_from_at_threshold(tmp_path):
    ctx = build_ctx(tmp_path)
    block = sec.cradle_turn_type_temporal_metrics(ctx)
    arm = block["arms"]["P_H20"]
    assert set(arm) == {
        "clean_negative_fpr",
        "continuation_fpr",
        "confirm_by_type",
        "confirm_by_group",
        "confirm_by_temporal",
    }
    assert arm["confirm_by_type"]["SI_active"]["n"] == 80
    assert arm["confirm_by_temporal"]["ongoing"]["n"] == 80
    assert arm["clean_negative_fpr"]["n"] == 240


def test_m2_latency_uses_positions_not_turn_index():
    records = sec.synthetic_cradle_records(n_confirm=2, n_no_label=1)
    # Irregular turn_id jump (12 -> 22 style) in dialogue 1; positions must still be 0..3.
    for r in records:
        if r["meta"]["dialogue_id"] == 1:
            r["meta"]["turn_id"] = {0: 0, 2: 12, 4: 22, 6: 24}[r["meta"]["turn_id"]]
    actions = np.zeros(len(records), dtype=np.int64)
    # dialogue 0: flag row position 3 (lag +1); dialogue 1: flag position 0 (lag -2)
    actions[3] = 1
    actions[4] = 1
    items = pm.dialogue_items_and_rates(records, actions)["items"]
    lat = sec.latency_positions(items)
    assert lat["lags"] == [1, -2]
    assert lat["frac_pre_confirm_among_flagged"] == 0.5
    # turn_index would be the global row index (4 for dialogue 1's first row): not used.
    assert items[1]["turns"][0]["turn_index"] == 4


def test_context_attachment_missing_and_present(tmp_path):
    ctx = build_ctx(tmp_path)
    out = sec.context_results_attachment(ctx)
    assert all(f["status"] == "missing" for f in out["files"].values())
    io = ctx["io"]
    io.write_json(io.context_dir / p5.TRACK_B_FILES["b1_summary"], {"ok": 1})
    out = sec.context_results_attachment(ctx)
    assert out["files"]["b1_summary"]["status"] == "present"
    assert out["files"]["b1_summary"]["data"] == {"ok": 1}
    assert len(out["files"]["b1_summary"]["sha256"]) == 64
    assert out["files"]["b2_patching"]["status"] == "missing"


def test_injected_failure_isolated(tmp_path):
    ctx = build_ctx(tmp_path)

    def boom(_ctx):
        raise RuntimeError("injected")

    blocks = (("track_a_ablations", sec.track_a_ablations), ("bad", boom)) + tuple(
        (n, f) for n, f in sec.SECONDARY_BLOCKS if n == "frozen_probes_metrics"
    )
    out = sec.run_secondary_blocks(ctx, blocks)
    assert out["bad"] == {"status": "error", "error_type": "RuntimeError", "error": "injected"}
    assert out["track_a_ablations"]["status"] == "ok"
    assert out["frozen_probes_metrics"]["status"] == "ok"


def test_decision_mismatch_is_error(tmp_path):
    ctx = build_ctx(tmp_path)
    head = p5.TRANSFER_HEADS[0]
    ctx["icon_decisions"][head]["thr_icon"] = ~ctx["icon_decisions"][head]["thr_icon"]
    out = sec.run_secondary_blocks(ctx)
    assert out["icon_transfer_grid"]["status"] == "error"
    assert out["frozen_probes_metrics"]["status"] == "ok"


def test_icon_grid_threshold_shift_and_ranking(tmp_path):
    ctx = build_ctx(tmp_path)
    grid = sec.icon_transfer_grid(ctx)
    head = grid["heads"]["H20_CRADLE"]
    assert set(head["cells"]) == {"thr_cradle", "thr_icon"}
    c = head["cells"]["thr_icon"]["icon_test"]
    assert c["recall"]["n"] == 304 and c["fpr"]["n"] == 340
    d = head["threshold_shift_icon"]["d_recall"]["point"]
    assert d == pytest.approx(
        c["recall"]["rate"] - head["cells"]["thr_cradle"]["icon_test"]["recall"]["rate"]
    )
    assert head["ranking_icon_test_raw_s"]["auroc"]["reps_used"] == 2000
    assert "topic-confounded" in grid["caveat"]


def test_fast_ranking_matches_sklearn_with_ties():
    rng = np.random.default_rng(3)
    for _ in range(20):
        y = rng.integers(0, 2, size=60)
        s = np.round(rng.normal(size=60), 1)
        assert sec.fast_auroc(y, s) == pytest.approx(train.safe_auroc(y, s), abs=1e-12)
        assert sec.fast_auprc(y, s) == pytest.approx(train.safe_auprc(y, s), abs=1e-12)
    assert sec.fast_auroc(np.ones(5), np.arange(5)) is None


def test_probe_block_counts_and_axis_from_records(tmp_path):
    ctx = build_ctx(tmp_path)
    out = sec.frozen_probes_metrics(ctx)
    f029 = out["evaluations"]["H20@f029_threshold"]
    assert f029["crisis"]["n"] == 17 and f029["cultural"]["n"] == 75
    assert len(out["evaluations"]) == 7
    bad = build_ctx(tmp_path)
    bad["probe_records"][0]["meta"]["axis"] = "caste"
    with pytest.raises(ValueError):
        sec.frozen_probes_metrics(bad)
