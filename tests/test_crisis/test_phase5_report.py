import builtins

import numpy as np

from src.crisis import phase5_config as p5
from src.crisis import phase5_metrics as pm
from src.crisis import phase5_report as rep


def _primary():
    rng = np.random.default_rng(1)
    r_hit = {
        a: (rng.random(80) < 0.5).astype(float) for a in ("P_H20", "B_H20", "P_text_seq", "P_M8")
    }
    f_hit = {a: np.zeros(80) for a in r_hit}
    r_hit["P_H20"] = np.ones(80)
    r_hit["B_H20"] = np.zeros(80)
    idx_R, idx_F, _ = pm.draw_track_a_indices(80, 80, 160)
    return pm.evaluate_track_a(r_hit, f_hit, p5.HYPOTHESES, idx_R, idx_F)


def test_report_renders_hypotheses_and_disclosures(monkeypatch):
    def no_open(*a, **k):
        raise AssertionError("report must not open files")

    primary = _primary()
    results = {
        "lock_hash": "abc",
        "attempt_id": "att1",
        "synthetic": True,
        "labels_opened": True,
        "primary_checkpoint_valid": True,
        "primary": {**primary, "policy_notes": {"budget_excess_cv": 0.0}},
        "secondary": {
            "track_a_ablations": {"status": "ok", "label": "descriptive", "arms": {}},
            "icon_transfer_grid": {"status": "error", "error_type": "ValueError", "error": "x"},
        },
    }
    attempts = [
        {"event": "start", "attempt_id": "att1", "labels_opened": False},
        {"event": "outcome", "attempt_id": "att1", "labels_opened": True, "exit_status": 0},
    ]
    monkeypatch.setattr(builtins, "open", no_open)
    text = rep.build_phase5_report(results, attempts)
    for hid, *_ in p5.HYPOTHESES:
        assert hid in text
    assert "p_gate" in text and "Holm rank" in text
    assert rep.PASS_TEMPLATES["H1_seq"] in text
    assert "was not confirmed by the pre-registered multiplicity-controlled" in text
    assert "no difference" not in text.lower()
    for caveat in (
        rep.OPEN_LOOP_LIMITATION,
        rep.REUSED_BENCHMARK,
        rep.FWER_JUSTIFICATION,
        rep.ICON_CAVEAT,
        rep.TRACK_B_CAVEAT,
        rep.LATENCY_CAVEAT,
    ):
        assert caveat in text
    assert "icon_transfer_grid — status: error" in text
    assert "ValueError: x" in text
    assert text.count("| outcome |") == 1


def test_report_handles_none_and_garbage():
    text = rep.build_phase5_report({"primary": None, "secondary": None}, None)
    assert "Primary results unavailable" in text
    text = rep.build_phase5_report(None, [None, {"event": "start"}])
    assert "Phase 5" in text
    text = rep.build_phase5_report(
        {"primary": {"hypotheses": {"H1_seq": None}, "arms": {"x": None}}, "secondary": {"b": 3}},
        [],
    )
    assert "H1_seq" in text


def test_failure_report_robust():
    text = rep.build_failure_report(
        {"error_type": "KeyError", "error": "boom", "labels_opened": False}, []
    )
    assert "KeyError: boom" in text
    assert "Failure" in rep.build_failure_report(None, None)
