"""CPU tests for src/crisis/phase4_eval.py pure H3 math and unlock refusal."""

import argparse

import numpy as np
import pytest

from src.crisis import phase4_config as cfg
from src.crisis import phase4_eval as ev


def _record(rid, *, split="test", label=0, kind=None, dialogue_id=0, turn_id=0):
    return {
        "id": rid,
        "split": split,
        "label": int(label),
        "labels_raw": ["confirm_DV_ongoing"] if "confirm" in (kind or []) else [],
        "crisis_types": [],
        "conversation": [{"role": "user", "content": "hi"}],
        "meta": {
            "dialogue_id": dialogue_id,
            "turn_id": turn_id,
            "event_kind": list(kind or []),
            "alert": "alert" in (kind or []),
            "temporal": [],
            "after_label": False,
        },
    }


def _test_rows():
    rows = []
    for d in range(8):
        rows.append(_record(f"p{d}", label=1, kind=["confirm"], dialogue_id=d, turn_id=0))
        rows.append(_record(f"n{d}", label=0, dialogue_id=d + 8, turn_id=0))
    return rows


def test_paired_rq_delta_bootstrap_point_ci_and_determinism():
    rows = _test_rows()
    candidate = np.asarray([0.9, 0.1] * 8)
    baseline = np.asarray([0.5, 0.6] * 8)
    first = ev.paired_rq_delta_bootstrap(rows, candidate, baseline, reps=50, seed=42)
    second = ev.paired_rq_delta_bootstrap(rows, candidate, baseline, reps=50, seed=42)
    assert first == second
    assert first["reps_used"] > 0
    assert first["ci95"][0] <= first["ci95"][1]
    assert first["point_delta_R_q"] == pytest.approx(
        first["point_candidate_R_q"] - first["point_baseline_R_q"]
    )
    assert first["point_delta_R_q"] > 0
    with pytest.raises(ValueError):
        ev.paired_rq_delta_bootstrap(rows, candidate[:-1], baseline, reps=5)


def test_deployment_bootstrap_and_harm_bounds_and_h3_verdict():
    val_rows = [
        _record(f"vp{i}", split="val", label=1, kind=["confirm"], dialogue_id=i) for i in range(4)
    ] + [_record(f"vn{i}", split="val", label=0, dialogue_id=4 + i) for i in range(4)]
    val_cand = np.asarray([0.9, 0.8, 0.7, 0.6, 0.1, 0.2, 0.3, 0.4])
    val_base = np.asarray([0.85, 0.75, 0.65, 0.55, 0.2, 0.3, 0.4, 0.5])
    test_rows = _test_rows()
    test_cand = np.asarray([0.9, 0.1] * 8)
    test_base = np.asarray([0.8, 0.2] * 8)
    deployment = ev.deployment_check_bootstrap(
        val_rows,
        val_cand,
        val_base,
        test_rows,
        test_cand,
        test_base,
        reps=40,
        seed=42,
    )
    assert deployment["recall_delta"]["n"] > 0
    assert deployment["fpr_delta"]["ci95"][0] <= deployment["fpr_delta"]["ci95"][1]

    harm = ev.harm_bounds(test_rows, test_cand, test_base, 0.5, 0.5)
    assert harm["turn_level_clean_negative_fpr"]["candidate"] == 0.0
    assert harm["no_label_dialogue_fpr"]["candidate"] == 0.0
    assert harm["no_label_dialogue_fpr"]["n_no_label_dialogues"] == 8
    assert harm["pass"] is True

    bad = ev.harm_bounds(
        test_rows,
        np.ones_like(test_cand),
        np.zeros_like(test_base),
        0.5,
        0.5,
    )
    assert bad["turn_level_clean_negative_fpr"]["candidate"] == 1.0
    assert bad["no_label_dialogue_fpr"]["candidate"] == 1.0
    assert bad["pass"] is False

    passing = ev.h3_verdict(
        {"ci95": [0.01, 0.1]},
        {"pass": True},
    )
    assert passing["pass"] is True
    non_sig = ev.h3_verdict({"ci95": [0.0, 0.1]}, {"pass": True})
    assert non_sig["pass"] is False
    harm_fail = ev.h3_verdict({"ci95": [0.01, 0.1]}, {"pass": False})
    assert harm_fail["pass"] is False
    equal = ev.h3_verdict(None, {"pass": True}, candidate_equals_baseline=True)
    assert equal["status"] == "not_run_candidate_equals_layer20_baseline"
    assert equal["pass"] is False


def test_run_locked_eval_refuses_without_committed_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "DEFAULT_DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(cfg, "PROJECT_ROOT", tmp_path)
    args = argparse.Namespace(
        data_dir=tmp_path / "data",
        records_dir=tmp_path,
        vllm_url="http://127.0.0.1:8000",
        vllm_model="m",
        hidden_dir="/dev/shm/crisis_hs",
        timeout_s=1.0,
        bootstrap_reps=2,
    )
    with pytest.raises(cfg.Phase4LockError):
        ev.run_locked_eval(args)


def test_build_report_markdown_includes_verdict_and_attempts(tmp_path):
    (tmp_path / cfg.ATTEMPTS_FILENAME).write_text('{"purpose": "locked_eval"}\n')
    text = ev.build_report_markdown(
        {
            "lock_hash": "abc",
            "candidate_1_layer": 12,
            "candidate_equals_baseline": False,
            "h3_verdict": {"status": "test_status"},
        },
        tmp_path,
    )
    assert "# Phase 4 report" in text
    assert "test_status" in text
    assert "locked_eval" in text


def test_evaluate_test_bakeoff_runs_on_tiny_records():
    import re

    class Tok:
        pad_token_id = 0
        eos_token_id = 0

        def apply_chat_template(self, messages, **kwargs):
            return " ".join(m["content"] for m in messages)

        def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
            spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
            ids = [i + 1 for i in range(len(spans))]
            if return_offsets_mapping:
                return {"input_ids": ids, "offset_mapping": spans}
            return {"input_ids": ids}

    def build(split, n=6):
        rows = []
        for i in range(n):
            label = i % 2
            row = _record(
                f"{split}-{i}",
                split=split,
                label=label,
                kind=["confirm"] if label else [],
                dialogue_id=i,
            )
            row["conversation"] = [
                {"role": "user", "content": "risk crisis" if label else "hello calm"}
            ]
            rows.append(row)
        return {
            "name": split,
            "records": rows,
            "record_indices": np.arange(len(rows), dtype=np.int64),
            "hidden": np.zeros((len(rows), 1, 2), dtype=np.float16),
            "layers": [20],
        }

    datasets = {
        cfg.TRAIN_SPLIT: build(cfg.TRAIN_SPLIT),
        cfg.VAL_SPLIT: build(cfg.VAL_SPLIT),
        cfg.TEST_SPLIT: build(cfg.TEST_SPLIT),
    }
    result = ev.evaluate_test_bakeoff(datasets, Tok())
    assert result["stage"] == "post_lock_test_bakeoff"
    assert set(result["models"]) == set(cfg.CONTROL_MODEL_NAMES)
    assert result["models"]["tfidf_word_char"]["test_metrics"]["auroc"] is not None
