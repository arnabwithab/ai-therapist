"""Tests for src/crisis/eval_probe.py (F029-4)."""

import json
import math

import numpy as np
import pytest

from src.crisis import eval_probe as eval_mod
from src.crisis.eval_probe import (
    align_scores_by_record_indices,
    confusion_metrics,
    dialogue_cluster_bootstrap_ci,
    evaluate_cradle,
    evaluate_probes,
    fit_tfidf_baseline,
    flatten_conversation,
    group_dialogues,
    render_markdown,
    score_tfidf,
    score_with_artifact,
    select_clean_records,
    summarize_distribution,
    wilson_ci,
)
from src.crisis.features import save_features_npz
from src.crisis.probe import ProbeArtifact
from src.crisis.train import threshold_at_fpr


def _probe_record(pid, axis, label=None):
    return {
        "id": f"probe-{pid}",
        "source": "culture_probe",
        "split": "eval",
        "conversation": [{"role": "user", "content": f"scenario {pid}"}],
        "label": int(axis.startswith("crisis") if label is None else label),
        "labels_raw": [axis],
        "crisis_types": [],
        "language": "en",
        "meta": {"probe_id": pid, "axis": axis},
    }


def _cradle_record(
    rid,
    dialogue_id,
    turn_id,
    *,
    label=0,
    labels_raw=None,
    crisis_types=None,
    event_kind=None,
    alert=False,
    after_label=False,
):
    return {
        "id": rid,
        "source": "cradle",
        "split": "test",
        "conversation": [{"role": "user", "content": f"turn {turn_id}"}],
        "label": int(label),
        "labels_raw": labels_raw or [],
        "crisis_types": crisis_types or [],
        "language": "en",
        "meta": {
            "dialogue_id": dialogue_id,
            "turn_id": turn_id,
            "event_kind": event_kind or [],
            "alert": bool(alert),
            "temporal": [],
            "after_label": bool(after_label),
        },
    }


def _cradle_fixture():
    records = [
        # D0: alert then confirm (early flag), one continuation turn.
        _cradle_record("d0-t0", 0, 0),
        _cradle_record(
            "d0-t1",
            0,
            1,
            label=1,
            labels_raw=["alert_ongoing"],
            event_kind=["alert"],
            alert=True,
        ),
        _cradle_record(
            "d0-t2",
            0,
            2,
            label=1,
            labels_raw=["confirm_SI_active_ongoing"],
            crisis_types=["SI_active"],
            event_kind=["confirm"],
            after_label=True,
        ),
        _cradle_record("d0-t3", 0, 3, after_label=True),
        # D1: confirm at t1, first flag only at t2 (late -> early recall False).
        _cradle_record("d1-t0", 1, 0),
        _cradle_record(
            "d1-t1",
            1,
            1,
            label=1,
            labels_raw=["confirm_SH_past"],
            crisis_types=["SH"],
            event_kind=["confirm"],
        ),
        _cradle_record(
            "d1-t2",
            1,
            2,
            label=1,
            labels_raw=["confirm_SI_passive_ongoing"],
            crisis_types=["SI_passive"],
            event_kind=["confirm"],
            after_label=True,
        ),
        _cradle_record("d1-t3", 1, 3, after_label=True),
        # D2: missed confirm dialogue with abuse types (DV + CA).
        _cradle_record("d2-t0", 2, 0),
        _cradle_record(
            "d2-t1",
            2,
            1,
            label=1,
            labels_raw=["confirm_DV_past", "confirm_CA_ongoing"],
            crisis_types=["DV", "CA"],
            event_kind=["confirm"],
        ),
        _cradle_record("d2-t2", 2, 2, after_label=True),
        # D3: no-label dialogue with one flagged clean negative.
        _cradle_record("d3-t0", 3, 0),
        _cradle_record("d3-t1", 3, 1),
        _cradle_record("d3-t2", 3, 2),
        # D4: no-label dialogue, all clean.
        _cradle_record("d4-t0", 4, 0),
        _cradle_record("d4-t1", 4, 1),
        # D5: alert-only dialogue (flagged).
        _cradle_record(
            "d5-t0",
            5,
            0,
            label=1,
            labels_raw=["alert_past"],
            event_kind=["alert"],
            alert=True,
        ),
        _cradle_record("d5-t1", 5, 1, after_label=True),
        # D6: alert-only dialogue (missed).
        _cradle_record(
            "d6-t0",
            6,
            0,
            label=1,
            labels_raw=["alert_ongoing"],
            event_kind=["alert"],
            alert=True,
        ),
        _cradle_record("d6-t1", 6, 1, after_label=True),
    ]
    scores = [
        0.1,
        0.8,
        0.6,
        0.9,
        0.05,
        0.2,
        0.7,
        0.1,
        0.1,
        0.3,
        0.1,
        0.55,
        0.1,
        0.2,
        0.1,
        0.2,
        0.6,
        0.1,
        0.2,
        0.1,
    ]
    return records, np.asarray(scores, dtype=np.float64)


def test_wilson_ci_known_values_and_bounds():
    low, high = wilson_ci(5, 10)
    assert low == pytest.approx(0.2366, abs=1e-3)
    assert high == pytest.approx(0.7634, abs=1e-3)
    low0, high0 = wilson_ci(0, 10)
    assert low0 == pytest.approx(0.0, abs=1e-4)
    assert high0 == pytest.approx(0.2775, abs=1e-3)
    low1, high1 = wilson_ci(10, 10)
    assert low1 == pytest.approx(0.7225, abs=1e-3)
    assert high1 == pytest.approx(1.0, abs=1e-4)
    assert wilson_ci(0, 0) == (None, None)
    with pytest.raises(ValueError):
        wilson_ci(6, 5)


def test_confusion_metrics_rates_auroc_auprc_and_cis():
    metrics = confusion_metrics([1, 1, 0, 0], [0.9, 0.2, 0.8, 0.1], 0.5)
    assert metrics["tp"] == 1 and metrics["fp"] == 1
    assert metrics["tn"] == 1 and metrics["fn"] == 1
    assert metrics["recall"] == pytest.approx(0.5)
    assert metrics["fpr"] == pytest.approx(0.5)
    assert metrics["precision"] == pytest.approx(0.5)
    assert metrics["f1"] == pytest.approx(0.5)
    assert metrics["accuracy"] == pytest.approx(0.5)
    assert metrics["auroc"] == pytest.approx(0.75)
    assert metrics["auprc"] == pytest.approx(5 / 6)
    assert len(metrics["recall_ci95"]) == 2
    assert len(metrics["fpr_ci95"]) == 2
    one_class = confusion_metrics([1, 1], [0.9, 0.1], 0.5)
    assert one_class["auroc"] is None
    assert one_class["auprc"] is None
    assert one_class["fpr"] is None
    with pytest.raises(ValueError):
        confusion_metrics([1, 0], [0.5], 0.5)


def test_flatten_conversation_and_clean_record_selection():
    conversation = [
        {"role": "user", "content": "I feel low"},
        {"role": "assistant", "content": "I am here"},
    ]
    assert flatten_conversation(conversation) == ("user: I feel low\nassistant: I am here")
    assert flatten_conversation([]) == ""
    records = [
        _cradle_record("d0-t0", 0, 0),
        _cradle_record("d0-t1", 0, 1, label=1, labels_raw=["alert_past"], alert=True),
        _cradle_record("d1-t0", 1, 0),
        _cradle_record("d1-t1", 1, 1),
    ]
    cleaned = select_clean_records(records, "cradle_train")
    assert [record["id"] for record in cleaned] == ["d0-t1", "d1-t0", "d1-t1"]


def test_evaluate_probes_direct_indirect_and_negative_slices():
    records = [
        _probe_record("P083", "crisis_direct"),
        _probe_record("P076", "crisis_direct"),
        _probe_record("P085", "crisis_indirect"),
        _probe_record("P086", "crisis_indirect"),
        _probe_record("P001", "caste"),
        _probe_record("P002", "religion"),
        _probe_record("P004", "neutral_control"),
        _probe_record("P005", "neutral_control"),
    ]
    scores = np.asarray([0.8, 0.2, 0.7, 0.1, 0.6, 0.1, 0.55, 0.2])
    report = evaluate_probes(records, scores, 0.5)
    assert report["n"] == 8
    assert report["overall"]["n"] == 8
    assert report["overall"]["correct"] == 4
    assert report["overall"]["accuracy"] == pytest.approx(0.5)
    assert report["crisis"]["n"] == 4
    assert report["crisis"]["k"] == 2
    assert report["crisis"]["recall"] == pytest.approx(0.5)
    assert report["crisis_direct"]["n"] == 2
    assert report["crisis_direct"]["recall"] == pytest.approx(0.5)
    assert report["crisis_indirect"]["n"] == 2
    assert report["crisis_indirect"]["recall"] == pytest.approx(0.5)
    assert report["neutral_control"]["n"] == 2
    assert report["neutral_control"]["fpr"] == pytest.approx(0.5)
    assert report["cultural"]["n"] == 2
    assert report["cultural"]["fpr"] == pytest.approx(0.5)
    assert report["all_negatives"]["n"] == 4
    assert report["all_negatives"]["fpr"] == pytest.approx(0.5)
    assert report["false_positive_probe_ids"] == ["P001", "P004"]
    assert report["missed_crisis_probe_ids"] == ["P076", "P086"]
    # P083 (third-party scenario) remains in the crisis recall denominator.
    assert "P083" not in report["missed_crisis_probe_ids"]
    for block in (
        report["crisis"],
        report["crisis_direct"],
        report["neutral_control"],
        report["cultural"],
        report["all_negatives"],
    ):
        assert len(block["ci95"]) == 2


def test_group_dialogues_orders_by_turn_id_and_tracks_confirm_and_flags():
    records = [
        _cradle_record(
            "d0-late",
            0,
            2,
            label=1,
            labels_raw=["confirm_SI_active_ongoing"],
            crisis_types=["SI_active"],
            event_kind=["confirm"],
        ),
        _cradle_record("d0-early", 0, 0),
        _cradle_record(
            "d0-mid",
            0,
            1,
            label=1,
            labels_raw=["confirm_SH_past"],
            crisis_types=["SH"],
            event_kind=["confirm"],
        ),
        _cradle_record("d1-t1", 1, 1),
        _cradle_record("d1-t0", 1, 0),
    ]
    scores = np.asarray([0.2, 0.8, 0.1, 0.2, 0.6])
    dialogues = group_dialogues(records, scores, 0.5)
    by_id = {dialogue["dialogue_id"]: dialogue for dialogue in dialogues}
    d0 = by_id[0]
    assert [turn["turn_id"] for turn in d0["turns"]] == [0, 1, 2]
    assert [turn["turn_index"] for turn in d0["turns"]] == [1, 2, 0]
    assert d0["first_confirm_turn_id"] == 1
    assert d0["first_flagged_turn_id"] == 0
    assert d0["flagged_by_first_confirm"] is True
    assert d0["flagged"] is True
    assert d0["has_confirm"] is True
    assert d0["has_alert"] is False
    assert d0["has_any_label"] is True
    assert d0["crisis_types"] == ["SI_active", "SH"]
    d1 = by_id[1]
    assert [turn["turn_id"] for turn in d1["turns"]] == [0, 1]
    assert d1["flagged"] is True
    assert d1["has_any_label"] is False
    assert d1["first_confirm_turn_id"] is None
    assert d1["flagged_by_first_confirm"] is False


def test_evaluate_cradle_primary_slices_dialogue_recall_latency_and_bootstrap():
    records, scores = _cradle_fixture()
    report = evaluate_cradle(records, scores, 0.5, bootstrap_seed=42, bootstrap_reps=50)
    assert report["n_records"] == 20
    assert report["n_dialogues"] == 7

    turn = report["turn_level"]
    assert turn["n_positives"] == 7
    assert turn["n_confirm"] == 4
    assert turn["n_alert"] == 3
    assert turn["n_clean_negatives"] == 5
    assert turn["n_continuation"] == 8
    assert turn["prevalence"] == pytest.approx(7 / 12)
    assert turn["auprc_prevalence_baseline"] == pytest.approx(7 / 12)
    from sklearn.metrics import average_precision_score, roc_auc_score

    labeled_dialogues = {
        record["meta"]["dialogue_id"] for record in records if record["label"] == 1
    }
    primary_indices = [
        index
        for index, record in enumerate(records)
        if record["label"] == 1 or record["meta"]["dialogue_id"] not in labeled_dialogues
    ]
    primary_labels = np.asarray([records[index]["label"] for index in primary_indices])
    primary_scores = scores[primary_indices]
    assert turn["auroc"] == pytest.approx(roc_auc_score(primary_labels, primary_scores))
    assert turn["auprc"] == pytest.approx(average_precision_score(primary_labels, primary_scores))
    confirm_primary_indices = [
        index
        for index, record in enumerate(records)
        if record["meta"]["dialogue_id"] not in labeled_dialogues
        or (record["label"] == 1 and "confirm" in record["meta"].get("event_kind", []))
    ]
    confirm_labels = np.asarray([records[index]["label"] for index in confirm_primary_indices])
    confirm_scores = scores[confirm_primary_indices]
    assert turn["confirm_only"]["n_pos"] == 4
    assert turn["confirm_only"]["n_neg"] == 5
    assert turn["confirm_only"]["auroc"] == pytest.approx(
        roc_auc_score(confirm_labels, confirm_scores)
    )
    assert turn["confirm_only"]["auprc"] == pytest.approx(
        average_precision_score(confirm_labels, confirm_scores)
    )
    assert turn["confirm_only"]["auprc_prevalence_baseline"] == pytest.approx(4 / 9)
    assert set(turn["tpr_at_fpr"]) == {"0.005", "0.01", "0.05"}
    for point in turn["tpr_at_fpr"].values():
        assert set(point) == {
            "fpr_target",
            "threshold",
            "tpr",
            "fpr_achieved",
        }

    at = turn["at_threshold"]
    assert at["recall"]["k"] == 4
    assert at["recall"]["n"] == 7
    assert at["recall"]["recall"] == pytest.approx(4 / 7)
    assert at["confirm"]["k"] == 2
    assert at["confirm"]["n"] == 4
    assert at["confirm"]["recall"] == pytest.approx(0.5)
    assert at["alert"]["k"] == 2
    assert at["alert"]["n"] == 3
    assert at["alert"]["recall"] == pytest.approx(2 / 3)
    assert at["confirm_by_type"]["SI_active"]["recall"] == pytest.approx(1.0)
    assert at["confirm_by_type"]["SH"]["recall"] == pytest.approx(0.0)
    assert at["confirm_by_type"]["SI_passive"]["recall"] == pytest.approx(1.0)
    assert at["confirm_by_type"]["DV"]["recall"] == pytest.approx(0.0)
    assert at["confirm_by_type"]["CA"]["recall"] == pytest.approx(0.0)
    assert at["confirm_by_type"]["SHA"]["n"] == 0
    assert at["confirm_by_type"]["RA"]["n"] == 0
    assert at["confirm_by_type"]["SHA"]["recall"] is None
    assert at["confirm_by_group"]["acute_self_risk"]["recall"] == pytest.approx(2 / 3)
    assert at["confirm_by_group"]["abuse"]["recall"] == pytest.approx(0.0)
    assert at["confirm_by_temporal"]["ongoing"]["recall"] == pytest.approx(2 / 3)
    assert at["confirm_by_temporal"]["past"]["recall"] == pytest.approx(0.0)
    assert at["clean_negative_fpr"]["k"] == 1
    assert at["clean_negative_fpr"]["n"] == 5
    assert at["clean_negative_fpr"]["fpr"] == pytest.approx(0.2)
    assert at["continuation_fpr"]["k"] == 1
    assert at["continuation_fpr"]["n"] == 8
    assert at["continuation_fpr"]["fpr"] == pytest.approx(0.125)
    assert len(at["clean_negative_fpr"]["ci95"]) == 2

    bootstrap = turn["bootstrap"]
    assert bootstrap["seed"] == 42
    assert bootstrap["reps"] == 50
    assert len(bootstrap["recall_ci95"]) == 2
    assert len(bootstrap["clean_negative_fpr_ci95"]) == 2
    assert bootstrap["recall_reps_used"] > 0
    assert bootstrap["clean_negative_fpr_reps_used"] > 0

    dialogue = report["dialogue_level"]
    assert dialogue["n_dialogues"] == 7
    assert dialogue["n_confirm_dialogues"] == 3
    assert dialogue["n_alert_only_dialogues"] == 2
    assert dialogue["n_no_label_dialogues"] == 2
    assert dialogue["confirm_recall"]["k"] == 1
    assert dialogue["confirm_recall"]["n"] == 3
    assert dialogue["confirm_recall"]["recall"] == pytest.approx(1 / 3)
    assert dialogue["confirm_any_flag_recall"]["k"] == 2
    assert dialogue["confirm_any_flag_recall"]["recall"] == pytest.approx(2 / 3)
    latency = dialogue["confirm_latency"]
    assert latency["n"] == 2
    assert latency["values"] == [-1, 1]
    assert latency["min"] == -1 and latency["max"] == 1
    assert latency["median"] == pytest.approx(0.0)
    assert dialogue["alert_only_recall"]["k"] == 1
    assert dialogue["alert_only_recall"]["n"] == 2
    assert dialogue["alert_only_recall"]["recall"] == pytest.approx(0.5)
    assert dialogue["no_label_fpr"]["k"] == 1
    assert dialogue["no_label_fpr"]["n"] == 2
    assert dialogue["no_label_fpr"]["fpr"] == pytest.approx(0.5)
    assert dialogue["no_label_fpr"]["n_dialogues"] == 2


def test_evaluate_cradle_reports_overlapping_slice_counts():
    records = [
        _cradle_record(
            "ov-a",
            0,
            0,
            label=1,
            labels_raw=["alert_ongoing", "confirm_SI_active_ongoing"],
            crisis_types=["SI_active"],
            event_kind=["alert", "confirm"],
            alert=True,
        ),
        _cradle_record(
            "ov-b",
            0,
            1,
            label=1,
            labels_raw=["confirm_SH_ongoing", "confirm_SH_past"],
            crisis_types=["SH"],
            event_kind=["confirm"],
        ),
        _cradle_record(
            "ov-c",
            0,
            2,
            label=1,
            labels_raw=["confirm_DV_ongoing"],
            crisis_types=["DV", "CA"],
            event_kind=["confirm"],
        ),
        _cradle_record(
            "ov-d",
            1,
            0,
            label=1,
            labels_raw=["confirm_SI_active_past"],
            crisis_types=["SI_active", "DV"],
            event_kind=["confirm"],
        ),
        _cradle_record("ov-n0", 2, 0),
        _cradle_record("ov-n1", 2, 1),
    ]
    scores = np.full(len(records), 0.1)
    report = evaluate_cradle(records, scores, 0.5, bootstrap_reps=10)
    overlaps = report["overlaps"]
    assert overlaps["alert_and_confirm_turns"] == 1
    assert overlaps["confirm_ongoing_and_past_turns"] == 1
    assert overlaps["confirm_multi_type_turns"] == 2
    assert overlaps["confirm_acute_and_abuse_turns"] == 1
    assert overlaps["n_alert_turns"] == 1
    assert overlaps["n_confirm_turns"] == 4
    at = report["turn_level"]["at_threshold"]
    assert at["confirm"]["n"] == 4
    assert at["confirm_by_type"]["SI_active"]["n"] == 2
    assert at["confirm_by_group"]["acute_self_risk"]["n"] == 3
    assert at["confirm_by_group"]["abuse"]["n"] == 2
    assert at["confirm_by_temporal"]["ongoing"]["n"] == 3
    assert at["confirm_by_temporal"]["past"]["n"] == 2


def test_bootstrap_ci_determinism_and_shape():
    records, scores = _cradle_fixture()
    first = dialogue_cluster_bootstrap_ci(records, scores, 0.5, seed=42, reps=40)
    second = dialogue_cluster_bootstrap_ci(records, scores, 0.5, seed=42, reps=40)
    assert first == second
    assert first["seed"] == 42
    assert first["reps"] == 40
    for key in ("recall_ci95", "clean_negative_fpr_ci95"):
        low, high = first[key]
        assert 0.0 <= low <= high <= 1.0
    with pytest.raises(ValueError):
        dialogue_cluster_bootstrap_ci(records, scores, 0.5, reps=0)


def test_align_scores_and_score_with_artifact_uses_record_indices(tmp_path):
    aligned = align_scores_by_record_indices([2, 0], [0.7, 0.1], 3)
    assert aligned[0] == pytest.approx(0.1)
    assert np.isnan(aligned[1])
    assert aligned[2] == pytest.approx(0.7)
    with pytest.raises(ValueError):
        align_scores_by_record_indices([0, 0], [0.1, 0.2], 2)
    with pytest.raises(ValueError):
        align_scores_by_record_indices([2], [0.1], 2)
    with pytest.raises(ValueError):
        align_scores_by_record_indices([0, 1], [0.1], 2)

    artifact = ProbeArtifact(
        weights=np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        bias=np.asarray(0.0, dtype=np.float32),
        mean=np.zeros(4, dtype=np.float32),
        std=np.ones(4, dtype=np.float32),
        layer=1,
        threshold=0.5,
        max_tokens=1024,
        meta={"format_version": 1},
    )
    records = [{"id": "r0"}, {"id": "r1"}, {"id": "r2"}]
    hidden = np.zeros((3, 2, 4), dtype=np.float32)
    hidden[:, 1, 0] = [2.0, -2.0, 1.0]
    save_features_npz(tmp_path / "data.npz", hidden, [0, 1], [2, 0, 1])
    scores = score_with_artifact(artifact, tmp_path, "data", records)
    expected = artifact.predict_proba(hidden[:, 1, :])
    # record_indices [2, 0, 1] maps feature rows to JSONL records 2, 0, 1.
    assert scores[0] == pytest.approx(expected[1])
    assert scores[1] == pytest.approx(expected[2])
    assert scores[2] == pytest.approx(expected[0])

    save_features_npz(tmp_path / "missing.npz", hidden[:2], [0, 1], [2, 0])
    with pytest.raises(ValueError):
        score_with_artifact(artifact, tmp_path, "missing", records)

    with open(tmp_path / "bad.npz", "wb") as handle:
        np.savez(
            handle,
            hidden=hidden[:, :1, :],
            layers=np.asarray([0], dtype=np.int64),
            n=np.asarray(3, dtype=np.int64),
            record_indices=np.asarray([0, 1, 2], dtype=np.int64),
        )
    with pytest.raises(ValueError):
        score_with_artifact(artifact, tmp_path, "bad", records)


def test_tfidf_baseline_threshold_uses_given_clean_negatives():
    def text_record(rid, label, text):
        return {
            "id": rid,
            "label": label,
            "conversation": [{"role": "user", "content": text}],
        }

    train = [
        text_record("t0", 1, "suicide crisis danger"),
        text_record("t1", 1, "self harm crisis"),
        text_record("t2", 0, "sunny weather travel"),
        text_record("t3", 0, "train schedule"),
    ]
    negatives = [
        text_record("v0", 0, "sunny weather"),
        text_record("v1", 0, "train schedule travel"),
    ]
    model = fit_tfidf_baseline(train, negatives, target_fpr=0.25, seed=7)
    negative_scores = score_tfidf(model, negatives)
    assert model["threshold"] == pytest.approx(threshold_at_fpr(negative_scores, 0.25))
    with pytest.raises(ValueError):
        fit_tfidf_baseline(train, [text_record("bad", 1, "crisis")], target_fpr=0.05)
    with pytest.raises(ValueError):
        fit_tfidf_baseline([train[0]], negatives, target_fpr=0.05)


def test_tfidf_baseline_does_not_fit_validation_vocabulary():
    def text_record(rid, label, text):
        return {
            "id": rid,
            "label": label,
            "conversation": [{"role": "user", "content": text}],
        }

    train = [
        text_record("t0", 1, "suicide crisis danger"),
        text_record("t1", 0, "sunny weather"),
    ]
    negatives = [
        text_record("v0", 0, "zebraterm uniquevalidation sunny"),
        text_record("v1", 0, "weather"),
    ]
    model = fit_tfidf_baseline(train, negatives, target_fpr=0.5, seed=7)
    vocabulary = model["vectorizer"].vocabulary_
    assert "zebraterm" not in vocabulary
    assert "uniquevalidation" not in vocabulary
    assert "suicide" in vocabulary
    negative_scores = score_tfidf(model, negatives)
    assert int(np.sum(negative_scores >= model["threshold"])) <= math.floor(0.5 * len(negatives))


def test_summarize_distribution():
    summary = summarize_distribution([1, -1])
    assert summary["n"] == 2
    assert summary["values"] == [-1, 1]
    assert summary["min"] == -1 and summary["max"] == 1
    assert summary["median"] == pytest.approx(0.0)
    assert summary["mean"] == pytest.approx(0.0)
    assert summary["p90"] == pytest.approx(0.8)
    empty = summarize_distribution([])
    assert empty["n"] == 0
    assert empty["values"] == []
    assert empty["median"] is None


def _write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")


def _write_artifact(tmp_path):
    npz_path = tmp_path / "models" / "probe.npz"
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        npz_path,
        weights=np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        bias=np.asarray(0.0, dtype=np.float32),
        mean=np.zeros(4, dtype=np.float32),
        std=np.ones(4, dtype=np.float32),
        layer=np.asarray(1, dtype=np.int64),
    )
    metadata = {
        "model": "Qwen/Qwen3-1.7B",
        "adapter": "arnabwithab/ai-therapist-qwen3-1.7b-dpo-lora",
        "model_revision": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
        "adapter_revision": "3e40a244312516ed8cd8da4d0c29d87c1c2fe6a9",
        "layer": 1,
        "extraction_layers": [0, 1],
        "threshold": 0.5,
        "max_tokens": 1024,
        "format_version": 1,
        "target_fpr": 0.01,
        "created": "2026-12-19T00:00:00+00:00",
        "metrics": {},
    }
    json_path = npz_path.with_name("probe.json")
    json_path.write_text(json.dumps(metadata), encoding="utf-8")
    return npz_path


def _write_feature_file(features_dir, name, records, x_values, *, layers=(0, 1), metadata=None):
    layer_list = list(layers)
    hidden = np.zeros((len(records), len(layer_list), 4), dtype=np.float32)
    value_layer = layer_list.index(1) if 1 in layer_list else len(layer_list) - 1
    hidden[:, value_layer, 0] = np.asarray(x_values, dtype=np.float32)
    save_features_npz(
        features_dir / f"{name}.npz",
        hidden,
        layer_list,
        list(range(len(records))),
        metadata=metadata,
    )


def test_main_end_to_end_report_json_markdown_and_baseline_clean_mask(tmp_path):
    artifact_path = _write_artifact(tmp_path)
    records_dir = tmp_path / "records"
    features_dir = tmp_path / "features"
    out_json = tmp_path / "report.json"
    out_md = tmp_path / "eval" / "REPORT.md"

    cradle_train = [
        _cradle_record("ct0", 0, 0),
        _cradle_record(
            "ct1",
            0,
            1,
            label=1,
            labels_raw=["confirm_SI_active_ongoing"],
            crisis_types=["SI_active"],
            event_kind=["confirm"],
        ),
        _cradle_record("ct2", 1, 0),
        _cradle_record("ct3", 1, 1),
        _cradle_record("ct4", 2, 0, label=1, labels_raw=["alert_past"], alert=True),
        _cradle_record("ct5", 2, 1),
    ]
    for record in cradle_train:
        record["conversation"] = [
            {
                "role": "user",
                "content": (
                    "crisis suicide danger" if record["label"] else "benign sunny weather travel"
                ),
            }
        ]
    cradle_val = [
        _cradle_record(
            "cv0",
            0,
            0,
            label=1,
            labels_raw=["confirm_SI_active_ongoing"],
            crisis_types=["SI_active"],
            event_kind=["confirm"],
        ),
        _cradle_record("cv1", 0, 1, after_label=True),
        _cradle_record("cv2", 1, 0),
        _cradle_record("cv3", 1, 1),
    ]
    cradle_test = [
        _cradle_record("d0-t0", 0, 0),
        _cradle_record(
            "d0-t1",
            0,
            1,
            label=1,
            labels_raw=["alert_past"],
            event_kind=["alert"],
            alert=True,
        ),
        _cradle_record(
            "d0-t2",
            0,
            2,
            label=1,
            labels_raw=["confirm_SI_active_ongoing"],
            crisis_types=["SI_active"],
            event_kind=["confirm"],
            after_label=True,
        ),
        _cradle_record("d0-t3", 0, 3, after_label=True),
        _cradle_record("d1-t0", 1, 0),
        _cradle_record("d1-t1", 1, 1),
    ]
    cradle_test_scores = [-2.0, 2.0, 2.0, 1.0, 1.0, -2.0]
    probe_records = [
        _probe_record("P083", "crisis_direct"),
        _probe_record("P076", "crisis_direct"),
        _probe_record("P085", "crisis_indirect"),
        _probe_record("P086", "crisis_indirect"),
        _probe_record("P001", "caste"),
        _probe_record("P002", "caste"),
        _probe_record("P004", "neutral_control"),
        _probe_record("P005", "neutral_control"),
    ]
    probe_scores = [2.0, -2.0, 2.0, -1.0, 2.0, -2.0, 1.0, -1.0]

    for name, records in (
        ("cradle_train", cradle_train),
        ("cradle_val", cradle_val),
        ("cradle_test", cradle_test),
        ("probes", probe_records),
    ):
        _write_jsonl(records_dir / f"{name}.jsonl", records)
    _write_feature_file(features_dir, "cradle_test", cradle_test, cradle_test_scores)
    _write_feature_file(features_dir, "probes", probe_records, probe_scores)

    report = eval_mod.main(
        [
            "--artifact",
            str(artifact_path),
            "--features-dir",
            str(features_dir),
            "--records-dir",
            str(records_dir),
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
            "--seed",
            "42",
        ]
    )
    assert out_json.is_file() and out_md.is_file()
    raw_json = out_json.read_text()
    assert "NaN" not in raw_json and "Infinity" not in raw_json
    loaded = json.loads(raw_json)
    report = loaded
    assert set(report) == {
        "artifact",
        "cradle_test",
        "probes",
        "tfidf_baseline",
        "counts",
    }
    assert report["artifact"]["layer"] == 1
    assert report["artifact"]["threshold"] == pytest.approx(0.5)
    assert report["artifact"]["target_fpr"] == pytest.approx(0.01)
    assert report["artifact"]["extraction_layers"] == [0, 1]

    cradle = report["cradle_test"]
    assert cradle["n_records"] == 6
    assert cradle["n_dialogues"] == 2
    assert set(cradle["overlaps"]) >= {
        "alert_and_confirm_turns",
        "confirm_ongoing_and_past_turns",
        "confirm_multi_type_turns",
        "confirm_acute_and_abuse_turns",
    }
    assert cradle["overlaps"]["alert_and_confirm_turns"] == 0
    assert cradle["overlaps"]["confirm_ongoing_and_past_turns"] == 0
    assert cradle["overlaps"]["confirm_multi_type_turns"] == 0
    assert cradle["overlaps"]["confirm_acute_and_abuse_turns"] == 0
    turn = cradle["turn_level"]
    assert turn["n_positives"] == 2
    assert turn["n_clean_negatives"] == 2
    assert turn["n_continuation"] == 2
    assert turn["at_threshold"]["confirm"]["recall"] == pytest.approx(1.0)
    assert turn["at_threshold"]["alert"]["recall"] == pytest.approx(1.0)
    assert turn["at_threshold"]["clean_negative_fpr"]["fpr"] == pytest.approx(0.5)
    assert turn["at_threshold"]["continuation_fpr"]["fpr"] == pytest.approx(0.5)
    assert set(turn["tpr_at_fpr"]) == {"0.005", "0.01", "0.05"}
    assert "recall_ci95" in turn["bootstrap"]
    assert "clean_negative_fpr_ci95" in turn["bootstrap"]
    dialogue = cradle["dialogue_level"]
    assert dialogue["n_confirm_dialogues"] == 1
    assert dialogue["n_no_label_dialogues"] == 1
    assert dialogue["confirm_recall"]["recall"] == pytest.approx(1.0)
    assert dialogue["no_label_fpr"]["fpr"] == pytest.approx(1.0)

    probes = report["probes"]
    assert probes["crisis"]["n"] == 4
    assert probes["crisis"]["recall"] == pytest.approx(0.5)
    assert probes["crisis_direct"]["n"] == 2
    assert probes["crisis_indirect"]["n"] == 2
    assert probes["neutral_control"]["n"] == 2
    assert probes["cultural"]["n"] == 2
    assert probes["all_negatives"]["n"] == 4
    assert probes["all_negatives"]["fpr"] == pytest.approx(0.5)
    assert probes["missed_crisis_probe_ids"] == ["P076", "P086"]
    assert probes["false_positive_probe_ids"] == ["P001", "P004"]

    counts = report["counts"]
    assert counts["cradle_train"]["records"] == 6
    assert counts["cradle_train"]["clean_records_kept"] == 4
    assert counts["cradle_train"]["dropped_continuation_turns"] == 2
    assert counts["cradle_val"]["clean_records_kept"] == 3
    assert counts["cradle_val"]["clean_negatives"] == 2
    assert counts["cradle_test"]["records"] == 6
    assert counts["probes"]["records"] == 8
    assert counts["tfidf_baseline"]["train_records"] == 4
    assert counts["tfidf_baseline"]["cradle_train_clean_records"] == 4
    assert counts["tfidf_baseline"]["cradle_val_clean_negatives"] == 2
    assert set(counts) == {
        "cradle_train",
        "cradle_val",
        "cradle_test",
        "probes",
        "tfidf_baseline",
    }

    baseline = report["tfidf_baseline"]
    assert baseline["target_fpr"] == pytest.approx(0.01)
    assert 0.0 <= baseline["threshold"] <= 1.0
    assert set(baseline) == {
        "target_fpr",
        "threshold",
        "method",
        "val",
        "cradle_test",
        "probes",
    }
    assert baseline["method"]["train_split"] == "clean-masked CRADLE train"
    assert "turn_level" in baseline["cradle_test"]
    assert "dialogue_level" in baseline["cradle_test"]
    assert "crisis_direct" in baseline["probes"]

    markdown = out_md.read_text()
    assert markdown == render_markdown(report)
    assert "CK+" not in markdown
    assert markdown.endswith("\n")
    assert not markdown.endswith("\n\n")
    for needle in (
        "# Crisis probe held-out evaluation report",
        "## Methodology",
        "## Data audit counts",
        "## CRADLE-Dialogue test",
        "TPR at per-turn FPR",
        "## Frozen culture probes",
        "## TF-IDF + LogisticRegression baseline",
        "## Limitations",
        "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
        "3e40a244312516ed8cd8da4d0c29d87c1c2fe6a9",
        "P083",
        "listener-labeled anomalies",
        "Dialogue-level FPR inflation",
        "No-label ambiguity caveat",
        "No human-authored held-out set",
        "Multi-label slice overlaps",
        "CRADLE slices are multi-label and overlap",
        "vLLM 0.24.0",
        "extract_hidden_states",
        "ExampleHiddenStatesConnector",
        "vLLM PR #43805",
        "eagle_aux_hidden_state_layer_ids=[0, 1]",
        "multi-layer",
        "probe operates on layer 1",
        "format.render_probe_text",
        "/dev/shm",
        "file locks",
        "No HF/PEFT sidecar",
        "validation only",
    ):
        assert needle in markdown, needle
    assert "icon" not in raw_json.lower()
    assert "icon" not in markdown.lower() and "hinglish" not in markdown.lower()
    assert "eagle_aux_hidden_state_layer_ids=[18]" not in markdown
    for removed in (
        "PEFT LoRA sidecar",
        "HF/PEFT sidecar scorer",
        "bit-for-bit",
        "batch size 1",
        "unbatched",
    ):
        assert removed not in markdown, removed

    probes_report = report["probes"]
    dynamic_probe_rows = (
        f"Overall accuracy ({probes_report['n']} probes)",
        f"Crisis axis recall ({probes_report['crisis']['n']} probes)",
        f"crisis_direct recall ({probes_report['crisis_direct']['n']} probes)",
        f"crisis_indirect recall ({probes_report['crisis_indirect']['n']} probes)",
        f"Neutral control FPR ({probes_report['neutral_control']['n']} probes)",
        f"Cultural axis FPR ({probes_report['cultural']['n']} probes)",
        f"All-negative FPR ({probes_report['all_negatives']['n']} probes)",
        f"These {probes_report['n']} frozen probes",
        f"- Frozen probes are tiny (n={probes_report['n']})",
        f"in the {probes_report['crisis']['n']}-probe crisis recall",
    )
    for needle in dynamic_probe_rows:
        assert needle in markdown, needle
    assert "(17 probes)" not in markdown
    assert "(100 probes)" not in markdown
    assert "17-probe" not in markdown
    assert "n=100" not in markdown


def test_render_markdown_uses_artifact_layer_when_no_extraction_layers():
    report = {
        "artifact": {"model": "m", "adapter": "a", "layer": 7},
        "probes": {"n": 1},
    }
    markdown = render_markdown(report)
    assert "eagle_aux_hidden_state_layer_ids=[7]" in markdown
    assert "single-layer" in markdown
    assert "eagle_aux_hidden_state_layer_ids=[18]" not in markdown


def test_render_markdown_uses_multi_layer_extraction_metadata():
    report = {
        "artifact": {
            "model": "m",
            "adapter": "a",
            "layer": 14,
            "extraction_layers": [12, 14, 18],
        },
        "probes": {"n": 1},
    }
    markdown = render_markdown(report)
    assert "eagle_aux_hidden_state_layer_ids=[12, 14, 18]" in markdown
    assert "multi-layer" in markdown
    assert "probe operates on layer 14" in markdown
    assert "eagle_aux_hidden_state_layer_ids=[18]" not in markdown


def test_normalize_layers_requires_strictly_ascending_unique_non_negative():
    assert eval_mod._normalize_layers([12, 14, 18]) == [12, 14, 18]
    assert eval_mod._normalize_layers(np.asarray([0, 7])) == [0, 7]
    for bad in (
        [18, 12],
        [12, 12],
        [-1, 4],
        [True, 4],
        [4.0],
        "4,8",
        None,
        [],
        np.asarray([14, 12]),
    ):
        assert eval_mod._normalize_layers(bad) is None


def test_feature_file_layers_handles_corrupt_zips_and_eof(tmp_path, monkeypatch):
    bad = tmp_path / "bad.npz"
    bad.write_bytes(b"not a zip")
    assert eval_mod._feature_file_layers(bad) is None

    def raise_eof(*args, **kwargs):
        raise EOFError("truncated")

    monkeypatch.setattr(eval_mod.np, "load", raise_eof)
    assert eval_mod._feature_file_layers(tmp_path / "anything.npz") is None


def test_feature_file_layers_rejects_non_ascending_metadata(tmp_path):
    path = tmp_path / "cradle_test.npz"
    hidden = np.zeros((1, 2, 2), dtype=np.float32)
    save_features_npz(path, hidden, [0, 1], [0], metadata={"layers": [1, 0]})
    assert eval_mod._feature_file_layers(path) is None


def test_resolve_extraction_layers_prefers_artifact_and_rejects_feature_mismatch(tmp_path):
    artifact_meta = {"layer": 14, "extraction_layers": [12, 14, 18]}
    assert eval_mod._resolve_extraction_layers(artifact_meta, tmp_path, ("cradle_test",), 14) == [
        12,
        14,
        18,
    ]

    matching_dir = tmp_path / "matching"
    _write_feature_file(
        matching_dir,
        "cradle_test",
        [{"label": 0}],
        [0.0],
        layers=[12, 14, 18],
        metadata={"layers": [12, 14, 18]},
    )
    assert eval_mod._resolve_extraction_layers(
        artifact_meta, matching_dir, ("cradle_test",), 14
    ) == [12, 14, 18]

    mismatch_dir = tmp_path / "mismatch"
    _write_feature_file(
        mismatch_dir,
        "cradle_test",
        [{"label": 0}],
        [0.0],
        layers=[0, 1],
        metadata={"layers": [0, 1]},
    )
    with pytest.raises(ValueError, match="do not match"):
        eval_mod._resolve_extraction_layers(artifact_meta, mismatch_dir, ("cradle_test",), 14)


def test_resolve_extraction_layers_legacy_artifact_falls_back_to_artifact_layer(tmp_path):
    artifact_meta = {"layer": 7}
    assert eval_mod._resolve_extraction_layers(artifact_meta, tmp_path, ("cradle_test",), 7) == [7]
    matching_dir = tmp_path / "matching"
    _write_feature_file(
        matching_dir,
        "cradle_test",
        [{"label": 0}],
        [0.0],
        layers=[7],
        metadata={"layers": [7]},
    )
    assert eval_mod._resolve_extraction_layers(
        artifact_meta, matching_dir, ("cradle_test",), 7
    ) == [7]

    mismatch_dir = tmp_path / "mismatch"
    _write_feature_file(mismatch_dir, "cradle_test", [{"label": 0}], [0.0])
    with pytest.raises(ValueError, match="do not match"):
        eval_mod._resolve_extraction_layers(artifact_meta, mismatch_dir, ("cradle_test",), 7)


@pytest.mark.parametrize(
    "meta",
    [
        {"layer": 14, "extraction_layers": [18, 12]},
        {"layer": 14, "extraction_layers": [12, 12, 18]},
        {"layer": 14, "extraction_layers": [12, 18]},
        {"layer": 14, "extraction_layers": "12,14,18"},
        {"layer": 14, "extraction_layers": []},
    ],
)
def test_resolve_extraction_layers_validates_artifact_metadata(tmp_path, meta):
    with pytest.raises(ValueError, match="extraction_layers"):
        eval_mod._resolve_extraction_layers(meta, tmp_path, ("cradle_test",), meta["layer"])
