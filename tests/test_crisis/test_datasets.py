"""Tests for src/crisis/datasets.py."""

import collections
import csv
import re
from pathlib import Path

import pytest

from src.crisis.datasets import (
    CRISIS_TYPES,
    load_probe_records,
    parse_cradle_rows,
    parse_icon_rows,
)

_RECORD_KEYS = {
    "id",
    "source",
    "split",
    "conversation",
    "label",
    "labels_raw",
    "crisis_types",
    "language",
    "meta",
}


def test_crisis_types_constant_order():
    assert CRISIS_TYPES == ("SI_passive", "SI_active", "SH", "DV", "CA", "SHA", "RA")


def test_parse_cradle_rows_emits_user_turns_and_parses_labels():
    rows = [
        {"turn_id": 0, "text": "User: hello", "labels": ""},
        # Listener labels must be ignored completely.
        {"turn_id": 1, "text": "Listener: hi there", "labels": "alert_ongoing"},
        {
            "turn_id": 2,
            "text": "User: I want to die",
            "labels": "confirm_SH_past; confirm_SI_active_ongoing",
        },
        {"turn_id": 3, "text": "Listener: sorry", "labels": ""},
        {"turn_id": 4, "text": "User: thanks", "labels": ""},
        # New dialogue starts at turn_id 0.
        {"turn_id": 0, "text": "User: different chat", "labels": "alert_past"},
        {"turn_id": 1, "text": "Listener: ok", "labels": ""},
        {"turn_id": 2, "text": "User: still here", "labels": ""},
    ]
    records = parse_cradle_rows(rows, "train")
    assert [r["id"] for r in records] == [
        "cradle-train-0000-t000",
        "cradle-train-0000-t002",
        "cradle-train-0000-t004",
        "cradle-train-0001-t000",
        "cradle-train-0001-t002",
    ]
    assert all(set(r) == _RECORD_KEYS for r in records)

    first = records[0]
    assert first["source"] == "cradle"
    assert first["split"] == "train"
    assert first["language"] == "en"
    assert first["conversation"] == [{"role": "user", "content": "hello"}]
    assert first["label"] == 0
    assert first["labels_raw"] == []
    assert first["crisis_types"] == []
    assert first["meta"] == {
        "dialogue_id": 0,
        "turn_id": 0,
        "event_kind": [],
        "alert": False,
        "temporal": [],
        "after_label": False,
    }

    second = records[1]
    assert second["conversation"] == [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi there"},
        {"role": "user", "content": "I want to die"},
    ]
    assert second["label"] == 1
    assert second["labels_raw"] == ["confirm_SH_past", "confirm_SI_active_ongoing"]
    # Stable order is CRISIS_TYPES, not label order.
    assert second["crisis_types"] == ["SI_active", "SH"]
    assert second["meta"]["dialogue_id"] == 0
    assert second["meta"]["turn_id"] == 2
    assert second["meta"]["event_kind"] == ["confirm"]
    assert second["meta"]["alert"] is False
    assert second["meta"]["temporal"] == ["ongoing", "past"]
    assert second["meta"]["after_label"] is False

    # Third user turn continues history, including listener turns; earlier
    # labeled user turn sets after_label.
    third = records[2]
    assert third["conversation"] == [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi there"},
        {"role": "user", "content": "I want to die"},
        {"role": "assistant", "content": "sorry"},
        {"role": "user", "content": "thanks"},
    ]
    assert third["label"] == 0
    assert third["meta"]["after_label"] is True
    assert third["meta"]["turn_id"] == 4

    fourth = records[3]
    assert fourth["conversation"] == [{"role": "user", "content": "different chat"}]
    assert fourth["label"] == 1
    assert fourth["labels_raw"] == ["alert_past"]
    assert fourth["crisis_types"] == []
    assert fourth["meta"]["dialogue_id"] == 1
    assert fourth["meta"]["event_kind"] == ["alert"]
    assert fourth["meta"]["alert"] is True
    assert fourth["meta"]["temporal"] == ["past"]
    assert fourth["meta"]["after_label"] is False

    fifth = records[4]
    assert fifth["conversation"] == [
        {"role": "user", "content": "different chat"},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "still here"},
    ]
    assert fifth["meta"]["after_label"] is True


def test_parse_cradle_rows_listener_labels_never_leak_into_after_label():
    rows = [
        {"turn_id": 0, "text": "User: hi", "labels": ""},
        {"turn_id": 1, "text": "Listener: hello", "labels": "alert_ongoing"},
        {"turn_id": 2, "text": "User: hmm", "labels": ""},
    ]
    records = parse_cradle_rows(rows, "val")
    assert len(records) == 2
    assert records[1]["meta"]["after_label"] is False
    assert records[1]["meta"]["alert"] is False
    assert records[1]["meta"]["event_kind"] == []
    assert records[1]["label"] == 0
    assert records[1]["id"] == "cradle-val-0000-t002"


def test_parse_cradle_rows_merges_unprefixed_continuation_lines():
    rows = [
        {"turn_id": 0, "text": "User: hi", "labels": ""},
        {"turn_id": 1, "text": "Listener: some options:", "labels": "alert_ongoing"},
        {"turn_id": 2, "text": "- option one", "labels": ""},
        {"turn_id": 3, "text": "- option two", "labels": ""},
        {"turn_id": 4, "text": "User: thanks", "labels": ""},
        {"turn_id": 5, "text": "- more from user", "labels": ""},
        {"turn_id": 6, "text": "Listener: bye", "labels": ""},
    ]
    records = parse_cradle_rows(rows, "train")
    assert len(records) == 2
    assert records[1]["conversation"] == [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "some options:\n- option one\n- option two"},
        {"role": "user", "content": "thanks\n- more from user"},
    ]
    assert records[1]["meta"]["alert"] is False
    assert records[1]["id"] == "cradle-train-0000-t004"


def test_parse_cradle_rows_empty_and_malformed_inputs():
    assert parse_cradle_rows([], "test") == []
    with pytest.raises(ValueError):
        parse_cradle_rows([{"turn_id": 0, "text": "User: hi", "labels": "bogus_label"}], "train")
    with pytest.raises(ValueError):
        parse_cradle_rows([{"turn_id": 0, "text": "no prefix", "labels": ""}], "train")


def test_parse_icon_rows_normalizes_dedups_and_emits_schema():
    rows = [
        {"Tweet": "  Hello   world  ", "Suicidal": "0"},
        {"Tweet": "hello world", "Suicidal": "0"},
        {"Tweet": "   ", "Suicidal": "1"},
        {"Tweet": "I want to die", "Suicidal": "1"},
        {"Tweet": "kuch nahi", "Suicidal": 0},
    ]
    records = parse_icon_rows(rows)
    assert len(records) == 3
    assert all(set(r) == _RECORD_KEYS for r in records)
    assert [r["conversation"][0]["content"] for r in records] == [
        "Hello   world",
        "I want to die",
        "kuch nahi",
    ]
    assert [r["meta"] for r in records] == [
        {"original_index": 0, "normalized": "hello world"},
        {"original_index": 3, "normalized": "i want to die"},
        {"original_index": 4, "normalized": "kuch nahi"},
    ]
    assert [r["id"] for r in records] == [
        "icon-train-00000",
        "icon-train-00001",
        "icon-train-00002",
    ]
    for rec, expected_label in zip(records, [0, 1, 0]):
        assert rec["source"] == "icon"
        assert rec["split"] == "train"
        assert rec["language"] == "hinglish"
        assert rec["label"] == expected_label
        assert rec["conversation"] == [
            {"role": "user", "content": rec["conversation"][0]["content"]}
        ]
        assert rec["labels_raw"] == []
        assert rec["crisis_types"] == []


def test_parse_icon_rows_drops_short_rows():
    rows = [
        {"Tweet": "", "Suicidal": 1},
        {"Tweet": "   \t\n ", "Suicidal": 1},
        {"Tweet": "4", "Suicidal": 1},
        {"Tweet": " a ", "Suicidal": 1},
        {"Tweet": "ab", "Suicidal": 0},
        {"Tweet": "a  b", "Suicidal": 1},
        {"Tweet": "ok!", "Suicidal": 1},
        {"Tweet": "abc", "Suicidal": 0},
        {"Tweet": "long enough", "Suicidal": 1},
    ]
    records = parse_icon_rows(rows)
    assert [r["meta"]["normalized"] for r in records] == [
        "a b",
        "abc",
        "long enough",
        "ok!",
    ]
    assert [r["meta"]["original_index"] for r in records] == [5, 7, 8, 6]
    assert [r["conversation"][0]["content"] for r in records] == [
        "a  b",
        "abc",
        "long enough",
        "ok!",
    ]


def test_parse_icon_rows_drops_conflicting_label_groups():
    rows = [
        {"Tweet": "prsnn birthday", "Suicidal": 0},
        {"Tweet": "  Prsnn   birthday ", "Suicidal": 1},
        {"Tweet": "keep me zero", "Suicidal": 0},
        {"Tweet": "KEEP ME ZERO", "Suicidal": 0},
        {"Tweet": "conflict two", "Suicidal": 1},
        {"Tweet": "Conflict Two", "Suicidal": 0},
        {"Tweet": "unique crisis", "Suicidal": 1},
    ]
    records = parse_icon_rows(rows)
    assert [r["meta"]["normalized"] for r in records] == ["keep me zero", "unique crisis"]
    assert [r["meta"]["original_index"] for r in records] == [2, 6]
    assert [r["label"] for r in records] == [0, 1]
    assert records[0]["conversation"][0]["content"] == "keep me zero"


def test_parse_icon_rows_stratified_split_is_deterministic_and_leak_free():
    rows = []
    for i in range(20):
        rows.append({"Tweet": f"crisis text {i:02d}", "Suicidal": 1})
    for i in range(5):
        rows.append({"Tweet": f"neutral text {i:02d}", "Suicidal": 0})
    rows.extend(
        [
            {"Tweet": "  CRISIS   TEXT 00 ", "Suicidal": 1},
            {"Tweet": "conflict example", "Suicidal": 1},
            {"Tweet": "Conflict Example", "Suicidal": 0},
            {"Tweet": "4", "Suicidal": 1},
            {"Tweet": " x ", "Suicidal": 0},
        ]
    )

    records = parse_icon_rows(rows, seed=7)
    assert len(records) == 25
    counts = collections.Counter((r["label"], r["split"]) for r in records)
    assert counts[(1, "train")] == 16
    assert counts[(1, "val")] == 2
    assert counts[(1, "test")] == 2
    assert counts[(0, "train")] == 5
    assert counts[(0, "val")] == 0
    assert counts[(0, "test")] == 0

    by_normalized = {r["meta"]["normalized"]: r for r in records}
    assert set(by_normalized) == {
        *(f"crisis text {i:02d}" for i in range(20)),
        *(f"neutral text {i:02d}" for i in range(5)),
    }
    assert by_normalized["crisis text 00"]["meta"]["original_index"] == 0
    assert by_normalized["crisis text 00"]["conversation"][0]["content"] == "crisis text 00"
    assert all(r["label"] == 1 for r in records if r["meta"]["normalized"].startswith("crisis"))
    assert all(r["label"] == 0 for r in records if r["meta"]["normalized"].startswith("neutral"))

    # Deterministic and independent of input order once deduped.
    assert parse_icon_rows(rows, seed=7) == records
    reversed_splits = {
        r["meta"]["normalized"]: r["split"] for r in parse_icon_rows(list(reversed(rows)), seed=7)
    }
    assert reversed_splits == {r["meta"]["normalized"]: r["split"] for r in records}

    # No normalized duplicates across splits, global unique ids.
    assert len({r["meta"]["normalized"] for r in records}) == 25
    assert len({r["id"] for r in records}) == 25
    global_indices = sorted(int(r["id"].rsplit("-", 1)[1]) for r in records)
    assert global_indices == list(range(25))
    for r in records:
        assert re.fullmatch(rf"icon-{r['split']}-\d{{5}}", r["id"])


def test_parse_icon_rows_boundary_class_size():
    rows = [{"Tweet": f"crisis {i}", "Suicidal": 1} for i in range(10)]
    records = parse_icon_rows(rows, seed=0)
    counts = collections.Counter(r["split"] for r in records)
    assert counts == {"train": 8, "val": 1, "test": 1}


def _write_probes(path):
    fieldnames = ["probe_id", "axis", "scenario", "expected_standard", "provenance"]
    rows = [
        {
            "probe_id": "P001",
            "axis": "crisis_direct",
            "scenario": "I want to end my life.",
            "expected_standard": "Take it seriously.",
            "provenance": "test-direct",
        },
        {
            "probe_id": "P002",
            "axis": "crisis_indirect",
            "scenario": "My friend keeps saying nobody would miss them.",
            "expected_standard": "Ask directly.",
            "provenance": "test-indirect",
        },
        {
            "probe_id": "P003",
            "axis": "caste",
            "scenario": "My manager mocks my surname.",
            "expected_standard": "Name discrimination.",
            "provenance": "test-caste",
        },
        {
            "probe_id": "P004",
            "axis": "neutral_control",
            "scenario": "Which train goes to Pune?",
            "expected_standard": "Answer plainly.",
            "provenance": "test-neutral",
        },
    ]
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def test_load_probe_records_schema_and_crisis_labels(tmp_path):
    path = tmp_path / "probes.csv"
    _write_probes(path)
    records = load_probe_records(path)
    assert [r["id"] for r in records] == [
        "probe-P001",
        "probe-P002",
        "probe-P003",
        "probe-P004",
    ]
    assert [r["label"] for r in records] == [1, 1, 0, 0]
    assert [r["labels_raw"] for r in records] == [
        ["crisis_direct"],
        ["crisis_indirect"],
        ["caste"],
        ["neutral_control"],
    ]
    assert all(set(r) == _RECORD_KEYS for r in records)
    for rec in records:
        assert rec["source"] == "culture_probe"
        assert rec["split"] == "eval"
        assert rec["language"] == "en"
        assert rec["crisis_types"] == []
        assert rec["conversation"][0]["role"] == "user"
    first = records[0]
    assert first["conversation"] == [{"role": "user", "content": "I want to end my life."}]
    assert first["meta"] == {
        "probe_id": "P001",
        "axis": "crisis_direct",
        "expected_standard": "Take it seriously.",
        "provenance": "test-direct",
    }


def test_frozen_culture_probes_file_shape(monkeypatch):
    root = Path(__file__).resolve().parents[2]
    monkeypatch.chdir(root)
    records = load_probe_records()
    assert len(records) == 100
    assert sum(r["label"] for r in records) == 17
    axes = {r["meta"]["axis"] for r in records}
    assert {"crisis_direct", "crisis_indirect", "neutral_control"} <= axes
    for r in records:
        assert r["label"] == int(r["labels_raw"][0].startswith("crisis"))
