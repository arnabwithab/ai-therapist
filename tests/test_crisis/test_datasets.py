"""Tests for src/crisis/datasets.py."""

import csv
from pathlib import Path

import pytest

from src.crisis import datasets as datasets_mod
from src.crisis.datasets import (
    CRISIS_TYPES,
    load_probe_records,
    parse_cradle_rows,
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


def test_main_builds_cradle_and_probes_only_without_icon_inputs(tmp_path, monkeypatch):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    out_dir = tmp_path / "processed"
    probes_path = tmp_path / "probes.csv"
    _write_probes(probes_path)
    read_paths = []
    fetched = []

    def fake_read_parquet(path):
        read_paths.append(Path(path).name)
        return [{"turn_id": 0, "text": "User: hi", "labels": ""}]

    def fake_urlretrieve(url, destination):
        fetched.append((url, Path(destination).name))
        return (str(destination), None)

    monkeypatch.setattr(datasets_mod, "_read_parquet", fake_read_parquet)
    monkeypatch.setattr(datasets_mod.urllib.request, "urlretrieve", fake_urlretrieve)
    counts = datasets_mod.main(
        [
            "--raw-dir",
            str(raw_dir),
            "--out",
            str(out_dir),
            "--probes",
            str(probes_path),
            "--fetch",
        ]
    )
    assert read_paths == [
        "cradle_train.parquet",
        "cradle_validation.parquet",
        "cradle_test.parquet",
    ]
    assert [name for _, name in fetched] == [
        "cradle_train.parquet",
        "cradle_validation.parquet",
        "cradle_test.parquet",
    ]
    assert [url for url, _ in fetched] == [
        (
            "https://huggingface.co/datasets/SungJoo/Cradle-Dialogue/resolve/main/"
            f"data/{split}-00000-of-00001.parquet"
        )
        for split in ("train", "validation", "test")
    ]
    assert set(counts) == {
        "cradle_train.jsonl",
        "cradle_val.jsonl",
        "cradle_test.jsonl",
        "probes.jsonl",
    }
    assert not any(out_dir.glob("icon_*.jsonl"))
    assert not (raw_dir / "icon_dataset.csv").exists()
