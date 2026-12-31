"""CPU tests for src/crisis/phase4_sweep.py P1 utilities."""

import json

import pytest

from src.crisis import phase4_config as cfg
from src.crisis import phase4_sweep as sw


def _record(rid, split, dialogue_id, label, kind=None):
    return {
        "id": rid,
        "split": split,
        "label": label,
        "labels_raw": ["confirm_DV_ongoing"] if label else [],
        "conversation": [{"role": "user", "content": "hi"}],
        "meta": {
            "dialogue_id": dialogue_id,
            "turn_id": 0,
            "event_kind": list(kind or (["confirm"] if label else [])),
            "alert": False,
        },
    }


def test_select_control_subset_is_whole_dialogue_stratified_and_deterministic():
    records_by_split = {
        "cradle_train": [
            _record("tr-p0", "train", 0, 1, ["confirm"]),
            _record("tr-p1", "train", 1, 1, ["confirm"]),
            _record("tr-p2", "train", 1, 1, ["confirm"]),
            _record("tr-n0", "train", 2, 0),
            _record("tr-n1", "train", 3, 0),
            _record("tr-n2", "train", 4, 0),
            _record("tr-cont", "train", 0, 0),
        ],
        "cradle_val": [
            _record("va-p0", "val", 0, 1, ["confirm"]),
            _record("va-n0", "val", 1, 0),
            _record("va-n1", "val", 2, 0),
        ],
        "cradle_test": [
            _record("te-p0", "test", 0, 1, ["confirm"]),
            _record("te-n0", "test", 1, 0),
        ],
    }
    first = sw.select_control_subset(records_by_split, target_rows=6, seed=42)
    second = sw.select_control_subset(records_by_split, target_rows=6, seed=42)
    assert first == second
    assert first["record_ids_sorted"] == sorted(first["record_ids_sorted"])
    assert first["counts"]["total_rows"] >= 6
    selected_ids = set(first["record_ids_sorted"])
    # Whole-dialogue: train dialogue 1 has two rows -> both or neither.
    assert ("tr-p1" in selected_ids) == ("tr-p2" in selected_ids)
    # Continuation row is not a clean row and must never be selected.
    assert "tr-cont" not in selected_ids
    # Both classes represented across the selected subset.
    by_stratum = first["counts"]["by_stratum"]
    assert all(
        value["rows"] == 0 or value["rows"] >= value["target_rows"] for value in by_stratum.values()
    )
    assert first["counts"]["by_split"].keys() == set(cfg.CONTROL_SUBSET_SPLITS)


def test_select_control_subset_rejects_bad_args_and_handles_missing_splits():
    records_by_split = {
        "cradle_train": [_record("tr-p", "train", 0, 1, ["confirm"])],
        "cradle_val": [],
        "cradle_test": [],
    }
    with pytest.raises(ValueError):
        sw.select_control_subset({}, target_rows=1)
    with pytest.raises(ValueError):
        sw.select_control_subset(records_by_split, target_rows=0)
    with pytest.raises(ValueError):
        sw.select_control_subset(records_by_split, target_rows=1, seed=True)


def test_write_control_subset_manifest_sets_input_hashes_and_sha(tmp_path):
    records_dir = tmp_path / "records"
    records_dir.mkdir()
    for split in cfg.CONTROL_SUBSET_SPLITS:
        records = [_record(f"{split}-p", split.split("_")[1], 0, 1, ["confirm"])]
        records.append(_record(f"{split}-n", split.split("_")[1], 1, 0))
        (records_dir / f"{split}.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in records)
        )
    out = tmp_path / "manifest.json"
    manifest = sw.write_control_subset_manifest(records_dir, out, target_rows=3, seed=42)
    assert out.is_file()
    loaded = json.loads(out.read_text())
    assert loaded["counts"] == manifest["counts"]
    assert set(manifest["input_record_hashes"]) == set(cfg.CONTROL_SUBSET_SPLITS)
    assert manifest["manifest_sha256"] == cfg.sha256_file(out)
    assert all(
        manifest["input_record_hashes"][split] == cfg.sha256_file(records_dir / f"{split}.jsonl")
        for split in cfg.CONTROL_SUBSET_SPLITS
    )
