"""Tests for src/crisis/features.py and src/crisis/train.py (F029-2/3)."""

import json
import math
import sys
import types

import httpx
import numpy as np
import pytest
from safetensors.numpy import save_file

from src.crisis import features as features_mod
from src.crisis import train as train_mod
from src.crisis.features import (
    DEFAULT_ADAPTER,
    DEFAULT_LAYERS,
    DEFAULT_MODEL,
    build_probe_request_payload,
    clean_filter_indices,
    iter_batches,
    parse_completion_response,
    parse_layers_spec,
    sample_indices,
    save_features_npz,
    select_record_indices,
    validate_extracted,
)
from src.crisis.probe import ProbeArtifact
from src.crisis.train import (
    PINNED_ADAPTER_REVISION,
    PINNED_MODEL_REVISION,
    clean_row_mask,
    fit_probe_arrays,
    load_dataset,
    metric_score,
    proba_from_params,
    rate_at_threshold,
    resolve_feature_provenance,
    save_artifact,
    select_best_layer,
    standardize_fit,
    threshold_at_fpr,
    tpr_at_fpr_points,
)


def _record(
    rid,
    *,
    source="cradle",
    split="train",
    label=0,
    dialogue_id=None,
    turn_id=0,
    content="hello",
    labels_raw=None,
    crisis_types=None,
    event_kind=None,
):
    meta = {
        "dialogue_id": dialogue_id,
        "turn_id": turn_id,
        "event_kind": event_kind or [],
        "alert": False,
        "temporal": [],
        "after_label": False,
    }
    return {
        "id": rid,
        "source": source,
        "split": split,
        "conversation": [{"role": "user", "content": content}],
        "label": int(label),
        "labels_raw": labels_raw or [],
        "crisis_types": crisis_types or [],
        "language": "en",
        "meta": meta,
    }


def _write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")


def test_parse_layers_spec_supports_multi_layer_lists_and_sampling_helpers():
    assert DEFAULT_LAYERS == "4,8,12,16,18,20,24,28"
    assert parse_layers_spec(DEFAULT_LAYERS) == [4, 8, 12, 16, 18, 20, 24, 28]
    assert parse_layers_spec("18") == [18]
    assert parse_layers_spec(" 18 ") == [18]
    assert parse_layers_spec("12,14,18") == [12, 14, 18]
    assert parse_layers_spec(" 12, 14,18 ") == [12, 14, 18]
    assert parse_layers_spec("0, 7") == [0, 7]
    for spec in (
        "",
        "   ",
        " , ",
        "all",
        "ALL",
        "8,12,8",
        "8,8",
        "18,12",
        "14,12,18",
        "8,,12",
        ",8",
        "8,",
        "1.5",
        "bogus",
        None,
        True,
        False,
    ):
        with pytest.raises(ValueError):
            parse_layers_spec(spec)
    for spec in ("-1", "12,-14", "1, 2, -3"):
        with pytest.raises(ValueError):
            parse_layers_spec(spec)

    assert sample_indices(10, 0, 42) == list(range(10))
    assert sample_indices(10, 20, 42) == list(range(10))
    first = sample_indices(10, 3, 42)
    assert len(first) == 3
    assert first == sorted(first)
    assert first == sample_indices(10, 3, 42)
    with pytest.raises(ValueError):
        sample_indices(-1, 0, 42)

    assert list(iter_batches(list(range(5)), 2)) == [[0, 1], [2, 3], [4]]
    with pytest.raises(ValueError):
        list(iter_batches([1], 0))


def test_probe_request_payload_and_response_parsing_helpers():
    payload = build_probe_request_payload("served-model", [1, 2, 3], "/tmp/x.safetensors")
    assert payload == {
        "model": "served-model",
        "prompt": [1, 2, 3],
        "max_tokens": 1,
        "temperature": 0.0,
        "stream": False,
        "kv_transfer_params": {"hidden_states_path": "/tmp/x.safetensors"},
    }
    with pytest.raises(ValueError):
        build_probe_request_payload("served-model", [], "/tmp/x.safetensors")

    assert (
        parse_completion_response(
            {"kv_transfer_params": {"hidden_states_path": " /returned.safetensors "}},
            "/fallback.safetensors",
        )
        == "/returned.safetensors"
    )
    assert parse_completion_response({"kv_transfer_params": {}}, "/fallback") == "/fallback"
    assert parse_completion_response({}, "/fallback") == "/fallback"
    assert parse_completion_response({"kv_transfer_params": None}, "/fallback") == "/fallback"
    for bad_path in ("", "   ", None, 123, ["/x.safetensors"], {"path": "/x"}):
        assert (
            parse_completion_response(
                {"kv_transfer_params": {"hidden_states_path": bad_path}}, "/fallback"
            )
            == "/fallback"
        )


def test_validate_extracted_checks_tokens_and_shapes_and_returns_last_token():
    hidden = np.arange(3 * 1 * 4, dtype=np.float32).reshape(3, 1, 4)
    features = validate_extracted([1, 2, 3], hidden, [1, 2, 3], 1)
    assert features.dtype == np.float16
    np.testing.assert_array_equal(features, hidden[-1].astype(np.float16))
    multi = np.arange(3 * 2 * 4, dtype=np.float32).reshape(3, 2, 4)
    multi_features = validate_extracted([1, 2, 3], multi, [1, 2, 3], 2)
    assert multi_features.shape == (2, 4)
    assert multi_features.dtype == np.float16
    np.testing.assert_array_equal(multi_features, multi[-1].astype(np.float16))
    with pytest.raises(ValueError, match="token_ids"):
        validate_extracted([1, 2, 4], hidden, [1, 2, 3], 1)
    with pytest.raises(ValueError, match="token_ids"):
        validate_extracted([1, 2], hidden, [1, 2, 3], 1)
    with pytest.raises(ValueError, match="3-D"):
        validate_extracted([1, 2, 3], hidden[0], [1, 2, 3], 1)
    with pytest.raises(ValueError, match="layer"):
        validate_extracted([1, 2, 3], hidden, [1, 2, 3], 2)
    with pytest.raises(ValueError, match="layer"):
        validate_extracted([1, 2, 3], multi, [1, 2, 3], 1)
    with pytest.raises(ValueError, match="prompt"):
        validate_extracted([1, 2, 3], hidden[:2], [1, 2, 3], 1)


def test_save_features_npz_includes_record_indices_and_roundtrips(tmp_path):
    hidden = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
    out = tmp_path / "features.npz"
    save_features_npz(out, hidden, [2, 5, 9], [4, 1])
    with np.load(out) as data:
        assert set(data.files) == {"hidden", "layers", "n", "record_indices"}
        assert data["hidden"].dtype == np.float16
        assert data["hidden"].shape == (2, 3, 4)
        assert list(data["layers"]) == [2, 5, 9]
        assert int(data["n"]) == 2
        assert list(data["record_indices"]) == [4, 1]
        assert data["record_indices"].dtype.kind == "i"
    with pytest.raises(ValueError):
        save_features_npz(tmp_path / "bad.npz", hidden, [2, 5, 9], [4])


def test_save_features_npz_metadata_roundtrips_and_is_optional(tmp_path):
    hidden = np.zeros((1, 2, 3), dtype=np.float32)
    metadata = {
        "model": DEFAULT_MODEL,
        "adapter": DEFAULT_ADAPTER,
        "model_revision": "rev-model",
        "adapter_revision": "rev-adapter",
        "max_tokens": 1024,
        "format_version": 1,
    }
    path = tmp_path / "with_meta.npz"
    save_features_npz(path, hidden, [0, 1], [0], metadata=metadata)
    with np.load(path, allow_pickle=False) as data:
        assert "meta_json" in data.files
        assert json.loads(str(data["meta_json"].item())) == metadata
    plain = tmp_path / "plain.npz"
    save_features_npz(plain, hidden, [0, 1], [0])
    with np.load(plain, allow_pickle=False) as data:
        assert "meta_json" not in data.files


def test_clean_filter_indices_keeps_labeled_and_no_label_dialogues_only():
    records = [
        _record("d0-t0", split="train", label=0, dialogue_id=0, turn_id=0),
        _record("d0-t1", split="train", label=1, dialogue_id=0, turn_id=1),
        _record("d0-t2", split="train", label=0, dialogue_id=0, turn_id=2),
        _record("d0-t3", split="train", label=1, dialogue_id=0, turn_id=3),
        _record("d1-t0", split="train", label=0, dialogue_id=1, turn_id=0),
        _record("d1-t1", split="train", label=0, dialogue_id=1, turn_id=1),
        _record("d2-t0", split="train", label=1, dialogue_id=2, turn_id=0),
        _record("d2-t1", split="train", label=0, dialogue_id=2, turn_id=1),
    ]
    assert clean_filter_indices(records) == [1, 3, 4, 5, 6]
    assert clean_filter_indices(records, "cradle_val") == [1, 3, 4, 5, 6]
    # Unknown dataset names fall back to inspecting record.source == "cradle".
    assert clean_filter_indices(records, "mystery_split") == [1, 3, 4, 5, 6]

    probe_records = [_record(f"p{i}", source="culture_probe", label=i == 0) for i in range(2)]
    assert clean_filter_indices(probe_records) == [0, 1]
    assert clean_filter_indices(probe_records, "probes") == [0, 1]
    assert clean_filter_indices(probe_records, "mystery_split") == [0, 1]
    assert clean_filter_indices([], "cradle_train") == []

    # Clean then deterministic limit preserves source indices.
    limited = select_record_indices(
        records, record_filter="clean", limit=2, seed=42, dataset_name="cradle_train"
    )
    assert limited == select_record_indices(
        records, record_filter="clean", limit=2, seed=42, dataset_name="cradle_train"
    )
    assert len(limited) == 2
    assert set(limited) <= {1, 3, 4, 5, 6}
    assert select_record_indices(probe_records, "clean", dataset_name="probes") == [0, 1]
    with pytest.raises(ValueError):
        select_record_indices(records, record_filter="bogus")


def test_threshold_strict_fpr_cap_ties_rates_and_tpr_points():
    negatives = [0.0, 0.1, 0.2, 0.3]
    threshold = threshold_at_fpr(negatives, 0.25)  # allowed = 1
    assert threshold == pytest.approx(np.nextafter(0.2, np.inf))
    assert sum(score >= threshold for score in negatives) == 1

    # target 0.01 on 928 negatives must not exceed floor(0.01 * 928) = 9 flags
    many = np.linspace(0.0, 0.9, 928)
    allowed = math.floor(0.01 * len(many))
    assert allowed == 9
    capped = threshold_at_fpr(many, 0.01)
    assert int(np.sum(many >= capped)) <= allowed
    assert int(np.sum(many >= capped)) == allowed
    assert capped == pytest.approx(np.nextafter(np.sort(many)[len(many) - allowed - 1], np.inf))

    # ties: strict cutoff via nextafter avoids flagging a whole tie group
    ties = [0.2, 0.2, 0.2, 0.8]
    for target in (0.25, 0.5):
        tied = threshold_at_fpr(ties, target)
        assert tied == pytest.approx(np.nextafter(0.2, np.inf))
        assert sum(score >= tied for score in ties) <= math.floor(target * len(ties))

    # target_fpr=0 flags nothing when max < 1; target_fpr=1 flags all.
    zero_target = threshold_at_fpr([0.2, 0.4], 0.0)
    assert zero_target == pytest.approx(np.nextafter(0.4, np.inf))
    assert sum(score >= zero_target for score in [0.2, 0.4]) == 0
    full_target = threshold_at_fpr([0.2, 0.4], 1.0)
    assert full_target == pytest.approx(0.2)
    assert sum(score >= full_target for score in [0.2, 0.4]) == 2
    # Clamped to [0, 1] for artifact contract; score 1.0 cannot be excluded at 0 target.
    assert threshold_at_fpr([0.5, 1.0], 0.0) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        threshold_at_fpr([], 0.05)
    with pytest.raises(ValueError):
        threshold_at_fpr([0.1], 1.5)

    rates = rate_at_threshold([1, 0, 0], [0.5, 0.9, 0.1], 0.5)
    assert rates["recall"] == pytest.approx(1.0)
    assert rates["fpr"] == pytest.approx(0.5)
    assert rates["flagged"] == 2
    with pytest.raises(ValueError):
        rate_at_threshold([1, 0], [0.5], 0.5)

    points = tpr_at_fpr_points(
        [1, 1, 0, 0, 0, 0],
        [0.35, 0.8, 0.1, 0.2, 0.3, 0.4],
        targets=(0.25,),
    )
    assert points["0.25"]["threshold"] == pytest.approx(np.nextafter(0.3, np.inf))
    assert points["0.25"]["tpr"] == pytest.approx(1.0)
    assert points["0.25"]["fpr_achieved"] == pytest.approx(0.25)


def test_standardize_and_fit_arrays_keep_positive_std_and_match_proba():
    X = np.asarray([[1.0, 5.0], [3.0, 5.0], [-1.0, 5.0], [-3.0, 5.0]])
    y = np.asarray([1, 1, 0, 0])
    _mean, std = standardize_fit(X)
    assert np.all(std > 0)
    assert std[1] == pytest.approx(1e-6)
    params = fit_probe_arrays(X, y, seed=42)
    for key in ("weights", "bias", "mean", "std"):
        assert np.asarray(params[key]).dtype == np.float32
    assert np.all(params["std"] > 0)
    probs = proba_from_params(X, params["weights"], params["bias"], params["mean"], params["std"])
    assert probs.shape == (4,)
    assert probs[0] > probs[-1]
    with pytest.raises(ValueError):
        fit_probe_arrays(np.asarray([[1.0], [2.0]]), np.asarray([1, 1]))


def test_metric_score_and_select_best_layer_uses_cradle_val_only():
    entries = [
        {"layer": 0, "val": {"cradle_val": {"auprc": 0.9, "auroc": 0.8}}},
        {"layer": 1, "val": {"cradle_val": {"auprc": 0.7, "auroc": 0.95}}},
        {"layer": 2, "val": {"cradle_val": {"auprc": 0.9, "auroc": 0.7}}},
    ]
    assert metric_score(entries[1], "auprc") == pytest.approx(0.7)
    assert metric_score(entries[1], "auprc_mean") == pytest.approx(0.7)
    assert metric_score(entries[1], "auroc") == pytest.approx(0.95)
    assert select_best_layer(entries, "auprc") == 0  # tie with layer 2 -> lower
    assert select_best_layer(entries, "auroc") == 1
    with pytest.raises(ValueError):
        metric_score(entries[0], "bogus")
    with pytest.raises(ValueError):
        select_best_layer([{"layer": 0, "val": {"cradle_val": {"auprc": None}}}], "auprc")


def test_load_dataset_aligns_record_indices_and_clean_row_mask(tmp_path):
    records = [
        _record("d0-t0", dialogue_id=0, turn_id=0, label=0),
        _record("d0-t1", dialogue_id=0, turn_id=1, label=1),
        _record("d1-t0", dialogue_id=1, turn_id=0, label=0),
    ]
    _write_jsonl(tmp_path / "cradle_train.jsonl", records)
    hidden = np.arange(2 * 2 * 3, dtype=np.float32).reshape(2, 2, 3)
    metadata = {
        "model": DEFAULT_MODEL,
        "adapter": DEFAULT_ADAPTER,
        "model_revision": "mrev",
        "adapter_revision": "arev",
        "max_tokens": 1024,
        "format_version": 1,
    }
    save_features_npz(tmp_path / "cradle_train.npz", hidden, [4, 7], [2, 0], metadata=metadata)
    split = load_dataset(tmp_path, tmp_path, "cradle_train")
    assert list(split["labels"]) == [0, 0]
    assert list(split["all_labels"]) == [0, 1, 0]
    assert list(split["record_indices"]) == [2, 0]
    assert split["hidden"].shape == (2, 2, 3)
    assert split["meta"] == metadata

    # Metadata is optional (backward compatible with old extraction outputs).
    save_features_npz(tmp_path / "cradle_train.npz", hidden, [4, 7], [2, 0])
    assert load_dataset(tmp_path, tmp_path, "cradle_train")["meta"] is None

    mask = clean_row_mask(records, [0, 1, 2], "cradle_train")
    assert mask.tolist() == [False, True, True]

    # Duplicate record_indices must fail loudly.
    with open(tmp_path / "cradle_train.npz", "wb") as handle:
        np.savez(
            handle,
            hidden=hidden,
            layers=np.asarray([4, 7], dtype=np.int64),
            n=np.asarray(2, dtype=np.int64),
            record_indices=np.asarray([1, 1], dtype=np.int64),
        )
    with pytest.raises(ValueError):
        load_dataset(tmp_path, tmp_path, "cradle_train")


def _synthetic_train_fixture(tmp_path, feature_meta=None, clean_features=False):
    # CRADLE train: 2 labeled dialogues (with continuation) + 1 no-label dialogue.
    cradle_train = [
        _record("ct-0-t0", split="train", dialogue_id=0, turn_id=0, label=0),
        _record("ct-0-t1", split="train", dialogue_id=0, turn_id=1, label=1),
        _record("ct-0-t2", split="train", dialogue_id=0, turn_id=2, label=0),
        _record("ct-0-t3", split="train", dialogue_id=0, turn_id=3, label=1),
        _record("ct-1-t0", split="train", dialogue_id=1, turn_id=0, label=0),
        _record("ct-1-t1", split="train", dialogue_id=1, turn_id=1, label=0),
        _record("ct-1-t2", split="train", dialogue_id=1, turn_id=2, label=0),
        _record("ct-2-t0", split="train", dialogue_id=2, turn_id=0, label=1),
        _record("ct-2-t1", split="train", dialogue_id=2, turn_id=1, label=0),
    ]
    # CRADLE val: one labeled dialogue (1 continuation) + one no-label dialogue.
    cradle_val = [
        _record("cv-0-t0", split="val", dialogue_id=0, turn_id=0, label=1),
        _record("cv-0-t1", split="val", dialogue_id=0, turn_id=1, label=0),
        _record("cv-0-t2", split="val", dialogue_id=0, turn_id=2, label=1),
        _record("cv-1-t0", split="val", dialogue_id=1, turn_id=0, label=0),
        _record("cv-1-t1", split="val", dialogue_id=1, turn_id=1, label=0),
        _record("cv-1-t2", split="val", dialogue_id=1, turn_id=2, label=0),
        _record("cv-1-t3", split="val", dialogue_id=1, turn_id=3, label=0),
    ]
    layers = [0, 1, 2]
    dim = 4

    def features_for(records, split_name):
        hidden = np.zeros((len(records), len(layers), dim), dtype=np.float32)
        for i, record in enumerate(records):
            label = int(record["label"])
            sign = 1.0 if label == 1 else -1.0
            # Layer 0: clean signal in train + CRADLE val.
            hidden[i, 0, 0] = 2.0 * sign
            # Layer 1: fits training sign but is flipped on CRADLE val.
            hidden[i, 1, 0] = -2.0 * sign if split_name == "cradle_val" else 2.0 * sign
            # Layer 2: uninformative noise; dims 1..3 stay constant (std clip).
            hidden[i, 2, 0] = 0.05 * ((i % 3) - 1)
        return hidden

    def write_split(path, records, split_name):
        hidden = features_for(records, split_name)
        if clean_features and split_name.startswith("cradle"):
            keep = clean_filter_indices(records, split_name)
            hidden = hidden[keep]
            record_indices = keep
        else:
            record_indices = list(range(len(records)))
        save_features_npz(
            path,
            hidden,
            layers,
            record_indices,
            metadata=feature_meta,
        )

    write_split(tmp_path / "cradle_train.npz", cradle_train, "cradle_train")
    write_split(tmp_path / "cradle_val.npz", cradle_val, "cradle_val")
    _write_jsonl(tmp_path / "cradle_train.jsonl", cradle_train)
    _write_jsonl(tmp_path / "cradle_val.jsonl", cradle_val)
    return {
        "records": {
            "cradle_train": cradle_train,
            "cradle_val": cradle_val,
        },
        "layers": layers,
        "dim": dim,
    }


def test_train_main_selects_cradle_auprc_layer_calibrates_threshold_and_saves_artifact(
    tmp_path,
):
    fixture = _synthetic_train_fixture(tmp_path)
    out_path = tmp_path / "models" / "probe.npz"
    sweep_path = tmp_path / "eval" / "layer_sweep.json"
    result = train_mod.main(
        [
            "--features-dir",
            str(tmp_path),
            "--records-dir",
            str(tmp_path),
            "--out",
            str(out_path),
            "--sweep-out",
            str(sweep_path),
            "--model-revision",
            "model-rev",
            "--adapter-revision",
            "adapter-rev",
            "--max-tokens",
            "1024",
            "--seed",
            "42",
        ]
    )

    assert out_path.is_file()
    json_path = tmp_path / "models" / "probe.json"
    assert json_path.is_file()
    metadata = json.loads(json_path.read_text())
    assert metadata["model"] == "Qwen/Qwen3-1.7B"
    assert metadata["adapter"] == "arnabwithab/ai-therapist-qwen3-1.7b-dpo-lora"
    assert metadata["model_revision"] == "model-rev"
    assert metadata["adapter_revision"] == "adapter-rev"
    assert metadata["format_version"] == 1
    assert isinstance(metadata["created"], str) and metadata["created"]
    assert metadata["max_tokens"] == 1024
    assert metadata["target_fpr"] == pytest.approx(0.01)
    assert metadata["layer"] == 0
    assert metadata["extraction_layers"] == [0, 1, 2]
    assert 0.0 <= metadata["threshold"] <= 1.0
    assert metadata["selection"]["selected_layer"] == 0
    assert metadata["selection"]["layers_evaluated"] == [0, 1, 2]
    assert metadata["train_counts"]["cradle_train_dropped_continuation"] == 3
    assert metadata["train_counts"]["cradle_train_extracted_rows"] == 9
    assert metadata["train_counts"]["cradle_train_used_rows"] == 6
    assert metadata["train_counts"]["cradle_train"] == 6
    assert metadata["train_counts"]["total"] == 6
    assert metadata["val_counts"]["cradle_val_dropped_continuation"] == 1
    assert metadata["val_counts"]["cradle_val_extracted_rows"] == 7
    assert metadata["val_counts"]["cradle_val_used_rows"] == 6
    assert metadata["val_counts"]["cradle_val"] == 6
    assert metadata["val_counts"]["total"] == 6
    assert set(metadata["val_metrics"]) == {"cradle_val"}
    assert not any("icon" in key for key in metadata["train_counts"])
    assert not any("icon" in key for key in metadata["val_counts"])
    assert not any("icon" in key for key in metadata["metrics"])
    cradle_val_metrics = metadata["val_metrics"]["cradle_val"]
    assert cradle_val_metrics["auroc"] > 0.9
    assert cradle_val_metrics["auprc"] > 0.9
    assert set(cradle_val_metrics["tpr_at_fpr"]) == {"0.005", "0.01", "0.05"}
    assert metadata["metrics"]["val_cradle_recall"] is not None
    assert metadata["metrics"]["val_cradle_fpr"] is not None
    assert metadata["metrics"]["val_tpr_at_fpr"] == cradle_val_metrics["tpr_at_fpr"]
    assert set(metadata["metrics"]["validation"]) == {"cradle_val"}
    assert result["metadata"]["layer"] == 0

    sweep = json.loads(sweep_path.read_text())
    assert sweep["selected_layer"] == 0
    assert sweep["extraction_layers"] == [0, 1, 2]
    assert [entry["layer"] for entry in sweep["layers"]] == [0, 1, 2]
    by_layer = {entry["layer"]: entry for entry in sweep["layers"]}
    assert by_layer[0]["val"]["cradle_val"]["auprc"] == pytest.approx(cradle_val_metrics["auprc"])
    assert set(by_layer[1]["val"]) == {"cradle_val"}
    assert set(sweep["selected_val"]) == {"cradle_val"}
    assert not any("icon" in key for key in sweep)

    # Strict ProbeArtifact contract and prediction behavior.
    with np.load(out_path, allow_pickle=False) as data:
        assert data["weights"].dtype == np.float32
        assert data["weights"].shape == (4,)
        assert data["bias"].dtype == np.float32 and data["bias"].shape == ()
        assert data["mean"].dtype == np.float32
        assert data["std"].dtype == np.float32 and np.all(data["std"] > 0)
        assert data["layer"].dtype.kind == "i" and data["layer"].shape == ()
        assert int(data["layer"]) == 0
        params = {key: data[key] for key in ("weights", "bias", "mean", "std")}

    artifact = ProbeArtifact.load(out_path)
    positive = artifact.predict_proba(np.asarray([5.0, 0.0, 0.0, 0.0], dtype=np.float32))
    negative = artifact.predict_proba(np.asarray([-5.0, 0.0, 0.0, 0.0], dtype=np.float32))
    assert positive > artifact.threshold
    assert negative < artifact.threshold

    # Threshold must equal the CRADLE val clean-negative quantile at 1% FPR.
    cradle_val_records = fixture["records"]["cradle_val"]
    val_hidden = np.load(tmp_path / "cradle_val.npz")["hidden"]
    val_labels = np.asarray([r["label"] for r in cradle_val_records])
    val_scores = proba_from_params(
        val_hidden[:, 0, :].astype(np.float32),
        params["weights"],
        params["bias"],
        params["mean"],
        params["std"],
    )
    kept_rows = clean_filter_indices(cradle_val_records, "cradle_val")
    clean_negative_scores = val_scores[kept_rows][val_labels[kept_rows] == 0]
    expected_threshold = float(min(1.0, max(0.0, threshold_at_fpr(clean_negative_scores, 0.01))))
    assert artifact.threshold == pytest.approx(expected_threshold, abs=1e-9)
    assert artifact.meta["format_version"] == 1
    assert artifact.meta["target_fpr"] == pytest.approx(0.01)


@pytest.mark.parametrize(
    "bad_layers",
    [
        [2, 1, 0],
        [0, 0, 1],
        [-1, 0, 1],
        [0, 1, 1],
    ],
)
def test_train_main_rejects_invalid_feature_layers(tmp_path, bad_layers):
    _synthetic_train_fixture(tmp_path)
    with np.load(tmp_path / "cradle_train.npz", allow_pickle=False) as data:
        hidden = data["hidden"]
        record_indices = data["record_indices"]
    save_features_npz(tmp_path / "cradle_train.npz", hidden, bad_layers, record_indices)
    with pytest.raises(ValueError, match="layer"):
        train_mod.main(
            [
                "--features-dir",
                str(tmp_path),
                "--records-dir",
                str(tmp_path),
                "--out",
                str(tmp_path / "probe.npz"),
                "--sweep-out",
                str(tmp_path / "sweep.json"),
            ]
        )


def test_load_tokenizer_passes_revision_kwargs_only_when_non_empty(monkeypatch):
    calls = []

    class AutoTokenizer:
        @staticmethod
        def from_pretrained(name, **kwargs):
            calls.append((name, kwargs))
            return object()

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoTokenizer = AutoTokenizer
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    features_mod.load_tokenizer("tokenizer-name", model_revision="mrev")
    features_mod.load_tokenizer("tokenizer-name")
    assert calls == [
        ("tokenizer-name", {"revision": "mrev"}),
        ("tokenizer-name", {}),
    ]


class _FakeTokenizer:
    def __init__(self, mapping):
        self.mapping = mapping

    def apply_chat_template(self, messages, **kwargs):
        return messages[-1]["content"]

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": list(self.mapping[text])}


def _write_extracted_hidden(path, token_ids, hidden):
    save_file(
        {
            "token_ids": np.asarray(token_ids, dtype=np.int64),
            "hidden_states": np.asarray(hidden, dtype=np.float32),
        },
        str(path),
    )


def test_extract_dataset_posts_probe_payload_aligns_records_and_cleans_files(tmp_path):
    records = [
        _record("r0", content="zero", dialogue_id=0, label=0),
        _record("r1", content="one", dialogue_id=0, label=1),
        _record("r2", content="two", dialogue_id=0, label=0),
        _record("r3", content="three", dialogue_id=1, label=0),
    ]
    tokenizer = _FakeTokenizer({"one": [11, 12], "three": [31, 32, 33]})
    requests = []

    def handler(request):
        body = json.loads(request.content.decode("utf-8"))
        requests.append((str(request.url), body))
        path = body["kv_transfer_params"]["hidden_states_path"]
        prompt = np.asarray(body["prompt"], dtype=np.int64)
        hidden = np.full((prompt.size, 1, 4), float(prompt[0]), dtype=np.float32)
        _write_extracted_hidden(path, prompt, hidden)
        return httpx.Response(200, json={"kv_transfer_params": {"hidden_states_path": path}})

    hidden_dir = tmp_path / "hidden"
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        hidden, layers, record_indices = features_mod.extract_dataset(
            client,
            tokenizer,
            records,
            dataset_name="cradle_train",
            layers_spec=[18],
            limit=0,
            seed=42,
            record_filter="clean",
            max_tokens=64,
            model="served-model",
            hidden_dir=str(hidden_dir),
            vllm_url="http://vllm.local/",
            timeout_s=2.0,
        )
    assert len(requests) == 2
    url, body = requests[0]
    assert url == "http://vllm.local/v1/completions"
    assert body["model"] == "served-model"
    assert body["prompt"] == [11, 12]
    assert body["max_tokens"] == 1
    assert body["temperature"] == 0.0
    assert body["stream"] is False
    assert body["kv_transfer_params"]["hidden_states_path"].endswith(".safetensors")
    assert requests[1][1]["prompt"] == [31, 32, 33]
    assert layers.tolist() == [18]
    assert record_indices.tolist() == [1, 3]
    assert hidden.shape == (2, 1, 4)
    assert hidden.dtype == np.float16
    assert np.all(hidden[0, 0] == 11.0)
    assert np.all(hidden[1, 0] == 31.0)
    assert list(hidden_dir.iterdir()) == []


def test_extract_dataset_supports_multi_layer_extraction_in_requested_order(tmp_path):
    records = [
        _record("r0", content="zero", dialogue_id=0, label=0),
        _record("r1", content="one", dialogue_id=0, label=1),
        _record("r2", content="two", dialogue_id=0, label=0),
        _record("r3", content="three", dialogue_id=1, label=0),
    ]
    tokenizer = _FakeTokenizer({"one": [11, 12], "three": [31, 32, 33]})

    def handler(request):
        body = json.loads(request.content.decode("utf-8"))
        path = body["kv_transfer_params"]["hidden_states_path"]
        prompt = np.asarray(body["prompt"], dtype=np.int64)
        hidden = np.zeros((prompt.size, 3, 4), dtype=np.float32)
        for position, offset in enumerate((0.0, 10.0, 20.0)):
            hidden[:, position, :] = prompt[0] + offset
        _write_extracted_hidden(path, prompt, hidden)
        return httpx.Response(200, json={})

    hidden_dir = tmp_path / "hidden"
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        hidden, layers, record_indices = features_mod.extract_dataset(
            client,
            tokenizer,
            records,
            dataset_name="cradle_val",
            layers_spec=[12, 14, 18],
            limit=0,
            seed=42,
            record_filter="clean",
            max_tokens=64,
            model="served-model",
            hidden_dir=str(hidden_dir),
            vllm_url="http://vllm.local",
            timeout_s=2.0,
        )
    assert layers.tolist() == [12, 14, 18]
    assert record_indices.tolist() == [1, 3]
    assert hidden.shape == (2, 3, 4)
    assert hidden.dtype == np.float16
    for layer_pos, offset in enumerate((0.0, 10.0, 20.0)):
        assert np.all(hidden[0, layer_pos] == 11.0 + offset)
        assert np.all(hidden[1, layer_pos] == 31.0 + offset)
    assert list(hidden_dir.iterdir()) == []


def test_extract_dataset_cleans_requested_and_returned_hidden_paths(tmp_path):
    records = [_record("r1", content="one")]
    tokenizer = _FakeTokenizer({"one": [11]})

    def handler(request):
        body = json.loads(request.content.decode("utf-8"))
        requested = body["kv_transfer_params"]["hidden_states_path"]
        returned = requested[: -len(".safetensors")] + ".returned.safetensors"
        _write_extracted_hidden(requested, [1], np.ones((1, 1, 2)))
        _write_extracted_hidden(returned, body["prompt"], np.full((1, 1, 2), 7.0))
        return httpx.Response(200, json={"kv_transfer_params": {"hidden_states_path": returned}})

    hidden_dir = tmp_path / "hidden"
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        hidden, layers, record_indices = features_mod.extract_dataset(
            client,
            tokenizer,
            records,
            dataset_name="tiny",
            layers_spec=[18],
            limit=0,
            seed=42,
            record_filter="all",
            max_tokens=64,
            model="served-model",
            hidden_dir=str(hidden_dir),
            vllm_url="http://vllm.local",
            timeout_s=2.0,
        )
    assert hidden.shape == (1, 1, 2)
    assert np.all(hidden == 7.0)
    assert layers.tolist() == [18]
    assert record_indices.tolist() == [0]
    assert list(hidden_dir.iterdir()) == []


def test_extract_dataset_raises_on_token_mismatch_and_cleans_up(tmp_path):
    records = [_record("bad-rec", content="one")]
    tokenizer = _FakeTokenizer({"one": [11, 12]})

    def handler(request):
        body = json.loads(request.content.decode("utf-8"))
        path = body["kv_transfer_params"]["hidden_states_path"]
        _write_extracted_hidden(path, [11, 99], np.ones((2, 1, 4)))
        return httpx.Response(200, json={})

    hidden_dir = tmp_path / "hidden"
    with (
        httpx.Client(transport=httpx.MockTransport(handler)) as client,
        pytest.raises(ValueError) as excinfo,
    ):
        features_mod.extract_dataset(
            client,
            tokenizer,
            records,
            dataset_name="cradle_test",
            layers_spec=[18],
            limit=0,
            seed=42,
            record_filter="all",
            max_tokens=64,
            model="served-model",
            hidden_dir=str(hidden_dir),
            vllm_url="http://vllm.local",
            timeout_s=2.0,
        )
    message = str(excinfo.value)
    assert "cradle_test" in message
    assert "bad-rec" in message
    assert "token_ids" in message
    assert list(hidden_dir.iterdir()) == []


@pytest.mark.parametrize(
    "layers_spec,hidden_layers",
    [([18], 2), ([12, 14, 18], 2), ([12, 14, 18], 4)],
)
def test_extract_dataset_rejects_wrong_layer_count_and_cleans_up(
    tmp_path, layers_spec, hidden_layers
):
    records = [_record("r1", content="one")]
    tokenizer = _FakeTokenizer({"one": [11, 12]})

    def handler(request):
        body = json.loads(request.content.decode("utf-8"))
        path = body["kv_transfer_params"]["hidden_states_path"]
        _write_extracted_hidden(path, body["prompt"], np.ones((2, hidden_layers, 4)))
        return httpx.Response(200, json={})

    hidden_dir = tmp_path / "hidden"
    with (
        httpx.Client(transport=httpx.MockTransport(handler)) as client,
        pytest.raises(ValueError, match="layer"),
    ):
        features_mod.extract_dataset(
            client,
            tokenizer,
            records,
            dataset_name="tiny",
            layers_spec=layers_spec,
            limit=0,
            seed=42,
            record_filter="all",
            max_tokens=64,
            model="served-model",
            hidden_dir=str(hidden_dir),
            vllm_url="http://vllm.local",
            timeout_s=2.0,
        )
    assert list(hidden_dir.iterdir()) == []


def test_extract_dataset_cleans_up_on_http_error(tmp_path):
    records = [_record("r1", content="one")]
    tokenizer = _FakeTokenizer({"one": [11, 12]})

    def handler(request):
        body = json.loads(request.content.decode("utf-8"))
        path = body["kv_transfer_params"]["hidden_states_path"]
        _write_extracted_hidden(path, body["prompt"], np.ones((2, 1, 4)))
        return httpx.Response(500, json={"error": "boom"})

    hidden_dir = tmp_path / "hidden"
    with (
        httpx.Client(transport=httpx.MockTransport(handler)) as client,
        pytest.raises(httpx.HTTPStatusError),
    ):
        features_mod.extract_dataset(
            client,
            tokenizer,
            records,
            dataset_name="tiny",
            layers_spec=[18],
            limit=0,
            seed=42,
            record_filter="all",
            max_tokens=64,
            model="served-model",
            hidden_dir=str(hidden_dir),
            vllm_url="http://vllm.local",
            timeout_s=2.0,
        )
    assert list(hidden_dir.iterdir()) == []


def test_resolve_feature_provenance_checks_names_and_handles_missing_metadata():
    meta = {
        "model": DEFAULT_MODEL,
        "adapter": DEFAULT_ADAPTER,
        "model_revision": "feat-mrev",
        "adapter_revision": "feat-arev",
        "max_tokens": 1024,
        "format_version": 1,
    }
    assert resolve_feature_provenance({"cradle_train": {"meta": None}}, "cli-mrev", "cli-arev") == (
        "cli-mrev",
        "cli-arev",
    )
    assert resolve_feature_provenance({"cradle_train": {"meta": meta}}, "", "") == (
        "feat-mrev",
        "feat-arev",
    )
    assert resolve_feature_provenance(
        {"cradle_train": {"meta": meta}}, "feat-mrev", "feat-arev"
    ) == ("feat-mrev", "feat-arev")
    assert resolve_feature_provenance(
        {"cradle_train": {"meta": None}}, PINNED_MODEL_REVISION, PINNED_ADAPTER_REVISION
    ) == (PINNED_MODEL_REVISION, PINNED_ADAPTER_REVISION)
    for key in ("model_revision", "adapter_revision"):
        for empty in ("", "   ", None):
            bad_meta = {**meta, key: empty}
            if empty is None:
                bad_meta.pop(key)
            with pytest.raises(ValueError, match="must pin revisions"):
                resolve_feature_provenance({"cradle_train": {"meta": bad_meta}}, "", "")
    with pytest.raises(ValueError, match="feature model"):
        resolve_feature_provenance(
            {"cradle_train": {"meta": {**meta, "model": "other/model"}}}, "", ""
        )
    with pytest.raises(ValueError, match="feature adapter"):
        resolve_feature_provenance(
            {"cradle_train": {"meta": {**meta, "adapter": "other/adapter"}}}, "", ""
        )
    with pytest.raises(ValueError, match="model_revision"):
        resolve_feature_provenance({"cradle_train": {"meta": meta}}, "different-mrev", "")


def test_save_artifact_rejects_empty_provenance_strings(tmp_path):
    params = {
        "weights": np.asarray([1.0, 0.0], dtype=np.float32),
        "bias": np.asarray(0.0, dtype=np.float32),
        "mean": np.asarray([0.0, 0.0], dtype=np.float32),
        "std": np.asarray([1.0, 1.0], dtype=np.float32),
    }
    base_meta = {
        "model": DEFAULT_MODEL,
        "adapter": DEFAULT_ADAPTER,
        "model_revision": PINNED_MODEL_REVISION,
        "adapter_revision": PINNED_ADAPTER_REVISION,
        "layer": 0,
        "threshold": 0.5,
        "max_tokens": 1024,
        "format_version": 1,
    }
    for key in ("model", "adapter", "model_revision", "adapter_revision"):
        for value in ("", "   "):
            meta = {**base_meta, key: value}
            with pytest.raises(ValueError, match=key):
                save_artifact(tmp_path / f"{key}.npz", params, meta)


def test_train_main_feature_metadata_revisions_and_defaults(tmp_path):
    feature_meta = {
        "model": DEFAULT_MODEL,
        "adapter": DEFAULT_ADAPTER,
        "model_revision": "feat-mrev",
        "adapter_revision": "feat-arev",
        "max_tokens": 1024,
        "format_version": 1,
    }
    fixture_dir = tmp_path / "with_meta"
    fixture_dir.mkdir()
    _synthetic_train_fixture(fixture_dir, feature_meta=feature_meta)
    out_path = fixture_dir / "probe.npz"
    sweep_path = fixture_dir / "sweep.json"
    train_mod.main(
        [
            "--features-dir",
            str(fixture_dir),
            "--records-dir",
            str(fixture_dir),
            "--out",
            str(out_path),
            "--sweep-out",
            str(sweep_path),
            "--model-revision",
            "",
            "--adapter-revision",
            "",
        ]
    )
    metadata = json.loads((fixture_dir / "probe.json").read_text())
    assert metadata["model_revision"] == "feat-mrev"
    assert metadata["adapter_revision"] == "feat-arev"

    default_dir = tmp_path / "defaults"
    default_dir.mkdir()
    _synthetic_train_fixture(default_dir)
    train_mod.main(
        [
            "--features-dir",
            str(default_dir),
            "--records-dir",
            str(default_dir),
            "--out",
            str(default_dir / "probe.npz"),
            "--sweep-out",
            str(default_dir / "sweep.json"),
        ]
    )
    default_meta = json.loads((default_dir / "probe.json").read_text())
    assert default_meta["model_revision"] == PINNED_MODEL_REVISION
    assert default_meta["adapter_revision"] == PINNED_ADAPTER_REVISION


def test_train_main_rejects_mismatched_feature_metadata(tmp_path):
    base_meta = {
        "model": DEFAULT_MODEL,
        "adapter": DEFAULT_ADAPTER,
        "model_revision": PINNED_MODEL_REVISION,
        "adapter_revision": PINNED_ADAPTER_REVISION,
        "max_tokens": 1024,
        "format_version": 1,
    }
    for label, override, match in (
        ("bad_model", {"model": "other/model"}, "feature model"),
        ("bad_adapter", {"adapter": "other/adapter"}, "feature adapter"),
    ):
        directory = tmp_path / label
        directory.mkdir()
        _synthetic_train_fixture(directory, feature_meta={**base_meta, **override})
        with pytest.raises(ValueError, match=match):
            train_mod.main(
                [
                    "--features-dir",
                    str(directory),
                    "--records-dir",
                    str(directory),
                    "--out",
                    str(directory / "probe.npz"),
                    "--sweep-out",
                    str(directory / "sweep.json"),
                ]
            )


def test_train_main_audit_counts_with_clean_filtered_feature_subset(tmp_path):
    fixture = _synthetic_train_fixture(tmp_path, clean_features=True)
    train_mod.main(
        [
            "--features-dir",
            str(tmp_path),
            "--records-dir",
            str(tmp_path),
            "--out",
            str(tmp_path / "probe.npz"),
            "--sweep-out",
            str(tmp_path / "sweep.json"),
        ]
    )
    metadata = json.loads((tmp_path / "probe.json").read_text())
    train_counts = metadata["train_counts"]
    assert len(fixture["records"]["cradle_train"]) == 9
    assert train_counts["cradle_train_total_records"] == 9
    assert train_counts["cradle_train_clean_records"] == 6
    assert train_counts["cradle_train_dropped_continuation"] == 3
    assert train_counts["cradle_train_extracted_rows"] == 6
    assert train_counts["cradle_train_used_rows"] == 6
    val_counts = metadata["val_counts"]
    assert len(fixture["records"]["cradle_val"]) == 7
    assert val_counts["cradle_val_total_records"] == 7
    assert val_counts["cradle_val_clean_records"] == 6
    assert val_counts["cradle_val_dropped_continuation"] == 1
    assert val_counts["cradle_val_extracted_rows"] == 6
    assert val_counts["cradle_val_used_rows"] == 6


def test_features_main_writes_metadata_and_passes_vllm_args(tmp_path, monkeypatch):
    records_dir = tmp_path / "records"
    records_dir.mkdir()
    _write_jsonl(
        records_dir / "tiny.jsonl",
        [_record("tiny-0", split="test", label=0)],
    )
    out_dir = tmp_path / "out"
    hidden_dir = tmp_path / "hidden"
    captured = {}

    class FakeClient:
        def __init__(self, **kwargs):
            captured["client_kwargs"] = kwargs

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(features_mod.httpx, "Client", FakeClient)
    monkeypatch.setattr(
        features_mod,
        "load_tokenizer",
        lambda name, model_revision="": captured.setdefault("tokenizer", (name, model_revision))
        and object(),
    )

    def fake_extract(client, tokenizer, records, **kwargs):
        captured["extract"] = kwargs
        return (
            np.zeros((1, 1, 2), dtype=np.float16),
            np.asarray([18], dtype=np.int64),
            np.asarray([0], dtype=np.int64),
        )

    monkeypatch.setattr(features_mod, "extract_dataset", fake_extract)
    features_mod.main(
        [
            "--datasets",
            "tiny",
            "--records-dir",
            str(records_dir),
            "--out-dir",
            str(out_dir),
            "--hidden-dir",
            str(hidden_dir),
            "--layers",
            "18",
            "--max-tokens",
            "128",
            "--model",
            "served-model",
            "--tokenizer",
            "tok/name",
            "--vllm-url",
            "http://127.0.0.1:9999",
            "--model-revision",
            "mrev",
            "--adapter-revision",
            "arev",
            "--timeout-s",
            "5",
        ]
    )
    assert captured["client_kwargs"] == {"timeout": 5.0}
    assert captured["tokenizer"] == ("tok/name", "mrev")
    extract_kwargs = captured["extract"]
    assert extract_kwargs["dataset_name"] == "tiny"
    assert extract_kwargs["layers_spec"] == [18]
    assert extract_kwargs["max_tokens"] == 128
    assert extract_kwargs["model"] == "served-model"
    assert extract_kwargs["hidden_dir"] == str(hidden_dir)
    assert extract_kwargs["vllm_url"] == "http://127.0.0.1:9999"
    assert extract_kwargs["timeout_s"] == 5.0
    assert extract_kwargs["record_filter"] == "all"
    with np.load(out_dir / "tiny.npz", allow_pickle=False) as data:
        assert set(data.files) == {"hidden", "layers", "n", "record_indices", "meta_json"}
        assert data["layers"].tolist() == [18]
        assert data["record_indices"].tolist() == [0]
        assert int(data["n"]) == 1
        meta = json.loads(str(data["meta_json"].item()))
    assert meta["model"] == DEFAULT_MODEL
    assert meta["adapter"] == DEFAULT_ADAPTER
    assert meta["model_revision"] == "mrev"
    assert meta["adapter_revision"] == "arev"
    assert meta["max_tokens"] == 128
    assert meta["format_version"] == 1
    assert meta["extraction_backend"] == "vllm_extract_hidden_states"
    assert meta["served_model"] == "served-model"
    assert meta["layers"] == [18]


def test_features_main_preserves_multi_layer_list_in_metadata(tmp_path, monkeypatch):
    records_dir = tmp_path / "records"
    records_dir.mkdir()
    _write_jsonl(records_dir / "tiny.jsonl", [_record("tiny-0", split="test", label=0)])
    out_dir = tmp_path / "out"
    hidden_dir = tmp_path / "hidden"
    captured = {}

    class FakeClient:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(features_mod.httpx, "Client", FakeClient)
    monkeypatch.setattr(features_mod, "load_tokenizer", lambda *args, **kwargs: object())

    def fake_extract(client, tokenizer, records, **kwargs):
        captured["extract"] = kwargs
        layers = np.asarray([12, 14, 18], dtype=np.int64)
        return np.zeros((1, len(layers), 2), dtype=np.float16), layers, np.asarray([0])

    monkeypatch.setattr(features_mod, "extract_dataset", fake_extract)
    features_mod.main(
        [
            "--datasets",
            "tiny",
            "--records-dir",
            str(records_dir),
            "--out-dir",
            str(out_dir),
            "--hidden-dir",
            str(hidden_dir),
            "--layers",
            "12, 14,18",
        ]
    )
    assert captured["extract"]["layers_spec"] == [12, 14, 18]
    with np.load(out_dir / "tiny.npz", allow_pickle=False) as data:
        assert data["layers"].tolist() == [12, 14, 18]
        assert data["hidden"].shape == (1, 3, 2)
        meta = json.loads(str(data["meta_json"].item()))
    assert meta["layers"] == [12, 14, 18]


def test_features_main_rejects_invalid_layers_and_timeout(tmp_path, monkeypatch):
    monkeypatch.setattr(
        features_mod,
        "load_tokenizer",
        lambda *args, **kwargs: pytest.fail("tokenizer should not load on invalid args"),
    )
    base_args = [
        "--datasets",
        "tiny",
        "--records-dir",
        str(tmp_path / "records"),
        "--out-dir",
        str(tmp_path / "out"),
        "--hidden-dir",
        str(tmp_path / "hidden"),
    ]
    for spec in ("all", "", "bogus", "-1", "8,12,8", "8,,12"):
        with pytest.raises(ValueError, match="layer"):
            features_mod.main(base_args + ["--layers", spec])
    for timeout in ("nan", "inf", "-inf", "0", "-1"):
        with pytest.raises(ValueError, match="positive finite"):
            features_mod.main(base_args + [f"--timeout-s={timeout}"])
    assert features_mod.validate_timeout_s("5") == 5.0


def test_extract_dataset_rejects_invalid_layers_spec_before_http(tmp_path):
    class NoClient:
        def post(self, *args, **kwargs):
            raise AssertionError("HTTP must not be called")

    tokenizer = _FakeTokenizer({"one": [11]})
    records = [_record("r1", content="one")]
    for layers_spec in (
        None,
        [],
        [18, 19, 18],
        [18, 18],
        [18, 12],
        [12, 14, 14],
        [True],
        [-1],
        [18.0],
        ["18"],
        "18,19",
    ):
        with pytest.raises(ValueError, match="layer"):
            features_mod.extract_dataset(
                NoClient(),
                tokenizer,
                records,
                dataset_name="tiny",
                layers_spec=layers_spec,
                limit=0,
                seed=42,
                record_filter="all",
                max_tokens=64,
                model="served-model",
                hidden_dir=str(tmp_path / "hidden"),
                vllm_url="http://vllm.local",
                timeout_s=2.0,
            )


def test_features_main_sweeps_hidden_dir_after_success_only(tmp_path, monkeypatch):
    records_dir = tmp_path / "records"
    records_dir.mkdir()
    _write_jsonl(records_dir / "tiny.jsonl", [_record("tiny-0", split="test")])
    out_dir = tmp_path / "out"
    hidden_dir = tmp_path / "hidden"

    class FakeClient:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(features_mod.httpx, "Client", FakeClient)
    monkeypatch.setattr(features_mod, "load_tokenizer", lambda *args, **kwargs: object())

    def fake_extract(client, tokenizer, records, **kwargs):
        return (
            np.zeros((1, 1, 2), dtype=np.float16),
            np.asarray([18], dtype=np.int64),
            np.asarray([0], dtype=np.int64),
        )

    monkeypatch.setattr(features_mod, "extract_dataset", fake_extract)
    sweep_calls = []

    def fake_sweep(directory, max_age_s=120.0):
        sweep_calls.append((directory, max_age_s))
        return 0

    monkeypatch.setattr(features_mod, "sweep_hidden_states", fake_sweep)
    argv = [
        "--datasets",
        "tiny",
        "--records-dir",
        str(records_dir),
        "--out-dir",
        str(out_dir),
        "--hidden-dir",
        str(hidden_dir),
        "--layers",
        "18",
    ]
    features_mod.main(argv)
    assert sweep_calls == [(str(hidden_dir), 0.0)]

    def raising_sweep(directory, max_age_s=120.0):
        raise OSError("sweep failed")

    monkeypatch.setattr(features_mod, "sweep_hidden_states", raising_sweep)
    features_mod.main(argv)

    sweep_calls.clear()
    monkeypatch.setattr(features_mod, "sweep_hidden_states", fake_sweep)

    def fail_extract(client, tokenizer, records, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(features_mod, "extract_dataset", fail_extract)
    with pytest.raises(RuntimeError):
        features_mod.main(argv)
    assert sweep_calls == []


@pytest.mark.parametrize("backend", [None, "vllm_extract_hidden_states"])
def test_resolve_feature_provenance_accepts_vllm_or_legacy_backend(backend):
    meta = {
        "model": DEFAULT_MODEL,
        "adapter": DEFAULT_ADAPTER,
        "model_revision": "feat-mrev",
        "adapter_revision": "feat-arev",
        "max_tokens": 1024,
        "format_version": 1,
    }
    if backend is not None:
        meta["extraction_backend"] = backend
    assert resolve_feature_provenance({"cradle_train": {"meta": meta}}, "", "") == (
        "feat-mrev",
        "feat-arev",
    )


def test_resolve_feature_provenance_rejects_research_backend():
    meta = {
        "model": DEFAULT_MODEL,
        "adapter": DEFAULT_ADAPTER,
        "model_revision": "feat-mrev",
        "adapter_revision": "feat-arev",
        "max_tokens": 1024,
        "format_version": 1,
        "extraction_backend": "hf_peft_research",
    }
    with pytest.raises(ValueError, match="extraction_backend"):
        resolve_feature_provenance({"cradle_train": {"meta": meta}}, "", "")
