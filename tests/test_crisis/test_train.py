"""Tests for src/crisis/features.py and src/crisis/train.py (F029-2/3)."""

import json

import numpy as np
import pytest

from src.crisis import train as train_mod
from src.crisis.features import (
    clean_filter_indices,
    collate_padded,
    forward_last_token_logits,
    iter_batches,
    parse_layers_spec,
    sample_indices,
    save_features_npz,
    select_record_indices,
)
from src.crisis.probe import ProbeArtifact
from src.crisis.train import (
    clean_row_mask,
    fit_probe_arrays,
    load_dataset,
    metric_score,
    proba_from_params,
    rate_at_threshold,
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


def test_parse_layers_spec_and_sampling_and_batching_helpers():
    assert parse_layers_spec("all") is None
    assert parse_layers_spec("8,12,16") == [8, 12, 16]
    assert parse_layers_spec("8, 12, 8") == [8, 12]
    with pytest.raises(ValueError):
        parse_layers_spec("8,-1")
    with pytest.raises(ValueError):
        parse_layers_spec(" , ")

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


class _FakeModel:
    def __init__(self, supported_kwargs):
        self.supported_kwargs = set(supported_kwargs)
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(dict(kwargs))
        if set(kwargs) - self.supported_kwargs:
            unknown = sorted(set(kwargs) - self.supported_kwargs)
            raise TypeError(f"unexpected keyword arguments: {unknown}")
        return "output"


def test_forward_last_token_logits_selects_supported_kwarg_and_keeps_hidden_state_flags():
    base_kwargs = {
        "input_ids": [1, 2],
        "attention_mask": [1, 1],
        "position_ids": [0, 1],
        "output_hidden_states": True,
        "use_cache": False,
    }
    common = set(base_kwargs)

    model = _FakeModel(common | {"logits_to_keep"})
    assert forward_last_token_logits(model, **base_kwargs) == "output"
    assert len(model.calls) == 1
    assert model.calls[0]["logits_to_keep"] == 1
    assert "num_logits_to_keep" not in model.calls[0]
    assert model.calls[0]["output_hidden_states"] is True
    assert model.calls[0]["use_cache"] is False

    model = _FakeModel(common | {"num_logits_to_keep"})
    assert forward_last_token_logits(model, **base_kwargs) == "output"
    assert len(model.calls) == 2
    assert model.calls[0]["logits_to_keep"] == 1
    assert "num_logits_to_keep" not in model.calls[0]
    assert "logits_to_keep" not in model.calls[1]
    assert model.calls[1]["num_logits_to_keep"] == 1
    assert model.calls[1]["output_hidden_states"] is True
    assert model.calls[1]["use_cache"] is False

    model = _FakeModel(common)
    assert forward_last_token_logits(model, **base_kwargs) == "output"
    assert len(model.calls) == 3
    for call in model.calls:
        assert call["output_hidden_states"] is True
        assert call["use_cache"] is False
    assert "logits_to_keep" not in model.calls[2]
    assert "num_logits_to_keep" not in model.calls[2]


def test_collate_padded_left_pads_preserves_final_token_and_mask():
    input_ids, attention_mask, valid_last = collate_padded([[1, 2, 3], [4, 5]], pad_id=0)
    assert input_ids == [[1, 2, 3], [0, 4, 5]]
    assert attention_mask == [[1, 1, 1], [0, 1, 1]]
    assert valid_last == [True, True]
    for row, original in zip(input_ids, [[1, 2, 3], [4, 5]]):
        assert row[-1] == original[-1]
    assert collate_padded([], pad_id=0) == ([], [], [])
    with pytest.raises(ValueError):
        collate_padded([[1], []], pad_id=0)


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

    icon_records = [_record(f"i{i}", source="icon", label=i % 2) for i in range(4)]
    assert clean_filter_indices(icon_records) == [0, 1, 2, 3]
    assert clean_filter_indices(icon_records, "icon_train") == [0, 1, 2, 3]
    probe_records = [_record(f"p{i}", source="culture_probe", label=i == 0) for i in range(2)]
    assert clean_filter_indices(probe_records) == [0, 1]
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
    assert select_record_indices(icon_records, "clean", dataset_name="icon_train") == [
        0,
        1,
        2,
        3,
    ]
    with pytest.raises(ValueError):
        select_record_indices(records, record_filter="bogus")


def test_threshold_linear_quantile_rates_and_tpr_points():
    assert threshold_at_fpr([0.0, 0.1, 0.2, 0.3], 0.25) == pytest.approx(0.225)
    assert threshold_at_fpr(list(range(20)), 0.05) == pytest.approx(18.05)
    assert threshold_at_fpr([0.1, 0.2, 0.3], 0.0) == pytest.approx(0.3)
    assert threshold_at_fpr([0.1, 0.2, 0.3], 1.0) == pytest.approx(0.1)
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
    assert points["0.25"]["threshold"] == pytest.approx(0.325)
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
        {
            "layer": 0,
            "val": {
                "cradle_val": {"auprc": 0.9, "auroc": 0.8},
                "icon_val": {"auprc": 0.1, "auroc": 0.2},
            },
        },
        {
            "layer": 1,
            "val": {
                "cradle_val": {"auprc": 0.7, "auroc": 0.95},
                "icon_val": {"auprc": 0.99, "auroc": 0.99},
            },
        },
        {
            "layer": 2,
            "val": {
                "cradle_val": {"auprc": 0.9, "auroc": 0.7},
                "icon_val": {"auprc": 0.95, "auroc": 0.95},
            },
        },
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
    save_features_npz(tmp_path / "cradle_train.npz", hidden, [4, 7], [2, 0])
    split = load_dataset(tmp_path, tmp_path, "cradle_train")
    assert list(split["labels"]) == [0, 0]
    assert list(split["all_labels"]) == [0, 1, 0]
    assert list(split["record_indices"]) == [2, 0]
    assert split["hidden"].shape == (2, 2, 3)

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


def _synthetic_train_fixture(tmp_path):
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
    icon_train = [
        _record(f"it-{i}", source="icon", split="train", content=f"icon {i}", label=i % 2)
        for i in range(4)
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
    icon_val = [
        _record(f"iv-{i}", source="icon", split="val", content=f"icon val {i}", label=i % 2)
        for i in range(4)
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
            # Layer 1: fits training sign but is flipped on CRADLE val; ICON
            # val is highly separable (reporting only, not used for selection).
            if split_name == "cradle_val":
                hidden[i, 1, 0] = -2.0 * sign
            elif split_name == "icon_val":
                hidden[i, 1, 0] = 3.0 * sign
            else:
                hidden[i, 1, 0] = 2.0 * sign
            # Layer 2: uninformative noise; dims 1..3 stay constant (std clip).
            hidden[i, 2, 0] = 0.05 * ((i % 3) - 1)
        return hidden

    save_features_npz(
        tmp_path / "cradle_train.npz",
        features_for(cradle_train, "cradle_train"),
        layers,
        range(len(cradle_train)),
    )
    save_features_npz(
        tmp_path / "icon_train.npz",
        features_for(icon_train, "icon_train"),
        layers,
        range(len(icon_train)),
    )
    save_features_npz(
        tmp_path / "cradle_val.npz",
        features_for(cradle_val, "cradle_val"),
        layers,
        range(len(cradle_val)),
    )
    save_features_npz(
        tmp_path / "icon_val.npz",
        features_for(icon_val, "icon_val"),
        layers,
        range(len(icon_val)),
    )
    _write_jsonl(tmp_path / "cradle_train.jsonl", cradle_train)
    _write_jsonl(tmp_path / "icon_train.jsonl", icon_train)
    _write_jsonl(tmp_path / "cradle_val.jsonl", cradle_val)
    _write_jsonl(tmp_path / "icon_val.jsonl", icon_val)
    return {
        "records": {
            "cradle_train": cradle_train,
            "icon_train": icon_train,
            "cradle_val": cradle_val,
            "icon_val": icon_val,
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
    assert 0.0 <= metadata["threshold"] <= 1.0
    assert metadata["selection"]["selected_layer"] == 0
    assert metadata["train_counts"]["cradle_train_dropped_continuation"] == 3
    assert metadata["train_counts"]["cradle_train"] == 6
    assert metadata["train_counts"]["icon_train"] == 4
    assert metadata["train_counts"]["total"] == 10
    assert metadata["val_counts"]["cradle_val_dropped_continuation"] == 1
    assert metadata["val_counts"]["cradle_val"] == 6
    assert metadata["val_counts"]["icon_val"] == 4
    cradle_val_metrics = metadata["val_metrics"]["cradle_val"]
    icon_val_metrics = metadata["val_metrics"]["icon_val"]
    assert cradle_val_metrics["auroc"] > 0.9
    assert cradle_val_metrics["auprc"] > 0.9
    assert set(cradle_val_metrics["tpr_at_fpr"]) == {"0.005", "0.01", "0.05"}
    assert "fpr" in icon_val_metrics and "recall" in icon_val_metrics
    assert metadata["metrics"]["val_cradle_recall"] is not None
    assert metadata["metrics"]["val_cradle_fpr"] is not None
    assert metadata["metrics"]["val_icon_recall"] is not None
    assert metadata["metrics"]["val_icon_fpr"] is not None
    assert metadata["metrics"]["val_tpr_at_fpr"] == cradle_val_metrics["tpr_at_fpr"]
    assert result["metadata"]["layer"] == 0

    sweep = json.loads(sweep_path.read_text())
    assert sweep["selected_layer"] == 0
    assert [entry["layer"] for entry in sweep["layers"]] == [0, 1, 2]
    by_layer = {entry["layer"]: entry for entry in sweep["layers"]}
    assert by_layer[0]["val"]["cradle_val"]["auprc"] == pytest.approx(cradle_val_metrics["auprc"])
    # ICON val is reported per layer but does not drive selection.
    assert by_layer[1]["val"]["icon_val"]["auprc"] > by_layer[1]["val"]["cradle_val"]["auprc"]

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
