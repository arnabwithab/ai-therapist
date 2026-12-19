"""F029-5 crisis probe artifact — round-trip, prediction, strict validation."""

import json
import math

import numpy as np
import pytest

from src.crisis.probe import ProbeArtifact


def _meta(**overrides):
    meta = {
        "model": "Qwen/Qwen3-1.7B",
        "adapter": "arnabwithab/ai-therapist-qwen3-1.7b-dpo-lora",
        "layer": 2,
        "threshold": 0.5,
        "max_tokens": 1024,
        "format_version": 1,
    }
    meta.update(overrides)
    return meta


def _write_artifact(
    tmp_path,
    *,
    weights=(1.0, 2.0),
    bias=-0.5,
    mean=(0.5, 1.0),
    std=(0.5, 2.0),
    layer=2,
    meta=None,
    name="probe",
    weights_dtype=np.float32,
    layer_raw=None,
):
    npz_path = tmp_path / f"{name}.npz"
    arrays = {
        "weights": np.asarray(weights, dtype=weights_dtype),
        "bias": np.asarray(bias, dtype=np.float32),
        "mean": np.asarray(mean, dtype=np.float32),
        "std": np.asarray(std, dtype=np.float32),
        "layer": (layer_raw if layer_raw is not None else np.asarray(layer, dtype=np.int64)),
    }
    np.savez(npz_path, **arrays)
    metadata = _meta(layer=layer) if meta is None else meta
    json_path = tmp_path / f"{name}.json"
    json_path.write_text(json.dumps(metadata))
    return npz_path, json_path


def test_load_reads_artifact_and_metadata(tmp_path):
    npz_path, _ = _write_artifact(
        tmp_path,
        layer=7,
        meta=_meta(layer=7, threshold=0.42, max_tokens=512),
    )
    art = ProbeArtifact.load(npz_path)
    assert art.weights.shape == (2,)
    assert float(art.bias) == pytest.approx(-0.5)
    assert art.layer == 7
    assert art.threshold == pytest.approx(0.42)
    assert art.max_tokens == 512
    assert art.meta["model"] == "Qwen/Qwen3-1.7B"
    assert art.meta["format_version"] == 1


def test_load_accepts_explicit_json_path(tmp_path):
    npz_path, json_path = _write_artifact(
        tmp_path, weights=[1.0], bias=0.0, mean=[0.0], std=[1.0], layer=2
    )
    other = tmp_path / "elsewhere.json"
    other.write_text(json_path.read_text())
    json_path.unlink()
    art = ProbeArtifact.load(npz_path, other)
    assert art.threshold == pytest.approx(0.5)


def test_predict_proba_single_and_batch(tmp_path):
    npz_path, _ = _write_artifact(
        tmp_path, weights=[1.0, 2.0], bias=-0.5, mean=[0.5, 1.0], std=[0.5, 2.0]
    )
    art = ProbeArtifact.load(npz_path)
    hidden = np.array([1.0, 3.0], dtype=np.float32)
    # standardized = [1.0, 1.0], logit = 1 + 2 - 0.5 = 2.5
    expected = 1.0 / (1.0 + math.exp(-2.5))
    prob = art.predict_proba(hidden)
    assert isinstance(prob, float)
    assert prob == pytest.approx(expected, abs=1e-6)

    batch = np.array([[1.0, 3.0], [0.5, 1.0]], dtype=np.float32)
    probs = art.predict_proba(batch)
    assert isinstance(probs, np.ndarray)
    assert probs.shape == (2,)
    assert probs[0] == pytest.approx(expected, abs=1e-6)
    expected_second = 1.0 / (1.0 + math.exp(0.5))  # standardized [0,0], logit -0.5
    assert probs[1] == pytest.approx(expected_second, abs=1e-6)


def test_predict_proba_clips_extreme_logits(tmp_path):
    npz_path, _ = _write_artifact(
        tmp_path, weights=[1.0], bias=0.0, mean=[0.0], std=[1e-9], layer=2
    )
    art = ProbeArtifact.load(npz_path)
    # std clipped to 1e-6: (1e-4)/1e-6 = 100 -> logit clipped to 50
    prob = art.predict_proba(np.array([1e-4], dtype=np.float32))
    assert prob == pytest.approx(1.0 / (1.0 + math.exp(-50.0)), abs=1e-12)
    assert np.isfinite(prob)


def test_predict_proba_rejects_bad_shapes(tmp_path):
    npz_path, _ = _write_artifact(
        tmp_path, weights=[1.0, 2.0], bias=0.0, mean=[0.0, 0.0], std=[1.0, 1.0]
    )
    art = ProbeArtifact.load(npz_path)
    with pytest.raises(ValueError):
        art.predict_proba(np.zeros(3))
    with pytest.raises(ValueError):
        art.predict_proba(np.zeros((2, 3)))
    with pytest.raises(ValueError):
        art.predict_proba(np.zeros((1, 1, 2)))


def test_predict_proba_rejects_non_finite_hidden(tmp_path):
    npz_path, _ = _write_artifact(
        tmp_path, weights=[1.0, 2.0], bias=0.0, mean=[0.0, 0.0], std=[1.0, 1.0]
    )
    art = ProbeArtifact.load(npz_path)
    with pytest.raises(ValueError):
        art.predict_proba(np.array([np.nan, 0.0]))
    with pytest.raises(ValueError):
        art.predict_proba(np.array([[0.0, np.inf]]))
    with pytest.raises(ValueError):
        art.predict_proba(np.array([0.0, -np.inf]))


def test_load_validates_shapes(tmp_path):
    npz_path, _ = _write_artifact(
        tmp_path, weights=[1.0, 2.0], bias=0.0, mean=[0.0], std=[1.0, 1.0]
    )
    with pytest.raises(ValueError):
        ProbeArtifact.load(npz_path)


@pytest.mark.parametrize("std", [0.0, -0.5])
def test_load_rejects_non_positive_std(tmp_path, std):
    npz_path, _ = _write_artifact(tmp_path, weights=[1.0], bias=0.0, mean=[0.0], std=[std])
    with pytest.raises(ValueError):
        ProbeArtifact.load(npz_path)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"weights": [1.0], "mean": [0.0], "std": [1.0], "bias": float("nan")},
        {"weights": [float("inf")], "mean": [0.0], "std": [1.0], "bias": 0.0},
        {"weights": [1.0], "mean": [float("-inf")], "std": [1.0], "bias": 0.0},
        {"weights": [1.0], "mean": [0.0], "std": [float("nan")], "bias": 0.0},
    ],
)
def test_load_validates_finite_values(tmp_path, kwargs):
    npz_path, _ = _write_artifact(tmp_path, **kwargs)
    with pytest.raises(ValueError):
        ProbeArtifact.load(npz_path)


def test_load_rejects_non_floating_array_dtype(tmp_path):
    npz_path, _ = _write_artifact(
        tmp_path,
        weights=[1, 2],
        bias=0.0,
        mean=[0.0, 0.0],
        std=[1.0, 1.0],
        weights_dtype=np.int64,
    )
    with pytest.raises(ValueError):
        ProbeArtifact.load(npz_path)


def test_load_requires_threshold(tmp_path):
    meta = _meta()
    del meta["threshold"]
    npz_path, _ = _write_artifact(
        tmp_path, weights=[1.0], bias=0.0, mean=[0.0], std=[1.0], meta=meta
    )
    with pytest.raises(ValueError):
        ProbeArtifact.load(npz_path)


@pytest.mark.parametrize("threshold", [-0.01, 1.01, float("nan"), float("inf"), True, "0.5"])
def test_load_rejects_bad_threshold(tmp_path, threshold):
    npz_path, _ = _write_artifact(
        tmp_path,
        weights=[1.0],
        bias=0.0,
        mean=[0.0],
        std=[1.0],
        meta=_meta(threshold=threshold),
    )
    with pytest.raises(ValueError):
        ProbeArtifact.load(npz_path)


@pytest.mark.parametrize(
    "meta_overrides",
    [
        {"format_version": 2},
        {"format_version": 1.0},
        {"format_version": True},
        {"format_version": "1"},
    ],
)
def test_load_requires_format_version_1(tmp_path, meta_overrides):
    npz_path, _ = _write_artifact(
        tmp_path, weights=[1.0], bias=0.0, mean=[0.0], std=[1.0], meta=_meta(**meta_overrides)
    )
    with pytest.raises(ValueError):
        ProbeArtifact.load(npz_path)


def test_load_requires_format_version_present(tmp_path):
    meta = _meta()
    del meta["format_version"]
    npz_path, _ = _write_artifact(
        tmp_path, weights=[1.0], bias=0.0, mean=[0.0], std=[1.0], meta=meta
    )
    with pytest.raises(ValueError):
        ProbeArtifact.load(npz_path)


def test_load_rejects_layer_mismatch(tmp_path):
    npz_path, _ = _write_artifact(
        tmp_path,
        weights=[1.0],
        bias=0.0,
        mean=[0.0],
        std=[1.0],
        layer=2,
        meta=_meta(layer=3),
    )
    with pytest.raises(ValueError):
        ProbeArtifact.load(npz_path)


@pytest.mark.parametrize("layer", [-1, -5])
def test_load_rejects_negative_layer(tmp_path, layer):
    npz_path, _ = _write_artifact(
        tmp_path,
        weights=[1.0],
        bias=0.0,
        mean=[0.0],
        std=[1.0],
        layer=layer,
        meta=_meta(layer=layer),
    )
    with pytest.raises(ValueError):
        ProbeArtifact.load(npz_path)


@pytest.mark.parametrize(
    "layer_raw",
    [
        np.asarray(2.0, dtype=np.float32),
        np.asarray(True, dtype=np.bool_),
        np.asarray([2, 3], dtype=np.int64),
        np.asarray([], dtype=np.int64),
        np.asarray("2"),
    ],
)
def test_load_rejects_non_integer_npz_layer(tmp_path, layer_raw):
    npz_path, _ = _write_artifact(
        tmp_path, weights=[1.0], bias=0.0, mean=[0.0], std=[1.0], layer_raw=layer_raw
    )
    with pytest.raises(ValueError):
        ProbeArtifact.load(npz_path)


@pytest.mark.parametrize("layer", [2.0, True, [2], [], "2"])
def test_load_rejects_non_integer_json_layer(tmp_path, layer):
    npz_path, _ = _write_artifact(
        tmp_path,
        weights=[1.0],
        bias=0.0,
        mean=[0.0],
        std=[1.0],
        layer=2,
        meta=_meta(layer=layer),
    )
    with pytest.raises(ValueError):
        ProbeArtifact.load(npz_path)


@pytest.mark.parametrize("max_tokens", [0, -5, 1024.0, True, [1024], [], "1024"])
def test_load_rejects_bad_max_tokens(tmp_path, max_tokens):
    npz_path, _ = _write_artifact(
        tmp_path,
        weights=[1.0],
        bias=0.0,
        mean=[0.0],
        std=[1.0],
        meta=_meta(max_tokens=max_tokens),
    )
    with pytest.raises(ValueError):
        ProbeArtifact.load(npz_path)


def test_load_requires_max_tokens(tmp_path):
    meta = _meta()
    del meta["max_tokens"]
    npz_path, _ = _write_artifact(
        tmp_path, weights=[1.0], bias=0.0, mean=[0.0], std=[1.0], meta=meta
    )
    with pytest.raises(ValueError):
        ProbeArtifact.load(npz_path)


def test_load_missing_files_raise(tmp_path):
    with pytest.raises(FileNotFoundError):
        ProbeArtifact.load(tmp_path / "nope.npz")
    npz_path, json_path = _write_artifact(tmp_path, weights=[1.0], bias=0.0, mean=[0.0], std=[1.0])
    json_path.unlink()
    with pytest.raises(FileNotFoundError):
        ProbeArtifact.load(npz_path)
