"""F029-5 crisis probe artifact — round-trip, prediction, validation."""

import json
import math

import numpy as np
import pytest

from src.crisis.probe import ProbeArtifact


def _write_artifact(tmp_path, *, weights, bias, mean, std, layer=2, meta=None, name="probe"):
    npz_path = tmp_path / f"{name}.npz"
    np.savez(
        npz_path,
        weights=np.asarray(weights, dtype=np.float32),
        bias=np.asarray(bias, dtype=np.float32),
        mean=np.asarray(mean, dtype=np.float32),
        std=np.asarray(std, dtype=np.float32),
        layer=np.asarray(layer, dtype=np.int64),
    )
    metadata = {
        "model": "Qwen/Qwen3-1.7B",
        "adapter": "arnabwithab/ai-therapist-qwen3-1.7b-dpo-lora",
        "layer": layer,
        "threshold": 0.5,
        "max_tokens": 1024,
        "format_version": 1,
    }
    if meta is not None:
        metadata = meta
    json_path = tmp_path / f"{name}.json"
    json_path.write_text(json.dumps(metadata))
    return npz_path, json_path


def test_load_reads_artifact_and_metadata(tmp_path):
    npz_path, _ = _write_artifact(
        tmp_path,
        weights=[1.0, 2.0],
        bias=-0.5,
        mean=[0.5, 1.0],
        std=[0.5, 2.0],
        layer=7,
        meta={
            "model": "Qwen/Qwen3-1.7B",
            "adapter": "arnabwithab/ai-therapist-qwen3-1.7b-dpo-lora",
            "layer": 7,
            "threshold": 0.42,
            "max_tokens": 512,
            "format_version": 1,
        },
    )
    art = ProbeArtifact.load(npz_path)
    assert art.weights.shape == (2,)
    assert float(art.bias) == pytest.approx(-0.5)
    assert art.layer == 7
    assert art.threshold == pytest.approx(0.42)
    assert art.max_tokens == 512
    assert art.meta["model"] == "Qwen/Qwen3-1.7B"


def test_load_accepts_explicit_json_path(tmp_path):
    npz_path, json_path = _write_artifact(tmp_path, weights=[1.0], bias=0.0, mean=[0.0], std=[1.0])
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


def test_predict_proba_clips_zero_std_and_extreme_logits(tmp_path):
    npz_path, _ = _write_artifact(tmp_path, weights=[1.0], bias=0.0, mean=[0.0], std=[0.0])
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


def test_load_validates_shapes(tmp_path):
    npz_path, _ = _write_artifact(
        tmp_path, weights=[1.0, 2.0], bias=0.0, mean=[0.0], std=[1.0, 1.0]
    )
    with pytest.raises(ValueError):
        ProbeArtifact.load(npz_path)


def test_load_validates_finite_values(tmp_path):
    npz_path, _ = _write_artifact(
        tmp_path, weights=[float("nan"), 2.0], bias=0.0, mean=[0.0, 0.0], std=[1.0, 1.0]
    )
    with pytest.raises(ValueError):
        ProbeArtifact.load(npz_path)


def test_load_requires_threshold(tmp_path):
    npz_path, _ = _write_artifact(
        tmp_path,
        weights=[1.0],
        bias=0.0,
        mean=[0.0],
        std=[1.0],
        meta={"model": "Qwen/Qwen3-1.7B", "adapter": "a", "layer": 2, "max_tokens": 1024},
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
        meta={
            "model": "Qwen/Qwen3-1.7B",
            "adapter": "a",
            "layer": 3,
            "threshold": 0.5,
            "max_tokens": 1024,
            "format_version": 1,
        },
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
