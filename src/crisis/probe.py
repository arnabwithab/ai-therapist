"""F029 linear crisis probe artifact (numpy only, no torch/sklearn)."""

import json
import math
from pathlib import Path

import numpy as np

ARRAY_KEYS = ("weights", "bias", "mean", "std", "layer")
SUPPORTED_FORMAT_VERSION = 1


def _float_array(value, name):
    arr = np.asarray(value)
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.floating):
        raise ValueError(f"{name} must have a floating dtype")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr


def _local_int(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")  # noqa: TRY004
    return int(value)


def _json_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")  # noqa: TRY004
    return value


def _npz_int_scalar(value, name):
    arr = np.asarray(value)
    if arr.ndim > 1 or arr.size != 1:
        raise ValueError(f"{name} must be a single integer scalar")
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"{name} must be an integer")
    return int(arr.reshape(-1)[0])


def _validate(weights, bias, mean, std, layer, threshold, max_tokens):
    weights = _float_array(weights, "weights")
    bias = _float_array(bias, "bias")
    mean = _float_array(mean, "mean")
    std = _float_array(std, "std")
    if weights.ndim != 1 or weights.size == 0:
        raise ValueError("weights must be a non-empty 1-D array")
    if mean.shape != weights.shape or std.shape != weights.shape:
        raise ValueError("weights, mean and std must have the same shape")
    if bias.size != 1 or bias.ndim > 1:
        raise ValueError("bias must be a scalar")
    if not np.all(std > 0):
        raise ValueError("std values must be positive")
    layer = _local_int(layer, "layer")
    if layer < 0:
        raise ValueError("layer must be non-negative")
    max_tokens = _local_int(max_tokens, "max_tokens")
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    if isinstance(threshold, bool) or not isinstance(
        threshold, (int, float, np.integer, np.floating)
    ):
        raise ValueError("threshold must be a finite number")  # noqa: TRY004
    threshold = float(threshold)
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be finite and between 0 and 1")
    return (
        weights,
        float(bias.reshape(-1)[0]),
        mean,
        std,
        layer,
        threshold,
        max_tokens,
    )


class ProbeArtifact:
    """Linear probe over standardized last-token hidden states."""

    def __init__(
        self,
        weights,
        bias,
        mean,
        std,
        layer,
        threshold,
        max_tokens=1024,
        meta=None,
    ):
        (
            self.weights,
            self.bias,
            self.mean,
            self.std,
            self.layer,
            self.threshold,
            self.max_tokens,
        ) = _validate(weights, bias, mean, std, layer, threshold, max_tokens)
        self.meta = dict(meta or {})
        if "format_version" in self.meta:
            version = _json_int(self.meta["format_version"], "format_version")
            if version != SUPPORTED_FORMAT_VERSION:
                raise ValueError(f"unsupported probe format_version: {version}")

    @classmethod
    def load(cls, npz_path, json_path=None):
        npz_path = Path(npz_path)
        json_path = (
            Path(json_path)
            if json_path is not None
            else npz_path.with_name(npz_path.stem + ".json")
        )
        if not npz_path.is_file():
            raise FileNotFoundError(f"probe artifact not found: {npz_path}")
        if not json_path.is_file():
            raise FileNotFoundError(f"probe metadata not found: {json_path}")
        try:
            meta = json.loads(json_path.read_text())
        except ValueError as e:
            raise ValueError(f"invalid probe metadata JSON: {e}") from e
        if not isinstance(meta, dict):
            raise ValueError("probe metadata must be a JSON object")  # noqa: TRY004
        if "format_version" not in meta:
            raise ValueError("probe metadata missing format_version")
        format_version = _json_int(meta["format_version"], "format_version")
        if format_version != SUPPORTED_FORMAT_VERSION:
            raise ValueError(f"unsupported probe format_version: {format_version}")
        if "threshold" not in meta:
            raise ValueError("probe metadata missing threshold")
        if "layer" not in meta:
            raise ValueError("probe metadata missing layer")
        if "max_tokens" not in meta:
            raise ValueError("probe metadata missing max_tokens")
        meta_layer = _json_int(meta["layer"], "metadata layer")
        max_tokens = _json_int(meta["max_tokens"], "metadata max_tokens")
        with np.load(npz_path, allow_pickle=False) as data:
            missing = [k for k in ARRAY_KEYS if k not in data.files]
            if missing:
                raise ValueError(f"probe artifact missing arrays: {missing}")
            weights = data["weights"]
            bias = data["bias"]
            mean = data["mean"]
            std = data["std"]
            layer = _npz_int_scalar(data["layer"], "layer")
        if meta_layer != layer:
            raise ValueError(f"layer mismatch: artifact has {layer}, metadata has {meta_layer}")
        return cls(
            weights=weights,
            bias=bias,
            mean=mean,
            std=std,
            layer=layer,
            threshold=meta["threshold"],
            max_tokens=max_tokens,
            meta=meta,
        )

    def predict_proba(self, hidden):
        arr = np.asarray(hidden, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError("hidden contains non-finite values")
        if arr.ndim == 1:
            if arr.shape[0] != self.weights.shape[0]:
                raise ValueError(
                    f"hidden size {arr.shape[0]} does not match probe dimension "
                    f"{self.weights.shape[0]}"
                )
            return float(self._sigmoid(self._logit(arr)))
        if arr.ndim == 2:
            if arr.shape[1] != self.weights.shape[0]:
                raise ValueError(
                    f"hidden size {arr.shape[1]} does not match probe dimension "
                    f"{self.weights.shape[0]}"
                )
            return self._sigmoid(self._logit_batch(arr))
        raise ValueError(f"hidden must be 1-D or 2-D, got shape {arr.shape}")

    def _logit_batch(self, arr):
        weights = self.weights.astype(np.float64)
        mean = self.mean.astype(np.float64)
        std = np.maximum(self.std.astype(np.float64), 1e-6)
        x = (arr - mean) / std
        return x @ weights + float(np.asarray(self.bias).reshape(-1)[0])

    def _logit(self, arr):
        weights = self.weights.astype(np.float64)
        mean = self.mean.astype(np.float64)
        std = np.maximum(self.std.astype(np.float64), 1e-6)
        x = (arr - mean) / std
        return float(x @ weights + float(np.asarray(self.bias).reshape(-1)[0]))

    @staticmethod
    def _sigmoid(logits):
        z = np.clip(logits, -50.0, 50.0)
        return 1.0 / (1.0 + np.exp(-z))
