"""F029 linear crisis probe artifact (numpy only, no torch/sklearn)."""

import json
from pathlib import Path

import numpy as np

ARRAY_KEYS = ("weights", "bias", "mean", "std", "layer")


def _validate(weights, bias, mean, std, layer, threshold, max_tokens):
    weights = np.asarray(weights, dtype=np.float32)
    bias = np.asarray(bias, dtype=np.float32)
    mean = np.asarray(mean, dtype=np.float32)
    std = np.asarray(std, dtype=np.float32)
    if weights.ndim != 1 or weights.size == 0:
        raise ValueError("weights must be a non-empty 1-D array")
    if mean.shape != weights.shape or std.shape != weights.shape:
        raise ValueError("weights, mean and std must have the same shape")
    if bias.size != 1:
        raise ValueError("bias must be a scalar")
    for name, arr in (("weights", weights), ("bias", bias), ("mean", mean), ("std", std)):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} contains non-finite values")
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise ValueError("threshold must be a finite number")  # noqa: TRY004
    if not np.isfinite(float(threshold)):
        raise ValueError("threshold must be a finite number")
    if isinstance(layer, bool) or not isinstance(layer, (int, np.integer)):
        raise ValueError("layer must be an integer")  # noqa: TRY004
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, (int, np.integer)):
        raise ValueError("max_tokens must be an integer")  # noqa: TRY004
    if int(max_tokens) <= 0:
        raise ValueError("max_tokens must be positive")
    return (
        weights,
        float(bias.reshape(-1)[0]),
        mean,
        std,
        int(layer),
        float(threshold),
        int(max_tokens),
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
        if "threshold" not in meta:
            raise ValueError("probe metadata missing threshold")
        with np.load(npz_path, allow_pickle=False) as data:
            missing = [k for k in ARRAY_KEYS if k not in data.files]
            if missing:
                raise ValueError(f"probe artifact missing arrays: {missing}")
            weights = data["weights"]
            bias = data["bias"]
            mean = data["mean"]
            std = data["std"]
            layer = int(np.asarray(data["layer"]).reshape(-1)[0])
        if "layer" in meta:
            try:
                meta_layer = int(meta["layer"])
            except (TypeError, ValueError) as e:
                raise ValueError("metadata layer must be an integer") from e
            if meta_layer != layer:
                raise ValueError(f"layer mismatch: artifact has {layer}, metadata has {meta_layer}")
        max_tokens = meta.get("max_tokens", 1024)
        try:
            max_tokens = int(max_tokens)
        except (TypeError, ValueError) as e:
            raise ValueError("metadata max_tokens must be an integer") from e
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
