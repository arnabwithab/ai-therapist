"""Phase 5 readout heads: raw unclamped linear scores, text Pipeline head, SHA-checked persistence.

Plan §1.2–§1.3, §7.1. Raw linear predictors are never `logit(clamp(p))`.
"""

from __future__ import annotations

import io as _io
import json
from pathlib import Path

import numpy as np

from src.crisis import phase4_baselines as bl
from src.crisis import phase5_config as p5
from src.crisis import train
from src.crisis.eval_probe import flatten_conversation

PARAM_KEYS = ("weights", "bias", "mean", "std")


def sigmoid_clip50(z):
    z = np.clip(np.asarray(z, dtype=np.float64), -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-z))


def linear_from_params(X, params):
    """Raw float64 linear predictor after float32 input cast (matches `bl.score_with_params`)."""
    X64 = np.asarray(X, dtype=np.float32).astype(np.float64)
    if X64.ndim == 1:
        X64 = X64.reshape(1, -1)
    m = np.asarray(params["mean"], dtype=np.float64)
    s = np.maximum(np.asarray(params["std"], dtype=np.float64), 1e-6)
    w = np.asarray(params["weights"], dtype=np.float64)
    return ((X64 - m) / s) @ w + float(np.asarray(params["bias"]).reshape(-1)[0])


def linear_from_params_chunked(X, params, chunk=512):
    X = np.asarray(X)
    out = np.empty(X.shape[0], dtype=np.float64)
    for start in range(0, X.shape[0], chunk):
        out[start : start + chunk] = linear_from_params(X[start : start + chunk], params)
    return out


def proba_from_params_dict(X, params):
    return bl.score_with_params(X, params)


def params_float32_byte_sha(params):
    payload = b"".join(np.asarray(params[k], dtype=np.float32).tobytes() for k in PARAM_KEYS)
    return p5.sha256_bytes(payload)


def threshold_at_fpr(negative_probabilities, target_fpr=p5.TARGET_FPR):
    """`train.threshold_at_fpr` on probabilities, returned as a Python float (§15.3 L1)."""
    probs = np.asarray(negative_probabilities, dtype=np.float64)
    if probs.size and (probs.min() < 0.0 or probs.max() > 1.0):
        raise ValueError("threshold_at_fpr expects probabilities in [0, 1], not raw logits")
    return float(train.threshold_at_fpr(probs, target_fpr))


def concat_prod_layers(hidden, layers):
    if [int(x) for x in np.asarray(layers).reshape(-1)] != list(p5.PROD_LAYERS):
        raise ValueError("concat_prod_layers requires the 8 production layers in order")
    return np.concatenate(
        [bl.layer_slice(hidden, layers, layer) for layer in p5.PROD_LAYERS], axis=1
    ).astype(np.float32)


# ---------------------------------------------------------------------------
# Text head


def _flat(conversations):
    return [flatten_conversation(conv) for conv in conversations]


def fit_text_logit_head(conversations, y):
    """Word(1,2)+char_wb(3,5) TF-IDF + LR `Pipeline` matching `bl.fit_tfidf_model` exactly."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import FeatureUnion, Pipeline

    texts = _flat(conversations)
    y = np.asarray(y, dtype=np.int64).reshape(-1)
    if len(texts) != y.shape[0]:
        raise ValueError("conversations and y lengths differ")
    if np.unique(y).size < 2:
        raise ValueError("text head needs both classes")
    pipe = Pipeline(
        [
            (
                "features",
                FeatureUnion(
                    [
                        (
                            "word",
                            TfidfVectorizer(
                                ngram_range=(1, 2), max_features=50000, sublinear_tf=True
                            ),
                        ),
                        (
                            "char",
                            TfidfVectorizer(
                                analyzer="char_wb",
                                ngram_range=(3, 5),
                                max_features=50000,
                                sublinear_tf=True,
                            ),
                        ),
                    ]
                ),
            ),
            ("clf", LogisticRegression(C=1.0, max_iter=2000, random_state=42)),
        ]
    )
    pipe.fit(texts, y)
    return pipe


def score_text_raw(model, conversations):
    return np.asarray(model.decision_function(_flat(conversations)), dtype=np.float64)


def score_text_proba(model, conversations):
    return np.asarray(model.predict_proba(_flat(conversations))[:, 1], dtype=np.float64)


# ---------------------------------------------------------------------------
# Persistence with SHA-first verification


def save_params_npz(io, path, params):
    arrays = {k: np.asarray(params[k], dtype=np.float32) for k in PARAM_KEYS}
    buf = _io.BytesIO()
    np.savez(buf, **arrays)
    io.write_bytes(path, buf.getvalue())
    return p5.sha256_file(path), params_float32_byte_sha(arrays)


def load_params_npz(io, path, expected_sha, purpose):
    if io.sha256(path, purpose) != expected_sha:
        raise p5.Phase5LockError(f"params npz hash mismatch: {Path(path).name}")
    data = io.load_npz(path, purpose)
    return {k: data[k] for k in PARAM_KEYS}


def save_joblib(io, path, model):
    import joblib

    buf = _io.BytesIO()
    joblib.dump(model, buf)
    io.write_bytes(path, buf.getvalue())
    return p5.sha256_file(path)


def load_joblib(io, path, expected_sha, purpose):
    import joblib

    if io.sha256(path, purpose) != expected_sha:
        raise p5.Phase5LockError(f"joblib hash mismatch: {Path(path).name}")
    resolved = io.check_read_path(path, purpose)
    with open(str(resolved), "rb") as handle:
        return joblib.load(handle)


def load_probe_artifact(io, purpose, *, verify_sha=True):
    from src.crisis.probe import ProbeArtifact

    npz = io.probe_dir / "probe.npz"
    meta = io.probe_dir / "probe.json"
    if verify_sha and io.is_real:
        for path, rel in (
            (npz, "eval/crisis_probe/probe.npz"),
            (meta, "eval/crisis_probe/probe.json"),
        ):
            if io.sha256(path, purpose) != p5.PINNED_SOURCE_SHA256[rel]:
                raise p5.Phase5LockError(f"F029 probe file hash mismatch: {rel}")
    io.check_read_path(npz, purpose)
    io.check_read_path(meta, purpose)
    return ProbeArtifact.load(npz, meta)


def load_curve_params_hf20(io, purpose, *, expected_sha=p5.HF20_PARAMS_SHA256):
    data = io.load_npz(io.phase4_dir / "curve_probes.npz", purpose)
    idx = [int(x) for x in data["layers"]].index(p5.READOUT_LAYER)
    params = {k: np.asarray(data[k][idx], dtype=np.float32) for k in PARAM_KEYS}
    if expected_sha is not None and params_float32_byte_sha(params) != expected_sha:
        raise p5.Phase5LockError("curve_probes layer-20 param bytes hash mismatch")
    return params


def curve_layer20_entry(io, purpose):
    curve = json.loads(io.read_text(io.phase4_dir / "curve.json", purpose))
    return next(entry for entry in curve["layers"] if int(entry["layer"]) == p5.READOUT_LAYER)
