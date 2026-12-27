"""F029 vLLM hidden-state probe client: score a conversation via the serving vLLM."""

import logging
import math
import numbers
import os
import threading
from pathlib import Path
from uuid import uuid4

import httpx
import numpy as np

from src.crisis.features import EXTRACTION_BACKEND, require_layers
from src.crisis.format import render_probe_text
from src.crisis.hidden_state_io import (
    cleanup_hidden_states,
    load_hidden_states,
    sweep_hidden_states,
)
from src.crisis.probe import ProbeArtifact

log = logging.getLogger(__name__)

DEFAULT_PROBE_PATH = "models/crisis_probe/probe.npz"
DEFAULT_MODEL = "Qwen/Qwen3-1.7B"
DEFAULT_ADAPTER = "arnabwithab/ai-therapist-qwen3-1.7b-dpo-lora"
DEFAULT_SERVED_MODEL = "ai-therapist-qwen3-1.7b-dpo"
DEFAULT_VLLM_URL = "http://localhost:8000"
DEFAULT_HIDDEN_DIR = "/dev/shm/crisis_hs"
DEFAULT_TIMEOUT_S = 5.0
DEFAULT_HIDDEN_TTL_S = 60.0
PINNED_MODEL_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
PINNED_ADAPTER_REVISION = "3e40a244312516ed8cd8da4d0c29d87c1c2fe6a9"


class ProbeError(Exception):
    """The vLLM hidden-state probe request or extraction failed."""


def _clean_meta(value):
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def check_artifact_metadata(meta, model_name, adapter_name):
    """Reject artifacts for another model/adapter or without pinned provenance."""
    for key, expected in (("model", model_name), ("adapter", adapter_name)):
        recorded = _clean_meta(meta.get(key))
        expected_clean = _clean_meta(expected)
        if recorded is not None and recorded != expected_clean:
            raise ValueError(
                f"probe artifact {key} {recorded!r} does not match configured " f"{expected!r}"
            )
    for key, expected in (
        ("model_revision", PINNED_MODEL_REVISION),
        ("adapter_revision", PINNED_ADAPTER_REVISION),
    ):
        recorded = _clean_meta(meta.get(key))
        if recorded is None:
            raise ValueError(f"probe artifact missing {key}")
        if recorded != expected:
            raise ValueError(
                f"probe artifact {key} {recorded!r} does not match required {expected!r}"
            )
    backend = _clean_meta(meta.get("extraction_backend"))
    if backend is not None and backend != EXTRACTION_BACKEND:
        raise ValueError(f"probe artifact unsupported extraction_backend {backend!r}")


def _validate_artifact_layer(artifact):
    # Serving vLLM must extract exactly the artifact's recorded extraction layers;
    # legacy single-layer artifacts without extraction_layers use [artifact.layer].
    layer = artifact.layer
    if isinstance(layer, bool) or not isinstance(layer, int) or layer < 0:
        raise ValueError("probe artifact layer must be a non-negative integer")
    meta = artifact.meta if isinstance(artifact.meta, dict) else {}
    meta_layer = meta.get("layer")
    if isinstance(meta_layer, bool) or not isinstance(meta_layer, int):
        raise ValueError(  # noqa: TRY004 - provenance validation uses ValueError
            "probe metadata layer must be an integer"
        )
    if layer != meta_layer:
        raise ValueError(
            f"probe artifact layer {layer!r} does not match metadata layer {meta_layer!r}"
        )


def _resolve_extraction_layers(artifact):
    layer = artifact.layer
    meta = artifact.meta if isinstance(artifact.meta, dict) else {}
    if "extraction_layers" not in meta:
        return [layer]
    try:
        layers = require_layers(meta.get("extraction_layers"))
    except ValueError as exc:
        raise ValueError(f"invalid probe artifact extraction_layers: {exc}") from exc
    if layer not in layers:
        raise ValueError(f"probe artifact layer {layer} not present in extraction_layers {layers}")
    return layers


def _resolve_str(label, value, env_name, default):
    if value is None:
        raw = os.environ.get(env_name, "").strip()
        return raw or default
    text = str(value).strip()
    if not text:
        raise ValueError(f"{label} must not be empty")
    return text


def _validate_timeout(value):
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(  # noqa: TRY004 - config validation uses ValueError
            "crisis probe timeout must be a positive finite number"
        )
    timeout = float(value)
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("crisis probe timeout must be a positive finite number")
    return timeout


def _env_float(name, default, *, positive=False):
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        log.warning("invalid %s=%r; using %s", name, raw, default)
        return default
    if not math.isfinite(value) or (positive and value <= 0):
        log.warning("invalid %s=%r; using %s", name, raw, default)
        return default
    return value


def probe_timeout_s():
    """Resolve the probe timeout env, warning and falling back on invalid values."""
    return _env_float("CRISIS_PROBE_TIMEOUT_S", DEFAULT_TIMEOUT_S, positive=True)


def hidden_ttl_s(timeout_s):
    """Resolve hidden-state sweep TTL; must exceed the probe wait timeout."""
    fallback = max(DEFAULT_HIDDEN_TTL_S, timeout_s * 2.0)
    raw = os.environ.get("CRISIS_HIDDEN_TTL_S", "").strip()
    if not raw:
        return fallback
    try:
        value = float(raw)
    except ValueError:
        log.warning("invalid CRISIS_HIDDEN_TTL_S=%r; using %s", raw, fallback)
        return fallback
    if not math.isfinite(value) or value <= timeout_s:
        log.warning("invalid CRISIS_HIDDEN_TTL_S=%r; using %s", raw, fallback)
        return fallback
    return value


def _extract_last_token_hidden(payload, input_ids, layer_index, expected_layers=None):
    if isinstance(layer_index, bool) or not isinstance(layer_index, (int, np.integer)):
        raise ProbeError("probe hidden states layer index must be an integer")
    layer_index = int(layer_index)
    if layer_index < 0:
        raise ProbeError("probe hidden states layer index must be non-negative")
    if expected_layers is None:
        n_layers = layer_index + 1
    elif isinstance(expected_layers, (list, tuple, np.ndarray)):
        n_layers = len(expected_layers)
    elif isinstance(expected_layers, bool) or not isinstance(expected_layers, (int, np.integer)):
        raise ProbeError("probe hidden states layer count must be an integer")
    else:
        n_layers = int(expected_layers)
    if n_layers < 1 or layer_index >= n_layers:
        raise ProbeError(
            f"probe hidden states layer index {layer_index} is out of range "
            f"for {n_layers} layers"
        )
    if not isinstance(payload, dict):
        raise ProbeError("probe hidden states payload is not a mapping")
    if "token_ids" not in payload:
        raise ProbeError("probe hidden states missing token_ids")
    if "hidden_states" not in payload:
        raise ProbeError("probe hidden states missing hidden_states")

    token_ids = np.asarray(payload["token_ids"])
    expected_ids = np.asarray(input_ids, dtype=np.int64)
    if token_ids.ndim != 1 or token_ids.shape[0] != expected_ids.shape[0]:
        raise ProbeError("probe hidden states token_ids mismatch")
    if not np.issubdtype(token_ids.dtype, np.integer):
        raise ProbeError("probe hidden states token_ids must be integers")
    if not np.array_equal(token_ids.astype(np.int64), expected_ids):
        raise ProbeError("probe hidden states token_ids mismatch")

    hidden = np.asarray(payload["hidden_states"])
    if hidden.dtype == np.bool_ or not np.issubdtype(hidden.dtype, np.floating):
        raise ProbeError("probe hidden_states must be a floating array")
    token_count = expected_ids.shape[0]
    if hidden.ndim != 3:
        raise ProbeError(f"probe hidden_states shape {hidden.shape} is invalid")
    if hidden.shape[0] != token_count or hidden.shape[1] != n_layers or hidden.shape[2] < 1:
        raise ProbeError(f"probe hidden_states shape {hidden.shape} is invalid")
    if not np.all(np.isfinite(hidden)):
        raise ProbeError("probe hidden_states contains non-finite values")
    return hidden[-1, layer_index, :]


class VLLMProbeClient:
    """Scores one conversation through vLLM's hidden-state extraction hooks."""

    def __init__(
        self,
        probe_path=None,
        vllm_url=None,
        served_model=None,
        tokenizer_name=None,
        hidden_dir=None,
        timeout_s=None,
        tokenizer=None,
        transport=None,
    ):
        self.probe_path = _resolve_str(
            "probe_path", probe_path, "CRISIS_PROBE_PATH", DEFAULT_PROBE_PATH
        )
        self.vllm_url = _resolve_str("vllm_url", vllm_url, "VLLM_URL", DEFAULT_VLLM_URL)
        self.served_model = _resolve_str(
            "served_model", served_model, "AI_THERAPIST_MODEL", DEFAULT_SERVED_MODEL
        )
        self.hidden_dir = Path(
            _resolve_str("hidden_dir", hidden_dir, "CRISIS_HIDDEN_DIR", DEFAULT_HIDDEN_DIR)
        )
        if timeout_s is None:
            self.timeout_s = probe_timeout_s()
        else:
            self.timeout_s = _validate_timeout(timeout_s)
        if tokenizer_name is None:
            self.tokenizer_name = DEFAULT_MODEL
        else:
            self.tokenizer_name = _resolve_str("tokenizer_name", tokenizer_name, "", DEFAULT_MODEL)
        self.tokenizer = tokenizer
        self._tokenizer_lock = threading.Lock()
        self._transport = transport

        self.artifact = ProbeArtifact.load(self.probe_path)
        check_artifact_metadata(self.artifact.meta, DEFAULT_MODEL, DEFAULT_ADAPTER)
        _validate_artifact_layer(self.artifact)
        self.extraction_layers = _resolve_extraction_layers(self.artifact)
        self._layer_index = self.extraction_layers.index(self.artifact.layer)

    def _get_tokenizer(self):
        if self.tokenizer is not None:
            return self.tokenizer
        with self._tokenizer_lock:
            if self.tokenizer is None:
                from transformers import AutoTokenizer

                revision = _clean_meta(self.artifact.meta.get("model_revision"))
                kwargs = {"revision": revision} if revision else {}
                self.tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_name, **kwargs)
        return self.tokenizer

    def _sweep_hidden(self):
        ttl = hidden_ttl_s(self.timeout_s)
        try:
            sweep_hidden_states(str(self.hidden_dir), max_age_s=ttl)
        except Exception as e:  # noqa: BLE001 - best-effort cleanup
            log.warning("crisis hidden-state sweep failed: %s", e)

    def _request_hidden_path(self, input_ids, probe_path):
        body = {
            "model": self.served_model,
            "prompt": input_ids,
            "max_tokens": 1,
            "temperature": 0.0,
            "stream": False,
            "kv_transfer_params": {"hidden_states_path": str(probe_path)},
        }
        client_kwargs = {
            "base_url": self.vllm_url,
            "timeout": self.timeout_s,
        }
        if self._transport is not None:
            client_kwargs["transport"] = self._transport
        try:
            with httpx.Client(**client_kwargs) as http_client:
                resp = http_client.post("/v1/completions", json=body)
                resp.raise_for_status()
        except httpx.HTTPStatusError as e:
            raise ProbeError(f"crisis probe request failed: HTTP {e.response.status_code}") from e
        except httpx.TimeoutException as e:
            raise ProbeError(f"crisis probe request timed out: {e}") from e
        except (httpx.HTTPError, httpx.InvalidURL, ValueError) as e:
            raise ProbeError(f"crisis probe request failed: {e}") from e
        try:
            response_body = resp.json()
        except ValueError as e:
            raise ProbeError(f"crisis probe returned invalid JSON: {e}") from e
        if not isinstance(response_body, dict):
            raise ProbeError("crisis probe response is not an object")
        kv_params = response_body.get("kv_transfer_params")
        if isinstance(kv_params, dict):
            raw_path = kv_params.get("hidden_states_path")
            if isinstance(raw_path, str) and raw_path.strip():
                return Path(raw_path.strip())
        return probe_path

    def _predict(self, input_ids, hidden_path):
        try:
            payload = load_hidden_states(str(hidden_path), timeout_s=self.timeout_s)
        except ProbeError:
            raise
        except Exception as e:
            raise ProbeError(f"failed to load probe hidden states: {e}") from e
        hidden_vector = _extract_last_token_hidden(
            payload, input_ids, self._layer_index, self.extraction_layers
        )
        try:
            prob = float(self.artifact.predict_proba(hidden_vector))
        except Exception as e:
            raise ProbeError(f"probe prediction failed: {e}") from e
        if not math.isfinite(prob):
            raise ProbeError("probe score is not finite")
        threshold = float(self.artifact.threshold)
        layer = int(self.artifact.layer)
        return {
            "score": prob,
            "threshold": threshold,
            "crisis": bool(prob >= threshold),
            "layer": layer,
        }

    def score(self, conversation):
        tokenizer = self._get_tokenizer()
        rendered = render_probe_text(tokenizer, conversation, max_tokens=self.artifact.max_tokens)
        input_ids = [int(token_id) for token_id in rendered["input_ids"]]
        if not input_ids:
            raise ValueError("rendered probe conversation is empty")
        try:
            self.hidden_dir.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            raise ProbeError(f"cannot create probe hidden directory: {e}") from e
        self._sweep_hidden()
        probe_path = self.hidden_dir / f"probe-{uuid4().hex}.safetensors"
        returned_path = probe_path
        try:
            returned_path = self._request_hidden_path(input_ids, probe_path)
            return self._predict(input_ids, returned_path)
        finally:
            cleanup_paths = [probe_path]
            if returned_path != probe_path:
                cleanup_paths.insert(0, returned_path)
            for path in cleanup_paths:
                try:
                    cleanup_hidden_states(str(path))
                except Exception as e:  # noqa: BLE001 - best-effort cleanup
                    log.warning("failed to clean up probe hidden states %s: %s", path, e)
