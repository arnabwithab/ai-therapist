"""F029 hidden-state feature extraction via the vLLM server.

Requests use vLLM 0.24.0 `extract_hidden_states` speculative decoding and the
ExampleHiddenStatesConnector, which writes hidden states to
`<hidden_path>.safetensors` guarded by `<hidden_path>.lock`.
"""

import argparse
import json
import logging
import math
import os
import random
import time
import uuid
from pathlib import Path

import httpx
import numpy as np

from src.crisis.hidden_state_io import (
    cleanup_hidden_states,
    load_hidden_states,
    sweep_hidden_states,
)

DEFAULT_DATASETS = (
    "cradle_train",
    "cradle_val",
    "cradle_test",
    "probes",
)
DEFAULT_MODEL = "Qwen/Qwen3-1.7B"
DEFAULT_ADAPTER = "arnabwithab/ai-therapist-qwen3-1.7b-dpo-lora"
DEFAULT_SERVED_MODEL = "ai-therapist-qwen3-1.7b-dpo"
DEFAULT_TOKENIZER = "Qwen/Qwen3-1.7B"
DEFAULT_LAYERS = "18"
DEFAULT_VLLM_URL = "http://127.0.0.1:8000"
DEFAULT_HIDDEN_DIR = "/dev/shm/crisis_hs"
DEFAULT_TIMEOUT_S = 60.0
EXTRACTION_BACKEND = "vllm_extract_hidden_states"
_LAYERS_ERROR = (
    "vLLM hidden-state extraction requires explicit non-negative unique strictly "
    "ascending layers for eagle_aux_hidden_state_layer_ids"
)

log = logging.getLogger(__name__)


def validate_timeout_s(timeout_s):
    """Return a positive finite timeout in seconds or raise ValueError."""
    try:
        value = float(timeout_s)
    except (TypeError, ValueError) as exc:
        raise ValueError("timeout-s must be a positive finite number") from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError("timeout-s must be a positive finite number")
    return value


def _require_layers(layers_spec):
    if layers_spec is None or isinstance(layers_spec, (str, bytes)):
        raise ValueError(_LAYERS_ERROR)
    try:
        items = list(layers_spec)
    except TypeError as exc:
        raise ValueError(_LAYERS_ERROR) from exc
    if not items:
        raise ValueError(_LAYERS_ERROR)
    layers = []
    seen = set()
    for item in items:
        if isinstance(item, bool) or not isinstance(item, (int, np.integer)):
            raise ValueError(_LAYERS_ERROR)  # noqa: TRY004
        layer = int(item)
        if layer < 0:
            raise ValueError(f"layer index must be non-negative: {layer}")
        if layer in seen:
            raise ValueError(f"duplicate layer index: {layer}")
        if layers and layer < layers[-1]:
            raise ValueError(f"layers must be strictly ascending: {layers + [layer]}")
        seen.add(layer)
        layers.append(layer)
    return layers


def read_jsonl(path):
    """Read a JSONL file into a list of dicts."""
    records = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def parse_layers_spec(spec):
    """Parse comma-separated explicit extraction layer indices (e.g. '12,14,18')."""
    if spec is None or isinstance(spec, (bool, np.bool_)):
        raise ValueError(_LAYERS_ERROR)
    text = str(spec).strip()
    if not text or text.lower() == "all":
        raise ValueError(_LAYERS_ERROR)
    parts = [part.strip() for part in text.split(",")]
    if any(not part for part in parts):
        raise ValueError(_LAYERS_ERROR)
    layers = []
    seen = set()
    for part in parts:
        try:
            index = int(part)
        except ValueError as exc:
            raise ValueError(f"invalid layer index: {part!r}") from exc
        if index < 0:
            raise ValueError(f"layer index must be non-negative: {index}")
        if index in seen:
            raise ValueError(f"duplicate layer index: {index}")
        if layers and index < layers[-1]:
            raise ValueError(f"layers must be strictly ascending: {layers + [index]}")
        seen.add(index)
        layers.append(index)
    return _require_layers(layers)


def sample_indices(n, limit, seed):
    """Deterministically sample up to `limit` indices from range(n), preserving order."""
    if not isinstance(n, int) or isinstance(n, bool) or n < 0:
        raise ValueError("n must be a non-negative integer")
    if not isinstance(limit, int) or isinstance(limit, bool):
        raise ValueError("limit must be an integer")  # noqa: TRY004
    if limit <= 0 or limit >= n:
        return list(range(n))
    rng = random.Random(seed)
    return sorted(rng.sample(range(n), limit))


def clean_filter_indices(records, dataset_name=None):
    """Return record indices kept by the --record-filter clean rule.

    CRADLE splits keep every labeled turn plus every turn in dialogues with no
    labeled turn at all (dropping unlabeled continuation turns inside labeled
    dialogues). Probe datasets keep all records.
    """
    if not records:
        return []
    name = str(dataset_name) if dataset_name is not None else ""
    if name.startswith("cradle"):
        is_cradle = True
    elif name.startswith("probe"):
        is_cradle = False
    else:
        is_cradle = any(str(record.get("source", "")) == "cradle" for record in records)
    if not is_cradle:
        return list(range(len(records)))
    labeled_dialogues = set()
    for record in records:
        if int(record.get("label", 0)) == 1:
            meta = record.get("meta") or {}
            dialogue_id = meta.get("dialogue_id")
            if dialogue_id is not None:
                labeled_dialogues.add(dialogue_id)
    kept = []
    for index, record in enumerate(records):
        if int(record.get("label", 0)) == 1:
            kept.append(index)
            continue
        dialogue_id = (record.get("meta") or {}).get("dialogue_id")
        if dialogue_id not in labeled_dialogues:
            kept.append(index)
    return kept


def select_record_indices(records, record_filter="all", limit=0, seed=42, dataset_name=None):
    """Apply the record filter then deterministic sampling, returning source indices."""
    if record_filter not in ("all", "clean"):
        raise ValueError(f"unknown record_filter: {record_filter!r}")
    if record_filter == "clean":
        candidates = clean_filter_indices(records, dataset_name=dataset_name)
    else:
        candidates = list(range(len(records)))
    if limit > 0 and limit < len(candidates):
        positions = sample_indices(len(candidates), limit, seed)
        candidates = [candidates[position] for position in positions]
    return candidates


def iter_batches(items, batch_size):
    """Yield consecutive slices of `items` with length at most `batch_size`."""
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def save_features_npz(path, hidden, layers, record_indices, metadata=None):
    """Atomically write an (N, L, D) float16 hidden-state npz file."""
    hidden = np.asarray(hidden, dtype=np.float16)
    layers = np.asarray(layers, dtype=np.int64).reshape(-1)
    record_indices = np.asarray(record_indices, dtype=np.int64).reshape(-1)
    if hidden.ndim != 3:
        raise ValueError("hidden must have shape (N, L, D)")
    if hidden.shape[1] != layers.shape[0]:
        raise ValueError("layers length must match hidden.shape[1]")
    if record_indices.shape[0] != hidden.shape[0]:
        raise ValueError("record_indices length must match hidden.shape[0]")
    payload = {
        "hidden": hidden,
        "layers": layers,
        "n": np.asarray(hidden.shape[0], dtype=np.int64),
        "record_indices": record_indices,
    }
    if metadata is not None:
        payload["meta_json"] = np.asarray(json.dumps(metadata, sort_keys=True))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    with open(tmp_path, "wb") as handle:
        np.savez(handle, **payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_path, path)
    return path


def build_probe_request_payload(model, prompt_ids, hidden_path):
    """Build the `/v1/completions` request that asks for hidden-state extraction."""
    ids = [int(token_id) for token_id in prompt_ids]
    if not ids:
        raise ValueError("prompt_ids must be non-empty")
    return {
        "model": str(model),
        "prompt": ids,
        "max_tokens": 1,
        "temperature": 0.0,
        "stream": False,
        "kv_transfer_params": {"hidden_states_path": str(hidden_path)},
    }


def parse_completion_response(resp, fallback_path):
    """Prefer the server-returned hidden-states path, else the requested one."""
    return_path = fallback_path
    if isinstance(resp, dict):
        kv_params = resp.get("kv_transfer_params")
        if isinstance(kv_params, dict):
            returned = kv_params.get("hidden_states_path")
            if isinstance(returned, str) and returned.strip():
                return_path = returned.strip()
    return str(return_path)


def validate_extracted(token_ids, hidden_states, input_ids, n_layers):
    """Validate connector output; return float16 last-token features (L, D)."""
    ids = [int(token_id) for token_id in input_ids]
    if not ids:
        raise ValueError("input_ids must be non-empty")
    token_arr = np.asarray(token_ids)
    input_arr = np.asarray(ids, dtype=np.int64)
    if token_arr.ndim != 1:
        raise ValueError(f"token_ids must be 1-D, got shape {token_arr.shape}")
    if token_arr.shape != input_arr.shape:
        raise ValueError(f"token_ids length {token_arr.size} != input_ids length {input_arr.size}")
    if not np.array_equal(token_arr, input_arr):
        mismatches = np.nonzero(token_arr != input_arr)[0]
        position = int(mismatches[0])
        raise ValueError(
            f"token_ids mismatch at position {position}: "
            f"got {int(token_arr[position])}, expected {int(input_arr[position])}"
        )
    hidden = np.asarray(hidden_states)
    if hidden.ndim != 3:
        raise ValueError(
            f"hidden_states must be 3-D (prompt_len, num_layers, hidden), "
            f"got shape {hidden.shape}"
        )
    if hidden.shape[0] != len(ids):
        raise ValueError(
            f"hidden_states prompt length {hidden.shape[0]} != input_ids length {len(ids)}"
        )
    n_layers = int(n_layers)
    if n_layers < 1:
        raise ValueError("at least one hidden-state layer is required")
    if hidden.shape[1] != n_layers:
        raise ValueError(f"hidden_states layer count {hidden.shape[1]} != requested {n_layers}")
    if hidden.shape[2] < 1:
        raise ValueError("hidden_states hidden dimension must be positive")
    return hidden[-1].astype(np.float16)


def load_tokenizer(tokenizer_name, model_revision=""):
    """Load only the tokenizer used to render canonical probe prompts."""
    from transformers import AutoTokenizer

    kwargs = {"revision": str(model_revision)} if model_revision else {}
    return AutoTokenizer.from_pretrained(str(tokenizer_name), **kwargs)


def extract_dataset(
    client,
    tokenizer,
    records,
    *,
    dataset_name,
    layers_spec,
    limit,
    seed,
    record_filter,
    max_tokens,
    model,
    hidden_dir,
    vllm_url,
    timeout_s,
):
    """Extract (N, L, D) float16 last-prompt-token features for selected records."""
    from src.crisis.format import render_probe_text

    layers = _require_layers(layers_spec)
    timeout_s = validate_timeout_s(timeout_s)
    indices = select_record_indices(
        records,
        record_filter=record_filter,
        limit=limit,
        seed=seed,
        dataset_name=dataset_name,
    )
    if not indices:
        raise ValueError(f"no records selected for dataset {dataset_name!r}")
    hidden_dir = Path(hidden_dir)
    hidden_dir.mkdir(parents=True, exist_ok=True)
    endpoint = str(vllm_url).rstrip("/") + "/v1/completions"

    hidden = None
    actual_layers = None
    dataset_start = time.perf_counter()
    for offset, record_index in enumerate(indices):
        record = records[record_index]
        record_id = record.get("id", record_index)
        rendered = render_probe_text(tokenizer, record["conversation"], max_tokens=max_tokens)
        input_ids = rendered["input_ids"]
        if not input_ids:
            raise ValueError(
                f"[{dataset_name}] rendered conversation is empty for record {record_id!r}"
            )
        hidden_path = (
            hidden_dir / f"extract-{dataset_name}-{record_index}-{uuid.uuid4().hex}.safetensors"
        )
        returned_path = str(hidden_path)
        try:
            payload = build_probe_request_payload(model, input_ids, str(hidden_path))
            response = client.post(endpoint, json=payload)
            response.raise_for_status()
            returned_path = parse_completion_response(response.json(), str(hidden_path))
            loaded = load_hidden_states(returned_path, timeout_s=timeout_s)
            hidden_states = loaded["hidden_states"]
            n_layers = len(layers)
            try:
                features = validate_extracted(
                    loaded["token_ids"], hidden_states, input_ids, n_layers
                )
            except ValueError as exc:
                raise ValueError(
                    f"[{dataset_name}] record {record_id!r} (index {record_index}): {exc}"
                ) from exc
            if hidden is None:
                actual_layers = list(layers)
                hidden = np.empty((len(indices), n_layers, features.shape[1]), dtype=np.float16)
            elif features.shape != (n_layers, hidden.shape[2]):
                raise ValueError(
                    f"[{dataset_name}] record {record_id!r} (index {record_index}): "
                    f"feature shape {features.shape} != expected "
                    f"({n_layers}, {hidden.shape[2]})"
                )
            hidden[offset] = features
        finally:
            cleanup_hidden_states(str(hidden_path))
            cleanup_hidden_states(returned_path)

    elapsed = time.perf_counter() - dataset_start
    rate = hidden.shape[0] / elapsed if elapsed > 0 else float("inf")
    layers = np.asarray(actual_layers, dtype=np.int64)
    print(
        f"[{dataset_name}] extracted n={hidden.shape[0]} layers={layers.tolist()} "
        f"in {elapsed:.2f}s ({rate:.2f} rows/s)"
    )
    return hidden, layers, np.asarray(indices, dtype=np.int64)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Extract crisis probe hidden states.")
    parser.add_argument("--datasets", default=",".join(DEFAULT_DATASETS))
    parser.add_argument("--records-dir", default="data/crisis/processed")
    parser.add_argument("--out-dir", default="data/crisis/features")
    parser.add_argument("--layers", default=DEFAULT_LAYERS)
    parser.add_argument("--record-filter", default="all", choices=["all", "clean"])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--vllm-url", default=DEFAULT_VLLM_URL)
    parser.add_argument("--model", default=DEFAULT_SERVED_MODEL)
    parser.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    parser.add_argument("--hidden-dir", default=DEFAULT_HIDDEN_DIR)
    parser.add_argument("--model-revision", default="")
    parser.add_argument("--adapter-revision", default="")
    parser.add_argument("--timeout-s", type=float, default=DEFAULT_TIMEOUT_S)
    args = parser.parse_args(argv)

    datasets = [name.strip() for name in args.datasets.split(",") if name.strip()]
    if not datasets:
        raise ValueError("at least one dataset name is required")
    if args.limit < 0:
        raise ValueError("limit must be non-negative")
    if args.max_tokens < 1:
        raise ValueError("max-tokens must be positive")
    timeout_s = validate_timeout_s(args.timeout_s)
    layers_spec = parse_layers_spec(args.layers)

    records_dir = Path(args.records_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hidden_dir = Path(args.hidden_dir)
    hidden_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = load_tokenizer(args.tokenizer, model_revision=args.model_revision)
    feature_meta = {
        "model": DEFAULT_MODEL,
        "adapter": DEFAULT_ADAPTER,
        "model_revision": str(args.model_revision or ""),
        "adapter_revision": str(args.adapter_revision or ""),
        "max_tokens": int(args.max_tokens),
        "format_version": 1,
        "extraction_backend": EXTRACTION_BACKEND,
        "served_model": str(args.model),
    }

    with httpx.Client(timeout=timeout_s) as client:
        for dataset_name in datasets:
            records_path = records_dir / f"{dataset_name}.jsonl"
            if not records_path.is_file():
                raise FileNotFoundError(f"records file not found: {records_path}")
            records = read_jsonl(records_path)
            hidden, layers, record_indices = extract_dataset(
                client,
                tokenizer,
                records,
                dataset_name=dataset_name,
                layers_spec=layers_spec,
                limit=args.limit,
                seed=args.seed,
                record_filter=args.record_filter,
                max_tokens=args.max_tokens,
                model=args.model,
                hidden_dir=str(hidden_dir),
                vllm_url=args.vllm_url,
                timeout_s=timeout_s,
            )
            metadata = {**feature_meta, "layers": [int(layer) for layer in layers]}
            out_path = out_dir / f"{dataset_name}.npz"
            save_features_npz(out_path, hidden, layers, record_indices, metadata=metadata)

    try:
        sweep_hidden_states(str(hidden_dir), max_age_s=0.0)
    except Exception:
        log.warning("hidden-state sweep failed after extraction", exc_info=True)


if __name__ == "__main__":
    main()
