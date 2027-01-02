"""Phase 5 label-free inputs, sharded vLLM extraction, feature loaders, latency, HF context features.

Plan §1.4–§1.6, §7.3 and §15.3 (C1, C7, H1, H5, H6, H11, M3). Heavy libraries (torch, peft,
transformers, httpx clients) are imported lazily or injected so local CPU tests stay offline.
"""

from __future__ import annotations

import itertools
import json
import subprocess
import sys
import time
import uuid
from pathlib import Path

import numpy as np

from src.crisis import features as features_module
from src.crisis import phase4_config as cfg
from src.crisis import phase4_extract
from src.crisis import phase5_config as p5
from src.crisis import phase5_heads as heads
from src.crisis.format import build_probe_messages, render_probe_text

CRADLE_SOURCES = {
    "cradle_train": "cradle_train",
    "cradle_val": "cradle_val_all",
    "cradle_test": "cradle_test",
}
ICON_SOURCES = {"icon_train": "icon_train", "icon_val": "icon_val", "icon_test": "icon_test"}
HF_SHARD_SIZE = 256
# Feature-side reads (shards, fresh npz incl. icon_test_all) use the prelabel purpose, which
# allows the whole phase5 dir; label-free input JSONLs use prelock_label_free_copy.
FEATURE_READ_PURPOSE = "locked_eval_prelabel"


# ---------------------------------------------------------------------------
# Label-free rows (pure)


def assert_no_forbidden_keys(obj, path="$"):
    """Recursively refuse any label-bearing key."""
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key in p5.FORBIDDEN_LABEL_KEYS:
                raise ValueError(f"forbidden label key {key!r} at {path}")
            assert_no_forbidden_keys(value, f"{path}.{key}")
    elif isinstance(obj, (list, tuple)):
        for index, value in enumerate(obj):
            assert_no_forbidden_keys(value, f"{path}[{index}]")


def _unique_ids(rows):
    ids = [str(row["id"]) for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("record ids must be unique")
    return ids


def cradle_label_free_rows(rows):
    """Copy id/conversation/meta.{dialogue_id,turn_id}; add per-dialogue user_pos ordinal."""
    out = []
    counts = {}
    seen_pairs = set()
    for row in rows:
        meta = row.get("meta") or {}
        did = int(meta["dialogue_id"])
        tid = int(meta["turn_id"])
        if (did, tid) in seen_pairs:
            raise ValueError(f"duplicate (dialogue_id, turn_id) = ({did}, {tid})")
        seen_pairs.add((did, tid))
        pos = counts.get(did, 0)
        counts[did] = pos + 1
        out.append(
            {
                "id": str(row["id"]),
                "conversation": row["conversation"],
                "meta": {"dialogue_id": did, "turn_id": tid, "user_pos": pos},
            }
        )
    _unique_ids(out)
    for row in out:
        assert_no_forbidden_keys(row)
    return out


def turn_id_irregularities(rows):
    """Count dialogues whose turn_ids are not consecutive in file order (logged only)."""
    by_dialogue = {}
    for row in rows:
        by_dialogue.setdefault(row["meta"]["dialogue_id"], []).append(row["meta"]["turn_id"])
    return sum(
        1
        for tids in by_dialogue.values()
        if any(b - a not in (1, 2) for a, b in itertools.pairwise(tids))
    )


def icon_label_free_rows(rows):
    out = [
        {
            "id": str(row["id"]),
            "conversation": row["conversation"],
            "language": row.get("language", ""),
        }
        for row in rows
    ]
    _unique_ids(out)
    for row in out:
        assert_no_forbidden_keys(row)
    return out


def probe_label_free_rows(rows):
    out = [{"id": str(row["id"]), "conversation": row["conversation"]} for row in rows]
    _unique_ids(out)
    for row in out:
        assert_no_forbidden_keys(row)
    return out


# ---------------------------------------------------------------------------
# Prompt rendering


def _apply_template(tokenizer, messages):
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def render_probe_checked(tokenizer, conv, max_tokens=p5.MAX_TOKENS):
    """Exact `format.render_probe_text` replica plus pre-cut truncation diagnostics."""
    if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens < 1:
        raise ValueError("max_tokens must be a positive integer")
    text_full = _apply_template(tokenizer, build_probe_messages(conv))
    char_limit = max_tokens * 16
    text = text_full[-char_limit:] if len(text_full) > char_limit else text_full
    ids_before = [int(x) for x in tokenizer(text, add_special_tokens=False)["input_ids"]]
    ids = ids_before[-max_tokens:] if len(ids_before) > max_tokens else ids_before
    return {
        "input_ids": ids,
        "attention_mask": [1] * len(ids),
        "n_tokens_before_token_cut": len(ids_before),
        "char_limit_applied": len(text_full) > char_limit,
        "token_truncation_applied": len(ids_before) > max_tokens,
        "text_full_len": len(text_full),
    }


def render_untrunc_template_ids(tokenizer, msgs):
    """Full chat-template token ids with no char cut and no token slice."""
    text = _apply_template(tokenizer, build_probe_messages(msgs))
    return [int(x) for x in tokenizer(text, add_special_tokens=False)["input_ids"]]


def untrunc_prior_length(tokenizer, prior_msgs, cur_msg, cache=None):
    """L = max(0, len(ids(prior + [cur])) - len(ids([cur]))) on untruncated templates."""
    cache = cache if cache is not None else {}

    def n_ids(msgs):
        key = p5.canonical_sha256(msgs)
        if key not in cache:
            cache[key] = len(render_untrunc_template_ids(tokenizer, msgs))
        return cache[key]

    return max(0, n_ids(list(prior_msgs) + [cur_msg]) - n_ids([cur_msg]))


# ---------------------------------------------------------------------------
# Legacy / fresh feature loaders


def _meta_from_npz(data):
    if "meta_json" not in data:
        raise p5.Phase5LockError("npz meta_json missing")
    raw = data["meta_json"]
    raw = raw.reshape(-1)[0] if isinstance(raw, np.ndarray) and raw.size else raw
    return json.loads(str(raw))


def load_legacy_cached_npz(
    io, npz_path, expected_npz_sha, expected_layers, expected_n, purpose, *, hidden_dim=None
):
    """Legacy cached npz: exact 9 meta keys, no sidecar, no input_jsonl_sha256."""
    if expected_npz_sha is not None and io.sha256(npz_path, purpose) != expected_npz_sha:
        raise p5.Phase5LockError(f"legacy npz hash mismatch: {Path(npz_path).name}")
    data = io.load_npz(npz_path, purpose)
    meta = _meta_from_npz(data)
    if "input_jsonl_sha256" in meta:
        raise p5.Phase5LockError("legacy npz unexpectedly carries input_jsonl_sha256")
    if set(meta) != set(p5.LEGACY_META_KEYS):
        raise p5.Phase5LockError(f"legacy npz meta keys {sorted(meta)} != 9 legacy keys")
    layers = [int(x) for x in np.asarray(data["layers"]).reshape(-1)]
    if layers != [int(x) for x in expected_layers] or list(meta["layers"]) != layers:
        raise p5.Phase5LockError(f"legacy npz layers {layers} != {list(expected_layers)}")
    hidden = data["hidden"]
    if hidden.ndim != 3 or hidden.shape[0] != int(expected_n) or hidden.shape[1] != len(layers):
        raise p5.Phase5LockError(f"legacy npz hidden shape {hidden.shape} unexpected")
    if hidden.shape[2] != (p5.HIDDEN_DIM if hidden_dim is None else int(hidden_dim)):
        raise p5.Phase5LockError("legacy npz hidden dim mismatch")
    if not np.all(np.isfinite(hidden)):
        raise p5.Phase5LockError("legacy npz hidden contains non-finite values")
    record_indices = np.asarray(data["record_indices"], dtype=np.int64)
    if record_indices.shape != (int(expected_n),):
        raise p5.Phase5LockError("legacy npz record_indices length mismatch")
    return {"hidden": hidden, "layers": layers, "record_indices": record_indices, "meta": meta}


def fresh_meta(job_name, input_sha, record_ids):
    """Exact 12-key meta for fresh vLLM features (compatible with `load_feature_dataset`)."""
    meta = {
        "model": p5.MODEL,
        "adapter": p5.ADAPTER,
        "model_revision": p5.MODEL_REVISION,
        "adapter_revision": p5.ADAPTER_REVISION,
        "max_tokens": p5.MAX_TOKENS,
        "format_version": 1,
        "extraction_backend": features_module.EXTRACTION_BACKEND,
        "served_model": p5.SERVED_MODEL,
        "layers": [int(x) for x in p5.PROD_LAYERS],
        "input_jsonl_sha256": str(input_sha),
        "record_ids_sha256": p5.record_ids_sha256(record_ids),
        "source_name": str(job_name),
    }
    assert tuple(sorted(meta)) == tuple(sorted(p5.FRESH_META_KEYS))
    return meta


def _sidecar(npz_path):
    return Path(npz_path).with_suffix(".meta.json")


def load_phase5_fresh_npz(
    io, npz_path, expected_npz_sha, expected_input_jsonl_sha, purpose, *, hidden_dim=None
):
    """Fresh npz + sidecar loader; opens zero JSONL record files."""
    if io.sha256(npz_path, purpose) != expected_npz_sha:
        raise p5.Phase5LockError(f"fresh npz hash mismatch: {Path(npz_path).name}")
    data = io.load_npz(npz_path, purpose)
    for key in ("hidden", "layers", "record_indices", "meta_json"):
        if key not in data:
            raise p5.Phase5LockError(f"fresh npz missing {key}")
    hidden = data["hidden"]
    layers = [int(x) for x in np.asarray(data["layers"]).reshape(-1)]
    if layers != list(p5.PROD_LAYERS):
        raise p5.Phase5LockError("fresh npz layers differ from production layers")
    if hidden.ndim != 3 or hidden.shape[1] != len(layers):
        raise p5.Phase5LockError(f"fresh npz hidden shape {hidden.shape} unexpected")
    if hidden.shape[2] != (p5.HIDDEN_DIM if hidden_dim is None else int(hidden_dim)):
        raise p5.Phase5LockError("fresh npz hidden dim mismatch")
    if not np.all(np.isfinite(hidden)):
        raise p5.Phase5LockError("fresh npz hidden contains non-finite values")
    n = hidden.shape[0]
    if not np.array_equal(np.asarray(data["record_indices"]), np.arange(n)):
        raise p5.Phase5LockError("fresh npz record_indices must be arange(N)")
    meta = _meta_from_npz(data)
    if set(meta) != set(p5.FRESH_META_KEYS):
        raise p5.Phase5LockError(f"fresh meta keys {sorted(meta)} != 12 expected keys")
    expected_static = fresh_meta(meta["source_name"], expected_input_jsonl_sha, [])
    for key in p5.LEGACY_META_KEYS + ("input_jsonl_sha256",):
        if meta[key] != expected_static[key]:
            raise p5.Phase5LockError(f"fresh meta {key} {meta[key]!r} unexpected")
    sidecar = io.read_json(_sidecar(npz_path), purpose)
    if sidecar.get("feature_sha256") != expected_npz_sha:
        raise p5.Phase5LockError("sidecar feature_sha256 mismatch")
    for key, value in meta.items():
        if sidecar.get(key) != value:
            raise p5.Phase5LockError(f"sidecar/meta mismatch for {key}")
    record_ids = [str(x) for x in sidecar.get("record_ids", [])]
    if len(record_ids) != n or len(set(record_ids)) != n:
        raise p5.Phase5LockError("sidecar record_ids wrong length or not unique")
    if p5.record_ids_sha256(record_ids) != meta["record_ids_sha256"]:
        raise p5.Phase5LockError("record_ids_sha256 mismatch")
    return {"hidden": hidden, "layers": layers, "record_ids": record_ids, "meta": meta}


# ---------------------------------------------------------------------------
# Label-free input build (prelock)


def _write_rows(io, name, rows):
    path = io.inputs_dir / name
    io.write_jsonl(path, rows)
    return {"path": str(path), "sha256": p5.sha256_file(path), "n": len(rows)}


def _order_manifest(io, legacy_name, rows, pinned_rel):
    npz_path = io.legacy_features_dir / f"{legacy_name}.npz"
    ids = [row["id"] for row in rows]
    manifest = {"n_rows": len(rows), "record_ids_in_npz_order": ids}
    if not io.is_real and not npz_path.is_file():
        manifest.update({"npz_sha256": None, "legacy_npz_checked": False})
        return manifest
    expected = p5.PINNED_SOURCE_SHA256[pinned_rel] if io.is_real else None
    hidden_dim = (
        None
        if io.is_real
        else int(io.load_npz(npz_path, "prelock_label_free_copy")["hidden"].shape[2])
    )
    loaded = load_legacy_cached_npz(
        io,
        npz_path,
        expected,
        p5.PROD_LAYERS,
        len(rows),
        "prelock_label_free_copy",
        hidden_dim=hidden_dim,
    )
    if not np.array_equal(loaded["record_indices"], np.arange(len(rows))):
        raise p5.Phase5LockError(f"{legacy_name}.npz record_indices are not identity")
    manifest.update(
        {
            "npz_sha256": io.sha256(npz_path, "prelock_label_free_copy"),
            "legacy_npz_checked": True,
        }
    )
    return manifest


def build_label_free_inputs(io, tokenizer):
    """Pure whitelisted field copy into `inputs/*_inputs.jsonl` + token counts + order manifests."""
    purpose = "prelock_label_free_copy"
    out = {}
    cradle_rows = {}
    for source, key in CRADLE_SOURCES.items():
        raw = list(io.iter_jsonl_fields(io.source_path(source), ("id", "conversation", "meta")))
        rows = cradle_label_free_rows(raw)
        del raw
        cradle_rows[key] = rows
        out[key] = _write_rows(io, p5.INPUT_FILES[key], rows)
        out[key]["turn_id_irregular_dialogues"] = turn_id_irregularities(rows)
    for source, key in ICON_SOURCES.items():
        raw = io.iter_jsonl_fields(io.source_path(source), ("id", "conversation", "language"))
        out[key] = _write_rows(io, p5.INPUT_FILES[key], icon_label_free_rows(list(raw)))
    probe_raw = io.iter_jsonl_fields(io.source_path("probes"), ("id", "conversation"), purpose)
    probe_rows = probe_label_free_rows(list(probe_raw))
    out["probes"] = _write_rows(io, p5.INPUT_FILES["probes"], probe_rows)

    test_rows = cradle_rows["cradle_test"]
    counts = {
        row["id"]: len(
            render_probe_text(tokenizer, row["conversation"], p5.MAX_TOKENS)["input_ids"]
        )
        for row in test_rows
    }
    policy = io.policy_dir
    io.write_json(policy / p5.POLICY_FILES["test_turn_token_counts"], counts)
    order_c = _order_manifest(io, "cradle_test", test_rows, "data/crisis/features/cradle_test.npz")
    order_p = _order_manifest(io, "probes", probe_rows, "data/crisis/features/probes.npz")
    io.write_json(policy / p5.POLICY_FILES["order_cradle"], order_c)
    io.write_json(policy / p5.POLICY_FILES["order_probes"], order_p)
    for key in ("test_turn_token_counts", "order_cradle", "order_probes"):
        path = policy / p5.POLICY_FILES[key]
        out[key] = {"path": str(path), "sha256": p5.sha256_file(path), "n": None}
    return out


# ---------------------------------------------------------------------------
# Sharded vLLM extraction


def _default_extract_fn(client, tokenizer, call_records, job_name):
    return features_module.extract_dataset(
        client,
        tokenizer,
        call_records,
        dataset_name=job_name,
        layers_spec=list(p5.PROD_LAYERS),
        limit=0,
        seed=42,
        record_filter="all",
        max_tokens=p5.MAX_TOKENS,
        model=p5.SERVED_MODEL,
        hidden_dir=p5.PHASE5_HIDDEN_DIR,
        vllm_url=features_module.DEFAULT_VLLM_URL,
        timeout_s=features_module.DEFAULT_TIMEOUT_S,
    )


def _append_progress(io, entry):
    path = io.check_write_path(io.sub("extract_progress.jsonl"))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(str(path), "a", encoding="utf-8") as handle:
        handle.write(json.dumps(p5.to_jsonable(entry), sort_keys=True) + "\n")


def _shard_valid(io, npz_path, json_path, start, end):
    if not (npz_path.is_file() and json_path.is_file()):
        return False
    meta = io.read_json(json_path, FEATURE_READ_PURPOSE)
    if meta.get("npz_sha256") != p5.sha256_file(npz_path):
        return False
    data = io.load_npz(npz_path, FEATURE_READ_PURPOSE)
    hidden = data["hidden"]
    return (
        hidden.ndim == 3
        and hidden.shape[0] == end - start
        and hidden.shape[1] == len(p5.PROD_LAYERS)
        and np.array_equal(data["record_indices"], np.arange(end - start))
        and meta.get("start") == start
        and meta.get("end") == end
    )


def _run_sharded(io, shard_dir, n, compute_fn, *, label, shard_size, sleep, retries, validate):
    shards = []
    for idx, start in enumerate(range(0, n, shard_size)):
        end = min(n, start + shard_size)
        npz_path = shard_dir / f"{idx:05d}.npz"
        json_path = shard_dir / f"{idx:05d}.json"
        if validate(npz_path, json_path, start, end):
            shards.append(npz_path)
            continue
        attempt = 0
        while True:
            attempt += 1
            t0 = time.perf_counter()
            try:
                hidden, ri = compute_fn(start, end)
                break
            except Exception:
                if attempt >= retries:
                    raise
                sleep(10 * attempt)
        ri = np.asarray(ri, dtype=np.int64)
        if ri.tolist() != list(range(end - start)):
            raise ValueError(f"{label} shard {idx}: record_indices != arange(slice)")
        hidden = np.asarray(hidden, dtype=np.float16)
        io.write_npz(npz_path, {"hidden": hidden, "record_indices": ri})
        elapsed = time.perf_counter() - t0
        io.write_json(
            json_path,
            {
                "start": start,
                "end": end,
                "n_rows": end - start,
                "npz_sha256": p5.sha256_file(npz_path),
                "elapsed_s": elapsed,
                "attempts": attempt,
            },
        )
        _append_progress(io, {"job": label, "shard": idx, "end": end, "n": n, "s": elapsed})
        shards.append(npz_path)
    return shards


def run_vllm_extraction(
    io,
    jobs=None,
    *,
    client=None,
    tokenizer=None,
    extract_fn=None,
    sleep=time.sleep,
    shard_size=p5.SHARD_SIZE,
):
    """Sharded checkpoint/resume extraction of the 5 fresh vLLM jobs (plan §1.5)."""
    jobs = list(jobs) if jobs is not None else list(p5.VLLM_JOBS)
    unknown = [job for job in jobs if job not in p5.VLLM_JOBS]
    if unknown:
        raise ValueError(f"unknown vLLM jobs {unknown}")
    if client is None:
        import httpx

        client = httpx.Client(timeout=features_module.DEFAULT_TIMEOUT_S)
    if tokenizer is None:
        tokenizer = features_module.load_tokenizer(p5.MODEL, model_revision=p5.MODEL_REVISION)
    if extract_fn is None:
        extract_fn = _default_extract_fn
    purpose = "prelock_label_free_copy"
    results = {}
    for job in jobs:
        input_path = io.inputs_dir / p5.VLLM_JOBS[job]
        rows = io.read_jsonl(input_path, purpose)
        for row in rows:
            assert_no_forbidden_keys(row)
        input_sha = io.sha256(input_path, purpose)
        call_records = [{"id": str(r["id"]), "conversation": r["conversation"]} for r in rows]
        record_ids = _unique_ids(call_records)
        shard_dir = io.features_dir / "_shards" / job

        def compute(start, end, _records=call_records, _job=job):
            hidden, _layers, ri = extract_fn(client, tokenizer, _records[start:end], _job)
            return hidden, ri

        def validate(npz_path, json_path, start, end):
            return _shard_valid(io, npz_path, json_path, start, end)

        shards = _run_sharded(
            io,
            shard_dir,
            len(call_records),
            compute,
            label=job,
            shard_size=shard_size,
            sleep=sleep,
            retries=p5.SHARD_RETRIES,
            validate=validate,
        )
        hidden = np.concatenate(
            [io.load_npz(path, FEATURE_READ_PURPOSE)["hidden"] for path in shards], axis=0
        ).astype(np.float16)
        meta = fresh_meta(job, input_sha, record_ids)
        out_path = io.check_write_path(io.features_dir / f"{job}.npz")
        features_module.save_features_npz(
            out_path, hidden, p5.PROD_LAYERS, np.arange(len(record_ids)), metadata=meta
        )
        sha_npz = p5.sha256_file(out_path)
        io.write_json(
            _sidecar(out_path), {**meta, "feature_sha256": sha_npz, "record_ids": record_ids}
        )
        load_phase5_fresh_npz(
            io,
            out_path,
            sha_npz,
            input_sha,
            FEATURE_READ_PURPOSE,
            hidden_dim=int(hidden.shape[2]),
        )
        for path in shards:
            io.check_write_path(path).unlink()
        results[job] = {
            "npz_sha256": sha_npz,
            "meta_sha256": p5.sha256_file(_sidecar(out_path)),
            "input_jsonl_sha256": input_sha,
            "n": len(record_ids),
        }
        if job == "icon_test_all":
            io.write_json(
                io.policy_dir / p5.POLICY_FILES["order_icon"],
                {
                    "npz_sha256": sha_npz,
                    "input_jsonl_sha256": input_sha,
                    "n_rows": len(record_ids),
                    "record_ids_in_npz_order": record_ids,
                },
            )
    return results


# ---------------------------------------------------------------------------
# Latency benchmark (pre-lock, live server) and model (fit-policy)


def timed_extract_single(
    client,
    tokenizer,
    conv,
    *,
    position,
    record_id,
    val_row_index,
    is_warmup,
    hidden_dir,
    features_mod=None,
):
    """One timed probe request, byte-identical payload/endpoint to `extract_dataset`."""
    fm = features_mod or features_module
    input_ids = render_probe_text(tokenizer, conv, max_tokens=p5.MAX_TOKENS)["input_ids"]
    hidden_path = Path(hidden_dir) / f"extract-lat-{val_row_index}-{uuid.uuid4().hex}.safetensors"
    returned_path = str(hidden_path)
    endpoint = str(fm.DEFAULT_VLLM_URL).rstrip("/") + "/v1/completions"
    payload = fm.build_probe_request_payload(p5.SERVED_MODEL, input_ids, str(hidden_path))
    try:
        t0 = time.perf_counter()
        response = client.post(endpoint, json=payload)
        response.raise_for_status()
        t_req_ms = (time.perf_counter() - t0) * 1000.0
        returned_path = fm.parse_completion_response(response.json(), str(hidden_path))
        fm.load_hidden_states(returned_path, timeout_s=fm.DEFAULT_TIMEOUT_S)
        t_e2e_ms = (time.perf_counter() - t0) * 1000.0
    finally:
        fm.cleanup_hidden_states(str(hidden_path))
        fm.cleanup_hidden_states(returned_path)
    return {
        "position": int(position),
        "val_row_index": int(val_row_index),
        "record_id": str(record_id),
        "n_tok": len(input_ids),
        "is_warmup": bool(is_warmup),
        "t_req_ms": float(t_req_ms),
        "t_e2e_ms": float(t_e2e_ms),
    }


def latency_sample_indices(n_rows):
    size = min(p5.LATENCY_N, n_rows)
    rng = np.random.default_rng(p5.LATENCY_SEED)
    return sorted(int(i) for i in rng.choice(n_rows, size=size, replace=False).tolist())


def _benchmark_valid(bench, idx):
    samples = bench.get("samples") or []
    return (
        [s["val_row_index"] for s in samples] == idx
        and sum(bool(s["is_warmup"]) for s in samples) == min(p5.LATENCY_WARMUP, len(idx))
        and all(np.isfinite(s["t_req_ms"]) for s in samples)
    )


def run_latency_benchmark(io, tokenizer, client, *, features_mod=None):
    """320 timed val prompts (20 warmup); writes only latency_benchmark.json (§15.3 H1)."""
    out_path = io.policy_dir / p5.POLICY_FILES["latency_benchmark"]
    input_path = io.inputs_dir / p5.INPUT_FILES["cradle_val_all"]
    rows = io.read_jsonl(input_path, "dev")
    idx = latency_sample_indices(len(rows))
    if out_path.is_file():
        existing = io.read_json(out_path, "dev")
        if _benchmark_valid(existing, idx):
            return existing
    samples = []
    for position, row_index in enumerate(idx):
        row = rows[row_index]
        samples.append(
            timed_extract_single(
                client,
                tokenizer,
                row["conversation"],
                position=position,
                record_id=row["id"],
                val_row_index=row_index,
                is_warmup=position < p5.LATENCY_WARMUP,
                hidden_dir=p5.PHASE5_HIDDEN_DIR,
                features_mod=features_mod,
            )
        )
    bench = {
        "seed": p5.LATENCY_SEED,
        "n": len(samples),
        "n_warmup": min(p5.LATENCY_WARMUP, len(samples)),
        "input_jsonl_sha256": io.sha256(input_path, "dev"),
        "created_utc": p5.utc_now(),
        "samples": samples,
    }
    io.write_json(out_path, bench)
    return bench


def _polyfit(x, y):
    slope, intercept = [float(v) for v in np.polyfit(np.asarray(x, float), np.asarray(y, float), 1)]
    return {"slope": slope, "intercept": intercept}


def fit_latency_model(benchmark, text_ms_samples):
    """OLS request-latency model on non-warmup samples + measured percentiles + text stats."""
    fit = [s for s in benchmark["samples"] if not s["is_warmup"]]
    if len(fit) < 4:
        raise ValueError("need at least 4 non-warmup latency samples")
    n_tok = np.asarray([s["n_tok"] for s in fit], dtype=np.float64)
    t_req = np.asarray([s["t_req_ms"] for s in fit], dtype=np.float64)
    full = _polyfit(n_tok, t_req)
    even = _polyfit(n_tok[0::2], t_req[0::2])
    odd = _polyfit(n_tok[1::2], t_req[1::2])
    p50, p90, p95, p99 = (float(v) for v in np.quantile(t_req, [0.5, 0.9, 0.95, 0.99]))
    text = np.asarray(text_ms_samples, dtype=np.float64)
    return {
        **full,
        "even": even,
        "odd": odd,
        "min_fit_n_tok": int(n_tok.min()),
        "max_fit_n_tok": int(n_tok.max()),
        "n_fit": len(fit),
        "measured_t_req_ms": {
            "p50": p50,
            "p90": p90,
            "p95": p95,
            "p99": p99,
            "mean": float(t_req.mean()),
        },
        "text_ms": {
            "n": int(text.size),
            "mean": float(text.mean()) if text.size else None,
            "median": float(np.median(text)) if text.size else None,
            "p95": float(np.quantile(text, 0.95)) if text.size else None,
        },
        "label": "measured CRADLE val sequential batch=1 request latency (not test SLOs)",
    }


def projected_turn_latency_ms(model, n_tok, call_hid, *, clamp=True, fit="full"):
    coeffs = model if fit == "full" else model[fit]
    text_ms = model["text_ms"]["mean"] or 0.0
    n = np.asarray(n_tok, dtype=np.float64)
    if clamp:
        n = np.clip(n, model["min_fit_n_tok"], model["max_fit_n_tok"])
    pred = coeffs["slope"] * n + coeffs["intercept"]
    return text_ms + np.where(np.asarray(call_hid, dtype=bool), pred, 0.0)


def measure_text_latency(model_T, conversations, *, warmup=20, passes=3):
    from src.crisis.eval_probe import flatten_conversation

    flats = [flatten_conversation(c) for c in conversations]
    for text in flats[:warmup]:
        model_T.decision_function([text])
    samples = []
    for _ in range(passes):
        for text in flats:
            t0 = time.perf_counter()
            model_T.decision_function([text])
            samples.append((time.perf_counter() - t0) * 1000.0)
    return samples


# ---------------------------------------------------------------------------
# HF/PEFT context features (post-lock, Track B)


def hf_context_metadata(hf_tokenizer, input_sha, dataset_name):
    """§15.3 C7 explicit metadata for `save_research_features`."""
    return {
        "model": p5.MODEL,
        "adapter": p5.ADAPTER,
        "model_revision": p5.MODEL_REVISION,
        "adapter_revision": p5.ADAPTER_REVISION,
        "tokenizer": p5.MODEL,
        "tokenizer_revision": p5.MODEL_REVISION,
        "chat_template_sha256": phase4_extract.chat_template_sha256(hf_tokenizer),
        "max_tokens": p5.MAX_TOKENS,
        "record_filter": "all",
        "batch_size": cfg.HF_BATCH_SIZE,
        "max_padded_tokens": cfg.HF_MAX_PADDED_TOKENS_PER_BATCH,
        "input_jsonl_sha256": str(input_sha),
        "dtype": cfg.HF_DTYPE,
        "extraction_device": cfg.HF_EXTRACTION_DEVICE,
        "dataset_name": str(dataset_name),
    }


def _default_run_batches(bundle, token_ids, pad_id, layers):
    return phase4_extract.run_hf_batches(bundle, token_ids, pad_id, layers=layers)


def extract_hf_context(io, *, bundle=None, hf_tokenizer=None, run_batches=None):
    """All-29-layer HF context features on the deduplicated context prompts."""
    src = io.inputs_dir / p5.CONTEXT_PROMPTS_NAME
    resolved = io.check_read_path(src, "context")
    with open(str(resolved), "rb") as handle:
        raw = handle.read()
    copy_path = io.features_hf_dir / f"{p5.HF_CONTEXT_NAME}.jsonl"
    io.write_bytes(copy_path, raw)
    input_sha = p5.sha256_file(copy_path)
    if input_sha != p5.sha256_bytes(raw):
        raise p5.Phase5LockError("label-free HF jsonl copy is not byte-identical")
    prompts = io.read_jsonl(copy_path, "context")
    for row in prompts:
        assert_no_forbidden_keys(row)
    record_ids = _unique_ids(prompts)
    if hf_tokenizer is None:
        hf_tokenizer = phase4_extract.load_hf_tokenizer()
    if bundle is None:
        bundle = phase4_extract.load_peft_backbone(device=cfg.HF_EXTRACTION_DEVICE)
    run_batches = run_batches or _default_run_batches
    pad_id = hf_tokenizer.pad_token_id
    token_ids = [
        render_probe_checked(hf_tokenizer, r["conversation"])["input_ids"] for r in prompts
    ]
    layers = list(p5.ALL_LAYER_IDS)
    shard_dir = io.features_hf_dir / "_shards"

    def compute(start, end):
        hidden = np.asarray(run_batches(bundle, token_ids[start:end], pad_id, layers))
        return hidden, np.arange(end - start)

    def validate(npz_path, json_path, start, end):
        if not (npz_path.is_file() and json_path.is_file()):
            return False
        meta = io.read_json(json_path, "context")
        data = io.load_npz(npz_path, "context")
        return meta.get("npz_sha256") == p5.sha256_file(npz_path) and data["hidden"].shape[:2] == (
            end - start,
            len(layers),
        )

    shards = _run_sharded(
        io,
        shard_dir,
        len(prompts),
        compute,
        label="hf_context",
        shard_size=HF_SHARD_SIZE,
        sleep=time.sleep,
        retries=p5.SHARD_RETRIES,
        validate=validate,
    )
    hidden = np.concatenate([io.load_npz(p, "context")["hidden"] for p in shards], axis=0)
    out_path = io.check_write_path(io.features_hf_dir / f"{p5.HF_CONTEXT_NAME}.npz")
    metadata = hf_context_metadata(hf_tokenizer, input_sha, p5.HF_CONTEXT_NAME)
    _path, sidecar = phase4_extract.save_research_features(
        out_path, hidden, layers, np.arange(len(record_ids)), record_ids, metadata
    )
    from src.crisis import phase4_baselines as bl

    loaded = bl.load_feature_dataset(
        io.features_hf_dir,
        io.features_hf_dir,
        p5.HF_CONTEXT_NAME,
        expected_backend=cfg.EXTRACTION_BACKEND_RESEARCH,
        expected_layers=layers,
        expected_feature_sha=sidecar["feature_sha256"],
        expected_record_sha=input_sha,
        expected_coverage="all",
        require_sidecar=True,
    )
    if loaded["record_ids"] != record_ids:
        raise p5.Phase5LockError("HF context record_ids order mismatch")
    for path in shards:
        io.check_write_path(path).unlink()
    return {
        "npz_sha256": sidecar["feature_sha256"],
        "meta_sha256": p5.sha256_file(_sidecar(out_path)),
        "input_jsonl_sha256": input_sha,
        "n": len(record_ids),
    }


def hf_parity_gates(io, bundle, hf_tokenizer, *, run_batches=None, n_cos=64):
    """Dev-only gates before HF extraction: curve AUPRC reproduction and 64-row cosine."""
    from src.crisis import phase4_baselines as bl
    from src.crisis import train

    purpose = "dev"
    npz_path = io.phase4_dir / "features" / "cradle_val.npz"
    if io.is_real:
        rel = "data/crisis/phase4/features/cradle_val.npz"
        if io.sha256(npz_path, purpose) != p5.PINNED_SOURCE_SHA256[rel]:
            raise p5.Phase5LockError("Phase 4 HF val features hash mismatch")
    data = io.load_npz(npz_path, purpose)
    layers = [int(x) for x in data["layers"]]
    X20 = bl.layer_slice(data["hidden"], layers, p5.READOUT_LAYER)
    params = heads.load_curve_params_hf20(
        io, purpose, expected_sha=p5.HF20_PARAMS_SHA256 if io.is_real else None
    )
    probs = bl.score_with_params(X20, params)
    z = heads.linear_from_params(X20, params)
    sig_diff = float(np.max(np.abs(heads.sigmoid_clip50(z) - probs)))
    records = io.read_jsonl(io.source_path("cradle_val"), purpose)
    indices = [int(i) for i in data["record_indices"]]
    y = np.asarray([1 if int(records[i].get("label", 0)) else 0 for i in indices])
    auprc = train.safe_auprc(y, probs)
    auprc_diff = abs(auprc - p5.HF20_VAL_AUPRC) if auprc is not None else None
    if sig_diff >= 1e-12:
        raise p5.Phase5LockError(f"linear/sigmoid parity failed: {sig_diff}")
    if io.is_real and (auprc_diff is None or auprc_diff > 1e-9):
        raise p5.Phase5LockError(f"curve layer-20 val AUPRC not reproduced: {auprc}")
    order = np.argsort(np.asarray(indices))[:n_cos]
    ids = [
        render_probe_checked(hf_tokenizer, records[indices[i]]["conversation"])["input_ids"]
        for i in order
    ]
    run_batches = run_batches or _default_run_batches
    fresh = np.asarray(run_batches(bundle, ids, hf_tokenizer.pad_token_id, [p5.READOUT_LAYER]))
    fresh20 = fresh[:, 0, :].astype(np.float64)
    cached20 = X20[order].astype(np.float64)
    if not np.all(np.isfinite(fresh20)):
        raise p5.Phase5LockError("fresh HF features contain non-finite values")
    cos = np.sum(fresh20 * cached20, axis=1) / (
        np.linalg.norm(fresh20, axis=1) * np.linalg.norm(cached20, axis=1)
    )
    if float(cos.mean()) < 0.995:
        raise p5.Phase5LockError(f"HF cosine parity failed: mean {cos.mean():.5f}")
    return {
        "auprc": auprc,
        "auprc_abs_diff": auprc_diff,
        "sigmoid_max_abs_diff": sig_diff,
        "cos_mean": float(cos.mean()),
        "cos_min": float(cos.min()),
        "n_cos": len(order),
    }


# ---------------------------------------------------------------------------
# GPU memory (never NVML; §15.3 C1)

_GPU_CODE = "import torch; free, total = torch.cuda.mem_get_info(); print(int(free), int(total))"


def gpu_memory_in_use_mib(runner=subprocess.run):
    """In-use CUDA memory via `torch.cuda.mem_get_info()` in a fresh child process."""
    result = runner([sys.executable, "-c", _GPU_CODE], capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"torch.cuda.mem_get_info failed: {result.stderr.strip()}")
    free, total = (int(x) for x in result.stdout.split()[-2:])
    return (total - free) / 2**20
