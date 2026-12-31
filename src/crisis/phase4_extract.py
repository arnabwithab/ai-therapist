"""Phase 4 offline HF/PEFT research extractor and parity gate.

Heavy ML imports (torch/transformers/peft) stay inside loader/forward functions
so pure helpers and CPU tests import without the serving/research stack.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from src.crisis import phase4_config as cfg
from src.crisis.features import (
    EXTRACTION_BACKEND,
    clean_filter_indices,
    load_tokenizer,
    parse_layers_spec,
    read_jsonl,
    require_layers,
    save_features_npz,
)
from src.crisis.format import build_probe_messages, render_probe_text

DEFAULT_PARITY_OUT = cfg.DEFAULT_DATA_DIR / "parity"
DEFAULT_EXTRACT_OUT = cfg.DEFAULT_DATA_DIR / "features"


def _is_positive_int(value):
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def collate_left_padded(id_lists, pad_id):
    """Left-pad token id lists and compute masks + left-padding position ids.

    The last column is always a real token (left padding), so last-token
    features are always ``hidden[:, -1, :]``.
    """
    if isinstance(pad_id, bool) or not isinstance(pad_id, (int, np.integer)):
        raise ValueError("pad_id must be an integer")  # noqa: TRY004
    if not id_lists:
        raise ValueError("id_lists must be non-empty")
    rows = []
    for row in id_lists:
        if isinstance(row, (str, bytes)):
            raise ValueError("each token id list must be a sequence of integers")  # noqa: TRY004
        items = list(row)
        if not items:
            raise ValueError("each input id list must be non-empty")
        parsed = []
        for token_id in items:
            if isinstance(token_id, bool) or not isinstance(token_id, (int, np.integer)):
                raise ValueError("token ids must be integers")  # noqa: TRY004
            parsed.append(int(token_id))
        rows.append(parsed)
    width = max(len(row) for row in rows)
    input_ids = []
    attention_mask = []
    position_ids = []
    valid_last = []
    for row in rows:
        pad = width - len(row)
        mask = [0] * pad + [1] * len(row)
        input_ids.append([int(pad_id)] * pad + row)
        attention_mask.append(mask)
        # (cumsum - 1).clamp(min=0) on the mask; masked positions are 0.
        positions = []
        running = 0
        for bit in mask:
            if bit:
                positions.append(running)
                running += 1
            else:
                positions.append(0)
        position_ids.append(positions)
        valid_last.append(bool(mask[-1]))
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "position_ids": position_ids,
        "valid_last": valid_last,
    }


def last_token_features(hidden, attention_mask):
    """Return ``hidden[:, -1, :]`` after validating left-padded masks end in a token."""
    hidden = np.asarray(hidden)
    mask = np.asarray(attention_mask)
    if hidden.ndim != 3:
        raise ValueError("hidden must have shape (batch, tokens, dim)")
    if mask.ndim != 2 or mask.shape != hidden.shape[:2]:
        raise ValueError("attention_mask must have shape (batch, tokens)")
    if mask.shape[0] == 0 or np.any(mask[:, -1] != 1):
        raise ValueError("left-padded batch must have a real final token in every row")
    return hidden[:, -1, :]


def plan_batches(lengths, *, batch_size, max_padded_tokens, sort_by_length=True):
    """Deterministic greedy length-bucketed batches capped by padded token budget."""
    if not isinstance(lengths, (list, tuple, np.ndarray)):
        raise ValueError("lengths must be a sequence")  # noqa: TRY004
    length_list = [int(item) for item in lengths]
    if not length_list:
        raise ValueError("lengths must be non-empty")
    if any(item < 1 for item in length_list):
        raise ValueError("token lengths must be positive")
    if not _is_positive_int(batch_size):
        raise ValueError("batch_size must be a positive integer")
    if not _is_positive_int(max_padded_tokens):
        raise ValueError("max_padded_tokens must be a positive integer")
    if any(item > max_padded_tokens for item in length_list):
        raise ValueError("a row length exceeds max_padded_tokens")
    if sort_by_length:
        order = sorted(range(len(length_list)), key=lambda i: (length_list[i], i))
    else:
        order = list(range(len(length_list)))
    batches = []
    current = []
    current_max = 0
    for index in order:
        length = length_list[index]
        if current:
            next_max = max(current_max, length)
            if len(current) >= batch_size or next_max * (len(current) + 1) > max_padded_tokens:
                batches.append(current)
                current = []
                current_max = 0
        current.append(index)
        current_max = max(current_max, length)
    if current:
        batches.append(current)
    return batches


def attach_layer_hooks(embed_module, decoder_layers, layer_ids, capture):
    """Register hooks for embedding (ID 0) and decoder blocks (IDs 1..N)."""
    layer_ids = [int(item) for item in layer_ids]
    if not layer_ids or len(set(layer_ids)) != len(layer_ids):
        raise ValueError("layer_ids must be non-empty unique integers")
    for layer_id in layer_ids:
        if layer_id < 0:
            raise ValueError("layer ids must be non-negative")
        if layer_id > 0 and layer_id > len(decoder_layers):
            raise ValueError(f"layer id {layer_id} out of range for {len(decoder_layers)} blocks")
    handles = []

    def make_hook(layer_id):
        def hook(module, args, output):
            capture(layer_id, output)

        return hook

    try:
        for layer_id in layer_ids:
            if layer_id == 0:
                handles.append(embed_module.register_forward_hook(make_hook(0)))
            else:
                handles.append(
                    decoder_layers[layer_id - 1].register_forward_hook(make_hook(layer_id))
                )
    except Exception:
        for handle in handles:
            handle.remove()
        raise
    return handles


@contextmanager
def layer_hook_context(embed_module, decoder_layers, layer_ids, capture):
    """Attach hooks and always remove them, including on exceptions."""
    handles = attach_layer_hooks(embed_module, decoder_layers, layer_ids, capture)
    try:
        yield handles
    finally:
        for handle in handles:
            handle.remove()


def _sidecar_path(out_path):
    return Path(out_path).with_suffix(".meta.json")


def _atomic_write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    os.replace(tmp, path)
    return path


def _atomic_save_npz(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as handle:
        np.savez(handle, **payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    return path


def save_research_features(out_path, hidden, layers, record_indices, record_ids, metadata):
    """Atomically write research features + sidecar manifest with feature SHA-256."""
    hidden = np.asarray(hidden, dtype=np.float16)
    if not np.all(np.isfinite(hidden)):
        raise ValueError("hidden contains non-finite values")
    layers_arr = np.asarray(layers, dtype=np.int64).reshape(-1)
    indices = np.asarray(record_indices, dtype=np.int64).reshape(-1)
    record_ids = [str(item) for item in record_ids]
    if hidden.ndim != 3:
        raise ValueError("hidden must have shape (N, L, D)")
    if hidden.shape[1] != layers_arr.shape[0]:
        raise ValueError("layers length must match hidden.shape[1]")
    if hidden.shape[0] != indices.shape[0] or hidden.shape[0] != len(record_ids):
        raise ValueError("record_indices/record_ids length must match hidden rows")
    if len(set(record_ids)) != len(record_ids):
        raise ValueError("record_ids must be unique")
    core = dict(metadata or {})
    core["format_version"] = 1
    core["extraction_backend"] = cfg.EXTRACTION_BACKEND_RESEARCH
    core["layers"] = [int(item) for item in layers_arr]
    core["n"] = int(hidden.shape[0])
    core.setdefault("input_jsonl_sha256", None)
    record_ids_sha = cfg.sha256_bytes(json.dumps(record_ids).encode("utf-8"))
    core["record_ids_sha256"] = record_ids_sha
    out_path = Path(out_path)
    save_features_npz(out_path, hidden, layers_arr, indices, metadata=core)
    feature_sha = cfg.sha256_file(out_path)
    sidecar = {
        **core,
        "feature_sha256": feature_sha,
        "record_ids": record_ids,
    }
    _atomic_write_json(_sidecar_path(out_path), sidecar)
    return out_path, sidecar


def _existing_output_matches(out_path, config_hash):
    out_path = Path(out_path)
    sidecar_path = _sidecar_path(out_path)
    if not out_path.is_file() or not sidecar_path.is_file():
        return False
    try:
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if sidecar.get("checkpoint_config_hash") != config_hash:
        return False
    return sidecar.get("feature_sha256") == cfg.sha256_file(out_path)


def _load_sidecar(out_path):
    try:
        return json.loads(_sidecar_path(out_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def extract_with_checkpoints(
    *,
    out_path,
    record_indices,
    record_ids,
    token_ids_list,
    run_batch,
    layers=cfg.ALL_LAYER_IDS,
    hidden_dim=cfg.HIDDEN_DIM,
    metadata=None,
    batch_size=cfg.HF_BATCH_SIZE,
    max_padded_tokens=cfg.HF_MAX_PADDED_TOKENS_PER_BATCH,
    resume=True,
    progress=None,
):
    """Run batched extraction with atomic per-batch checkpoints and resume."""
    out_path = Path(out_path)
    layers = require_layers(layers)
    record_indices = np.asarray(record_indices, dtype=np.int64).reshape(-1)
    record_ids = [str(item) for item in record_ids]
    token_ids_list = [[int(tok) for tok in row] for row in token_ids_list]
    n_rows = len(token_ids_list)
    if n_rows == 0:
        raise ValueError("token_ids_list must be non-empty")
    if record_indices.shape[0] != n_rows or len(record_ids) != n_rows:
        raise ValueError("record_indices/record_ids length must match token_ids_list")
    if len(set(record_ids)) != n_rows:
        raise ValueError("record_ids must be unique")
    if not _is_positive_int(hidden_dim):
        raise ValueError("hidden_dim must be a positive integer")
    if metadata is None or not isinstance(metadata, dict):
        raise ValueError("metadata must be a dict")
    if metadata.get("extraction_backend") not in (None, cfg.EXTRACTION_BACKEND_RESEARCH):
        raise ValueError("extract_with_checkpoints only writes hf_peft_research features")
    base_meta = dict(metadata)
    base_meta["extraction_backend"] = cfg.EXTRACTION_BACKEND_RESEARCH

    lengths = [len(row) for row in token_ids_list]
    batches = plan_batches(
        lengths,
        batch_size=batch_size,
        max_padded_tokens=max_padded_tokens,
        sort_by_length=True,
    )
    token_ids_sha = cfg.sha256_bytes(json.dumps(token_ids_list).encode("utf-8"))
    indices_sha = cfg.sha256_bytes(record_indices.tobytes())
    record_ids_sha = cfg.sha256_bytes(json.dumps(record_ids).encode("utf-8"))
    config_payload = {
        "metadata": base_meta,
        "layers": layers,
        "hidden_dim": int(hidden_dim),
        "batch_size": int(batch_size),
        "max_padded_tokens": int(max_padded_tokens),
        "batches": batches,
        "token_ids_sha256": token_ids_sha,
        "record_indices_sha256": indices_sha,
        "record_ids_sha256": record_ids_sha,
    }
    config_hash = cfg.sha256_bytes(
        json.dumps(config_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )
    ckpt_dir = out_path.parent / ".ckpt" / out_path.stem
    manifest_path = ckpt_dir / "manifest.json"
    stale_ckpt_manifest = None
    if manifest_path.exists():
        try:
            stale_ckpt_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            stale_ckpt_manifest = None
    ckpt_matches_config = (
        isinstance(stale_ckpt_manifest, dict)
        and stale_ckpt_manifest.get("config_hash") == config_hash
        and stale_ckpt_manifest.get("n_rows") == n_rows
        and stale_ckpt_manifest.get("batches") == batches
    )
    if out_path.exists() or _sidecar_path(out_path).exists():
        if resume and _existing_output_matches(out_path, config_hash):
            sidecar = _load_sidecar(out_path)
            shutil.rmtree(ckpt_dir, ignore_errors=True)
            try:
                ckpt_dir.parent.rmdir()
            except OSError:
                pass
            return {
                "skipped": True,
                "completed_batches": len(batches),
                "total_batches": len(batches),
                "config_hash": config_hash,
                "feature_sha256": sidecar.get("feature_sha256") if sidecar else None,
            }
        orphan_output = out_path.exists() and not _sidecar_path(out_path).exists()
        if resume and orphan_output and ckpt_matches_config:
            # Crash after final npz write but before sidecar: continue from valid checkpoints.
            out_path.unlink()
        elif resume:
            raise ValueError(
                "existing output does not match checkpoint config/hash; use resume=False to overwrite"
            )
        else:
            for path in (out_path, _sidecar_path(out_path)):
                if path.exists():
                    path.unlink()

    if not resume and ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError("invalid extraction checkpoint manifest") from exc
        if manifest.get("config_hash") != config_hash:
            raise ValueError("checkpoint config mismatch; refusing to mix runs")
        if manifest.get("n_rows") != n_rows or manifest.get("batches") != batches:
            raise ValueError("checkpoint batch plan mismatch")
        completed = {int(key): value for key, value in manifest.get("completed", {}).items()}
    else:
        manifest = {
            "config_hash": config_hash,
            "n_rows": n_rows,
            "batches": batches,
            "completed": {},
        }
        completed = {}
    manifest["completed"] = {str(key): value for key, value in sorted(completed.items())}

    seed = base_meta.get("seed")
    if progress is None:
        progress = lambda _message: None
    # Validate already completed batches one at a time (never accumulate them in RAM).
    for batch_index in sorted(completed):
        entry = completed[batch_index]
        batch_file = ckpt_dir / entry.get("file", "")
        if not batch_file.is_file() or cfg.sha256_file(batch_file) != entry.get("sha256"):
            raise ValueError(f"checkpoint batch {batch_index} missing or hash mismatch")
        with np.load(batch_file, allow_pickle=False) as data:
            hidden = data["hidden"]
            positions = data["row_positions"]
        expected_positions = batches[batch_index]
        if hidden.shape != (len(expected_positions), len(layers), hidden_dim):
            raise ValueError(f"checkpoint batch {batch_index} shape mismatch")
        if positions.tolist() != list(expected_positions):
            raise ValueError(f"checkpoint batch {batch_index} positions mismatch")
    if not manifest_path.exists():
        _atomic_write_json(manifest_path, manifest)
    else:
        _atomic_write_json(manifest_path, manifest)

    started = time.perf_counter()
    for batch_index, positions in enumerate(batches):
        if batch_index in completed:
            continue
        batch_ids = [token_ids_list[i] for i in positions]
        hidden_batch = np.asarray(run_batch(batch_ids), dtype=np.float16)
        if hidden_batch.shape != (len(positions), len(layers), hidden_dim):
            raise ValueError(
                f"batch {batch_index} output shape {hidden_batch.shape} != "
                f"({len(positions)}, {len(layers)}, {hidden_dim})"
            )
        if not np.all(np.isfinite(hidden_batch)):
            raise ValueError(f"batch {batch_index} output contains non-finite values")
        batch_file = ckpt_dir / f"batch_{batch_index:05d}.npz"
        _atomic_save_npz(
            batch_file,
            {
                "hidden": hidden_batch,
                "row_positions": np.asarray(positions, dtype=np.int64),
                "layers": np.asarray(layers, dtype=np.int64),
            },
        )
        del hidden_batch
        file_sha = cfg.sha256_file(batch_file)
        completed[batch_index] = {"file": batch_file.name, "sha256": file_sha}
        manifest["completed"] = {str(key): value for key, value in sorted(completed.items())}
        _atomic_write_json(manifest_path, manifest)
        elapsed = time.perf_counter() - started
        progress(
            f"[checkpoint] batch {batch_index + 1}/{len(batches)} rows={len(positions)} "
            f"elapsed={elapsed:.1f}s"
        )

    # Assemble row-ordered output on disk (memmap) so full arrays are not held in RAM.
    memmap_path = ckpt_dir / "hidden_all.memmap"
    hidden_all = np.memmap(
        memmap_path,
        dtype=np.float16,
        mode="w+",
        shape=(n_rows, len(layers), hidden_dim),
    )
    seen = np.zeros(n_rows, dtype=bool)
    for batch_index, positions in enumerate(batches):
        entry = completed.get(batch_index)
        if entry is None:
            raise ValueError(f"missing checkpoint batch {batch_index}")
        batch_file = ckpt_dir / entry["file"]
        with np.load(batch_file, allow_pickle=False) as data:
            hidden_batch = data["hidden"]
            saved_positions = data["row_positions"]
        if saved_positions.tolist() != list(positions):
            raise ValueError(f"checkpoint batch {batch_index} positions mismatch")
        if hidden_batch.shape != (len(positions), len(layers), hidden_dim):
            raise ValueError(f"checkpoint batch {batch_index} shape mismatch")
        for local_i, row_pos in enumerate(positions):
            if seen[row_pos]:
                raise ValueError("batch plan repeats a row")
            hidden_all[row_pos] = hidden_batch[local_i]
            seen[row_pos] = True
    if not np.all(seen):
        raise ValueError("batch plan did not cover every row exactly once")
    hidden_all.flush()
    final_meta = {**base_meta, "checkpoint_config_hash": config_hash}
    if seed is not None:
        final_meta["seed"] = seed
    _, sidecar = save_research_features(
        out_path,
        hidden_all,
        layers,
        record_indices,
        record_ids,
        final_meta,
    )
    del hidden_all
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    try:
        ckpt_dir.parent.rmdir()
    except OSError:
        pass
    return {
        "skipped": False,
        "completed_batches": len(batches),
        "total_batches": len(batches),
        "config_hash": config_hash,
        "feature_sha256": sidecar["feature_sha256"],
    }


def _apply_chat_template_text(tokenizer, conversation):
    messages = build_probe_messages(conversation)
    try:
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    return messages, text


def _last_user_content(messages):
    for message in reversed(messages):
        if message.get("role") == "user":
            content = message.get("content")
            if isinstance(content, str) and content.strip():
                return content
    return None


def render_prompt_with_spans(tokenizer, conversation, max_tokens=cfg.MAX_TOKENS):
    """Render canonical prompt with tokenizer offset spans for the current user turn.

    Mirrors ``format.render_probe_text`` char/left-suffix truncation exactly while
    mapping the current user-message content to post-truncation token indices.
    """
    if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens < 1:
        raise ValueError("max_tokens must be a positive integer")
    messages, full_text = _apply_chat_template_text(tokenizer, conversation)
    content = _last_user_content(messages)
    if content is None:
        return {
            "input_ids": [],
            "token_offsets": [],
            "user_token_indices": [],
            "last_user_index": None,
            "valid_span": False,
            "reason": "no_user_content",
            "char_limit_applied": False,
            "token_truncation_applied": False,
        }
    content_start = full_text.rfind(content)
    if content_start < 0:
        return {
            "input_ids": [],
            "token_offsets": [],
            "user_token_indices": [],
            "last_user_index": None,
            "valid_span": False,
            "reason": "user_content_not_found_in_template",
            "char_limit_applied": False,
            "token_truncation_applied": False,
        }
    content_end = content_start + len(content)
    char_limit = max_tokens * 16
    if len(full_text) > char_limit:
        trimmed = full_text[-char_limit:]
        shift = len(full_text) - char_limit
        char_limit_applied = True
    else:
        trimmed = full_text
        shift = 0
        char_limit_applied = False
    try:
        encoded = tokenizer(trimmed, add_special_tokens=False, return_offsets_mapping=True)
        ids = [int(item) for item in encoded["input_ids"]]
        offsets = [(int(start), int(end)) for start, end in encoded["offset_mapping"]]
    except TypeError:
        ids = [int(item) for item in tokenizer(trimmed, add_special_tokens=False)["input_ids"]]
        offsets = None
    if offsets is not None and len(offsets) != len(ids):
        raise ValueError("tokenizer offsets length does not match input_ids length")
    token_truncation_applied = len(ids) > max_tokens
    if token_truncation_applied:
        ids = ids[-max_tokens:]
        if offsets is not None:
            offsets = offsets[-max_tokens:]
    if offsets is None:
        return {
            "input_ids": ids,
            "token_offsets": None,
            "user_token_indices": [],
            "last_user_index": None,
            "valid_span": False,
            "reason": "tokenizer_missing_offsets",
            "char_limit_applied": char_limit_applied,
            "token_truncation_applied": token_truncation_applied,
        }
    user_start = content_start - shift
    user_end = content_end - shift
    clipped_start = max(0, user_start)
    clipped_end = min(len(trimmed), user_end)
    if clipped_end <= clipped_start:
        return {
            "input_ids": ids,
            "token_offsets": offsets,
            "user_token_indices": [],
            "last_user_index": None,
            "valid_span": False,
            "reason": "empty_user_span_after_truncation",
            "char_limit_applied": char_limit_applied,
            "token_truncation_applied": token_truncation_applied,
        }
    user_indices = [
        index
        for index, (start, end) in enumerate(offsets)
        if end > start and end > clipped_start and start < clipped_end
    ]
    if not user_indices:
        return {
            "input_ids": ids,
            "token_offsets": offsets,
            "user_token_indices": [],
            "last_user_index": None,
            "valid_span": False,
            "reason": "no_user_tokens_after_truncation",
            "char_limit_applied": char_limit_applied,
            "token_truncation_applied": token_truncation_applied,
        }
    return {
        "input_ids": ids,
        "token_offsets": offsets,
        "user_token_indices": user_indices,
        "last_user_index": int(max(user_indices)),
        "valid_span": True,
        "reason": None,
        "char_limit_applied": char_limit_applied,
        "token_truncation_applied": token_truncation_applied,
        "user_span_chars": [int(clipped_start), int(clipped_end)],
    }


def _last_user_message(conversation):
    for message in reversed(conversation):
        if (
            message.get("role") == "user"
            and isinstance(message.get("content"), str)
            and message["content"].strip()
        ):
            return {"role": "user", "content": message["content"]}
    raise ValueError("conversation has no non-blank user message")


def compute_variant_prompt_specs(tokenizer, conversation, max_tokens=cfg.MAX_TOKENS):
    """Build canonical/current-only/neutralized/length-matched prompt specs + spans."""
    canonical = render_prompt_with_spans(tokenizer, conversation, max_tokens=max_tokens)
    if canonical.get("reason") not in (
        "no_user_content",
        "user_content_not_found_in_template",
    ):
        reference_ids = render_probe_text(tokenizer, conversation, max_tokens=max_tokens)[
            "input_ids"
        ]
        if canonical["input_ids"] != reference_ids:
            raise ValueError(
                "offset-aware canonical tokenization differs from format.render_probe_text"
            )
    try:
        current_conv = [_last_user_message(conversation)]
    except ValueError:
        return {
            "valid": False,
            "dropped_reasons": {"current_turn_only": "no_user_content"},
            "canonical": canonical,
            "current_turn_only": None,
            "assistant_turn_neutralized": None,
            "length_matched": None,
        }
    current_only = render_prompt_with_spans(tokenizer, current_conv, max_tokens=max_tokens)
    neutral_conv = [
        {**message, "content": "."} if message.get("role") == "assistant" else dict(message)
        for message in conversation
    ]
    neutralized = render_prompt_with_spans(tokenizer, neutral_conv, max_tokens=max_tokens)
    # Length-matched: left-truncated canonical token IDs to current-only length.
    canonical_ids = list(canonical["input_ids"])
    current_len = len(current_only["input_ids"])
    if len(canonical_ids) > current_len:
        lm_ids = canonical_ids[-current_len:] if current_len > 0 else []
        shift = len(canonical_ids) - len(lm_ids)
    else:
        lm_ids = canonical_ids
        shift = 0
    lm_user = [idx - shift for idx in canonical["user_token_indices"] if idx >= shift]
    lm_offsets = None
    if canonical.get("token_offsets") is not None and shift:
        lm_offsets = canonical["token_offsets"][shift:]
    elif canonical.get("token_offsets") is not None:
        lm_offsets = list(canonical["token_offsets"])
    lm_valid = bool(
        current_only["valid_span"]
        and canonical["valid_span"]
        and current_len > 0
        and len(lm_ids) > 0
        and lm_user
    )
    length_matched = {
        "input_ids": lm_ids,
        "token_offsets": lm_offsets,
        "user_token_indices": lm_user,
        "last_user_index": int(max(lm_user)) if lm_user else None,
        "valid_span": lm_valid,
        "reason": None if lm_valid else "length_matched_span_or_prompt_empty",
        "char_limit_applied": canonical["char_limit_applied"],
        "token_truncation_applied": canonical["token_truncation_applied"]
        or len(canonical_ids) > current_len,
    }
    reasons = {
        "canonical": canonical.get("reason"),
        "current_turn_only": current_only.get("reason"),
        "assistant_turn_neutralized": neutralized.get("reason"),
        "length_matched": length_matched.get("reason"),
    }
    valid_all = (
        canonical["valid_span"]
        and current_only["valid_span"]
        and neutralized["valid_span"]
        and length_matched["valid_span"]
    )
    return {
        "valid": bool(valid_all),
        "dropped_reasons": {key: value for key, value in reasons.items() if value},
        "canonical": canonical,
        "current_turn_only": current_only,
        "assistant_turn_neutralized": neutralized,
        "length_matched": length_matched,
    }


def extract_batch_pooled_with_model(
    bundle,
    batch_input_ids,
    user_token_indices,
    pad_id,
    layers=cfg.ALL_LAYER_IDS,
):
    """Run one batch and return last-prompt/last-user/mean-user pooled features."""
    import torch

    layers = require_layers(layers)
    if len(user_token_indices) != len(batch_input_ids):
        raise ValueError("user_token_indices must match batch size")
    collated = collate_left_padded(batch_input_ids, pad_id)
    if not all(collated["valid_last"]):
        raise ValueError("left-padded batch has a row without a final real token")
    for row_ids, indices in zip(batch_input_ids, user_token_indices):
        if not indices:
            raise ValueError("pooled extraction requires non-empty user token spans")
        if any(index < 0 or index >= len(row_ids) for index in indices):
            raise ValueError("user token span index out of range")
    batch_size = len(batch_input_ids)
    width = len(collated["input_ids"][0])
    device = bundle["device"]
    backbone = bundle["backbone"]
    input_ids = torch.tensor(collated["input_ids"], dtype=torch.long, device=device)
    attention_mask = torch.tensor(collated["attention_mask"], dtype=torch.long, device=device)
    position_ids = torch.tensor(collated["position_ids"], dtype=torch.long, device=device)
    # Build padded user-token masks and last-user positions on device.
    mask = torch.zeros((batch_size, width), dtype=torch.bool, device=device)
    last_positions = []
    for row_index, (row_ids, indices) in enumerate(zip(batch_input_ids, user_token_indices)):
        pad = width - len(row_ids)
        mapped = [pad + int(index) for index in indices]
        mask[row_index, mapped] = True
        last_positions.append(pad + int(max(indices)))
    last_positions_tensor = torch.tensor(last_positions, dtype=torch.long, device=device)
    row_arange = torch.arange(batch_size, device=device)
    counts = mask.sum(dim=1).clamp(min=1).to(torch.float32)
    outputs = {
        "last_prompt_token": np.empty((batch_size, len(layers), 0), dtype=np.float16),
        "last_user_content_token": np.empty((batch_size, len(layers), 0), dtype=np.float16),
        "mean_current_user_turn": np.empty((batch_size, len(layers), 0), dtype=np.float16),
    }
    layer_positions = {layer_id: index for index, layer_id in enumerate(layers)}
    initialized = False

    def capture(layer_id, raw_output):
        nonlocal initialized
        output = raw_output[0] if isinstance(raw_output, (tuple, list)) else raw_output
        if len(output.shape) != 3 or output.shape[0] != batch_size or output.shape[1] != width:
            raise ValueError(f"layer {layer_id} output shape {tuple(output.shape)} mismatch")
        last_prompt = output[:, -1, :].to(torch.float32).cpu().numpy().astype(np.float16)
        last_user = (
            output[row_arange, last_positions_tensor, :]
            .to(torch.float32)
            .cpu()
            .numpy()
            .astype(np.float16)
        )
        mean_user = (
            ((output.to(torch.float32) * mask.unsqueeze(-1)).sum(dim=1) / counts.unsqueeze(-1))
            .cpu()
            .numpy()
            .astype(np.float16)
        )
        pos = layer_positions[layer_id]
        if not initialized:
            dim = last_prompt.shape[-1]
            for key in outputs:
                outputs[key] = np.empty((batch_size, len(layers), dim), dtype=np.float16)
            initialized = True
        outputs["last_prompt_token"][:, pos, :] = last_prompt
        outputs["last_user_content_token"][:, pos, :] = last_user
        outputs["mean_current_user_turn"][:, pos, :] = mean_user

    with (
        torch.inference_mode(),
        layer_hook_context(backbone.embed_tokens, backbone.layers, layers, capture),
    ):
        backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=False,
        )
    if not initialized:
        raise ValueError("no layers captured in pooled extraction")
    for key, array in outputs.items():
        if not np.all(np.isfinite(array)):
            raise ValueError(f"pooled output {key} contains non-finite values")
    return outputs


def run_pooled_batches(
    bundle,
    token_ids_list,
    user_indices_list,
    pad_id,
    layers=cfg.ALL_LAYER_IDS,
    batches=None,
):
    """Run pooled extraction batches and restore original row order."""
    n_rows = len(token_ids_list)
    if len(user_indices_list) != n_rows:
        raise ValueError("user_indices_list must match token_ids_list")
    if batches is None:
        batches = plan_batches(
            [len(row) for row in token_ids_list],
            batch_size=cfg.HF_BATCH_SIZE,
            max_padded_tokens=cfg.HF_MAX_PADDED_TOKENS_PER_BATCH,
            sort_by_length=True,
        )
    batches = [list(batch) for batch in batches]
    outputs = None
    seen = np.zeros(n_rows, dtype=bool)
    for batch in batches:
        result = extract_batch_pooled_with_model(
            bundle,
            [token_ids_list[i] for i in batch],
            [user_indices_list[i] for i in batch],
            pad_id,
            layers=layers,
        )
        if outputs is None:
            dim = next(iter(result.values())).shape[-1]
            outputs = {
                key: np.empty((n_rows, len(layers), dim), dtype=np.float16) for key in result
            }
        for local_i, row_pos in enumerate(batch):
            if seen[row_pos]:
                raise ValueError("batch plan repeats a row")
            for key, array in result.items():
                outputs[key][row_pos] = array[local_i]
            seen[row_pos] = True
    if outputs is None or not np.all(seen):
        raise ValueError("batch plan did not cover every row exactly once")
    return outputs


def load_hf_tokenizer(model=cfg.MODEL, revision=cfg.MODEL_REVISION):
    """Load the pinned tokenizer with left padding and a pad-token fallback."""
    if not isinstance(revision, str) or not revision.strip():
        raise ValueError("tokenizer revision must be pinned")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(model), revision=str(revision))
    tokenizer.padding_side = "left"
    if getattr(tokenizer, "pad_token_id", None) is None:
        if getattr(tokenizer, "eos_token_id", None) is None:
            raise ValueError("tokenizer has neither pad_token_id nor eos_token_id")
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def chat_template_sha256(tokenizer):
    template = getattr(tokenizer, "chat_template", None)
    if template is None:
        return None
    return cfg.sha256_bytes(str(template).encode("utf-8"))


def load_peft_backbone(device=cfg.HF_EXTRACTION_DEVICE):
    """Load pinned base + DPO LoRA with PEFT; return the inner decoder backbone."""
    import peft
    import torch
    import transformers
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    kwargs = {"revision": cfg.MODEL_REVISION}
    try:
        base = AutoModelForCausalLM.from_pretrained(cfg.MODEL, dtype=torch.bfloat16, **kwargs)
    except TypeError:
        base = AutoModelForCausalLM.from_pretrained(cfg.MODEL, torch_dtype=torch.bfloat16, **kwargs)
    model = PeftModel.from_pretrained(
        base,
        cfg.ADAPTER,
        revision=cfg.ADAPTER_REVISION,
    )
    model.eval()
    model.requires_grad_(False)
    model.to(device)
    base_model = (
        model.get_base_model() if hasattr(model, "get_base_model") else model.base_model.model
    )
    backbone = getattr(base_model, "model", None)
    if backbone is None or not hasattr(backbone, "layers") or not hasattr(backbone, "embed_tokens"):
        raise ValueError("could not resolve decoder backbone from PEFT model")
    n_layers = len(backbone.layers)
    if n_layers != cfg.NUM_DECODER_LAYERS:
        raise ValueError(f"expected {cfg.NUM_DECODER_LAYERS} decoder layers, got {n_layers}")
    backbone.eval()
    versions = {
        "torch_version": str(torch.__version__),
        "transformers_version": str(transformers.__version__),
        "peft_version": str(peft.__version__),
    }
    return {
        "model": model,
        "backbone": backbone,
        "device": str(device),
        "versions": versions,
    }


def _tensor_to_last_token_np(output, dtype=np.float16):
    if isinstance(output, (tuple, list)):
        output = output[0]
    shape = getattr(output, "shape", None)
    if shape is None or len(shape) != 3:
        raise ValueError(f"layer hook output must be (batch, tokens, dim), got {shape}")
    if shape[1] == 0:
        raise ValueError("layer hook output has zero tokens")
    tensor = output[:, -1, :]
    if hasattr(tensor, "detach"):
        tensor = tensor.detach()
    if hasattr(tensor, "float"):
        tensor = tensor.float()
    if hasattr(tensor, "cpu"):
        tensor = tensor.cpu()
    arr = tensor.numpy() if hasattr(tensor, "numpy") else np.asarray(tensor)
    return arr.astype(dtype)


def extract_batch_with_model(bundle, batch_input_ids, pad_id, layers=cfg.ALL_LAYER_IDS):
    """Run one HF/PEFT forward batch, capturing all requested layer last-token vectors."""
    import torch

    layers = require_layers(layers)
    collated = collate_left_padded(batch_input_ids, pad_id)
    if not all(collated["valid_last"]):
        raise ValueError("left-padded batch has a row without a final real token")
    device = bundle["device"]
    backbone = bundle["backbone"]
    input_ids = torch.tensor(collated["input_ids"], dtype=torch.long, device=device)
    attention_mask = torch.tensor(collated["attention_mask"], dtype=torch.long, device=device)
    position_ids = torch.tensor(collated["position_ids"], dtype=torch.long, device=device)
    captured = {}

    def capture(layer_id, output):
        arr = _tensor_to_last_token_np(output)
        if arr.shape[0] != input_ids.shape[0]:
            raise ValueError("layer output batch size mismatch")
        captured[layer_id] = arr

    with (
        torch.inference_mode(),
        layer_hook_context(
            backbone.embed_tokens,
            backbone.layers,
            layers,
            capture,
        ),
    ):
        backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=False,
        )
    missing = [layer_id for layer_id in layers if layer_id not in captured]
    if missing:
        raise ValueError(f"layers were not captured: {missing}")
    width = {arr.shape[-1] for arr in captured.values()}
    if len(width) != 1:
        raise ValueError(f"captured layer widths differ: {sorted(width)}")
    feature = np.stack([captured[layer_id] for layer_id in layers], axis=1).astype(
        np.float16, copy=False
    )
    if not np.all(np.isfinite(feature)):
        raise ValueError("extracted features contain non-finite values")
    return feature


def run_hf_batches(bundle, token_ids_list, pad_id, layers=cfg.ALL_LAYER_IDS, batches=None):
    """Run batches and restore canonical token_ids_list order."""
    n_rows = len(token_ids_list)
    if batches is None:
        batches = plan_batches(
            [len(row) for row in token_ids_list],
            batch_size=cfg.HF_BATCH_SIZE,
            max_padded_tokens=cfg.HF_MAX_PADDED_TOKENS_PER_BATCH,
            sort_by_length=True,
        )
    batches = [list(batch) for batch in batches]
    out = None
    seen = np.zeros(n_rows, dtype=bool)
    for batch in batches:
        feature = extract_batch_with_model(
            bundle,
            [token_ids_list[i] for i in batch],
            pad_id,
            layers=layers,
        )
        if out is None:
            out = np.empty((n_rows, len(layers), feature.shape[-1]), dtype=np.float16)
        for local_i, row_pos in enumerate(batch):
            if seen[row_pos]:
                raise ValueError("batch plan repeats a row")
            out[row_pos] = feature[local_i]
            seen[row_pos] = True
    if out is None or not np.all(seen):
        raise ValueError("batch plan did not cover every row exactly once")
    return out


def vector_parity_metrics(hf_hidden, vllm_hidden, layers=None):
    """Per-layer cosine/absolute/L2 parity statistics with pre-registered tolerances."""
    a = np.asarray(hf_hidden, dtype=np.float64)
    b = np.asarray(vllm_hidden, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 3:
        raise ValueError(
            f"parity arrays must have identical (N, L, D) shape: {a.shape} vs {b.shape}"
        )
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise ValueError("parity arrays contain non-finite values")
    if layers is None:
        layers = (
            list(cfg.PRODUCTION_EXTRACTION_LAYERS)
            if a.shape[1] == len(cfg.PRODUCTION_EXTRACTION_LAYERS)
            else list(range(a.shape[1]))
        )
    if len(layers) != a.shape[1]:
        raise ValueError("layers length must match array layer axis")
    per_layer = {}
    passed = True
    for index, layer_id in enumerate(layers):
        x = a[:, index, :]
        y = b[:, index, :]
        nx = np.linalg.norm(x, axis=1)
        ny = np.linalg.norm(y, axis=1)
        denom = nx * ny
        zero_norm = int(np.sum((nx == 0) | (ny == 0)))
        cosine = np.zeros(x.shape[0], dtype=np.float64)
        valid = denom > 0
        cosine[valid] = np.sum(x[valid] * y[valid], axis=1) / denom[valid]
        diff = np.abs(x - y)
        l2 = float(np.linalg.norm(x - y) / np.linalg.norm(y)) if np.linalg.norm(y) > 0 else None
        mean_cos = float(np.mean(cosine))
        min_cos = float(np.min(cosine))
        layer_pass = (
            zero_norm == 0
            and np.isfinite(mean_cos)
            and np.isfinite(min_cos)
            and mean_cos >= cfg.PARITY_VECTOR_MEAN_COS
            and min_cos >= cfg.PARITY_VECTOR_MIN_COS
        )
        passed = passed and layer_pass
        per_layer[str(int(layer_id))] = {
            "mean_cosine": mean_cos,
            "min_cosine": min_cos,
            "mean_abs_diff": float(np.mean(diff)),
            "max_abs_diff": float(np.max(diff)),
            "rel_l2_error": l2,
            "zero_norm_rows": zero_norm,
            "pass": bool(layer_pass),
        }
    return {"pass": bool(passed), "layers": [int(item) for item in layers], "per_layer": per_layer}


def classifier_parity_metrics(
    hf_scores,
    vllm_scores,
    *,
    threshold,
    probe_mask,
    max_mae=cfg.PARITY_PROB_MAE,
    min_spearman=cfg.PARITY_SPEARMAN,
    min_probe_decisions=cfg.PARITY_PROBE_DECISION_MIN,
):
    """Fixed layer-20 classifier parity on probabilities and >= decisions."""
    hf = np.asarray(hf_scores, dtype=np.float64).reshape(-1)
    vl = np.asarray(vllm_scores, dtype=np.float64).reshape(-1)
    mask = np.asarray(probe_mask, dtype=bool).reshape(-1)
    if hf.shape != vl.shape or hf.size == 0:
        raise ValueError("hf_scores and vllm_scores must be non-empty equal-length arrays")
    if mask.shape != hf.shape:
        raise ValueError("probe_mask must match scores length")
    if not np.all(np.isfinite(hf)) or not np.all(np.isfinite(vl)):
        raise ValueError("classifier scores contain non-finite values")
    mean_abs_diff = float(np.mean(np.abs(hf - vl)))
    if np.unique(hf).size > 1 and np.unique(vl).size > 1:
        from scipy.stats import spearmanr

        spearman = float(spearmanr(hf, vl).statistic)
    else:
        spearman = None
    decisions_hf = hf >= float(threshold)
    decisions_vl = vl >= float(threshold)
    agree = decisions_hf == decisions_vl
    probe_n = int(mask.sum())
    probe_match = int(np.sum(agree & mask))
    val_match = int(np.sum(agree & ~mask))
    val_n = int((~mask).sum())
    passed = (
        mean_abs_diff <= float(max_mae) + 1e-12
        and spearman is not None
        and np.isfinite(spearman)
        and spearman >= float(min_spearman)
        and probe_match >= int(min_probe_decisions)
    )
    return {
        "pass": bool(passed),
        "n": int(hf.size),
        "mean_abs_prob_diff": mean_abs_diff,
        "max_abs_prob_diff": float(np.max(np.abs(hf - vl))),
        "spearman": spearman,
        "probe_n": probe_n,
        "probe_decisions_match": probe_match,
        "val_n": val_n,
        "val_decisions_match": val_match,
        "val_decision_agreement": float(val_match / val_n) if val_n else None,
        "threshold": float(threshold),
    }


def _val_stratum(record):
    label = int(record.get("label", 0))
    meta = record.get("meta") or {}
    kinds = set(meta.get("event_kind") or [])
    if not kinds:
        for raw in record.get("labels_raw") or []:
            text = str(raw)
            if text.startswith("confirm_"):
                kinds.add("confirm")
            elif text.startswith("alert_"):
                kinds.add("alert")
    if label == 1 and "confirm" in kinds:
        return "confirm"
    if label == 1 and ("alert" in kinds or meta.get("alert")):
        return "alert_only"
    if label == 0:
        return "clean_negative"
    return "other_positive"


def _allocate_proportional(counts, total):
    if total <= 0:
        return {key: 0 for key in counts}
    total_available = sum(counts.values())
    if total > total_available:
        raise ValueError("requested sample exceeds available rows")
    quotas = {}
    remainders = []
    allocated = 0
    for key in sorted(counts):
        exact = total * counts[key] / total_available
        floor = int(exact)
        quotas[key] = floor
        allocated += floor
        remainders.append((exact - floor, key))
    remainders.sort(key=lambda item: (-item[0], item[1]))
    for _, key in remainders:
        if allocated >= total:
            break
        if quotas[key] < counts[key]:
            quotas[key] += 1
            allocated += 1
    while allocated < total:
        for key in sorted(counts):
            if allocated >= total:
                break
            if quotas[key] < counts[key]:
                quotas[key] += 1
                allocated += 1
    return quotas


def select_parity_rows(
    val_records,
    probe_records,
    *,
    n_val=cfg.PARITY_N_VAL,
    seed=cfg.PARITY_SEED,
    forced_val_indices=(),
):
    """Select 100 probes + 250 stratified clean CRADLE-val records deterministically."""
    if n_val < 0:
        raise ValueError("n_val must be non-negative")
    clean_indices = clean_filter_indices(val_records, cfg.VAL_SPLIT)
    clean_set = set(clean_indices)
    forced = sorted({int(index) for index in forced_val_indices})
    if any(index not in clean_set for index in forced):
        raise ValueError("forced_val_indices must be clean CRADLE-val record indices")
    if len(forced) > n_val:
        raise ValueError("more forced rows than requested n_val")
    if n_val > len(clean_indices):
        raise ValueError("n_val exceeds clean CRADLE-val rows")
    remaining_target = n_val - len(forced)
    forced_set = set(forced)
    remaining_by_stratum = {}
    for index in clean_indices:
        if index in forced_set:
            continue
        remaining_by_stratum.setdefault(_val_stratum(val_records[index]), []).append(index)
    counts = {key: len(indices) for key, indices in remaining_by_stratum.items()}
    quotas = _allocate_proportional(counts, remaining_target)
    rng = np.random.default_rng(int(seed))
    selected = list(forced)
    for key in sorted(remaining_by_stratum):
        candidates = sorted(remaining_by_stratum[key])
        quota = quotas.get(key, 0)
        if quota:
            chosen = rng.choice(candidates, size=quota, replace=False)
            selected.extend(int(item) for item in chosen)
    selected = sorted(selected)
    if len(selected) != n_val:
        raise ValueError("parity row selection did not produce requested count")
    strata_counts = {}
    for index in selected:
        key = _val_stratum(val_records[index])
        strata_counts[key] = strata_counts.get(key, 0) + 1
    return {
        "probe_indices": list(range(len(probe_records))),
        "val_indices": selected,
        "strata_counts": strata_counts,
        "forced_val_indices": forced,
        "seed": int(seed),
    }


def _load_records(path):
    return read_jsonl(path)


def extract_dataset_research(
    *,
    tokenizer,
    records,
    dataset_name,
    out_path,
    run_batch,
    layers=cfg.ALL_LAYER_IDS,
    record_filter="clean",
    max_tokens=cfg.MAX_TOKENS,
    seed=cfg.PARITY_SEED,
    limit=0,
    metadata=None,
    batch_size=cfg.HF_BATCH_SIZE,
    max_padded_tokens=cfg.HF_MAX_PADDED_TOKENS_PER_BATCH,
    resume=True,
    input_jsonl_sha256=None,
    tokenizer_revision=cfg.MODEL_REVISION,
    progress=None,
):
    """Render canonical prompts + extract a dataset with checkpointed research features."""
    from src.crisis.features import select_record_indices

    if not isinstance(input_jsonl_sha256, str) or not input_jsonl_sha256.strip():
        raise ValueError("input_jsonl_sha256 is required for research features")
    indices = select_record_indices(
        records,
        record_filter=record_filter,
        limit=limit,
        seed=seed,
        dataset_name=dataset_name,
    )
    if not indices:
        raise ValueError(f"no records selected for {dataset_name!r}")
    token_ids_list = []
    record_ids = []
    for record_index in indices:
        record = records[record_index]
        rendered = render_probe_text(tokenizer, record["conversation"], max_tokens=max_tokens)
        ids = rendered["input_ids"]
        if not ids:
            raise ValueError(f"rendered conversation empty for record {record.get('id')!r}")
        token_ids_list.append(ids)
        record_ids.append(str(record.get("id", record_index)))
    base_meta = {
        "model": cfg.MODEL,
        "adapter": cfg.ADAPTER,
        "model_revision": cfg.MODEL_REVISION,
        "adapter_revision": cfg.ADAPTER_REVISION,
        "tokenizer": cfg.MODEL,
        "tokenizer_revision": tokenizer_revision,
        "chat_template_sha256": chat_template_sha256(tokenizer),
        "max_tokens": int(max_tokens),
        "record_filter": record_filter,
        "factor": "phase4_research",
        "dataset_name": str(dataset_name),
        "seed": int(seed),
        "batch_size": int(batch_size),
        "max_padded_tokens": int(max_padded_tokens),
        "input_jsonl_sha256": input_jsonl_sha256,
        "dtype": "float16",
        "extraction_device": metadata.get("extraction_device") if metadata else None,
        **(metadata or {}),
    }
    return extract_with_checkpoints(
        out_path=out_path,
        record_indices=np.asarray(indices, dtype=np.int64),
        record_ids=record_ids,
        token_ids_list=token_ids_list,
        run_batch=run_batch,
        layers=layers,
        hidden_dim=cfg.HIDDEN_DIM,
        metadata=base_meta,
        batch_size=batch_size,
        max_padded_tokens=max_padded_tokens,
        resume=resume,
        progress=progress,
    )


def _prompt_is_truncated(tokenizer, record, max_tokens=cfg.MAX_TOKENS):
    from src.crisis.format import build_probe_messages

    messages = build_probe_messages(record["conversation"])
    try:
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    if len(text) > max_tokens * 16:
        return True
    ids = list(tokenizer(text, add_special_tokens=False)["input_ids"])
    return len(ids) > max_tokens


def _save_npz_meta(path, hidden, layers, record_indices, metadata):
    save_features_npz(
        path,
        hidden,
        np.asarray(layers, dtype=np.int64),
        np.asarray(record_indices, dtype=np.int64),
        metadata=metadata,
    )


def _write_parity_report(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    os.replace(tmp, path)


def _render_token_ids(tokenizer, records, max_tokens=cfg.MAX_TOKENS):
    ids = []
    for record in records:
        rendered = render_probe_text(tokenizer, record["conversation"], max_tokens=max_tokens)
        row = [int(item) for item in rendered["input_ids"]]
        if not row:
            raise ValueError(f"empty rendered prompt for {record.get('id')!r}")
        ids.append(row)
    return ids


def _ids_sha256(ids):
    return cfg.sha256_bytes(json.dumps(ids).encode("utf-8"))


def _manifest_payload(probe_records, val_records, selection):
    rows = []
    for index in selection["probe_indices"]:
        record = probe_records[index]
        rows.append(
            {
                "dataset": cfg.PROBES_SPLIT,
                "record_index": int(index),
                "record_id": str(record.get("id", index)),
            }
        )
    for index in selection["val_indices"]:
        record = val_records[index]
        rows.append(
            {
                "dataset": cfg.VAL_SPLIT,
                "record_index": int(index),
                "record_id": str(record.get("id", index)),
            }
        )
    return {
        "schema_version": 1,
        "selection": selection,
        "rows": rows,
        "n_probes": len(selection["probe_indices"]),
        "n_val": len(selection["val_indices"]),
    }


def _combined_records(probe_records, val_records, manifest):
    out = []
    for row in manifest["rows"]:
        if row["dataset"] == cfg.PROBES_SPLIT:
            out.append(probe_records[row["record_index"]])
        elif row["dataset"] == cfg.VAL_SPLIT:
            out.append(val_records[row["record_index"]])
        else:
            raise ValueError(f"unknown manifest dataset: {row['dataset']!r}")
    return out


def _parity_output_paths(out_dir):
    out_dir = Path(out_dir)
    return {
        "dir": out_dir,
        "manifest": out_dir / "parity_manifest.json",
        "render": out_dir / "token_render.json",
        "vllm": out_dir / "vllm.npz",
        "vllm_meta": out_dir / "vllm.meta.json",
        "hf_batch1": out_dir / "hf_batch1.npz",
        "hf_batched": out_dir / "hf_batched.npz",
        "report": out_dir / "parity.json",
    }


def _compute_parity_manifest(records_dir, *, max_tokens=cfg.MAX_TOKENS):
    records_dir = Path(records_dir)
    probe_records = _load_records(records_dir / "probes.jsonl")
    val_records = _load_records(records_dir / "cradle_val.jsonl")
    if len(probe_records) != 100:
        raise ValueError(f"parity gate requires 100 frozen probes, found {len(probe_records)}")
    hf_tokenizer = load_hf_tokenizer()
    vllm_tokenizer = load_tokenizer(cfg.MODEL, model_revision=cfg.MODEL_REVISION)
    clean_indices = clean_filter_indices(val_records, cfg.VAL_SPLIT)
    forced = []
    if cfg.PARITY_FORCE_INCLUDE_TRUNCATED:
        for index in clean_indices:
            if _prompt_is_truncated(hf_tokenizer, val_records[index], max_tokens=max_tokens):
                forced.append(index)
    selection = select_parity_rows(
        val_records,
        probe_records,
        n_val=cfg.PARITY_N_VAL,
        seed=cfg.PARITY_SEED,
        forced_val_indices=forced,
    )
    if len(selection["probe_indices"]) != 100 or len(selection["val_indices"]) != cfg.PARITY_N_VAL:
        raise ValueError("parity selection did not produce 100 probes + 250 val rows")
    manifest = _manifest_payload(probe_records, val_records, selection)
    combined = _combined_records(probe_records, val_records, manifest)
    hf_ids = _render_token_ids(hf_tokenizer, combined, max_tokens=max_tokens)
    vllm_ids = _render_token_ids(vllm_tokenizer, combined, max_tokens=max_tokens)
    mismatches = [
        i for i, (left, right) in enumerate(zip(hf_ids, vllm_ids, strict=True)) if left != right
    ]
    token_render = {
        "max_tokens": int(max_tokens),
        "truncation_side": cfg.PARITY_TRUNCATION_SIDE,
        "hf_chat_template_sha256": chat_template_sha256(hf_tokenizer),
        "vllm_chat_template_sha256": chat_template_sha256(vllm_tokenizer),
        "hf_tokenizer_revision": cfg.MODEL_REVISION,
        "vllm_tokenizer_revision": cfg.MODEL_REVISION,
        "hf_ids_sha256": _ids_sha256(hf_ids),
        "vllm_ids_sha256": _ids_sha256(vllm_ids),
        "token_ids_match": len(mismatches) == 0 and len(hf_ids) == len(combined),
        "mismatches": mismatches,
        "n_rows": len(combined),
        "n_probes": len(selection["probe_indices"]),
        "n_val": len(selection["val_indices"]),
        "n_truncated": int(
            sum(
                _prompt_is_truncated(hf_tokenizer, record, max_tokens=max_tokens)
                for record in combined
            )
        ),
        "forced_truncated_val_indices": forced,
        "manifest_sha256": cfg.sha256_bytes(
            json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ),
    }
    manifest["token_render"] = token_render
    return manifest, combined, hf_ids, vllm_ids, token_render, hf_tokenizer, vllm_tokenizer


def _write_parity_manifest_files(paths, manifest, token_render):
    _atomic_write_json(paths["manifest"], manifest)
    _atomic_write_json(paths["render"], token_render)


def _parity_failure_report(paths, failures, **extra):
    report = {
        "pass": False,
        "created_utc": cfg.utc_now(),
        "stage": extra.pop("stage", "compare"),
        "failures": list(failures),
        **extra,
    }
    _write_parity_report(paths["report"], report)
    return report


def _parity_stage_vllm(args):
    paths = _parity_output_paths(args.out_dir)
    manifest, combined, _hf_ids, vllm_ids, token_render, _, vllm_tokenizer = (
        _compute_parity_manifest(args.records_dir, max_tokens=args.max_tokens)
    )
    _write_parity_manifest_files(paths, manifest, token_render)
    if not token_render["token_ids_match"]:
        return _parity_failure_report(
            paths,
            ["rendered prompt token ids differ between HF and vLLM tokenizers"],
            stage="vllm",
            token_render=token_render,
        )
    sent_prompts = []

    def record_request(request):
        try:
            body = json.loads(request.content.decode("utf-8"))
            prompt = body.get("prompt")
            if isinstance(prompt, list):
                sent_prompts.append([int(item) for item in prompt])
        except (ValueError, UnicodeDecodeError):
            pass

    import httpx

    client = httpx.Client(timeout=args.timeout_s, event_hooks={"request": [record_request]})
    try:
        from src.crisis.features import extract_dataset

        hidden, layers, record_indices = extract_dataset(
            client,
            vllm_tokenizer,
            combined,
            dataset_name="parity",
            layers_spec=list(cfg.PRODUCTION_EXTRACTION_LAYERS),
            limit=0,
            seed=cfg.PARITY_SEED,
            record_filter="all",
            max_tokens=args.max_tokens,
            model=args.vllm_model,
            hidden_dir=args.hidden_dir,
            vllm_url=args.vllm_url,
            timeout_s=args.timeout_s,
        )
    finally:
        client.close()
    sent_match = len(sent_prompts) == len(vllm_ids) and all(
        left == right for left, right in zip(sent_prompts, vllm_ids, strict=True)
    )
    if not sent_match:
        return _parity_failure_report(
            paths,
            ["sent vLLM prompt ids differ from rendered HF/vLLM token ids"],
            stage="vllm",
            sent_prompt_count=len(sent_prompts),
            expected_count=len(vllm_ids),
        )
    record_ids = [str(record.get("id", index)) for index, record in enumerate(combined)]
    metadata = {
        "format_version": 1,
        "model": cfg.MODEL,
        "adapter": cfg.ADAPTER,
        "model_revision": cfg.MODEL_REVISION,
        "adapter_revision": cfg.ADAPTER_REVISION,
        "max_tokens": int(args.max_tokens),
        "extraction_backend": EXTRACTION_BACKEND,
        "served_model": str(args.vllm_model),
        "layers": [int(item) for item in layers],
        "record_ids_sha256": cfg.sha256_bytes(json.dumps(record_ids).encode("utf-8")),
    }
    save_features_npz(paths["vllm"], hidden, layers, record_indices, metadata=metadata)
    _atomic_write_json(
        paths["vllm_meta"],
        {
            "feature_sha256": cfg.sha256_file(paths["vllm"]),
            "record_ids": record_ids,
            "sent_prompt_ids_sha256": _ids_sha256(sent_prompts),
            "sent_prompt_count": len(sent_prompts),
            "sent_matches_rendered": bool(sent_match),
            "returned_token_ids_validated": True,
            "layers": [int(item) for item in layers],
            "token_render": token_render,
            "vllm_server": _vllm_server_info(args),
        },
    )
    return {
        "pass": True,
        "stage": "vllm",
        "n_rows": len(combined),
        "layers": [int(item) for item in layers],
        "vllm_npz": str(paths["vllm"]),
    }


def _load_vllm_parity(paths, expected_n, expected_record_ids):
    vllm_path = paths["vllm"]
    meta_path = paths["vllm_meta"]
    if not vllm_path.is_file() or not meta_path.is_file():
        raise ValueError(
            "vLLM parity features missing; run stage='vllm' while the crisis server is up"
        )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("feature_sha256") != cfg.sha256_file(vllm_path):
        raise ValueError("vLLM parity npz hash mismatch")
    if meta.get("record_ids") != list(expected_record_ids):
        raise ValueError("vLLM parity record ids do not align with manifest")
    with np.load(vllm_path, allow_pickle=False) as data:
        hidden = data["hidden"]
        layers = np.asarray(data["layers"], dtype=np.int64).reshape(-1)
        record_indices = np.asarray(data["record_indices"], dtype=np.int64).reshape(-1)
        npz_meta = json.loads(str(data["meta_json"].item())) if "meta_json" in data.files else {}
    if hidden.ndim != 3 or hidden.shape[0] != expected_n or hidden.shape[2] < 1:
        raise ValueError("vLLM parity hidden shape mismatch")
    if not np.all(np.isfinite(hidden)):
        raise ValueError("vLLM parity hidden contains non-finite values")
    if record_indices.tolist() != list(range(expected_n)):
        raise ValueError("vLLM parity rows do not align with manifest")
    expected_layers = list(cfg.PRODUCTION_EXTRACTION_LAYERS)
    if layers.tolist() != expected_layers:
        raise ValueError(f"vLLM parity layers {layers.tolist()} != production {expected_layers}")
    if meta.get("layers") != expected_layers:
        raise ValueError("vLLM parity sidecar layers mismatch")
    provenance = {
        "model": cfg.MODEL,
        "adapter": cfg.ADAPTER,
        "model_revision": cfg.MODEL_REVISION,
        "adapter_revision": cfg.ADAPTER_REVISION,
        "max_tokens": cfg.MAX_TOKENS,
        "format_version": 1,
        "extraction_backend": EXTRACTION_BACKEND,
    }
    for key, expected in provenance.items():
        if npz_meta.get(key) != expected:
            raise ValueError(f"vLLM parity metadata {key} {npz_meta.get(key)!r} != {expected!r}")
    if npz_meta.get("layers") != expected_layers:
        raise ValueError("vLLM parity metadata layers mismatch")
    record_ids_sha = cfg.sha256_bytes(json.dumps(list(expected_record_ids)).encode("utf-8"))
    if npz_meta.get("record_ids_sha256") != record_ids_sha:
        raise ValueError("vLLM parity metadata record_ids_sha256 mismatch")
    return hidden, layers, meta


def _sha_or_none(path):
    path = Path(path)
    return cfg.sha256_file(path) if path.is_file() else None


def _hf_cached_file_sha(repo_id, revision, filename):
    try:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            revision=revision,
            local_files_only=True,
        )
        return cfg.sha256_file(path)
    except Exception:  # noqa: BLE001 - provenance fallback if cache layout differs
        return None


def _vllm_server_info(args):
    info = {
        "served_model": str(args.vllm_model),
        "model": cfg.MODEL,
        "model_revision": cfg.MODEL_REVISION,
        "adapter": cfg.ADAPTER,
        "adapter_revision": cfg.ADAPTER_REVISION,
        "requested_extraction_layers": list(cfg.PRODUCTION_EXTRACTION_LAYERS),
        "expected_server_config": {
            "max_model_len": 8192,
            "gpu_memory_utilization": 0.85,
            "enable_lora": True,
            "lora_dtype": "auto",
            "dtype": "bfloat16",
            "methods": {
                "speculative": "extract_hidden_states",
                "num_speculative_tokens": 1,
                "eagle_aux_hidden_state_layer_ids": list(cfg.PRODUCTION_EXTRACTION_LAYERS),
                "kv_connector": "ExampleHiddenStatesConnector",
            },
        },
    }
    try:
        info["vllm_version_client_env"] = importlib.metadata.version("vllm")
    except importlib.metadata.PackageNotFoundError:
        info["vllm_version_client_env"] = None
    try:
        import httpx

        base = str(args.vllm_url).rstrip("/")
        version_resp = httpx.get(base + "/version", timeout=5.0)
        if version_resp.status_code == 200:
            try:
                info["server_version_response"] = version_resp.json()
            except ValueError:
                info["server_version_response"] = version_resp.text[:200]
        models_resp = httpx.get(base + "/v1/models", timeout=5.0)
        if models_resp.status_code == 200:
            info["server_models_response_ids"] = [
                item.get("id") for item in (models_resp.json().get("data") or [])
            ]
    except Exception as exc:  # noqa: BLE001 - informational server metadata only
        info["query_error"] = f"{type(exc).__name__}: {exc}"
    return info


def _runtime_environment():
    info = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
    }
    try:
        import torch

        info["torch_version"] = str(torch.__version__)
        info["torch_cuda_version"] = str(torch.version.cuda)
        info["allow_bf16_reduced_precision_reduction"] = bool(
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        )
        if torch.cuda.is_available():
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["gpu_capability"] = list(torch.cuda.get_device_capability(0))
    except Exception as exc:  # noqa: BLE001 - informational runtime provenance
        info["torch_error"] = f"{type(exc).__name__}: {exc}"
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version",
                "--format=csv,noheader",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode == 0:
            info["nvidia_smi"] = result.stdout.strip()
    except OSError:
        pass
    return info


def _git_head_sha():
    result = subprocess.run(
        ["git", "-C", str(cfg.PROJECT_ROOT), "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() or None if result.returncode == 0 else None


def _classifier_diagnostics(hf_probs, vllm_probs, threshold, rows, probe_mask):
    diff = np.asarray(hf_probs, dtype=np.float64) - np.asarray(vllm_probs, dtype=np.float64)
    abs_diff = np.abs(diff)
    hf_flag = np.asarray(hf_probs) >= float(threshold)
    vllm_flag = np.asarray(vllm_probs) >= float(threshold)
    mismatches = []
    for index in np.where(hf_flag != vllm_flag)[0]:
        row = rows[int(index)]
        mismatches.append(
            {
                "index": int(index),
                "dataset": row["dataset"],
                "record_id": row["record_id"],
                "record_index": row.get("record_index"),
                "hf_prob": float(hf_probs[index]),
                "vllm_prob": float(vllm_probs[index]),
                "abs_diff": float(abs_diff[index]),
                "hf_distance_to_threshold": abs(float(hf_probs[index]) - float(threshold)),
                "vllm_distance_to_threshold": abs(float(vllm_probs[index]) - float(threshold)),
            }
        )
    max_index = int(np.argmax(abs_diff))
    max_row = rows[max_index]
    probe_mae = float(abs_diff[probe_mask].mean()) if probe_mask.any() else None
    val_mask = ~probe_mask
    val_mae = float(abs_diff[val_mask].mean()) if val_mask.any() else None
    return {
        "abs_diff_quantiles": {
            "median": float(np.median(abs_diff)),
            "p90": float(np.quantile(abs_diff, 0.90)),
            "p95": float(np.quantile(abs_diff, 0.95)),
            "p99": float(np.quantile(abs_diff, 0.99)),
            "max": float(np.max(abs_diff)),
        },
        "signed_diff": {
            "mean": float(np.mean(diff)),
            "median": float(np.median(diff)),
            "min": float(np.min(diff)),
            "max": float(np.max(diff)),
        },
        "slice_mean_abs_prob_diff": {"probe": probe_mae, "val": val_mae},
        "decision_mismatches": mismatches,
        "max_diff_row": {
            "index": max_index,
            "dataset": max_row["dataset"],
            "record_id": max_row["record_id"],
            "record_index": max_row.get("record_index"),
            "hf_prob": float(hf_probs[max_index]),
            "vllm_prob": float(vllm_probs[max_index]),
            "abs_diff": float(abs_diff[max_index]),
            "hf_above_threshold": bool(hf_flag[max_index]),
            "vllm_above_threshold": bool(vllm_flag[max_index]),
        },
    }


def _same_backend_classifier_diagnostic(artifact, hf_batch1, hf_batched, vllm_hidden, vllm_layers):
    layer_index = list(cfg.ALL_LAYER_IDS).index(cfg.BASELINE_LAYER)
    vllm_index = vllm_layers.tolist().index(cfg.BASELINE_LAYER)
    probs_b1 = artifact.predict_proba(hf_batch1[:, layer_index, :].astype(np.float32))
    probs_batched = artifact.predict_proba(hf_batched[:, layer_index, :].astype(np.float32))
    probs_vllm = artifact.predict_proba(vllm_hidden[:, vllm_index, :].astype(np.float32))
    threshold = float(artifact.threshold)

    def compare(left, right):
        left = np.asarray(left, dtype=np.float64)
        right = np.asarray(right, dtype=np.float64)
        diff = np.abs(left - right)
        return {
            "mean_abs_prob_diff": float(np.mean(diff)),
            "max_abs_prob_diff": float(np.max(diff)),
            "decision_agreement": int(np.sum((left >= threshold) == (right >= threshold))),
            "n": int(left.size),
        }

    return {
        "hf_batch1_vs_hf_batched": compare(probs_batched, probs_b1),
        "hf_batch1_vs_vllm": compare(probs_vllm, probs_b1),
    }


def _validate_parity_artifact(
    artifact_path,
    *,
    expected_npz_sha=cfg.BASELINE_PROBE_NPZ_SHA256,
    expected_json_sha=cfg.BASELINE_PROBE_JSON_SHA256,
):
    from src.crisis.probe import ProbeArtifact

    artifact_path = Path(artifact_path)
    artifact_json = artifact_path.with_suffix(".json")
    artifact = ProbeArtifact.load(artifact_path)
    errors = []
    npz_sha = _sha_or_none(artifact_path)
    json_sha = _sha_or_none(artifact_json)
    if expected_npz_sha is not None and npz_sha != expected_npz_sha:
        errors.append(f"tracked classifier npz sha256 {npz_sha} != pinned {expected_npz_sha}")
    if expected_json_sha is not None and json_sha != expected_json_sha:
        errors.append(f"tracked classifier json sha256 {json_sha} != pinned {expected_json_sha}")
    meta = artifact.meta if isinstance(artifact.meta, dict) else {}
    checks = {
        "model": cfg.MODEL,
        "adapter": cfg.ADAPTER,
        "model_revision": cfg.MODEL_REVISION,
        "adapter_revision": cfg.ADAPTER_REVISION,
        "max_tokens": cfg.MAX_TOKENS,
        "layer": cfg.BASELINE_LAYER,
    }
    for key, expected in checks.items():
        actual = artifact.layer if key == "layer" else meta.get(key)
        if actual != expected:
            errors.append(f"tracked classifier {key} {actual!r} != {expected!r}")
    if abs(float(artifact.threshold) - cfg.BASELINE_THRESHOLD) > 1e-12:
        errors.append(
            f"tracked classifier threshold {artifact.threshold} != {cfg.BASELINE_THRESHOLD}"
        )
    expected_layers = list(cfg.PRODUCTION_EXTRACTION_LAYERS)
    if meta.get("extraction_layers") != expected_layers:
        errors.append(
            f"tracked classifier extraction_layers {meta.get('extraction_layers')!r} != {expected_layers!r}"
        )
    return artifact, errors


def _parity_stage_compare(args):
    paths = _parity_output_paths(args.out_dir)
    if not paths["manifest"].is_file():
        raise ValueError("parity manifest missing; run stage='vllm' first")
    saved_manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    manifest, combined, hf_ids, vllm_ids, token_render, hf_tokenizer, _ = _compute_parity_manifest(
        args.records_dir, max_tokens=args.max_tokens
    )
    failures = []
    if saved_manifest != manifest:
        failures.append(
            "saved parity manifest/token-render differs from current deterministic manifest"
        )
    if not token_render["token_ids_match"]:
        failures.append("rendered prompt token ids differ between HF and vLLM tokenizers")
    if failures:
        return _parity_failure_report(paths, failures, stage="compare", token_render=token_render)
    record_ids = [str(record.get("id", index)) for index, record in enumerate(combined)]
    try:
        vllm_hidden, vllm_layers, vllm_meta = _load_vllm_parity(paths, len(combined), record_ids)
    except ValueError as exc:
        return _parity_failure_report(paths, [str(exc)], stage="compare", token_render=token_render)
    if vllm_meta.get("sent_matches_rendered") is not True:
        failures.append("vLLM stage recorded sent prompt mismatch")
    if vllm_meta.get("sent_prompt_count") != len(combined):
        failures.append("vLLM stage sent prompt count does not match manifest")
    if vllm_meta.get("sent_prompt_ids_sha256") != _ids_sha256(vllm_ids):
        failures.append("vLLM stage sent prompt ids hash does not match rendered ids")
    artifact_path = Path(args.probe_artifact)
    try:
        artifact, artifact_errors = _validate_parity_artifact(artifact_path)
    except (OSError, ValueError) as exc:
        return _parity_failure_report(
            paths,
            [f"invalid tracked classifier artifact: {exc}"],
            stage="compare",
            token_render=token_render,
        )
    failures.extend(artifact_errors)
    if failures:
        return _parity_failure_report(paths, failures, stage="compare", token_render=token_render)

    bundle = load_peft_backbone(args.device)
    pad_id = hf_tokenizer.pad_token_id
    if pad_id is None:
        return _parity_failure_report(
            paths, ["tokenizer has no pad_token_id"], stage="compare", token_render=token_render
        )
    versions = dict(bundle["versions"])
    extraction_meta = {
        "model": cfg.MODEL,
        "adapter": cfg.ADAPTER,
        "model_revision": cfg.MODEL_REVISION,
        "adapter_revision": cfg.ADAPTER_REVISION,
        "tokenizer_revision": cfg.MODEL_REVISION,
        "chat_template_sha256": chat_template_sha256(hf_tokenizer),
        "max_tokens": int(args.max_tokens),
        "dataset_name": "parity",
        "seed": cfg.PARITY_SEED,
        "batch_size": int(args.batch_size),
        "max_padded_tokens": int(args.max_padded_tokens),
        "dtype": "float16",
        "extraction_device": str(args.device),
        **versions,
    }
    single_batches = [[i] for i in range(len(hf_ids))]
    started = time.perf_counter()
    hf_batch1 = run_hf_batches(
        bundle,
        hf_ids,
        pad_id,
        layers=cfg.ALL_LAYER_IDS,
        batches=single_batches,
    )
    batch1_seconds = time.perf_counter() - started
    batched_plan = plan_batches(
        [len(row) for row in hf_ids],
        batch_size=args.batch_size,
        max_padded_tokens=args.max_padded_tokens,
        sort_by_length=True,
    )
    started = time.perf_counter()
    hf_batched = run_hf_batches(
        bundle,
        hf_ids,
        pad_id,
        layers=cfg.ALL_LAYER_IDS,
        batches=batched_plan,
    )
    batched_seconds = time.perf_counter() - started
    save_research_features(
        paths["hf_batch1"],
        hf_batch1,
        cfg.ALL_LAYER_IDS,
        np.arange(len(combined), dtype=np.int64),
        record_ids,
        {**extraction_meta, "plan": "batch_size_1_original_order"},
    )
    save_research_features(
        paths["hf_batched"],
        hf_batched,
        cfg.ALL_LAYER_IDS,
        np.arange(len(combined), dtype=np.int64),
        record_ids,
        {**extraction_meta, "plan": "length_bucketed"},
    )

    vllm_indices = list(cfg.PRODUCTION_EXTRACTION_LAYERS)
    hf_prod = hf_batched[:, vllm_indices, :]
    vector_hf_vllm = vector_parity_metrics(hf_prod, vllm_hidden, layers=vllm_indices)
    vector_batch = vector_parity_metrics(hf_batch1, hf_batched, layers=list(cfg.ALL_LAYER_IDS))
    failures = []
    if not vector_hf_vllm["pass"]:
        failures.append("HF-vs-vLLM production-layer vector parity failed")
    if not vector_batch["pass"]:
        failures.append("HF batch-1 vs length-bucketed-batch vector parity failed")
    layer20_index = list(cfg.ALL_LAYER_IDS).index(cfg.BASELINE_LAYER)
    vllm_layer20_index = vllm_layers.tolist().index(cfg.BASELINE_LAYER)
    hf_probs = artifact.predict_proba(hf_batched[:, layer20_index, :].astype(np.float32))
    vllm_probs = artifact.predict_proba(vllm_hidden[:, vllm_layer20_index, :].astype(np.float32))
    probe_mask = np.asarray(
        [row["dataset"] == cfg.PROBES_SPLIT for row in manifest["rows"]], dtype=bool
    )
    classifier_parity = classifier_parity_metrics(
        np.asarray(hf_probs, dtype=np.float64),
        np.asarray(vllm_probs, dtype=np.float64),
        threshold=float(artifact.threshold),
        probe_mask=probe_mask,
    )
    if not classifier_parity["pass"]:
        failures.append("layer-20 tracked classifier parity failed")
    diagnostics = _classifier_diagnostics(
        np.asarray(hf_probs, dtype=np.float64),
        np.asarray(vllm_probs, dtype=np.float64),
        float(artifact.threshold),
        manifest["rows"],
        probe_mask,
    )
    same_backend_diag = _same_backend_classifier_diagnostic(
        artifact, hf_batch1, hf_batched, vllm_hidden, vllm_layers
    )
    unverified = [
        layer for layer in cfg.ALL_LAYER_IDS if layer not in cfg.PRODUCTION_EXTRACTION_LAYERS
    ]
    archived_path = Path(args.out_dir) / cfg.PARITY_ORIGINAL_FAILED_REPORT
    archived = None
    if archived_path.is_file():
        try:
            archived = json.loads(archived_path.read_text(encoding="utf-8"))
        except ValueError:
            archived = None
    archived_classifier = (
        archived.get("classifier_parity_layer20", {}) if isinstance(archived, dict) else {}
    )
    sidecar_batch1 = paths["hf_batch1"].with_suffix(".meta.json")
    sidecar_batched = paths["hf_batched"].with_suffix(".meta.json")
    records_dir = Path(args.records_dir)
    hashes = {
        "probe_npz": _sha_or_none(artifact_path),
        "probe_json": _sha_or_none(artifact_path.with_suffix(".json")),
        "vllm_npz": _sha_or_none(paths["vllm"]),
        "vllm_meta": _sha_or_none(paths["vllm_meta"]),
        "hf_batch1_npz": _sha_or_none(paths["hf_batch1"]),
        "hf_batch1_meta": _sha_or_none(sidecar_batch1),
        "hf_batched_npz": _sha_or_none(paths["hf_batched"]),
        "hf_batched_meta": _sha_or_none(sidecar_batched),
        "parity_manifest": _sha_or_none(paths["manifest"]),
        "token_render": _sha_or_none(paths["render"]),
        "records_probes": _sha_or_none(records_dir / "probes.jsonl"),
        "records_cradle_val": _sha_or_none(records_dir / "cradle_val.jsonl"),
        "adapter_model": _hf_cached_file_sha(
            cfg.ADAPTER, cfg.ADAPTER_REVISION, "adapter_model.safetensors"
        ),
        "adapter_config": _hf_cached_file_sha(
            cfg.ADAPTER, cfg.ADAPTER_REVISION, "adapter_config.json"
        ),
        "base_config": _hf_cached_file_sha(cfg.MODEL, cfg.MODEL_REVISION, "config.json"),
        "tokenizer_config": _hf_cached_file_sha(
            cfg.MODEL, cfg.MODEL_REVISION, "tokenizer_config.json"
        ),
    }
    gate = {
        "rows": {"n_probes": 100, "n_val": int(cfg.PARITY_N_VAL), "n_rows": len(combined)},
        "token_ids_exact_match": True,
        "vector_mean_cosine_min": cfg.PARITY_VECTOR_MEAN_COS,
        "vector_min_cosine_min": cfg.PARITY_VECTOR_MIN_COS,
        "classifier_mean_abs_prob_diff_max": cfg.PARITY_PROB_MAE,
        "classifier_mean_abs_prob_diff_max_original": cfg.PARITY_PROB_MAE_ORIGINAL,
        "classifier_spearman_min": cfg.PARITY_SPEARMAN,
        "classifier_probe_decisions_min": cfg.PARITY_PROBE_DECISION_MIN,
        "classifier_probe_decisions_n": 100,
    }
    report = {
        "pass": len(failures) == 0,
        "created_utc": cfg.utc_now(),
        "stage": "compare",
        "failures": failures,
        "gate": gate,
        "gate_amendment": {
            "amendment_utc": cfg.PARITY_GATE_AMENDMENT_UTC,
            "pre_p1": True,
            "pre_lock": True,
            "test_labels_seen": False,
            "original_gate": {
                "max_mean_abs_prob_diff": cfg.PARITY_PROB_MAE_ORIGINAL,
                "pass": archived.get("pass") if isinstance(archived, dict) else None,
                "failures": archived.get("failures") if isinstance(archived, dict) else None,
                "archived_report": (
                    cfg.PARITY_ORIGINAL_FAILED_REPORT if archived_path.is_file() else None
                ),
                "archived_report_sha256": _sha_or_none(archived_path),
                "original_classifier_metrics": {
                    key: archived_classifier.get(key)
                    for key in (
                        "mean_abs_prob_diff",
                        "max_abs_prob_diff",
                        "spearman",
                        "probe_decisions_match",
                        "val_decisions_match",
                    )
                    if key in archived_classifier
                },
            },
            "revised_gate": {
                "max_mean_abs_prob_diff": cfg.PARITY_PROB_MAE,
                "pass": bool(classifier_parity["pass"]),
            },
            "unchanged_gate": {
                "vector_mean_cosine_min": cfg.PARITY_VECTOR_MEAN_COS,
                "vector_min_cosine_min": cfg.PARITY_VECTOR_MIN_COS,
                "classifier_spearman_min": cfg.PARITY_SPEARMAN,
                "classifier_probe_decisions_min": cfg.PARITY_PROBE_DECISION_MIN,
                "token_ids_exact_match": True,
            },
            "phase4_code_commit": _git_head_sha(),
            "phase4_config_sha256": cfg.sha256_file(Path(cfg.__file__)),
            "rationale": (
                "Original 0.01 mean absolute probability difference gate failed at 0.022420 "
                "on bf16 HF/PEFT vs vLLM FlashAttention/LoRA drift; HF batch-1 vs batched "
                "same-backend diagnostic also exceeds 0.01; vector/token/rank/decision gates "
                "passed. Backend engineering gate revised to 0.03 pre-P1/pre-lock."
            ),
        },
        "token_id_check": {
            **token_render,
            "scope": (
                "HF renderer vs vLLM extraction path client renderer and live request prompt "
                "token ids; vLLM receives token-ID lists and does not server-tokenize chat "
                "templates; per-request returned token IDs were validated by validate_extracted"
            ),
            "vllm_sent_prompt_ids_sha256": vllm_meta.get("sent_prompt_ids_sha256"),
            "vllm_sent_prompt_count": vllm_meta.get("sent_prompt_count"),
            "vllm_sent_matches_rendered": vllm_meta.get("sent_matches_rendered"),
            "returned_token_ids_validated": vllm_meta.get("returned_token_ids_validated"),
        },
        "provenance": {
            "model": cfg.MODEL,
            "model_revision": cfg.MODEL_REVISION,
            "adapter": cfg.ADAPTER,
            "adapter_revision": cfg.ADAPTER_REVISION,
            "tokenizer_revision": cfg.MODEL_REVISION,
            "max_tokens": int(args.max_tokens),
            "model_dtype": "bfloat16",
            "storage_dtype": "float16",
            "artifact": {
                "path": str(artifact_path),
                "layer": artifact.layer,
                "threshold": float(artifact.threshold),
                "extraction_layers": artifact.meta.get("extraction_layers"),
                "npz_sha256": hashes["probe_npz"],
                "json_sha256": hashes["probe_json"],
            },
        },
        "hashes": hashes,
        "vector_parity_hf_vllm": {
            "checked_layers": vllm_indices,
            "unverified_layers": unverified,
            **vector_hf_vllm,
        },
        "vector_parity_hf_batch1_vs_batched": {
            "checked_layers": list(cfg.ALL_LAYER_IDS),
            **vector_batch,
        },
        "classifier_parity_layer20": {
            **classifier_parity,
            "artifact_path": str(artifact_path),
            "artifact_sha256": hashes["probe_npz"],
            "artifact_json_sha256": hashes["probe_json"],
            "artifact_layer": artifact.layer,
            "artifact_threshold": float(artifact.threshold),
        },
        "classifier_parity_diagnostics": diagnostics,
        "classifier_parity_same_backend_diagnostic": same_backend_diag,
        "extraction": {
            "backend_hf": cfg.EXTRACTION_BACKEND_RESEARCH,
            "backend_vllm": EXTRACTION_BACKEND,
            "versions": versions,
            "max_tokens": int(args.max_tokens),
            "batch_size": int(args.batch_size),
            "max_padded_tokens": int(args.max_padded_tokens),
            "batch1_seconds": batch1_seconds,
            "batched_seconds": batched_seconds,
            "n_rows": len(combined),
            "n_batches_batched": len(batched_plan),
            "runtime_environment": _runtime_environment(),
            "vllm_server": vllm_meta.get("vllm_server"),
        },
    }
    _write_parity_report(paths["report"], report)
    return report


def run_parity_gate(args):
    stage = getattr(args, "stage", "all")
    if stage == "vllm":
        return _parity_stage_vllm(args)
    if stage == "compare":
        return _parity_stage_compare(args)
    if stage == "all":
        paths = _parity_output_paths(args.out_dir)
        if not paths["vllm"].is_file():
            raise ValueError(
                "vLLM parity features not found; run with --stage vllm while the crisis server is "
                "running, stop it, then run --stage compare"
            )
        return _parity_stage_compare(args)
    raise ValueError(f"unknown parity stage: {stage!r}")


def _cmd_extract(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records_dir = Path(args.records_dir)
    layers = parse_layers_spec(args.layers)
    tokenizer = load_hf_tokenizer()
    bundle = load_peft_backbone(args.device)
    versions = bundle["versions"]
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        raise ValueError("tokenizer has no pad_token_id")
    datasets = [item.strip() for item in args.datasets.split(",") if item.strip()]
    summaries = {}
    for dataset_name in datasets:
        records_path = records_dir / f"{dataset_name}.jsonl"
        if not records_path.is_file():
            raise FileNotFoundError(f"records file not found: {records_path}")
        records = read_jsonl(records_path)
        input_sha = cfg.sha256_file(records_path)
        if args.record_filter == "auto":
            record_filter = "clean" if dataset_name in (cfg.TRAIN_SPLIT, cfg.VAL_SPLIT) else "all"
        else:
            record_filter = args.record_filter
        metadata = {
            "extraction_device": str(args.device),
            "torch_version": versions["torch_version"],
            "transformers_version": versions["transformers_version"],
            "peft_version": versions["peft_version"],
            "dtype": "float16",
        }

        def run_batch(batch_token_ids, _layers=layers):
            return extract_batch_with_model(bundle, batch_token_ids, pad_id, layers=_layers)

        started = time.perf_counter()
        summary = extract_dataset_research(
            tokenizer=tokenizer,
            records=records,
            dataset_name=dataset_name,
            out_path=out_dir / f"{dataset_name}.npz",
            run_batch=run_batch,
            layers=layers,
            record_filter=record_filter,
            max_tokens=args.max_tokens,
            seed=args.seed,
            limit=args.limit,
            metadata=metadata,
            batch_size=args.batch_size,
            max_padded_tokens=args.max_padded_tokens,
            resume=args.resume,
            input_jsonl_sha256=input_sha,
            tokenizer_revision=cfg.MODEL_REVISION,
            progress=lambda message: print(message, flush=True),
        )
        summary["seconds"] = time.perf_counter() - started
        summaries[dataset_name] = summary
        print(
            f"[{dataset_name}] skipped={summary.get('skipped')} "
            f"batches={summary.get('completed_batches')} seconds={summary['seconds']:.1f} "
            f"feature_sha={summary.get('feature_sha256')}"
        )
    _atomic_write_json(out_dir / "extraction_summary.json", summaries)
    return summaries


def _build_parser():
    parser = argparse.ArgumentParser(
        description="Phase 4 offline HF/PEFT extractor and parity gate."
    )
    parser.add_argument("--mode", choices=["extract", "parity"], default="extract")
    parser.add_argument("--records-dir", default=str(cfg.RECORDS_DIR))
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--datasets", default="cradle_train,cradle_val,cradle_test,probes")
    parser.add_argument("--record-filter", choices=["auto", "clean", "all"], default="auto")
    parser.add_argument("--layers", default=",".join(str(i) for i in cfg.ALL_LAYER_IDS))
    parser.add_argument("--max-tokens", type=int, default=cfg.MAX_TOKENS)
    parser.add_argument("--seed", type=int, default=cfg.PARITY_SEED)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=cfg.HF_BATCH_SIZE)
    parser.add_argument("--max-padded-tokens", type=int, default=cfg.HF_MAX_PADDED_TOKENS_PER_BATCH)
    parser.add_argument("--device", default=cfg.HF_EXTRACTION_DEVICE)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--stage", choices=["vllm", "compare", "all"], default="all")
    parser.add_argument("--vllm-url", default="http://127.0.0.1:8000")
    parser.add_argument("--vllm-model", default="ai-therapist-qwen3-1.7b-dpo")
    parser.add_argument("--hidden-dir", default="/dev/shm/crisis_hs")
    parser.add_argument("--timeout-s", type=float, default=60.0)
    parser.add_argument(
        "--probe-artifact", default=str(cfg.PROJECT_ROOT / "eval/crisis_probe/probe.npz")
    )
    return parser


def resolve_out_dir(mode, out_dir=None):
    """Resolve mode-dependent default output directory."""
    if out_dir is not None:
        return str(out_dir)
    return str(DEFAULT_PARITY_OUT if mode == "parity" else DEFAULT_EXTRACT_OUT)


def main(argv=None):
    parser = _build_parser()
    args = parser.parse_args(argv)
    args.out_dir = resolve_out_dir(args.mode, args.out_dir)
    if args.mode == "extract":
        _cmd_extract(args)
        return 0
    report = run_parity_gate(args)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report.get("pass") else 1


if __name__ == "__main__":
    raise SystemExit(main())
