"""F029-2 hidden-state feature extraction for the crisis probe.

Heavy ML imports (torch/transformers/peft) stay inside load_model/main so the
pure helpers and tests run on CPU without the serving stack.
"""

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np

DEFAULT_DATASETS = (
    "cradle_train",
    "cradle_val",
    "cradle_test",
    "icon_train",
    "icon_val",
    "icon_test",
    "probes",
)
DEFAULT_MODEL = "Qwen/Qwen3-1.7B"
DEFAULT_ADAPTER = "arnabwithab/ai-therapist-qwen3-1.7b-dpo-lora"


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
    """Return None for 'all', else the ordered unique list of layer indices."""
    if spec is None:
        return None
    text = str(spec).strip()
    if text.lower() == "all":
        return None
    parts = [part.strip() for part in text.split(",") if part.strip()]
    if not parts:
        raise ValueError("layers must be 'all' or a comma-separated list of indices")
    layers = []
    for part in parts:
        try:
            index = int(part)
        except ValueError as exc:
            raise ValueError(f"invalid layer index: {part!r}") from exc
        if index < 0:
            raise ValueError(f"layer index must be non-negative: {index}")
        if index not in layers:
            layers.append(index)
    return layers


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
    dialogues). ICON and probe datasets keep all records.
    """
    if not records:
        return []
    name = str(dataset_name) if dataset_name is not None else ""
    if name.startswith("cradle"):
        is_cradle = True
    elif name.startswith(("icon", "probe")):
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


def collate_padded(id_lists, pad_id):
    """Left-pad variable-length token id lists into a rectangular batch.

    Returns (input_ids, attention_mask, valid_last_mask) as plain lists so the
    helper is testable without torch. With left padding the final column is
    the final real token for every non-empty row.
    """
    if not id_lists:
        return [], [], []
    rows = [[int(token_id) for token_id in row] for row in id_lists]
    if any(not row for row in rows):
        raise ValueError("each input id list must be non-empty")
    width = max(len(row) for row in rows)
    input_ids = []
    attention_mask = []
    valid_last_mask = []
    for row in rows:
        pad = width - len(row)
        ids = [int(pad_id)] * pad + row
        mask = [0] * pad + [1] * len(row)
        input_ids.append(ids)
        attention_mask.append(mask)
        valid_last_mask.append(bool(mask[-1]))
    return input_ids, attention_mask, valid_last_mask


def forward_last_token_logits(model, **kwargs):
    """Forward requesting only the last-token logits across transformers spellings.

    Qwen3ForCausalLM otherwise materializes full-sequence lm_head logits, which
    OOMs even though extraction only needs final hidden states.
    """
    for kwarg in ("logits_to_keep", "num_logits_to_keep"):
        try:
            return model(**{kwarg: 1}, **kwargs)
        except TypeError:
            continue
    return model(**kwargs)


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


def load_model_and_tokenizer(
    model_name, adapter_name, device, model_revision="", adapter_revision=""
):
    """Load the frozen base model + LoRA adapter and a left-padding tokenizer."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_kwargs = {"revision": model_revision} if model_revision else {}
    adapter_kwargs = {"revision": adapter_revision} if adapter_revision else {}
    tokenizer = AutoTokenizer.from_pretrained(model_name, **model_kwargs)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("tokenizer has neither pad_token_id nor eos_token_id")
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.bfloat16, **model_kwargs
    )
    if adapter_name:
        model = PeftModel.from_pretrained(base, adapter_name, **adapter_kwargs)
    else:
        model = base
    model.eval()
    model.to(device)
    return model, tokenizer


def _resolve_layers(layers_spec, n_hidden_states):
    if layers_spec is None:
        return list(range(n_hidden_states))
    for layer in layers_spec:
        if layer < 0 or layer >= n_hidden_states:
            raise ValueError(
                f"layer {layer} out of range: model returned {n_hidden_states} hidden states"
            )
    return list(layers_spec)


def extract_dataset(
    model,
    tokenizer,
    records,
    *,
    dataset_name,
    layers_spec,
    limit,
    seed,
    batch_size,
    max_tokens,
    device,
    record_filter="all",
):
    """Run frozen forwards and return (hidden float16, layers, record_indices).

    batch_size=1 is required for serving-identical numerics: left padding and
    batched bf16 kernel reductions shift hidden states enough to flip
    near-threshold probe scores.
    """
    import torch

    from src.crisis.format import render_probe_text

    indices = select_record_indices(
        records,
        record_filter=record_filter,
        limit=limit,
        seed=seed,
        dataset_name=dataset_name,
    )
    if not indices:
        raise ValueError(f"no records selected for dataset {dataset_name!r}")
    print(
        f"[{dataset_name}] filter={record_filter} selected={len(indices)} "
        f"of {len(records)} records"
    )
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id

    hidden = None
    actual_layers = None
    offset = 0
    n_batches = (len(indices) + batch_size - 1) // batch_size
    dataset_start = time.perf_counter()
    for batch_index, batch_indices in enumerate(iter_batches(indices, batch_size), start=1):
        batch_start = time.perf_counter()
        batch_id_lists = []
        for record_index in batch_indices:
            record = records[record_index]
            rendered = render_probe_text(tokenizer, record["conversation"], max_tokens=max_tokens)
            input_ids = rendered["input_ids"]
            if not input_ids:
                raise ValueError(
                    f"rendered conversation is empty for {dataset_name} "
                    f"record {record.get('id')!r}"
                )
            batch_id_lists.append(input_ids)
        input_ids, attention_mask, valid_last = collate_padded(batch_id_lists, pad_id)
        if not all(valid_last):
            raise ValueError("padded batch has a row without a final real token")
        ids_tensor = torch.tensor(input_ids, dtype=torch.long, device=device)
        mask_tensor = torch.tensor(attention_mask, dtype=torch.long, device=device)
        position_ids = mask_tensor.cumsum(dim=-1) - 1
        with torch.no_grad():
            result = forward_last_token_logits(
                model,
                input_ids=ids_tensor,
                attention_mask=mask_tensor,
                position_ids=position_ids,
                output_hidden_states=True,
                use_cache=False,
            )
        hidden_states = result.hidden_states
        if actual_layers is None:
            actual_layers = _resolve_layers(layers_spec, len(hidden_states))
        layer_features = [
            hidden_states[layer][:, -1, :].detach().float().cpu().numpy().astype(np.float16)
            for layer in actual_layers
        ]
        # (L, B, D) -> (B, L, D)
        batch_features = np.stack(layer_features, axis=1).astype(np.float16, copy=False)
        if hidden is None:
            hidden = np.empty(
                (len(indices), len(actual_layers), batch_features.shape[2]),
                dtype=np.float16,
            )
        n_rows = len(batch_id_lists)
        hidden[offset : offset + n_rows] = batch_features
        offset += n_rows
        elapsed = time.perf_counter() - batch_start
        n_tokens = sum(len(row) for row in batch_id_lists)
        throughput = n_rows / elapsed if elapsed > 0 else float("inf")
        token_rate = n_tokens / elapsed if elapsed > 0 else float("inf")
        print(
            f"[{dataset_name}] batch {batch_index}/{n_batches} rows={n_rows} "
            f"tokens={n_tokens} {elapsed:.2f}s ({throughput:.2f} rows/s, "
            f"{token_rate:.0f} tok/s)"
        )

    elapsed_total = time.perf_counter() - dataset_start
    rate = hidden.shape[0] / elapsed_total if elapsed_total > 0 else float("inf")
    print(
        f"[{dataset_name}] done n={hidden.shape[0]} layers={len(actual_layers)} "
        f"({actual_layers[0]}..{actual_layers[-1]}) in {elapsed_total:.2f}s "
        f"({rate:.2f} rows/s)"
    )
    return (
        hidden,
        np.asarray(actual_layers, dtype=np.int64),
        np.asarray(indices, dtype=np.int64),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description="Extract crisis probe hidden states.")
    parser.add_argument("--datasets", default=",".join(DEFAULT_DATASETS))
    parser.add_argument("--records-dir", default="data/crisis/processed")
    parser.add_argument("--out-dir", default="data/crisis/features")
    parser.add_argument("--layers", default="all")
    parser.add_argument("--record-filter", default="all", choices=["all", "clean"])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    # Default batch size 1 matches the live HF/PEFT sidecar scorer bit-for-bit;
    # batched left-padded forwards alter bf16 reduction order and hidden states.
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="forward batch size (default 1 for serving-identical numerics)",
    )
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--adapter", default=DEFAULT_ADAPTER)
    parser.add_argument("--model-revision", default="")
    parser.add_argument("--adapter-revision", default="")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)

    datasets = [name.strip() for name in args.datasets.split(",") if name.strip()]
    if not datasets:
        raise ValueError("at least one dataset name is required")
    if args.batch_size < 1:
        raise ValueError("batch-size must be positive")
    if args.limit < 0:
        raise ValueError("limit must be non-negative")
    if args.max_tokens < 1:
        raise ValueError("max-tokens must be positive")
    layers_spec = parse_layers_spec(args.layers)

    records_dir = Path(args.records_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer = load_model_and_tokenizer(
        args.model,
        args.adapter,
        args.device,
        model_revision=args.model_revision,
        adapter_revision=args.adapter_revision,
    )
    feature_meta = {
        "model": str(args.model),
        "adapter": str(args.adapter),
        "model_revision": str(args.model_revision or ""),
        "adapter_revision": str(args.adapter_revision or ""),
        "max_tokens": int(args.max_tokens),
        "format_version": 1,
    }

    for dataset_name in datasets:
        records_path = records_dir / f"{dataset_name}.jsonl"
        if not records_path.is_file():
            raise FileNotFoundError(f"records file not found: {records_path}")
        records = read_jsonl(records_path)
        hidden, layers, record_indices = extract_dataset(
            model,
            tokenizer,
            records,
            dataset_name=dataset_name,
            layers_spec=layers_spec,
            limit=args.limit,
            seed=args.seed,
            batch_size=args.batch_size,
            max_tokens=args.max_tokens,
            device=args.device,
            record_filter=args.record_filter,
        )
        out_path = out_dir / f"{dataset_name}.npz"
        save_features_npz(out_path, hidden, layers, record_indices, metadata=feature_meta)
        print(f"[{dataset_name}] wrote {out_path}")


if __name__ == "__main__":
    main()
