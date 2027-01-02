"""Phase 5 Track B2 upstream activation patching of the fixed HF layer-20 readout (plan §5).

Pure geometry/span helpers are CPU-testable without torch. Torch is imported lazily inside the
forward helpers. Results are exploratory linear-readout mediation, never a clinical mechanism.
"""

from __future__ import annotations

import numpy as np

from src.crisis import phase5_config as p5
from src.crisis import phase5_heads as heads
from src.crisis import phase5_metrics as metrics
from src.crisis.format import build_probe_messages

USER_HDR = "<|im_start|>user\n"
NEAR, FAR = 16, 32
_ACTIVE_HANDLES = []


class PatchGeometryError(ValueError):
    """Pair ineligible for patching; `.reason` names the skip reason."""

    def __init__(self, reason, detail=""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


def active_handle_count():
    return len(_ACTIVE_HANDLES)


def _hf20_sha(io):
    """Pinned layer-20 byte SHA on real io; fixtures (dry runs/tests) use synthetic params."""
    return p5.HF20_PARAMS_SHA256 if io.is_real else None


# ---------------------------------------------------------------------------
# Template geometry


def _template_text(tokenizer, conv):
    messages = build_probe_messages(conv)
    try:
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return text, messages


def _ids(tokenizer, text):
    return [int(x) for x in tokenizer(text, add_special_tokens=False)["input_ids"]]


def boundary_indices(tokenizer, conv, max_tokens=p5.MAX_TOKENS):
    """Exact char-offset landmarks (never rfind(content)) -> token boundaries b1, u0, u1."""
    text, messages = _template_text(tokenizer, conv)
    if len(text) > max_tokens * 16:
        raise PatchGeometryError("char_limit")
    ids = _ids(tokenizer, text)
    if len(ids) > max_tokens:
        raise PatchGeometryError("token_truncation")
    m_hdr = text.rfind(USER_HDR)
    n_users = sum(1 for m in messages if m["role"] == "user")
    if m_hdr < 0 or text[m_hdr:].count(USER_HDR) != 1 or text.count(USER_HDR) != n_users:
        raise PatchGeometryError("user_header_mismatch")
    c_start = m_hdr + len(USER_HDR)
    cur = conv[-1]["content"]
    last_user = [m for m in messages if m["role"] == "user"][-1]["content"]
    if not str(cur).strip() or cur != last_user:
        raise PatchGeometryError("current_message_mismatch")
    c_end = c_start + len(cur)
    if text[c_start:c_end] != cur:
        raise PatchGeometryError("content_offset_mismatch")
    b1 = len(_ids(tokenizer, text[:m_hdr]))
    u0 = len(_ids(tokenizer, text[:c_start]))
    u1 = len(_ids(tokenizer, text[:c_end]))
    if ids[b1:] != _ids(tokenizer, text[m_hdr:]) or not (0 < b1 <= u0 < u1 < len(ids)):
        raise PatchGeometryError("boundary_tokenization_mismatch")
    return {"ids": ids, "b1": b1, "u0": u0, "u1": u1, "L": len(ids)}


def pair_geometry(tokenizer, target_conv, source_conv):
    """Landmark-aligned pair eligibility. Returns dict with ok/reason and boundaries."""
    try:
        t = boundary_indices(tokenizer, target_conv)
        s = boundary_indices(tokenizer, source_conv)
    except PatchGeometryError as exc:
        return {"ok": False, "reason": exc.reason}
    if t["b1"] < FAR or s["b1"] < FAR:
        return {"ok": False, "reason": "short_prior"}
    if s["b1"] > t["b1"]:
        return {"ok": False, "reason": "source_longer_prior"}
    if (
        s["ids"][s["b1"] :] != t["ids"][t["b1"] :]
        or s["u0"] - s["b1"] != t["u0"] - t["b1"]
        or s["u1"] - s["b1"] != t["u1"] - t["b1"]
    ):
        return {"ok": False, "reason": "suffix_mismatch"}
    if not t["u1"] < t["L"] - 1:
        return {"ok": False, "reason": "empty_suffix"}
    return {"ok": True, "reason": None, "target": t, "source": s, "shift": t["b1"] - s["b1"]}


def build_patch_spans(b1_t, u0_t, u1_t, L_t, b1_s, u0_s, u1_s, L_s):
    spans = {
        "prior_near16": (
            [b1_t - d for d in range(NEAR, 0, -1)],
            [b1_s - d for d in range(NEAR, 0, -1)],
        ),
        "prior_far16": (
            [b1_t - d for d in range(FAR, NEAR, -1)],
            [b1_s - d for d in range(FAR, NEAR, -1)],
        ),
        "current_user_content": (list(range(u0_t, u1_t)), list(range(u0_s, u1_s))),
        "suffix_template_excl_readout": (list(range(u1_t, L_t - 1)), list(range(u1_s, L_s - 1))),
    }
    for name, (P_t, P_s) in spans.items():
        if len(P_t) != len(P_s) or not P_t:
            raise PatchGeometryError("span_length", name)
        if min(P_t) < 0 or min(P_s) < 0 or max(P_t) >= L_t - 1 or max(P_s) >= L_s - 1:
            raise PatchGeometryError("span_bounds", name)
    if not position_alignment_ok(spans, b1_t, b1_s):
        raise PatchGeometryError("position_alignment")
    return spans


def source_position_ids(L_s, b1_t, b1_s):
    return [i + (b1_t - b1_s) for i in range(L_s)]


def position_alignment_ok(spans, b1_t, b1_s):
    """Shifted source positions equal target positions at every paired span index."""
    shift = b1_t - b1_s
    if shift < 0:
        return False
    return all(
        ps + shift == pt for P_t, P_s in spans.values() for pt, ps in zip(P_t, P_s, strict=True)
    )


# ---------------------------------------------------------------------------
# Hooks and forwards (torch lazily)


def _extract(output):
    return output[0] if isinstance(output, (tuple, list)) else output


def patch_hook_output(output, P_t, src_span):
    """Return a copy of `output` with rows P_t (batch 0) replaced by src_span[0, j]."""
    raw = _extract(output)
    if len(raw.shape) != 3 or raw.shape[0] != 1:
        raise ValueError("patch target must be (1, T, D)")
    if hasattr(raw, "clone"):
        import torch

        out = raw.clone()
        src = torch.as_tensor(src_span).to(device=out.device, dtype=out.dtype)
    else:
        out = np.array(raw, copy=True)
        src = np.asarray(src_span, dtype=out.dtype)
    if src.shape[1] != len(P_t):
        raise ValueError("source span length differs from P_t")
    for j, pt in enumerate(P_t):
        out[0, pt, :] = src[0, j, :]
    if isinstance(output, tuple):
        return (out,) + tuple(output[1:])
    if isinstance(output, list):
        return [out] + list(output[1:])
    return out


def make_patch_hook(P_t, src_span):
    def hook(_module, _args, output):
        return patch_hook_output(output, P_t, src_span)

    return hook


def _register(module, hook):
    handle = module.register_forward_hook(hook)
    _ACTIVE_HANDLES.append(handle)
    return handle


def _remove(handles):
    for handle in handles:
        handle.remove()
        if handle in _ACTIVE_HANDLES:
            _ACTIVE_HANDLES.remove(handle)


def _forward(backbone, input_ids, position_ids):
    import torch

    ids = torch.as_tensor([input_ids], dtype=torch.long, device=_device(backbone))
    pos = torch.as_tensor([position_ids], dtype=torch.long, device=_device(backbone))
    with torch.inference_mode():
        backbone(
            input_ids=ids, attention_mask=torch.ones_like(ids), position_ids=pos, use_cache=False
        )


def _device(backbone):
    return next(backbone.parameters()).device


def _readout_logit(row, params):
    return float(heads.linear_from_params(np.asarray(row).reshape(1, -1), params)[0])


def clean_forward(backbone, input_ids, position_ids, params, patch_layers=p5.L_PATCH):
    """Clean forward capturing full L_PATCH outputs (CPU float32) and the layer-20 readout logit."""
    from src.crisis.phase4_extract import _tensor_to_last_token_np

    store = {}
    handles = []

    def capture(layer_id):
        def hook(_m, _a, output):
            if layer_id == p5.READOUT_LAYER:
                store[layer_id] = _tensor_to_last_token_np(output)
            else:
                store[layer_id] = _extract(output).detach().float().cpu().clone()

        return hook

    try:
        for layer_id in list(patch_layers) + [p5.READOUT_LAYER]:
            handles.append(_register(backbone.layers[layer_id - 1], capture(layer_id)))
        _forward(backbone, input_ids, position_ids)
    finally:
        _remove(handles)
    logit = _readout_logit(store.pop(p5.READOUT_LAYER), params)
    return logit, store


def run_patched_readout(backbone, input_ids, position_ids, l_patch, P_t, src_span, params):
    from src.crisis.phase4_extract import _tensor_to_last_token_np

    if not 0 < int(l_patch) < p5.READOUT_LAYER:
        raise ValueError("patch layer must be strictly upstream of the readout layer")
    captured = {}
    handles = []

    def readout(_m, _a, output):
        captured["row"] = _tensor_to_last_token_np(output)

    try:
        handles.append(_register(backbone.layers[int(l_patch) - 1], make_patch_hook(P_t, src_span)))
        handles.append(_register(backbone.layers[p5.READOUT_LAYER - 1], readout))
        _forward(backbone, input_ids, position_ids)
    finally:
        _remove(handles)
    return _readout_logit(captured["row"], params)


# ---------------------------------------------------------------------------
# Summaries


def summarize_patch_cell(rec, delta_real_near, delta_placebo, cell_idx, reps=p5.BOOTSTRAP_REPS):
    """rec: (n, 4 spans, 5 layers); delta_*: (n, 5). Descriptive per-cell summaries."""
    rec = np.asarray(rec, dtype=np.float64)
    n = rec.shape[0]
    if n < 2:
        return {"status": "insufficient_cell_pairs", "n": n}
    idx = np.random.default_rng(600 + cell_idx).integers(0, n, size=(reps, n))
    matrix = {}
    for si, span in enumerate(p5.PATCH_SPANS):
        for li, layer in enumerate(p5.L_PATCH):
            v = rec[:, si, li]
            med_b = np.median(v[idx], axis=1)
            q25, q75 = np.quantile(v, [0.25, 0.75])
            matrix[f"{span}@{layer}"] = {
                "median": float(np.median(v)),
                "iqr": float(q75 - q25),
                "trimmed_mean_10": metrics.trimmed_mean_10(v),
                "mean": float(np.mean(v)),
                "frac_below_0": float(np.mean(v < 0)),
                "frac_above_1": float(np.mean(v > 1)),
                "median_ci95": metrics.percentile_ci(med_b),
                "median_se": float(np.std(med_b, ddof=1)),
                "reps_used": reps,
            }
    spans = {}
    for si, span in enumerate(p5.PATCH_SPANS):
        spans[span] = metrics.summarize_values(rec[:, si, :].mean(axis=1), idx)
    placebo = None
    if delta_placebo is not None:
        contrast = np.asarray(delta_real_near).mean(axis=1) - np.asarray(delta_placebo).mean(axis=1)
        placebo = {
            "contrast": metrics.summarize_values(contrast, idx),
            "per_layer_real": {
                str(layer): metrics.summarize_values(np.asarray(delta_real_near)[:, li], idx)
                for li, layer in enumerate(p5.L_PATCH)
            },
            "per_layer_placebo": {
                str(layer): metrics.summarize_values(np.asarray(delta_placebo)[:, li], idx)
                for li, layer in enumerate(p5.L_PATCH)
            },
        }
    return {"status": "ok", "n": n, "matrix": matrix, "span_r_bar": spans, "placebo": placebo}


# ---------------------------------------------------------------------------
# Stage


def _candidate_pairs(manifest, sample):
    convs = {pid: v["conversation"] for pid, v in manifest["prompts"].items()}
    pid_of = {(rid, cond): pid for rid, cond, pid in manifest["assignments"]}
    src_cond = {"clean": "H2_clean_donor", "past": "H4_past_donor"}
    cells = []
    for cell_idx, (stratum, kind) in enumerate(p5.PATCH_CELLS):
        pairs = []
        for t in sample["targets"]:
            if t["stratum"] != stratum:
                continue
            tgt = pid_of.get((t["record_id"], "H0_original"))
            src = pid_of.get((t["record_id"], src_cond[kind]))
            if tgt is None or src is None:
                continue
            pairs.append(
                {
                    "pair_id": f"{cell_idx}:{t['record_id']}",
                    "record_id": t["record_id"],
                    "target": convs[tgt],
                    "source": convs[src],
                }
            )
        cells.append(sorted(pairs, key=lambda p: p["pair_id"]))
    return cells


def _span_caches(store, spans, which):
    return {
        span: np.stack(
            [store[layer][0, idx_list, :].numpy() for layer in p5.L_PATCH], axis=0
        ).astype(np.float32)
        for span, idx_list in ((s, spans[s][0 if which == "t" else 1]) for s in p5.PATCH_SPANS)
    }


def run_patching(io, lock, *, bundle=None, hf_tokenizer=None, resume=True, max_pairs=None):
    from src.crisis import phase4_extract

    manifest = io.read_json(io.inputs_dir / p5.CONTEXT_MANIFEST_NAME, "context")
    sample = io.read_json(io.context_dir / p5.TRACK_B_FILES["sample_manifest"], "context")
    params = heads.load_curve_params_hf20(io, "context", expected_sha=_hf20_sha(io))
    params_sha = heads.params_float32_byte_sha(params)
    if hf_tokenizer is None:
        hf_tokenizer = phase4_extract.load_hf_tokenizer()
    if bundle is None:
        bundle = phase4_extract.load_peft_backbone(device="cuda")
    backbone = bundle["backbone"]
    cap = p5.PATCH_PAIRS_PER_CELL if max_pairs is None else int(max_pairs)

    # Step A + B: geometry filter, clean logits, gap filter, deterministic selection.
    logits_path = io.context_dir / "patch_clean_logits.json"
    clean_logits = (
        io.read_json(logits_path, "context") if (resume and logits_path.is_file()) else {}
    )
    selection, counts = [], []
    for cell_idx, pairs in enumerate(_candidate_pairs(manifest, sample)):
        eligible, skip = [], {}
        for pair in pairs:
            geom = pair_geometry(hf_tokenizer, pair["target"], pair["source"])
            if not geom["ok"]:
                skip[geom["reason"]] = skip.get(geom["reason"], 0) + 1
                continue
            t, s = geom["target"], geom["source"]
            key = pair["pair_id"]
            if key not in clean_logits:
                l_t, _ = clean_forward(backbone, t["ids"], list(range(t["L"])), params, ())
                l_s, _ = clean_forward(
                    backbone, s["ids"], source_position_ids(s["L"], t["b1"], s["b1"]), params, ()
                )
                clean_logits[key] = [l_t, l_s]
            l_t, l_s = clean_logits[key]
            if abs(l_s - l_t) >= p5.PATCH_GAP_MIN:
                eligible.append({**pair, "geom": geom, "l_t": l_t, "l_s": l_s})
        io.write_json(logits_path, clean_logits)
        k = min(cap, len(eligible))
        chosen = []
        if k:
            pick = np.random.default_rng(301 + cell_idx).choice(
                len(eligible), size=k, replace=False
            )
            chosen = [eligible[int(i)] for i in sorted(pick.tolist())]
        counts.append(
            {
                "cell": list(p5.PATCH_CELLS[cell_idx]),
                "n_candidates": len(pairs),
                "skip_reasons": skip,
                "n_after_gap_filter": len(eligible),
                "n_selected": len(chosen),
            }
        )
        selection.append(chosen)
    pair_manifest = {
        "cells": [[p["pair_id"] for p in chosen] for chosen in selection],
        "counts": counts,
        "params_HF20_sha256": params_sha,
    }
    pair_manifest_sha = p5.canonical_sha256(pair_manifest)
    io.write_json(io.context_dir / "patch_pair_manifest.json", pair_manifest)

    # Persist clean span caches for selected pairs before the loop (§15.3 H10).
    cache_dir = io.context_dir / "patch_cache"
    spans_of = {}
    for chosen in selection:
        for pair in chosen:
            t, s = pair["geom"]["target"], pair["geom"]["source"]
            spans = build_patch_spans(
                t["b1"], t["u0"], t["u1"], t["L"], s["b1"], s["u0"], s["u1"], s["L"]
            )
            spans_of[pair["pair_id"]] = spans
            path = cache_dir / f"patch_clean_cache_{pair['pair_id'].replace(':', '_')}.npz"
            if resume and path.is_file():
                continue
            _, st = clean_forward(backbone, t["ids"], list(range(t["L"])), params)
            _, ss = clean_forward(
                backbone, s["ids"], source_position_ids(s["L"], t["b1"], s["b1"]), params
            )
            arrays = {}
            for span, arr in _span_caches(st, spans, "t").items():
                arrays[f"t_{span}"] = arr
            for span, arr in _span_caches(ss, spans, "s").items():
                arrays[f"s_{span}"] = arr
            io.write_npz(path, arrays)
    io.write_json(
        cache_dir / "patch_clean_cache_manifest.json",
        {"pair_manifest_sha256": pair_manifest_sha, "params_HF20_sha256": params_sha},
    )

    # Patch loop with checkpoint every 5 pairs.
    ckpt_path = io.context_dir / "patch_checkpoint.json"
    results = {}
    if resume and ckpt_path.is_file():
        ck = io.read_json(ckpt_path, "context")
        if (
            ck.get("pair_manifest_sha256") == pair_manifest_sha
            and ck.get("params_HF20_sha256") == params_sha
        ):
            results = ck["results"]

    def load_cache(pair_id):
        path = cache_dir / f"patch_clean_cache_{pair_id.replace(':', '_')}.npz"
        return io.load_npz(path, "context")

    done_since = 0
    for chosen in selection:
        n_cell = len(chosen)
        for i, pair in enumerate(chosen):
            pid = pair["pair_id"]
            if pid in results:
                continue
            t, s = pair["geom"]["target"], pair["geom"]["source"]
            spans = spans_of[pid]
            cache = load_cache(pid)
            l_t, l_s = pair["l_t"], pair["l_s"]
            pos_t = list(range(t["L"]))
            rec = np.zeros((len(p5.PATCH_SPANS), len(p5.L_PATCH)))
            delta = np.zeros_like(rec)
            for si, span in enumerate(p5.PATCH_SPANS):
                for li, layer in enumerate(p5.L_PATCH):
                    src = cache[f"s_{span}"][li][None, ...]
                    lp = run_patched_readout(
                        backbone, t["ids"], pos_t, layer, spans[span][0], src, params
                    )
                    rec[si, li] = (lp - l_t) / (l_s - l_t)
                    delta[si, li] = lp - l_t
            identity_max = 0.0
            for li, layer in enumerate(p5.L_PATCH):
                src = cache["t_prior_near16"][li][None, ...]
                lid = run_patched_readout(
                    backbone, t["ids"], pos_t, layer, spans["prior_near16"][0], src, params
                )
                identity_max = max(identity_max, abs(lid - l_t))
            if identity_max > p5.IDENTITY_TOL:
                raise RuntimeError(f"identity patch drift {identity_max} for {pid}")
            placebo = None
            if n_cell >= 2:
                other = chosen[(i + 1) % n_cell]
                ocache = load_cache(other["pair_id"])
                placebo = []
                for li, layer in enumerate(p5.L_PATCH):
                    src = ocache["s_prior_near16"][li][None, ...]
                    lpl = run_patched_readout(
                        backbone, t["ids"], pos_t, layer, spans["prior_near16"][0], src, params
                    )
                    placebo.append(lpl - l_t)
            if active_handle_count() != 0:
                raise RuntimeError("leaked forward hooks")
            l_after, _ = clean_forward(backbone, t["ids"], pos_t, params, ())
            if abs(l_after - l_t) > p5.IDENTITY_TOL:
                raise RuntimeError(f"post-cleanup drift for {pid}")
            results[pid] = {
                "rec": rec.tolist(),
                "delta": delta.tolist(),
                "placebo": placebo,
                "identity_max_abs": identity_max,
                "l_target": l_t,
                "l_source": l_s,
            }
            done_since += 1
            if done_since % 5 == 0:
                io.write_json(
                    ckpt_path,
                    {
                        "pair_manifest_sha256": pair_manifest_sha,
                        "params_HF20_sha256": params_sha,
                        "results": results,
                    },
                )
    io.write_json(
        ckpt_path,
        {
            "pair_manifest_sha256": pair_manifest_sha,
            "params_HF20_sha256": params_sha,
            "results": results,
        },
    )

    cells_out = []
    for cell_idx, chosen in enumerate(selection):
        ids = [p["pair_id"] for p in chosen]
        if not ids:
            cells_out.append(
                {
                    "cell": list(p5.PATCH_CELLS[cell_idx]),
                    "status": "insufficient_cell_pairs",
                    "n": 0,
                }
            )
            continue
        rec = np.asarray([results[p]["rec"] for p in ids])
        near = p5.PATCH_SPANS.index("prior_near16")
        dreal = np.asarray([results[p]["delta"][near] for p in ids])
        dplac = np.asarray([results[p]["placebo"] for p in ids]) if len(ids) >= 2 else None
        summary = summarize_patch_cell(rec, dreal, dplac, cell_idx)
        summary["cell"] = list(p5.PATCH_CELLS[cell_idx])
        cells_out.append(summary)
    out = {
        "pair_manifest_sha256": pair_manifest_sha,
        "params_HF20_sha256": params_sha,
        "counts": counts,
        "cells": cells_out,
        "label": "exploratory linear-readout mediation; unadjusted descriptive CIs",
    }
    path = io.context_dir / p5.TRACK_B_FILES["b2_patching"]
    io.write_json(path, out)
    return {"sha256": p5.sha256_file(path), "counts": counts}
