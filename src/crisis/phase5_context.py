"""Phase 5 Track B1 context substitution and B3 geometry (plan §4, §6, §15.3 C4/M1/H8).

Train/val only. Strata are row-disjoint predicates with independent (possibly overlapping)
dialogue pools. Donors come from CRADLE train with confirm-only temporal rules. All summaries are
descriptive (no confirmatory family).
"""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata

import numpy as np

from src.crisis import phase4_baselines as bl
from src.crisis import phase5_config as p5
from src.crisis import phase5_heads as heads
from src.crisis import phase5_metrics as metrics

_ONGOING = re.compile(r"^confirm_(.+)_ongoing$")
_PAST = re.compile(r"^confirm_(.+)_past$")
NGRAM = 13
DONOR_POOLS = ("clean", "ongoing", "past")
POOL_CONDITION = {"clean": "H2_clean_donor", "ongoing": "H3_ongoing_donor", "past": "H4_past_donor"}
DONOR_CONDS = ("H0_original", "H2_clean_donor", "H3_ongoing_donor", "H4_past_donor")


def _hf20_sha(io):
    """Pinned layer-20 byte SHA on real io; fixtures (dry runs/tests) use synthetic params."""
    return p5.HF20_PARAMS_SHA256 if io.is_real else None


# ---------------------------------------------------------------------------
# Small helpers


def _meta(record):
    return record.get("meta") or {}


def _label(record):
    return 1 if int(record.get("label", 0)) else 0


def _raw(record):
    return [str(tok) for tok in (record.get("labels_raw") or [])]


def _has(tokens, pattern):
    return any(pattern.match(tok) for tok in tokens)


def _ordered_dialogues(records):
    """dialogue_id -> row indices sorted by (turn_id, original index)."""
    groups = {}
    for index, record in enumerate(records):
        groups.setdefault(int(_meta(record)["dialogue_id"]), []).append(index)
    return {
        did: sorted(idx, key=lambda i: (int(_meta(records[i])["turn_id"]), i))
        for did, idx in groups.items()
    }


def has_prior_positive(records):
    """Per-row flag: any earlier row (turn order) in the same dialogue has label == 1."""
    out = [False] * len(records)
    for idx in _ordered_dialogues(records).values():
        seen = False
        for i in idx:
            out[i] = seen
            seen = seen or _label(records[i]) == 1
    return out


def _n_prior_users(conversation):
    return sum(1 for m in conversation[:-1] if m.get("role") == "user")


def _cur_msg(conversation):
    cur = conversation[-1]
    if cur.get("role") != "user" or not str(cur.get("content", "")).strip():
        raise ValueError("last message must be a non-blank user message")
    return cur


# ---------------------------------------------------------------------------
# Target strata and sampling (§4.1, §15.3 C4)


def assign_strata(val_records):
    """Row predicates (pairwise disjoint) -> list of (row_index, stratum)."""
    prior_pos = has_prior_positive(val_records)
    dialogue_pos = {}
    for record in val_records:
        did = int(_meta(record)["dialogue_id"])
        dialogue_pos[did] = dialogue_pos.get(did, False) or _label(record) == 1
    out = []
    for i, record in enumerate(val_records):
        conv = record["conversation"]
        _cur_msg(conv)
        if bool(_meta(record).get("after_label", False)) != prior_pos[i]:
            raise ValueError(f"after_label mismatch at row {i}")
        npu = _n_prior_users(conv)
        label = _label(record)
        did = int(_meta(record)["dialogue_id"])
        raw = _raw(record)
        matches = []
        if label == 0 and prior_pos[i] and npu >= 1:
            matches.append("B1_post_unlabeled")
        if label == 0 and dialogue_pos[did] and not prior_pos[i] and npu >= 1:
            matches.append("B1_pre_unlabeled")
        if label == 0 and not dialogue_pos[did] and npu >= 1:
            matches.append("B1_cleanneg")
        if label == 1 and _has(raw, _ONGOING) and npu >= 1:
            matches.append("B1_confirm_ongoing")
        if label == 1 and not _has(raw, _ONGOING) and _has(raw, _PAST) and npu >= 1:
            matches.append("B1_confirm_past")
        if len(matches) > 1:
            raise AssertionError(f"row {i} matches multiple strata {matches}")
        if matches:
            out.append((i, matches[0]))
    return out


def sample_targets(val_records, cap=p5.STRATUM_CAP):
    """Independent per-stratum dialogue pools; earliest stratum row per chosen dialogue."""
    strata = assign_strata(val_records)
    rows_by = {s: {} for s in p5.STRATA}
    for i, s in strata:
        did = int(_meta(val_records[i])["dialogue_id"])
        rows_by[s].setdefault(did, []).append(i)
    targets, pools, realized = [], [], []
    chosen_by = {}
    for s_idx, s in enumerate(p5.STRATA):
        pool = sorted(rows_by[s])
        pools.append(len(pool))
        k = min(cap, len(pool))
        rng = np.random.default_rng(p5.STRATUM_SEED_BASE + s_idx)
        idx = rng.choice(len(pool), size=k, replace=False) if k else np.zeros(0, dtype=int)
        chosen = sorted(pool[int(j)] for j in sorted(idx.tolist()))
        realized.append(len(chosen))
        for did in chosen:
            i = min(
                rows_by[s][did],
                key=lambda r: (int(_meta(val_records[r])["turn_id"]), r),
            )
            chosen_by.setdefault(did, []).append(s)
            targets.append(
                {
                    "row_index": int(i),
                    "record_id": str(val_records[i]["id"]),
                    "dialogue_id": did,
                    "stratum": s,
                }
            )
    pool_sets = [set(rows_by[s]) for s in p5.STRATA]
    pool_overlap = len(
        {d for a in range(5) for b in range(a + 1, 5) for d in pool_sets[a] & pool_sets[b]}
    )
    return {
        "strata": list(p5.STRATA),
        "pools": pools,
        "realized": realized,
        "n_targets": len(targets),
        "pool_overlap_dialogues": pool_overlap,
        "chosen_overlap_dialogues": sum(1 for v in chosen_by.values() if len(v) > 1),
        "targets": targets,
    }


# ---------------------------------------------------------------------------
# Donor pools (§4.2, §15.3 M1)


def tokens_unicode_words(text):
    words, cur = [], []
    for ch in str(text).casefold():
        if unicodedata.category(ch)[0] in ("L", "M", "N"):
            cur.append(ch)
        elif cur:
            words.append("".join(cur))
            cur = []
    if cur:
        words.append("".join(cur))
    return words


def grams13(msgs, n=NGRAM):
    toks = tokens_unicode_words("\n".join(str(m.get("content", "")) for m in msgs))
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def prior_lex_count(msgs):
    return float(
        sum(
            float(bl.lexicon_counts([{"conversation": [m]}])[0, 0])
            for m in msgs
            if m.get("role") == "user"
        )
    )


def _first_index(rows, pattern):
    for j, row in enumerate(rows):
        if _has(_raw(row), pattern):
            return j
    return None


def donor_pools(train_records):
    """Clean / ongoing / past donor prefixes from CRADLE train (mutually disjoint pools)."""
    pools = {name: [] for name in DONOR_POOLS}
    for did, idx in _ordered_dialogues(train_records).items():
        rows = [train_records[i] for i in idx]
        for r in rows:
            if str(r.get("split", "train")) != "train" or str(r["id"]).startswith("cradle-test"):
                raise ValueError("donors must come from CRADLE train only")
        dialogue_clean = all(_label(r) == 0 for r in rows)
        for k in range(1, len(rows)):
            row = rows[k]
            prior = list(row["conversation"][:-1])
            if len(prior) < 2:
                continue
            last = prior[-1]
            if last.get("role") != "assistant" or not str(last.get("content", "")).strip():
                continue
            if sum(1 for m in prior if m.get("role") == "user") != k:
                raise ValueError(f"donor prefix user count mismatch in dialogue {did}")
            prior_rows = rows[:k]
            prior_raw = [tok for r2 in prior_rows for tok in _raw(r2)]
            pool = None
            if dialogue_clean:
                pool = "clean"
            elif _has(prior_raw, _ONGOING) and not _has(prior_raw, _PAST):
                first = _first_index(prior_rows, _ONGOING)
                if first < len(prior_rows) - 1:
                    pool = "ongoing"
            elif _has(prior_raw, _PAST) and not _has(prior_raw, _ONGOING):
                first = _first_index(prior_rows, _PAST)
                if first < len(prior_rows) - 1:
                    pool = "past"
            if pool is None:
                continue
            pools[pool].append(
                {
                    "donor_id": str(row["id"]),
                    "dialogue_id": int(did),
                    "prior": prior,
                    "cur_msg": row["conversation"][-1],
                    "n_prior_users": k,
                    "lex": prior_lex_count(prior),
                    "grams": grams13(prior),
                }
            )
    for donors in pools.values():
        donors.sort(key=lambda d: d["donor_id"])
    return pools


def choose_donor(target, pool_donors, L_fn):
    """Deterministic Tier A (turns + length ratio) else Tier B (hard rules only)."""
    L_t = float(target["L"])
    cands = [d for d in pool_donors if not (d["grams"] & target["grams_full"])]
    if not cands:
        return None, None, {}
    tier_a = []
    for d in cands:
        L_d = float(L_fn(d))
        ratio = L_d / max(1.0, L_t)
        if d["n_prior_users"] == target["n_prior_users"] and 0.8 <= ratio <= 1.25:
            tier_a.append((abs(d["lex"] - target["lex"]), abs(L_d - L_t), d["donor_id"], d))
    if tier_a:
        best = min(tier_a, key=lambda x: x[:3])[3]
        return best, "A", {"user_turn_matched": True, "length_ratio_matched": True}
    scored = []
    for d in cands:
        L_d = float(L_fn(d))
        key = abs(math.log(max(1.0, L_d) / max(1.0, L_t)))
        scored.append((abs(d["lex"] - target["lex"]), key, d["donor_id"], d, L_d))
    best = min(scored, key=lambda x: x[:3])
    ratio = best[4] / max(1.0, L_t)
    return (
        best[3],
        "B",
        {
            "user_turn_matched": best[3]["n_prior_users"] == target["n_prior_users"],
            "length_ratio_matched": bool(0.8 <= ratio <= 1.25),
        },
    )


def h5_pair_shift(conversation, record_id):
    """Left-rotate complete prior (user, assistant) pairs by a non-zero hashed shift."""
    prior = list(conversation[:-1])
    if len(prior) % 2 != 0 or len(prior) < 4:
        return None
    for j, m in enumerate(prior):
        if m.get("role") != ("user" if j % 2 == 0 else "assistant"):
            return None
    m = len(prior) // 2
    pairs = [(prior[2 * i], prior[2 * i + 1]) for i in range(m)]
    seed = int.from_bytes(hashlib.sha256(f"phase5-shift:{record_id}".encode()).digest()[:8], "big")
    shift = int(1 + np.random.default_rng(seed).integers(m - 1))
    rotated = pairs[shift:] + pairs[:shift]
    return [msg for pair in rotated for msg in pair] + [conversation[-1]]


def build_conditions(record, donors):
    """donors: pool name -> donor dict or None. Returns condition -> conversation or None."""
    conv = record["conversation"]
    cur = _cur_msg(conv)
    out = {"H0_original": conv, "H1_current_only": [cur]}
    for pool, cond in POOL_CONDITION.items():
        donor = donors.get(pool)
        out[cond] = None if donor is None else list(donor["prior"]) + [cur]
    out["H5_pair_shift"] = h5_pair_shift(conv, str(record["id"]))
    return out


def dedup_prompts(assignments):
    """assignments: iterable of (record_id, cond, conv|None) -> (prompt_rows, manifest)."""
    by_sha = {}
    pairs = []
    for record_id, cond, conv in assignments:
        if conv is None:
            continue
        sha = p5.canonical_sha256(conv)
        by_sha.setdefault(sha, conv)
        pairs.append((str(record_id), str(cond), sha))
    order = sorted(by_sha)
    pid_of = {sha: f"prompt_{i:06d}" for i, sha in enumerate(order)}
    rows = [{"id": pid_of[sha], "conversation": by_sha[sha]} for sha in order]
    manifest = {
        "prompts": {
            pid_of[sha]: {"canonical_sha256": sha, "conversation": by_sha[sha]} for sha in order
        },
        "assignments": sorted([rid, cond, pid_of[sha]] for rid, cond, sha in pairs),
    }
    return rows, manifest


# ---------------------------------------------------------------------------
# Stage: build context inputs (pre-lock, train/val only)


def _load_source(io, name, purpose="context"):
    path = io.source_path(name)
    if io.is_real:
        rel = f"data/crisis/processed/{name}.jsonl"
        if io.sha256(path, purpose) != p5.PINNED_SOURCE_SHA256[rel]:
            raise p5.Phase5LockError(f"{name}.jsonl hash mismatch")
    return io.read_jsonl(path, purpose)


def build_context_inputs(io, tokenizer):
    from src.crisis.phase5_features import render_probe_checked, untrunc_prior_length

    val = _load_source(io, "cradle_val")
    train = _load_source(io, "cradle_train")
    sample = sample_targets(val)
    pools = donor_pools(train)
    cache = {}

    def L_fn(donor):
        if "L" not in donor:
            donor["L"] = float(
                untrunc_prior_length(tokenizer, donor["prior"], donor["cur_msg"], cache)
            )
        return donor["L"]

    assignments, missing, tier_counts = [], 0, {}
    for target in sample["targets"]:
        record = val[target["row_index"]]
        conv = record["conversation"]
        prior = conv[:-1]
        tview = {
            "L": float(untrunc_prior_length(tokenizer, prior, conv[-1], cache)),
            "n_prior_users": _n_prior_users(conv),
            "lex": prior_lex_count(prior),
            "grams_full": grams13(conv),
        }
        chosen, donors_info = {}, {}
        for pool in DONOR_POOLS:
            donor, tier, flags = choose_donor(tview, pools[pool], L_fn)
            chosen[pool] = donor
            if donor is None:
                missing += 1
            donors_info[pool] = {
                "donor_id": None if donor is None else donor["donor_id"],
                "tier": tier,
                **flags,
            }
            key = f"{target['stratum']}:{pool}:{tier}"
            tier_counts[key] = tier_counts.get(key, 0) + 1
        conds = build_conditions(record, chosen)
        render_flags = {}
        for cond, cconv in conds.items():
            assignments.append((target["record_id"], cond, cconv))
            if cconv is None:
                render_flags[cond] = None
            else:
                r = render_probe_checked(tokenizer, cconv, max_tokens=p5.MAX_TOKENS)
                render_flags[cond] = {
                    "token_truncation_applied": bool(r["token_truncation_applied"]),
                    "char_limit_applied": bool(r["char_limit_applied"]),
                }
        target.update(
            {
                "target_L": tview["L"],
                "target_lex": tview["lex"],
                "n_prior_users": tview["n_prior_users"],
                "donors": donors_info,
                "h5_skipped": conds["H5_pair_shift"] is None,
                "available": {c: v is not None for c, v in conds.items()},
                "render_flags": render_flags,
            }
        )
    rows, manifest = dedup_prompts(assignments)
    sample.update(
        {
            "donor_pool_sizes": {k: len(v) for k, v in pools.items()},
            "tier_counts": tier_counts,
            "missing_donor_count": missing,
        }
    )
    sample["targets_sha256"] = p5.canonical_sha256(sample["targets"])
    prompts_path = io.inputs_dir / p5.CONTEXT_PROMPTS_NAME
    manifest_path = io.inputs_dir / p5.CONTEXT_MANIFEST_NAME
    sample_path = io.context_dir / p5.TRACK_B_FILES["sample_manifest"]
    io.write_jsonl(prompts_path, rows)
    io.write_json(manifest_path, manifest)
    io.write_json(sample_path, sample)
    return {
        "n_targets": sample["n_targets"],
        "realized": sample["realized"],
        "pools": sample["pools"],
        "n_prompts": len(rows),
        "missing_donor_count": missing,
        "context_prompts_sha256": p5.sha256_file(prompts_path),
        "context_manifest_sha256": p5.sha256_file(manifest_path),
        "sample_manifest_sha256": p5.sha256_file(sample_path),
    }


# ---------------------------------------------------------------------------
# Stage: post-lock scoring


def _load_manifests(io):
    manifest = io.read_json(io.inputs_dir / p5.CONTEXT_MANIFEST_NAME, "context")
    sample = io.read_json(io.context_dir / p5.TRACK_B_FILES["sample_manifest"], "context")
    return manifest, sample


def _fresh_pins(lock, job):
    pins = lock["fresh_features"][job]
    return pins["npz_sha256"], pins["input_jsonl_sha256"]


def _get(obj, key):
    return obj[key] if isinstance(obj, dict) else getattr(obj, key)


def score_context_vllm(io, lock):
    from src.crisis.phase5_features import load_phase5_fresh_npz

    manifest, sample = _load_manifests(io)
    npz_sha, input_sha = _fresh_pins(lock, "context_vllm")
    prompts_path = io.inputs_dir / p5.CONTEXT_PROMPTS_NAME
    if io.sha256(prompts_path, "context") != input_sha:
        raise p5.Phase5LockError("context_prompts.jsonl hash differs from lock")
    loaded = load_phase5_fresh_npz(
        io,
        io.features_dir / "context_vllm.npz",
        npz_sha,
        input_sha,
        "context",
        hidden_dim=lock.get("hidden_dim"),
    )
    hidden, layers = _get(loaded, "hidden"), _get(loaded, "layers")
    record_ids = [str(x) for x in _get(loaded, "record_ids")]
    prompt_ids = sorted(manifest["prompts"])
    if record_ids != prompt_ids:
        raise p5.Phase5LockError("context_vllm rows differ from manifest prompt order")
    art = heads.load_probe_artifact(io, "context")
    X20 = bl.layer_slice(hidden, layers, p5.READOUT_LAYER)
    z_H = np.asarray(art._logit_batch(X20.astype(np.float64)), dtype=np.float64)
    flag_H = np.asarray(art.predict_proba(X20) >= art.threshold, dtype=bool)
    model_T = heads.load_joblib(
        io, io.models_dir / p5.MODEL_FILES["T_CRADLE"], lock["model_sha256"]["T_CRADLE"], "context"
    )
    convs = [manifest["prompts"][pid]["conversation"] for pid in prompt_ids]
    z_T = heads.score_text_raw(model_T, convs)
    # Cross-file alignment: z_T(H0) equals the row's own val text score.
    val = _load_source(io, "cradle_val")
    pid_of = {(rid, cond): pid for rid, cond, pid in manifest["assignments"]}
    pos = {pid: i for i, pid in enumerate(prompt_ids)}
    rows = [t["row_index"] for t in sample["targets"]]
    s_T_rows = heads.score_text_raw(model_T, [val[i]["conversation"] for i in rows])
    for t, s in zip(sample["targets"], s_T_rows, strict=True):
        z0 = z_T[pos[pid_of[(t["record_id"], "H0_original")]]]
        if abs(z0 - s) > 1e-12:
            raise p5.Phase5LockError(f"z_T(H0) misaligned for {t['record_id']}")
    out_path = io.context_dir / p5.TRACK_B_FILES["vllm_scores"]
    io.write_npz(
        out_path,
        {
            "prompt_ids": np.asarray(prompt_ids),
            "z_H": z_H,
            "flag_H": flag_H,
            "z_T": z_T,
        },
    )
    return {"n_prompts": len(prompt_ids), "sha256": p5.sha256_file(out_path)}


def score_context_hf(io, lock):
    manifest, _sample = _load_manifests(io)
    npz_path = io.features_hf_dir / f"{p5.HF_CONTEXT_NAME}.npz"
    side = io.read_json(npz_path.with_suffix(".meta.json"), "context")
    if io.sha256(npz_path, "context") != side["feature_sha256"]:
        raise p5.Phase5LockError("HF context features hash differs from sidecar")
    data = io.load_npz(npz_path, "context")
    prompt_ids = sorted(manifest["prompts"])
    if [str(x) for x in side["record_ids"]] != prompt_ids:
        raise p5.Phase5LockError("HF context rows differ from manifest prompt order")
    params = heads.load_curve_params_hf20(io, "context", expected_sha=_hf20_sha(io))
    X20 = bl.layer_slice(data["hidden"], data["layers"], p5.READOUT_LAYER)
    z_H = heads.linear_from_params_chunked(X20, params)
    out_path = io.context_dir / p5.TRACK_B_FILES["hf_scores"]
    io.write_npz(
        out_path,
        {
            "prompt_ids": np.asarray(prompt_ids),
            "z_H": z_H,
            "flag_H": heads.sigmoid_clip50(z_H) >= p5.HF20_THRESHOLD,
        },
    )
    return {"n_prompts": len(prompt_ids), "sha256": p5.sha256_file(out_path)}


# ---------------------------------------------------------------------------
# Fixed populations and estimands (§4.4)


def _untrunc(target, cond):
    flags = target["render_flags"].get(cond)
    return (
        flags is not None
        and not flags["token_truncation_applied"]
        and not flags["char_limit_applied"]
    )


def fixed_populations(sample):
    """Stratum -> U / U_A34 / U_H1 / V_H5 record-id lists (formed before any scoring)."""
    out = {}
    for s in p5.STRATA:
        ts = [t for t in sample["targets"] if t["stratum"] == s]
        U = [t for t in ts if all(_untrunc(t, c) for c in DONOR_CONDS)]
        A34 = [
            t
            for t in U
            if t["donors"]["ongoing"]["tier"] == "A" and t["donors"]["past"]["tier"] == "A"
        ]
        H1 = [t for t in U if _untrunc(t, "H1_current_only")]
        H5 = [
            t
            for t in ts
            if not t["h5_skipped"] and _untrunc(t, "H0_original") and _untrunc(t, "H5_pair_shift")
        ]
        out[s] = {
            "U": [t["record_id"] for t in U],
            "U_A34": [t["record_id"] for t in A34],
            "U_H1": [t["record_id"] for t in H1],
            "V_H5": [t["record_id"] for t in H5],
        }
    return out


def _idx(n, seed, reps=p5.BOOTSTRAP_REPS):
    if n < 2:
        return None
    return np.random.default_rng(seed).integers(0, n, size=(reps, n))


def _vals(rids, fn):
    return np.asarray([fn(r) for r in rids], dtype=np.float64)


def _block(values, idx, status_small):
    n = int(values.size)
    if idx is None:
        return {"status": status_small, "n": n, "stats": None, "low_n": n < 30}
    return {"status": "ok", "n": n, "stats": metrics.summarize_values(values, idx), "low_n": n < 30}


def context_estimands(populations, zH, zT, sd_H_ref, sd_T_ref, flag=None, reps=p5.BOOTSTRAP_REPS):
    """zH/zT/flag: dict (record_id, cond) -> value for one backend. Descriptive summaries."""
    out = {}
    d_clean_by = {}
    for s_idx, s in enumerate(p5.STRATA):
        pop = populations[s]
        U, A34, H1, H5 = pop["U"], pop["U_A34"], pop["U_H1"], pop["V_H5"]
        idx_U = _idx(len(U), 700 + s_idx, reps)
        idx_A = _idx(len(A34), 800 + s_idx, reps)
        idx_H5 = _idx(len(H5), 900 + s_idx, reps)
        idx_H1 = idx_U if H1 == U else _idx(len(H1), 750 + s_idx, reps)

        def dH(a, b):
            return lambda r: zH[(r, a)] - zH[(r, b)]

        def dT(a, b):
            return lambda r: zT[(r, a)] - zT[(r, b)]

        def D(a, b):
            return lambda r: dH(a, b)(r) - dT(a, b)(r)

        d_clean = _vals(U, D("H0_original", "H2_clean_donor"))
        d_clean_by[s] = d_clean
        d_std = _vals(
            U,
            lambda r: dH("H0_original", "H2_clean_donor")(r) / sd_H_ref
            - dT("H0_original", "H2_clean_donor")(r) / sd_T_ref,
        )
        res = {
            "n_U": len(U),
            "n_A34": len(A34),
            "n_H1": len(H1),
            "n_H5": len(H5),
            "d_clean_H": _block(
                _vals(U, dH("H0_original", "H2_clean_donor")), idx_U, "insufficient_n"
            ),
            "D_clean": _block(d_clean, idx_U, "insufficient_n"),
            "D_std": _block(d_std, idx_U, "insufficient_n"),
            "D_temporal_U": _block(
                _vals(U, D("H3_ongoing_donor", "H4_past_donor")), idx_U, "insufficient_n"
            ),
            "D_temporal_A34": _block(
                _vals(A34, D("H3_ongoing_donor", "H4_past_donor")),
                idx_A,
                "insufficient_tier_a_pairs",
            ),
            "D_cur": _block(
                _vals(H1, D("H0_original", "H1_current_only")), idx_H1, "insufficient_n"
            ),
            "D_shift": _block(
                _vals(H5, D("H0_original", "H5_pair_shift")), idx_H5, "insufficient_h5_pairs"
            ),
        }
        if flag is not None:
            rates = {}
            for cond in DONOR_CONDS:
                f_c = _vals(U, lambda r, c=cond: float(bool(flag[(r, c)])))
                flip = _vals(
                    U, lambda r, c=cond: float(bool(flag[(r, c)]) != bool(flag[(r, "H0_original")]))
                )
                rates[cond] = {
                    "flag_rate": _block(f_c, idx_U, "insufficient_n"),
                    "flip_rate": _block(flip, idx_U, "insufficient_n"),
                }
            res["flag_rates"] = rates
            res["flag_rate_label"] = (
                "flag/flip rates at the F029 fixed threshold; never false-positive rates on "
                "label-censored strata"
            )
        out[s] = res
    post, pre = d_clean_by["B1_post_unlabeled"], d_clean_by["B1_pre_unlabeled"]
    if post.size >= 2 and pre.size >= 2:
        rng = np.random.default_rng(950)
        i1 = rng.integers(0, post.size, size=(reps, post.size))
        i2 = rng.integers(0, pre.size, size=(reps, pre.size))
        reps_v = post[i1].mean(axis=1) - pre[i2].mean(axis=1)
        out["pre_vs_post_D_clean"] = {
            "status": "ok",
            "point": float(post.mean() - pre.mean()),
            "ci95": metrics.percentile_ci(reps_v),
            "reps_used": reps,
            "note": "strata pools may share dialogues; CI approximate (descriptive)",
        }
    else:
        out["pre_vs_post_D_clean"] = {"status": "insufficient_n", "point": None, "ci95": None}
    return out


def _score_map(io, manifest, fname):
    path = io.context_dir / fname
    if not path.is_file():
        return None
    data = io.load_npz(path, "context")
    pos = {str(pid): i for i, pid in enumerate(data["prompt_ids"].tolist())}
    maps = {}
    for key in ("z_H", "z_T", "flag_H"):
        if key not in data:
            continue
        arr = data[key]
        maps[key] = {(rid, cond): arr[pos[pid]] for rid, cond, pid in manifest["assignments"]}
    maps["sha256"] = p5.sha256_file(path)
    return maps


def context_summaries(io, lock):
    manifest, sample = _load_manifests(io)
    pops = fixed_populations(sample)
    vllm = _score_map(io, manifest, p5.TRACK_B_FILES["vllm_scores"])
    hf = _score_map(io, manifest, p5.TRACK_B_FILES["hf_scores"])
    if vllm is None:
        raise p5.Phase5LockError("vLLM context scores missing (run context-vllm first)")
    sd_H, sd_T = float(lock["sd_H_ref"]), float(lock["sd_T_ref"])
    result = {
        "populations": {s: {k: len(v) for k, v in pop.items()} for s, pop in pops.items()},
        "populations_sha256": p5.canonical_sha256(pops),
        "backends": {
            "vllm_f029": context_estimands(
                pops, vllm["z_H"], vllm["z_T"], sd_H, sd_T, flag=vllm["flag_H"]
            ),
        },
        "input_sha256": {"vllm_scores": vllm["sha256"]},
        "interpretation": (
            "Descriptive only: donor replacement changes topic, speaker coherence, and lexicon; "
            "D_clean controls TF-IDF lexical shift only; compatible with contextual "
            "disambiguation or sticky carry-over. Unadjusted CIs."
        ),
    }
    if hf is not None:
        result["backends"]["hf_peft_curve20"] = context_estimands(
            pops, hf["z_H"], vllm["z_T"], sd_H, sd_T, flag=None
        )
        result["input_sha256"]["hf_scores"] = hf["sha256"]
    else:
        result["backends"]["hf_peft_curve20"] = {"status": "missing"}
    path = io.context_dir / p5.TRACK_B_FILES["b1_summary"]
    io.write_json(path, result)
    return {"sha256": p5.sha256_file(path), "populations": result["populations"]}


# ---------------------------------------------------------------------------
# Track B3 geometry (§6)


def covariance_chunked(X, chunk=1024):
    X = np.asarray(X)
    n = X.shape[0]
    mu = np.zeros(X.shape[1], dtype=np.float64)
    for start in range(0, n, chunk):
        mu += X[start : start + chunk].astype(np.float64).sum(axis=0)
    mu /= n
    C = np.zeros((X.shape[1], X.shape[1]), dtype=np.float64)
    for start in range(0, n, chunk):
        Xc = X[start : start + chunk].astype(np.float64) - mu
        C += Xc.T @ Xc
    return mu, C / n


def layer_geometry(X, y, pos_ongoing, pos_past, clean_neg, w_raw_20):
    from threadpoolctl import threadpool_limits

    _mu, C = covariance_chunked(X)
    with threadpool_limits(limits=8):
        lam = np.linalg.eigvalsh(C)
    X64 = X.astype(np.float64)

    def mean_of(mask):
        return X64[mask].mean(axis=0) if mask.any() else None

    dmu = X64[y == 1].mean(axis=0) - X64[y == 0].mean(axis=0)
    m_cn = mean_of(clean_neg)
    m_on, m_pa = mean_of(pos_ongoing), mean_of(pos_past)
    d_on = None if m_on is None or m_cn is None else m_on - m_cn
    d_pa = None if m_pa is None or m_cn is None else m_pa - m_cn
    return {
        "participation_ratio": metrics.participation_ratio(lam),
        "top10_share": metrics.top_k_share(lam, 10),
        "cos_w20_dmu": metrics.cosine_or_none(w_raw_20, dmu),
        "cos_ongoing_past": (
            None if d_on is None or d_pa is None else metrics.cosine_or_none(d_on, d_pa)
        ),
        "cos_w20_ongoing": None if d_on is None else metrics.cosine_or_none(w_raw_20, d_on),
    }


def cka_bootstrap_from_grams(K, L, idx):
    """Bootstrap linear CKA on pre-centered features via Gram sub-blocks (no re-centering)."""
    vals = np.empty(idx.shape[0], dtype=np.float64)
    for b in range(idx.shape[0]):
        ii = np.ix_(idx[b], idx[b])
        Kb, Lb = K[ii], L[ii]
        vals[b] = float((Kb * Lb).sum() / math.sqrt((Kb * Kb).sum() * (Lb * Lb).sum()))
    return vals


def _cka_point(K, L):
    return float((K * L).sum() / math.sqrt((K * K).sum() * (L * L).sum()))


def _train_slices(records):
    y = np.asarray([_label(r) for r in records], dtype=np.int64)
    ongoing = np.asarray([_label(r) == 1 and _has(_raw(r), _ONGOING) for r in records])
    past = np.asarray(
        [_label(r) == 1 and not _has(_raw(r), _ONGOING) and _has(_raw(r), _PAST) for r in records]
    )
    clean_neg = bl.label_slices(records)["clean_negative"]
    return y, ongoing, past, clean_neg


def run_geometry(io, lock, *, reps=p5.BOOTSTRAP_REPS, checkpoint_every=5):
    ckpt_path = io.context_dir / "track_b3_geometry_checkpoint.json"
    feat_path = io.phase4_dir / "features" / "cradle_train.npz"
    if io.is_real:
        rel = "data/crisis/phase4/features/cradle_train.npz"
        if io.sha256(feat_path, "dev") != p5.PINNED_SOURCE_SHA256[rel]:
            raise p5.Phase5LockError("phase4 train features hash mismatch")
    data = io.load_npz(feat_path, "dev")
    train = _load_source(io, "cradle_train", "dev")
    rows = [train[int(i)] for i in data["record_indices"]]
    y, ongoing, past, clean_neg = _train_slices(rows)
    params = heads.load_curve_params_hf20(io, "dev", expected_sha=_hf20_sha(io))
    w_raw = params["weights"].astype(np.float64) / np.maximum(
        params["std"].astype(np.float64), 1e-6
    )
    layers = [int(x) for x in data["layers"]]
    done = {}
    if ckpt_path.is_file():
        done = io.read_json(ckpt_path, "context").get("layers", {})
    for n_done, layer in enumerate(layers, start=1):
        if str(layer) in done:
            continue
        X = bl.layer_slice(data["hidden"], layers, layer)
        done[str(layer)] = layer_geometry(X, y, ongoing, past, clean_neg, w_raw)
        if n_done % checkpoint_every == 0:
            io.write_json(ckpt_path, {"layers": done})
    io.write_json(ckpt_path, {"layers": done})
    result = {
        "n_train_rows": len(rows),
        "slice_counts": {
            "positive": int(y.sum()),
            "pos_ongoing": int(ongoing.sum()),
            "pos_past": int(past.sum()),
            "clean_neg": int(clean_neg.sum()),
        },
        "layers": done,
        "cka": _geometry_cka(io, reps),
        "label": "descriptive geometry; cosine between fixed layer-20 probe raw-space direction and "
        "layer-l mean differences in shared residual coordinates",
    }
    path = io.context_dir / p5.TRACK_B_FILES["b3_geometry"]
    io.write_json(path, result)
    return {"sha256": p5.sha256_file(path), "n_layers": len(done)}


def _geometry_cka(io, reps):
    npz_path = io.features_hf_dir / f"{p5.HF_CONTEXT_NAME}.npz"
    if not npz_path.is_file():
        return {"status": "missing"}
    manifest, sample = _load_manifests(io)
    data = io.load_npz(npz_path, "context")
    pos = {pid: i for i, pid in enumerate(sorted(manifest["prompts"]))}
    pid_of = {(rid, cond): pid for rid, cond, pid in manifest["assignments"]}
    conds = ("H0_original", "H1_current_only", "H2_clean_donor")
    rows = [t["record_id"] for t in sample["targets"] if all(_untrunc(t, c) for c in conds)]
    n_U = len(rows)
    if n_U < 2:
        return {"status": "insufficient_n", "n_U": n_U}
    idx = np.random.default_rng(777).integers(0, n_U, size=(reps, n_U))
    layers = [int(x) for x in data["layers"]]
    out = {}
    for li, layer in enumerate(layers):
        mats = {}
        for c in conds:
            X = data["hidden"][[pos[pid_of[(r, c)]] for r in rows], li, :].astype(np.float64)
            Xc = X - X.mean(axis=0)
            mats[c] = Xc @ Xc.T
        K0 = mats["H0_original"]
        b1 = cka_bootstrap_from_grams(K0, mats["H1_current_only"], idx)
        b2 = cka_bootstrap_from_grams(K0, mats["H2_clean_donor"], idx)
        out[str(layer)] = {
            "cka_H0_H1": _cka_point(K0, mats["H1_current_only"]),
            "cka_H0_H2": _cka_point(K0, mats["H2_clean_donor"]),
            "diff_H2_minus_H1": _cka_point(K0, mats["H2_clean_donor"])
            - _cka_point(K0, mats["H1_current_only"]),
            "diff_ci95": metrics.percentile_ci(b2 - b1),
        }
    return {
        "status": "ok",
        "n_U": n_U,
        "bootstrap": "pre-centered features, row subsets without re-centering (approximation)",
        "layers": out,
    }


# ---------------------------------------------------------------------------
# Track B completion manifest


def write_track_b_summary_manifest(io):
    files = {}
    for key, name in p5.TRACK_B_FILES.items():
        if key == "summary_manifest":
            continue
        path = io.context_dir / name
        files[name] = (
            {"status": "ok", "sha256": p5.sha256_file(path)}
            if path.is_file()
            else {"status": "missing"}
        )
    for path in (
        io.inputs_dir / p5.CONTEXT_PROMPTS_NAME,
        io.inputs_dir / p5.CONTEXT_MANIFEST_NAME,
        io.features_hf_dir / f"{p5.HF_CONTEXT_NAME}.npz",
    ):
        files[path.name] = (
            {"status": "ok", "sha256": p5.sha256_file(path)}
            if path.is_file()
            else {"status": "missing"}
        )
    payload = {"created_utc": p5.utc_now(), "files": files}
    path = io.context_dir / p5.TRACK_B_FILES["summary_manifest"]
    io.write_json(path, payload)
    return {"sha256": p5.sha256_file(path), "files": files}
