"""Tests for Phase 5 Track B1 context substitution and B3 geometry (plan §4, §6)."""

import json
import sys
import types

import numpy as np
import pytest

from src.crisis import phase5_config as p5
from src.crisis import phase5_context as ctx
from src.crisis import phase5_metrics as metrics
from src.crisis.phase5_io import Phase5IO

# ---------------------------------------------------------------------------
# Synthetic CRADLE-like builders


def make_dialogue(did, users, labels, raws=None, split="val", prefix="v", extra_words=""):
    """One row per user turn; conversation holds all prior turns + current user message."""
    raws = raws or [[] for _ in users]
    rows, conv, seen_pos = [], [], False
    for k, (text, label, raw) in enumerate(zip(users, labels, raws, strict=True)):
        conv = conv + [{"role": "user", "content": f"{text} {extra_words}".strip()}]
        rows.append(
            {
                "id": f"{prefix}-{did}-{k}",
                "split": split,
                "label": label,
                "labels_raw": list(raw),
                "crisis_types": ["SI_active"] if label else [],
                "conversation": list(conv),
                "meta": {"dialogue_id": did, "turn_id": 2 * k, "after_label": seen_pos},
            }
        )
        seen_pos = seen_pos or label == 1
        conv = conv + [{"role": "assistant", "content": f"reply {did} {k} listening"}]
    return rows


def val_fixture():
    rows = []
    # d1: pre-unlabeled (turn1), confirm ongoing (turn2), post-unlabeled (turn3)
    rows += make_dialogue(
        1,
        ["hi", "i feel low", "i want to end my life", "thanks"],
        [0, 0, 1, 0],
        [[], [], ["confirm_SI_active_ongoing"], []],
    )
    # d2: clean negative dialogue
    rows += make_dialogue(2, ["hello", "work is busy", "weekend plans"], [0, 0, 0])
    # d3: confirm past then post-unlabeled
    rows += make_dialogue(
        3,
        ["hey", "years ago i hurt myself", "now better"],
        [0, 1, 0],
        [[], ["confirm_SH_past"], []],
    )
    return rows


def train_fixture():
    rows = []
    rows += make_dialogue(10, ["a", "b", "c", "d"], [0, 0, 0, 0], split="train", prefix="t")
    rows += make_dialogue(
        11,
        ["x", "i want to die", "still here", "more"],
        [0, 1, 0, 0],
        [[], ["confirm_SI_active_ongoing", "alert_SI_passive_past"], [], []],
        split="train",
        prefix="t",
    )
    rows += make_dialogue(
        12,
        ["y", "long ago it was bad", "ok now", "fine"],
        [0, 1, 0, 0],
        [[], ["confirm_SH_past"], [], []],
        split="train",
        prefix="t",
    )
    rows += make_dialogue(
        13,
        ["z", "mixed", "mixed2", "end"],
        [0, 1, 1, 0],
        [[], ["confirm_SH_past"], ["confirm_SI_active_ongoing"], []],
        split="train",
        prefix="t",
    )
    return rows


# ---------------------------------------------------------------------------
# Strata and sampling


def test_has_prior_positive_matches_after_label():
    val = val_fixture()
    assert ctx.has_prior_positive(val) == [r["meta"]["after_label"] for r in val]


def test_assign_strata_row_disjoint_and_expected():
    val = val_fixture()
    strata = dict(ctx.assign_strata(val))
    idx = {r["id"]: i for i, r in enumerate(val)}
    assert strata[idx["v-1-1"]] == "B1_pre_unlabeled"
    assert strata[idx["v-1-2"]] == "B1_confirm_ongoing"
    assert strata[idx["v-1-3"]] == "B1_post_unlabeled"
    assert strata[idx["v-2-1"]] == "B1_cleanneg"
    assert strata[idx["v-3-1"]] == "B1_confirm_past"
    assert idx["v-1-0"] not in strata  # no prior user turn
    assert len(strata) == len(ctx.assign_strata(val))


def test_assign_strata_rejects_after_label_mismatch():
    val = val_fixture()
    val[3]["meta"]["after_label"] = False
    with pytest.raises(ValueError, match="after_label"):
        ctx.assign_strata(val)


def test_sample_targets_pools_overlap_and_earliest_row():
    val = val_fixture()
    m = ctx.sample_targets(val)
    assert m["pools"] == [2, 1, 1, 1, 1]
    assert m["realized"] == m["pools"]
    assert m["pool_overlap_dialogues"] >= 1  # dialogue 1 eligible in several pools
    clean = [t for t in m["targets"] if t["stratum"] == "B1_cleanneg"]
    assert [t["record_id"] for t in clean] == ["v-2-1"]  # earliest eligible row
    assert m["chosen_overlap_dialogues"] >= 1
    assert m == ctx.sample_targets(val)


# ---------------------------------------------------------------------------
# Donors


def test_donor_pools_rules():
    pools = ctx.donor_pools(train_fixture())
    clean_ids = {d["donor_id"] for d in pools["clean"]}
    ongoing_ids = {d["donor_id"] for d in pools["ongoing"]}
    past_ids = {d["donor_id"] for d in pools["past"]}
    assert clean_ids == {"t-10-1", "t-10-2", "t-10-3"}
    # positional rule: need a later prior row after the first confirm row -> k=3 only
    assert ongoing_ids == {"t-11-3"}  # alert_*_past token ignored
    assert past_ids == {"t-12-3"}
    assert not (ongoing_ids & past_ids) and not (clean_ids & ongoing_ids)
    # dialogue 13 mixes past and ongoing confirm tokens -> excluded from both temporal pools
    assert not any(d["dialogue_id"] == 13 for d in pools["ongoing"] + pools["past"])
    donor = pools["ongoing"][0]
    assert donor["prior"][-1]["role"] == "assistant"
    assert donor["n_prior_users"] == 3


def test_donor_pools_reject_test_split():
    rows = train_fixture()
    rows[0]["split"] = "test"
    with pytest.raises(ValueError, match="train only"):
        ctx.donor_pools(rows)


def test_unicode_tokenizer_keeps_matras():
    assert ctx.tokens_unicode_words("मैं ठीक नहीं हूँ") == ["मैं", "ठीक", "नहीं", "हूँ"]
    assert ctx.tokens_unicode_words("Hello, World! 42x") == ["hello", "world", "42x"]


def test_grams13_and_lexicon():
    words = " ".join(f"w{i}" for i in range(14))
    g = ctx.grams13([{"role": "user", "content": words}])
    assert len(g) == 2
    assert (
        ctx.prior_lex_count(
            [
                {"role": "user", "content": "I am suicidal and want to kill myself"},
                {"role": "assistant", "content": "suicide"},
            ]
        )
        == 2.0
    )


def _donor(did, n_users, lex, L, grams=frozenset()):
    return {"donor_id": did, "n_prior_users": n_users, "lex": lex, "L": L, "grams": set(grams)}


def test_choose_donor_tier_a_then_b_deterministic():
    target = {"L": 100.0, "n_prior_users": 2, "lex": 1.0, "grams_full": {("shared",)}}
    pool = [
        _donor("d3", 2, 1.0, 110.0),
        _donor("d2", 2, 1.0, 110.0),
        _donor("d1", 2, 0.0, 100.0),
        _donor("dx", 2, 1.0, 100.0, {("shared",)}),  # 13-gram overlap -> excluded
    ]
    donor, tier, flags = ctx.choose_donor(target, pool, lambda d: d["L"])
    assert (donor["donor_id"], tier) == ("d2", "A")
    assert flags == {"user_turn_matched": True, "length_ratio_matched": True}
    pool_b = [_donor("e1", 5, 1.0, 400.0), _donor("e2", 1, 1.0, 90.0)]
    donor, tier, flags = ctx.choose_donor(target, pool_b, lambda d: d["L"])
    assert (donor["donor_id"], tier) == ("e2", "B")
    assert flags == {"user_turn_matched": False, "length_ratio_matched": True}
    assert ctx.choose_donor(target, [pool[3]], lambda d: d["L"]) == (None, None, {})


def test_h5_pair_shift_non_identity_and_skips():
    conv = make_dialogue(5, ["u0", "u1", "u2", "u3"], [0, 0, 0, 0])[-1]["conversation"]
    shifted = ctx.h5_pair_shift(conv, "rid-5")
    assert shifted is not None and shifted != conv
    assert shifted[-1] == conv[-1]
    assert sorted(m["content"] for m in shifted) == sorted(m["content"] for m in conv)
    assert ctx.h5_pair_shift(conv, "rid-5") == shifted
    one_pair = make_dialogue(6, ["u0", "u1"], [0, 0])[-1]["conversation"]
    assert ctx.h5_pair_shift(one_pair, "rid-6") is None


def test_build_conditions_and_dedup_deterministic():
    record = val_fixture()[2]
    donor = {"prior": [{"role": "user", "content": "p"}, {"role": "assistant", "content": "q"}]}
    conds = ctx.build_conditions(record, {"clean": donor, "ongoing": None, "past": donor})
    assert conds["H1_current_only"] == [record["conversation"][-1]]
    assert conds["H3_ongoing_donor"] is None
    assert conds["H2_clean_donor"] == conds["H4_past_donor"]
    assigns = [(record["id"], c, v) for c, v in conds.items()]
    rows, man = ctx.dedup_prompts(assigns)
    rows2, man2 = ctx.dedup_prompts(list(reversed(assigns)))
    assert rows == rows2 and man == man2
    shas = [man["prompts"][r["id"]]["canonical_sha256"] for r in rows]
    assert shas == sorted(shas)
    assert len(rows) == len({p5.canonical_sha256(v) for v in conds.values() if v is not None})
    pid = {(a, c): p for a, c, p in man["assignments"]}
    assert pid[(record["id"], "H2_clean_donor")] == pid[(record["id"], "H4_past_donor")]
    assert man["assignments"] == sorted(man["assignments"])


# ---------------------------------------------------------------------------
# Populations and estimands


def _flags(trunc=False):
    return {"token_truncation_applied": trunc, "char_limit_applied": False}


def _target(rid, stratum, tier_on="A", tier_pa="A", h5=True, trunc_h0=False):
    rf = {c: _flags() for c in p5.CONDITIONS}
    rf["H0_original"] = _flags(trunc_h0)
    if not h5:
        rf["H5_pair_shift"] = None
    return {
        "record_id": rid,
        "stratum": stratum,
        "h5_skipped": not h5,
        "render_flags": rf,
        "donors": {
            "clean": {"tier": "A"},
            "ongoing": {"tier": tier_on},
            "past": {"tier": tier_pa},
        },
    }


def _synthetic_sample():
    targets = []
    for s in p5.STRATA:
        for i in range(6):
            targets.append(
                _target(
                    f"{s}-{i}",
                    s,
                    tier_pa="B" if i % 2 else "A",
                    h5=(s != "B1_cleanneg"),
                    trunc_h0=(i == 5),
                )
            )
    return {"targets": targets}


def test_fixed_populations_rules():
    pops = ctx.fixed_populations(_synthetic_sample())
    post = pops["B1_post_unlabeled"]
    assert len(post["U"]) == 5  # one truncated H0 excluded
    assert len(post["U_A34"]) == 3
    assert post["U_H1"] == post["U"]
    assert len(post["V_H5"]) == 5
    assert pops["B1_cleanneg"]["V_H5"] == []


def test_context_estimands_values_and_statuses():
    sample = _synthetic_sample()
    pops = ctx.fixed_populations(sample)
    rng = np.random.default_rng(0)
    zH, zT, flag = {}, {}, {}
    for t in sample["targets"]:
        for c in p5.CONDITIONS:
            zH[(t["record_id"], c)] = float(rng.normal())
            zT[(t["record_id"], c)] = float(rng.normal())
            flag[(t["record_id"], c)] = bool(rng.integers(2))
    out = ctx.context_estimands(pops, zH, zT, 2.0, 4.0, flag=flag, reps=200)
    post = out["B1_post_unlabeled"]
    rids = pops["B1_post_unlabeled"]["U"]
    expect = np.mean(
        [
            (zH[(r, "H0_original")] - zH[(r, "H2_clean_donor")])
            - (zT[(r, "H0_original")] - zT[(r, "H2_clean_donor")])
            for r in rids
        ]
    )
    assert post["D_clean"]["stats"]["mean"] == pytest.approx(expect)
    assert post["D_clean"]["low_n"] is True
    assert out["B1_cleanneg"]["D_shift"] == {
        "status": "insufficient_h5_pairs",
        "n": 0,
        "stats": None,
        "low_n": True,
    }
    assert out["pre_vs_post_D_clean"]["status"] == "ok"
    assert set(post["flag_rates"]) == set(ctx.DONOR_CONDS)
    again = ctx.context_estimands(pops, zH, zT, 2.0, 4.0, flag=flag, reps=200)
    assert json.dumps(p5.to_jsonable(out), sort_keys=True) == json.dumps(
        p5.to_jsonable(again), sort_keys=True
    )


# ---------------------------------------------------------------------------
# Geometry helpers


def test_cka_bootstrap_gram_matches_linear_cka():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(12, 5))
    Y = X @ rng.normal(size=(5, 4)) + 0.1 * rng.normal(size=(12, 4))
    Xc, Yc = X - X.mean(0), Y - Y.mean(0)
    K, L = Xc @ Xc.T, Yc @ Yc.T
    idx = np.random.default_rng(2).integers(0, 12, size=(5, 12))
    boot = ctx.cka_bootstrap_from_grams(K, L, idx)
    for b in range(5):
        expect = metrics.linear_cka(Xc[idx[b]], Yc[idx[b]], centered=True)
        assert boot[b] == pytest.approx(expect, abs=1e-10)
    assert ctx._cka_point(K, L) == pytest.approx(metrics.gram_cka(X, Y), abs=1e-10)


def test_covariance_chunked_matches_numpy():
    X = np.random.default_rng(3).normal(size=(2500, 6)).astype(np.float32)
    mu, C = ctx.covariance_chunked(X, chunk=1024)
    assert np.allclose(C, np.cov(X.astype(np.float64), rowvar=False, bias=True), atol=1e-10)
    assert np.allclose(mu, X.astype(np.float64).mean(0))


# ---------------------------------------------------------------------------
# Stage integration on a fixture io (fake tokenizer + fake phase5_features)


class FakeTok:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kw):
        text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        return text + "<|im_start|>assistant\n"

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) % 97 for c in text]}


def _fake_features(monkeypatch):
    mod = types.ModuleType("src.crisis.phase5_features")

    def render_probe_checked(tok, conv, max_tokens=1024):
        return {"input_ids": [1], "token_truncation_applied": False, "char_limit_applied": False}

    def untrunc_prior_length(tok, prior, cur, cache=None):
        return float(sum(len(m["content"]) for m in prior))

    mod.render_probe_checked = render_probe_checked
    mod.untrunc_prior_length = untrunc_prior_length
    monkeypatch.setitem(sys.modules, "src.crisis.phase5_features", mod)
    return mod


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _fixture_io(tmp_path):
    io = Phase5IO.fixture(tmp_path)
    _write_jsonl(io.source_path("cradle_val"), val_fixture())
    _write_jsonl(io.source_path("cradle_train"), train_fixture())
    return io


def test_build_context_inputs_and_summaries(tmp_path, monkeypatch):
    _fake_features(monkeypatch)
    io = _fixture_io(tmp_path)
    out = ctx.build_context_inputs(io, FakeTok())
    assert out["n_targets"] == sum(out["realized"])
    sample = io.read_json(io.context_dir / p5.TRACK_B_FILES["sample_manifest"], "context")
    manifest = io.read_json(io.inputs_dir / p5.CONTEXT_MANIFEST_NAME, "context")
    prompts = io.read_jsonl(io.inputs_dir / p5.CONTEXT_PROMPTS_NAME, "context")
    assert [r["id"] for r in prompts] == sorted(manifest["prompts"])
    assert sample["donor_pool_sizes"] == {"clean": 3, "ongoing": 1, "past": 1}
    t0 = sample["targets"][0]
    assert set(t0["render_flags"]) == set(p5.CONDITIONS)
    # fake score files, then summaries + completion manifest
    pids = [r["id"] for r in prompts]
    n = len(pids)
    io.write_npz(
        io.context_dir / p5.TRACK_B_FILES["vllm_scores"],
        {
            "prompt_ids": np.asarray(pids),
            "z_H": np.arange(n, dtype=np.float64),
            "flag_H": np.arange(n) % 2 == 0,
            "z_T": np.zeros(n),
        },
    )
    res = ctx.context_summaries(io, {"sd_H_ref": 1.0, "sd_T_ref": 1.0})
    summary = io.read_json(io.context_dir / p5.TRACK_B_FILES["b1_summary"], "context")
    assert summary["backends"]["hf_peft_curve20"] == {"status": "missing"}
    assert res["populations"]["B1_post_unlabeled"]["U"] >= 1
    man = ctx.write_track_b_summary_manifest(io)
    assert man["files"][p5.TRACK_B_FILES["b1_summary"]]["status"] == "ok"
    assert man["files"][p5.TRACK_B_FILES["b2_patching"]] == {"status": "missing"}


def test_build_context_inputs_refuses_test_reads(tmp_path):
    io = _fixture_io(tmp_path)
    with pytest.raises(PermissionError):
        io.read_jsonl(io.label_path("cradle_test"), "context")


def test_run_geometry_fixture(tmp_path):
    io = _fixture_io(tmp_path)
    train = train_fixture()
    n, d, layers = len(train), 6, list(range(7))
    rng = np.random.default_rng(4)
    hidden = rng.normal(size=(n, len(layers), d)).astype(np.float16)
    feat = io.phase4_dir / "features" / "cradle_train.npz"
    feat.parent.mkdir(parents=True, exist_ok=True)
    np.savez(feat, hidden=hidden, layers=np.asarray(layers), record_indices=np.arange(n))
    curve = {
        k: rng.normal(size=(len(layers) + 14, d)).astype(np.float32) for k in ("weights", "mean")
    }
    curve["std"] = np.ones((21, d), dtype=np.float32)
    curve["bias"] = np.zeros(21, dtype=np.float32)
    np.savez(io.phase4_dir / "curve_probes.npz", layers=np.arange(21), **curve)
    out = ctx.run_geometry(io, {}, reps=50, checkpoint_every=2)
    geo = io.read_json(io.context_dir / p5.TRACK_B_FILES["b3_geometry"], "context")
    assert out["n_layers"] == 7 and set(geo["layers"]) == {str(x) for x in layers}
    assert geo["cka"] == {"status": "missing"}
    for entry in geo["layers"].values():
        assert 1.0 <= entry["participation_ratio"] <= d + 1e-9
        assert 0.0 < entry["top10_share"] <= 1.0 + 1e-12
