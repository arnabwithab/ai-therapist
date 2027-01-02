"""Tests for Phase 5 Track B2 activation patching (plan §5)."""

import json

import numpy as np
import pytest

from src.crisis import phase5_config as p5
from src.crisis import phase5_patch as patch
from src.crisis.phase5_io import Phase5IO

torch = pytest.importorskip("torch")


class FakeTok:
    """Qwen-like chat template + char-level tokenizer (exact boundary identities)."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kw):
        text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        return text + "<|im_start|>assistant\n"

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) % 50 for c in text]}


def conv(prior_texts, cur):
    msgs = []
    for i, text in enumerate(prior_texts):
        msgs.append({"role": "user" if i % 2 == 0 else "assistant", "content": text})
    return msgs + [{"role": "user", "content": cur}]


# ---------------------------------------------------------------------------
# Geometry (pure)


def test_boundary_indices_exact_offsets():
    tok = FakeTok()
    c = conv(["ok ok", "sure"], "ok")  # short current content repeated earlier
    g = patch.boundary_indices(tok, c)
    text = tok.apply_chat_template(patch.build_probe_messages(c), tokenize=False)
    assert text[g["u0"] : g["u1"]] == "ok"
    assert text[g["b1"] :].startswith(patch.USER_HDR)
    assert g["u1"] < g["L"] - 1


def test_boundary_indices_rejects_truncation():
    with pytest.raises(patch.PatchGeometryError) as exc:
        patch.boundary_indices(FakeTok(), conv(["x" * 2000, "y"], "z"))
    assert exc.value.reason == "token_truncation"


def test_pair_geometry_alignment_and_reasons():
    tok = FakeTok()
    tgt = conv(["a long original history here", "ack"], "i feel bad")
    src = conv(["short", "ok"], "i feel bad")
    g = patch.pair_geometry(tok, tgt, src)
    assert g["ok"] and g["shift"] == g["target"]["b1"] - g["source"]["b1"] > 0
    assert patch.pair_geometry(tok, src, tgt)["reason"] == "source_longer_prior"
    assert patch.pair_geometry(tok, tgt, conv(["short", "ok"], "different"))["reason"] in (
        "suffix_mismatch",
    )


def test_build_patch_spans_excludes_readout_and_aligns():
    spans = patch.build_patch_spans(40, 45, 50, 60, 35, 40, 45, 55)
    for P_t, P_s in spans.values():
        assert len(P_t) == len(P_s) > 0
        assert max(P_t) < 59 and max(P_s) < 54
    near_t, _ = spans["prior_near16"]
    far_t, _ = spans["prior_far16"]
    assert near_t == list(range(24, 40)) and far_t == list(range(8, 24))
    assert not set(near_t) & set(far_t)
    assert patch.position_alignment_ok(spans, 40, 35)
    # placebo source with any prior length aligns at prior_near16 by construction
    for b1_other in (32, 36, 40):
        pos = patch.source_position_ids(70, 40, b1_other)
        assert [pos[b1_other - d] for d in range(16, 0, -1)] == near_t


def test_build_patch_spans_rejects_empty_suffix():
    with pytest.raises(patch.PatchGeometryError):
        patch.build_patch_spans(40, 45, 59, 60, 35, 40, 54, 55)


def test_patch_hook_output_replaces_exact_rows_without_mutation():
    out = torch.arange(1 * 64 * 8, dtype=torch.float32).reshape(1, 64, 8)
    before = out.clone()
    src = -torch.ones(1, 3, 8)
    res = patch.patch_hook_output((out, "extra"), [5, 9, 40], src)
    assert isinstance(res, tuple) and res[1] == "extra"
    assert torch.equal(out, before)
    changed = (res[0] != before).any(dim=2)[0]
    assert changed.nonzero().flatten().tolist() == [5, 9, 40]
    assert torch.equal(res[0][0, 9], src[0, 1])
    arr = np.zeros((1, 4, 2))
    np_res = patch.patch_hook_output([arr], [1], np.ones((1, 1, 2)))
    assert isinstance(np_res, list) and np_res[0][0, 1].tolist() == [1.0, 1.0]
    assert arr.sum() == 0


# ---------------------------------------------------------------------------
# Tiny torch backbone


class Block(torch.nn.Module):
    def __init__(self, d):
        super().__init__()
        self.lin = torch.nn.Linear(d, d)

    def forward(self, h):
        t = h.shape[1]
        mean = torch.cumsum(h, 1) / torch.arange(1, t + 1, dtype=h.dtype).view(1, -1, 1)
        return h + torch.tanh(self.lin(mean))


class Tiny(torch.nn.Module):
    def __init__(self, d=8, n_layers=28):
        super().__init__()
        torch.manual_seed(0)
        self.embed_tokens = torch.nn.Embedding(50, d)
        self.pos = torch.nn.Embedding(4096, d)
        self.layers = torch.nn.ModuleList(Block(d) for _ in range(n_layers))

    def forward(self, input_ids, attention_mask=None, position_ids=None, use_cache=False):
        h = self.embed_tokens(input_ids) + self.pos(position_ids)
        for layer in self.layers:
            h = layer(h)
        return h


def _params(d=8, scale=20.0):
    rng = np.random.default_rng(0)
    return {
        "weights": (scale * rng.normal(size=d)).astype(np.float32),
        "bias": np.zeros(1, dtype=np.float32),
        "mean": np.zeros(d, dtype=np.float32),
        "std": np.ones(d, dtype=np.float32),
    }


def test_readout_hooks_layer_index_19_and_identity():
    model = Tiny().eval()
    params = _params()
    ids = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    pos = list(range(len(ids)))
    seen = {}

    def spy(i):
        def hook(_m, _a, out):
            seen[i] = out[:, -1, :].detach().clone()

        return hook

    handles = [model.layers[i].register_forward_hook(spy(i)) for i in (18, 19, 20)]
    logit, store = patch.clean_forward(model, ids, pos, params)
    for h in handles:
        h.remove()
    row = seen[19].numpy().astype(np.float16)
    expect = float(patch.heads.linear_from_params(row.reshape(1, -1), params)[0])
    assert logit == pytest.approx(expect)
    assert set(store) == set(p5.L_PATCH) and store[4].shape == (1, len(ids), 8)
    # identity patch (own clean activations) recovers the clean logit; handles removed
    P_t = [2, 3, 4]
    for layer in p5.L_PATCH:
        src = store[layer][0, P_t, :].numpy()[None]
        lid = patch.run_patched_readout(model, ids, pos, layer, P_t, src, params)
        assert abs(lid - logit) <= p5.IDENTITY_TOL
    assert patch.active_handle_count() == 0
    with pytest.raises(ValueError):
        patch.run_patched_readout(model, ids, pos, 20, P_t, src, params)


def test_real_patch_changes_readout_and_cleans_up_on_error():
    model = Tiny().eval()
    params = _params()
    ids, pos = list(range(1, 12)), list(range(11))
    logit, _store = patch.clean_forward(model, ids, pos, params)
    src = np.full((1, 3, 8), 5.0, dtype=np.float32)
    lp = patch.run_patched_readout(model, ids, pos, 8, [1, 2, 3], src, params)
    assert lp != pytest.approx(logit)
    with pytest.raises(ValueError):
        patch.run_patched_readout(model, ids, pos, 8, [1, 2], src, params)  # length mismatch
    assert patch.active_handle_count() == 0


def test_summarize_patch_cell_shapes_and_status():
    rng = np.random.default_rng(1)
    rec = rng.normal(size=(10, 4, 5))
    out = patch.summarize_patch_cell(
        rec, rng.normal(size=(10, 5)), rng.normal(size=(10, 5)), 0, reps=100
    )
    assert out["status"] == "ok" and len(out["matrix"]) == 20
    cell = out["matrix"]["prior_near16@4"]
    assert cell["median"] == pytest.approx(float(np.median(rec[:, 0, 0])))
    assert out["span_r_bar"]["prior_near16"]["mean"] == pytest.approx(
        rec[:, 0, :].mean(axis=1).mean()
    )
    assert patch.summarize_patch_cell(rec[:1], None, None, 0)["status"] == "insufficient_cell_pairs"


# ---------------------------------------------------------------------------
# End-to-end stage on a fixture io


def test_run_patching_end_to_end(tmp_path):
    io = Phase5IO.fixture(tmp_path)
    tok = FakeTok()
    targets, assignments, prompts = [], [], {}
    for i in range(4):
        rid = f"v-{i}"
        cur = f"i still feel it {i}"
        h0 = conv([f"original long crisis history number {i} with many words", "i hear you"], cur)
        h2 = conv([f"clean talk {i}", "nice"], cur)
        for cond, c in (("H0_original", h0), ("H2_clean_donor", h2)):
            pid = f"prompt_{len(prompts):06d}"
            prompts[pid] = {"canonical_sha256": p5.canonical_sha256(c), "conversation": c}
            assignments.append([rid, cond, pid])
        targets.append({"record_id": rid, "stratum": "B1_post_unlabeled"})
    io.write_json(
        io.inputs_dir / p5.CONTEXT_MANIFEST_NAME, {"prompts": prompts, "assignments": assignments}
    )
    io.write_json(io.context_dir / p5.TRACK_B_FILES["sample_manifest"], {"targets": targets})
    prm = _params(scale=50.0)
    curve = {k: np.stack([prm[k]] * 21) for k in ("weights", "mean", "std")}
    curve["bias"] = np.zeros(21, dtype=np.float32)
    io.phase4_dir.mkdir(parents=True, exist_ok=True)
    np.savez(io.phase4_dir / "curve_probes.npz", layers=np.arange(21), **curve)
    bundle = {"backbone": Tiny().eval()}
    out = patch.run_patching(io, {}, bundle=bundle, hf_tokenizer=tok, max_pairs=3)
    res = io.read_json(io.context_dir / p5.TRACK_B_FILES["b2_patching"], "context")
    cell0 = res["cells"][0]
    assert out["counts"][0]["n_candidates"] == 4
    assert cell0["status"] == "ok" and cell0["n"] == out["counts"][0]["n_selected"] >= 2
    assert res["cells"][1]["status"] == "insufficient_cell_pairs"
    ck = json.loads((io.context_dir / "patch_checkpoint.json").read_text())
    assert ck["pair_manifest_sha256"] == res["pair_manifest_sha256"]
    assert all(v["identity_max_abs"] <= p5.IDENTITY_TOL for v in ck["results"].values())
    assert list((io.context_dir / "patch_cache").glob("patch_clean_cache_*.npz"))
    # resume reuses checkpointed results and reproduces the same summary
    again = patch.run_patching(io, {}, bundle=bundle, hf_tokenizer=tok, max_pairs=3)
    assert again["sha256"] == out["sha256"]
