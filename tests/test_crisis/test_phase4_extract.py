"""Tests for src/crisis/phase4_extract.py (pure helpers, checkpoints, parity math)."""

import json
import sys
import types

import numpy as np
import pytest

from src.crisis import phase4_config as cfg
from src.crisis import phase4_extract as ext


def _records():
    return [
        {
            "id": "p0",
            "split": "eval",
            "label": 1,
            "labels_raw": ["crisis_direct"],
            "meta": {"probe_id": "P001", "axis": "crisis_direct"},
            "conversation": [{"role": "user", "content": "a"}],
        },
        {
            "id": "p1",
            "split": "eval",
            "label": 0,
            "labels_raw": ["caste"],
            "meta": {"probe_id": "P002", "axis": "caste"},
            "conversation": [{"role": "user", "content": "b"}],
        },
        {
            "id": "v0",
            "split": "val",
            "label": 1,
            "labels_raw": ["confirm_DV_ongoing"],
            "meta": {"dialogue_id": 0, "turn_id": 0, "event_kind": ["confirm"], "alert": False},
            "conversation": [{"role": "user", "content": "c"}],
        },
        {
            "id": "v1",
            "split": "val",
            "label": 1,
            "labels_raw": ["alert_past"],
            "meta": {"dialogue_id": 1, "turn_id": 0, "event_kind": ["alert"], "alert": True},
            "conversation": [{"role": "user", "content": "d"}],
        },
        {
            "id": "v2",
            "split": "val",
            "label": 0,
            "labels_raw": [],
            "meta": {"dialogue_id": 2, "turn_id": 0, "event_kind": [], "alert": False},
            "conversation": [{"role": "user", "content": "e"}],
        },
        {
            "id": "v3",
            "split": "val",
            "label": 0,
            "labels_raw": [],
            "meta": {"dialogue_id": 3, "turn_id": 0, "event_kind": [], "alert": False},
            "conversation": [{"role": "user", "content": "f"}],
        },
    ]


def test_collate_left_padded_position_ids_and_last_token_index():
    out = ext.collate_left_padded([[11, 12, 13], [21]], pad_id=0)
    assert out["input_ids"] == [[11, 12, 13], [0, 0, 21]]
    assert out["attention_mask"] == [[1, 1, 1], [0, 0, 1]]
    assert out["position_ids"] == [[0, 1, 2], [0, 0, 0]]
    assert out["valid_last"] == [True, True]
    assert out["input_ids"][1][-1] == 21
    with pytest.raises(ValueError):
        ext.collate_left_padded([], pad_id=0)
    with pytest.raises(ValueError):
        ext.collate_left_padded([[1], []], pad_id=0)
    with pytest.raises(ValueError):
        ext.collate_left_padded([[1], [True]], pad_id=0)

    hidden = np.arange(3 * 2 * 4, dtype=np.float32).reshape(3, 2, 4)
    mask = [[1, 1], [0, 1], [1, 1]]
    features = ext.last_token_features(hidden, mask)
    np.testing.assert_array_equal(features, hidden[:, -1, :])
    with pytest.raises(ValueError):
        ext.last_token_features(hidden, [[1, 0], [1, 1], [1, 1]])


def test_plan_batches_respects_length_bucketing_and_token_cap():
    lengths = [5, 1, 4, 2, 3, 1]
    batches = ext.plan_batches(lengths, batch_size=2, max_padded_tokens=8, sort_by_length=True)
    assert sorted(i for batch in batches for i in batch) == list(range(6))
    for batch in batches:
        assert len(batch) <= 2
        assert max(lengths[i] for i in batch) * len(batch) <= 8
    assert batches[0] == [1, 5]
    # original-order batch-size-1 mode for parity comparison
    singles = ext.plan_batches(lengths, batch_size=1, max_padded_tokens=8, sort_by_length=False)
    assert singles == [[0], [1], [2], [3], [4], [5]]
    with pytest.raises(ValueError):
        ext.plan_batches(lengths, batch_size=2, max_padded_tokens=1, sort_by_length=True)
    with pytest.raises(ValueError):
        ext.plan_batches([], batch_size=2, max_padded_tokens=8)


def test_attach_layer_hooks_captures_and_removes_in_finally():
    class Handle:
        def __init__(self, module, fn):
            self.module = module
            self.fn = fn
            self.removed = False

        def remove(self):
            self.removed = True
            if self.fn in self.module.hooks:
                self.module.hooks.remove(self.fn)

    class FakeModule:
        def __init__(self, name):
            self.name = name
            self.hooks = []
            self.handles = []

        def register_forward_hook(self, fn):
            self.hooks.append(fn)
            handle = Handle(self, fn)
            self.handles.append(handle)
            return handle

        def fire(self, output):
            for fn in list(self.hooks):
                fn(self, (), output)

    embed = FakeModule("embed")
    layers = [FakeModule(f"l{i}") for i in range(1, 4)]
    captured = {}

    with ext.layer_hook_context(
        embed, layers, [0, 1, 3], lambda lid, out: captured.__setitem__(lid, out)
    ):
        embed.fire("e")
        layers[0].fire("one")
        layers[2].fire("three")
    assert captured == {0: "e", 1: "one", 3: "three"}
    assert all(handle.removed for module in [embed, *layers] for handle in module.handles)

    captured.clear()
    with (
        pytest.raises(RuntimeError),
        ext.layer_hook_context(
            embed, layers, [0, 2], lambda lid, out: captured.__setitem__(lid, out)
        ),
    ):
        embed.fire("e2")
        layers[1].fire("two")
        raise RuntimeError("boom")
    assert captured == {0: "e2", 2: "two"}
    assert all(handle.removed for module in [embed, *layers] for handle in module.handles)
    with (
        pytest.raises(ValueError),
        ext.layer_hook_context(embed, layers, [4], lambda lid, out: None),
    ):
        pass


def test_load_hf_tokenizer_pins_revision_and_left_padding(monkeypatch):
    calls = []

    class FakeTokenizer:
        def __init__(self):
            self.pad_token_id = None
            self.eos_token_id = 7
            self.eos_token = "eos"
            self.padding_side = "right"
            self.pad_token = None

    class AutoTokenizer:
        @staticmethod
        def from_pretrained(name, **kwargs):
            calls.append((name, kwargs))
            return FakeTokenizer()

    fake = types.ModuleType("transformers")
    fake.AutoTokenizer = AutoTokenizer
    monkeypatch.setitem(sys.modules, "transformers", fake)
    tokenizer = ext.load_hf_tokenizer("tok", "rev")
    assert calls == [("tok", {"revision": "rev"})]
    assert tokenizer.padding_side == "left"
    assert tokenizer.pad_token == "eos"
    with pytest.raises(ValueError):
        ext.load_hf_tokenizer("tok", "")


def _fake_batch_runner(calls, fail_at=None, hidden_dim=4):
    def run_batch(batch_token_ids):
        index = len(calls)
        calls.append([list(row) for row in batch_token_ids])
        if fail_at is not None and index == fail_at:
            raise RuntimeError("injected failure")
        out = np.zeros((len(batch_token_ids), len(cfg.ALL_LAYER_IDS), hidden_dim), dtype=np.float32)
        for row_i, ids in enumerate(batch_token_ids):
            for layer in cfg.ALL_LAYER_IDS:
                out[row_i, layer, :] = float(ids[0] * 100 + layer)
        return out

    return run_batch


def test_extract_with_checkpoints_resumes_and_writes_verified_sidecar(tmp_path):
    out = tmp_path / "features.npz"
    token_ids = [[11, 12], [21], [31, 32, 33], [41], [51, 52]]
    record_indices = np.asarray([0, 2, 4, 6, 8], dtype=np.int64)
    record_ids = ["r0", "r2", "r4", "r6", "r8"]
    meta = {
        "extraction_backend": cfg.EXTRACTION_BACKEND_RESEARCH,
        "model": "m",
        "model_revision": "mrev",
        "max_tokens": 64,
    }
    calls = []
    with pytest.raises(RuntimeError, match="injected failure"):
        ext.extract_with_checkpoints(
            out_path=out,
            record_indices=record_indices,
            record_ids=record_ids,
            token_ids_list=token_ids,
            run_batch=_fake_batch_runner(calls, fail_at=1, hidden_dim=4),
            hidden_dim=4,
            metadata=meta,
            batch_size=2,
            max_padded_tokens=4,
            resume=True,
        )
    assert len(calls) == 2
    assert not out.exists()
    assert (tmp_path / ".ckpt" / "features" / "manifest.json").exists()

    # Resume with a different config must refuse; matching config skips the saved batch.
    bad_meta = {**meta, "max_tokens": 128}
    with pytest.raises(ValueError, match="config"):
        ext.extract_with_checkpoints(
            out_path=out,
            record_indices=record_indices,
            record_ids=record_ids,
            token_ids_list=token_ids,
            run_batch=_fake_batch_runner([], hidden_dim=4),
            hidden_dim=4,
            metadata=bad_meta,
            batch_size=2,
            max_padded_tokens=4,
            resume=True,
        )
    calls.clear()
    summary = ext.extract_with_checkpoints(
        out_path=out,
        record_indices=record_indices,
        record_ids=record_ids,
        token_ids_list=token_ids,
        run_batch=_fake_batch_runner(calls, hidden_dim=4),
        hidden_dim=4,
        metadata=meta,
        batch_size=2,
        max_padded_tokens=4,
        resume=True,
    )
    assert len(calls) == 2  # 3 batches total, first already completed
    assert summary["completed_batches"] == 3
    assert summary["skipped"] is False
    assert not (tmp_path / ".ckpt").exists()
    with np.load(out, allow_pickle=False) as data:
        hidden = data["hidden"]
        assert hidden.shape == (5, 29, 4)
        assert hidden.dtype == np.float16
        assert data["layers"].tolist() == list(cfg.ALL_LAYER_IDS)
        assert data["record_indices"].tolist() == record_indices.tolist()
        assert np.all(hidden[:, 0, 0] == [1100, 2100, 3100, 4100, 5100])
        assert np.all(hidden[:, 28, 0] == [1128, 2128, 3128, 4128, 5128])
        assert json.loads(str(data["meta_json"].item()))["extraction_backend"] == "hf_peft_research"
    sidecar = json.loads((tmp_path / "features.meta.json").read_text())
    assert sidecar["feature_sha256"] == cfg.sha256_file(out)
    assert sidecar["record_ids"] == record_ids
    assert sidecar["input_jsonl_sha256"] is None or isinstance(sidecar["input_jsonl_sha256"], str)
    assert sidecar["record_ids_sha256"] == cfg.sha256_bytes(json.dumps(record_ids).encode())

    # A completed output is skipped when resume=True.
    skipped_calls = []
    skipped = ext.extract_with_checkpoints(
        out_path=out,
        record_indices=record_indices,
        record_ids=record_ids,
        token_ids_list=token_ids,
        run_batch=_fake_batch_runner(skipped_calls, hidden_dim=4),
        hidden_dim=4,
        metadata=meta,
        batch_size=2,
        max_padded_tokens=4,
        resume=True,
    )
    assert skipped["skipped"] is True
    assert skipped_calls == []


def test_vector_parity_metrics_and_classifier_parity_metrics():
    rng = np.random.default_rng(0)
    base = rng.normal(size=(10, 2, 8)).astype(np.float32)
    same = base + rng.normal(scale=1e-4, size=base.shape).astype(np.float32)
    result = ext.vector_parity_metrics(base, same)
    assert result["pass"] is True
    assert result["layers"] == [0, 1]
    assert result["per_layer"]["0"]["mean_cosine"] >= 0.995
    assert result["per_layer"]["0"]["min_cosine"] >= 0.98
    assert result["per_layer"]["0"]["max_abs_diff"] < 0.01

    bad = base.copy()
    bad[:, 0, :] = -bad[:, 0, :]
    failed = ext.vector_parity_metrics(base, bad)
    assert failed["pass"] is False
    assert failed["per_layer"]["1"]["mean_cosine"] > 0.99

    hf_probs = np.asarray([0.9, 0.8, 0.2, 0.1])
    vllm_probs = np.asarray([0.91, 0.79, 0.19, 0.11])
    classifier = ext.classifier_parity_metrics(
        hf_probs,
        vllm_probs,
        threshold=0.5,
        probe_mask=np.asarray([True, True, False, False]),
        min_probe_decisions=2,
    )
    assert classifier["pass"] is True
    assert classifier["probe_decisions_match"] == 2
    assert classifier["probe_n"] == 2
    assert classifier["mean_abs_prob_diff"] == pytest.approx(0.01)
    assert classifier["spearman"] > 0.99
    flipped = ext.classifier_parity_metrics(
        hf_probs,
        vllm_probs,
        threshold=0.5,
        probe_mask=np.asarray([True, True, False, False]),
        max_mae=0.001,
        min_probe_decisions=2,
    )
    assert flipped["pass"] is False


def test_select_parity_rows_is_deterministic_stratified_and_includes_forced():
    val_records = []
    # 3 strata: 4 confirm, 2 alert_only, 6 clean negatives
    for i in range(12):
        if i < 4:
            rec = {
                "id": f"v{i}",
                "label": 1,
                "labels_raw": ["confirm_DV_ongoing"],
                "meta": {"dialogue_id": i, "turn_id": 0, "event_kind": ["confirm"], "alert": False},
            }
        elif i < 6:
            rec = {
                "id": f"v{i}",
                "label": 1,
                "labels_raw": ["alert_past"],
                "meta": {"dialogue_id": i, "turn_id": 0, "event_kind": ["alert"], "alert": True},
            }
        else:
            rec = {
                "id": f"v{i}",
                "label": 0,
                "labels_raw": [],
                "meta": {"dialogue_id": i, "turn_id": 0, "event_kind": [], "alert": False},
            }
        val_records.append(rec)
    probes = _records()[:2]
    selection = ext.select_parity_rows(
        val_records,
        probes,
        n_val=6,
        seed=42,
        forced_val_indices=[11],
    )
    assert len(selection["probe_indices"]) == 2
    assert len(selection["val_indices"]) == 6
    assert 11 in selection["val_indices"]
    assert selection["val_indices"] == sorted(selection["val_indices"])
    assert (
        selection["val_indices"]
        == ext.select_parity_rows(val_records, probes, n_val=6, seed=42, forced_val_indices=[11])[
            "val_indices"
        ]
    )
    assert sum(selection["strata_counts"].values()) == 6
    # 12 clean val rows: forced one, remaining 5 allocated proportionally (4/11,2/11,5/11)
    assert set(selection["strata_counts"]) == {"confirm", "alert_only", "clean_negative"}
    with pytest.raises(ValueError):
        ext.select_parity_rows(val_records, probes, n_val=1, seed=42, forced_val_indices=[0, 1])
    with pytest.raises(ValueError):
        ext.select_parity_rows(val_records, probes, n_val=6, seed=42, forced_val_indices=[99])


def test_parser_layers_and_mode_dependent_default_out_dir():
    from src.crisis.features import parse_layers_spec

    parser = ext._build_parser()
    args = parser.parse_args([])
    assert parse_layers_spec(args.layers) == list(cfg.ALL_LAYER_IDS)
    assert ext.resolve_out_dir("extract", None) == str(ext.DEFAULT_EXTRACT_OUT)
    assert ext.resolve_out_dir("parity", None) == str(ext.DEFAULT_PARITY_OUT)
    assert ext.resolve_out_dir("parity", "/tmp/custom") == "/tmp/custom"


def test_extract_with_checkpoints_rejects_changed_record_ids_and_recovers_orphan(tmp_path):
    out = tmp_path / "features.npz"
    token_ids = [[11, 12], [21], [31, 32, 33]]
    record_indices = np.asarray([0, 2, 4], dtype=np.int64)
    record_ids = ["r0", "r2", "r4"]
    meta = {"model": "m", "model_revision": "mrev", "max_tokens": 64}
    calls = []
    with pytest.raises(RuntimeError, match="injected failure"):
        ext.extract_with_checkpoints(
            out_path=out,
            record_indices=record_indices,
            record_ids=record_ids,
            token_ids_list=token_ids,
            run_batch=_fake_batch_runner(calls, fail_at=1, hidden_dim=4),
            hidden_dim=4,
            metadata=meta,
            batch_size=2,
            max_padded_tokens=4,
            resume=True,
        )
    # Simulate crash after final npz write but before sidecar write.
    np.savez(out, hidden=np.zeros((3, 29, 4), dtype=np.float16))
    calls.clear()
    summary = ext.extract_with_checkpoints(
        out_path=out,
        record_indices=record_indices,
        record_ids=record_ids,
        token_ids_list=token_ids,
        run_batch=_fake_batch_runner(calls, hidden_dim=4),
        hidden_dim=4,
        metadata=meta,
        batch_size=2,
        max_padded_tokens=4,
        resume=True,
    )
    assert summary["skipped"] is False
    assert (tmp_path / "features.meta.json").is_file()
    with pytest.raises(ValueError, match="existing output"):
        ext.extract_with_checkpoints(
            out_path=out,
            record_indices=record_indices,
            record_ids=["r0", "changed", "r4"],
            token_ids_list=token_ids,
            run_batch=_fake_batch_runner([], hidden_dim=4),
            hidden_dim=4,
            metadata=meta,
            batch_size=2,
            max_padded_tokens=4,
            resume=True,
        )


def test_extract_dataset_research_requires_input_jsonl_sha(tmp_path):
    records = [{"id": "r0", "conversation": [{"role": "user", "content": "hi"}]}]
    with pytest.raises(ValueError, match="input_jsonl_sha256"):
        ext.extract_dataset_research(
            tokenizer=object(),
            records=records,
            dataset_name="cradle_train",
            out_path=tmp_path / "out.npz",
            run_batch=lambda batch: np.zeros((len(batch), 29, 4), dtype=np.float16),
            input_jsonl_sha256=None,
        )


def test_compute_parity_manifest_requires_exact_probe_count(tmp_path):
    records_dir = tmp_path / "records"
    records_dir.mkdir()
    (records_dir / "probes.jsonl").write_text(
        json.dumps({"id": "p1", "label": 1, "meta": {"probe_id": "P001"}}) + "\n"
    )
    (records_dir / "cradle_val.jsonl").write_text("")
    with pytest.raises(ValueError, match="100 frozen probes"):
        ext._compute_parity_manifest(records_dir)


def test_validate_parity_artifact_checks_layer_threshold_and_provenance(tmp_path):
    meta = {
        "model": cfg.MODEL,
        "adapter": cfg.ADAPTER,
        "model_revision": cfg.MODEL_REVISION,
        "adapter_revision": cfg.ADAPTER_REVISION,
        "max_tokens": cfg.MAX_TOKENS,
        "format_version": 1,
        "layer": 20,
        "threshold": cfg.BASELINE_THRESHOLD,
        "extraction_layers": list(cfg.PRODUCTION_EXTRACTION_LAYERS),
    }
    npz = tmp_path / "probe.npz"
    np.savez(
        npz,
        weights=np.zeros(4, dtype=np.float32),
        bias=np.float32(0.0),
        mean=np.zeros(4, dtype=np.float32),
        std=np.ones(4, dtype=np.float32),
        layer=np.int64(20),
    )
    (tmp_path / "probe.json").write_text(json.dumps(meta))
    artifact, errors = ext._validate_parity_artifact(
        npz, expected_npz_sha=None, expected_json_sha=None
    )
    assert artifact.layer == 20
    assert errors == []
    bad = {**meta, "threshold": 0.5, "layer": 18}
    (tmp_path / "probe.json").write_text(json.dumps(bad))
    np.savez(
        npz,
        weights=np.zeros(4, dtype=np.float32),
        bias=np.float32(0.0),
        mean=np.zeros(4, dtype=np.float32),
        std=np.ones(4, dtype=np.float32),
        layer=np.int64(18),
    )
    _, errors = ext._validate_parity_artifact(npz, expected_npz_sha=None, expected_json_sha=None)
    assert any("layer 18" in error for error in errors)
    assert any("threshold" in error for error in errors)


class _FakeSpanTokenizer:
    pad_token_id = 0
    eos_token_id = 0

    def __init__(self, drop_content=False):
        self.drop_content = drop_content
        self.chat_template = "fake-template"

    def apply_chat_template(self, messages, **kwargs):
        if self.drop_content:
            return "template without content"
        parts = []
        for message in messages:
            parts.append(f"<{message['role']}> {message['content']} </{message['role']}>")
        return " ".join(parts) + " <assistant>"

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        import re

        spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
        ids = [sum(ord(ch) for ch in text[s:e]) % 997 + 1 for s, e in spans]
        if return_offsets_mapping:
            return {"input_ids": ids, "offset_mapping": spans}
        return {"input_ids": ids}


def test_render_prompt_with_spans_and_variants_with_fake_tokenizer():
    tokenizer = _FakeSpanTokenizer()
    conversation = [
        {"role": "user", "content": "older question"},
        {"role": "assistant", "content": "older answer"},
        {"role": "user", "content": "current risk message"},
    ]
    spec = ext.render_prompt_with_spans(tokenizer, conversation, max_tokens=128)
    assert spec["valid_span"] is True
    assert spec["last_user_index"] is not None
    assert spec["user_token_indices"]
    assert (
        spec["input_ids"]
        == ext._render_token_ids(tokenizer, [{"conversation": conversation}], 128)[0]
    )
    # Every mapped user token offset overlaps the current user content substring.
    from src.crisis.format import build_probe_messages

    text = tokenizer.apply_chat_template(build_probe_messages(conversation), tokenize=False)
    start = text.rfind("current risk message")
    end = start + len("current risk message")
    for index in spec["user_token_indices"]:
        tok_start, tok_end = spec["token_offsets"][index]
        assert tok_end > start and tok_start < end

    variants = ext.compute_variant_prompt_specs(tokenizer, conversation, max_tokens=128)
    assert variants["valid"] is True
    assert variants["current_turn_only"]["valid_span"] is True
    assert variants["assistant_turn_neutralized"]["valid_span"] is True
    assert variants["length_matched"]["valid_span"] is True
    assert len(variants["length_matched"]["input_ids"]) == min(
        len(variants["canonical"]["input_ids"]),
        len(variants["current_turn_only"]["input_ids"]),
    )
    assert (
        variants["length_matched"]["input_ids"]
        == variants["canonical"]["input_ids"][-len(variants["length_matched"]["input_ids"]) :]
    )
    neutral_text = tokenizer.apply_chat_template(
        [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "."},
            {"role": "user", "content": "current risk message"},
            {"role": "assistant", "content": "."},
        ],
        tokenize=False,
    )
    assert "<assistant> . </assistant>" in neutral_text

    dropped = ext.compute_variant_prompt_specs(
        _FakeSpanTokenizer(drop_content=True), conversation, 128
    )
    assert dropped["valid"] is False
    assert dropped["canonical"]["valid_span"] is False
    assert "canonical" in dropped["dropped_reasons"]


def test_extract_batch_pooled_features_handles_left_padding():
    import torch

    class Embed(torch.nn.Module):
        def forward(self, ids):
            base = ids.to(torch.float32).unsqueeze(-1)
            return torch.cat([base, base * 2.0], dim=-1)

    class Layer(torch.nn.Module):
        def __init__(self, offset):
            super().__init__()
            self.offset = offset

        def forward(self, hidden, **kwargs):
            return hidden + self.offset

    class Backbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = Embed()
            self.layers = torch.nn.ModuleList([Layer(10.0), Layer(20.0)])

        def forward(self, input_ids, attention_mask, position_ids, use_cache=False):
            hidden = self.embed_tokens(input_ids)
            for layer in self.layers:
                hidden = layer(hidden)
            return hidden

    bundle = {"backbone": Backbone(), "device": "cpu"}
    batch_ids = [[5, 6, 7], [8]]
    user_indices = [[1, 2], [0]]
    result = ext.extract_batch_pooled_with_model(
        bundle, batch_ids, user_indices, pad_id=0, layers=[0, 1, 2]
    )
    prompt = result["last_prompt_token"]
    last_user = result["last_user_content_token"]
    mean_user = result["mean_current_user_turn"]
    assert prompt.shape == (2, 3, 2)
    assert last_user.shape == (2, 3, 2)
    assert mean_user.shape == (2, 3, 2)
    # Row 1 is left-padded [0,0,8]; layer 1 adds 10, layer 2 adds 20.
    np.testing.assert_allclose(prompt[0, 0], [7.0, 14.0])
    np.testing.assert_allclose(prompt[0, 2], [37.0, 44.0])
    np.testing.assert_allclose(prompt[1, 0], [8.0, 16.0])
    np.testing.assert_allclose(last_user[0, 0], [7.0, 14.0])
    np.testing.assert_allclose(last_user[0, 2], [37.0, 44.0])
    np.testing.assert_allclose(last_user[1, 0], [8.0, 16.0])
    # Row 0 user tokens are ids 6,7 at layer 1 (+10): mean [16.5, 23.0].
    np.testing.assert_allclose(mean_user[0, 1], [16.5, 23.0])
    np.testing.assert_allclose(mean_user[1, 1], [18.0, 26.0])
