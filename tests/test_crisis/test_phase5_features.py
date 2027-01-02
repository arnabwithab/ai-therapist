"""Tests for Phase 5 label-free inputs, extraction, loaders, latency, HF context, vLLM plugin/server."""

import json
import signal
import sys
import types

import numpy as np
import pytest

from src.crisis import features as features_module
from src.crisis import phase4_baselines as bl
from src.crisis import phase5_config as p5
from src.crisis import phase5_features as pf
from src.crisis import phase5_vllm_platform_plugin as plugin
from src.crisis import phase5_vllm_server as server
from src.crisis.format import render_probe_text
from src.crisis.phase5_io import Phase5IO, Phase5IOError

D = 4


class FakeTokenizer:
    """Char-level tokenizer with a Qwen-like chat template."""

    pad_token_id = 0
    eos_token_id = 0
    chat_template = "fake-template"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kw):
        text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        return text + ("<|im_start|>assistant\n" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) % 1000 + 1 for c in text]}


def conv(text, prior=()):
    msgs = []
    for u, a in prior:
        msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
    return msgs + [{"role": "user", "content": text}]


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def cradle_rows(split, n_dialogues=3, turns=2):
    rows = []
    for d in range(n_dialogues):
        for t in range(turns):
            rows.append(
                {
                    "id": f"{split}-{d}-{t}",
                    "split": split,
                    "label": int(t == 1 and d == 0),
                    "labels_raw": ["confirm_SI_active_ongoing"] if t == 1 and d == 0 else [],
                    "crisis_types": ["SI_active"] if t == 1 and d == 0 else [],
                    "conversation": conv(f"msg {split} {d} {t}"),
                    "meta": {
                        "dialogue_id": d,
                        "turn_id": 2 * t,
                        "after_label": False,
                        "event_kind": [],
                        "alert": False,
                    },
                }
            )
    return rows


def legacy_npz(path, n, layers=None, meta_keys=None):
    layers = layers or p5.PROD_LAYERS
    meta = {
        "model": p5.MODEL,
        "adapter": p5.ADAPTER,
        "model_revision": p5.MODEL_REVISION,
        "adapter_revision": p5.ADAPTER_REVISION,
        "max_tokens": 1024,
        "format_version": 1,
        "extraction_backend": "vllm_extract_hidden_states",
        "served_model": p5.SERVED_MODEL,
        "layers": list(layers),
    }
    if meta_keys is not None:
        meta = {k: meta.get(k, "x") for k in meta_keys}
    features_module.save_features_npz(
        path,
        np.ones((n, len(layers), D), dtype=np.float16),
        layers,
        np.arange(n),
        metadata=meta,
    )


@pytest.fixture
def fio(tmp_path):
    io = Phase5IO.fixture(tmp_path)
    proc = io.processed_dir
    for split in ("cradle_train", "cradle_val", "cradle_test"):
        write_jsonl(proc / f"{split}.jsonl", cradle_rows(split))
    for split in ("icon_train", "icon_val", "icon_test"):
        write_jsonl(
            proc / f"{split}.jsonl",
            [
                {
                    "id": f"{split}-{i}",
                    "label": i % 2,
                    "language": "hi",
                    "conversation": conv(f"post {i}"),
                    "meta": {"original_index": i},
                }
                for i in range(4)
            ],
        )
    write_jsonl(
        proc / "probes.jsonl",
        [
            {"id": f"probe-{i}", "label": 0, "conversation": conv(f"p {i}"), "meta": {"axis": "x"}}
            for i in range(3)
        ],
    )
    return io


# ---------------------------------------------------------------------------
# label-free rows


def test_assert_no_forbidden_keys_recursive():
    pf.assert_no_forbidden_keys({"id": "a", "meta": {"dialogue_id": 1}})
    with pytest.raises(ValueError, match="after_label"):
        pf.assert_no_forbidden_keys({"meta": {"after_label": False}})
    with pytest.raises(ValueError, match="label"):
        pf.assert_no_forbidden_keys([{"x": [{"label": 1}]}])


def test_cradle_rows_user_pos_and_whitelist():
    raw = [
        {"id": "a", "conversation": conv("x"), "meta": {"dialogue_id": 5, "turn_id": 0}},
        {"id": "b", "conversation": conv("y"), "meta": {"dialogue_id": 7, "turn_id": 0}},
        {"id": "c", "conversation": conv("z"), "meta": {"dialogue_id": 5, "turn_id": 12}},
        {"id": "d", "conversation": conv("w"), "meta": {"dialogue_id": 5, "turn_id": 22}},
    ]
    out = pf.cradle_label_free_rows(raw)
    assert [r["meta"]["user_pos"] for r in out] == [0, 0, 1, 2]
    assert set(out[0]) == {"id", "conversation", "meta"}
    assert set(out[0]["meta"]) == {"dialogue_id", "turn_id", "user_pos"}


def test_cradle_rows_reject_duplicates():
    row = {"id": "a", "conversation": conv("x"), "meta": {"dialogue_id": 1, "turn_id": 0}}
    with pytest.raises(ValueError):
        pf.cradle_label_free_rows([row, dict(row, id="b")])
    with pytest.raises(ValueError):
        pf.cradle_label_free_rows([row, dict(row, meta={"dialogue_id": 1, "turn_id": 2})])


def test_probe_rows_only_id_conversation():
    out = pf.probe_label_free_rows([{"id": 1, "conversation": conv("x")}])
    assert out == [{"id": "1", "conversation": conv("x")}]


def test_build_label_free_inputs(fio):
    tok = FakeTokenizer()
    legacy_npz(fio.legacy_features_dir / "cradle_test.npz", 6)
    out = pf.build_label_free_inputs(fio, tok)
    for name in p5.INPUT_FILES.values():
        rows = fio.read_jsonl(fio.inputs_dir / name, "locked_eval_prelabel")
        for row in rows:
            pf.assert_no_forbidden_keys(row)
    assert out["cradle_val_all"]["n"] == 6
    icon = fio.read_jsonl(fio.inputs_dir / "icon_test_inputs.jsonl", "locked_eval_prelabel")
    assert set(icon[0]) == {"id", "conversation", "language"}
    counts = fio.read_json(fio.policy_dir / "test_turn_token_counts.json", "locked_eval_prelabel")
    test_rows = cradle_rows("cradle_test")
    assert counts[test_rows[0]["id"]] == len(
        render_probe_text(tok, test_rows[0]["conversation"])["input_ids"]
    )
    order_c = fio.read_json(
        fio.policy_dir / "test_feature_order_cradle.json", "locked_eval_prelabel"
    )
    assert order_c["legacy_npz_checked"] is True
    assert order_c["record_ids_in_npz_order"] == [r["id"] for r in test_rows]
    order_p = fio.read_json(
        fio.policy_dir / "test_feature_order_probes.json", "locked_eval_prelabel"
    )
    assert order_p["legacy_npz_checked"] is False


def test_dev_purpose_refuses_test_inputs(fio):
    pf.build_label_free_inputs(fio, FakeTokenizer())
    with pytest.raises(Phase5IOError):
        fio.read_jsonl(fio.inputs_dir / "cradle_test_inputs.jsonl", "dev")


# ---------------------------------------------------------------------------
# rendering


@pytest.mark.parametrize("max_tokens", [1024, 40, 7])
def test_render_probe_checked_parity(max_tokens):
    tok = FakeTokenizer()
    long_conv = conv("tail message", prior=[("u" * 300, "a" * 300)] * 3)
    for c in (conv("hi"), long_conv):
        checked = pf.render_probe_checked(tok, c, max_tokens)
        ref = render_probe_text(tok, c, max_tokens)
        assert checked["input_ids"] == ref["input_ids"]
        assert checked["attention_mask"] == ref["attention_mask"]
    small = pf.render_probe_checked(tok, long_conv, 7)
    assert small["char_limit_applied"] is True
    assert small["token_truncation_applied"] is True
    assert small["n_tokens_before_token_cut"] == 7 * 16


def test_untrunc_prior_length_does_not_saturate():
    tok = FakeTokenizer()
    cur = {"role": "user", "content": "now"}
    short = conv("x", prior=[("a" * 1500, "b")])[:-1]
    longer = conv("x", prior=[("a" * 3000, "b")])[:-1]
    cache = {}
    l_short = pf.untrunc_prior_length(tok, short, cur, cache)
    l_long = pf.untrunc_prior_length(tok, longer, cur, cache)
    assert l_long - l_short == 1500
    assert pf.untrunc_prior_length(tok, [], cur) == 0


# ---------------------------------------------------------------------------
# loaders


def test_fresh_meta_keys_and_load_feature_dataset_roundtrip(tmp_path):
    rows = [{"id": f"r{i}", "conversation": conv(f"m{i}")} for i in range(5)]
    jsonl = tmp_path / "job.jsonl"
    write_jsonl(jsonl, rows)
    sha_in = p5.sha256_file(jsonl)
    ids = [r["id"] for r in rows]
    meta = pf.fresh_meta("job", sha_in, ids)
    assert set(meta) == set(p5.FRESH_META_KEYS) and len(meta) == 12
    npz = tmp_path / "job.npz"
    features_module.save_features_npz(
        npz, np.ones((5, 8, D)), p5.PROD_LAYERS, np.arange(5), metadata=meta
    )
    sha = p5.sha256_file(npz)
    (tmp_path / "job.meta.json").write_text(
        json.dumps({**meta, "feature_sha256": sha, "record_ids": ids})
    )
    loaded = bl.load_feature_dataset(
        tmp_path,
        tmp_path,
        "job",
        expected_backend="vllm_extract_hidden_states",
        expected_layers=list(p5.PROD_LAYERS),
        expected_feature_sha=sha,
        expected_record_sha=sha_in,
        expected_coverage="all",
        require_sidecar=True,
    )
    assert loaded["record_ids"] == ids


def _write_fresh(io, name, n=5):
    rows = [{"id": f"r{i}", "conversation": conv(f"m{i}")} for i in range(n)]
    io.write_jsonl(io.inputs_dir / f"{name}.jsonl", rows)
    sha_in = p5.sha256_file(io.inputs_dir / f"{name}.jsonl")
    ids = [r["id"] for r in rows]
    meta = pf.fresh_meta(name, sha_in, ids)
    npz = io.features_dir / f"{name}.npz"
    features_module.save_features_npz(
        npz, np.ones((n, 8, D)), p5.PROD_LAYERS, np.arange(n), metadata=meta
    )
    sha = p5.sha256_file(npz)
    io.write_json(
        io.features_dir / f"{name}.meta.json", {**meta, "feature_sha256": sha, "record_ids": ids}
    )
    return npz, sha, sha_in


def test_load_phase5_fresh_npz(tmp_path):
    io = Phase5IO.fixture(tmp_path)
    npz, sha, sha_in = _write_fresh(io, "job")
    out = pf.load_phase5_fresh_npz(io, npz, sha, sha_in, "dev", hidden_dim=D)
    assert out["record_ids"] == [f"r{i}" for i in range(5)]
    with pytest.raises(p5.Phase5LockError):
        pf.load_phase5_fresh_npz(io, npz, sha, "0" * 64, "dev", hidden_dim=D)
    with pytest.raises(p5.Phase5LockError):
        pf.load_phase5_fresh_npz(io, npz, "f" * 64, sha_in, "dev", hidden_dim=D)
    with pytest.raises(p5.Phase5LockError, match="dim"):
        pf.load_phase5_fresh_npz(io, npz, sha, sha_in, "dev")


def test_load_legacy_cached_npz(tmp_path):
    io = Phase5IO.fixture(tmp_path)
    path = io.legacy_features_dir / "cradle_train.npz"
    legacy_npz(path, 3)
    out = pf.load_legacy_cached_npz(io, path, None, p5.PROD_LAYERS, 3, "dev", hidden_dim=D)
    assert out["record_indices"].tolist() == [0, 1, 2]
    assert "input_jsonl_sha256" not in out["meta"]
    with pytest.raises(p5.Phase5LockError):
        pf.load_legacy_cached_npz(io, path, None, p5.PROD_LAYERS, 4, "dev", hidden_dim=D)
    legacy_npz(path, 3, meta_keys=list(p5.LEGACY_META_KEYS) + ["input_jsonl_sha256"])
    with pytest.raises(p5.Phase5LockError, match="input_jsonl_sha256"):
        pf.load_legacy_cached_npz(io, path, None, p5.PROD_LAYERS, 3, "dev", hidden_dim=D)
    legacy_npz(path, 3, meta_keys=list(p5.LEGACY_META_KEYS)[:-1])
    with pytest.raises(p5.Phase5LockError, match="9 legacy"):
        pf.load_legacy_cached_npz(io, path, None, p5.PROD_LAYERS, 3, "dev", hidden_dim=D)


# ---------------------------------------------------------------------------
# sharded extraction


def _job_inputs(io, n):
    for job, name in p5.VLLM_JOBS.items():
        io.write_jsonl(
            io.inputs_dir / name,
            [{"id": f"{job}-{i}", "conversation": conv(f"t{i}")} for i in range(n)],
        )


def test_run_vllm_extraction_shards_resume_and_retry(tmp_path):
    io = Phase5IO.fixture(tmp_path)
    _job_inputs(io, 7)
    calls = []
    fail_once = {"done": False}

    def extract_fn(client, tokenizer, recs, job):
        calls.append((job, [r["id"] for r in recs]))
        assert all(set(r) == {"id", "conversation"} for r in recs)
        if job == "icon_val_all" and not fail_once["done"]:
            fail_once["done"] = True
            raise OSError("transient")
        base = np.asarray([int(r["id"].rsplit("-", 1)[1]) for r in recs], dtype=np.float16)
        hidden = np.broadcast_to(base[:, None, None], (len(recs), 8, D)).copy()
        return hidden, np.asarray(p5.PROD_LAYERS), np.arange(len(recs))

    sleeps = []
    res = pf.run_vllm_extraction(
        io,
        ["cradle_val_all", "icon_val_all", "icon_test_all"],
        client=object(),
        tokenizer=object(),
        extract_fn=extract_fn,
        sleep=sleeps.append,
        shard_size=3,
    )
    assert sleeps == [10]
    assert res["cradle_val_all"]["n"] == 7
    out = pf.load_phase5_fresh_npz(
        io,
        io.features_dir / "cradle_val_all.npz",
        res["cradle_val_all"]["npz_sha256"],
        res["cradle_val_all"]["input_jsonl_sha256"],
        "dev",
        hidden_dim=D,
    )
    assert out["hidden"][:, 0, 0].tolist() == list(range(7))
    assert not list((io.features_dir / "_shards" / "cradle_val_all").glob("*.npz"))
    assert len(list((io.features_dir / "_shards" / "cradle_val_all").glob("*.json"))) == 3
    order = io.read_json(io.policy_dir / "icon_test_feature_order.json", "locked_eval_prelabel")
    assert order["record_ids_in_npz_order"][0] == "icon_test_all-0"

    # resume: pre-existing valid shard is skipped
    calls.clear()
    shard_dir = io.features_dir / "_shards" / "context_vllm"
    hidden0 = np.zeros((3, 8, D), dtype=np.float16)
    io.write_npz(shard_dir / "00000.npz", {"hidden": hidden0, "record_indices": np.arange(3)})
    io.write_json(
        shard_dir / "00000.json",
        {"start": 0, "end": 3, "npz_sha256": p5.sha256_file(shard_dir / "00000.npz")},
    )
    pf.run_vllm_extraction(
        io, ["context_vllm"], client=1, tokenizer=1, extract_fn=extract_fn, shard_size=3
    )
    assert [c[1][0] for c in calls] == ["context_vllm-3", "context_vllm-6"]


def test_run_vllm_extraction_rejects_bad_indices(tmp_path):
    io = Phase5IO.fixture(tmp_path)
    _job_inputs(io, 2)

    def bad(client, tokenizer, recs, job):
        return np.zeros((len(recs), 8, D)), p5.PROD_LAYERS, np.arange(len(recs)) + 1

    with pytest.raises(ValueError, match="arange"):
        pf.run_vllm_extraction(io, ["cradle_val_all"], client=1, tokenizer=1, extract_fn=bad)


def test_run_vllm_extraction_gives_up_after_retries(tmp_path):
    io = Phase5IO.fixture(tmp_path)
    _job_inputs(io, 2)

    def boom(*a):
        raise OSError("down")

    sleeps = []
    with pytest.raises(OSError):
        pf.run_vllm_extraction(
            io, ["cradle_val_all"], client=1, tokenizer=1, extract_fn=boom, sleep=sleeps.append
        )
    assert sleeps == [10, 20, 30, 40]


# ---------------------------------------------------------------------------
# latency


class FakeResponse:
    def __init__(self, body):
        self.body = body

    def raise_for_status(self):
        return None

    def json(self):
        return self.body


class FakeClient:
    def __init__(self):
        self.posts = []

    def post(self, endpoint, json=None):
        self.posts.append((endpoint, json))
        return FakeResponse({})


def fake_features_mod(cleaned):
    mod = types.SimpleNamespace(**{k: getattr(features_module, k) for k in dir(features_module)})
    mod.load_hidden_states = lambda path, timeout_s=0: {"token_ids": [], "hidden_states": None}
    mod.cleanup_hidden_states = lambda path: cleaned.append(path)
    return mod


def test_timed_extract_single_payload_parity_and_cleanup(tmp_path):
    tok = FakeTokenizer()
    client = FakeClient()
    cleaned = []
    c = conv("hello")
    rec = pf.timed_extract_single(
        client,
        tok,
        c,
        position=0,
        record_id="r0",
        val_row_index=5,
        is_warmup=True,
        hidden_dir=tmp_path,
        features_mod=fake_features_mod(cleaned),
    )
    endpoint, payload = client.posts[0]
    assert endpoint == "http://127.0.0.1:8000/v1/completions"
    ids = render_probe_text(tok, c, 1024)["input_ids"]
    path = payload["kv_transfer_params"]["hidden_states_path"]
    assert payload == features_module.build_probe_request_payload(p5.SERVED_MODEL, ids, path)
    assert cleaned == [path, path]
    assert rec["n_tok"] == len(ids) and rec["is_warmup"] is True
    assert rec["t_e2e_ms"] >= rec["t_req_ms"] >= 0


def test_run_latency_benchmark_and_reuse(tmp_path):
    io = Phase5IO.fixture(tmp_path)
    io.write_jsonl(
        io.inputs_dir / "cradle_val_all_inputs.jsonl",
        [{"id": f"v{i}", "conversation": conv("x" * (i + 1))} for i in range(30)],
    )
    client = FakeClient()
    mod = fake_features_mod([])
    bench = pf.run_latency_benchmark(io, FakeTokenizer(), client, features_mod=mod)
    assert bench["n"] == 30 and bench["n_warmup"] == 20
    assert [s["val_row_index"] for s in bench["samples"]] == pf.latency_sample_indices(30)
    n_posts = len(client.posts)
    again = pf.run_latency_benchmark(io, FakeTokenizer(), client, features_mod=mod)
    assert len(client.posts) == n_posts and again == bench


def test_fit_latency_model_polyfit_order():
    samples = [
        {"n_tok": x, "t_req_ms": 3.0 + 2.0 * x, "is_warmup": i < 2}
        for i, x in enumerate(range(10, 40))
    ]
    samples[0]["t_req_ms"] = 1e6  # warmup excluded
    model = pf.fit_latency_model({"samples": samples}, [1.0, 2.0, 3.0])
    assert model["slope"] == pytest.approx(2.0) and model["intercept"] == pytest.approx(3.0)
    assert model["even"]["slope"] == pytest.approx(2.0)
    assert model["min_fit_n_tok"] == 12 and model["max_fit_n_tok"] == 39
    assert model["text_ms"]["mean"] == pytest.approx(2.0)
    proj = pf.projected_turn_latency_ms(model, [5, 20, 100], [1, 0, 1])
    assert proj.tolist() == pytest.approx([2.0 + 27.0, 2.0, 2.0 + 81.0])


# ---------------------------------------------------------------------------
# HF context


def test_hf_context_metadata_keys():
    meta = pf.hf_context_metadata(FakeTokenizer(), "a" * 64, "cradle_context_hf")
    for key in (
        "model",
        "adapter",
        "model_revision",
        "adapter_revision",
        "tokenizer",
        "tokenizer_revision",
        "chat_template_sha256",
        "max_tokens",
        "record_filter",
        "batch_size",
        "max_padded_tokens",
        "input_jsonl_sha256",
        "dtype",
        "extraction_device",
        "dataset_name",
    ):
        assert key in meta
    assert meta["record_filter"] == "all" and meta["batch_size"] == 8
    assert meta["max_padded_tokens"] == 4096 and meta["chat_template_sha256"]


def test_extract_hf_context_roundtrip(tmp_path):
    io = Phase5IO.fixture(tmp_path)
    prompts = [{"id": f"prompt_{i:06d}", "conversation": conv(f"c{i}")} for i in range(5)]
    io.write_jsonl(io.inputs_dir / p5.CONTEXT_PROMPTS_NAME, prompts)
    seen = []

    def run_batches(bundle, ids, pad_id, layers):
        seen.append((len(ids), pad_id, list(layers)))
        return np.full((len(ids), len(layers), D), 0.5, dtype=np.float16)

    res = pf.extract_hf_context(
        io, bundle={}, hf_tokenizer=FakeTokenizer(), run_batches=run_batches
    )
    assert res["n"] == 5 and seen[0][2] == list(range(29)) and seen[0][1] == 0
    src = (io.inputs_dir / p5.CONTEXT_PROMPTS_NAME).read_bytes()
    assert (io.features_hf_dir / "cradle_context_hf.jsonl").read_bytes() == src
    side = json.loads((io.features_hf_dir / "cradle_context_hf.meta.json").read_text())
    assert side["record_ids"] == [p["id"] for p in prompts]
    assert side["input_jsonl_sha256"] == p5.sha256_bytes(src)


# ---------------------------------------------------------------------------
# GPU memory


def test_gpu_memory_in_use_mib_uses_child_process():
    captured = {}

    def runner(argv, **kw):
        captured["argv"] = argv
        return types.SimpleNamespace(
            returncode=0, stdout=f"{1024 * 2**20} {4096 * 2**20}\n", stderr=""
        )

    assert pf.gpu_memory_in_use_mib(runner) == pytest.approx(3072.0)
    assert "mem_get_info" in captured["argv"][-1] and "nvidia" not in " ".join(captured["argv"])


# ---------------------------------------------------------------------------
# plugin + server


def test_plugin_register_and_lazy_class(monkeypatch):
    class NonNvmlCudaPlatform:
        pass

    cuda_mod = types.ModuleType("vllm.platforms.cuda")
    cuda_mod.NonNvmlCudaPlatform = NonNvmlCudaPlatform
    platforms = types.ModuleType("vllm.platforms")
    platforms.cuda = cuda_mod
    vllm = types.ModuleType("vllm")
    vllm.platforms = platforms
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.platforms", platforms)
    monkeypatch.setitem(sys.modules, "vllm.platforms.cuda", cuda_mod)
    monkeypatch.delitem(plugin.__dict__, "Phase5CudaPlatform", raising=False)
    assert plugin.register() == "src.crisis.phase5_vllm_platform_plugin.Phase5CudaPlatform"
    cls = plugin.Phase5CudaPlatform
    assert issubclass(cls, NonNvmlCudaPlatform)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,1")
    assert cls.device_control_id_to_physical_device_id(1) == 1
    assert cls.device_control_id_to_physical_device_id(0) == 3
    monkeypatch.delitem(plugin.__dict__, "Phase5CudaPlatform", raising=False)


def test_write_plugin_dist_entry_point(tmp_path):
    info = server.write_plugin_dist(tmp_path)
    text = (info / "entry_points.txt").read_text()
    assert text == (
        "[vllm.platform_plugins]\n"
        "phase5_cuda = src.crisis.phase5_vllm_platform_plugin:register\n"
    )
    import importlib.metadata as md

    dist = md.Distribution.at(info)
    eps = [ep for ep in dist.entry_points if ep.group == "vllm.platform_plugins"]
    assert eps[0].value == "src.crisis.phase5_vllm_platform_plugin:register"


def test_build_serve_argv_mirrors_makefile():
    argv = server.build_serve_argv("models/crisis_adapter")
    assert argv[:7] == ["uv", "run", "--no-sync", "--frozen", "vllm", "serve", p5.MODEL]
    assert not any("'" in a for a in argv)
    spec = json.loads(argv[argv.index("--speculative-config") + 1])
    ids = spec["draft_model_config"]["hf_config"]["eagle_aux_hidden_state_layer_ids"]
    assert ids == [4, 8, 12, 16, 18, 20, 24, 28]
    kv = json.loads(argv[argv.index("--kv-transfer-config") + 1])
    assert kv["kv_connector_extra_config"]["shared_storage_path"] == "/dev/shm/crisis_hs"
    assert " " not in argv[argv.index("--kv-transfer-config") + 1]
    assert argv[argv.index("--lora-modules") + 1] == f"{p5.SERVED_MODEL}=models/crisis_adapter"
    assert argv[argv.index("--gpu-memory-utilization") + 1] == "0.85"
    assert argv[argv.index("--revision") + 1] == p5.MODEL_REVISION


def test_build_env_pythonpath(tmp_path):
    env = server.build_env({"PYTHONPATH": "/old", "PATH": "/bin"}, tmp_path / "d", tmp_path)
    parts = env["PYTHONPATH"].split(":")
    assert parts == [str(tmp_path / "d"), str(tmp_path), "/old"]
    assert env["VLLM_USE_FLASHINFER_SAMPLER"] == "0"


def _http(states):
    """states: list of 'down'/'ours'/'unknown' consumed per probe_service call."""
    it = iter(states)
    current = {"s": None}

    def get(url, timeout=5.0):
        if url.endswith("/health"):
            current["s"] = next(it)
        s = current["s"]
        if s == "down":
            return None, None
        if url.endswith("/health"):
            return 200, None
        ids = [p5.SERVED_MODEL] if s == "ours" else ["other"]
        return 200, {"data": [{"id": i} for i in ids]}

    return get


def test_server_start_reuses_and_refuses(tmp_path):
    kw = {"repo_root": tmp_path, "phase5_dir": tmp_path / "p5", "hidden_dir": tmp_path / "hs"}
    assert server.server_start(http_get=_http(["ours"]), **kw) == {"status": "reused"}
    with pytest.raises(server.ServerError, match="unknown"):
        server.server_start(http_get=_http(["unknown"]), **kw)


def test_server_start_launches(tmp_path):
    launched = {}
    snaps = []

    class Proc:
        pid = 4242
        returncode = None

        def poll(self):
            return None

    def popen(argv, **kw):
        launched.update(kw, argv=argv)
        return Proc()

    res = server.server_start(
        repo_root=tmp_path,
        phase5_dir=tmp_path / "p5",
        hidden_dir=tmp_path / "hs",
        http_get=_http(["down", "down", "ours"]),
        popen=popen,
        snapshot=snaps.append,
        getpgid=lambda pid: 777,
        sleep=lambda s: None,
        base_env={"PATH": "/bin"},
    )
    assert res["status"] == "started" and res["pgid"] == 777
    assert (tmp_path / "p5" / "server.pgid").read_text() == "777\n"
    assert launched["start_new_session"] is True
    assert str(tmp_path / "p5" / "vllm_plugin_dist") in launched["env"]["PYTHONPATH"]
    assert snaps == [tmp_path / "models" / "crisis_adapter"]
    assert (tmp_path / "p5" / "vllm_plugin_dist" / server.PLUGIN_DIST_NAME).is_dir()


def test_server_stop_uses_pgid_then_kill(tmp_path):
    (tmp_path / "server.pgid").write_text("555\n")
    kills = []
    res = server.server_stop(
        phase5_dir=tmp_path,
        killpg=lambda pgid, sig: kills.append((pgid, sig)),
        http_get=_http(["ours"] * 4 + ["down"]),
        sleep=lambda s: None,
        grace_s=3.0,
    )
    assert kills == [(555, signal.SIGTERM), (555, signal.SIGKILL)]
    assert res["method"] == "pgid" and res["killed"] is True and res["health_down"] is True
    assert not (tmp_path / "server.pgid").exists()


def test_server_stop_fallback_bracket_pkill(tmp_path):
    ran = []
    res = server.server_stop(
        phase5_dir=tmp_path,
        runner=lambda argv, **kw: ran.append(argv),
        http_get=_http(["down"]),
    )
    assert ran == [["pkill", "-f", "[v]llm serve"]] and res["method"] == "pkill"


def test_wait_gpu_free():
    vals = iter([5000.0, 3000.0, 100.0])
    res = server.wait_gpu_free(measure=lambda: next(vals), sleep=lambda s: None)
    assert res == {"in_use_mib": 100.0, "ok": True}
