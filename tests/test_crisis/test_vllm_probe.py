"""F029 vLLM hidden-state probe client — offline CPU tests with fake transport."""

import json
import math
import os
import sys
import time
import types
from pathlib import Path

import httpx
import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from src.crisis import vllm_probe

MODEL = "Qwen/Qwen3-1.7B"
ADAPTER = "arnabwithab/ai-therapist-qwen3-1.7b-dpo-lora"


def _meta(**overrides):
    meta = {
        "model": MODEL,
        "adapter": ADAPTER,
        "layer": 18,
        "threshold": 0.5,
        "max_tokens": 32,
        "format_version": 1,
    }
    meta.update(overrides)
    return meta


def _write_artifact(
    tmp_path,
    *,
    meta=None,
    weights=(1.0, 2.0),
    bias=-0.5,
    mean=(0.5, 1.0),
    std=(0.5, 2.0),
    name="probe",
):
    metadata = _meta()
    if meta is not None:
        metadata.update(meta)
    npz = tmp_path / f"{name}.npz"
    np.savez(
        npz,
        weights=np.asarray(weights, dtype=np.float32),
        bias=np.asarray(bias, dtype=np.float32),
        mean=np.asarray(mean, dtype=np.float32),
        std=np.asarray(std, dtype=np.float32),
        layer=np.asarray(metadata["layer"], dtype=np.int64),
    )
    (tmp_path / f"{name}.json").write_text(json.dumps(metadata))
    return npz


def _save_hidden(path, token_ids, hidden):
    save_file(
        {
            "token_ids": torch.as_tensor(np.asarray(token_ids, dtype=np.int64)).contiguous(),
            "hidden_states": torch.as_tensor(np.asarray(hidden)).to(torch.bfloat16).contiguous(),
        },
        str(path),
    )


def _patch_render(monkeypatch, ids=(11, 22, 33)):
    calls = []

    def fake_render(tokenizer, conversation, max_tokens=1024):
        calls.append(
            {
                "tokenizer": tokenizer,
                "conversation": conversation,
                "max_tokens": max_tokens,
            }
        )
        return {"input_ids": list(ids), "attention_mask": [1] * len(ids)}

    monkeypatch.setattr(vllm_probe, "render_probe_text", fake_render)
    return calls


def _client(tmp_path, npz, handler=None, **kwargs):
    kwargs.setdefault("hidden_dir", str(tmp_path / "hidden"))
    if "tokenizer" not in kwargs:
        kwargs["tokenizer"] = object()
    if handler is not None and "transport" not in kwargs:
        kwargs["transport"] = httpx.MockTransport(handler)
    return vllm_probe.VLLMProbeClient(probe_path=str(npz), **kwargs)


def _hidden_handler(
    *,
    hidden_factory=None,
    token_ids_factory=None,
    response_builder=None,
):
    seen = {}

    def handler(request):
        body = json.loads(request.content)
        seen["request"] = request
        seen["url"] = str(request.url)
        seen["method"] = request.method
        seen["body"] = body
        path = body["kv_transfer_params"]["hidden_states_path"]
        seen["path"] = path
        if hidden_factory is not None:
            hidden = hidden_factory(body)
        else:
            hidden = np.zeros((len(body["prompt"]), 1, 2), dtype=np.float32)
            hidden[-1, 0] = [1.0, 3.0]
        if token_ids_factory is not None:
            token_ids = token_ids_factory(body)
        else:
            token_ids = body["prompt"]
        _save_hidden(path, token_ids, hidden)
        if response_builder is not None:
            payload = response_builder(path)
        else:
            payload = {"kv_transfer_params": {"hidden_states_path": path}}
        return httpx.Response(200, json=payload)

    return handler, seen


def test_score_extracts_last_token_hidden_and_returns_probe_result(tmp_path, monkeypatch):
    npz = _write_artifact(tmp_path)
    handler, seen = _hidden_handler()
    render_calls = _patch_render(monkeypatch)
    tokenizer = object()
    client = _client(
        tmp_path,
        npz,
        handler,
        vllm_url="http://vllm.local:8000/",
        served_model="served-x",
        tokenizer=tokenizer,
    )
    conversation = [{"role": "user", "content": "PRIVATE-MESSAGE-TEXT"}]
    out = client.score(conversation)
    expected = 1.0 / (1.0 + math.exp(-2.5))
    assert out["score"] == pytest.approx(expected)
    assert out["threshold"] == pytest.approx(0.5)
    assert out["crisis"] is True
    assert out["layer"] == 18
    assert render_calls == [
        {"tokenizer": tokenizer, "conversation": conversation, "max_tokens": 32}
    ]
    assert seen["url"] == "http://vllm.local:8000/v1/completions"
    assert seen["method"] == "POST"
    assert seen["body"] == {
        "model": "served-x",
        "prompt": [11, 22, 33],
        "max_tokens": 1,
        "temperature": 0.0,
        "stream": False,
        "kv_transfer_params": {"hidden_states_path": seen["path"]},
    }
    hidden_path = Path(seen["path"])
    assert hidden_path.parent == tmp_path / "hidden"
    assert hidden_path.name.startswith("probe-")
    assert hidden_path.suffix == ".safetensors"
    assert not hidden_path.exists()


def test_score_accepts_2d_hidden_states_and_uses_layer_column_zero(tmp_path, monkeypatch):
    npz = _write_artifact(tmp_path, meta={"threshold": 0.9})
    handler, seen = _hidden_handler()
    _patch_render(monkeypatch)
    row = np.asarray([0.5, 1.0], dtype=np.float32)
    hidden_2d = np.tile(row, (3, 1))
    monkeypatch.setattr(
        vllm_probe,
        "load_hidden_states",
        lambda path, timeout_s=30.0: {
            "token_ids": np.asarray([11, 22, 33], dtype=np.int64),
            "hidden_states": hidden_2d,
        },
    )
    out = _client(tmp_path, npz, handler).score([{"role": "user", "content": "hi"}])
    assert out["score"] == pytest.approx(1.0 / (1.0 + math.exp(0.5)))
    assert out["threshold"] == pytest.approx(0.9)
    assert out["crisis"] is False
    assert out["layer"] == 18
    assert not Path(seen["path"]).exists()


def test_score_supports_custom_layer_and_threshold_metadata(tmp_path, monkeypatch):
    npz = _write_artifact(
        tmp_path,
        meta={"layer": 7, "threshold": 0.4},
        weights=[1.0, 0.0],
        bias=0.0,
        mean=[0.0, 0.0],
        std=[1.0, 1.0],
    )

    def hidden_factory(body):
        hidden = np.zeros((len(body["prompt"]), 1, 2), dtype=np.float32)
        hidden[-1, 0] = [-0.25, 5.0]
        return hidden

    handler, _ = _hidden_handler(hidden_factory=hidden_factory)
    _patch_render(monkeypatch)
    out = _client(tmp_path, npz, handler).score([{"role": "user", "content": "hi"}])
    assert out["layer"] == 7
    assert out["threshold"] == pytest.approx(0.4)
    assert out["score"] == pytest.approx(1.0 / (1.0 + math.exp(0.25)))
    assert out["crisis"] is True


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"kv_transfer_params": None},
        {"kv_transfer_params": {}},
        {"kv_transfer_params": {"hidden_states_path": "   "}},
    ],
)
def test_score_falls_back_to_requested_path_when_response_omits_hidden_path(
    tmp_path, monkeypatch, payload
):
    npz = _write_artifact(tmp_path)
    handler, seen = _hidden_handler(response_builder=lambda path: payload)
    _patch_render(monkeypatch)
    out = _client(tmp_path, npz, handler).score([{"role": "user", "content": "hi"}])
    assert out["crisis"] is True
    assert not Path(seen["path"]).exists()


def test_score_reads_and_cleans_returned_hidden_path(tmp_path, monkeypatch):
    npz = _write_artifact(tmp_path)
    returned = tmp_path / "server-returned.safetensors"

    def handler(request):
        body = json.loads(request.content)
        hidden = np.zeros((3, 1, 2), dtype=np.float32)
        hidden[-1, 0] = [1.0, 3.0]
        _save_hidden(returned, body["prompt"], hidden)
        return httpx.Response(
            200,
            json={"kv_transfer_params": {"hidden_states_path": str(returned)}},
        )

    _patch_render(monkeypatch)
    out = _client(tmp_path, npz, handler).score([{"role": "user", "content": "hi"}])
    assert out["crisis"] is True
    assert not returned.exists()


@pytest.mark.parametrize(
    "bad_ids",
    [[11, 22, 99], [11, 22], [11, 22, 33, 44]],
)
def test_score_rejects_token_ids_mismatch(tmp_path, monkeypatch, bad_ids):
    npz = _write_artifact(tmp_path)
    handler, seen = _hidden_handler(token_ids_factory=lambda body: bad_ids)
    _patch_render(monkeypatch)
    with pytest.raises(vllm_probe.ProbeError, match="token_ids"):
        _client(tmp_path, npz, handler).score([{"role": "user", "content": "hi"}])
    assert not Path(seen["path"]).exists()


@pytest.mark.parametrize(
    "hidden",
    [
        np.zeros((3, 2, 2), dtype=np.float32),
        np.zeros((2, 1, 2), dtype=np.float32),
        np.zeros((3,), dtype=np.float32),
        np.zeros((3, 1, 3), dtype=np.float32),
        np.full((3, 1, 2), np.nan, dtype=np.float32),
        np.full((3, 1, 2), np.inf, dtype=np.float32),
    ],
)
def test_score_rejects_bad_hidden_states_and_cleans_up(tmp_path, monkeypatch, hidden):
    npz = _write_artifact(tmp_path)
    handler, seen = _hidden_handler(hidden_factory=lambda body: hidden)
    _patch_render(monkeypatch)
    with pytest.raises(vllm_probe.ProbeError):
        _client(tmp_path, npz, handler).score([{"role": "user", "content": "hi"}])
    assert not Path(seen["path"]).exists()


def test_score_rejects_hidden_file_missing_arrays(tmp_path, monkeypatch):
    npz = _write_artifact(tmp_path)

    def handler(request):
        body = json.loads(request.content)
        path = body["kv_transfer_params"]["hidden_states_path"]
        save_file(
            {"token_ids": torch.as_tensor(np.asarray(body["prompt"], dtype=np.int64)).contiguous()},
            str(path),
        )
        return httpx.Response(200, json={})

    _patch_render(monkeypatch)
    with pytest.raises(vllm_probe.ProbeError):
        _client(tmp_path, npz, handler).score([{"role": "user", "content": "hi"}])


def test_score_wraps_http_error(tmp_path, monkeypatch):
    npz = _write_artifact(tmp_path)
    _patch_render(monkeypatch)

    def handler(request):
        return httpx.Response(500, text="internal error")

    with pytest.raises(vllm_probe.ProbeError, match="HTTP 500"):
        _client(tmp_path, npz, handler).score([{"role": "user", "content": "hi"}])


def test_score_wraps_network_error(tmp_path, monkeypatch):
    npz = _write_artifact(tmp_path)
    _patch_render(monkeypatch)

    def handler(request):
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(vllm_probe.ProbeError, match="request failed"):
        _client(tmp_path, npz, handler).score([{"role": "user", "content": "hi"}])


def test_score_wraps_timeout_error(tmp_path, monkeypatch):
    npz = _write_artifact(tmp_path)
    _patch_render(monkeypatch)

    def handler(request):
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(vllm_probe.ProbeError, match="timed out"):
        _client(tmp_path, npz, handler).score([{"role": "user", "content": "hi"}])


def test_score_wraps_bad_json_and_non_object_response(tmp_path, monkeypatch):
    npz = _write_artifact(tmp_path)
    _patch_render(monkeypatch)

    def bad_json(request):
        return httpx.Response(200, text="not json")

    with pytest.raises(vllm_probe.ProbeError, match="invalid JSON"):
        _client(tmp_path, npz, bad_json).score([{"role": "user", "content": "hi"}])

    def non_object(request):
        return httpx.Response(200, json=[1, 2, 3])

    with pytest.raises(vllm_probe.ProbeError, match="not an object"):
        _client(tmp_path, npz, non_object).score([{"role": "user", "content": "hi"}])


def test_score_wraps_invalid_url(tmp_path, monkeypatch):
    npz = _write_artifact(tmp_path)
    _patch_render(monkeypatch)
    client = _client(tmp_path, npz, vllm_url="http://[::1")
    with pytest.raises(vllm_probe.ProbeError, match="request failed"):
        client.score([{"role": "user", "content": "hi"}])


def test_check_artifact_metadata_accepts_matching_and_empty():
    vllm_probe.check_artifact_metadata(
        {"model": MODEL, "adapter": "adapter-a"},
        MODEL,
        "adapter-a",
    )
    vllm_probe.check_artifact_metadata({}, MODEL, "adapter-a")
    vllm_probe.check_artifact_metadata({"model": "  ", "adapter": ""}, MODEL, "adapter-a")


def test_check_artifact_metadata_rejects_mismatch():
    with pytest.raises(ValueError, match="model"):
        vllm_probe.check_artifact_metadata(
            {"model": "other/model", "adapter": "adapter-a"},
            MODEL,
            "adapter-a",
        )
    with pytest.raises(ValueError, match="adapter"):
        vllm_probe.check_artifact_metadata(
            {"model": MODEL, "adapter": "other-adapter"},
            MODEL,
            "adapter-a",
        )


@pytest.mark.parametrize(
    "overrides,key",
    [
        ({"model": "other/model"}, "model"),
        ({"adapter": "other/adapter"}, "adapter"),
    ],
)
def test_client_rejects_artifact_metadata_mismatch(tmp_path, overrides, key):
    npz = _write_artifact(tmp_path, meta=overrides)
    with pytest.raises(ValueError, match=key):
        vllm_probe.VLLMProbeClient(
            probe_path=str(npz),
            hidden_dir=str(tmp_path / "hidden"),
            tokenizer=object(),
        )


def test_score_sweeps_hidden_dir_before_request_with_call_time_ttl(tmp_path, monkeypatch):
    npz = _write_artifact(tmp_path)
    events = []
    sweep_calls = []

    def fake_sweep(directory, max_age_s=120.0):
        sweep_calls.append((directory, max_age_s))
        events.append("sweep")
        return 0

    monkeypatch.setattr(vllm_probe, "sweep_hidden_states", fake_sweep)
    _patch_render(monkeypatch)
    base_handler, seen = _hidden_handler()

    def recording_handler(request):
        events.append("request")
        return base_handler(request)

    client = _client(tmp_path, npz, recording_handler)
    monkeypatch.setenv("CRISIS_HIDDEN_TTL_S", " 7.5 ")
    out = client.score([{"role": "user", "content": "hi"}])
    assert out["crisis"] is True
    assert events == ["sweep", "request"]
    assert sweep_calls == [(str(tmp_path / "hidden"), 7.5)]
    assert not Path(seen["path"]).exists()


def test_score_removes_stale_hidden_files_from_hidden_dir(tmp_path, monkeypatch):
    npz = _write_artifact(tmp_path)
    hidden_dir = tmp_path / "hidden"
    hidden_dir.mkdir()
    stale = hidden_dir / "stale-request.safetensors"
    stale.write_bytes(b"old")
    old_time = time.time() - 3600
    stale.touch()
    os.utime(stale, (old_time, old_time))
    monkeypatch.setenv("CRISIS_HIDDEN_TTL_S", "120")
    _patch_render(monkeypatch)
    handler, _ = _hidden_handler()
    out = _client(tmp_path, npz, handler, hidden_dir=str(hidden_dir)).score(
        [{"role": "user", "content": "hi"}]
    )
    assert out["crisis"] is True
    assert not stale.exists()


def test_score_continues_when_sweep_fails(tmp_path, monkeypatch, caplog):
    npz = _write_artifact(tmp_path)

    def boom(*args, **kwargs):
        raise RuntimeError("sweep broke")

    monkeypatch.setattr(vllm_probe, "sweep_hidden_states", boom)
    _patch_render(monkeypatch)
    handler, _ = _hidden_handler()
    with caplog.at_level("WARNING"):
        out = _client(tmp_path, npz, handler).score([{"role": "user", "content": "PRIVATE-SECRET"}])
    assert out["crisis"] is True
    assert any("sweep" in record.message for record in caplog.records)
    assert "PRIVATE-SECRET" not in caplog.text


@pytest.mark.parametrize("raw", ["nan", "inf", "-inf", "-1", "abc"])
def test_invalid_hidden_ttl_env_warns_and_uses_default(tmp_path, monkeypatch, caplog, raw):
    npz = _write_artifact(tmp_path)
    seen_ttl = []
    monkeypatch.setattr(
        vllm_probe,
        "sweep_hidden_states",
        lambda directory, max_age_s=120.0: seen_ttl.append(max_age_s) or 0,
    )
    _patch_render(monkeypatch)
    handler, _ = _hidden_handler()
    monkeypatch.setenv("CRISIS_HIDDEN_TTL_S", raw)
    with caplog.at_level("WARNING"):
        out = _client(tmp_path, npz, handler).score([{"role": "user", "content": "hi"}])
    assert out["crisis"] is True
    assert seen_ttl == [120.0]
    assert any("CRISIS_HIDDEN_TTL_S" in record.message for record in caplog.records)


def test_zero_hidden_ttl_env_is_allowed(tmp_path, monkeypatch):
    npz = _write_artifact(tmp_path)
    seen_ttl = []
    monkeypatch.setattr(
        vllm_probe,
        "sweep_hidden_states",
        lambda directory, max_age_s=120.0: seen_ttl.append(max_age_s) or 0,
    )
    _patch_render(monkeypatch)
    handler, _ = _hidden_handler()
    monkeypatch.setenv("CRISIS_HIDDEN_TTL_S", "0")
    out = _client(tmp_path, npz, handler).score([{"role": "user", "content": "hi"}])
    assert out["crisis"] is True
    assert seen_ttl == [0.0]


@pytest.mark.parametrize("raw", ["nan", "inf", "-inf", "0", "-1", "abc"])
def test_invalid_timeout_env_warns_and_uses_default(tmp_path, monkeypatch, caplog, raw):
    npz = _write_artifact(tmp_path)
    monkeypatch.setenv("CRISIS_PROBE_TIMEOUT_S", raw)
    _patch_render(monkeypatch)
    handler, seen = _hidden_handler()
    with caplog.at_level("WARNING"):
        out = _client(tmp_path, npz, handler).score([{"role": "user", "content": "hi"}])
    assert out["crisis"] is True
    assert seen["request"].extensions["timeout"]["read"] == pytest.approx(5.0)
    assert any("CRISIS_PROBE_TIMEOUT_S" in record.message for record in caplog.records)


def test_timeout_env_is_stripped_and_used(tmp_path, monkeypatch):
    npz = _write_artifact(tmp_path)
    monkeypatch.setenv("CRISIS_PROBE_TIMEOUT_S", " 2.5 ")
    _patch_render(monkeypatch)
    handler, seen = _hidden_handler()
    out = _client(tmp_path, npz, handler).score([{"role": "user", "content": "hi"}])
    assert out["crisis"] is True
    assert seen["request"].extensions["timeout"]["read"] == pytest.approx(2.5)


@pytest.mark.parametrize("bad", [0, -1, float("nan"), float("inf"), float("-inf"), "2.5", True])
def test_explicit_timeout_must_be_positive_finite(tmp_path, bad):
    npz = _write_artifact(tmp_path)
    with pytest.raises(ValueError):
        vllm_probe.VLLMProbeClient(
            probe_path=str(npz),
            hidden_dir=str(tmp_path / "hidden"),
            tokenizer=object(),
            timeout_s=bad,
        )


def test_explicit_timeout_is_used(tmp_path, monkeypatch):
    npz = _write_artifact(tmp_path)
    _patch_render(monkeypatch)
    handler, seen = _hidden_handler()
    client = _client(tmp_path, npz, handler, timeout_s=1.25)
    out = client.score([{"role": "user", "content": "hi"}])
    assert out["crisis"] is True
    assert seen["request"].extensions["timeout"]["read"] == pytest.approx(1.25)


def test_probe_client_defaults(tmp_path, monkeypatch):
    npz = _write_artifact(tmp_path)
    for name in (
        "VLLM_URL",
        "AI_THERAPIST_MODEL",
        "CRISIS_HIDDEN_DIR",
        "CRISIS_PROBE_TIMEOUT_S",
        "CRISIS_PROBE_PATH",
        "CRISIS_HIDDEN_TTL_S",
    ):
        monkeypatch.delenv(name, raising=False)
    client = vllm_probe.VLLMProbeClient(
        probe_path=str(npz),
        tokenizer=object(),
    )
    assert vllm_probe.DEFAULT_PROBE_PATH == "models/crisis_probe/probe.npz"
    assert client.vllm_url == "http://localhost:8000"
    assert client.served_model == "ai-therapist-qwen3-1.7b-dpo"
    assert client.hidden_dir == Path("/dev/shm/crisis_hs")
    assert client.timeout_s == pytest.approx(5.0)
    assert client.tokenizer_name == MODEL
    assert client.probe_path == str(npz)


def test_env_configures_probe_client_defaults(tmp_path, monkeypatch):
    npz = _write_artifact(tmp_path)
    monkeypatch.setenv("VLLM_URL", " http://env-vllm:9999 ")
    monkeypatch.setenv("AI_THERAPIST_MODEL", " served-env ")
    monkeypatch.setenv("CRISIS_HIDDEN_DIR", str(tmp_path / "env-hidden"))
    monkeypatch.setenv("CRISIS_PROBE_TIMEOUT_S", " 2.5 ")
    monkeypatch.setenv("CRISIS_PROBE_PATH", str(npz))
    _patch_render(monkeypatch)
    handler, seen = _hidden_handler()
    client = vllm_probe.VLLMProbeClient(tokenizer=object(), transport=httpx.MockTransport(handler))
    out = client.score([{"role": "user", "content": "hi"}])
    assert out["crisis"] is True
    assert seen["url"] == "http://env-vllm:9999/v1/completions"
    assert seen["body"]["model"] == "served-env"
    assert seen["request"].extensions["timeout"]["read"] == pytest.approx(2.5)
    assert Path(seen["path"]).parent == tmp_path / "env-hidden"


def test_tokenizer_loaded_lazily_once_with_revision(tmp_path, monkeypatch):
    npz = _write_artifact(tmp_path, meta={"model_revision": " rev-model "})
    loaded = []
    fake_tokenizer = object()

    class FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(name, **kwargs):
            loaded.append((name, kwargs))
            return fake_tokenizer

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        types.SimpleNamespace(AutoTokenizer=FakeAutoTokenizer),
    )
    _patch_render(monkeypatch)
    handler, _ = _hidden_handler()
    client = _client(tmp_path, npz, handler, tokenizer=None)
    assert loaded == []
    out1 = client.score([{"role": "user", "content": "hi"}])
    out2 = client.score([{"role": "user", "content": "again"}])
    assert out1["crisis"] is True and out2["crisis"] is True
    assert loaded == [(MODEL, {"revision": "rev-model"})]


@pytest.mark.parametrize("revision", [None, ""])
def test_tokenizer_omits_empty_revision(tmp_path, monkeypatch, revision):
    npz = _write_artifact(
        tmp_path, meta={"model_revision": revision} if revision is not None else None
    )
    loaded = []

    class FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(name, **kwargs):
            loaded.append((name, kwargs))
            return object()

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        types.SimpleNamespace(AutoTokenizer=FakeAutoTokenizer),
    )
    _patch_render(monkeypatch)
    handler, _ = _hidden_handler()
    client = _client(tmp_path, npz, handler, tokenizer=None)
    client.score([{"role": "user", "content": "hi"}])
    assert loaded == [(MODEL, {})]


def test_injected_tokenizer_skips_transformers(tmp_path, monkeypatch):
    npz = _write_artifact(tmp_path)
    monkeypatch.setitem(sys.modules, "transformers", None)
    render_calls = _patch_render(monkeypatch)
    handler, _ = _hidden_handler()
    tokenizer = object()
    out = _client(tmp_path, npz, handler, tokenizer=tokenizer).score(
        [{"role": "user", "content": "hi"}]
    )
    assert out["crisis"] is True
    assert render_calls[0]["tokenizer"] is tokenizer


def test_module_has_no_torch_or_peft_imports():
    source = Path(vllm_probe.__file__).read_text()
    for banned in ("import torch", "from torch", "peft", "AutoModel"):
        assert banned not in source
