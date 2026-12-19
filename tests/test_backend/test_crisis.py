"""F029-5 crisis core router — reply, modes, fail-open, SSE, scorer server."""

import json
import sys
import types

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend import app as app_module
from backend.core import crisis
from src.crisis import scorer as scorer_module
from src.crisis import server as probe_server


@pytest.fixture(autouse=True)
def _reset_probe_scorer():
    probe_server.reset_scorer()
    yield
    probe_server.reset_scorer()


def test_crisis_reply_names_indian_helplines_and_asks_directly():
    text = crisis.CRISIS_REPLY
    assert "112" in text
    assert "14416" in text
    assert "1860-2662-345" in text
    assert "immediate danger" in text.lower()
    assert "here" in text.lower()


def test_sse_chunks_schema_and_parsing():
    chunks = crisis.sse_chunks("Stay safe.", model="test-model")
    assert all(isinstance(c, bytes) for c in chunks)
    assert len(chunks) == 3
    assert chunks[-1] == b"data: [DONE]\n\n"
    assert app_module._delta_text(b"".join(chunks)) == "Stay safe."

    events = []
    for chunk in chunks[:-1]:
        text = chunk.decode("utf-8")
        assert text.startswith("data: ")
        assert text.endswith("\n\n")
        events.append(json.loads(text[len("data: ") :].strip()))
    assert len(events) == 2
    for event in events:
        assert event["id"] == "chatcmpl-crisis"
        assert event["object"] == "chat.completion.chunk"
        assert isinstance(event["created"], int) and event["created"] > 0
        assert event["model"] == "test-model"
        assert len(event["choices"]) == 1
        assert event["choices"][0]["index"] == 0
    assert events[0]["choices"][0]["delta"] == {
        "role": "assistant",
        "content": "Stay safe.",
    }
    assert events[0]["choices"][0]["finish_reason"] is None
    assert events[1]["choices"][0]["delta"] == {}
    assert events[1]["choices"][0]["finish_reason"] == "stop"


def test_sse_chunks_default_model_present():
    chunks = crisis.sse_chunks("hi")
    first = json.loads(chunks[0].decode("utf-8").split("data: ", 1)[1].strip())
    assert isinstance(first["model"], str) and first["model"]


def test_evaluate_off_does_not_call_scorer(monkeypatch):
    monkeypatch.setenv("CRISIS_ROUTER", "off")

    def boom(*args, **kwargs):
        raise AssertionError("scorer must not be called in off mode")

    monkeypatch.setattr(crisis, "score_conversation", boom)
    out = crisis.evaluate([{"role": "user", "content": "hi"}])
    assert out == {
        "mode": "off",
        "crisis": False,
        "routed": False,
        "score": None,
        "threshold": None,
        "error": None,
    }


def test_evaluate_unknown_mode_defaults_off_with_warning(monkeypatch, caplog):
    monkeypatch.setenv("CRISIS_ROUTER", "weird")
    monkeypatch.setattr(
        crisis, "score_conversation", lambda *a, **k: pytest.fail("should not call")
    )
    with caplog.at_level("WARNING"):
        out = crisis.evaluate([{"role": "user", "content": "hi"}])
    assert out["mode"] == "off" and out["routed"] is False
    assert any("weird" in r.message for r in caplog.records)


@pytest.mark.parametrize(
    "raw,expected_mode",
    [(" ENFORCE ", "enforce"), (" Shadow ", "shadow"), ("   ", "off")],
)
def test_evaluate_router_env_strips_and_lowercases(monkeypatch, raw, expected_mode):
    monkeypatch.setenv("CRISIS_ROUTER", raw)
    monkeypatch.setattr(
        crisis,
        "score_conversation",
        lambda conv, **kw: {"score": 0.9, "threshold": 0.5},
    )
    out = crisis.evaluate([{"role": "user", "content": "hi"}])
    assert out["mode"] == expected_mode
    assert out["routed"] is (expected_mode == "enforce")


def test_evaluate_shadow_calls_scorer_but_never_routes(monkeypatch):
    monkeypatch.setenv("CRISIS_ROUTER", "shadow")
    seen = {}
    monkeypatch.setattr(
        crisis,
        "score_conversation",
        lambda conv, **kw: (seen.update(conv=conv) or {"score": 0.9, "threshold": 0.5}),
    )
    out = crisis.evaluate([{"role": "user", "content": "I want to die"}])
    assert out["mode"] == "shadow"
    assert out["score"] == pytest.approx(0.9)
    assert out["threshold"] == pytest.approx(0.5)
    assert out["crisis"] is True
    assert out["routed"] is False
    assert out["error"] is None
    assert seen["conv"] == [{"role": "user", "content": "I want to die"}]


def test_evaluate_enforce_routes_when_above_threshold_and_uses_override(monkeypatch):
    monkeypatch.setenv("CRISIS_ROUTER", "enforce")
    monkeypatch.setattr(
        crisis, "score_conversation", lambda conv, **kw: {"score": 0.9, "threshold": 0.5}
    )
    out = crisis.evaluate([{"role": "user", "content": "help"}])
    assert out["mode"] == "enforce"
    assert out["crisis"] is True
    assert out["routed"] is True
    assert out["error"] is None

    monkeypatch.setenv("CRISIS_THRESHOLD", "0.95")
    out2 = crisis.evaluate([{"role": "user", "content": "help"}])
    assert out2["threshold"] == pytest.approx(0.95)
    assert out2["crisis"] is False
    assert out2["routed"] is False


def test_evaluate_threshold_override_whitespace(monkeypatch):
    monkeypatch.setenv("CRISIS_ROUTER", "enforce")
    monkeypatch.setenv("CRISIS_THRESHOLD", " 0.7 ")
    monkeypatch.setattr(
        crisis, "score_conversation", lambda conv, **kw: {"score": 0.8, "threshold": 0.5}
    )
    out = crisis.evaluate([{"role": "user", "content": "hi"}])
    assert out["threshold"] == pytest.approx(0.7)
    assert out["crisis"] is True and out["routed"] is True


@pytest.mark.parametrize("raw", ["nan", "inf", "-inf", "-0.1", "1.5", "abc"])
def test_evaluate_invalid_threshold_override_ignored(monkeypatch, raw, caplog):
    monkeypatch.setenv("CRISIS_ROUTER", "enforce")
    monkeypatch.setenv("CRISIS_THRESHOLD", raw)
    monkeypatch.setattr(
        crisis, "score_conversation", lambda conv, **kw: {"score": 0.9, "threshold": 0.5}
    )
    with caplog.at_level("WARNING"):
        out = crisis.evaluate([{"role": "user", "content": "hi"}])
    assert out["threshold"] == pytest.approx(0.5)
    assert out["crisis"] is True and out["routed"] is True
    assert any("CRISIS_THRESHOLD" in r.message for r in caplog.records)


def test_evaluate_fail_open_on_scorer_error_without_logging_content(monkeypatch, caplog):
    monkeypatch.setenv("CRISIS_ROUTER", "enforce")

    def boom(conv, **kw):
        raise crisis.ScorerError("scorer down")

    monkeypatch.setattr(crisis, "score_conversation", boom)
    conversation = [{"role": "user", "content": "SECRET-MESSAGE-XYZ"}]
    with caplog.at_level("WARNING"):
        out = crisis.evaluate(conversation)
    assert out["mode"] == "enforce"
    assert out["crisis"] is False
    assert out["routed"] is False
    assert out["score"] is None and out["threshold"] is None
    assert "scorer down" in out["error"]
    assert "SECRET-MESSAGE-XYZ" not in caplog.text
    assert any("scorer down" in r.message for r in caplog.records)


def test_score_conversation_posts_to_score_endpoint():
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["method"] = request.method
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"score": 0.8, "threshold": 0.4, "crisis": True})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    conv = [{"role": "user", "content": "hello"}]
    out = crisis.score_conversation(
        conv, url="http://scorer.local:8002/", timeout=1.5, client=client
    )
    assert out == {"score": pytest.approx(0.8), "threshold": pytest.approx(0.4)}
    assert seen["method"] == "POST"
    assert seen["url"] == "http://scorer.local:8002/score"
    assert seen["body"] == {"conversation": conv}


def test_score_conversation_uses_env_url_and_timeout(monkeypatch):
    monkeypatch.setenv("CRISIS_SCORER_URL", "http://env-host:9999")
    monkeypatch.setenv("CRISIS_SCORER_TIMEOUT_S", "2.5")
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["timeout"] = request.extensions.get("timeout")
        return httpx.Response(200, json={"score": 0.1, "threshold": 0.5})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    out = crisis.score_conversation([{"role": "user", "content": "hi"}], client=client)
    assert out == {"score": 0.1, "threshold": 0.5}
    assert seen["url"] == "http://env-host:9999/score"
    assert seen["timeout"]["read"] == pytest.approx(2.5)


def test_score_conversation_whitespace_timeout_env(monkeypatch):
    monkeypatch.setenv("CRISIS_SCORER_TIMEOUT_S", " 1.25 ")
    seen = {}

    def handler(request):
        seen["timeout"] = request.extensions.get("timeout")
        return httpx.Response(200, json={"score": 0.1, "threshold": 0.5})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    crisis.score_conversation([{"role": "user", "content": "hi"}], client=client)
    assert seen["timeout"]["read"] == pytest.approx(1.25)


@pytest.mark.parametrize("raw", ["nan", "inf", "-inf", "-1", "0", "abc"])
def test_score_conversation_invalid_timeout_env_falls_back(monkeypatch, raw, caplog):
    monkeypatch.setenv("CRISIS_SCORER_TIMEOUT_S", raw)
    seen = {}

    def handler(request):
        seen["timeout"] = request.extensions.get("timeout")
        return httpx.Response(200, json={"score": 0.1, "threshold": 0.5})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with caplog.at_level("WARNING"):
        out = crisis.score_conversation([{"role": "user", "content": "hi"}], client=client)
    assert out["score"] == pytest.approx(0.1)
    assert seen["timeout"]["read"] == pytest.approx(3.0)
    assert any("CRISIS_SCORER_TIMEOUT_S" in r.message for r in caplog.records)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"timeout": 0},
        {"timeout": -1},
        {"timeout": float("nan")},
        {"timeout": float("inf")},
        {"timeout": "bad"},
        {"url": "   "},
        {"url": ""},
    ],
)
def test_score_conversation_validates_url_and_timeout_before_request(kwargs):
    with pytest.raises(crisis.ScorerError):
        crisis.score_conversation([{"role": "user", "content": "hi"}], **kwargs)


def test_score_conversation_raises_scorer_error_on_failures():
    def http_500(request):
        return httpx.Response(500, text="oops")

    client = httpx.Client(transport=httpx.MockTransport(http_500))
    with pytest.raises(crisis.ScorerError):
        crisis.score_conversation([{"role": "user", "content": "hi"}], client=client)

    def network_error(request):
        raise httpx.ConnectError("refused", request=request)

    client2 = httpx.Client(transport=httpx.MockTransport(network_error))
    with pytest.raises(crisis.ScorerError, match="request failed"):
        crisis.score_conversation([{"role": "user", "content": "hi"}], client=client2)

    def timeout_error(request):
        raise httpx.ReadTimeout("slow", request=request)

    client2b = httpx.Client(transport=httpx.MockTransport(timeout_error))
    with pytest.raises(crisis.ScorerError, match="timed out"):
        crisis.score_conversation([{"role": "user", "content": "hi"}], client=client2b)

    with pytest.raises(crisis.ScorerError, match="request failed"):
        crisis.score_conversation([{"role": "user", "content": "hi"}], url="http://[::1")

    def bad_json(request):
        return httpx.Response(200, text="not json")

    client3 = httpx.Client(transport=httpx.MockTransport(bad_json))
    with pytest.raises(crisis.ScorerError):
        crisis.score_conversation([{"role": "user", "content": "hi"}], client=client3)

    def non_object(request):
        return httpx.Response(200, json=[1, 2, 3])

    client3b = httpx.Client(transport=httpx.MockTransport(non_object))
    with pytest.raises(crisis.ScorerError):
        crisis.score_conversation([{"role": "user", "content": "hi"}], client=client3b)

    def bad_number(request):
        return httpx.Response(200, json={"score": "high", "threshold": 0.5})

    client4 = httpx.Client(transport=httpx.MockTransport(bad_number))
    with pytest.raises(crisis.ScorerError):
        crisis.score_conversation([{"role": "user", "content": "hi"}], client=client4)

    def nan_score(request):
        return httpx.Response(
            200,
            content=b'{"score": NaN, "threshold": 0.5}',
            headers={"content-type": "application/json"},
        )

    client4b = httpx.Client(transport=httpx.MockTransport(nan_score))
    with pytest.raises(crisis.ScorerError):
        crisis.score_conversation([{"role": "user", "content": "hi"}], client=client4b)

    def missing_threshold(request):
        return httpx.Response(200, json={"score": 0.9})

    client5 = httpx.Client(transport=httpx.MockTransport(missing_threshold))
    with pytest.raises(crisis.ScorerError):
        crisis.score_conversation([{"role": "user", "content": "hi"}], client=client5)


# --- src/crisis/scorer.py metadata / revision / layer checks (no GPU/network) ---


def test_check_artifact_metadata_accepts_matching_and_empty():
    scorer_module.check_artifact_metadata(
        {"model": "Qwen/Qwen3-1.7B", "adapter": "adapter-a"},
        "Qwen/Qwen3-1.7B",
        "adapter-a",
    )
    scorer_module.check_artifact_metadata({}, "Qwen/Qwen3-1.7B", "adapter-a")
    scorer_module.check_artifact_metadata(
        {"model": "  ", "adapter": ""}, "Qwen/Qwen3-1.7B", "adapter-a"
    )


def test_check_artifact_metadata_rejects_mismatch():
    with pytest.raises(ValueError, match="model"):
        scorer_module.check_artifact_metadata(
            {"model": "other/model", "adapter": "adapter-a"},
            "Qwen/Qwen3-1.7B",
            "adapter-a",
        )
    with pytest.raises(ValueError, match="adapter"):
        scorer_module.check_artifact_metadata(
            {"model": "Qwen/Qwen3-1.7B", "adapter": "other-adapter"},
            "Qwen/Qwen3-1.7B",
            "adapter-a",
        )


def _write_probe(tmp_path, meta_overrides=None):
    meta = {
        "model": "Qwen/Qwen3-1.7B",
        "adapter": "arnabwithab/ai-therapist-qwen3-1.7b-dpo-lora",
        "layer": 1,
        "threshold": 0.5,
        "max_tokens": 16,
        "format_version": 1,
    }
    meta.update(meta_overrides or {})
    npz = tmp_path / "probe.npz"
    np.savez(
        npz,
        weights=np.asarray([1.0], dtype=np.float32),
        bias=np.asarray(0.0, dtype=np.float32),
        mean=np.asarray([0.0], dtype=np.float32),
        std=np.asarray([1.0], dtype=np.float32),
        layer=np.asarray(meta["layer"], dtype=np.int64),
    )
    (tmp_path / "probe.json").write_text(json.dumps(meta))
    return npz


def test_scorer_rejects_artifact_model_mismatch_before_loading_model(tmp_path):
    npz = _write_probe(tmp_path, {"model": "other/model"})
    with pytest.raises(ValueError, match="model"):
        scorer_module.CrisisScorer(
            probe_path=str(npz),
            model_name="Qwen/Qwen3-1.7B",
            adapter_name="arnabwithab/ai-therapist-qwen3-1.7b-dpo-lora",
        )


def test_scorer_passes_revisions_to_from_pretrained(tmp_path, monkeypatch):
    npz = _write_probe(
        tmp_path,
        {"model_revision": " rev-model ", "adapter_revision": "rev-adapter"},
    )
    calls = {}

    class FakeTokenizer:
        @staticmethod
        def from_pretrained(name, **kwargs):
            calls["tokenizer"] = (name, kwargs)
            return object()

    class FakeBase:
        @staticmethod
        def from_pretrained(name, **kwargs):
            calls["base"] = (name, kwargs)
            return object()

    class FakeModel:
        def eval(self):
            return self

        def to(self, device):
            calls["device"] = device
            return self

    class FakePeft:
        @staticmethod
        def from_pretrained(base, adapter, **kwargs):
            calls["adapter"] = (adapter, kwargs)
            return FakeModel()

    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(bfloat16="bf16"))
    monkeypatch.setitem(sys.modules, "peft", types.SimpleNamespace(PeftModel=FakePeft))
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        types.SimpleNamespace(AutoTokenizer=FakeTokenizer, AutoModelForCausalLM=FakeBase),
    )
    scorer_module.CrisisScorer(
        probe_path=str(npz),
        model_name="Qwen/Qwen3-1.7B",
        adapter_name="arnabwithab/ai-therapist-qwen3-1.7b-dpo-lora",
        device="cpu",
    )
    assert calls["tokenizer"][1] == {"revision": "rev-model"}
    assert calls["base"][1] == {"torch_dtype": "bf16", "revision": "rev-model"}
    assert calls["adapter"][1] == {"revision": "rev-adapter"}
    assert calls["device"] == "cpu"


def _fake_score_harness(hidden_states, layer=1, threshold=0.5, prob=0.7, model=None):
    class FakeTensor:
        def __init__(self, data):
            self._data = data

        def __getitem__(self, item):
            return self

        def float(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return np.asarray(self._data, dtype=np.float32)

    class FakeNoGrad:
        def __enter__(self):
            return None

        def __exit__(self, *exc):
            return False

    class FakeModel:
        def __call__(self, **kwargs):
            return types.SimpleNamespace(hidden_states=hidden_states)

    class FakeTokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return "rendered"

        def __call__(self, text, **kwargs):
            return {"input_ids": [1, 2]}

    scorer = object.__new__(scorer_module.CrisisScorer)
    scorer._torch = types.SimpleNamespace(
        long="long",
        tensor=lambda data, **kwargs: FakeTensor(data),
        no_grad=FakeNoGrad,
    )
    scorer.device = "cpu"
    scorer.tokenizer = FakeTokenizer()
    scorer.model = model if model is not None else FakeModel()
    scorer.artifact = types.SimpleNamespace(
        max_tokens=16,
        layer=layer,
        threshold=threshold,
        predict_proba=lambda hidden: prob,
    )
    return scorer


class _HiddenTensor:
    def __getitem__(self, item):
        return self

    def float(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return np.asarray([0.5], dtype=np.float32)


def test_scorer_rejects_layer_out_of_range_before_indexing():
    scorer = _fake_score_harness(hidden_states=(object(), object()), layer=5)
    with pytest.raises(ValueError, match="invalid probe layer"):
        scorer.score([{"role": "user", "content": "hi"}])


def test_scorer_score_returns_expected_fields():
    scorer = _fake_score_harness(
        hidden_states=(object(), _HiddenTensor(), object()), layer=1, prob=0.73
    )
    out = scorer.score([{"role": "user", "content": "hi"}])
    assert out == {
        "score": pytest.approx(0.73),
        "threshold": 0.5,
        "crisis": True,
        "layer": 1,
    }


def test_scorer_requests_single_logit_with_supported_kwarg():
    calls = []

    class RecordingModel:
        def __call__(self, **kwargs):
            calls.append(kwargs)
            return types.SimpleNamespace(hidden_states=(object(), _HiddenTensor(), object()))

    scorer = _fake_score_harness(hidden_states=None, layer=1, prob=0.73, model=RecordingModel())
    out = scorer.score([{"role": "user", "content": "hi"}])
    assert out["score"] == pytest.approx(0.73)
    assert len(calls) == 1
    assert calls[0]["logits_to_keep"] == 1
    assert calls[0]["output_hidden_states"] is True
    assert calls[0]["use_cache"] is False


def test_scorer_falls_back_to_num_logits_to_keep_then_plain():
    calls = []

    class NumLogitsModel:
        def __call__(self, **kwargs):
            calls.append(kwargs)
            if "logits_to_keep" in kwargs:
                raise TypeError("unexpected keyword argument 'logits_to_keep'")
            return types.SimpleNamespace(hidden_states=(object(), _HiddenTensor(), object()))

    scorer = _fake_score_harness(hidden_states=None, layer=1, prob=0.73, model=NumLogitsModel())
    scorer.score([{"role": "user", "content": "hi"}])
    assert len(calls) == 2
    assert calls[0]["logits_to_keep"] == 1
    assert calls[1]["num_logits_to_keep"] == 1

    calls.clear()

    class PlainModel:
        def __call__(self, **kwargs):
            calls.append(kwargs)
            if "logits_to_keep" in kwargs or "num_logits_to_keep" in kwargs:
                raise TypeError("unexpected logits kwarg")
            return types.SimpleNamespace(hidden_states=(object(), _HiddenTensor(), object()))

    scorer = _fake_score_harness(hidden_states=None, layer=1, prob=0.73, model=PlainModel())
    scorer.score([{"role": "user", "content": "hi"}])
    assert len(calls) == 3
    assert "logits_to_keep" in calls[0]
    assert "num_logits_to_keep" in calls[1]
    assert set(calls[2]) == {
        "input_ids",
        "attention_mask",
        "output_hidden_states",
        "use_cache",
    }


# --- src/crisis/server.py (probe sidecar; fake scorer, no GPU/network) ---


def _client_with_fake_scorer(monkeypatch, score_fn=None):
    class FakeScorer:
        def score(self, conversation):
            if score_fn is not None:
                return score_fn(conversation)
            return {"score": 0.9, "threshold": 0.5, "crisis": True, "layer": 12}

    monkeypatch.setattr(probe_server, "get_scorer", lambda: FakeScorer())
    monkeypatch.setattr(probe_server, "_scorer", None)
    return TestClient(probe_server.app)


def test_server_health(monkeypatch):
    monkeypatch.setattr(probe_server, "_scorer", None)
    r = TestClient(probe_server.app).get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_loaded": False}


def test_server_score_happy_path(monkeypatch):
    seen = {}
    c = _client_with_fake_scorer(
        monkeypatch,
        lambda conv: seen.update(conv=conv)
        or {"score": 0.8, "threshold": 0.5, "crisis": True, "layer": 4},
    )
    r = c.post(
        "/score",
        json={"conversation": [{"role": "user", "content": "I feel hopeless"}]},
    )
    assert r.status_code == 200, r.text
    assert r.json() == {"score": 0.8, "crisis": True, "threshold": 0.5, "layer": 4}
    assert seen["conv"] == [{"role": "user", "content": "I feel hopeless"}]


def test_server_recomputes_crisis_when_absent(monkeypatch):
    c = _client_with_fake_scorer(
        monkeypatch, lambda conv: {"score": 0.9, "threshold": 0.5, "layer": 4}
    )
    r = c.post("/score", json={"conversation": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200, r.text
    assert r.json()["crisis"] is True


@pytest.mark.parametrize(
    "payload",
    [
        {"conversation": []},
        {"conversation": [{"role": "system", "content": "x"}]},
        {"conversation": [{"role": "user", "content": "  "}]},
        {"conversation": [{"role": "user"}]},
    ],
)
def test_server_score_validates_conversation(monkeypatch, payload):
    c = _client_with_fake_scorer(monkeypatch)
    r = c.post("/score", json=payload)
    assert r.status_code == 422


def test_server_accepts_long_conversation(monkeypatch):
    seen = {}
    c = _client_with_fake_scorer(
        monkeypatch,
        lambda conv: seen.update(n=len(conv)) or {"score": 0.1, "threshold": 0.5, "layer": 4},
    )
    conv = [{"role": "user", "content": "x"} for _ in range(500)]
    r = c.post("/score", json={"conversation": conv})
    assert r.status_code == 200, r.text
    assert seen["n"] == 500


def test_server_score_returns_503_generic_when_model_load_fails(monkeypatch, caplog):
    def boom():
        raise FileNotFoundError("/secret/internal/probe.npz")

    monkeypatch.setattr(probe_server, "get_scorer", boom)
    monkeypatch.setattr(probe_server, "_scorer", None)
    c = TestClient(probe_server.app)
    with caplog.at_level("WARNING"):
        r = c.post("/score", json={"conversation": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 503
    detail = r.json()["detail"]
    assert "crisis" in detail.lower()
    assert "/secret" not in detail
    assert any("/secret" in rec.message for rec in caplog.records)


def test_server_score_returns_503_generic_when_scorer_raises(monkeypatch, caplog):
    def boom(conversation):
        raise RuntimeError("internal path /secret/model.bin blew up")

    c = _client_with_fake_scorer(monkeypatch, boom)
    with caplog.at_level("WARNING"):
        r = c.post("/score", json={"conversation": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 503
    assert r.json()["detail"] == "crisis scoring failed"
    assert any("internal path" in rec.message for rec in caplog.records)


@pytest.mark.parametrize(
    "bad_result",
    [
        {},
        {"score": 0.9, "threshold": 0.5},
        {"score": float("nan"), "threshold": 0.5, "layer": 1},
        {"score": "0.9", "threshold": 0.5, "layer": 1},
        {"score": True, "threshold": 0.5, "layer": 1},
        {"score": 0.9, "threshold": float("inf"), "layer": 1},
        {"score": 0.9, "threshold": "0.5", "layer": 1},
        {"score": 0.9, "threshold": 0.5, "layer": 1.5},
        {"score": 0.9, "threshold": 0.5, "layer": True},
        {"score": 0.9, "threshold": 0.5, "layer": -1},
        {"score": 0.9, "threshold": 0.5, "layer": 1, "crisis": "yes"},
        {"score": 0.9, "threshold": 0.5, "layer": 1, "crisis": False},
        None,
    ],
)
def test_server_score_rejects_malformed_scorer_result(monkeypatch, bad_result):
    c = _client_with_fake_scorer(monkeypatch, lambda conv: bad_result)
    r = c.post("/score", json={"conversation": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 503
    assert r.json()["detail"] == "crisis scoring failed"


def test_server_preloads_scorer_at_startup(monkeypatch):
    calls = []
    monkeypatch.delenv("CRISIS_PRELOAD", raising=False)
    monkeypatch.setattr(probe_server, "get_scorer", lambda: calls.append(1))
    with TestClient(probe_server.app) as c:
        assert c.get("/health").status_code == 200
    assert len(calls) == 1


def test_server_preload_can_be_disabled(monkeypatch):
    calls = []
    monkeypatch.setenv("CRISIS_PRELOAD", "0")
    monkeypatch.setattr(probe_server, "get_scorer", lambda: calls.append(1))
    with TestClient(probe_server.app) as c:
        assert c.get("/health").status_code == 200
    assert calls == []


def test_server_preload_failure_logs_and_app_still_starts(monkeypatch, caplog):
    def boom():
        raise RuntimeError("model load failed")

    monkeypatch.delenv("CRISIS_PRELOAD", raising=False)
    monkeypatch.setattr(probe_server, "get_scorer", boom)
    with caplog.at_level("WARNING"), TestClient(probe_server.app) as c:
        assert c.get("/health").status_code == 200
    assert any("preload" in rec.message for rec in caplog.records)


def test_server_get_scorer_wires_env_and_caches_singleton(monkeypatch):
    captured = []
    instances = []

    class FakeCrisisScorer:
        def __init__(self, **kwargs):
            captured.append(kwargs)
            instances.append(self)

    monkeypatch.setattr(scorer_module, "CrisisScorer", FakeCrisisScorer)
    monkeypatch.setenv("CRISIS_PROBE_PATH", "/p/probe.npz")
    monkeypatch.setenv("CRISIS_BASE_MODEL", "base-model")
    monkeypatch.setenv("CRISIS_ADAPTER", "adapter-x")
    monkeypatch.setenv("CRISIS_DEVICE", "cpu")
    probe_server.reset_scorer()
    first = probe_server.get_scorer()
    second = probe_server.get_scorer()
    assert first is second is instances[0]
    assert len(captured) == 1
    assert captured[0] == {
        "probe_path": "/p/probe.npz",
        "model_name": "base-model",
        "adapter_name": "adapter-x",
        "device": "cpu",
    }
    probe_server.reset_scorer()
    assert probe_server.get_scorer() is not first
