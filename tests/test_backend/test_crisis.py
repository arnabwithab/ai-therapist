"""F029-5 crisis core router — reply text, modes, fail-open, SSE, scorer server."""

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from backend import app as app_module
from backend.core import crisis
from src.crisis import server as probe_server


def test_crisis_reply_names_indian_helplines_and_asks_directly():
    text = crisis.CRISIS_REPLY
    assert "112" in text
    assert "14416" in text
    assert "1860-2662-345" in text
    assert "immediate danger" in text.lower()
    assert "here" in text.lower()


def test_sse_chunks_parse_through_backend_delta_text():
    chunks = crisis.sse_chunks("Stay safe.")
    assert all(isinstance(c, bytes) for c in chunks)
    assert len(chunks) == 3
    assert chunks[-1] == b"data: [DONE]\n\n"
    assert b'"finish_reason": "stop"' in chunks[1] or b'"finish_reason":"stop"' in chunks[1]
    assert app_module._delta_text(b"".join(chunks)) == "Stay safe."
    # First event has role + content, second carries finish_reason stop.
    first = json.loads(chunks[0].decode().split("data: ", 1)[1].strip())
    assert first["choices"][0]["delta"] == {"role": "assistant", "content": "Stay safe."}
    second = json.loads(chunks[1].decode().split("data: ", 1)[1].strip())
    assert second["choices"][0]["delta"] == {}
    assert second["choices"][0]["finish_reason"] == "stop"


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


def test_score_conversation_raises_scorer_error_on_failures():
    def http_500(request):
        return httpx.Response(500, text="oops")

    client = httpx.Client(transport=httpx.MockTransport(http_500))
    with pytest.raises(crisis.ScorerError):
        crisis.score_conversation([{"role": "user", "content": "hi"}], client=client)

    def network_error(request):
        raise httpx.ConnectError("refused", request=request)

    client2 = httpx.Client(transport=httpx.MockTransport(network_error))
    with pytest.raises(crisis.ScorerError):
        crisis.score_conversation([{"role": "user", "content": "hi"}], client=client2)

    def bad_json(request):
        return httpx.Response(200, text="not json")

    client3 = httpx.Client(transport=httpx.MockTransport(bad_json))
    with pytest.raises(crisis.ScorerError):
        crisis.score_conversation([{"role": "user", "content": "hi"}], client=client3)

    def bad_number(request):
        return httpx.Response(200, json={"score": "high", "threshold": 0.5})

    client4 = httpx.Client(transport=httpx.MockTransport(bad_number))
    with pytest.raises(crisis.ScorerError):
        crisis.score_conversation([{"role": "user", "content": "hi"}], client=client4)

    def missing_threshold(request):
        return httpx.Response(200, json={"score": 0.9})

    client5 = httpx.Client(transport=httpx.MockTransport(missing_threshold))
    with pytest.raises(crisis.ScorerError):
        crisis.score_conversation([{"role": "user", "content": "hi"}], client=client5)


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


def test_server_score_returns_503_when_model_load_fails(monkeypatch):
    def boom():
        raise FileNotFoundError("models/crisis_probe/probe.npz")

    monkeypatch.setattr(probe_server, "get_scorer", boom)
    monkeypatch.setattr(probe_server, "_scorer", None)
    c = TestClient(probe_server.app)
    r = c.post("/score", json={"conversation": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 503
    assert "crisis" in r.json()["detail"].lower()
