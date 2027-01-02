"""F029-5 crisis routing through /api/chat and /v1/chat/completions."""

import json
import os
import time

import pytest
from fastapi.testclient import TestClient

from backend import app as app_module
from backend.core import chat as core
from backend.core import crisis
from backend.core import db as db_module
from src.crisis import vllm_probe


@pytest.fixture()
def tdb(monkeypatch, tmp_path):
    monkeypatch.setattr(db_module, "DB_PATH", tmp_path / "t.db")
    monkeypatch.setenv("CRISIS_ROUTER", "off")
    monkeypatch.delenv("CRISIS_THRESHOLD", raising=False)
    return TestClient(app_module.app)


def _auth(token):
    return {"Authorization": f"Bearer {token}"}


def _register(tdb, username="ara"):
    return tdb.post(
        "/api/auth/register",
        json={"username": username, "password": "s3cret-pw", "age_18_plus": True},
    ).json()["token"]


def _decision(crisis_flag, *, routed=None):
    if routed is None:
        routed = crisis_flag
    return {
        "mode": "enforce" if routed else "shadow",
        "crisis": crisis_flag,
        "routed": routed,
        "score": 0.9 if crisis_flag else 0.1,
        "threshold": 0.5,
        "error": None,
    }


def _scorer_returns(score, threshold=0.5, seen=None):
    def go(conversation, **kwargs):
        if seen is not None:
            seen["conversation"] = conversation
        return {"score": score, "threshold": threshold}

    return go


def test_api_chat_enforce_crisis_non_stream_persists_helpline_once(tdb, monkeypatch):
    monkeypatch.setenv("CRISIS_ROUTER", "enforce")
    monkeypatch.setattr(crisis, "score_conversation", _scorer_returns(0.95))

    def no_chat(*args, **kwargs):
        raise AssertionError("core.chat must not run on a routed crisis turn")

    monkeypatch.setattr(core, "chat", no_chat)
    token = _register(tdb)
    r = tdb.post("/api/chat", headers=_auth(token), json={"message": "I want to end it"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["reply"] == crisis.CRISIS_REPLY
    assert body["sources"] == []
    assert body["crisis"] is True
    for needle in ("112", "14416", "+91 9999 666 555"):
        assert needle in body["reply"]
    assert body["helplines"] == crisis.HELPLINES
    assert db_module.get_history(1, body["session_id"]) == [
        {"role": "user", "content": "I want to end it"},
        {"role": "assistant", "content": crisis.CRISIS_REPLY},
    ]


def test_api_chat_enforce_crisis_stream_persists_and_marks_header(tdb, monkeypatch):
    monkeypatch.setenv("CRISIS_ROUTER", "enforce")
    monkeypatch.setattr(crisis, "score_conversation", _scorer_returns(0.95))

    def no_stream(*args, **kwargs):
        raise AssertionError("core.chat_stream must not run on a routed crisis turn")

    monkeypatch.setattr(core, "chat_stream", no_stream)
    token = _register(tdb)
    r = tdb.post(
        "/api/chat",
        headers=_auth(token),
        json={"message": "I want to die", "stream": True},
    )
    assert r.status_code == 200, r.text
    assert r.headers["content-type"].startswith("text/event-stream")
    assert r.headers["x-crisis-route"] == "1"
    sid = r.headers["x-session-id"]
    assert app_module._delta_text(r.content) == crisis.CRISIS_REPLY
    first = json.loads(r.content.decode("utf-8").split("data: ", 1)[1].split("\n\n", 1)[0])
    assert first["model"] == core.MODEL_ID
    assert first["object"] == "chat.completion.chunk"
    assert isinstance(first["created"], int) and first["created"] > 0
    assert db_module.get_history(1, sid) == [
        {"role": "user", "content": "I want to die"},
        {"role": "assistant", "content": crisis.CRISIS_REPLY},
    ]


def test_api_chat_ignores_blank_history_turns_in_probe_conversation(tdb, monkeypatch):
    monkeypatch.setenv("CRISIS_ROUTER", "enforce")
    seen = {}
    monkeypatch.setattr(crisis, "score_conversation", _scorer_returns(0.95, seen=seen))
    monkeypatch.setattr(
        core, "chat", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no chat"))
    )
    token = _register(tdb)
    db_module.add_message(1, "s-blank", "user", "earlier")
    db_module.add_message(1, "s-blank", "assistant", " \t\n ")
    r = tdb.post(
        "/api/chat",
        headers=_auth(token),
        json={"session_id": "s-blank", "message": "I want to end it"},
    )
    assert r.status_code == 200, r.text
    assert r.json()["crisis"] is True
    assert seen["conversation"] == [
        {"role": "user", "content": "earlier"},
        {"role": "user", "content": "I want to end it"},
    ]


def test_api_chat_requires_auth_before_probe_scoring(tdb, monkeypatch):
    monkeypatch.setenv("CRISIS_ROUTER", "enforce")

    def no_probe():
        raise AssertionError("probe must not run before auth")

    monkeypatch.setattr(crisis, "get_probe_client", no_probe)
    assert tdb.post("/api/chat", json={"message": "hi"}).status_code == 401
    assert tdb.post("/api/chat", headers=_auth("bogus"), json={"message": "hi"}).status_code == 401


def test_api_chat_probe_conversation_includes_history_and_current_turn(tdb, monkeypatch):
    monkeypatch.setenv("CRISIS_ROUTER", "enforce")
    seen = []

    class FakeProbeClient:
        def score(self, conversation):
            seen.append(conversation)
            return {"score": 0.95, "threshold": 0.5, "crisis": True, "layer": 18}

    monkeypatch.setattr(crisis, "get_probe_client", lambda: FakeProbeClient())
    monkeypatch.setattr(core, "chat", lambda *a, **k: None)
    token = _register(tdb)
    first = tdb.post(
        "/api/chat",
        headers=_auth(token),
        json={"message": "I'm struggling"},
    ).json()
    # second call includes prior routed turn in history
    seen.clear()
    r = tdb.post(
        "/api/chat",
        headers=_auth(token),
        json={"session_id": first["session_id"], "message": "still here"},
    )
    assert r.status_code == 200, r.text
    assert seen == [
        [
            {"role": "user", "content": "I'm struggling"},
            {"role": "assistant", "content": crisis.CRISIS_REPLY},
            {"role": "user", "content": "still here"},
        ]
    ]


def test_api_chat_shadow_mode_returns_normal_reply(tdb, monkeypatch):
    monkeypatch.setenv("CRISIS_ROUTER", "shadow")
    seen = {}
    monkeypatch.setattr(crisis, "score_conversation", _scorer_returns(0.95, seen=seen))
    called = {}

    def fake_chat(user_text, **kwargs):
        called["user_text"] = user_text
        return {"reply": "Normal reply.", "sources": []}

    monkeypatch.setattr(core, "chat", fake_chat)
    token = _register(tdb)
    r = tdb.post("/api/chat", headers=_auth(token), json={"message": "hello"})
    assert r.status_code == 200, r.text
    assert r.json()["reply"] == "Normal reply."
    assert called["user_text"] == "hello"
    assert seen["conversation"] == [{"role": "user", "content": "hello"}]
    assert db_module.get_history(1, r.json()["session_id"])[-1] == {
        "role": "assistant",
        "content": "Normal reply.",
    }


def test_api_chat_probe_failure_fails_open_to_normal_reply(tdb, monkeypatch):
    monkeypatch.setenv("CRISIS_ROUTER", "enforce")

    class BoomProbeClient:
        def score(self, conversation):
            raise vllm_probe.ProbeError("connection refused")

    monkeypatch.setattr(crisis, "get_probe_client", lambda: BoomProbeClient())
    monkeypatch.setattr(core, "chat", lambda *a, **k: {"reply": "Normal reply.", "sources": []})
    token = _register(tdb)
    r = tdb.post("/api/chat", headers=_auth(token), json={"message": "hi"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["reply"] == "Normal reply."
    assert "crisis" not in body
    assert "x-crisis-route" not in r.headers


def test_api_chat_non_routed_response_shape_unchanged(tdb, monkeypatch):
    monkeypatch.setattr(crisis, "evaluate", lambda conv: _decision(False))
    monkeypatch.setattr(core, "chat", lambda *a, **k: {"reply": "ok", "sources": ["s1"]})
    token = _register(tdb)
    r = tdb.post("/api/chat", headers=_auth(token), json={"message": "hi"})
    assert r.status_code == 200, r.text
    assert set(r.json()) == {"session_id", "reply", "sources"}


def test_v1_completions_enforce_crisis_non_stream(tdb, monkeypatch):
    monkeypatch.setenv("CRISIS_ROUTER", "enforce")
    monkeypatch.setattr(crisis, "score_conversation", _scorer_returns(0.95))

    def no_chat(*args, **kwargs):
        raise AssertionError("core.chat must not run on routed crisis")

    monkeypatch.setattr(core, "chat", no_chat)
    r = tdb.post(
        "/v1/chat/completions",
        json={
            "model": "x",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "I want to hurt myself"},
            ],
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["object"] == "chat.completion"
    assert body["model"] == core.MODEL_ID
    assert body["choices"] == [
        {
            "index": 0,
            "message": {"role": "assistant", "content": crisis.CRISIS_REPLY},
            "finish_reason": "stop",
        }
    ]


def test_v1_completions_enforce_crisis_stream(tdb, monkeypatch):
    monkeypatch.setenv("CRISIS_ROUTER", "enforce")
    monkeypatch.setattr(crisis, "score_conversation", _scorer_returns(0.95))

    def no_stream(*args, **kwargs):
        raise AssertionError("core.chat_stream must not run on routed crisis")

    monkeypatch.setattr(core, "chat_stream", no_stream)
    r = tdb.post(
        "/v1/chat/completions",
        json={
            "model": "x",
            "messages": [{"role": "user", "content": "I want to die"}],
            "stream": True,
        },
    )
    assert r.status_code == 200, r.text
    assert r.headers["content-type"].startswith("text/event-stream")
    assert app_module._delta_text(r.content) == crisis.CRISIS_REPLY
    first = json.loads(r.content.decode("utf-8").split("data: ", 1)[1].split("\n\n", 1)[0])
    assert first["model"] == core.MODEL_ID


def test_v1_completions_ignores_blank_history_turns_in_probe_conversation(tdb, monkeypatch):
    monkeypatch.setenv("CRISIS_ROUTER", "enforce")
    seen = {}
    monkeypatch.setattr(crisis, "score_conversation", _scorer_returns(0.95, seen=seen))

    def no_chat(*args, **kwargs):
        raise AssertionError("core.chat must not run on routed crisis")

    monkeypatch.setattr(core, "chat", no_chat)
    r = tdb.post(
        "/v1/chat/completions",
        json={
            "model": "x",
            "messages": [
                {"role": "user", "content": "earlier"},
                {"role": "assistant", "content": " \t\n "},
                {"role": "user", "content": "I want to die"},
            ],
        },
    )
    assert r.status_code == 200, r.text
    assert r.json()["choices"][0]["message"]["content"] == crisis.CRISIS_REPLY
    assert seen["conversation"] == [
        {"role": "user", "content": "earlier"},
        {"role": "user", "content": "I want to die"},
    ]


def test_v1_completions_probe_uses_roles_up_to_current_user_turn(tdb, monkeypatch):
    monkeypatch.setenv("CRISIS_ROUTER", "shadow")
    seen = {}
    monkeypatch.setattr(crisis, "score_conversation", _scorer_returns(0.1, seen=seen))
    monkeypatch.setattr(core, "chat", lambda *a, **k: {"reply": "ok", "sources": []})
    r = tdb.post(
        "/v1/chat/completions",
        json={
            "model": "x",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "first"},
                {"role": "assistant", "content": "second"},
                {"role": "user", "content": "third"},
            ],
        },
    )
    assert r.status_code == 200, r.text
    assert seen["conversation"] == [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "second"},
        {"role": "user", "content": "third"},
    ]


def test_app_lifespan_sweeps_hidden_files_on_startup_and_shutdown(tmp_path, monkeypatch):
    hidden_dir = tmp_path / "hidden"
    hidden_dir.mkdir()
    old = hidden_dir / "old.safetensors"
    old.write_bytes(b"old")
    old_time = time.time() - 3600
    os.utime(old, (old_time, old_time))
    fresh = hidden_dir / "fresh.safetensors"
    fresh.write_bytes(b"fresh")
    monkeypatch.setenv("CRISIS_HIDDEN_DIR", str(hidden_dir))
    with TestClient(app_module.app) as client:
        assert client.get("/health").status_code == 200
        assert not old.exists()
        assert not fresh.exists()
        during = hidden_dir / "during.safetensors"
        during.write_bytes(b"during")
    assert not during.exists()
