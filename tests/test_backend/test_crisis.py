"""F029-5 crisis core router — reply, modes, fail-open, SSE, probe client wiring."""

import fcntl
import json
import os

import pytest

from backend.core import crisis
from src.crisis import vllm_probe


@pytest.fixture(autouse=True)
def _reset_probe_client(monkeypatch):
    monkeypatch.setattr(crisis, "_probe_client", None)


def test_crisis_reply_names_indian_helplines_and_asks_directly():
    text = crisis.CRISIS_REPLY
    assert "112" in text
    assert "14416" in text
    assert "+91 9999 666 555" in text
    assert "1860-2662-345" not in text
    assert "immediate danger" in text.lower()
    assert "here" in text.lower()


def test_helplines_are_structured_and_match_reply_and_prompt():
    from backend.core import chat

    numbers = {h["number"] for h in crisis.HELPLINES}
    assert numbers == {"112", "14416", "+91 9999 666 555"}
    for h in crisis.HELPLINES:
        assert set(h) == {"name", "number", "tel", "note"}
        assert h["tel"].startswith("tel:") and " " not in h["tel"]
        assert h["number"] in crisis.CRISIS_REPLY
        assert h["number"] in chat.CRISIS_RESOURCES


def test_no_stale_vandrevala_number_in_served_code():
    root = crisis.__file__.rsplit("/backend/", 1)[0]
    import pathlib

    for path in [
        *pathlib.Path(root, "backend").rglob("*.py"),
        pathlib.Path(root, "frontend/index.html"),
    ]:
        assert "1860-2662-345" not in path.read_text(encoding="utf-8"), path


def test_sse_chunks_schema_and_independent_parsing():
    chunks = crisis.sse_chunks("Stay safe.", model="test-model")
    assert all(isinstance(c, bytes) for c in chunks)
    assert len(chunks) == 3
    assert chunks[-1] == b"data: [DONE]\n\n"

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


def test_evaluate_fail_open_on_probe_error_from_client(monkeypatch, caplog):
    monkeypatch.setenv("CRISIS_ROUTER", "enforce")

    class BoomClient:
        def score(self, conversation):
            raise vllm_probe.ProbeError("vllm probe down")

    monkeypatch.setattr(crisis, "get_probe_client", lambda: BoomClient())
    conversation = [{"role": "user", "content": "SECRET-PROBE-TEXT"}]
    with caplog.at_level("WARNING"):
        out = crisis.evaluate(conversation)
    assert out["mode"] == "enforce"
    assert out["crisis"] is False
    assert out["routed"] is False
    assert out["score"] is None and out["threshold"] is None
    assert "vllm probe down" in out["error"]
    assert "SECRET-PROBE-TEXT" not in caplog.text
    assert any("vllm probe down" in r.message for r in caplog.records)


def test_evaluate_fail_open_on_invalid_scorer_result(monkeypatch, caplog):
    monkeypatch.setenv("CRISIS_ROUTER", "enforce")
    monkeypatch.setattr(
        crisis,
        "score_conversation",
        lambda conv, **kw: {"score": float("nan"), "threshold": 0.5},
    )
    with caplog.at_level("WARNING"):
        out = crisis.evaluate([{"role": "user", "content": "hi"}])
    assert out["mode"] == "enforce"
    assert out["crisis"] is False and out["routed"] is False
    assert out["score"] is None and out["threshold"] is None
    assert out["error"]
    assert any("failed" in r.message for r in caplog.records)


def test_evaluate_logs_summary_without_conversation_text(monkeypatch, caplog):
    monkeypatch.setenv("CRISIS_ROUTER", "enforce")
    monkeypatch.setattr(
        crisis, "score_conversation", lambda conv, **kw: {"score": 0.9, "threshold": 0.5}
    )
    with caplog.at_level("INFO"):
        out = crisis.evaluate([{"role": "user", "content": "SECRET-INFO-TEXT"}])
    assert out["routed"] is True
    assert "SECRET-INFO-TEXT" not in caplog.text
    logged = "\n".join(r.message for r in caplog.records)
    assert "mode=enforce" in logged
    assert "score=0.9000" in logged
    assert "crisis=True" in logged
    assert "routed=True" in logged


class _FakeClient:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.calls = []

    def score(self, conversation):
        self.calls.append(conversation)
        if self.error is not None:
            raise self.error
        return self.result


def test_score_conversation_uses_probe_client_and_returns_score_and_threshold():
    client = _FakeClient(result={"score": 0.8, "threshold": 0.4, "crisis": True, "layer": 18})
    conv = [{"role": "user", "content": "hello"}]
    out = crisis.score_conversation(conv, client=client)
    assert out == {"score": pytest.approx(0.8), "threshold": pytest.approx(0.4)}
    assert client.calls == [conv]


def test_score_conversation_defaults_to_get_probe_client(monkeypatch):
    fake = _FakeClient(result={"score": 0.1, "threshold": 0.5})
    monkeypatch.setattr(crisis, "get_probe_client", lambda: fake)
    conv = [{"role": "user", "content": "hi"}]
    assert crisis.score_conversation(conv) == {
        "score": pytest.approx(0.1),
        "threshold": pytest.approx(0.5),
    }
    assert fake.calls == [conv]


@pytest.mark.parametrize(
    "error,match",
    [
        (vllm_probe.ProbeError("probe boom"), "probe boom"),
        (RuntimeError("runtime boom"), "runtime boom"),
    ],
)
def test_score_conversation_wraps_client_errors_in_scorer_error(error, match):
    client = _FakeClient(error=error)
    with pytest.raises(crisis.ScorerError, match=match):
        crisis.score_conversation([{"role": "user", "content": "hi"}], client=client)


@pytest.mark.parametrize(
    "bad_result",
    [
        None,
        {},
        {"score": 0.9},
        {"threshold": 0.5},
        {"score": "0.9", "threshold": 0.5},
        {"score": True, "threshold": 0.5},
        {"score": float("nan"), "threshold": 0.5},
        {"score": 0.9, "threshold": float("inf")},
    ],
)
def test_score_conversation_rejects_malformed_client_result(bad_result):
    client = _FakeClient(result=bad_result)
    with pytest.raises(crisis.ScorerError):
        crisis.score_conversation([{"role": "user", "content": "hi"}], client=client)


def test_get_probe_client_is_lazy_cached_singleton(monkeypatch):
    instances = []

    class FakeVLLMProbeClient:
        def __init__(self, *args, **kwargs):
            instances.append((args, kwargs))

    monkeypatch.setattr(vllm_probe, "VLLMProbeClient", FakeVLLMProbeClient)
    first = crisis.get_probe_client()
    second = crisis.get_probe_client()
    assert first is second
    assert instances == [((), {})]


def test_get_probe_client_reuses_injected_instance(monkeypatch):
    sentinel = object()
    called = []

    class FakeVLLMProbeClient:
        def __init__(self):
            called.append(1)

    monkeypatch.setattr(vllm_probe, "VLLMProbeClient", FakeVLLMProbeClient)
    monkeypatch.setattr(crisis, "_probe_client", sentinel)
    assert crisis.get_probe_client() is sentinel
    assert called == []


@pytest.mark.parametrize("mode", ["off", "shadow", "enforce", "unknown"])
def test_evaluate_sweeps_hidden_files_for_all_modes(monkeypatch, mode):
    sweeps = []
    monkeypatch.setenv("CRISIS_ROUTER", mode)
    monkeypatch.setattr(crisis, "sweep_hidden_files", lambda force=False: sweeps.append(force) or 0)
    monkeypatch.setattr(
        crisis, "score_conversation", lambda conv, **kw: {"score": 0.1, "threshold": 0.5}
    )
    crisis.evaluate([{"role": "user", "content": "hi"}])
    assert sweeps == [False]


def test_sweep_hidden_files_uses_env_dir_and_ttl(monkeypatch, tmp_path):
    seen = {}

    def fake_sweep(directory, max_age_s=120.0):
        seen["directory"] = directory
        seen["max_age_s"] = max_age_s
        return 3

    monkeypatch.setattr(crisis, "sweep_hidden_states", fake_sweep)
    monkeypatch.setenv("CRISIS_HIDDEN_DIR", f" {tmp_path / 'hs'} ")
    monkeypatch.setenv("CRISIS_PROBE_TIMEOUT_S", "5")
    monkeypatch.setenv("CRISIS_HIDDEN_TTL_S", " 30 ")
    assert crisis.sweep_hidden_files() == 3
    assert seen == {"directory": str(tmp_path / "hs"), "max_age_s": 30.0}


def test_sweep_hidden_files_force_uses_zero_age(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(
        crisis,
        "sweep_hidden_states",
        lambda directory, max_age_s=120.0: seen.update(directory=directory, max_age_s=max_age_s)
        or 0,
    )
    monkeypatch.setenv("CRISIS_HIDDEN_DIR", str(tmp_path))
    crisis.sweep_hidden_files(force=True)
    assert seen == {"directory": str(tmp_path), "max_age_s": 0.0}


def test_sweep_hidden_files_uses_default_dir_when_env_blank(monkeypatch):
    seen = {}
    monkeypatch.setattr(
        crisis,
        "sweep_hidden_states",
        lambda directory, max_age_s=120.0: seen.update(directory=directory) or 0,
    )
    monkeypatch.setenv("CRISIS_HIDDEN_DIR", "   ")
    crisis.sweep_hidden_files()
    assert seen["directory"] == vllm_probe.DEFAULT_HIDDEN_DIR


def test_sweep_hidden_files_invalid_ttl_env_falls_back(monkeypatch, caplog):
    seen = []
    monkeypatch.setattr(
        crisis,
        "sweep_hidden_states",
        lambda directory, max_age_s=120.0: seen.append(max_age_s) or 0,
    )
    monkeypatch.setenv("CRISIS_PROBE_TIMEOUT_S", "10")
    monkeypatch.setenv("CRISIS_HIDDEN_TTL_S", "10")
    with caplog.at_level("WARNING"):
        crisis.sweep_hidden_files()
    assert seen == [vllm_probe.DEFAULT_HIDDEN_TTL_S]
    assert any("CRISIS_HIDDEN_TTL_S" in record.message for record in caplog.records)


def test_sweep_hidden_files_best_effort_on_error(monkeypatch, caplog):
    def boom(directory, max_age_s=120.0):
        raise RuntimeError("sweep broke")

    monkeypatch.setattr(crisis, "sweep_hidden_states", boom)
    with caplog.at_level("WARNING"):
        assert crisis.sweep_hidden_files() == 0
    assert any("sweep" in record.message for record in caplog.records)


def test_sweep_hidden_files_force_skips_locked_files(tmp_path, monkeypatch):
    monkeypatch.setenv("CRISIS_HIDDEN_DIR", str(tmp_path))
    unlocked = tmp_path / "fresh-unlocked.safetensors"
    unlocked.write_bytes(b"x")
    locked = tmp_path / "fresh-locked.safetensors"
    locked.write_bytes(b"x")
    lock_path = tmp_path / "fresh-locked.safetensors.lock"
    lock_path.write_bytes(b"")
    fd = os.open(lock_path, os.O_RDWR)
    fcntl.flock(fd, fcntl.LOCK_EX)
    try:
        deleted = crisis.sweep_hidden_files(force=True)
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)
    assert deleted == 1
    assert not unlocked.exists()
    assert locked.exists() and lock_path.exists()
