"""F029 crisis router: deterministic helpline gate over the vLLM hidden-state probe."""

import json
import logging
import math
import numbers
import os
import threading
import time

from src.crisis.hidden_state_io import sweep_hidden_states
from src.crisis.vllm_probe import (
    DEFAULT_HIDDEN_DIR,
    hidden_ttl_s,
    probe_timeout_s,
)

log = logging.getLogger(__name__)

CRISIS_REPLY = (
    "Thank you for telling me — I'm really glad you did. "
    "I want to ask you directly: are you in immediate danger right now, "
    "or are you thinking about acting on thoughts of harming yourself or someone else? "
    "If so, please call emergency services at 112 right now. "
    "You can also call Tele MANAS at 14416 (24/7, free) "
    "or the Vandrevala Foundation at +91 9999 666 555 (24/7, call or WhatsApp) to talk to someone. "
    "If you can, stay somewhere safe with someone you trust nearby. "
    "I am here with you, and we can keep talking."
)

# Structured copy of the numbers in CRISIS_REPLY, for the UI's tap-to-call support card.
# Verified against official pages 2027-01-02 (112 ERSS; Tele MANAS; Vandrevala Foundation).
HELPLINES = [
    {"name": "Emergency", "number": "112", "tel": "tel:112", "note": "immediate danger"},
    {"name": "Tele MANAS", "number": "14416", "tel": "tel:14416", "note": "24/7, free"},
    {
        "name": "Vandrevala Foundation",
        "number": "+91 9999 666 555",
        "tel": "tel:+919999666555",
        "note": "24/7, call or WhatsApp",
    },
]

MODES = ("off", "shadow", "enforce")
DEFAULT_MODEL_ID = "ai-therapist-qwen3-1.7b-dpo"

_probe_client = None
_probe_client_lock = threading.Lock()


class ScorerError(Exception):
    """The crisis hidden-state probe failed or returned an unusable response."""


def _threshold_override():
    raw = os.environ.get("CRISIS_THRESHOLD", "").strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError:
        log.warning("invalid CRISIS_THRESHOLD=%r; ignoring override", raw)
        return None
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        log.warning("invalid CRISIS_THRESHOLD=%r; ignoring override", raw)
        return None
    return value


def _finite_number(value, name):
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ScorerError(f"{name} is not numeric")
    number = float(value)
    if not math.isfinite(number):
        raise ScorerError(f"{name} is not finite")
    return number


def _number(body, key):
    if key not in body:
        raise ScorerError(f"crisis probe response missing {key}")
    return _finite_number(body[key], f"crisis probe response {key}")


def sweep_hidden_files(force=False):
    """Best-effort sweep of unread vLLM hidden-state files in the shared dir."""
    directory = os.environ.get("CRISIS_HIDDEN_DIR", "").strip() or DEFAULT_HIDDEN_DIR
    timeout_s = probe_timeout_s()
    ttl = hidden_ttl_s(timeout_s)
    max_age_s = 0.0 if force else ttl
    try:
        return sweep_hidden_states(directory, max_age_s=max_age_s)
    except Exception as e:  # noqa: BLE001 - best-effort cleanup
        log.warning("crisis hidden-state sweep failed: %s", e)
        return 0


def get_probe_client():
    """Lazy singleton vLLM probe client (artifact loaded on first use)."""
    global _probe_client
    if _probe_client is not None:
        return _probe_client
    with _probe_client_lock:
        if _probe_client is None:
            from src.crisis.vllm_probe import VLLMProbeClient

            _probe_client = VLLMProbeClient()
    return _probe_client


def score_conversation(conversation, client=None):
    try:
        probe = client if client is not None else get_probe_client()
        result = probe.score(conversation)
    except Exception as e:
        raise ScorerError(str(e) or "crisis probe failed") from e
    if not isinstance(result, dict):
        raise ScorerError("crisis probe response is not an object")
    return {"score": _number(result, "score"), "threshold": _number(result, "threshold")}


def evaluate(conversation):
    try:
        sweep_hidden_files()
    except Exception as e:  # noqa: BLE001 - cleanup must never block routing
        log.warning("crisis hidden-state sweep failed: %s", e)
    raw_mode = os.environ.get("CRISIS_ROUTER", "off").strip().lower()
    mode = raw_mode if raw_mode in MODES else "off"
    if raw_mode not in MODES:
        log.warning("unknown CRISIS_ROUTER=%r; defaulting to off", raw_mode)
    if mode == "off":
        return {
            "mode": "off",
            "crisis": False,
            "routed": False,
            "score": None,
            "threshold": None,
            "error": None,
        }
    try:
        result = score_conversation(conversation)
        if not isinstance(result, dict):
            raise ScorerError("scorer result is not a mapping")
        if "score" not in result or "threshold" not in result:
            raise ScorerError("scorer result missing required keys")
        score = _finite_number(result["score"], "scorer result score")
        threshold = _finite_number(result["threshold"], "scorer result threshold")
    except Exception as e:  # noqa: BLE001 — fail open on any scorer failure
        log.warning("crisis scorer failed mode=%s error=%s", mode, e)
        return {
            "mode": mode,
            "crisis": False,
            "routed": False,
            "score": None,
            "threshold": None,
            "error": str(e),
        }
    override = _threshold_override()
    if override is not None:
        threshold = override
    crisis_flag = bool(score >= threshold)
    routed = bool(mode == "enforce" and crisis_flag)
    log.info(
        "crisis route mode=%s score=%.4f threshold=%.4f crisis=%s routed=%s",
        mode,
        score,
        threshold,
        crisis_flag,
        routed,
    )
    return {
        "mode": mode,
        "crisis": crisis_flag,
        "routed": routed,
        "score": score,
        "threshold": threshold,
        "error": None,
    }


def sse_chunks(text, model=DEFAULT_MODEL_ID):
    """OpenAI-compatible SSE chunks for a deterministic assistant reply."""
    created = int(time.time())
    chunks = [
        {
            "id": "chatcmpl-crisis",
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": text},
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": "chatcmpl-crisis",
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        },
    ]
    out = [f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode() for chunk in chunks]
    out.append(b"data: [DONE]\n\n")
    return out
