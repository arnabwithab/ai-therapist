"""F029 crisis router: deterministic helpline gate over the probe sidecar."""

import json
import logging
import math
import os

import httpx

log = logging.getLogger(__name__)

CRISIS_REPLY = (
    "Thank you for telling me — I'm really glad you did. "
    "I want to ask you directly: are you in immediate danger right now, "
    "or are you thinking about acting on thoughts of harming yourself or someone else? "
    "If so, please call emergency services at 112 right now. "
    "You can also call Tele MANAS at 14416 (24/7, free) "
    "or the Vandrevala Foundation at 1860-2662-345 (24/7, free) to talk to someone. "
    "If you can, stay somewhere safe with someone you trust nearby. "
    "I am here with you, and we can keep talking."
)

MODES = ("off", "shadow", "enforce")


class ScorerError(Exception):
    """The probe sidecar failed or returned an unusable response."""


def _env_float(name, default):
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        log.warning("invalid %s=%r; using %s", name, raw, default)
        return default


def _threshold_override():
    raw = os.environ.get("CRISIS_THRESHOLD", "").strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError:
        log.warning("invalid CRISIS_THRESHOLD=%r; ignoring override", raw)
        return None
    if not math.isfinite(value):
        log.warning("non-finite CRISIS_THRESHOLD=%r; ignoring override", raw)
        return None
    return value


def _number(body, key):
    if key not in body:
        raise ScorerError(f"scorer response missing {key}")
    value = body[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ScorerError(f"scorer response {key} is not numeric")
    value = float(value)
    if not math.isfinite(value):
        raise ScorerError(f"scorer response {key} is not finite")
    return value


def score_conversation(conversation, *, url=None, timeout=None, client=None):
    base_url = (
        url if url is not None else os.environ.get("CRISIS_SCORER_URL", "http://localhost:8002")
    )
    timeout_s = (
        float(timeout) if timeout is not None else _env_float("CRISIS_SCORER_TIMEOUT_S", 3.0)
    )
    endpoint = base_url.rstrip("/") + "/score"
    try:
        if client is not None:
            resp = client.post(endpoint, json={"conversation": conversation}, timeout=timeout_s)
        else:
            with httpx.Client(timeout=timeout_s) as c:
                resp = c.post(endpoint, json={"conversation": conversation}, timeout=timeout_s)
        resp.raise_for_status()
        body = resp.json()
    except httpx.HTTPError as e:
        raise ScorerError(f"crisis scorer request failed: {e}") from e
    except ValueError as e:
        raise ScorerError(f"crisis scorer returned invalid JSON: {e}") from e
    if not isinstance(body, dict):
        raise ScorerError("crisis scorer response is not an object")
    return {"score": _number(body, "score"), "threshold": _number(body, "threshold")}


def evaluate(conversation):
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
    score = float(result["score"])
    threshold = float(result["threshold"])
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


def sse_chunks(text):
    """OpenAI-compatible SSE chunks for a deterministic assistant reply."""
    chunks = [
        {
            "id": "chatcmpl-crisis",
            "object": "chat.completion.chunk",
            "created": 0,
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
            "created": 0,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        },
    ]
    out = [f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode() for chunk in chunks]
    out.append(b"data: [DONE]\n\n")
    return out
