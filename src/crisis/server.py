"""F029 probe scoring sidecar — thin FastAPI wrapper over CrisisScorer."""

import logging
import math
import numbers
import os
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

log = logging.getLogger(__name__)

_scorer = None
_scorer_lock = threading.Lock()


def reset_scorer():
    """Drop the cached scorer (test helper / forced reload)."""
    global _scorer
    with _scorer_lock:
        _scorer = None


class Turn(BaseModel):
    role: str
    content: str


class ScoreRequest(BaseModel):
    conversation: list[Turn]


def get_scorer():
    """Lazy singleton loader (keeps torch/model out of import and test paths)."""
    global _scorer
    if _scorer is not None:
        return _scorer
    with _scorer_lock:
        if _scorer is None:
            from src.crisis.scorer import CrisisScorer

            _scorer = CrisisScorer(
                probe_path=os.environ.get("CRISIS_PROBE_PATH", "models/crisis_probe/probe.npz"),
                model_name=os.environ.get("CRISIS_BASE_MODEL", "Qwen/Qwen3-1.7B"),
                adapter_name=os.environ.get(
                    "CRISIS_ADAPTER", "arnabwithab/ai-therapist-qwen3-1.7b-dpo-lora"
                ),
                device=os.environ.get("CRISIS_DEVICE", "cuda"),
            )
    return _scorer


def _preload_enabled():
    raw = os.environ.get("CRISIS_PRELOAD", "1").strip().lower()
    return raw not in ("", "0", "false", "no", "off")


@asynccontextmanager
async def lifespan(app):
    if _preload_enabled():
        try:
            get_scorer()
        except Exception as e:  # noqa: BLE001 — startup survives load failure
            log.warning("crisis scorer preload failed: %s", e)
    yield


app = FastAPI(title="ai-therapist-crisis-probe", lifespan=lifespan)


def _finite_number(value, name):
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"result {name} is not numeric")  # noqa: TRY004
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"result {name} is not finite")
    return number


def _normalize_result(result):
    if not isinstance(result, dict):
        raise ValueError("scorer result is not a mapping")  # noqa: TRY004
    if "score" not in result or "threshold" not in result or "layer" not in result:
        raise ValueError("scorer result missing required keys")
    score_value = _finite_number(result["score"], "score")
    threshold = _finite_number(result["threshold"], "threshold")
    layer_value = result["layer"]
    if isinstance(layer_value, bool) or not isinstance(layer_value, numbers.Integral):
        raise ValueError("result layer is not an integer")  # noqa: TRY004
    layer = int(layer_value)
    if layer < 0:
        raise ValueError("result layer must be non-negative")
    expected_crisis = bool(score_value >= threshold)
    if "crisis" in result:
        crisis_value = result["crisis"]
        if not isinstance(crisis_value, bool):
            raise ValueError("result crisis is not a boolean")
        if crisis_value != expected_crisis:
            raise ValueError("result crisis is inconsistent with score and threshold")
    else:
        crisis_value = expected_crisis
    return {
        "score": score_value,
        "crisis": crisis_value,
        "threshold": threshold,
        "layer": layer,
    }


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _scorer is not None}


@app.post("/score")
def score(req: ScoreRequest):
    if not req.conversation:
        raise HTTPException(422, "conversation must not be empty")
    for turn in req.conversation:
        if turn.role not in ("user", "assistant"):
            raise HTTPException(422, "roles must be 'user' or 'assistant'")
        if not turn.content or not turn.content.strip():
            raise HTTPException(422, "turn content must not be empty")
    try:
        scorer = get_scorer()
    except Exception as e:
        log.warning("crisis scorer load failed: %s", e)
        raise HTTPException(503, "crisis scorer unavailable") from e
    try:
        payload = _normalize_result(scorer.score([t.model_dump() for t in req.conversation]))
    except Exception as e:
        log.warning("crisis scorer failed: %s", e)
        raise HTTPException(503, "crisis scoring failed") from e
    return payload
