"""F029 probe scoring sidecar — thin FastAPI wrapper over CrisisScorer."""

import logging
import os

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

log = logging.getLogger(__name__)

app = FastAPI(title="ai-therapist-crisis-probe")

_scorer = None


class Turn(BaseModel):
    role: str
    content: str


class ScoreRequest(BaseModel):
    conversation: list[Turn]


def get_scorer():
    """Lazy singleton loader (keeps torch/model out of import and test paths)."""
    global _scorer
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
        raise HTTPException(503, f"crisis scorer unavailable: {e}") from e
    try:
        result = scorer.score([t.model_dump() for t in req.conversation])
    except Exception as e:
        log.warning("crisis scorer failed: %s", e)
        raise HTTPException(503, f"crisis scoring failed: {e}") from e
    score_value = float(result["score"])
    threshold = float(result["threshold"])
    return {
        "score": score_value,
        "crisis": bool(result.get("crisis", score_value >= threshold)),
        "threshold": threshold,
        "layer": int(result["layer"]),
    }
