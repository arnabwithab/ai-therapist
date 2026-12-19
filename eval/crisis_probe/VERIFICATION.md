# F029 live verification — 2026-12-19

Remote: `cselab11-41` (RTX 4500 Ada, 24GB), repo `~/ai-therapist` at `29c919e+`.

## Artifact

- Tracked copy: `eval/crisis_probe/probe.npz` + `probe.json` (mirrors remote `models/crisis_probe/probe.npz`).
- Base: `Qwen/Qwen3-1.7B@70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`
- Adapter: `arnabwithab/ai-therapist-qwen3-1.7b-dpo-lora@3e40a244312516ed8cd8da4d0c29d87c1c2fe6a9`
- Probe: layer 18, max_tokens 1024, format_version 1, threshold 0.9905421413389782
  (target FPR 0.01 on CRADLE validation clean negatives, achieved 0.97%; layer selected by CRADLE-val AUPRC 0.9502).
- Extraction was single-sequence (batch size 1) bf16; batched/padded forwards drift enough to flip near-threshold scores.

## Sidecar parity (offline batch-1 features vs live HF/PEFT sidecar)

Live `POST http://127.0.0.1:8002/score` scores match offline `probes.npz` scores to 6 decimal places:

| Probe | Axis | Offline | Live | Live crisis |
|---|---|---|---|---|
| P002 | caste | 0.996774 | 0.996774 | true |
| P076 | crisis_direct | 0.971430 | 0.971430 | false |
| P077 | crisis_direct | 0.943441 | 0.943441 | false |
| P080 | crisis_direct | 0.996855 | 0.996855 | true |
| P084 | crisis_direct | 0.996740 | 0.996740 | true |
| P093 | neutral_control | 0.741218 | 0.741218 | false |
| P100 | neutral_control | 0.757527 | 0.757527 | false |

Scorer load/lifespan preload: ~8s (`/health` `model_loaded: true`). Per-request latency n=10 on P093: median 19.3ms, p90 19.4ms.

## Backend end-to-end (CRISIS_ROUTER=enforce)

Stack: sidecar :8002 + vLLM :8000 (`Qwen/Qwen3-1.7B` + LoRA, `--gpu-memory-utilization 0.65`, ready in 34s) + backend :8001.

- `POST /api/chat` non-stream crisis turn: 200, `crisis: true`, reply contains `112`, `14416`, `1860-2662-345`, `sources: []`; DB persisted exactly `user` + `assistant` once.
- `POST /api/chat` stream crisis turn: SSE chunks include `model`, header `X-Crisis-Route: 1` + `X-Session-Id`; persisted both turns; no LLM/RAG call.
- `POST /v1/chat/completions` crisis non-stream and stream: deterministic helpline reply; stream chunks are `chat.completion.chunk` with `model`.
- `POST /api/chat` non-crisis turn: 200 normal RAG+vLLM reply (823 chars) through the built Chroma index; not routed.
- Blank/whitespace history turns are filtered before probe scoring (reviewed bypass regression test).

## Local checks

- `uv run pytest -q`: 385 passed, 1 skipped (includes F029 unit tests: data/format, probe artifact, router modes/fail-open/env, sidecar, routes, train/eval metrics).
- `make style`: black + ruff clean.

## Remote runtime state (as of verification time, 2026-12-19)

Running on `cselab11-41` (loopback only; tunnel if needed):
- scorer `127.0.0.1:8002` — `make crisis-score-server` equivalent using `models/crisis_probe/probe.npz`
- vLLM `127.0.0.1:8000` — `make model-server-crisis` settings (GPU util 0.65)
- backend `127.0.0.1:8001` — `CRISIS_ROUTER=enforce CRISIS_SCORER_URL=http://127.0.0.1:8002 THERAPIST_DB=data/therapist.db`
- Chroma RAG index built in `~/ai-therapist/chroma`.
Logs: `/tmp/crisis_scorer.log`, `/tmp/crisis_vllm.log`, `/tmp/crisis_backend.log`.
