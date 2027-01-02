<h1 align="center">AI counsellor</h1>

<p align="center">Building an AI therapist for India: a system that can hold a supportive counselling conversation in text, while being of value to everyday Indians, leveraging finetuned SLMs, and RAG over Indian counselling techniques. </p>

<p align="center">
  <a href="https://huggingface.co/collections/arnabwithab/counselling-slms"><img src="https://img.shields.io/badge/Models-counselling--slms-yellow?logo=huggingface" alt="counselling SLMs on Hugging Face"></a>
  <img src="https://img.shields.io/badge/python-3.11+-blue?logo=python&logoColor=white" alt="python 3.11+">
  <img src="https://img.shields.io/badge/uv-0.12.19-black?logo=astral&logoColor=white" alt="managed with uv 0.12.19">
  <img src="https://img.shields.io/badge/black-26.10.1-black?logo=python&logoColor=white" alt="formatted with black 26.10.1">
  <img src="https://img.shields.io/badge/FastAPI-0.143.1-009688?logo=fastapi&logoColor=white" alt="FastAPI backend 0.143.1">
</p>

> **Disclaimer:** This is an AI powered tool, not a therapist. It can get things wrong and is not for crisis use. If you or someone you know is struggling: call **112**, **Tele MANAS 14416**, or **Vandrevala Foundation +91-9999-666-555**.



## Get started

**Requirements:** Python 3.11+, `uv`, and a GPU with **min 8 GB VRAM** for the model server.

```bash
# 1. clone & enter
git clone https://github.com/arnabwithab/ai-therapist.git
cd ai-therapist

# 2. install & fetch model
make setup

# 3. build the RAG index
make ingest
```

Then run three processes (three terminals):

```bash
# terminal 1 — model server on :8000 (needs 8GB VRAM)
make model-server

# terminal 2 — backend API on :8001
make serve

# terminal 3 — chat UI at http://localhost:3000
make frontend
```


## Crisis-probe research status (offline)

- **F029 — crisis probe router (`completed`):** deterministic hidden-state probe router with `off` (default) / `shadow` / `enforce` modes (`docs/phase3-plan.md`). Research/offline gate only; not part of the first IJCAI manuscript and not a clinical safety guarantee (fails open on probe/vLLM errors).
- **F030 — Phase 4 layer-wise probing (`completed`):** single-layer selection saturated at layer 20; no replacement of F029 baseline (`docs/phase4-plan.md`).
- **F031 — Phase 5 offline computational study (`in_progress`):** pre-registered sequential trigger policies, train/val context causality/mediation, cross-corpus Hinglish transfer on existing public splits, and selective prefill latency (`docs/phase5-plan.md`). Uses public benchmarks and frozen model weights only; feature status tracked in `docs/features.json`.

> **Helpline note (2027-01-02):** the F029 crisis reply (`backend/core/crisis.py`) and the counsellor prompt now list Vandrevala Foundation **+91 9999 666 555** (official listing; the old `1860-2662-345` was retired). When a turn is crisis-routed, the chat UI also shows a quiet tap-to-call card with 112, Tele MANAS 14416 and Vandrevala. The router stays default `CRISIS_ROUTER=off`.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).
