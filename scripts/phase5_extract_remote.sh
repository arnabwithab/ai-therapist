#!/usr/bin/env bash
# Phase 5 Stage 2 (run ON the GPU box, inside the repo): vLLM server batch.
# Order pinned (plan §15.3 H1): server-start -> build-label-free-inputs -> build-context-inputs
# -> latency-bench -> extract (5 jobs) -> stop + GPU memory check (torch.cuda.mem_get_info).
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd "$(git rev-parse --show-toplevel)"

RUN=(uv run --no-sync --frozen python -m src.crisis.phase5_run)

stop_server() {
  local rc=$?
  uv run --no-sync --frozen python -m src.crisis.phase5_vllm_server stop || true
  exit "$rc"
}
trap stop_server EXIT

"${RUN[@]}" --stage server-start
"${RUN[@]}" --stage build-label-free-inputs
"${RUN[@]}" --stage build-context-inputs
"${RUN[@]}" --stage latency-bench
"${RUN[@]}" --stage extract

uv run --no-sync --frozen python -m src.crisis.phase5_vllm_server stop
uv run --no-sync --frozen python -m src.crisis.phase5_vllm_server check-gpu
