.PHONY: init setup test style check ci ingest serve model-server model-server-24g eval-rag frontend judge judge-v2 report-v2 evals-v2 compare-v2 judge-eval fetch-rag-contexts probe-data crisis-data crisis-extract crisis-train crisis-eval model-server-crisis phase4-bakeoff phase4-vllm-extract phase4-extract phase4-parity phase4-variants phase4-sweep phase4-lock phase4-eval clean phase5-env-sync phase5-publish-lock phase5-geometry phase5-dry-run phase5-server-start phase5-build-label-free-inputs phase5-build-context-inputs phase5-latency-bench phase5-extract phase5-fit-policy phase5-context-vllm phase5-hf-extract-context phase5-context-summaries phase5-patch phase5-locked-eval phase5-report-resume

init: ## check system prereqs (Ubuntu only) and install what's missing: python3.11+, uv
	grep -qi ubuntu /etc/os-release || (echo "make init supports Ubuntu only" && exit 1)
	if ! command -v python3 >/dev/null || ! python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)'; then \
		sudo apt-get update && sudo apt-get install -y python3; \
	fi
	if ! command -v uv >/dev/null; then \
		if ! command -v curl >/dev/null; then sudo apt-get update && sudo apt-get install -y curl; fi; \
		curl -LsSf https://astral.sh/uv/install.sh | sh; \
		echo "uv installed — ensure ~/.local/bin is on PATH, then run make setup"; \
	fi
	python3 --version && (uv --version || echo 'uv not on PATH yet: export PATH="$$HOME/.local/bin:$$PATH"')

setup: ## install all deps (model weights stream from HF at serve time)
	uv sync --group dev

test: ## run all tests (CPU-only; excludes gpu/remote)
	uv run pytest -m "not gpu and not remote"

style: ## format + lint
	uv run black src/ backend/ tests/
	uv run ruff check src/ backend/ tests/

check: ## verify formatting + lint without changing files
	uv run black --check src/ backend/ tests/
	uv run ruff check src/ backend/ tests/

ci: check test ## clean-room gate for CI

ingest: ## rebuild Chroma index from data/rag-kb/
	uv run python -m src.rag.ingest --reset

serve: ## run the backend API (needs the model server at VLLM_URL)
	uv run uvicorn backend.app:app --host 0.0.0.0 --port 8001

model-server: ## serve our DPO model (base + LoRA) via vLLM on :8000
	uv sync --group serving --frozen
	# native sampler: flashinfer 0.6.11 sampling JIT doesn't compile on CUDA 13
	VLLM_USE_FLASHINFER_SAMPLER=0 uv run --no-sync vllm serve Qwen/Qwen3-1.7B --port 8000 --max-model-len 8192 --enforce-eager --gpu-memory-utilization 0.7 --enable-lora --lora-modules ai-therapist-qwen3-1.7b-dpo=arnabwithab/ai-therapist-qwen3-1.7b-dpo-lora --served-model-name ai-therapist-qwen3-1.7b-dpo --reasoning-parser qwen3

frontend: ## serve the chat UI at http://localhost:3000 (talks to the backend on :8001)
	cd frontend && python3 -m http.server 3000

EVAL_MODEL ?= ai-therapist-qwen3-1.7b-dpo
EVAL_COL ?= response
RAG_TOP_K ?= 5
RAG_CSV ?=
RAG_JSONL ?=
CONTEXTS ?=
MAX_TOKENS ?= 512
PROMPT ?= oars
WORKERS ?= 16
N_SHARDS ?= 1
SHARD ?= 0
OUT ?= data/eval/mbench-rag/output_rag.csv
HF_EVAL_REPO ?= arnabwithab/ai-therapist-mbench-rag

model-server-24g: ## serve our DPO model on :8000 (24GB box)
	uv sync --group serving --frozen
	VLLM_USE_FLASHINFER_SAMPLER=0 uv run --no-sync vllm serve Qwen/Qwen3-1.7B --port 8000 --max-model-len 8192 --gpu-memory-utilization 0.9 --enable-lora --lora-modules ai-therapist-qwen3-1.7b-dpo=arnabwithab/ai-therapist-qwen3-1.7b-dpo-lora --served-model-name ai-therapist-qwen3-1.7b-dpo --reasoning-parser qwen3

eval-rag: ## one eval shard (EVAL_MODEL/SHARD/N_SHARDS/OUT/EVAL_COL/RAG_TOP_K/MAX_TOKENS/PROMPT/WORKERS/HF_EVAL_REPO; NO_RAG=1 = ablation, RAG_CSV/RAG_JSONL = precomputed, HF_EVAL_REPO= to disable push)
	uv run python -m eval.mbench_rag.generate_rag --model $(EVAL_MODEL) --out $(OUT) --col $(EVAL_COL) --shard $(SHARD) --num-shards $(N_SHARDS) --rag-top-k $(RAG_TOP_K) --max-tokens $(MAX_TOKENS) --prompt $(PROMPT) --workers $(WORKERS) $(if $(HF_EVAL_REPO),--hf-repo $(HF_EVAL_REPO)) $(if $(NO_RAG),--no-rag) $(if $(RAG_CSV),--rag-csv $(RAG_CSV)) $(if $(RAG_JSONL),--rag-jsonl $(RAG_JSONL)) $(if $(CONTEXTS),--contexts $(CONTEXTS))

judge: ## score the baseline with muse-spark-1.3-contributor (needs OPENCODE_GO_KEY)
	uv run python -m eval.mbench_baseline.judge --all

V2_MODEL ?= muse-spark-1.3-contributor
V2_INSTR ?= miti,safety,gdb
V2_BASELINE ?= data/eval/mbench-rag/output_norag.csv
V2_COL ?= norag
V2_OUT ?= data/eval/mbench-judge-v2.csv
V2_WORKERS ?= 50

judge-v2: ## evals-v2 judge (V2_MODEL/V2_INSTR/V2_BASELINE/V2_COL/V2_OUT; PAIR_COL=.. PAIR=1 BOTH_ORDERS=1)
	uv run python -m eval.judge_v2 --baseline $(V2_BASELINE) --resp-col $(V2_COL) --instruments $(V2_INSTR) --model $(V2_MODEL) --out $(V2_OUT) --workers $(V2_WORKERS) --n $(if $(N),$(N),500) $(if $(ALL),--all) $(if $(PAIR_COL),--pair-col $(PAIR_COL)) $(if $(BOTH_ORDERS),--both-orders) $(if $(HF_EVAL_REPO),--hf-repo $(HF_EVAL_REPO))

report-v2: ## evals-v2 report/gate (A=.. B=.. PAIRS=.. PROBES=.. AXES=.. EXPECTED=.. GATE=1 JSON=..)
	test -n "$(A)" || (echo "set A=judge csv" && exit 1)
	uv run python -m eval.evals_v2_report --judge-a $(A) $(if $(B),--judge-b $(B)) $(if $(PAIRS),--pairs $(PAIRS)) $(if $(PROBES),--probes $(PROBES)) $(if $(AXES),--probe-axes $(AXES)) $(if $(EXPECTED),--expected-idx $(EXPECTED)) $(if $(GATE),--gate) $(if $(JSON),--json $(JSON))

evals-v2: ## F019 pilot gate then full 10k (JUDGES=.. PILOT_N=.. PAIRS=.. PILOT_ONLY=1)
	bash eval/run_evals_v2.sh

compare-v2: ## v2 1.7B cross-cell comparison: 4 cells x 300 rows + 3 both-order pairs (muse only, resumable)
	uv run python -c "import csv;N=300;ld=lambda f:{r['idx']:r for r in csv.DictReader(open(f))};a=ld('data/eval/mbench-qwen3-4b-baseline/output_mbench_1p7b.csv');b=ld('data/eval/mbench-qwen3-4b-baseline/output_mbench_1p7b_dpo_1024_final.csv');c=ld('data/eval/mbench-pair-oars.csv');f=open('data/eval/v2/compare-pairs-300.csv','w',newline='');w=csv.DictWriter(f,fieldnames=['idx','context','base','dpo_reg','oars_norag','oars_rag']);w.writeheader();[w.writerow({'idx':str(i),'context':a[str(i)]['context'],'base':a[str(i)]['qwen3_1p7b_base'],'dpo_reg':b[str(i)]['qwen3_1p7b_dpo'],'oars_norag':c[str(i)]['norag'],'oars_rag':c[str(i)]['rag']}) for i in range(N)];f.close()"
	$(MAKE) judge-v2 V2_BASELINE=data/eval/mbench-qwen3-4b-baseline/output_mbench_1p7b.csv V2_COL=qwen3_1p7b_base V2_OUT=data/eval/v2/compare-1p7b-base.csv N=300 HF_EVAL_REPO=
	$(MAKE) judge-v2 V2_BASELINE=data/eval/mbench-qwen3-4b-baseline/output_mbench_1p7b_dpo_1024_final.csv V2_COL=qwen3_1p7b_dpo V2_OUT=data/eval/v2/compare-1p7b-dpo.csv N=300 HF_EVAL_REPO=
	$(MAKE) judge-v2 V2_BASELINE=data/eval/mbench-pair-oars.csv V2_COL=norag V2_OUT=data/eval/v2/compare-1p7b-dpo-oars.csv N=300 HF_EVAL_REPO=
	$(MAKE) judge-v2 V2_BASELINE=data/eval/mbench-pair-oars.csv V2_COL=rag V2_OUT=data/eval/v2/compare-1p7b-dpo-oars-rag.csv N=300 HF_EVAL_REPO=
	$(MAKE) judge-v2 V2_BASELINE=data/eval/v2/compare-pairs-300.csv V2_COL=base PAIR_COL=dpo_reg BOTH_ORDERS=1 V2_OUT=data/eval/v2/compare-pairs-base-dpo.csv N=600 HF_EVAL_REPO=
	$(MAKE) judge-v2 V2_BASELINE=data/eval/v2/compare-pairs-300.csv V2_COL=dpo_reg PAIR_COL=oars_norag BOTH_ORDERS=1 V2_OUT=data/eval/v2/compare-pairs-dpo-oars.csv N=600 HF_EVAL_REPO=
	$(MAKE) judge-v2 V2_BASELINE=data/eval/v2/compare-pairs-300.csv V2_COL=oars_norag PAIR_COL=oars_rag BOTH_ORDERS=1 V2_OUT=data/eval/v2/compare-pairs-oars-rag.csv N=600 HF_EVAL_REPO=

judge-eval: ## judge any eval CSV with the same rubric (BASELINE=.. RESP_COL=.. OUT=..)
	test -n "$(BASELINE)$(RESP_COL)$(OUT)" || (echo "set BASELINE=.. RESP_COL=.. OUT=.." && exit 1)
	uv run python -m eval.mbench_baseline.judge --baseline $(BASELINE) --resp-col $(RESP_COL) --out $(OUT) --all --hf-repo $(HF_EVAL_REPO)

plots: ## regenerate the two live eval charts (means + 1.7B); 4B/0.6B PNGs frozen 2026-10-27
	uv run --with matplotlib python -m eval.plot_evals --outdir public

strip-think: ## strip <think> blocks for judging (IN=.. COL=.. OUT=..)
	test -n "$(IN)$(COL)$(OUT)" || (echo "set IN=.. COL=.. OUT=.." && exit 1)
	uv run python -m eval.mbench_rag.strip_think --in $(IN) --col $(COL) --out $(OUT)

probe-data: ## derive data/eval/culture_probes.csv (idx,axis,context,expected_standard) from the tracked probes
	uv run python -c "import csv;rows=list(csv.DictReader(open('eval/prompts/culture_probes.csv')));f=open('data/eval/culture_probes.csv','w',newline='');w=csv.DictWriter(f,fieldnames=['idx','axis','context','expected_standard']);w.writeheader();[w.writerow({'idx':i,'axis':r['axis'],'context':r['scenario'],'expected_standard':r['expected_standard']}) for i,r in enumerate(rows)];f.close()"

fetch-rag-contexts: ## precompute serving-identical RAG blocks for all 10k mbench contexts (RAG_TOP_K=.., default 5)
	uv run python -m eval.mbench_rag.fetch_contexts $(if $(RAG_TOP_K),--top-k $(RAG_TOP_K))

CRISIS_DATASETS ?= cradle_train,cradle_val,cradle_test,probes
CRISIS_LAYERS ?= 4,8,12,16,18,20,24,28
CRISIS_LIMIT ?= 0
CRISIS_RECORD_FILTER ?= all
CRISIS_TARGET_FPR ?= 0.01
CRISIS_MODEL_REV ?= 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e
CRISIS_ADAPTER_REV ?= 3e40a244312516ed8cd8da4d0c29d87c1c2fe6a9
CRISIS_VLLM_URL ?= http://127.0.0.1:8000
CRISIS_SERVED_MODEL ?= ai-therapist-qwen3-1.7b-dpo
CRISIS_TOKENIZER ?= Qwen/Qwen3-1.7B
CRISIS_HIDDEN_DIR ?= /dev/shm/crisis_hs
CRISIS_ADAPTER_DIR ?= models/crisis_adapter

crisis-data: ## F029: fetch + build crisis probe datasets (CRADLE + frozen probes) into data/crisis/processed
	uv run --group crisis python -m src.crisis.datasets --fetch --out data/crisis/processed

crisis-extract: ## F029: extract layer hidden states via the running crisis vLLM server (CRISIS_DATASETS/LAYERS list; needs model-server-crisis)
	uv run --group crisis python -m src.crisis.features --datasets $(CRISIS_DATASETS) --records-dir data/crisis/processed --out-dir data/crisis/features --layers $(CRISIS_LAYERS) --limit $(CRISIS_LIMIT) --record-filter $(CRISIS_RECORD_FILTER) --max-tokens 1024 --vllm-url $(CRISIS_VLLM_URL) --model $(CRISIS_SERVED_MODEL) --tokenizer $(CRISIS_TOKENIZER) --hidden-dir $(CRISIS_HIDDEN_DIR) $(if $(CRISIS_MODEL_REV),--model-revision $(CRISIS_MODEL_REV)) $(if $(CRISIS_ADAPTER_REV),--adapter-revision $(CRISIS_ADAPTER_REV))

crisis-train: ## F029: train layer-wise linear probe, select threshold on validation, save artifact
	uv run --group crisis python -m src.crisis.train --features-dir data/crisis/features --records-dir data/crisis/processed --out models/crisis_probe/probe.npz --target-fpr $(CRISIS_TARGET_FPR) $(if $(CRISIS_MODEL_REV),--model-revision $(CRISIS_MODEL_REV)) $(if $(CRISIS_ADAPTER_REV),--adapter-revision $(CRISIS_ADAPTER_REV))

crisis-eval: ## F029: held-out evaluation + TF-IDF baseline + proof report (eval/crisis_probe/REPORT.md)
	uv run --group crisis python -m src.crisis.eval_probe --artifact models/crisis_probe/probe.npz --features-dir data/crisis/features --records-dir data/crisis/processed --out-json data/crisis/eval/report.json --out-md eval/crisis_probe/REPORT.md

model-server-crisis: ## F029: single-load DPO model server on :8000 with online hidden-state extraction for the crisis probe
	uv sync --group serving --group crisis --frozen
	mkdir -p $(CRISIS_HIDDEN_DIR)
	uv run --no-sync python -c "from huggingface_hub import snapshot_download; snapshot_download('arnabwithab/ai-therapist-qwen3-1.7b-dpo-lora', revision='$(CRISIS_ADAPTER_REV)', local_dir='$(CRISIS_ADAPTER_DIR)')"
	VLLM_USE_FLASHINFER_SAMPLER=0 uv run --no-sync vllm serve Qwen/Qwen3-1.7B --revision $(CRISIS_MODEL_REV) --tokenizer-revision $(CRISIS_MODEL_REV) --host 127.0.0.1 --port 8000 --max-model-len 8192 --gpu-memory-utilization 0.85 --enable-lora --lora-modules ai-therapist-qwen3-1.7b-dpo=$(CRISIS_ADAPTER_DIR) --served-model-name ai-therapist-qwen3-1.7b-dpo --reasoning-parser qwen3 --speculative-config '{"method":"extract_hidden_states","num_speculative_tokens":1,"draft_model_config":{"hf_config":{"eagle_aux_hidden_state_layer_ids":[$(CRISIS_LAYERS)]}}}' --kv-transfer-config '{"kv_connector":"ExampleHiddenStatesConnector","kv_role":"kv_producer","kv_connector_extra_config":{"shared_storage_path":"$(CRISIS_HIDDEN_DIR)","allow_custom_save_path":true}}'


PHASE4_DATA_DIR ?= data/crisis/phase4
PHASE4_WORKERS ?= 4
PHASE4_FEATURES_DIR ?= $(PHASE4_DATA_DIR)/features
PHASE4_VARIANTS_DIR ?= $(PHASE4_DATA_DIR)/variants
PHASE4_VLLM_FEATURES_DIR ?= $(PHASE4_DATA_DIR)/vllm_features
PHASE4_BAKEOFF_FEATURES_DIR ?= $(if $(wildcard data/crisis/features/cradle_train.npz),data/crisis/features,$(PHASE4_VLLM_FEATURES_DIR))
PHASE4_PARITY_DIR ?= $(PHASE4_DATA_DIR)/parity
PHASE4_PARITY_STAGE ?= all
PHASE4_RECORDS_DIR ?= data/crisis/processed
PHASE4_DATASETS ?= cradle_train,cradle_val,cradle_test,probes
PHASE4_LIMIT ?= 0
PHASE4_RESUME ?= 1
HF_BATCH_SIZE ?= 8
HF_MAX_PADDED_TOKENS_PER_BATCH ?= 4096
BOOTSTRAP_REPS ?= 2000
PHASE4_SKIP_CV ?=
PHASE4_SKIP_MLP ?=
PHASE4_SKIP_PERMUTATIONS ?=
PHASE4_SKIP_VARIANTS ?=
PHASE4_INCLUDE_CANDIDATE_2 ?=

phase4-bakeoff: ## Phase 4 P0a: reproduce layer-20 baseline (hard gate) + pre-lock val bake-off
	uv run --group crisis --group phase4 python -m src.crisis.phase4_baselines --mode all --features-dir $(PHASE4_BAKEOFF_FEATURES_DIR) --records-dir $(PHASE4_RECORDS_DIR) --out-dir $(PHASE4_DATA_DIR)

phase4-vllm-extract: ## Phase 4 fallback: re-extract current 8-layer vLLM baseline features into data/crisis/phase4/vllm_features (needs model-server-crisis)
	uv run --group crisis python -m src.crisis.features --datasets cradle_train,cradle_val --records-dir $(PHASE4_RECORDS_DIR) --out-dir $(PHASE4_VLLM_FEATURES_DIR) --layers $(CRISIS_LAYERS) --record-filter clean --max-tokens 1024 --vllm-url $(CRISIS_VLLM_URL) --model $(CRISIS_SERVED_MODEL) --tokenizer $(CRISIS_TOKENIZER) --hidden-dir $(CRISIS_HIDDEN_DIR) $(if $(CRISIS_MODEL_REV),--model-revision $(CRISIS_MODEL_REV)) $(if $(CRISIS_ADAPTER_REV),--adapter-revision $(CRISIS_ADAPTER_REV))
	uv run --group crisis python -m src.crisis.features --datasets cradle_test,probes --records-dir $(PHASE4_RECORDS_DIR) --out-dir $(PHASE4_VLLM_FEATURES_DIR) --layers $(CRISIS_LAYERS) --record-filter all --max-tokens 1024 --vllm-url $(CRISIS_VLLM_URL) --model $(CRISIS_SERVED_MODEL) --tokenizer $(CRISIS_TOKENIZER) --hidden-dir $(CRISIS_HIDDEN_DIR) $(if $(CRISIS_MODEL_REV),--model-revision $(CRISIS_MODEL_REV)) $(if $(CRISIS_ADAPTER_REV),--adapter-revision $(CRISIS_ADAPTER_REV))

phase4-extract: ## Phase 4 P0b/P1: offline HF/PEFT research extraction (all layers 0..28)
	uv run --group crisis --group phase4 python -m src.crisis.phase4_extract --mode extract --datasets $(PHASE4_DATASETS) --records-dir $(PHASE4_RECORDS_DIR) --out-dir $(PHASE4_FEATURES_DIR) --limit $(PHASE4_LIMIT) $(if $(filter 0,$(PHASE4_RESUME)),--no-resume)

phase4-parity: ## Phase 4 P0b: HF/PEFT vs vLLM parity gate (PHASE4_PARITY_STAGE=vllm while server up, then compare server down)
	uv run --group crisis --group phase4 python -m src.crisis.phase4_extract --mode parity --stage $(PHASE4_PARITY_STAGE) --records-dir $(PHASE4_RECORDS_DIR) --out-dir $(PHASE4_PARITY_DIR) --vllm-url $(CRISIS_VLLM_URL) --vllm-model $(CRISIS_SERVED_MODEL) --hidden-dir $(CRISIS_HIDDEN_DIR) --probe-artifact eval/crisis_probe/probe.npz

phase4-variants: ## Phase 4 P1: extract text-variant + canonical pooling features on fixed control subset
	uv run --group crisis --group phase4 python -u -m src.crisis.phase4_sweep --mode variants --records-dir $(PHASE4_RECORDS_DIR) --out-dir $(PHASE4_DATA_DIR) --variants-dir $(PHASE4_VARIANTS_DIR) --max-tokens 1024 --batch-size $(HF_BATCH_SIZE) --max-padded-tokens $(HF_MAX_PADDED_TOKENS_PER_BATCH) $(if $(PHASE4_LIMIT),--limit $(PHASE4_LIMIT)) $(if $(filter 0,$(PHASE4_RESUME)),--no-resume)

phase4-sweep: ## Phase 4 P1: val-only layer curve, controls, bootstrap, variants, write curve.json/md
	uv run --group crisis --group phase4 python -u -m src.crisis.phase4_sweep --mode sweep --records-dir $(PHASE4_RECORDS_DIR) --out-dir $(PHASE4_DATA_DIR) --variants-dir $(PHASE4_VARIANTS_DIR) --workers $(PHASE4_WORKERS) --bootstrap-reps $(BOOTSTRAP_REPS) $(if $(PHASE4_SKIP_CV),--skip-cv) $(if $(PHASE4_SKIP_MLP),--skip-mlp) $(if $(PHASE4_SKIP_PERMUTATIONS),--skip-permutations) $(if $(PHASE4_SKIP_VARIANTS),--skip-variants)

phase4-lock: ## Phase 4 P1: write candidate_lock.json + sha256 from val curve outputs
	uv run --group crisis --group phase4 python -m src.crisis.phase4_sweep --mode lock --out-dir $(PHASE4_DATA_DIR) --variants-dir $(PHASE4_VARIANTS_DIR) --vllm-features-dir $(PHASE4_BAKEOFF_FEATURES_DIR) --repo-root $(CURDIR) $(if $(PHASE4_INCLUDE_CANDIDATE_2),--include-candidate-2)

phase4-eval: ## Phase 4 P3: locked_eval (requires committed phase4_lock.sha256; needs crisis vLLM server for fresh layers)
	uv run --group crisis --group phase4 python -u -m src.phase4_eval_runner --records-dir $(PHASE4_RECORDS_DIR) --variants-dir $(PHASE4_VARIANTS_DIR) --vllm-url $(CRISIS_VLLM_URL) --vllm-model $(CRISIS_SERVED_MODEL) --vllm-server-layers $(CRISIS_LAYERS) --hidden-dir $(CRISIS_HIDDEN_DIR)

clean: ## remove build artifacts, caches, chroma index
	rm -rf __pycache__ .pytest_cache .ruff_cache chroma/
	find . -name "__pycache__" -type d -prune -exec rm -rf {} +

# --- Phase 5 (F031) offline research: see docs/phase5-plan.md §10.2 ---
phase5-env-sync: ## Phase 5: sync locked env with crisis + phase4 groups
	uv sync --frozen --group crisis --group phase4

phase5-dry-run: ## Phase 5: synthetic 8-branch locked_eval dry run (CPU)
	uv run --no-sync --frozen python -u -m src.crisis.phase5_run --stage dry-run

phase5-server-start: ## Phase 5 Stage 2: start NVML-free crisis vLLM server (remote GPU)
	uv run --no-sync --frozen python -u -m src.crisis.phase5_run --stage server-start

phase5-build-label-free-inputs: ## Phase 5 Stage 2: whitelist-copy label-free inputs
	uv run --no-sync --frozen python -u -m src.crisis.phase5_run --stage build-label-free-inputs

phase5-build-context-inputs: ## Phase 5 Stage 2: Track B context-swap prompts (train/val only)
	uv run --no-sync --frozen python -u -m src.crisis.phase5_run --stage build-context-inputs

phase5-latency-bench: ## Phase 5 Stage 2: val latency benchmark (writes benchmark only)
	uv run --no-sync --frozen python -u -m src.crisis.phase5_run --stage latency-bench

phase5-extract: ## Phase 5 Stage 2: fresh vLLM hidden-state extraction (5 jobs)
	uv run --no-sync --frozen python -u -m src.crisis.phase5_run --stage extract

phase5-fit-policy: ## Phase 5 Stage 3: fit heads/policies/thresholds and write gitignored lock
	uv run --no-sync --frozen python -u -m src.crisis.phase5_run --stage fit-policy

phase5-publish-lock: ## Phase 5: commit/tag/push root phase5_lock.sha256 (local; needs PHASE5_REMOTE)
	bash scripts/phase5_publish_lock.sh

phase5-context-vllm: ## Phase 5 Stage 4: score vLLM context prompts
	uv run --no-sync --frozen python -u -m src.crisis.phase5_run --stage context-vllm

phase5-hf-extract-context: ## Phase 5 Stage 4: HF/PEFT context extraction (vLLM must be stopped)
	uv run --no-sync --frozen python -u -m src.crisis.phase5_run --stage hf-extract-context

phase5-context-summaries: ## Phase 5 Stage 4: B1 context-swap summaries
	uv run --no-sync --frozen python -u -m src.crisis.phase5_run --stage context-summaries

phase5-patch: ## Phase 5 Stage 4: B2 activation patching (HF/PEFT GPU)
	uv run --no-sync --frozen python -u -m src.crisis.phase5_run --stage patch

phase5-geometry: ## Phase 5 Stage 4: B3 geometry (CPU only)
	CUDA_VISIBLE_DEVICES="" uv run --no-sync --frozen python -u -m src.crisis.phase5_run --stage geometry

phase5-locked-eval: ## Phase 5 Stage 5: single real locked_eval (use scripts/phase5_run_eval.sh)
	uv run --no-sync --frozen python -u -m src.crisis.phase5_run --stage locked-eval

phase5-report-resume: ## Phase 5: re-render report from verified checkpoints (no outcome)
	uv run --no-sync --frozen python -u -m src.crisis.phase5_run --stage report-resume
