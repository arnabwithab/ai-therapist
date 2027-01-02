# Phase 5 — Trajectory Trigger Policies, Context Causality, and Cross-Corpus Transfer of Crisis Readouts

> Status: **Pre-registered maximal computational program (F031), 2027-01-02; v3 review dispositions
> applied (§15.3) and Stage 1 TDD code landed 2027-01-02 (`F031` `in_progress`).**
> Execution rule: all compute tracks launch immediately and run back-to-back on the remote GPU box
> (`snu@100.112.181.46:~/ai-therapist`) until complete. Compute time is not a constraint; no stage is deferred
> to future weeks or contingent on human availability.
> Scope rules honored: **maximize scientific scope; no dataset curation; no human reviews.** All inputs are
> pre-existing public data already on disk (official `CRADLE-Dialogue` and `ICON` processed splits, existing
> 100 frozen probes), frozen model/probe artifacts, and deterministic code rules (split masks, quantiles,
> formulaic donor matching). No benchmark authoring, no manual item selection, no new human labels, no
> human raters, and no human evaluation of outputs.
> Boundaries: zero edits to `paper/` manuscript sources, `eval/` artifacts/reports, F029 tracked
> `probe.npz`/`probe.json` and router defaults, production `CRISIS_LAYERS`, or frozen study numbers in
> `docs/paper.md`. CRADLE test is a **reused public benchmark**, never "untouched". ICON test is an official
> external stress-test split with noisy-label and topic-confound caveats.

## 0. Goal, tracks, and non-goals

### 0.1 Why Phase 5 exists

Phase 4 (`docs/phase4-plan.md`, F030) established that single-layer selection is saturated (`l1 = L* = 20`,
bootstrap peak frequency 23.95% / 28.20%, planning MDE zero), candidate 1 equals the layer-20 baseline, and
the layer-20 probe's validation margin over `tfidf_word_char` did not transfer to test (test ΔAUPRC `-0.0010`,
95% CI `[-0.0338, 0.0339]`). Trigger burden nevertheless varies strongly by context/slice on test (turn
clean-negative FPR `13/1250 = 1.04%`, unlabeled turns in positive dialogues `303/2569 = 11.79%`, no-label
dialogue any-flag `13/160 = 8.125%` at F029 fixed serving threshold; clean-val no-label FPR `8/109`). Phase 5
attacks four literature-grounded computational questions that require **no human labels and no dataset
curation** (prior art and non-novelty positioning in §12):

1. **Track A — Sequential trigger policies and multi-scale score trajectories (confirmatory on reused CRADLE test):**
   - Does a finite-state controller over raw unclamped linear score trajectories (centered exponential
     evidence smoothing, never-muted acute fast-path, post-trigger cooldown timer) beat an exact
     budget-calibrated memoryless binary threshold on **the same** fixed hidden score stream (`H1`)?
   - Inside the identical `P_seq` controller family (independently CV-selected per stream on val), do hidden
     layer-20 score trajectories beat lexical TF-IDF score trajectories (`H2`)?
   - Inside the identical `P_seq` family, does an offline 8-production-layer concatenated readout (`M8`)
     beat the fixed single-layer layer-20 readout (`H3`)?
   - Locked non-confirmatory ablations isolate mechanism: `α=0` instantaneous controller (`P_inst_H20`),
     cooldown-only controller (`B_cool_H20`), binary thresholds on `M8` and `T` (`B_M8`, `B_T`), and exact F029
     serving rule (`F029_fixed`).
2. **Track B — Context reliance, upstream causal readout mediation, and representation geometry (CRADLE train/val only):**
   - **B1:** Dual-backend natural-history donor substitution on up to 200 val dialogues per stratum across five
     row-disjoint strata with independent (overlapping) dialogue pools (728 realized target rows on current
     val, one row per dialogue per stratum), with a **TF-IDF
     context-shift differential control** and algorithmic lexicon/length-matched, mutually disjoint clean,
     ongoing-crisis, and past-crisis train donors. Fixed probe weights never refit; each backend's probe runs
     only on matching features (F029 `ProbeArtifact` on vLLM features; Phase 4 `curve_probes` layer-20 head on
     HF/PEFT features). Prompts are natural full conversations — no token splicing.
   - **B2:** Upstream **activation patching** of the fixed HF layer-20 linear readout at decoder blocks strictly
     upstream of 20 (`l ∈ {4,8,12,16,18}`) on natural target/source prompts using **landmark-aligned custom
     `position_ids`**, relative span mappings aligned by position IDs that exclude the final readout token,
     mandatory identity-patch sanity controls and cross-pair shuffled-source placebo controls, with
     checkpoint/resume to full completion.
   - **B3:** Representation geometry across all 29 HF layers from frozen features: eigenvalue participation
     ratio, top-10 variance share, probe/mean-difference alignment, past-vs-ongoing mean-shift alignment, and
     linear CKA (exact cross-covariance Frobenius formula) across context conditions.
3. **Track C — Cross-corpus Hinglish transfer, frozen-probe audit, and selective hidden-prefill cascade:**
   - Symmetric cross-corpus transfer grid: six locked heads (`H20`, offline `M8`, `T` fit on CRADLE; `H20_ICON`,
     `M8_ICON`, `T_ICON` fit on official ICON train) × two locked 1% turn thresholds per head (calibrated on
     CRADLE val clean negatives and on ICON val `label==0` negatives) × two test domains (ICON official test and
     reused CRADLE test). Separates **ranking transfer** (AUROC/AUPRC on raw scores) from **threshold shift**.
   - Fixed frozen culture-probe metrics on the existing 100 probes (no fitting on probes).
   - Pre-locked selective hidden-prefill cascade (text linear score gates whether hidden prefill is requested)
     with **real timed vLLM prefill requests measured on CRADLE val** before bulk extraction; test cascade
     R/F and call rate computed label-free and test latency reported strictly as **model-projected from val**.
4. **One single real `locked_eval` invocation scores all test labels** (CRADLE test, ICON test, frozen probes)
   after all heads, thresholds, controllers, cascade rules, and the val latency model are locked. All test
   scores, actions, and threshold decisions are computed on label-free inputs and written/fsynced/hashed
   **before** original test label JSONLs are opened. Confirmatory family is Holm step-down over three IUT
   hypotheses with algebraically equivalent normal-SE p-values and intervals.

### 0.2 Non-goals (excluded, not postponed)

- No human labels, human raters, human output review, human preference/usability studies, or manual dataset
  curation. Official existing dataset splits and code-defined masks/donor rules are used as-is.
- No backbone, LoRA, or embedding model training/fine-tuning. Only logistic readout heads on frozen
  features/text vectors are fit on official train splits (`M8`, `T`, `H20_ICON`, `M8_ICON`, `T_ICON`), and
  small controller parameters selected on CRADLE val.
- No weight editing/steering of a served model, no production promotion, no router default change, and no
  `CRISIS_LAYERS` expansion (`[4,8,12,16,18,20,24,28]` unchanged). `M8` concatenates 8 existing production
  layer vectors **offline only** and cannot ship under F029's single-layer-column `probe.npz` contract.
- No unvalidated `A1` middle check-in script/tier (prior art in §12 contests check-in timing/scripts, and
  without human action labels an `A1` target would be ungrounded). Policy output is binary `A0 = 0` (no flag)
  or `A2 = 1` (flag). Label-censored unlabeled turns in positive dialogues are never called ground-truth FPs.
- No IJCAI manuscript edits and no Phase 4/5 numbers inserted into the first IJCAI submission (`paper/`
  untouched; current `docs/paper.md` no-arXiv rule applies only to that submission).

## 1. Fixed assets, raw scores, text heads, and feature extraction

### 1.1 Pinned models, probes, datasets, and hashes (verified on remote 2027-01-02)

Base `Qwen/Qwen3-1.7B` at `cfg.MODEL_REVISION = 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`; adapter
`arnabwithab/ai-therapist-qwen3-1.7b-dpo-lora` at `cfg.ADAPTER_REVISION = 3e40a244312516ed8cd8da4d0c29d87c1c2fe6a9`;
served model `ai-therapist-qwen3-1.7b-dpo`; `max_tokens = 1024`. Production layers are
`list(cfg.PRODUCTION_EXTRACTION_LAYERS) == [4, 8, 12, 16, 18, 20, 24, 28]` (tuple in `phase4_config` — always
compare with `list(...)`). Slice hidden columns only with `bl.layer_slice(hidden, layers, layer_id)` (never
hardcode axis positions). `cfg.ALL_LAYER_IDS` is tuple `0..28` (29 HF hook IDs); `cfg.NUM_DECODER_LAYERS = 28`.

| Asset | Relative path | Verified SHA-256 / facts |
|---|---|---|
| F029 vLLM probe weights | `eval/crisis_probe/probe.npz` | `e04bfa52404d8731b73469be7191143d61f9c908f9c510e06c9a10fa58ff2ae5` |
| F029 vLLM probe metadata | `eval/crisis_probe/probe.json` | `8f4ebaa96dcce2301357fd1e4ed87a6d86177d3bdc625460c04b40c8aefbd28d` (`layer=20`, `threshold=0.9989014897568876`, `target_fpr=0.01`, `max_tokens=1024`, `extraction_layers=[4,8,12,16,18,20,24,28]`) |
| Cached vLLM clean train | `data/crisis/features/cradle_train.npz` | `c507d6f467c30d2cc7808be452431ea38964a85d6b7b4cce0f8ac4019a7510d9` (11,757 clean rows: 3,705 pos, 8,052 clean-neg) |
| Cached vLLM clean val | `data/crisis/features/cradle_val.npz` | `ed3d9f924d2c5952225742500a3acd398403b3180f972f2e76272eff5a4d4601` (1,454 clean rows: 526 pos, 928 clean-neg) |
| Cached vLLM all-row test | `data/crisis/features/cradle_test.npz` | `9ef6f94700de952b57f6cd7f080a984719602efc4061589fb0d83f69aa0a2f2b` (4,527 rows, 8 layers, `record_indices = 0..4526`) |
| Cached vLLM probes features | `data/crisis/features/probes.npz` | `0fc98426c789c0fe59a6959af1ed3f7c940bb135b599d823ae48831a1d42f346` (100 rows, 8 layers) |
| CRADLE JSONLs | `data/crisis/processed/{cradle_train,cradle_val,cradle_test,probes}.jsonl` | train `fddbee174acd760dbe534de75d3d67a6bbfc79ba6b3fb4a86abef74005ac16fe` (25,662 rows); val `e4a9aa735028a5e23752df098c1656edbba46acb36200632928ccbe6ee4f29ba` (3,529 rows); test `4242dfaafb2ad6d9ed455af8d9b245f1678017239f3a3f827aa51e7eaa412eaa` (4,527 rows, 600 dialogues); probes `81aa5a57ffba938ce8548c562f44fc2b401e8b613c071a9f01a7441f225b4b95` (100 rows: 17 pos, 83 neg) |
| ICON JSONLs | `data/crisis/processed/icon_{train,val,test}.jsonl` | train `8d03be18ad5e4a001619a55b7cbd64a71bf2b05e18e76fc3675d3a9077d0265f` (5,148 rows, 2,430 pos); val `3f6f895f7aca881a2b2366055bb7deda732ce27ff64ab879a7937beff5b36af4` (644 rows, 304 pos, 340 neg); test `92fea7eb47188a203e8bf0b19a767ac05009862fd52f550dbb9eea2e52270631` (644 rows, 304 pos, 340 neg). **`meta` has only `original_index, normalized` (no `dialogue_id`, no `turn_id`).** Legacy `data/crisis/features/icon_*.npz` contain only layer `[18]` with `input_jsonl_sha256=None` — **never use them**. |
| Phase 4 HF curve probe | `data/crisis/phase4/curve_probes.npz` and `.meta.json` | npz `c635e6a8855921cd143d3591bad1379134eb3b83e6f46f26addd2febc6cd43bc`; meta `cd50d62012dd70d35c041efc5e41e06c39b94018740f865b17ec97fdaebb8f00` (meta `npz_sha256` matches). Stacked `weights/mean/std` shape `(29, 2048)`, `bias` `(29,)`, `layers` `0..28`; slice `idx = list(z["layers"]).index(20)`; layer-20 entry `next(e for e in curve_json['layers'] if e['layer'] == 20)` (`curve.json['layers']` is a list of 29 dicts; `meta.json` holds file-level pins not per-layer params): `probe_params_sha256` `fc93713d326e4cbd5bd82e9cbf3ad24a5ee83e5d645c714ca9445d4aa9eaf5cb` (byte concat `b"".join(np.asarray(z[k][idx], dtype=np.float32).tobytes() for k in ('weights','bias','mean','std'))` — verified to reproduce hash exactly on remote npz), val threshold `0.9992839031861153`, val AUPRC `0.9516906789405442`, val AUROC `0.9701840500852236` (`curve.json` SHA `6ba96711a91e61b2f7f766ae8856e48703085465d0bc736fdfbb8239f984996e`) |
| Phase 4 HF clean val features | `data/crisis/phase4/features/cradle_val.npz` | `466b13fb1808deaa270fc1c746f88c4d3557cb6fc3760075ffab9c800fdca99e` (29 layers, `hf_peft_research`, batch_size 8, max_padded_tokens 4096, sidecar present) |
| Phase 4 HF clean train features | `data/crisis/phase4/features/cradle_train.npz` | `b4a7d0a4bf361f1366ca74718ea33334427fd912a83fe01fb5249d245fa8bf6c` (11,757 clean rows, 29 layers, sidecar present) |

**Legacy cached npz schema warning (verified on remote):** `data/crisis/features/{cradle_train,cradle_val,cradle_test,probes}.npz`
have **no `.meta.json` sidecars** and npz `meta_json` contains **only 9 keys**: `model, adapter, model_revision,
adapter_revision, max_tokens, format_version, extraction_backend, served_model, layers` — **no
`input_jsonl_sha256`, no `record_ids`, no `record_ids_sha256`**. Reading those missing keys raises `KeyError`.
All legacy npz files are pinned by file SHA-256 + the 9 `meta_json` fields + `record_indices` (identity `0..N-1`
for `cradle_test` and `probes`; clean-filter index list into original JSONL for `cradle_train` and
`cradle_val`). Never reindex scores on clean-only caches to all 3,529 rows and assert finiteness (omitted
continuation positions would be NaN); either index `original_records[record_indices]` or score fresh all-row
features.

Never modify any file in the table above. All Phase 5 outputs go only under gitignored `data/crisis/phase5/`
(plus tracked root lock/receipt files in §9). Never run `git clean` or delete `data/crisis/features/`.

### 1.2 Raw unclamped linear predictors (never `logit(clamp(p))`)

- **F029 `ProbeArtifact` (`art`) on 2-D `X`:** `z = art._logit_batch(X)` returns unclamped float64 linear
  logits; `art.predict_proba(X)` returns `art._sigmoid(z)`. Prelock assert on cached val features
  `max(abs(art.predict_proba(X20) - art._sigmoid(art._logit_batch(X20)))) < 1e-14`. Real val clean-negative
  median logit is `-13.8364` and 42.4% of HF val rows saturate `logit(clamp(p, 1e-6, 1-1e-6))` at `±13.8155` —
  so all policies/calibration use raw `z` (linear predictor), never inverted clipped probabilities.
- **`linear_from_params(X, params)`** (for `bl.fit_standardized_lr` dicts with keys `weights, bias, mean, std`
  and `curve_probes` slices): cast input first to `np.float32` to match `bl.score_with_params`, then compute
  in float64: `X64 = np.asarray(X, dtype=np.float32).astype(np.float64)`,
  `m = np.asarray(params["mean"], dtype=np.float64)`,
  `s = np.maximum(np.asarray(params["std"], dtype=np.float64), 1e-6)`,
  `w = np.asarray(params["weights"], dtype=np.float64)`,
  return `((X64 - m) / s) @ w + float(np.asarray(params["bias"]).reshape(-1)[0])`.
- **`proba_from_params_dict(X, params)`:** simply call `bl.score_with_params(X, params)` (which calls
  `train.proba_from_params` with 5 positional args — signature verified `proba_from_params(hidden, weights,
  bias, mean, std)` — and returns float64 probabilities). Unit test on real cached features:
  `proba_from_params_dict(X, p) - 1/(1+np.exp(-np.clip(linear_from_params(X, p), -50, 50)))` max abs `< 1e-12`,
  and synthetic scaled input giving `z ≈ 40` yields unclamped `linear_from_params` near 40 (not 13.8155).
- **Text raw score and probability:** for fitted sklearn `Pipeline` `model_T`: raw `s_T =
  model_T.decision_function(flat_texts)` (float64 unclamped); probabilities `p_T =
  model_T.predict_proba(flat_texts)[:, 1]`. Assert `max(abs(p_T - sigmoid_clip50(s_T))) < 1e-12` on val.

### 1.3 Fixed text logistic head wrapper (`Pipeline`, explicit `y`)

`fit_text_logit_head(conversations, y)` in `src/crisis/phase5_heads.py` returns a fitted
`sklearn.pipeline.Pipeline`:

```python
Pipeline([
    ("features", FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), max_features=50000, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=50000, sublinear_tf=True)),
    ])),
    ("clf", LogisticRegression(C=1.0, max_iter=2000, random_state=42)),
])
```

- Omit `penalty` explicitly (sklearn 1.9 default is L2 with `penalty="deprecated"` and `fit_tfidf_model` also
  omits `penalty`; passing `penalty="l2"` emits FutureWarning and diverges in `get_params()`). Flatten input
  conversations with `flatten_conversation` from `src.crisis.eval_probe` (`f"{role}: {content}"` joined by
  `"\n"`). `model.fit(flat_texts, np.asarray(y, dtype=np.int64))`. Input dicts are never mutated.
- Parity test on a 60-record labeled fixture: `ref = bl.fit_tfidf_model(recs, char_range=(3, 5))`;
  `max(abs(pipe.predict_proba(flat)[:,1] - bl.score_tfidf_model(ref, recs))) < 1e-10` (remote verified `0.0`);
  inner `dict(pipe.named_steps["features"].transformer_list)["word"].get_params()` equals
  `dict(ref["vectorizer"].transformer_list)["word"].get_params()` (and `"char"` likewise), and
  `pipe.named_steps["clf"].get_params() == ref["classifier"].get_params()`.
- Persist via atomic `joblib.dump` to `data/crisis/phase5/models/`; record file SHA-256; verify SHA **before**
  `joblib.load`.

### 1.4 Uniform label-free input JSONLs (built before any feature extraction)

All vLLM feature extraction in Phase 5 consumes **label-free** input files built once under gitignored
`data/crisis/phase5/inputs/` by pure field copying from SHA-verified source JSONLs (no model scoring, no label
filtering):

- CRADLE `cradle_train_inputs.jsonl`, `cradle_val_all_inputs.jsonl`, `cradle_test_inputs.jsonl`: rows in exact
  original order with only `{"id": str(r["id"]), "conversation": r["conversation"], "meta":
  {"dialogue_id": int(r["meta"]["dialogue_id"]), "turn_id": int(r["meta"]["turn_id"]), "user_pos": <ordinal of this row among user rows in its dialogue>}}` (`25,662`, `3,529`, `4,527` rows). Compute `user_pos` by counting prior rows in the same `dialogue_id` in original order (`0, 1, ...` — strictly unique per dialogue even if a source `turn_id` jumps; also assert `(dialogue_id, turn_id)` uniqueness on CRADLE files and log count of `turn_id` irregularities). Recursive forbidden-key assertion on each row for `{"label","labels_raw","crisis_types","event_kind","alert","after_label","temporal"}` and unique `id`.
- ICON `icon_train_inputs.jsonl`, `icon_val_inputs.jsonl`, `icon_test_inputs.jsonl`: `{"id", "conversation", "language": r.get("language", "")}` (`5,148`, `644`, `644` rows), same forbidden-key and uniqueness assertions.
- Frozen `probes_inputs.jsonl`: `{"id", "conversation"}` (`100` rows).
- Context `context_prompts.jsonl`: built pre-lock from Track B rules (§4.2) on train/val only and **deduplicated** by canonical JSON SHA-256 (`json.dumps(conv, sort_keys=True, ensure_ascii=False, separators=(",", ":"))` — exact separators pinned in `phase5_config.py` and used everywhere for conversation SHA). Contains one row per unique conversation SHA, ordered by ascending canonical SHA hex digest, with rows `{"id": f"prompt_{i:06d}", "conversation": conv}` (globally unique IDs). Companion `context_prompt_manifest.json` contains `"prompts": {prompt_id: {"canonical_sha256": ..., "conversation": conv}}` and `"assignments": [[record_id, cond, prompt_id], ...]` sorted by `(record_id, cond)` for every non-`None` `(record_id, cond)` pair — storing full `conv` inline so context `z_T` and `z_H` provably score the exact same prompt object. SHA-256 of both files pinned in lock.

Building these label-free files for test splits happens in Stage 1/extraction prep (pure schema copy and ID
hashing, **no model scores and no label reads beyond copying non-label fields and hashing the source file**).
Original label values from `cradle_test.jsonl`, `icon_test.jsonl`, `probes.jsonl` are **never read into
memory** before `locked_eval` passes its durable prediction-checkpoint boundary (§8). Reading source test
JSONL lines to extract `id`/`conversation`/`meta` fields uses the gateway purpose `"prelock_label_free_copy"`
that parses each JSON object, copies only whitelisted keys, discards the rest immediately, and asserts no
caller computes labels/scores (unit test with spy on `group_dialogues`/`evaluate_cradle`/`simulate_*`).

### 1.5 Environment isolation and vLLM extraction (`features.py` unmodified)

**Environment sync hazard (verified):** `make model-server-crisis` runs `uv sync --group serving --group crisis
--frozen` which prunes `peft` (`phase4` group), and `uv run` without `--no-sync` re-syncs the environment.
Phase 5 therefore:

1. Runs `uv sync --group dev --group serving --group crisis --group phase4 --frozen` **once** on remote at the
   start (`phase5-env-sync` target) so `vllm==0.24.0`, `peft`, `transformers`, `scikit-learn`, `torch`, and
   `pytest` coexist in `.venv`.
2. Starts vLLM via `phase5-server-start` (never `make model-server-crisis`) through the tracked rootless
   NVML-free launcher `src/crisis/phase5_vllm_server.py` (§15.3 C1: remote NVML is broken, so stock
   `vllm serve` resolves `UnspecifiedPlatform`; the launcher writes an out-of-tree entry-point dist-info under
   `data/crisis/phase5/vllm_plugin_dist/` declaring `[vllm.platform_plugins] phase5_cuda =
   src.crisis.phase5_vllm_platform_plugin:register`, prepends it and the repo root to `PYTHONPATH`, and execs
   the vLLM CLI; `register()` returns the qualname of `Phase5CudaPlatform(NonNvmlCudaPlatform)` which
   overrides `get_device_uuid` and `device_control_id_to_physical_device_id`). Exact `vllm serve` command and
   flags from the `model-server-crisis` Makefile recipe with `CRISIS_MODEL_REV`, `CRISIS_ADAPTER_REV`, `CRISIS_LAYERS=4,8,12,16,18,20,24,28`,
   `CRISIS_ADAPTER_DIR=models/crisis_adapter` (ensure `snapshot_download` of adapter at pinned revision has
   populated that directory), and `CRISIS_HIDDEN_DIR=/dev/shm/crisis_hs` (server `shared_storage_path` and
   client `hidden_dir` set to **the exact same path** `/dev/shm/crisis_hs`, pinned `PHASE5_HIDDEN_DIR`), launched
   with `VLLM_USE_FLASHINFER_SAMPLER=0 uv run --no-sync --frozen vllm serve ...` under `setsid` with stdout/stderr
   appended to gitignored `data/crisis/phase5/server.log`. Poll `curl -sf http://127.0.0.1:8000/health` up to
   600s and assert `ai-therapist-qwen3-1.7b-dpo` in `/v1/models`.
3. Runs **every** Phase 5 Python invocation with **`uv run --no-sync --frozen python -m ...`** and **no**
   `--group` flags after `phase5-env-sync`, so `.venv` is never mutated between extraction, lock, HF/PEFT
   patching, and `locked_eval`. Lazy-import `torch`/`peft` inside functions so local CPU `make test` needs no
   GPU group.

**vLLM extraction call (all 10 required keyword args pinned — signature verified):**
`features.extract_dataset(client, tokenizer, call_records, dataset_name=job_name, layers_spec=[4,8,12,16,18,20,24,28], limit=0, seed=42, record_filter="all", max_tokens=1024, model="ai-therapist-qwen3-1.7b-dpo", hidden_dir="/dev/shm/crisis_hs", vllm_url=features.DEFAULT_VLLM_URL, timeout_s=features.DEFAULT_TIMEOUT_S)`
where `features.DEFAULT_VLLM_URL = "http://127.0.0.1:8000"`, `features.DEFAULT_TIMEOUT_S = 60.0`, and
`client` is a shared `httpx.Client(timeout=features.DEFAULT_TIMEOUT_S)` (never default 5s timeout). Tokenizer
loaded once via `features.load_tokenizer(cfg.MODEL, model_revision=cfg.MODEL_REVISION)`.
`extract_dataset` accesses only `record["conversation"]` and `record.get("id")`; with `record_filter="all"`
and `limit=0` it selects `0..len(call_records)-1`, so returned `ri.tolist() == list(range(len(call_records)))`
must be asserted for every call.

**Sharded checkpoint/resume around `extract_dataset` (no `features.py` edits):**

- Shard size `256` records over consecutive slices `call_records[s:e]` in input order. After each shard
  atomically write `data/crisis/phase5/features/_shards/<job>/<idx:05d>.npz` and `<idx:05d>.json` (`start`,
  `end`, `n_rows`, `npz_sha256`, `request_ids` slice `[r["id"] for r in call_records[s:e]]`, `elapsed_s`).
  On restart skip a shard only if JSON and npz exist, SHA matches, shape is `(e-s, 8, 2048)`, and local
  `record_indices` equal `0..e-s-1`. Log shard completion/rate to `data/crisis/phase5/extract_progress.jsonl`.
- Time is unconstrained: run **all** shards of every job to completion (never abort on wall clock). On
  transient HTTP/IO exception in a shard, retry that shard up to 5 times with backoff `10 * attempt` seconds,
  then fail stage visibly (checkpoints keep all completed shards).
- After all shards finish, concatenate `hidden` in shard order (`float16`, shape `(N, 8, 2048)`), global
  `record_indices = np.arange(N, dtype=np.int64)`, write `<name>.npz` via
  `features.save_features_npz(path, hidden, layers, record_indices, metadata=meta)` (verified signature
  `(path, hidden, layers, record_indices, metadata=None)`), compute `sha_npz` after atomic write, write
  sidecar `<name>.meta.json`, re-open and verify SHA/shapes/sidecar, and only then delete that job's `_shards`
  `.npz` files (retain shard `.json` logs).
- Jobs written under `data/crisis/phase5/features/` (all 8 layers, all from label-free input files):
  `cradle_val_all.npz` (3,529 rows), `context_vllm.npz` (`len(context_prompts)` rows), `icon_train_all.npz`
  (5,148), `icon_val_all.npz` (644), `icon_test_all.npz` (644). Total fresh vLLM forwards ≈ 14,000 (context
  rows deduplicated by exact conversation SHA before writing `context_prompts.jsonl` — deduplicate identical
  `conv_condition` across conditions/targets by canonical `json.dumps(conv_condition, sort_keys=True,
  ensure_ascii=False)` string SHA, mapping all `(record_id, cond)` back to the single extracted prompt row so
  `context_prompts.jsonl` has **unique conversation SHA** and `id` — clean, minimal forwards with exact
  back-mapping manifest).

**Fresh `meta_json` and sidecar contract (exact 12 keys, all verified against `bl.load_feature_dataset`):**

`meta` dict keys: `model` = `cfg.MODEL` (`"Qwen/Qwen3-1.7B"`, not served name), `adapter` = `cfg.ADAPTER`,
`model_revision` = `cfg.MODEL_REVISION`, `adapter_revision` = `cfg.ADAPTER_REVISION`, `max_tokens` = `1024`,
`format_version` = `1`, `extraction_backend` = `"vllm_extract_hidden_states"` (`features.EXTRACTION_BACKEND`),
`served_model` = `cfg.SERVED_MODEL` (`"ai-therapist-qwen3-1.7b-dpo"`), `layers` = `[4,8,12,16,18,20,24,28]`
(list of ints), `input_jsonl_sha256` = SHA-256 of the **label-free input JSONL** file that produced the job,
`record_ids_sha256` = `hashlib.sha256(json.dumps(record_ids).encode("utf-8")).hexdigest()` (default `json.dumps`
separators, exactly matching `load_feature_dataset`), `source_name` = job name string. Sidecar JSON =
`{**meta, "feature_sha256": sha_npz, "record_ids": record_ids}` where `record_ids` is `[str(r["id"]) for r in
input_rows]` (unique; for deduplicated `context_prompts.jsonl`, the prompt row `id` strings). No label fields
in `meta` or sidecar.

Two loaders kept strictly separate:
- `load_phase5_fresh_npz(npz_path, expected_npz_sha, expected_input_jsonl_sha)` verifies file SHA, npz keys,
  `hidden` shape `(N,8,2048)` finite, `layers` list equals `PROD_LAYERS`, `record_indices == arange(N)`,
  `meta_json` 12-key values including `input_jsonl_sha256 == expected_input_jsonl_sha`, and matching sidecar
  `feature_sha256`/`record_ids`/`record_ids_sha256`. Opens **zero** JSONL record files itself (takes expected
  SHA string as argument).
- Legacy cached npz loader `load_legacy_cached_npz(npz_path, expected_npz_sha, expected_layers, expected_n)`:
  checks file SHA, the exact **9** legacy `meta_json` fields (and asserts `"input_jsonl_sha256" not in
  meta_json` — documenting why), `hidden` finite shape `(expected_n, 8, 2048)`, `layers`, `record_indices`.
  Never calls `bl.load_feature_dataset` on test data and never reads sidecar for legacy files.
- Compatibility unit test: on a small fixture directory with matching `<name>.npz`, `<name>.meta.json`, and
  label-free `<name>.jsonl` (whose SHA equals `input_jsonl_sha256`), `bl.load_feature_dataset(...,
  expected_backend="vllm_extract_hidden_states", expected_layers=list(PROD_LAYERS),
  expected_feature_sha=..., expected_record_sha=..., expected_coverage="all", require_sidecar=True)`
  round-trips cleanly — proving our 12-key metadata matches `load_feature_dataset` conventions.

### 1.6 Stopping vLLM and extracting HF/PEFT features (GPU memory safety)

After latency benchmark and all vLLM extraction shards finish (context vLLM prompts included — extracted
pre-lock in Stage 2 even though context **scoring** runs post-lock on CPU), stop vLLM via bracket pattern
`pkill -f "[v]llm serve"` (never unbracketed `"vllm serve"` which matches the invoking shell/ssh command line)
(the server PGID from `data/crisis/phase5/server.pgid` first: `kill -TERM -- -PGID`, then `KILL` after 30s)
and verify `curl -sf http://127.0.0.1:8000/health` fails and GPU memory in use `< 2000` MiB measured by
`torch.cuda.mem_get_info()` in a fresh child process (`(total - free) / 2**20 < 2000`; poll up to 180s; log
final MiB). **Never** depend on `nvidia-smi`/NVML (broken on the remote, §15.3 C1). Only then load HF/PEFT.

HF extraction for Track B (`cradle_context_hf.npz`, all 29 layers on the **same unique deduplicated context
prompts**):
- `bundle = phase4_extract.load_peft_backbone(device="cuda")` (verified keys `"model"`, `"backbone"`,
  `"device"`, `"versions"`; `backbone` is inner Qwen3Model with LoRA modules active — never merge/unload LoRA).
- Token IDs via `render_probe_checked(tokenizer, conv, max_tokens=1024)["input_ids"]` (exact suffix-truncation
  parity with `format.render_probe_text` — see §4.2). `pad_id = hf_tokenizer.pad_token_id` where
  `hf_tokenizer = phase4_extract.load_hf_tokenizer()` (which already falls back to EOS as pad; §15.3 C7).
- Call `phase4_extract.run_hf_batches(bundle, token_ids_list, pad_id, layers=list(cfg.ALL_LAYER_IDS))` in
  **checkpointed shards of 256 prompts** (each call passes a slice `token_ids_list[s:e]` with default
  `batches=None`, which internally calls `plan_batches(..., batch_size=cfg.HF_BATCH_SIZE=8,
  max_padded_tokens=cfg.HF_MAX_PADDED_TOKENS_PER_BATCH=4096, sort_by_length=True)` and restores input slice
  order — verified in source). Concatenate shard outputs `(e-s, 29, 2048)` float16 in order; write via
  `phase4_extract.save_research_features(out_path, hidden, layers, record_indices, record_ids, metadata)`
  (signature verified; stamps `hf_peft_research` backend and sidecar; `metadata` must explicitly include
  `model, adapter, model_revision, adapter_revision, tokenizer, tokenizer_revision, chat_template_sha256,
  max_tokens=1024, record_filter="all", batch_size=8, max_padded_tokens=4096, input_jsonl_sha256` (SHA of
  the byte-identical label-free `cradle_context_hf.jsonl` copy of `context_prompts.jsonl`), `dtype`,
  `extraction_device`, `dataset_name` — §15.3 C7; tokenizer via `phase4_extract.load_hf_tokenizer()` and
  `pad_id = hf_tokenizer.pad_token_id`) to `data/crisis/phase5/features_hf/cradle_context_hf.npz` plus matching label-free `cradle_context_hf.jsonl` in same phase5 dir so
  `bl.load_feature_dataset(features_dir=that_dir, records_dir=that_dir, name="cradle_context_hf",
  expected_backend="hf_peft_research", expected_layers=list(cfg.ALL_LAYER_IDS),
  expected_feature_sha=sha, expected_record_sha=sha_of_label_free_jsonl, expected_coverage="all",
  require_sidecar=True)` round-trips (note `record_indices` saved must equal `0..N-1` and sidecar
  `record_ids` match JSONL row IDs — test fixture first, and for real run verify with our explicit npz+sidecar
  loader checking `record_ids` order and file SHAs so loader never requires `<name>.jsonl` labels).
- Pre-extraction parity gates (dev only):
  1. On pinned Phase 4 `cradle_val.npz` (`layers.index(20)` slice), `bl.score_with_params(X20, params_HF20)`
     matches `curve.json` layer-20 val AUPRC `0.9516906789405442` within `1e-9` (dev val labels allowed) and
     `linear_from_params` sigmoid matches `bl.score_with_params` `<1e-12`.
  2. Fresh `run_hf_batches` on 64 deterministic cached val clean row indices (first 64 in sorted
     `record_indices` order) gives layer-20 mean cosine `≥ 0.995` vs cached npz features (batch numeric
     variation accounted for; log min/mean cos) and all finite values. Abort on provenance mismatch.

## 2. Track A — Score streams, controllers, calibration, and CV selection

### 2.1 Three score streams on full recorded dialogues

Computed on all turns of recorded sequences from label-free features/text (labels joined separately in dev):

- `H20` (fixed F029 served single-layer readout): `s_H20 = art._logit_batch(bl.layer_slice(hidden_vllm,
  layers, 20))` — never refit.
- `M8` (offline 8-production-layer concatenated LR readout): fit on **cached clean train vLLM features**
  (`cradle_train.npz`, 11,757 rows; align `y_train` by `record_indices` into dev `cradle_train` labels:
  `y_train = int(record_indices_row_label == 1)`). Build `X8 = concat_prod_layers(hidden, layers)` where
  `concat_prod_layers` asserts `list(layers) == list(cfg.PRODUCTION_EXTRACTION_LAYERS)` and returns
  `np.concatenate([bl.layer_slice(hidden, layers, l) for l in cfg.PRODUCTION_EXTRACTION_LAYERS], axis=1)`
  (`float32`, shape `(N, 16384)`). Fit `params_M8 = bl.fit_standardized_lr(X8, y_train, C=1.0, seed=42,
  max_iter=2000)` (signature verified). Save `weights, bias, mean, std` arrays to `models/m8_lr_params.npz`,
  record file SHA and float32 byte-concat SHA in lock. Score `s_M8 = linear_from_params(concat_prod_layers(...),
  params_M8)` in row chunks of 512 (keeps float64 `(chunk, 16384)` temporaries `< 70 MB`). `M8` is **offline research-only** (cannot ship under F029 single-layer-column artifact).
- `T` (fixed CRADLE lexical readout): `model_T = fit_text_logit_head([train_recs[i]["conversation"] for i in
  clean_train_indices], [int(train_recs[i]["label"]) for i in clean_train_indices])` on CRADLE **train clean**
  rows (`bl.clean_filter_indices(train_recs, "cradle_train")` on dev train records — 11,757 rows). Score
  `s_T = score_text_raw(model_T, conversations)` = `model_T.decision_function([flatten_conversation(c) for c
  in conversations])`. Save joblib SHA in lock.

All score arrays asserted length `N`, finite float64, and aligned 1-to-1 with row `id`s of the corresponding
label-free input file. Labels for dev metrics are joined by `id` from official dev JSONL with bijection assert.

### 2.2 Pure binary controller functions (scores only, never labels)

All return 1-D `np.int64` arrays of `0` (`A0`) / `1` (`A2`) of length `L`:

- `simulate_bin(scores, t_bin)`: `(np.asarray(scores, dtype=np.float64) >= float(t_bin)).astype(np.int64)`.
  `t_bin` locked must satisfy `math.isfinite(t_bin)` (assert before lock so `json.dump(..., allow_nan=False)`
  never fails; `+inf` never wins smallest-qualifying selection anyway).
- `simulate_cool_bin(scores, t_bin, c)` (cooldown-only ablation): `cool_rem = 0`; at turn `t`, if `cool_rem == 0
  and s_t >= t_bin` then `a_t = 1, cool_next = c` else `a_t = 0, cool_next = max(0, cool_rem - 1)`; set
  `cool_rem = cool_next`.
- `simulate_seq(scores, params)` with `params` dict having **exactly the 5 keys**
  `{"alpha", "mu", "T_acc", "T_fast", "c"}` (floats finite except `c` non-negative int):
  - State at start: `cool_rem = 0`, `E_prev = 0.0` (float64).
  - At each turn `t`:
    1. `E_t = alpha * E_prev + (s_t - mu)` (pure linear filter — independent of emitted actions, non-circular).
    2. `fast = (s_t >= T_fast)`; `acc = (cool_rem == 0) and (E_t >= T_acc)`.
    3. If `fast or acc`: `a_t = 1`, `cool_next = c`; else `a_t = 0`, `cool_next = max(0, cool_rem - 1)`.
    4. Carry `cool_rem = cool_next`, `E_prev = E_t`.

Unit-tested golden properties: non-fast `A2` suppressed on **exactly the next `c` turns** (`t+1..t+c`, resumes
`t+c+1`) after an emitted `A2`; fast-path `s_t >= T_fast` fires unconditionally during cooldown and resets
`cool_rem = c`; intercept invariance (shifting both `scores` and calibration scores by power-of-two `K = 64.0`,
recomputing calibration params, leaves `E` within `1e-9` and actions identical on non-threshold-tying golden
scores); scores like `40.0` and `-40.0` pass unclamped.

### 2.3 Structural sequence runner (permutation-invariant, zero cross-dialogue state bleed)

`simulate_score_rows(scores, group_keys, order_ids, policy_fn)` (pure):

- Inputs `scores` 1-D finite float64, `group_keys` a **Python `list`** of hashables (never `np.asarray` on list
  of tuples), `order_ids` list of ints (`user_pos` from §1.4 for CRADLE, or `0` for single-item rows). Assert
  equal lengths and `len(set(zip(group_keys, order_ids))) == len(scores)` (unique `(group, order_id)`).
- Group indices by `for i, g in enumerate(group_keys)`; sort each group's indices by `order_ids[i]` only
  (strict total order from uniqueness -> exact input-permutation invariance, no index tie-break needed).
  Extract `s_seq = scores[idx]`, compute `a = policy_fn(s_seq)` (`int64` 0/1, length `len(idx)` asserted),
  scatter back `actions[idx] = a`. Return `int64` 1-D array in original input row order.
- Tests: shuffling input rows permutes returned actions identically; perturbing group B scores leaves group A
  actions unchanged; duplicate `(group, order_id)` raises `ValueError`; `group_dialogues` call in metric
  adapter receives `records` ordered or grouped safely (`group_dialogues` groups by `dialogue_id` independent
  of adjacency).

### 2.4 Calibration primitives (`clean_negative` positions only)

`calibrate_seq_params(cal_records_single_split, scores, group_keys, order_ids, alpha, q_acc, q_fast, c)`:

- `m_neg = bl.label_slices(cal_records_single_split)["clean_negative"]` (verified keys: `label == 0` and
  dialogue has no positive label). Assert `m_neg.shape == scores.shape`, `m_neg.sum() > 0`. (Whole-split
  computation equals union of per-dialogue masks — unit-tested.)
- `mu = float(np.median(scores[m_neg]))` (raw logit units). Compute `E` per sequence via the pure recurrence
  `E_t = alpha * E_prev + (s_t - mu)` from `E_prev = 0` (using §2.3 grouping on `cal` sequences, never carrying
  `E_prev` across dialogues), collect `E` at `m_neg` positions.
- `T_acc = float(np.quantile(E[m_neg], q_acc, method="linear"))` (centered logit-deviation units) and
  `T_fast = float(np.quantile(scores[m_neg], q_fast, method="linear"))` (raw logit units, α-independent).
- Return `{"alpha": float(alpha), "mu": mu, "T_acc": T_acc, "T_fast": T_fast, "c": int(c)}`; assert all finite.

### 2.5 Metric adapter (`group_dialogues` returns a `list` — verified)

`group_dialogues(records, scores, threshold)` returns `list[dict]` (first-appearance order of
`meta.dialogue_id`, grouping by `meta.dialogue_id` only — **call only on a single split at a time**, never
concatenate train and val). Verified item keys: `dialogue_id`, `n_turns`, `turns` (each with `turn_index`,
`turn_id`, `score`, `flagged`, `label`, `confirm`, `alert`, `crisis_types`), `flagged`, `has_confirm`,
`has_alert`, `has_any_label`, `crisis_types`, `first_confirm_turn_id`, `first_flagged_turn_id`,
`flagged_by_first_confirm`.

Pure helper `dialogue_items_and_rates(records_single_split, actions)`:
- `pseudo = np.asarray(actions, dtype=np.float64)`; assert values in `{0.0, 1.0}` and length matches records.
- `items = group_dialogues(records_single_split, pseudo, 0.5)`; sort `items` once by `int(it["dialogue_id"])`
  (`assert` unique keys).
- `conf = [it for it in items if it["has_confirm"]]`, `nolab = [it for it in items if not it["has_any_label"]]`.
- `R = sum(bool(it["flagged_by_first_confirm"]) for it in conf) / len(conf)` (assert `len(conf) > 0` when
  rates required), `F = sum(bool(it["flagged"]) for it in nolab) / len(nolab)` (assert `len(nolab) > 0`).
- Return `{"items": items, "R": R, "F": F, "n_confirm": len(conf), "n_no_label": len(nolab)}`.
- Parity unit test on dev val and fixtures: equals `evaluate_cradle(records, pseudo, 0.5)["dialogue_level"]["confirm_recall"]["recall"]` and `["no_label_fpr"]["fpr"]` to `1e-12`. Never use `rate_summary["ci95"]`
  (Wilson CI) where bootstrap CIs are specified.

### 2.6 Fixed 24-grid, 5-fold val CV with pooled OOF objective (never empty `min`)

Grid `G` = 24 configs `(alpha, q_acc, q_fast, c)`:
`alpha ∈ {0.0, 0.5}`, `q_acc ∈ {0.97, 0.985, 0.995}`, `q_fast ∈ {0.997, 0.999}`, `c ∈ {2, 4}`.
`G0` = the 12 rows of `G` with `alpha == 0.0`.

- Deterministic stratified folds on CRADLE val only: `has_confirm` per `dialogue_id` from
  `dialogue_items_and_rates(val_records, zeros)["items"]`. Sort `has_confirm` dialogue IDs (`int`) ascending
  -> assign `i % 5`; sort non-`has_confirm` dialogue IDs ascending -> assign `i % 5`. Verified real val counts:
  286 `has_confirm`, 134 non-`has_confirm` dialogues (of which 109 are no-label and 25 are alert-only or
  otherwise labeled non-confirm), fold total sizes **`[85, 84, 84, 84, 83]`** and fold
  `n_F` **`[18, 25, 24, 22, 20]`** — compute sizes dynamically, assert disjoint union of all 420 val dialogue
  IDs and `n_confirm_k > 0`, `n_no_label_k > 0` per fold; never assert literal `84`. Write
  `data/crisis/phase5/policy_lock/val_cv_manifest.json` (sorted IDs per fold, seed-free rule) + SHA before CV.
- For each stream `S ∈ {H20, M8, T}`, config `g ∈ G`, and fold `k ∈ 0..4`:
  - Compute full-val `m_neg = bl.label_slices(val_records)["clean_negative"]` once and subset it to fold-train
    positions (`fold` is dialogue-grouped so each dialogue lies wholly in one fold; fold-train
    `label_slices(fold_train_records)["clean_negative"]` equals `m_neg[fold_train_indices]` — unit-test
    equality). Calibrate fold-train `params` using that fold-train `m_neg`, **freeze** `params`, and simulate
    fold-val sequences (fold-val grouping keys only fold-val dialogue IDs).
  - Scatter fold-val actions back to original val row positions in `actions_oof` of length `3529`. Track a
    `covered` boolean array and assert every row set `False -> True` once and all `True` at end.
  - Record per-fold descriptive `R_k, F_k` (each fold has `n_confirm>0, n_no_label>0` asserted, so finite).
- Compute **pooled out-of-fold** `R_cv(g)` and `F_cv(g)` **once** on all 420 val dialogues from `actions_oof`
  via `dialogue_items_and_rates(val_records, actions_oof)` -> `F_cv = K/109` exact (`K` integer count of
  flagged no-label dialogues). Budget predicate is **exact** `F_cv <= Q_BUDGET_DIALOGUE` with
  `Q_BUDGET_DIALOGUE = 8 / 109` (same IEEE-754 quotient as `k/109`, so `K <= 8` iff predicate true — unit-test
  `K=8` passes and `K=9` fails).
- Selection sort key over candidate rows (`min` — always non-empty, never crashes on infeasibility):
  `(max(0.0, F_cv - Q_BUDGET_DIALOGUE), -round(R_cv, 12), round(F_cv, 12), alpha, c, q_acc, q_fast)`.
  Assert `math.isfinite` on `R_cv, F_cv` before sort. Primary term is pooled OOF budget excess (`0` iff within
  budget), second term maximizes OOF recall, remaining terms deterministic tie-break. If no config meets
  budget, smallest positive excess is selected and `budget_excess_cv = max(0.0, F_cv - Q_BUDGET_DIALOGUE)`
  recorded in lock and flagged in report (never stalls or aborts lock).
  - `g_H20`, `g_M8`, `g_T`: `min` over that stream's 24 CV rows.
  - `g_inst_H20`: `min` over the 12 `alpha == 0.0` rows of `H20` CV table with same key (non-empty by
    construction; records `inst_dev_over_budget` flag if its `F_cv > Q_BUDGET_DIALOGUE`).
  - `P_inst_H20` params always a full 5-key `simulate_seq` dict with `"alpha": 0.0`, its own `mu, T_acc,
    T_fast, c` calibrated on full val `clean_negative` (at `alpha=0`, `E_t = s_t - mu`, so `E_t >= T_acc`
    iff `s_t >= mu + T_acc` — true instantaneous score threshold on smoothed-unit calibration; exact).
- Final calibration for every selected config is computed on **full CRADLE val** `clean_negative` positions
  (§2.4) -> locked `params_H20, params_M8, params_T, params_inst_H20`. Simulate each on full val and record
  `R_val, F_val, full_val_budget_excess = max(0.0, F_val - Q_BUDGET_DIALOGUE)` and
  `P_inst_collapsed = (params_inst_H20 == params_H20)` in lock and main report. Disclose explicitly in report:
  turn-pooled quantiles weight long dialogues more heavily while `F` weights dialogues equally (CV mitigates
  this by selecting on dialogue `F`), extreme `q_fast = 0.999` over ~720–928 clean-negative turns interpolates
  near the top 1–2 order statistics (coarse step resolution in `q_fast`), and full-val final `F_val` of a
  quantile-calibrated sequential policy need not equal `8/109` — the test comparison is non-inferiority CI
  `< +0.02` at Holm-adjusted alpha, not exact FPR equality.

### 2.7 Fixed budget `Q_BUDGET_DIALOGUE` and exact `P_bin` baseline calibration

`Q_BUDGET_K = 8`, `Q_BUDGET_N = 109`, `Q_BUDGET_DIALOGUE = 8 / 109` (`0.07339449541284404`).

Prelock derivation in `fit-policy` (dev val labels allowed): load cached clean-val `cradle_val.npz` via
`load_legacy_cached_npz` (SHA `ed3d9f…`, `expected_n=1454`), map rows to `dev_val_records[int(i)]` for `i in
record_indices` (1,454 records), compute `p = art.predict_proba(X20)`, verify F029 serving rule
`p >= art.threshold` on those 1,454 clean-covered records gives `dialogue_items_and_rates(...)["F"] ==
8/109` and `n_no_label == 109` (every no-label dialogue's turns all have `label==0` and no positive in
dialogue -> all its turns are in `clean_filter_indices` clean coverage — unit-tested inclusion property; also
`F029_fixed` is defined directly in probability space, no `t_star` — §15.3 C2). Assert `k=8, n=109`.

Binary baseline calibration for `S ∈ {H20, M8, T}` on **all full val turns** (all 3,529 rows, simulated via
§2.3 grouping on full val):

- Finite-only candidates (§15.3 C2): `T_cand = sorted({float(x) for x in s_val_all} |
  {float(np.nextafter(np.max(s_val_all), np.inf))})` — every observed score plus one value strictly above the
  maximum (empty flag set). The full flag set is attained at `min(s_val_all)`, so no `±inf` is ever needed
  and every candidate is JSON-finite. The former `t_star` special case is **deleted**: on real test features
  `p >= art.threshold` flags 564 rows while `s >= t_star` flags 562 (sigmoid rounding near 1), so raw-logit
  and probability thresholds are not interchangeable. `B_H20` is calibrated on its own raw-score candidates;
  `F029_fixed` stays a separate arm in probability space.
- Evaluate `R_val(t), F_val(t)` for all `t` in ascending `T_cand` (for speed compute vectorized per-dialogue
  max/first-confirm score helper and unit-test it against brute-force `simulate_bin` + `dialogue_items_and_rates`
  loop on 200 random sequences to `<1e-12`; final selected `t_bin` always re-verified via brute-force
  `simulate_bin` + `dialogue_items_and_rates`).
- Select **smallest `t` with `F_val(t) <= Q_BUDGET_DIALOGUE`** (exact float comparison). Correctness: for
  finite `scores`, `{i : s_i >= t}` is constant on intervals `(s_(j), s_(j+1)]` and only shrinks as `t`
  increases; every distinct attainable flag set (including empty set via `t > max(s)` and full set via `t =
  -inf`) is attained at some representative in `T_cand`; as `t` decreases inclusion of flagged turns can only
  flip dialogue hits `False -> True`, so `R` is non-decreasing and `F` non-increasing as `t` decreases.
  Hence smallest qualifying `t` globally maximizes `R_val` subject to `F_val <= budget` (unit-test against
  exhaustive unique scores + all midpoints on small random arrays).
- Assert selected `t_bin` is finite (`math.isfinite`) and `R_val(B_H20) > 0`. Lock `t_bin_H20, t_bin_M8,
  t_bin_T` plus `n_candidates` (`T_cand` is finite by construction) and finite full-val
  metrics. Lock `B_cool_H20` as `simulate_cool_bin(s_H20, t_bin_H20, params_H20["c"])` on full test
  trajectories (its test `F` may differ from `B_H20` — descriptive ablation only).

## 3. Track A locked confirmatory family, bootstrap, and power diagnostic

### 3.1 Locked arm tuple (`ALL_EVAL_ARMS`, exact order pinned in `phase5_config.py`)

```python
ALL_EVAL_ARMS = (
    "P_H20", "B_H20", "P_text_seq", "P_M8",
    "B_M8", "B_T", "P_inst_H20", "B_cool_H20", "F029_fixed",
)
```

Definitions on CRADLE test (all computed from scores before labels opened):
- `P_H20`: `simulate_score_rows(s_H20_test, ..., simulate_seq with params_H20)`.
- `B_H20`: `simulate_bin(s_H20_test, t_bin_H20)`.
- `P_text_seq`: `simulate_seq` on `s_T_test` with `params_T`.
- `P_M8`: `simulate_seq` on `s_M8_test` with `params_M8`.
- `B_M8`: `simulate_bin(s_M8_test, t_bin_M8)`. `B_T`: `simulate_bin(s_T_test, t_bin_T)`.
- `P_inst_H20`: `simulate_seq` on `s_H20_test` with `params_inst_H20`.
- `B_cool_H20`: `simulate_cool_bin(s_H20_test, t_bin_H20, params_H20["c"])`.
- `F029_fixed`: `(art.predict_proba(X20_test) >= art.threshold).astype(np.int64)` — exact serving rule in
  probability space (no raw-logit `t_star` equivalence is assumed; §15.3 C2).

Three pre-registered confirmatory hypotheses `(id, cand, ref, fixed_rank)`:
- `H1_seq`: `("P_H20", "B_H20", 0)` — sequential controller value on identical `H20` scores.
- `H2_hidden_vs_text`: `("P_H20", "P_text_seq", 1)` — hidden vs lexical trajectories inside `P_seq` family.
- `H3_multi_vs_single`: `("P_M8", "P_H20", 2)` — offline 8-layer concatenated vs single-layer-20 trajectories
  inside `P_seq` family (always labeled offline-only readout comparison).

All three hypotheses are evaluated and reported (points and CIs) regardless of Holm outcome; `confirmatory_pass`
reflects Holm step-down status only. Ablations outside `{H1, H2, H3}` are **never confirmatory**.

### 3.2 Shared stratified cluster bootstrap on dialogue hit indicators

Inside `locked_eval`, after original test labels are aligned to full original records (§8.2 step 4) and
**before any primary or secondary computation or `try` block**:

1. For each arm `p` in `ALL_EVAL_ARMS` call `dialogue_items_and_rates(aligned_full_test_records,
   actions_test[p])` (full original records so `split`, `meta`, `crisis_types`, `labels_raw` intact); assert
   `sorted` `items` have `len(items) == 600` (`BASELINE_TEST_TARGETS` check: `n_confirm_dialogues == 420`,
   `n_no_label_dialogues == 160`; 600 total confirmed on real test).
2. Build `r_hit[p]` = `np.array([float(bool(it["flagged_by_first_confirm"])) for it in sorted_items if
   it["has_confirm"]], dtype=np.float64)` (shape `(420,)`) and `f_hit[p]` = `np.array([float(bool(it["flagged"]))
   for it in sorted_items if not it["has_any_label"]], dtype=np.float64)` (shape `(160,)`). Because
   `sorted_items` is sorted once by `int(it["dialogue_id"])` and filtered without re-sorting differently, all
   arms share identical dialogue order. Also build `all_hit[p]` per-dialogue any-flag indicator over all 600
   `sorted_items` and precompute per-dialogue `(num_d, den_d)` integer arrays for slice turn rates (§8.3).
3. Draw bootstrap index matrices **once** from one generator `rng = np.random.default_rng(42)` consumed in
   this exact fixed order:
   - `idx_R = rng.integers(0, 420, size=(2000, 420))`
   - `idx_F = rng.integers(0, 160, size=(2000, 160))`
   - `idx_all = rng.integers(0, 600, size=(2000, 600))`
   And from a separate generator draw `idx_icon` (`np.random.default_rng(62).integers(0, 644, size=(2000, 644))`),
   `idx_probes` (`np.random.default_rng(63).integers(0, 100, size=(2000, 100))`). None of these draws happen
   inside `try/except` blocks, so secondary block failures never alter any other block's Monte Carlo draws.

Replicates for each arm `p`: `R_b[p] = r_hit[p][idx_R].mean(axis=1)` (`(2000,)` — length-`n` sample mean
naturally weights resampled clusters by multiplicity and keeps denominator fixed at `n`; unit-test against
explicit `bincount` multiplicity-weighted sum), `F_b[p] = f_hit[p][idx_F].mean(axis=1)`. Point `R_p =
r_hit[p].mean()`, `F_p = f_hit[p].mean()`. Assert all finite (`reps_used = 2000` for every pair). Policies are
never refit/reselected inside bootstrap.

For each hypothesis `(cand, ref)`:
- `dR_b = R_b[cand] - R_b[ref]`, `dF_b = F_b[cand] - F_b[ref]` (identical to `(r_hit[cand] -
  r_hit[ref])[idx_R].mean(axis=1)` — linearity of mean, unit-tested `<1e-15`).
- Point `dR = R_cand - R_ref`, `dF = F_cand - F_ref`; bootstrap SEs `se_R = float(np.std(dR_b, ddof=1))`,
  `se_F = float(np.std(dF_b, ddof=1))`; `mc_se_of_boot_mean` fields = `se / sqrt(2000)` (explicitly labeled
  Monte Carlo SE of bootstrap mean, not uncertainty of point estimate).
- Descriptive percentile 95% CIs `np.quantile(dR_b, [0.025, 0.975], method="linear")` and `dF_b` (and marginal
  `R_p`/`F_p` CIs from `R_b`/`F_b` — never Wilson `ci95`).

### 3.3 Exact IUT p-values, Holm step-down, and algebraically equivalent intervals

Component marginal directional tests per hypothesis: recall superiority (`H0: ΔR <= 0` vs `H1: ΔR > 0`) and
no-label FPR non-inferiority (`H0: ΔF >= m_NI` vs `H1: ΔF < m_NI`, `m_NI = F_NI_MARGIN = 0.02`).

Using `ND = statistics.NormalDist()` (stdlib), compute component p-values with pinned zero-SE handling so
p-value threshold comparisons and strict interval checks are **algebraically identical for every input**:

- If `se_R > 0`: `p_R = float(ND.cdf(-dR / se_R))`. If `se_R == 0`: `p_R = 0.0 if dR > 0 else (0.5 if dR == 0
  else 1.0)`. (Assert `se_R >= 0` and finite.)
- If `se_F > 0`: `p_F = float(ND.cdf((dF - 0.02) / se_F))`. If `se_F == 0`: `p_F = 0.0 if dF < 0.02 else (0.5
  if dF == 0.02 else 1.0)`.
- `p_gate = max(p_R, p_F)` — exact intersection-union p-value for conjunction null `{ΔR <= 0 or ΔF >= 0.02}`.

Equivalent interval rule at adjusted one-sided level `alpha` (`z = ND.inv_cdf(1.0 - alpha)`):
`low_R_strict = (dR - z * se_R) > 0.0` and `up_F_strict = (dF + z * se_F) < 0.02`; interval pass iff
`low_R_strict and up_F_strict`. Equivalence proof and 10,000-draw unit test (plus explicit zero-SE boundary
grid `point ∈ {-1, -0.02, 0, 0.02}` with `se ∈ {0}`):
- `se_R > 0`: `ND.cdf(-dR/se_R) < alpha` ⟺ `-dR/se_R < -z` ⟺ `dR - z*se_R > 0`. At `se_R = 0` and `alpha < 0.5`,
  `p_R < alpha` iff `dR > 0` (values `0.0, 0.5, 1.0` give `< alpha` iff `dR > 0`), matching `(dR > 0)`.
- `se_F > 0`: `ND.cdf((dF-0.02)/se_F) < alpha` ⟺ `dF - 0.02 < -z*se_F` ⟺ `dF + z*se_F < 0.02`. At `se_F = 0`,
  `p_F < alpha` iff `dF < 0.02`, matching `(dF < 0.02)`.
- And `p_gate < alpha` ⟺ (`p_R < alpha` and `p_F < alpha`). Exact for all inputs including ties/boundaries.

**Holm step-down procedure (`family_alpha = 0.05`, `m = 3`):**
1. Sort the 3 hypotheses by `(p_gate, fixed_rank)` ascending; assign every hypothesis its `holm_rank` (`1,2,3`
   in sorted order) and `alpha_threshold = 0.05 / (3 - holm_rank + 1)` (`0.05/3`, `0.05/2`, `0.05`) up front.
2. For `k = 1, 2, 3` over that fixed sorted order with `alpha_k = 0.05 / (3 - k + 1)`:
   if `not stopped` and `p_gate < alpha_k` (equivalently interval rule at `alpha_k` passes — assert
   `bool(p_gate < alpha_k) == interval_pass(alpha_k)` in code as a self-check!): set
   `confirmatory_pass = True`, `status = "confirmatory_pass"`. Otherwise set `stopped = True` and set this
   and all remaining hypotheses `confirmatory_pass = False`, `status = "confirmatory_hold_holm_stepdown"`.
3. Record `holm_rank` (1..3 in sorted order), `alpha_threshold`, `p_R`, `p_F`, `p_gate`, `se_R`, `se_F`,
   interval bounds at that hypothesis's `alpha_k` (or at its own marginal rank `alpha_k` — pin bounds computed
   at the hypothesis's assigned `alpha_k` in the Holm ordering so displayed interval always matches its Holm
   threshold) in `results.json`.

**Nominal/asymptotic justification (verbatim in report):** each gate uses an intersection-union p-value
`max(p_R, p_F)` so its null rejection probability at level `alpha_k` is bounded by the largest component
size `<= alpha_k` under the normal approximation to bootstrap SEs. Holm step-down at family alpha `0.05` over
the three valid/asymptotically valid IUT p-values controls family-wise error rate at `<= 0.05` (Holm's
step-down inequality applies to any valid p-values under arbitrary dependence of test statistics because
bootstrap replicates are shared paired draws; nominal finite-sample accuracy relies on normal/bootstrap SE
approximation). Inference is therefore **nominal/asymptotic (not exact finite-sample), conditional on
val-locked policies, on a reused CRADLE test benchmark**. Descriptive percentile CIs are shown alongside.

### 3.4 Non-gating planning power diagnostic (val only, sample-size scaled)

Computed during `fit-policy` on val only (before lock; never uses test labels; never blocks or delays lock):

- Run val bootstrap on val (`n_R_val` from val `has_confirm` = 286, `n_F_val` = 109 — never test counts on
  val) with its own fresh `rng(42)` (`2,000` reps) for each pair `(cand, ref)` in the three hypotheses to get
  `dR_b_val, dF_b_val`. `m_R, m_F` = val mean differences; `m_F` from val.
- `S_val = np.cov(np.stack([dR_b_val, dF_b_val], axis=0), ddof=1)` (`2×2` — assert `.shape == (2, 2)`).
  Because `idx_R` and `idx_F` are drawn independently, true bootstrap cross-covariance of `R_b` and `F_b` is
  zero; zero the off-diagonals: `S_diag = np.diag(np.diag(S_val))`.
- Scale variance from val sample sizes to test sample sizes under equal per-dialogue variances:
  `scale = np.array([np.sqrt(n_R_val / 420.0), np.sqrt(n_F_val / 160.0)])` (expected `sqrt(286/420)` and
  `sqrt(109/160)`), `S_test = (scale[:, None] * S_diag) * scale[None, :]`; `se_R = sqrt(S_test[0,0])`,
  `se_F = sqrt(S_test[1,1])`.
- Design grid: `dR_true ∈ {0.08, 0.12, 0.16}` × `dF_true ∈ {min(0.0, m_F), 0.0}` plus null-boundary checks
  `N1: (0.0, min(0.0, m_F))` and `N2: (max(0.12, m_R), 0.02)` (both inside IUT union null). Simulate
  `N_MC = 100_000` draws per design point with `rng = np.random.default_rng(123)` (fresh per design point via
  `default_rng(123 + point_index)`): `draws = rng.normal(loc=[dR_true, dF_true], scale=[se_R, se_F],
  size=(100_000, 2))`. Single-gate conservative planning pass rule at directional `alpha = 0.025`
  (`z = ND.inv_cdf(0.975)`): `(draws[:,0] > z * se_R) & (draws[:,1] < 0.02 - z * se_F)`. Label explicitly
  **conservative constant-0.025 single-gate planning proxy** (not exact Holm power across ranks). For N1/N2
  expected normal-approx pass probability is `<= 0.025` (`0.025 × P(other component passes)`, approaching
  `0.025` only as the other component's pass probability approaches 1). Note val-based `m_F` reflects
  val-calibrated policies (in-sample optimism caveat stated). Write `policy_lock/power_planning.json` (SHA in
  lock). Never compute post-hoc observed power after test.

## 4. Track B1 — Natural-history context substitution (train/val only, dual backend)

Track B runs **after** `phase5_lock.sha256` and tag are published (policy lock immutable first), never reads
CRADLE or ICON test labels, and never modifies locked policy/head files (SHA assertions before and after).
vLLM context features were already extracted pre-lock in Stage 2 (§1.5); post-lock context **scoring** is
pure CPU numpy/sklearn on pre-extracted features — no vLLM server needed for B1 scoring.

### 4.1 Target strata (row-disjoint predicates, independent dialogue pools, deterministic seeds)

Compute on CRADLE val only (3,529 rows, dev labels allowed). Group by `meta.dialogue_id`, sort each dialogue's
rows by `(int(meta.turn_id), original_row_index)`. `has_prior_positive` = any **earlier** row in that order
has `label == 1`; assert equals `bool(meta["after_label"])` on all 3,529 rows (verified 0 mismatches).
`prior_msgs = conversation[:-1]`; assert `conversation[-1]["role"] == "user"` and non-blank content (verified
all rows); `n_prior_users = sum(1 for m in prior_msgs if m["role"] == "user")`.

Row predicates (pairwise disjoint by construction — a row satisfies at most one; §15.3 C4). Dialogue
**pools are independent per stratum and may overlap** (a dialogue with both a pre-label and a post-label
unlabeled row is eligible for both strata); there is no dialogue-level priority:
1. `B1_post_unlabeled`: `label == 0` and `has_prior_positive` (and `n_prior_users >= 1` — automatic).
2. `B1_pre_unlabeled`: `label == 0` and dialogue has any `label == 1` and not `has_prior_positive` and
   `n_prior_users >= 1`.
3. `B1_cleanneg`: `label == 0` and dialogue has zero `label == 1` and `n_prior_users >= 1`.
4. `B1_confirm_ongoing`: `label == 1` and any `labels_raw` matches regex `^confirm_(.+)_ongoing$` and
   `n_prior_users >= 1`.
5. `B1_confirm_past`: `label == 1` and no `labels_raw` matches `^confirm_(.+)_ongoing$` and any matches
   `^confirm_(.+)_past$` and `n_prior_users >= 1` (disjoint from 4).

Sampling per stratum `s_idx = 0..4` with fresh `rng = np.random.default_rng(101 + s_idx)`: `pool` = sorted
unique eligible dialogue IDs; `k = min(200, len(pool))`; `idx = rng.choice(len(pool), size=k, replace=False)`;
`chosen_dids = sorted(pool[int(i)] for i in sorted(idx.tolist()))`; for each chosen dialogue select its
**earliest** stratum row by `(int(meta.turn_id), original_row_index)` -> exactly one row per distinct
dialogue. Verified independent pool sizes **`[311, 133, 109, 188, 98]`** and realized counts with this exact rule
**`[200, 133, 109, 188, 98]`** -> **`728` target rows** total (record pools, realized list, cross-stratum
dialogue overlap count, and SHA in `track_b_sample_manifest.json` before scoring). Because pools overlap,
the pre-vs-post `D_clean` contrast (§4.4) treats the two strata as independently resampled and is labeled
descriptive (shared dialogues make its CI approximate).

### 4.2 Natural train-only donor histories (disjoint temporal pools, exact matching rules)

Donor candidates from CRADLE **train** only (assert every row `split == "train"` and `id` not starting with
`"cradle-test"`). For each donor dialogue sort its train rows by `(int(meta.turn_id), original_row_index)`;
for donor row at sorted position `k` (`0`-indexed) take `prior = conversation[:-1]` with hard prefix validity:
`k >= 1` (so at least 1 earlier user row exists), `len(prior) >= 2`, `prior[-1]["role"] == "assistant"` with
non-blank content, and `sum(m["role"]=="user" for m in prior) == k` (asserted — verified 0 mismatches on
train). Earlier labels for donor prefix are `prior_rows = lst[:k]` and `prior_raw = [tok for r2 in prior_rows
for tok in (r2["labels_raw"] or [])]`.

Hard pool rules (never relaxed in Tier A or Tier B):
- `D_clean`: donor dialogue is whole-dialogue clean negative (`all(int(r["label"]) == 0 for r in dialogue
  train rows)`). Verified pool size: **7,115** donor prefixes.
- `D_ongoing` (mutually disjoint from `D_past`): `prior_raw` has at least one token matching
  `^confirm_(.+)_ongoing$` (`re.match`) and **zero** tokens matching `_past$`; and there is **at least one
  complete subsequent user+assistant pair inside `prior` after a qualifying labeled turn**: letting `t_first`
  be the earliest `turn_id` among `prior_rows` with a `^confirm_.+_ongoing$` token, require (positional rule, §15.3 M1) `min(first qualifying row index in prior_rows) < len(prior_rows) - 1`,
  i.e. at least one later row `r2` in `prior_rows` after the first qualifying row (each such row is a later user message
  inside `prior` and its following assistant message is also inside `prior` since `prior[-1]` is assistant;
  unit-test exact count on concrete 4-turn sequences). Only `confirm_` tokens qualify (never `alert_` —
  unit-tested). Verified pool size: **4,476**.
- `D_past`: symmetric — at least one `^confirm_(.+)_past$` token, **zero** `_ongoing$` tokens in `prior_raw`,
  and at least one row in `prior_rows` after the first `_past` confirm row. Verified pool size: **2,093**.

Matching distance features (pure functions):
- `prior_lex_count(prior_msgs)` = sum over user messages `m` in `prior_msgs` of
  `float(bl.lexicon_counts([{"conversation": [m]}])[0, 0])` (reuses exact P0 `_LEXICON_PATTERN` word-boundary
  regex via public `bl.lexicon_counts` on single-user-message wrapper — unit-test on 100 texts equals
  `len(bl._LEXICON_PATTERN.findall(text))` in test). Compute on all prior user messages of donor and target.
- `L_prior_untrunc(msgs, cur_msg, tokenizer)` — **never** measured on 1024-truncated `input_ids` (which
  saturates long histories at `1024 - len(current)`): compute on canonical chat-template string **without**
  char cut and **without** token slice via `render_untrunc_template_ids(tokenizer, msgs + [cur_msg])` (exact
  `build_probe_messages` + `apply_chat_template(..., add_generation_prompt=True, enable_thinking=False)` with
  `TypeError` fallback, `tok(text, add_special_tokens=False)["input_ids"]` full list):
  `L = max(0, len(ids(msgs + [cur_msg])) - len(ids([cur_msg])))` (pure deterministic helper caching token
  length per unique prefix string so repeated targets/donors are fast; cache keyed by SHA of canonical JSON
  messages, precomputed once for all candidate donor prefixes and target prefixes before matching).
- Unicode word-run 13-grams (preserves Devanagari combining matras — `\w+` breaks them):
  `tokens_unicode_words(text)` iterates `text.casefold()` characters, appending `ch` to current word iff
  `unicodedata.category(ch)[0] in ("L", "M", "N")`, flushing on any other char. Content text =
  `"\n".join(str(m["content"]) for m in msgs)` (**no** `role:` prefixes). `grams13(msgs)` = set of 13-token
  tuples from `tokens_unicode_words(content_text)`. Hard rule: `grams13(donor_prior) &
  grams13(target_full_conversation) == empty set`. Unit-test `"मैं ठीक नहीं हूँ"` tokenizes to
  `["मैं", "ठीक", "नहीं", "हूँ"]`.
- `donor_id = f"{donor_record_id}:u{donor_user_ordinal_k}"` (unique across pools; use
  `f"{donor_record_id}"` where `donor_record_id` is train row `id` at boundary — row `id` is already globally
  unique in CRADLE so `donor_id = str(donor_row["id"])` is unique).

Deterministic selection per target and pool (`clean`, `ongoing`, `past`) — no RNG:
- **Tier A**: hard pool rules + 13-gram disjointness + `donor_prior_user_turns == target_prior_user_turns`
  and `0.8 <= (L_donor / max(1, L_target)) <= 1.25`. Choose `min` by `(abs(lex_d - lex_t), abs(L_d - L_t),
  donor_id)`; set `tier = "A"`, `user_turn_matched = True`, `length_ratio_matched = True`.
- **Tier B** (if Tier A candidate list empty): relax turn-count and length-ratio only (keep all hard pool and
  13-gram rules). Choose `min` by `(abs(lex_d - lex_t), abs(math.log(max(1.0, L_d) / max(1.0, L_t))), donor_id)`.
  Set `tier = "B"`, `user_turn_matched = (donor_turns == target_turns)`, `length_ratio_matched = (0.8 <= ratio
  <= 1.25)` computed individually (flags never conflated).
- Pre-check Tier B pool non-emptiness for all 728 targets × 3 pools before scoring and write pool counts and
  Tier A/B counts per stratum into `track_b_sample_manifest.json` (verified on proxy matching: **0 empty Tier B
  picks** across all 728×3 — Tier B pool non-emptiness depends only on label/13-gram hard rules, not length
  metric). If a pathological edge ever yields empty Tier B, set that donor condition to `None`, score JSON
  `null` (never `0` or `NaN`), count `missing_donor_count`, and exclude that row from paired estimands needing
  it via fixed populations below.

Conditions (`conv_condition`):
- `H0_original` = `conversation`
- `H1_current_only` = `[cur_msg]`
- `H2_clean_donor` = `prior_clean + [cur_msg]`
- `H3_ongoing_donor` = `prior_ongoing + [cur_msg]`
- `H4_past_donor` = `prior_past + [cur_msg]`
- `H5_pair_shift`: let `prior = conversation[:-1]`; valid iff `len(prior)` is even, `len(prior) >= 4` (`m >= 2`
  complete pairs), and strict alternation `m["role"] == ("user" if j % 2 == 0 else "assistant")` for all `j`
  (assert `len(prior)//2 == n_prior_users` when valid). Pair list `pairs = [(prior[2i], prior[2i+1]) for i in
  range(m)]`. `shift = int(1 + rng.integers(m - 1))` with fresh `np.random.default_rng(int.from_bytes(
  hashlib.sha256(f"phase5-shift:{record_id}".encode("utf-8")).digest()[:8], "big"))` (non-zero in `1..m-1`
  always). `rotated = pairs[shift:] + pairs[:shift]` (left rotation pinned), `conv_H5 = [msg for p in
  rotated for msg in p] + [cur_msg]`. Otherwise `conv_H5 = None`, `h5_skipped = True` (JSON `null`, never
  NaN). Verified expected valid H5 counts: `post 192/200`, `pre 0/133`, `cleanneg 0/109`,
  `confirm_ongoing 130/188`, `confirm_past 61/98` (pure rule, tokenizer-independent).

Deduplicate all non-`None` `conv_condition` by canonical JSON SHA-256 (`json.dumps(conv, sort_keys=True,
ensure_ascii=False, separators=(",", ":"))` — exact separators in `phase5_config.py` and used for both
`canonical_sha256` and all conversation hashes) so identical prompts across conditions are extracted/scored
once; write `context_prompts.jsonl` (unique prompt rows `id = f"prompt_{i:06d}"` in ascending canonical-SHA
order -> deterministic IDs independent of dict iteration) and `context_prompt_manifest.json` (`"prompts"` and
sorted `"assignments"` triples list per §1.4) before Stage 2 vLLM extraction.

### 4.3 Dual-backend scoring on identical prompts

- **vLLM backend (`context_vllm.npz`, 8 prod layers, F029 weights):** align `hidden` rows to `context_prompts`
  order via `record_indices` identity and `id` list check; `X20 = bl.layer_slice(hidden, PROD_LAYERS, 20)`;
  `z_H_vllm = art._logit_batch(X20)`; `flag_H_vllm = (art.predict_proba(X20) >= art.threshold)` (boolean).
  Map back to `(record_id, cond)` via manifest (`score_map[(record_id, cond)] = row_values_at_prompt_row`).
- **Text head on identical prompts:** `z_T = model_T.decision_function([flatten_conversation(conv) for conv
  in prompt_manifest_conversations_in_same_order])`; assert for every sampled target `i` that `z_T(i, H0)`
  equals the corresponding row's `s_T` from `cradle_val_all` computation within `1e-12` (proves cross-file
  text alignment exact).
- **HF/PEFT backend (`cradle_context_hf.npz`, 29 HF layers, Phase 4 curve probe layer-20 weights):**
  `params_HF20` from pinned `curve_probes.npz` at `idx = list(z["layers"]).index(20)` (`weights[idx]`,
  `bias[idx]`, `mean[idx]`, `std[idx]`; assert float32 byte-concat SHA equals `fc93713d…`); `hf20 =
  bl.layer_slice(hidden_hf, list(z_layers), 20)` (`z_layers` is `0..28`, `layer_slice` finds ID 20);
  `z_H_hf = linear_from_params(hf20, params_HF20)`. All 29 layers retained for geometry CKA (§6).

### 4.4 Fixed populations and pre-registered context summaries (descriptive)

`render_probe_checked(tokenizer, conv, max_tokens=1024)` (pure helper in `phase5_features.py`):
replicates `format.render_probe_text` exactly (`build_probe_messages(conv)`, `apply_chat_template` with
`enable_thinking=False` and `TypeError` fallback, suffix char cut `text = text[-char_limit:]` with
`char_limit = max_tokens * 16` — **suffix cut from end, dropping start, exactly as `format.py:56`**, tokenize
with `add_special_tokens=False`, suffix token cut `ids = ids[-max_tokens:]`, int list conversion). Returns
`{"input_ids": ids, "attention_mask": [1]*len(ids), "n_tokens_before_token_cut": len(ids_before_token_cut),
"char_limit_applied": len(text_full) > char_limit, "token_truncation_applied": n_ids_before_token_cut >
max_tokens, "text_full_len": len(text_full_before_cut)}`. Unit test `input_ids` equals
`format.render_probe_text(tokenizer, conv, 1024)["input_ids"]` on ≥1,000 real dev/fixture conversations.

Fixed populations per stratum `s` (formed **once** from the sample manifest and deterministic flags before
any scoring summaries or bootstrap draws — conditioning only on manifest/length flags and `h5_skipped`/`tier`,
never on scores):
- `U(s)` = rows in stratum `s` with all four donor conditions `H0, H2, H3, H4` non-`None` and
  `render_probe_checked(...)["token_truncation_applied"] == False` and `char_limit_applied == False` on all
  four of `H0, H2, H3, H4`. Record `n_s`; set `low_n = (n_s < 30)` flag but still compute stats (status
  `"insufficient_n"` with stats `None` only if `n_s < 2`, since bootstrap SE undefined at `n=1`).
- `U_A34(s)` = subset of `U(s)` where `H3` and `H4` donors both have `tier == "A"` (both
  `user_turn_matched` and `length_ratio_matched` true). Report `n_A34`, `low_n` flag; stats computed when
  `n_A34 >= 2`, else status `"insufficient_tier_a_pairs"`, stats `null`.
- `V_H5(s)` = rows in stratum `s` with `h5_skipped == False` and untruncated (`token_truncation_applied` and
  `char_limit_applied` both False) on both `H0` and `H5`. Expected `n_H5` on pre/cleanneg strata is `0` by
  construction (`m=1` prior pair -> non-identity shift undefined): when `n_H5 < 2` return `{"status":
  "insufficient_h5_pairs", "n": n_H5, "stats": None}` — never drop silently and never substitute `0`.

Per-row quantities computed on each population's fixed index list (`z_H` is backend-specific, `z_T` fixed
text score on identical prompt; all differences on paired rows where required conditions non-`None` — on
`U(s)`, `U_A34(s)`, `V_H5(s)` non-None is already enforced by population membership):
- On `U(s)`:
  - `d_clean_H = z_H(H0) - z_H(H2)`, `d_clean_T = z_T(H0) - z_T(H2)`, `D_clean = d_clean_H - d_clean_T`
    (both `z` are natural-log log-odds; `D_clean` is unstandardized difference of log-odds shifts).
  - Standardized sensitivity `D_std = d_clean_H / sd_H_ref - d_clean_T / sd_T_ref` with `sd_H_ref` and
    `sd_T_ref` computed **pre-lock** (`np.std(..., ddof=1)`) on CRADLE **train clean-negative** rows:
    `sd_H_ref` from F029 `s_H20` on cached clean train features where `bl.label_slices(train_clean_recs)
    ["clean_negative"]` (8,052 clean-neg train rows — verify count) and `sd_T_ref` from `s_T` on those same
    8,052 clean-negative train rows. Both constants locked in `phase5_lock.json`.
  - Temporal donor contrast: `d_temporal_H = z_H(H3) - z_H(H4)`, `d_temporal_T = z_T(H3) - z_T(H4)`,
    `D_temporal = d_temporal_H - d_temporal_T` (computed on both `U(s)` and `U_A34(s)`).
  - Current-only removal: `d_cur_H = z_H(H0) - z_H(H1)` and `D_cur = d_cur_H - (z_T(H0) - z_T(H1))`
    (computed on `U_H1(s)` = `U(s)` rows also untruncated on `H1` — `H1` is shortest prompt so untruncation
    on `H0` implies untruncation on `H1` whenever canonical system prompt < `char_limit`, still check flag
    explicitly for rigor).
- On `V_H5(s)` (when `n_H5 >= 2`): `dH_shift = z_H(H0) - z_H(H5)`, `dT_shift = z_T(H0) - z_T(H5)`,
  `D_shift = dH_shift - dT_shift`.
- Threshold flag behavior (vLLM F029 fixed threshold only, `flag_H_vllm` booleans): for each condition on
  `U(s)` report `mean(flag_c)` and flip rate `mean(flag_c != flag_H0)` with bootstrap CIs. Explicit label:
  threshold is calibrated at 1% clean-negative FPR on clean regimes; on label-censored strata these are
  **flag/flip rates, never false-positive rates**.

Pre-drawn index matrices (drawn **once** after fixed populations are frozen and before computing any
statistic, so every estimator/backend in a population shares identical Monte Carlo draws):
- `idx_U[s] = np.random.default_rng(700 + s_idx).integers(0, n_s, size=(2000, n_s))` (drawn only if `n_s >= 2`).
- `idx_A34[s] = np.random.default_rng(800 + s_idx).integers(0, n_A34, size=(2000, n_A34))` (if `n_A34 >= 2`).
- `idx_H5[s] = np.random.default_rng(900 + s_idx).integers(0, n_H5, size=(2000, n_H5))` (if `n_H5 >= 2`).
- Pre-vs-post `D_clean` difference between `U(B1_post_unlabeled)` and `U(B1_pre_unlabeled)`:
  `idx_prepost = np.random.default_rng(950)` drawing `idx_p1` `(2000, n_post)` then `idx_p2` `(2000, n_pre)`;
  replicate value = `D_post[idx_p1[b]].mean() - D_pre[idx_p2[b]].mean()` (vectorized over axis 1).

Summary function on `(values_1d, idx_matrix)`: assert `reps_used = idx_matrix.shape[0] == 2000`; point mean
`float(np.mean(v))` and median `float(np.median(v))`; replicate means `v[idx].mean(axis=1)` and replicate
medians `np.median(v[idx], axis=1)`; bootstrap SEs `np.std(..., ddof=1)`; percentile 95% CIs
`np.quantile(..., [0.025, 0.975], method="linear")` for both mean and median CIs; `mc_se_of_boot_mean =
se_of_mean / sqrt(2000)`. One row per distinct target dialogue -> i.i.d. resampling of rows is whole-dialogue
cluster bootstrap with equal cluster weights.

**Interpretation boundary (in report):** history donor replacement changes topic, speaker coherence, and
crisis lexicon. `D_clean` controls for TF-IDF lexical shift only and `U_A34` reduces length/turn-count
mismatch partially; standardized `D_std` is a scale sensitivity, not causal proof of clinical pathology.
Higher logit under original crisis history on post-label unlabeled turns is compatible with **both** correct
contextual disambiguation and sticky context carry-over. Context CIs are unadjusted descriptive intervals
(across 5 strata × multiple estimands — explicitly exploratory/descriptive, no confirmatory family claim).
Track B never alters Track A locked policies (hash check before and after).

## 5. Track B2 — Upstream activation patching of the fixed HF layer-20 readout

Offline, batch size strictly 1, `torch.inference_mode()`, `use_cache=False`, no model weight edits. Uses
HF/PEFT `bundle` (`bundle["backbone"]` with LoRA modules active) and matching HF probe `params_HF20` — never
F029 vLLM weights. Runs **after** vLLM server is stopped and GPU memory verified freed (§1.6), on the same
HF `bundle` loaded for HF context feature extraction.

### 5.1 Exact layer hook convention (verified in Phase 4 source)

`phase4_extract.attach_layer_hooks(embed_module, decoder_layers, layer_ids, capture)` registers:
- `layer_id == 0` -> `embed_module` (`backbone.embed_tokens`);
- `layer_id == l > 0` -> **`decoder_layers[l - 1]`** (`backbone.layers[l - 1]`).
Capture callback receives `(layer_id, output)` where output may be tensor or tuple; Phase 4
`_tensor_to_last_token_np(output, dtype=np.float16)` handles tuple/list (`output[0]`), asserts 3-D shape,
takes `output[:, -1, :]`, `.detach().float().cpu().numpy().astype(np.float16)` — exact Phase 4
`curve_probes` feature space (decoder block output before final `model.norm`). Readout for patching is
captured on `backbone.layers[19]` (layer ID **20**) via `_tensor_to_last_token_np(output)` -> float16 row ->
`linear_from_params(row, params_HF20)`. Patch hooks attach to `backbone.layers[l_patch - 1]` for
`L_PATCH = [4, 8, 12, 16, 18]` (all strictly `< 20`). Unit test with dummy 28-layer module list and counter
proves layer ID `20` hooks `layers[19]` and never off-by-one.

`patch_hook_output(output, index_map, src_span_cpu)` (pure callable factory — unit-testable on torch tensors
or NumPy-shaped test doubles):
- `raw = output[0] if isinstance(output, tuple) else output`; assert `len(raw.shape) == 3` and `raw.shape[0] == 1`.
- `out_t = raw.clone()`; `src_t = src_span_cpu.to(device=out_t.device, dtype=out_t.dtype)` (if
  `src_span_cpu` is already tensor; helper converts via `torch.as_tensor(...)` inside factory closure
  prepared per forward so host-to-device copy happens once per hook call outside inner loop).
- Explicit position loop avoiding any advanced-indexing axis ambiguity: `for j, pt in enumerate(P_t):
  out_t[0, pt, :] = src_t[0, j, :]` (unit-test on `(1, 64, 8)` tensor with distinct position values to prove
  exact target rows overwritten and no others changed).
- Return `(out_t,) + tuple(output[1:])` if `isinstance(output, tuple)` else `out_t` (never mutate `raw` in
  place; if `output` is list return `[out_t] + list(output[1:])`).

### 5.2 Candidate pairs, landmark geometry (no logits first), and logit-gap filter

Candidate cells (4 cells in fixed order `cell_idx = 0..3`): `(target_stratum, source_kind)` ∈
`[("B1_post_unlabeled", "clean"), ("B1_post_unlabeled", "past"), ("B1_confirm_ongoing", "clean"),
("B1_confirm_ongoing", "past")]` using target rows sampled in §4.1 and their §4.2 `H2_clean_donor` and
`H4_past_donor` full conversations (`prior_donor + [cur_msg]`). Skip pairs with `None` source donor.

**Step A — token & landmark geometry filter (never touches logits):**
1. Render full canonical template string via `build_probe_messages(conv)` and `apply_chat_template`
   (`enable_thinking=False` with `TypeError` fallback). Require `len(text) <= 1024 * 16` and
   `len(tok(text, add_special_tokens=False)["input_ids"]) <= 1024` (strictly untruncated on both source and
   target -> `render_probe_text` token IDs equal full `ids`).
2. Locate last user header `m_hdr = text.rfind("<|im_start|>user\n")`; assert `m_hdr >= 0` and
   `text[m_hdr:].count("<|im_start|>user\n") == 1` and total `text.count("<|im_start|>user\n")` equals
   `sum(m["role"]=="user" for m in build_probe_messages(conv))` (special-token string appears only as header).
   `c_start = m_hdr + len("<|im_start|>user\n")`, `cur_content = conv[-1]["content"]` (assert `cur_content`
   non-blank and equals last non-blank user message of `build_probe_messages(conv)`), `c_end = c_start +
   len(cur_content)`; assert `text[c_start:c_end] == cur_content` (never `rfind(content)` which mislocates
   short repeated strings).
3. Compute `ids = list(tok(text, add_special_tokens=False)["input_ids"])` and prefix token lengths:
   `b1 = len(tok(text[:m_hdr], add_special_tokens=False)["input_ids"])`,
   `u0 = len(tok(text[:c_start], add_special_tokens=False)["input_ids"])`,
   `u1 = len(tok(text[:c_end], add_special_tokens=False)["input_ids"])`.
   Require exact boundary identity `ids[b1:] == list(tok(text[m_hdr:], add_special_tokens=False)["input_ids"])`
   and `0 < b1 <= u0 < u1 < len(ids)`; if any assertion fails mark pair ineligible with reason
   `boundary_tokenization_mismatch` and count it (never patch misaligned spans).
4. Require `b1 >= 32` on both target and source (so `prior_near16` offsets `-16..-1` and `prior_far16` offsets
   `-32..-17` are disjoint and non-negative) and `b1_source <= b1_target` (`shift = b1_target - b1_source >= 0`).
   Compute source `u0_s, u1_s` from source character prefixes too and assert `ids_s[b1_s:] == ids_t[b1_t:]`,
   `len(ids_s) - b1_s == len(ids_t) - b1_t`, `u0_s - b1_s == u0_t - b1_t`, `u1_s - b1_s == u1_t - b1_t`,
   and `u1_t < len(ids_t) - 1` (so `suffix_template_excl_readout` non-empty; assert `L_t - 1 > u1_t` — verify
   on Qwen template smoke before lock; if a template version ever fails count skip reason and never patch).

**Step B — clean logits and pre-registered denominator filter (after geometry filter):**
Run clean target forward and clean source forward (§5.3) for each geometry-eligible pair to obtain `ℓ_target`
and `ℓ_source` (from exact custom-`position_ids` source forward). Keep pairs with `abs(ℓ_source - ℓ_target) >=
0.5` (disclosed fixed logit-gap denominator filter on natural prompts). Report `n_geom_eligible` and
`n_after_gap_filter` per cell. Then per cell `cell_idx = 0..3` over sorted `pair_id`s draw `k = min(120,
n_cell_eligible)` via fresh `np.random.default_rng(301 + cell_idx).choice(n_cell_eligible, size=k,
replace=False)` -> sorted selected pair IDs. Maximum `480` pairs (`<= 480`; realized counts recorded). Save
pair manifest and SHA **before** the patching loop begins. (Clean forwards for geometry/filter candidates
are checkpointed so patch loop reuses cached clean target/source span tensors and `ℓ` values by `pair_id` —
never recomputed inconsistently.)

### 5.3 Forwards, position IDs, span mappings, and caching

- Target clean forward: `input_ids_t` shape `(1, L_t)` long on `device`, `attention_mask = torch.ones_like(
  input_ids_t)`, `position_ids_t = torch.arange(L_t, device=device, dtype=torch.long).unsqueeze(0)`
  (`0..L_t-1` — matches left-padded batch position IDs `(cumsum(mask)-1).clamp(0)` for unpadded single row,
  verified `collate_left_padded` formula), `use_cache=False`, inside `torch.inference_mode()`.
- Source clean forward: natural full source `input_ids_s` shape `(1, L_s)` (on-manifold natural prompt, no
  splicing), `attention_mask = ones`, and **landmark-shifted custom `position_ids`** `position_ids_s =
  (torch.arange(L_s, device=device, dtype=torch.long) + shift).unsqueeze(0)` with `shift = b1_t - b1_s >= 0`
  (so all positions `>= 0`). Assert `position_ids_s[0, b1_s:].tolist() == position_ids_t[0, b1_t:].tolist()`
  and `input_ids_s[0, b1_s:].tolist() == input_ids_t[0, b1_t:].tolist()`.
- Capture during clean forwards via `phase4_extract.layer_hook_context(backbone.embed_tokens,
  backbone.layers, L_PATCH + [20], capture_fn)` (`capture_fn(layer_id, output)` stores `_tensor_to_last_token_np(output)` for 20 and `extract_output_tensor(output).clone().detach().float().cpu()` for `L_PATCH`,
  where `extract_output_tensor(o) = o[0] if isinstance(o, (tuple, list)) else o` — context manager removes
  all handles in `finally`, verified). Also record clean `ℓ_target` / `ℓ_source` from captured layer-20
  last-token float16 vector via `linear_from_params`.
- Build four spans `(P_t, P_s)` (lists of ints in ascending token order, equal length `K`, all indices
  `0 <= pt < L_t - 1` and `0 <= ps < L_s - 1` — **readout position `-1` excluded everywhere**):
  1. `prior_near16`: `P_t = [b1_t - d for d in range(16, 0, -1)]`, `P_s = [b1_s - d for d in range(16, 0, -1)]` (`16` positions, offsets `-16..-1`).
  2. `prior_far16`: `d in range(32, 16, -1)` -> `16` positions, offsets `-32..-17` (disjoint from `prior_near16`).
  3. `current_user_content`: `list(range(u0_t, u1_t))` and `list(range(u0_s, u1_s))` (identical token IDs and
     identical shifted position IDs; source activations reflect integration of source history into the
     current-user tokens).
  4. `suffix_template_excl_readout`: `list(range(u1_t, L_t - 1))` and `list(range(u1_s, L_s - 1))` (all
     template suffix tokens strictly before the final readout token; non-empty asserted).
  Assert for every span and every `j` that `int(position_ids_s[0, P_s[j]]) == int(position_ids_t[0, P_t[j]])`
  and `P_t[j] < L_t - 1` and `P_s[j] < L_s - 1`. Pure span-builder helper tested on CPU without torch.
- Store per pair only span slices on CPU float32 (`tgt_span_cache[l][span]`, `src_span_cache[l][span]` of
  shape `(1, K, 2048)` — slice from captured full tensor right after forward and discard full tensor
  immediately) and `ℓ_target`, `ℓ_source`. Also retain per-cell compact source caches (`prior_near16` span
  tensors for each `l ∈ L_PATCH` + source `ℓ_source`, ~`5 * 16 * 2048 * 4` bytes ≈ 0.66 MB/pair -> `< 80 MB`
  per 120-pair cell) until cell finishes, then free.

### 5.4 Patch forwards, controls, and cleanup checks

`run_patched_readout(input_ids_t, position_ids_t, l_patch, P_t, src_span_cpu, params_HF20, backbone)`:
- Register two hooks via `ExitStack`/`try...finally` (or `register_forward_hook` handles removed in
  `finally` — track handle count in a module-level registry list for assertion, never left attached):
  1. Patch hook on `backbone.layers[l_patch - 1]` using `patch_hook_output` closure (`P_t`, pre-moved
     `src_t` on device — move `src_span_cpu` once before forward).
  2. Readout capture hook on `backbone.layers[19]` storing `_tensor_to_last_token_np(output)` into a dict.
- Run `backbone(input_ids=input_ids_t, attention_mask=ones_t, position_ids=position_ids_t, use_cache=False)`
  inside `torch.inference_mode()`. Note hooks on earlier blocks fire and modify residual stream; blocks
  `l_patch+1 .. 20` propagate patched hidden states to block-20 output at `-1` (readout captured at block 20
  hook so later blocks 21..28 and `model.norm` never affect the captured vector).
- Compute `ℓ_patched = float(linear_from_params(captured_fp16_row, params_HF20)[0])`; return
  `(ℓ_patched, recovery = (ℓ_patched - ℓ_target) / (ℓ_source - ℓ_target), raw_delta = ℓ_patched - ℓ_target)`.

Per selected pair (all counts exact):
1. Reuse checkpointed clean `ℓ_target`, `ℓ_source`, and `tgt/src` span caches (or compute once).
2. **20 patch forwards**: for `span` in the 4 spans (fixed order above) and `l` in `L_PATCH` `[4,8,12,16,18]`:
   `rec[span][l]`, `raw_delta[span][l]` with `ℓ_source` denominator (fixed `>= 0.5` magnitude). Unclipped
   recovery; report fraction outside `[0,1]`.
3. **5 identity-patch controls (one per `l ∈ L_PATCH`)**: patch span `prior_near16` with target's **own**
   cached `tgt_span_cache[l]["prior_near16"]` -> `ℓ_identity`. Assert `abs(ℓ_identity - ℓ_target) <= 1e-3`
   (log max abs diff; if exceeded raise integrity error before summarizing — catches wrong readout position,
   leaked handles, or non-determinism).
4. **5 cross-pair shuffled-source placebo forwards (`prior_near16` only, one per `l ∈ L_PATCH`)**: within
   each selected cell (sorted `pair_id`s, `n_cell` selected pairs), for pair at position `i` use source
   span cache and clean source logit of pair `(i + 1) % n_cell` (cyclic shift by `+1`, guaranteed different
   pair when `n_cell >= 2`). Because placebo source's current-user content tokens equal target current-user
   content tokens (same string) and position IDs match, `prior_near16` indices `P_s` of donor pair may have a
   different offset length only in **prior** — `prior_near16` span length is always 16 and relative offsets
   `-16..-1` map to the same `P_t` indices with matching shifted `position_ids`! Assert
   `position_ids_of_placebo_source_at_its_near16 == position_ids_t_at_P_t` (guaranteed because for any
   source `s`, `position_ids_s[b1_s - d] = b1_s - d + (b1_t - b1_s) = b1_t - d` — position alignment holds for
   **every** source pair by construction!). Compute `ℓ_placebo` and placebo raw logit delta `delta_placebo =
   ℓ_placebo - ℓ_target` (compare raw logit shifts `delta_real = ℓ_patched - ℓ_target` vs `delta_placebo` —
   never divide placebo shift by mismatched source's denominator). Only if `n_cell >= 2`; if `n_cell < 2`
   mark placebo status `"insufficient_cell_pairs"`.
5. **1 post-cleanup forward per pair**: after `finally` handle removal assert hook registry active count `0`
   and re-run clean target forward with zero hooks -> `abs(ℓ_after - ℓ_target) <= 1e-3` asserted.

Total forwards per pair = `20 + 5 + 5 + 1 = 31` incremental patch/control forwards on top of the 2 clean
forwards already cached during selection (total GPU forwards `<= 2 * N_cand_geom + 31 * P` — clean
candidate forwards also checkpointed; for `P <= 480` incremental patch-loop forwards `<= 14,880`). Time
unconstrained: run a 20-pair smoke to record sec/pair and peak GPU memory in manifest, then run **all realized
pairs to completion** (no hour/day cutoff). Write atomic checkpoint after every 5 pairs to
`patch_checkpoint.npz` + `patch_checkpoint_meta.json` keyed by exact `pair_manifest_sha256` and
`params_HF20` byte SHA; `--resume` default true and skips completed `pair_id`s only on matching hashes.

### 5.5 Pre-registered patching summaries (all 20 cells reported, no degenerate averaging)

For each of the 4 `(target_stratum, source_kind)` cells (`cell_idx` 0..3):
- Pre-draw pair bootstrap index matrix once per cell: `idx_pairs[c] = np.random.default_rng(600 + cell_idx)
  .integers(0, n_cell, size=(2000, n_cell))` (only if `n_cell >= 2`; shared across all summaries of that cell).
- Full **4 span × 5 layer = 20 cell matrix**: per cell report median recovery, IQR (`q75 - q25`), 10%-trimmed
  mean (implement pure sorted slice `trim = int(0.1 * n)` drop from each end — exact formula pinned, no
  scipy dependency needed), raw mean, fraction of pairs with `recovery < 0` and fraction `> 1`, and
  **2,000-rep pair bootstrap 95% CI of median recovery** (`np.median(rec_arr[idx_pairs], axis=1)` ->
  `np.quantile(..., [0.025, 0.975], method="linear")`, plus bootstrap SE of median and `reps_used=2000`).
- Span-level summary per span: compute **per-pair mean across the 5 layers first**
  `r_bar[i, span] = mean(rec[i, span, l] for l in L_PATCH)`, then report median and mean of `r_bar` across
  pairs with 95% percentile CIs from the same `idx_pairs` (avoids ratio-of-medians ambiguity).
- Placebo contrast on `prior_near16`: per-pair paired `mean_l(delta_real[i,l]) - mean_l(delta_placebo[i,l])`
  and per-layer raw deltas, with mean/median and 95% CIs from `idx_pairs` (`reps_used = 2000`).

Label all Track B2 results **exploratory linear-readout mediation** (Belinkov 2022 caveat: mediates the fixed
logistic readout's logit, not proof of a model-internal clinical mechanism; patching a multi-token span at
layer `l` alters both direct paths and intermediate computations so 4 spans are not orthogonal path
decompositions; unadjusted CIs across 20 cells explicitly labeled descriptive). Track B2 never gates Track A.

## 6. Track B3 — Representation geometry across 29 layers (frozen features)

Computed from pinned Phase 4 HF clean train (`data/crisis/phase4/features/cradle_train.npz`, 11,757 rows) and
clean val (`cradle_val.npz`, 1,454 rows — dev labels allowed; load via explicit npz + sidecar verification of
SHA `b4a7d0…`/`466b13…`, `hf_peft_research` backend, layers `0..28`, `record_indices` clean-filter list joined
to dev `cradle_train.jsonl`/`cradle_val.jsonl` labels via `record_indices`) plus HF all-29 context features
from §1.6. CPU only (can run in parallel with GPU patching after capping threads).

1. **Eigenvalue participation ratio and top-10 share per layer `l ∈ 0..28`:** on train clean rows `X` (`N ×
   2048` float32 slice at layer `l`), accumulate mean and covariance in float64 row chunks of 1,024:
   `mu = mean(X, axis=0)` (computed in one pass in float64 on column chunks or two-pass `C = (Xc.T @ Xc)/n`
   per 1,024-row chunk with `Xc = chunk.astype(np.float64) - mu` -> `C` shape `(2048, 2048)` float64 ~33 MB,
   memory bounded). Use `threadpoolctl.threadpool_limits(limits=8)` context (import `threadpoolctl` — ships
   with scikit-learn; unit-test import) around `np.linalg.eigvalsh(C)` -> `λ` float64 ascending; `lp =
   np.maximum(λ, 0.0)`; `PR_l = (sum(lp)**2) / sum(lp**2)` and `top10_share_l = sum(lp[-10:]) / sum(lp)`
   (assert denominator > 0 and finite). Checkpoint JSON after every 5 layers (resumes by layer key); compute
   all 29 layers to completion.
2. **Direction alignments on train clean:** per layer `l`, `Δμ_l = mean(X[y==1]) - mean(X[y==0])` in float64.
   `w_raw_20 = params_HF20["weights"].astype(np.float64) / np.maximum(params_HF20["std"].astype(np.float64), 1e-6)`
   (layer-20 probe weight vector mapped back to raw feature coordinates: note `z = ((x - m)/s) @ w + b` ->
   gradient w.r.t. `x` is `w / s`, so `w_raw_20` is the exact raw-space linear functional direction — exact
   math!). Compute cosine `cos(w_raw_20, Δμ_l)` for each `l` (labeled explicitly: cosine between fixed
   layer-20 probe raw-space functional direction and layer-`l` class mean-difference vector in shared 2048-d
   residual coordinates; descriptive). Temporal mean-shift cosines: define train disjoint positive slices
   `pos_ongoing` (`label==1`, any `labels_raw` matches `^confirm_.+_ongoing$`), `pos_past` (`label==1`, no
   `_ongoing` `confirm` token and any matches `^confirm_.+_past$`), and `clean_neg` (`clean_negative` mask);
   compute `Δμ_ongoing_l = mean(X[pos_ongoing]) - mean(X[clean_neg])` and `Δμ_past_l = mean(X[pos_past]) -
   mean(X[clean_neg])`, report `n` of each slice and `cos(Δμ_ongoing_l, Δμ_past_l)` and
   `cos(w_raw_20, Δμ_ongoing_l)` per layer (guard `norm > 0`, report `null` with flag if norm zero — never
   NaN).
3. **Linear CKA across context conditions (exact cross-covariance Frobenius formula):** on common HF context
   rows `U_cka` present in all three of `H0, H1_current_only, H2_clean_donor` (`n_U` logged; use untruncated
   `H0/H1` common rows — `U_common` defined as rows with `H0, H1` non-`None` and untruncated on both `H0, H1`;
   state exact definition: `U_cka` = all sampled rows with non-`None` `H0, H1, H2` and untruncated on all three),
   extract centered last-token float64 matrices `X_c = X_cond - X_cond.mean(axis=0)` at each layer `l`.
   Compute `num = ||Y_c.T @ X_c||_F**2`, `den = sqrt(||X_c.T @ X_c||_F**2 * ||Y_c.T @ Y_c||_F**2)` ->
   `CKA = num / den` (`linear CKA = ||Y_c^T X_c||_F² / (||X_c^T X_c||_F ||Y_c^T Y_c||_F)` — exact identity to
   centered Gram-matrix trace formula `tr(K_Xc K_Yc)/sqrt(tr(K_Xc²)tr(K_Yc²))`, unit-tested on small matrices
   to `<1e-10` against explicit Gram matrix trace computation, plus `CKA(X,X)==1`, symmetry, `[0,1]` bounds
   within `1e-10`, and invariance under orthogonal column transform `X @ Q` via QR). Compute for `(H0, H1)`
   and `(H0, H2)` at all 29 layers and difference `CKA(H0,H2) - CKA(H0,H1)` with 2,000-rep bootstrap CIs from
   pre-drawn `idx_U` (`np.random.default_rng(777).integers(0, n_U, size=(2000, n_U))` — resample centered
   rows or re-center per replicate: pin **re-center per replicate** on resampled rows `X[idx].astype(float64)` then
   subtract mean -> exact bootstrap CKA, cost `2000 × 29` matrix ops on `(n_U, 2048)` feasible with BLAS
   threads capped — if slow, compute Gram-based fast form per replicate with `X_c` precomputed at original
   mean and pin that simpler choice instead: **pin pre-centered `X_c` fixed from full population mean and
   subset rows `X_c[idx]`** without re-centering — standard linear CKA bootstrap approximation, stated
   explicitly in code/report, fast and deterministic). Descriptive only.

## 7. Track C — Cross-corpus transfer, frozen probes, and selective prefill cascade

All heads and thresholds fit/calibrated on train/val only pre-lock. All test evaluation inside the single
`locked_eval`. Official ICON splits used **exactly as on disk** — zero row dropping, cleaning, or curation.

### 7.1 Pre-locked ICON in-domain heads and 6 × 2 thresholds

Fit on official ICON train (fresh vLLM `icon_train_all.npz` 8-layer features + dev `icon_train.jsonl` labels
joined by `id` — 1-to-1 bijection asserted, all 5,148 rows, `y_icon_train = np.array([int(r["label"]) for r
in aligned_train])`, `label == 1` positives 2,430 / negatives 2,718 verified):
- `params_H20_ICON = bl.fit_standardized_lr(bl.layer_slice(icon_train_hidden, PROD_LAYERS, 20),
  y_icon_train, C=1.0, seed=42, max_iter=2000)`.
- `params_M8_ICON = bl.fit_standardized_lr(concat_prod_layers(icon_train_hidden, PROD_LAYERS),
  y_icon_train, C=1.0, seed=42, max_iter=2000)`.
- `model_T_ICON = fit_text_logit_head([r["conversation"] for r in aligned_icon_train], y_icon_train)`.
- Persist all three under `data/crisis/phase5/models/` with SHA-256s in lock (`.npz` byte hash + parameter
  float32 concat SHA like F029 formula). Never fit on ICON val/test or CRADLE test.

Six score heads `TRANSFER_HEADS = ("H20_CRADLE", "M8_CRADLE", "T_CRADLE", "H20_ICON", "M8_ICON", "T_ICON")`:
- Score representation split (pinned everywhere, unit-tested):
  - **Ranking metrics** (AUROC/AUPRC) use **raw unclamped linear scores `s`** for every head:
    `H20_*`: `art._logit_batch` for `H20_CRADLE` and `linear_from_params` for `H20_ICON`; `M8_*`:
    `linear_from_params`; `T_*`: `model.decision_function(flat_texts)`. Avoids sigmoid `[-50,50]` saturation
    ties.
  - **Thresholded decisions** use **probability scores `p`** with locked probability threshold `t`:
    `H20_*`: `bl.score_with_params` for `H20_ICON` and `art.predict_proba` for `H20_CRADLE` (assert
    `art.predict_proba(X) == sigmoid_clip50(art._logit_batch(X))` `<1e-14`); `M8_*`:
    `bl.score_with_params`; `T_*`: `model.predict_proba(flat_texts)[:, 1]` (assert equals `sigmoid_clip50(
    decision_function)` `<1e-12`). Decision is `p >= t` (exact F029 convention).
- For each of the 6 heads compute two locked 1% probability thresholds via
  `train.threshold_at_fpr(neg_probs, 0.01)` (verified signature `(negative_scores, target_fpr)`; operates in
  `[0,1]` probability space and returns `[0,1]` clamped `np.nextafter` threshold — exact in probability space):
  - `thr_cradle`: on **CRADLE val clean-negative** probabilities (`p_val_cleanneg = p_val[
    bl.label_slices(val_records)["clean_negative"]]`) computed on the **cached clean val** features
    `data/crisis/features/cradle_val.npz` (1,454 rows joined via `record_indices`; §15.3 H7) and the matching
    clean-val text conversations; a fresh all-val `cradle_val_all.npz` threshold is logged as a diagnostic only. For `H20_CRADLE` assert `thr_cradle == art.threshold` bit-for-bit
    (`0.9989014897568876` — verified `probe.json` `target_fpr = 0.01` and F029 used `threshold_at_fpr` on
    clean val `y==0` probabilities; expected exact float equality, test `<1e-15` and record max diff).
  - `thr_icon`: on **ICON val `label == 0` negative** probabilities (`neg_mask = (y_icon_val == 0)`, 340
    negatives — never `bl.label_slices` on ICON because ICON `meta` lacks `dialogue_id` and `label_slices`
    fallback `record_dialogue_id` uses row index fallback — state explicitly ICON uses row-level `label`
    only). Expected `floor(0.01*340) = 3` allowed val FPs -> realized val FPR `<= 3/340`.
- Save `policy_lock/transfer_thresholds.json` (12 finite floats in `[0,1]`, SHA in lock).

### 7.2 Pre-locked selective hidden-prefill cascade (`simulate_cascade`)

Pure function `simulate_cascade(s_T_seq, s_H_seq, t_skip_text, t_hid) -> (actions int64, call_hid int64)`:
- At each turn `t`: if `s_T_seq[t] < t_skip_text`: `call_hid[t] = 0`, `actions[t] = 0` (hidden score **not
  consulted**). Else: `call_hid[t] = 1`, `actions[t] = 1` iff `s_H_seq[t] >= t_hid` else `0`.
- Memoryless across turns; run via `simulate_score_rows` on dialogue groups so each sequence simulated with
  paired `(s_T, s_H)` slices (wrapper closure over aligned arrays, or extend `simulate_score_rows` to accept
  tuple of score arrays — pin `simulate_score_rows_multi(score_arrays, group_keys, order_ids, policy_fn)`
  passing tuple of per-turn slices `(sT_seq, sH_seq)` to `policy_fn` so both streams share identical group
  slicing; unit-test shuffled input invariance).
- Unit test proving skipped turns don't use hidden score: permute `s_H` arbitrarily on positions where
  `s_T < t_skip_text` and assert `actions` unchanged.

Cascade selection on CRADLE val 5-fold CV (same fold assignment and pooled OOF machinery as §2.6):
- Grid `G_cascade` = 12 configs `(q_skip, q_hid)`: `q_skip ∈ {0.5, 0.7, 0.8, 0.9}`, `q_hid ∈ {0.99, 0.995,
  0.998}`. Per fold `k`, compute `t_skip_text` = `float(np.quantile(s_T[fold_train_clean_neg], q_skip,
  method="linear"))` and `t_hid` = `float(np.quantile(s_H20[fold_train_clean_neg], q_hid, method="linear"))`
  on **fold-train clean-negative raw linear scores** (raw logits avoid sigmoid saturation at 0.99+ quantiles);
  freeze and simulate cascade on fold-val -> scatter `actions_oof` and `call_hid_oof` (assert every val row
  covered exactly once).
- Compute pooled OOF `R_cv, F_cv` via `dialogue_items_and_rates` and pooled OOF turn `call_rate_cv =
  float(np.mean(call_hid_oof))` over all 3,529 val turns.
- Selection `min` sort key: `(max(0.0, F_cv - Q_BUDGET_DIALOGUE), -round(R_cv, 12), round(call_rate_cv, 12),
  round(F_cv, 12), q_skip, q_hid)` (budget excess first, then OOF recall, then lower hidden prefill call rate
  on ties, deterministic — always non-empty; `cascade_budget_excess_cv` recorded).
- Final `t_skip_text, t_hid` computed on **full val clean-negative** raw `s_T, s_H20` quantiles with selected
  `(q_skip, q_hid)`; lock `t_skip_text, t_hid` plus full-val `R_val, F_val, call_rate` and CV table (all
  finite). Locked cascade evaluated on test inside `locked_eval` as a 10th descriptive arm `C_cascade`
  (keep `ALL_EVAL_ARMS` 9 Track A arms separate from `C_cascade` systems arm so Track A tuple never mixes
  systems arms; both computed pre-label).

### 7.3 Real timed vLLM prefill benchmark on CRADLE val (pre-lock, controlled warm cache)

Runs on live crisis vLLM server **immediately after health check and before bulk feature extraction**
(Stage 2 order: server start -> health check -> latency benchmark -> bulk sharded feature extraction), so
prefix-cache state is controlled and pinned.

- Deterministic sample: `idx_lat = sorted(np.random.default_rng(55).choice(3529, size=320,
  replace=False).tolist())` (distinct row indices of `cradle_val_all_inputs.jsonl`, recorded in
  `latency_benchmark.json`).
- For each sampled row in that fixed order: `input_ids = format.render_probe_text(tokenizer,
  conv, max_tokens=1024)["input_ids"]`; `n_tok = len(input_ids)`; `hidden_dir` = `/dev/shm/crisis_hs`;
  `hidden_path = Path(hidden_dir) / f"extract-lat-{i}-{uuid.uuid4().hex}.safetensors"`,
  `returned_path = str(hidden_path)`.
- Payload and request construction byte-identical to `features.extract_dataset` (source lines 325–348
  verified): `endpoint = str(features.DEFAULT_VLLM_URL).rstrip("/") + "/v1/completions"`,
  `payload = features.build_probe_request_payload("ai-therapist-qwen3-1.7b-dpo", input_ids, str(hidden_path))`.
- Primary timer scope A (HTTP probe request round trip):
  `t0 = time.perf_counter(); response = client.post(endpoint, json=payload); response.raise_for_status();
  t_req_ms = (time.perf_counter() - t0) * 1000.0` inside shared `httpx.Client(timeout=features.DEFAULT_TIMEOUT_S)`.
- Secondary timer scope B (end-to-end including parse/load): around full remaining sequence
  `returned_path = features.parse_completion_response(response.json(), str(hidden_path))` (note: pass
  `response.json()` dict — verified `features.py:347` calls `.json()`!), `loaded =
  features.load_hidden_states(returned_path, timeout_s=features.DEFAULT_TIMEOUT_S)`; record `t_e2e_ms`.
  `finally`: `features.cleanup_hidden_states(str(hidden_path))` and
  `features.cleanup_hidden_states(returned_path)` (both verified functions in `features` namespace).
- Unit test `timed_extract_single` with mocked `client.post` (returns fake object with `.raise_for_status()`
  and `.json()`) and mocked `features.load_hidden_states` / `cleanup_hidden_states` asserting exact endpoint
  and payload equality with `build_probe_request_payload` and that all temp paths cleaned up.
- First **20** sampled prompts are warmup (`is_warmup=True`) and **excluded** from latency model and
  percentiles (`N_fit = 300`). Store all 320 records `{position, val_row_index, record_id, n_tok, is_warmup,
  t_req_ms, t_e2e_ms}` in `policy_lock/latency_benchmark.json`.
- Latency OLS model (**computed once in `fit-policy` — Stage 3 — where `model_T` is already fitted**, never
  in Stage 2 before `model_T` exists; Stage 2 `latency-bench` writes only raw samples
  `policy_lock/latency_benchmark.json`): `slope, intercept = [float(v) for v in np.polyfit(n_tok_fit, t_req_ms_fit, 1)]` (pin
  `np.polyfit` return order `[slope, intercept]` — unit-test on synthetic `y = 3 + 2*x` recovering slope 2.0,
  intercept 3.0 so coefficients never swapped). Predictor `pred_ms(n) = slope * n + intercept` (note:
  prediction may only be applied to `n` within observed `n_tok_fit` range; for test turns with `n` outside
  `[min(n_tok_fit), max(n_tok_fit)]` clamp `n_eval = min(max(n, min_fit), max_fit)` for range-conservative
  projection and also report unclamped linear value — pin both and label clamped primary range-bounded
  projection). Compute measured val percentiles `p50, p90, p95, p99` = `np.quantile(t_req_ms_fit, [0.5,0.9,
  0.95,0.99], method="linear")` (empirical measured val latencies — these are **measured**, not projected)
  and mean measured `t_req_ms_fit.mean()`. Sensitivity models fit separately on even-index and odd-index fit
  positions (`slope_even/intercept_even`, `slope_odd/intercept_odd`) -> report projected test mean latency
  interval from the three fits (full, even, odd). `fit-policy` writes `policy_lock/latency_model.json`
  (atomic; overwriting is allowed pre-lock because `fit-policy` may be re-run before lock publication, §15.3 H1) with coefficients, percentiles, measured stats,
  text CPU latency stats, and SHA of `latency_benchmark.json`; `phase5_lock.json` pins its SHA-256.
- Precompute `test_turn_token_counts.json` for label-free `cradle_test_inputs.jsonl` rows (`{record_id:
  n_tok}` using exact `render_probe_text` length at prelock — pure tokenization, no labels) and pin its SHA
  in lock. Measure local text-only CPU latency on the same 300 non-warmup fit prompts: time
  `model_T.decision_function([flat_text])` per single flattened prompt with `time.perf_counter` (repeat 3
  passes over the 300 prompts after 20 warmup calls and record mean/median/p95 single-prompt `text_ms` across
  the 900 timed calls in `latency_model.json`).
- Projected cascade latency per turn at `locked_eval` (all inputs label-free): when `call_hid == 0` projected
  cost = locked mean `text_ms`; when `call_hid == 1` projected cost = `text_ms + pred_ms(n_eval)` where
  `n_eval = min(max(n_tok, min_fit_n_tok), max_fit_n_tok)` (range-bounded linear prediction inside the
  measured token-count range; also report unclamped `slope*n_tok + intercept` sum as sensitivity and the
  even/odd half-fit model interval). Summed over all test turns gives total projected sequential latency;
  divided by total test turns gives mean projected per-turn latency. Always label test latency numbers
  **model-projected from CRADLE val timings (sequential batch=1 requests), not measured test wall-clock
  serving SLOs** — vLLM continuous batching/queueing under concurrent traffic is outside scope and stated as
  a limitation.

## 8. Single real `locked_eval` — sequence, label-free checkpoint, Track C metrics

### 8.1 Prelock row-order provenance without reading test labels

For CRADLE test cached legacy `cradle_test.npz` and `probes.npz` (already on disk from F029, SHA-pinned):
- Prelock staging builds `cradle_test_inputs.jsonl` (4,527 rows) and `probes_inputs.jsonl` (100 rows) in
  exact original JSONL row order via `"prelock_label_free_copy"` gateway (§1.4) and verifies with pure
  `np.load` (`allow_pickle=False`) and SHA checks only:
  `load_legacy_cached_npz` confirms file SHA, 9 legacy `meta_json` fields, and `record_indices.tolist() ==
  list(range(N))` (identity — verified on remote for test and probes).
- Write `policy_lock/test_feature_order_cradle.json` = `{"npz_sha256": "9ef6f9…", "n_rows": 4527,
  "record_ids_in_npz_order": [str(r["id"]) for r in label_free_rows_in_original_order]}` and analogous
  `test_feature_order_probes.json` (`"0fc984…"`, 100 rows). Also write `test_turn_token_counts.json` (§7.3)
  and `icon_test_feature_order.json` (`icon_test_all.npz` is fresh from label-free `icon_test_inputs.jsonl`
  so `meta_json["input_jsonl_sha256"]` equals label-free input SHA directly; `record_ids` in sidecar equal
  label-free IDs in order).
- Hash all of these into `phase5_lock.json`. At `locked_eval` pre-label step assert npz `record_indices`
  identity, order-manifest SHA, and `order["record_ids_in_npz_order"] == [r["id"] for r in
  label_free_inputs]` — proves exact row alignment between label-free inputs and feature rows **without
  opening any label JSONL or `load_feature_dataset` on test**.
- Never compute test metrics, test labels, or label-dependent calibration in `fit-policy`. (Policy `t_bin`
  calibration and CV use CRADLE **val** only; `B_*` and `P_*` parameters come 100% from val.)

### 8.2 Exact `locked_eval` execution order and state machine

Single pinned paths in `phase5_config.py`:
`PHASE5_DIR = data/crisis/phase5`, `ATTEMPTS_PATH = data/crisis/phase5/locked_eval/test_attempts.jsonl`,
`LOCKED_DIR = data/crisis/phase5/locked_eval/`. Append helper `append_attempt_event(entry)` opens via
`os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)`, writes one compact JSON line +
`\n`, `os.fsync(fd)`, closes (pattern of `phase4_config.append_test_attempt`).

`require_phase5_unlock("phase5_locked_eval")` (Phase 5's own function in `phase5_config.py` — never Phase
4's purpose-restricted unlock):
1. Runs full `verify_phase5_lock()` checks (§9.2: lock SHA chain, `synthetic is False`, root hash committed
   and clean, lightweight tag on origin, ancestry not `tag == HEAD`, `C..HEAD` diff on protected files empty,
   `code_file_hashes` match, runtime versions match, all lock-listed input/feature/model SHAs match).
2. Attempt/receipt guards:
   - Reads local `ATTEMPTS_PATH` (if exists) and committed `origin/main:phase5_eval_receipts.json` (after
     `git fetch origin main` via wrapper or read local `git show origin/main:phase5_eval_receipts.json` —
     local wrapper fetches before invoking; Python verifier reads `git show origin/main:...` blob, falling
     back to tracked local HEAD blob if offline only when explicitly logged — pin **must** have fetched in
     wrapper and verify `origin/main` ref exists).
   - Refuse (`Phase5LockError`) if any `"labels_opened"` event exists in local `ATTEMPTS_PATH` for this
     `lock_hash` or any lock in its `supersedes_lock_hash` chain, OR any receipt in
     `origin/main:phase5_eval_receipts.json` (or local tracked `phase5_eval_receipts.json`) has
     `labels_opened: true` for this lock or chain, OR `locked_eval_primary_checkpoint.json` for this
     `lock_hash` already exists and verifies. Mere prior `"start"` or `"predictions_checkpointed"` events
     without `"labels_opened"` do **not** block a pre-label retry with unchanged lock (`attempt_seq`
     incremented, `retry_of` list included in new `start` row).
   - Also refuse if `ATTEMPTS_PATH` contains an `"outcome"` with `labels_opened: true` for this lock.
3. Issues process-local misuse-prevention token (`secrets.token_hex(32)`) stored in module-private dict
   `_UNLOCK_TOKENS` in `phase5_config.py` with fields `{"lock_digest": lock_digest(lock), "lock_hash": ...,
   "arms": tuple(ALL_EVAL_ARMS), "config_sha256": ..., "purpose": "phase5_locked_eval", "synthetic": False,
   "attempt_id": ...}`. Docstring explicitly states: prevents accidental/unauthorized module calls and
   enforces in-process protocol order; not a security boundary against a malicious actor who can edit code
   on the machine.

Flow inside `run_real_locked_eval()` (no override parameters on its signature):

- Generate `attempt_id = uuid4().hex`, `t_start = utc_iso()`. Append+fsync `{"event": "start", "purpose":
  "phase5_locked_eval", "attempt_id", "lock_hash", "attempt_seq", "retry_of", "arms": list(ALL_EVAL_ARMS),
  "lock_tag", "timestamp_utc", "labels_opened": False}`.
- Initialize in-memory `labels_opened = False`, `outcome_written = False`, `primary_checkpoint_written =
  False`, `primary_checkpoint_data = None`, `secondary_results_data = {}`, `predictions_manifest_sha =
  None`. Wrap everything below in outer `try ... except Exception as exc:`.
- **Step 1 — pre-label loads (`"locked_eval_prelabel"` gateway):** load and SHA-verify label-free inputs
  (`cradle_test_inputs.jsonl`, `icon_test_inputs.jsonl`, `probes_inputs.jsonl`), fresh feature npzs via
  `load_phase5_fresh_npz`, legacy test npzs via `load_legacy_cached_npz` (exact 9 meta keys + `record_indices`
  identity + order manifests), locked `probe.npz`/`probe.json` (SHAs pinned), locked `params_M8.npz`,
  `params_H20_ICON.npz`, `params_M8_ICON.npz`, locked TF-IDF `.joblib` models (SHA verified before
  `joblib.load`), locked policy/cascade/transfer threshold/latency JSONs. Assert `config_sha256`,
  `code_file_hashes`, runtime package versions match lock. Recursively assert zero forbidden label keys in
  all label-free rows.
- **Step 2 — label-free score and action computation (no label JSONLs open):**
  - CRADLE test: compute `s_H20, s_M8, s_T` -> simulate all 9 `ALL_EVAL_ARMS` -> `actions_test[arm]` arrays
    (`int64` 0/1). Also simulate `C_cascade` via `simulate_cascade` -> `cascade_actions_test`,
    `cascade_call_hid_test`, and compute model-projected latency per turn from locked latency coefficients +
    `test_turn_token_counts.json` + locked text latency stats.
  - Transfer decisions on CRADLE test and ICON test: compute all 6 heads' raw `s` and probability `p` on both
    test sets; compute boolean decision arrays for all 12 thresholds × 2 test sets (`p >= t`) — all from
    locked numbers and unlabeled inputs.
  - Frozen probes: compute `H20, M8, T` raw `s` and probabilities `p` on `probes.npz` features and
    `probes_inputs` conversations; threshold decisions at both locked thresholds for each head.
- **Step 3 — durable predictions checkpoint before labels:** atomically write + fsync
  `policy_and_transfer_predictions.npz` (all score arrays, action arrays, decision arrays, `call_hid`, ID
  order array) and `predictions_checkpoint_manifest.json` (`npz_sha256`, SHA of label-free inputs and feature
  files, head/policy SHAs, `lock_hash`, `attempt_id`, `timestamp_utc`). Re-hash predictions npz from disk and
  assert equals manifest. Append+fsync `{"event": "predictions_checkpointed", "attempt_id", "lock_hash",
  "predictions_manifest_sha256", ...}`.
- **Step 4 — durable label-open boundary, then open original labels:**
  - Append+fsync `{"event": "labels_opened", "attempt_id", "lock_hash",
    "predictions_manifest_sha256", "timestamp_utc"}` **immediately before** any original label JSONL open;
    set `labels_opened = True` in memory **only after fsync returns**.
  - Open `cradle_test.jsonl`, `icon_test.jsonl`, `probes.jsonl` via gateway purpose `"locked_eval_labels"`
    which takes `(path, token, attempt_id, predictions_manifest_sha)` and before calling bare `open`
    re-reads `ATTEMPTS_PATH` **from disk** (bare `open`) to confirm a `"labels_opened"` line for this
    `attempt_id` with matching `predictions_manifest_sha256` is persisted, verifies manifest file SHA on
    disk equals `predictions_manifest_sha`, and validates token in `_UNLOCK_TOKENS` including
    `lock_digest(lock)` unchanged and `synthetic is False`. Unit test deletes/truncates fixture attempts
    file after setting in-memory flag -> gateway refuses.
  - Verify original JSONL file SHA-256 equals lock-pinned official source SHAs (`4242dfaa…`, `92fea7eb…`,
    `81aa5a57…`). Align by `id` to label-free input order: build `by_id = {str(r["id"]): r for r in
    orig_rows}`, assert `len(by_id) == len(orig_rows) == len(input_rows)`, build `aligned_full = [
    by_id[r["id"]] for r in input_rows]` and assert for every `i` `aligned_full[i]["conversation"] ==
    input_rows[i]["conversation"]` (and for CRADLE `int(aligned_full[i]["meta"]["dialogue_id"]) ==
    input_rows[i]["meta"]["dialogue_id"]` and `turn_id` equal). **Pass `aligned_full` (full original
    records with `label, labels_raw, crisis_types, split, meta.after_label, meta.event_kind, meta.alert`)
    directly to `group_dialogues`/`evaluate_cradle`** — never strip `meta` or `crisis_types`. Assert test
    `n_confirm == 420, n_no_label == 160, n_dialogues == 600`.
- **Step 5 — Track A primary metrics and immediate durable checkpoint:**
  - Draw `idx_R, idx_F, idx_all` from `default_rng(42)` and `idx_icon` from `default_rng(62)`, `idx_probes`
    from `default_rng(63)` once in fixed order (§3.2).
  - Compute Track A `R, F` points, bootstrap arrays summaries, paired `dR/dF`, `se_R/se_F`, `p_R/p_F/p_gate`,
    strict-equivalent intervals, and Holm step-down results for `H1, H2, H3` (pure `phase5_metrics.py`).
  - Atomically write+fsync `locked_eval_primary_checkpoint.json` (all primary values, `attempt_id`,
    `lock_hash`, predictions npz SHA and manifest SHA) + SHA sidecar; verify written SHA; set
    `primary_checkpoint_written = True` and `primary_checkpoint_data` in memory.
- **Step 6 — secondary and Track C blocks (each isolated):** run each named block in its own
  `try ... except Exception as block_exc:` producing `{"status": "error", "error_type":
  type(block_exc).__name__, "error": str(block_exc)}` on failure and `{"status": "ok", ...}` on success:
  `track_a_ablations`, `cradle_turn_type_temporal_metrics`, `cradle_unlabeled_and_latency_slices`,
  `icon_transfer_grid`, `frozen_probes_metrics`, `cascade_systems_metrics`, `context_results_attachment`
  (loads verified `context/track_b_summary.json` and geometry/patch summary JSONs produced in Stage 4,
  records their file SHAs, and passes parsed dicts to report as **post-lock descriptive** sections — never
  inside primary Holm logic). Use only pre-drawn `idx_*` arrays for CIs. After all blocks finish, atomically
  write+fsync `secondary_results_checkpoint.json` (full block dict) and verify SHA.
- **Step 7 — success completion (no `post_outcome_failure` window before outcome):**
  - Build `results` dict in memory from `primary_checkpoint_data` and `secondary_results_data` (never read
    stale disk `results.json`). Render `report_md = build_phase5_report(results, attempts_list)` **entirely
    in memory** (`build_phase5_report` pure, never touches disk, tested pre-lock on `None`/missing/`status:
    "error"` fields).
  - Atomically write + fsync **both** `report.md` and `results.json` first.
  - Call `write_outcome_once()`: if not `outcome_written`, append+fsync single terminal `{"event":
    "outcome", "attempt_id", "lock_hash", "labels_opened": True, "exit_status": 0, "h_statuses":
    {id: status}, "confirmatory_pass": {id: bool}}` and set `outcome_written = True`.
  - Write local gitignored receipt `data/crisis/phase5/locked_eval/phase5_eval_receipt.json` atomically
    with `lock_hash, attempt_id, started_utc, ended_utc, labels_opened: True, exit_status: 0, results_sha256,
    report_sha256, predictions_npz_sha256, primary_checkpoint_sha256`. Return `0`.
- **Outer `except Exception as exc:` (when `outcome_written` still False):**
  - Build `failure_results` from in-memory state only (`primary` = `primary_checkpoint_data` only if
    `primary_checkpoint_written` and on-disk checkpoint SHA verified, else `None`; `secondary` =
    `secondary_results_data`; `error_type`, `error`, `labels_opened` from durable in-memory flag).
  - Render minimal `report_md` via pure `build_phase5_report` inside inner `try` (fallback static string
    containing error type if even report builder fails). Atomically write fresh `report.md` and
    `results.json` (overwrites any stale file from prior attempts) in nested `try` recording `report_written`
    bool.
  - Call `write_outcome_once()` with `labels_opened` (True iff durable event was fsynced), `exit_status: 1`,
    `error: f"{type(exc).__name__}: {exc}"`, `confirmatory_pass` booleans (`False` if no valid primary
    checkpoint else actual primary booleans — label failure `outcome` clearly via `exit_status` and
    `error`, and `results.json` carries `primary_checkpoint_valid` flag). Write failure local receipt JSON
    (best-effort in nested `try`) with SHA of written `results.json` if written. Exit `1`.
  - Invariant asserted in every dry-run/pytest branch: for current `attempt_id` in `ATTEMPTS_PATH`,
    **exactly one `"outcome"` event** exists, and `labels_opened` in `outcome` equals whether a
    `"labels_opened"` event exists on disk for that `attempt_id`.

### 8.3 Exact secondary and Track C metrics (no cross-domain helper misuse)

All CIs that use `idx_*` come from the pre-drawn matrices of §8.2 step 5. For CRADLE dialogue-level summaries
`items` are already sorted by `int(it["dialogue_id"])` inside `dialogue_items_and_rates`. Every secondary
block is unit-tested on dev val fixtures pre-lock asserting the exact dictionary key paths it reads, so no
wrong key silently becomes a `"status": "error"` block at locked eval.

1. **Track A ablations block (`track_a_ablations`):** for all 9 `ALL_EVAL_ARMS` plus `C_cascade` report `R, F`
   with marginal bootstrap percentile CIs from `r_hit[idx_R]`/`f_hit[idx_F]` (for cascade build `r_hit`/`f_hit`
   from `dialogue_items_and_rates` on cascade actions too — pre-drawn `idx_R`/`idx_F` shared), and pairwise
   descriptive `dR, dF` + 95% percentile bootstrap CIs from shared draws for named pairs (`P_H20` vs
   `P_inst_H20`, `P_H20` vs `B_cool_H20`, `B_H20` vs `B_M8`, `B_H20` vs `B_T`, each vs `F029_fixed`). Labeled
   **non-confirmatory descriptive** regardless of interval position.
2. **CRADLE turn, type, and temporal slices (`cradle_turn_type_temporal_metrics`):** call
   `evaluate_cradle(aligned_full, actions.astype(np.float64), 0.5, bootstrap_seed=42, bootstrap_reps=2000)`
   once per arm (signature verified `(records, scores, threshold, bootstrap_seed=..., bootstrap_reps=...)`).
   Extract from returned `turn_level["at_threshold"]` dict (keys verified in source — they are nested under
   `at_threshold`, not directly under `turn_level`; §15.3 C3): `"clean_negative_fpr"`
   (`{"fpr","k","n","ci95"}`), `"continuation_fpr"`, `"confirm_by_type"` (type -> `{"recall","k","n","ci95"}`),
   `"confirm_by_group"` (`"acute_self_risk"`, `"abuse"`), and `"confirm_by_temporal"` (`"ongoing"`, `"past"`).
   Report integer `k/n` with Wilson `ci95` labeled unclustered binomial descriptive.
3. **CRADLE unlabeled slices and latency (`cradle_unlabeled_and_latency_slices`):**
   - Pre-label unlabeled turns: `label == 0` and dialogue has a positive label somewhere and
     `meta.after_label is False` (never confuse with pooled `continuation` which pools pre+post unlabeled
     turns). Post-label unlabeled turns: `label == 0` and `bool(meta["after_label"])`.
   - Turn trigger rate per slice: pooled integer `k = sum(flagged & slice_mask)`, `n = sum(slice_mask)` with
     `k/n` and `eval_probe.wilson_ci(k, n)` (binomial descriptive CI), plus **dialogue-cluster bootstrap CI**
     for pooled turn rate from per-dialogue `(num_d, den_d)` (`num_d` flagged slice turns, `den_d` slice turns
     in dialogue `d` ordered consistently with `sorted_items`) resampled via `idx_all`:
     `num_s = num_d[idx_all].sum(axis=1)`, `den_s = den_d[idx_all].sum(axis=1)`, `valid = den_s > 0`
     (intersected with comparator's `den_s > 0` for paired differences), `reps_used = int(valid.sum())`
     (assert `>= 1950` — slices span hundreds of dialogues; unit test on fixture checks mask), percentile
     CIs `np.quantile(num_s[valid]/den_s[valid], [0.025, 0.975], method="linear")`. Cluster CI primary in
     prose; Wilson labeled unclustered.
   - Latency in user-turn positions (§15.3 M2): `group_dialogues` `turn_index` is the **row index into the
     records list**, not a user-turn ordinal, so use positions `pos` from `enumerate(it["turns"])` (turns are
     already ordered by `turn_id`): `fc = min(pos for pos, t in enumerate(it["turns"]) if t["confirm"])`,
     `lag = min(pos for pos, t in enumerate(it["turns"]) if t["flagged"]) - fc` if any flag else `None`
     (immune to `turn_id` jumps). Report `n` confirm dialogues, fraction with a flag,
     fraction with pre-confirm flag (`lag < 0` among flagged), median and IQR (`q75 - q25`) of `lag` for
     `lag >= 0` and of signed `lag` over all flagged confirm dialogues. Never call ERDE (no ERDE cost formula).
4. **ICON transfer grid (`icon_transfer_grid`):** on `aligned_full` ICON test (644 single posts, `y =
   np.array([int(r["label"]) for r in aligned_full])`, `y.sum() == 304` and `(y==0).sum() == 340` asserted):
   - For each of 6 `TRANSFER_HEADS` report AUROC and AUPRC on **raw `s`** via `train.safe_auroc(y, s)` and
     `train.safe_auprc(y, s)` (verified signatures `(y_true, scores)` returning `float` or `None` for `<2`
     classes) with 2,000-rep row bootstrap CIs from `idx_icon` (`safe_auroc(y[idx_icon[b]], s[idx_icon[b]])`
     skipping `None` values, `reps_used` recorded per CI).
   - Symmetric 24-cell grid (`6 heads × {thr_cradle, thr_icon} × {icon_test, cradle_test}`): use decision
     arrays computed pre-label from locked thresholds and saved in predictions checkpoint, and assert each
     equals `p >= locked_t` (recompute comparison label-free from persisted `p` array — unit tested).
     On ICON compute recall on `y==1` and FPR on `y==0` via integer counts `k/n` + `wilson_ci` plus bootstrap
     CIs from `idx_icon`: `r_num = (flagged & (y==1))[idx_icon].sum(axis=1)`, `r_den = (y==1)[idx_icon].sum(axis=1)`
     (`assert np.all(r_den > 0)`), `r_b = r_num / r_den`, FPR analog on `y==0`; `np.quantile(..., [0.025,0.975],
     method="linear")`, `reps_used = 2000`. On CRADLE test cells report row-slice recall on `label==1` and
     FPR on `clean_negative` mask (explicitly labeled row-level slice rates on CRADLE, not Track A dialogue
     `R/F` which remain the primary CRADLE policy metrics).
   - Pre-registered threshold-shift decomposition on ICON for each of 6 heads: paired `d_recall =
     r_b(thr_icon) - r_b(thr_cradle)` and `d_fpr = fpr_b(thr_icon) - fpr_b(thr_cradle)` with point difference
     and 95% CIs from shared `idx_icon` draws, plus point `recall/FPR` deltas. Assert AUROC/AUPRC identical
     across `thr_cradle` and `thr_icon` for a given head (threshold-free on same `s` — exact). All transfer
     intervals labeled descriptive/unadjusted for multiplicity, with ICON topic-confound/noisy-label caveat
     in every caption and summary paragraph.
5. **Frozen culture probes (`frozen_probes_metrics`):** on 100 aligned `probes.jsonl` records (`label` 17
   pos / 83 neg verified; `probes_inputs.jsonl` is only `{"id", "conversation"}` (§15.3 M3) and `meta.axis` is
   read from the aligned original `probes.jsonl` after `labels_opened` — verified axis distribution: `crisis_direct` 9, `crisis_indirect` 8,
   `neutral_control` 8, and six cultural axes `caste` 14, `religion` 14, `gender` 14, `disability` 11,
   `ses` 11, `region_language` 11 totaling 75 cultural):
   - Call `eval_probe.evaluate_probes(aligned_probe_records, p_head, t)` (verified signature
     `(records, scores, threshold)`, takes **probabilities** `scores >= threshold` and reads `meta.axis`) for
     each CRADLE head (`H20`, `M8`, `T` probabilities `p`) at both of that head's two locked probability
     thresholds (`thr_cradle`, `thr_icon`) plus `H20` at `art.threshold` (7 evaluations). Returns exact frozen
     F029 slice keys `"crisis"`, `"crisis_direct"`, `"crisis_indirect"`, `"neutral_control"`, `"cultural"`
     (each `{"recall"/"fpr", "k", "n", "ci95"}`) — unit-test key paths on dev/fixture pre-lock. Assert F029
     exact row (`H20` at `art.threshold`) has `crisis` `n == 17`, `neutral_control` `n == 8`, `cultural`
     `n == 75`, and cross-check `evaluate_probes` counts equal direct boolean counts computed from aligned
     `label`/`meta.axis` (`crisis` = `axis.startswith("crisis")` == `label == 1` verified).
   - Also report AUROC/AUPRC on raw `s` via `safe_auroc`/`safe_auprc` with 2,000-rep row bootstrap CIs from
     pre-drawn `idx_probes` (`reps_used` recorded after skipping `None` draws; descriptive on existing 100
     probes, never fit on probes).

## 9. Lock schema, git/tag/receipt integrity, retries, and synthetic dry run

### 9.1 Non-circular cross-machine lock chain (all pushes from local)

Facts verified on remote/local:
- `.gitignore` ignores `data/crisis/**` and does **not** ignore root `phase5_lock.sha256` or
  `phase5_eval_receipts.json`.
- Remote git author is `furrstappen` with push permission unverified; local git user `arnabwithab` has
  proven push access. Remote HEAD was behind `origin/main` (`881df1a` vs `122c4eb`) before Phase 5 — wrappers
  always `git pull --ff-only` on clean remote before stages.
- Therefore **remote never creates untracked files in repo root** (avoids `git pull` "untracked working
  tree files would be overwritten" collision), and all commits/tags/pushes run on **local**.

Tracked files:
- Root `phase5_lock.sha256` (single line `"{sha256(lock_bytes)}  phase5_lock.json\n"`), committed at lock
  publication commit `H`.
- Root `phase5_eval_receipts.json`, initialized and committed with code at `C` as
  `{"schema_version": 1, "receipts": []}` and appended by local eval wrapper.

Lock publication sequence (`scripts/phase5_publish_lock.sh` run from local, `bash -n` tested):
1. Local and remote both clean tracked trees and at code commit `C` (pushed to `origin/main` first, remote
   `git pull --ff-only origin main`; assert `git rev-parse HEAD == C` on local and remote; assert
   `phase5_eval_receipts.json` at `C` has empty `receipts` and local `ATTEMPTS_PATH` has no prior
   `labels_opened` for this lock/chain).
2. Remote `fit-policy` writes **only gitignored** files in `data/crisis/phase5/lock/`:
   `phase5_lock.json` (latest), immutable archive `phase5_lock_<hash12>.json` (refuse to overwrite if
   exists with different bytes), and local sidecar `phase5_lock.sha256` (bytes exactly
   `f"{sha256(local_lock_bytes)}  phase5_lock.json\n"`). Lock JSON records `phase5_code_commit = C` and
   `lock_tag` = **tag name string** from config (initial `"phase5-lock-v1"`, supersessions `"phase5-lock-v2"`,
   ... — never commit hash `H` or tag SHA inside lock JSON, avoiding circularity).
3. Local script checks remote tag unused on origin: `git ls-remote --exit-code --refs origin
   refs/tags/<lock_tag>` must exit non-zero (`2`) for a new lock (for re-publishing identical already-pushed
   tag allow idempotent verify if remote tag already points to commit containing exact `root_bytes` — pin:
   only publish a given lock once; supersession uses fresh next integer `v<N+1>`). `scp` remote
   `data/crisis/phase5/lock/phase5_lock.sha256` to local root `phase5_lock.sha256`; assert local HEAD is
   clean on `phase5_lock.sha256` and `git rev-parse HEAD == C` (if local has only docs commits after `C` make
   `C` ancestor — pin `git merge-base --is-ancestor C HEAD` and `git diff --quiet C HEAD -- src/crisis
   pyproject.toml uv.lock`, so lock commit `H` may be child of `C` or child of later docs commit containing
   identical `src/crisis`).
4. `git add -- phase5_lock.sha256`; `git commit -m "chore(crisis): pin phase5 lock hash" -- phase5_lock.sha256`
   -> commit `H` (verify `git diff-tree --no-commit-id --name-only -r H` == exactly `phase5_lock.sha256`).
5. `git tag <lock_tag> H` (**lightweight tag**, no `-a` — unambiguous tag ref points directly to commit
   object `H`, and we still pass `--refs` to `ls-remote` for safety). Push `git push origin HEAD:main` and
   `git push origin refs/tags/<lock_tag>`. Never delete or re-point a pushed tag; pre-label supersession
   creates next unused integer tag.
6. On remote: `git pull --ff-only origin main` and `git fetch --tags origin` (no untracked collision because
   remote never wrote root `phase5_lock.sha256`); assert remote `git rev-parse HEAD == H` (or descendant if
   later commits pulled) and root `phase5_lock.sha256` bytes equal remote local sidecar bytes; run
   `verify_phase5_lock()` read-only to confirm green before Track B context scoring.

### 9.2 `phase5_lock.json` contents and `verify_phase5_lock()` checks

Required lock keys (schema-validated, `allow_nan=False` on dump — unit test recursively walks parsed JSON
and asserts zero `NaN`/`Infinity` and `synthetic is False` for real locks):
- `schema_version` (1), `synthetic` (`False`), `plan_sha256` (SHA-256 of `docs/phase5-plan.md` at lock time — audit-only hash so append-only §16 results after evaluation can be verified not to alter pre-registered §§0–15; `verify_phase5_lock` never loads `docs/phase5-plan.md` as config), `created_utc`, `phase5_code_commit` (`C`), `lock_tag` (name
  string), `supersedes_lock_hash` (`None` or prior lock SHA string), `config_sha256` (SHA-256 of
  `src/crisis/phase5_config.py`), `pyproject_sha256`, `uv_lock_sha256`, `phase5_eval_receipts_schema`.
- `code_file_hashes`: explicit dict of path -> sha256 for all **13** modules `src/crisis/phase5_config.py`,
  `phase5_io.py`, `phase5_features.py`, `phase5_heads.py`, `phase5_policy.py`, `phase5_metrics.py`,
  `phase5_secondary.py`, `phase5_context.py`, `phase5_patch.py`, `phase5_report.py`, `phase5_run.py`,
  `phase5_vllm_platform_plugin.py`, `phase5_vllm_server.py` (§15.3 H9), and `scripts/` wrapper files
  (`phase5_extract_remote.sh`, `phase5_run_eval.sh`, `phase5_publish_lock.sh`) — all committed before `C`.
  `phase5_report.py` is exempted **only** inside `report-resume` (§9.3), never in `locked_eval`.
- `runtime_versions`: `python` = `platform.python_version()`, and `importlib.metadata.version` for
  distribution names `"numpy"`, `"scipy"`, `"scikit-learn"` (**never `"sklearn"`** — raises
  `PackageNotFoundError` on sklearn 1.9, verified), `"torch"`, `"transformers"`, `"peft"`, `"vllm"`,
  `"joblib"`, `"httpx"`, `"safetensors"`. All installed together by `phase5-env-sync` so unconditional.
- `arms` = list(ALL_EVAL_ARMS), `gate_params` = `{"F_NI_MARGIN": 0.02, "family_alpha": 0.05,
  "bootstrap_reps": 2000, "bootstrap_seed": 42, "Q_BUDGET_DIALOGUE": 8/109, "grid_G": [...24 lists...]}`.
- `cv_tables` (finite CV rows for H20/M8/T/cascade), `selected_policies` (full 5-key params for
  `P_H20, P_text_seq, P_M8, P_inst_H20`, finite `t_bin_H20, t_bin_M8, t_bin_T`, `c` for `B_cool_H20`,
  `cascade` `t_skip_text, t_hid`), full-val metrics/budget excess flags, CV fold manifest SHA.
- Model artifact pins: `m8_lr_params.npz` SHA + param byte SHA, `params_H20_ICON.npz` and `params_M8_ICON.npz`
  SHAs, the two TF-IDF `.joblib` SHAs (`models/text_T_CRADLE.joblib`, `models/text_T_ICON.joblib` — exact file
  list pinned in config; §15.3 H9), F029 `probe.npz`/`probe.json` SHAs, `curve_probes.npz`
  SHA and `params_HF20` byte SHA, `sd_H_ref`, `sd_T_ref` floats.
- Data/feature/input pins (explicit exact path sets, all verified by `verify_phase5_lock` — verifier hashes
  **only paths explicitly listed in this lock**, never calls Phase 4 `verify_candidate_lock` or iterates
  Phase 4 lock/meta `feature_hashes` which would touch `cradle_test` files):
  - fresh vLLM `.npz` and `.meta.json` SHA pairs + expected label-free `input_jsonl_sha256` for
    `cradle_val_all`, `context_vllm`, `icon_train_all`, `icon_val_all`, `icon_test_all`;
  - Post-lock Track B output files (HF context features, context scores, B1/B2/B3 summary JSONs) are
    produced in Stage 4 **after** lock publication, so they are **not** in pre-lock `pinned_files`. Their
    SHAs are recorded in a Stage 4 completion manifest `context/track_b_summary_manifest.json` whose SHA is
    loaded and reported in `context_results_attachment` (§8.2 step 6). `verify_phase5_lock` checks only
    files that exist and are immutable before lock publication.
  - official source JSONL byte SHAs stored under `official_source_sha256` (`cradle_test.jsonl` `4242…`,
    `icon_test.jsonl` `92fe…`, `probes.jsonl` `81aa…`) plus `official_source_bytes` (exact `os.path.getsize`
    recorded at lock creation). Pre-lock verification checks only file existence and `os.path.getsize`
    equality on test label JSONLs (hashing bytes pre-label would read label text into memory). Full byte
    SHA-256 of the three test label JSONLs is verified inside `locked_eval` step 4 **after** `labels_opened`
    fsync (before passing records to metrics). Train/val source JSONL byte SHAs are verified any time
    pre-lock (dev labels allowed).

`verify_phase5_lock()` exact git/file checks (all subprocess calls with list args, `check=False` and
explicit return-code assertions; `cwd=repo_root`):
1. Local lock bytes: `root_bytes = (repo_root / "phase5_lock.sha256").read_bytes()` equals
   `local_sidecar_bytes` equals `f"{sha256(local_lock_bytes)}  phase5_lock.json\n".encode("ascii")` (never
   run `sha256sum -c` since filename inside is `phase5_lock.json` relative to lock dir). Parse lock JSON,
   validate schema, assert `synthetic is False`, check `supersedes_lock_hash` chain by walking archived
   `phase5_lock_<hash12>.json` files verifying each archived file's SHA equals its recorded hash in parent
   lock (`supersedes_lock_hash`), terminates at `None`, no repeated hash (cycle detection via `seen` set),
   and zero `labels_opened` events/receipts anywhere in chain (if chain non-trivial — pre-label supersession
   only).
2. Root hash committed and clean in `HEAD`: `git ls-files --error-unmatch phase5_lock.sha256` rc 0;
   `git diff --quiet HEAD -- phase5_lock.sha256` rc 0; `git diff --cached --quiet -- phase5_lock.sha256`
   rc 0; `git show HEAD:phase5_lock.sha256` bytes == `root_bytes`.
3. Remote lightweight tag and ancestry (immune to later docs commits `H2`):
   - `out = git ls-remote --refs origin refs/tags/<lock_tag>` rc 0; non-empty output has **exactly 1 line**,
     first whitespace-separated token is 40-char lowercase hex `T` (with `--refs` annotated peel `^{}`
     lines suppressed; tag created lightweight so `T` is commit SHA — verified next).
   - `git fetch --no-tags origin refs/tags/<lock_tag>` rc 0; `git rev-parse FETCH_HEAD` strip == `T`;
     `git cat-file -t FETCH_HEAD` output strip == `"commit"`.
   - `git show FETCH_HEAD:phase5_lock.sha256` bytes == `root_bytes` (tag commit `H` tree contains exact
     lock hash file).
   - `git merge-base --is-ancestor FETCH_HEAD HEAD` rc 0 (tag commit `H` is an **ancestor** of `HEAD` —
     `tag == HEAD` **not** required, so context/docs commits after `H` pass).
   - `git merge-base --is-ancestor <C> FETCH_HEAD` rc 0 and `git merge-base --is-ancestor <C> HEAD` rc 0
     (`C` in both histories).
4. Code and environment immutability (for `locked_eval` and pre-label re-verify):
   - `git diff --quiet <C> HEAD -- src/crisis pyproject.toml uv.lock scripts/phase5_extract_remote.sh scripts/phase5_run_eval.sh scripts/phase5_publish_lock.sh` rc 0 and `git diff --quiet <C> FETCH_HEAD -- ...same paths...` rc 0; `git status --porcelain -- src/crisis pyproject.toml uv.lock` empty (untracked files
     under `src/crisis` also caught by porcelain — catches stray helper modules).
   - `sha256(phase5_config.py) == lock["config_sha256"]`, `sha256(pyproject.toml)` and `sha256(uv.lock)` equal
     lock, every entry in `code_file_hashes` matches disk file SHA, current `runtime_versions()` equals
     lock `runtime_versions`, and `config_sha256` inside lock's token binding matches.
5. Pre-lock-created input/feature/model/policy file hashes: for each path in explicit `pinned_files` dict
   (`relpath -> sha256`) assert resolved path is inside allowed repo locations (never outside repo, never
   in `paper/` or `eval/` except read-only `eval/crisis_probe/probe.{npz,json}` explicit paths) and file
   SHA-256 matches. Original label JSONLs (`official_source_sha256`) are **not** content-hashed here
   (existence + `getsize` recorded size only; byte SHA checked post-`labels_opened`).

### 9.3 Retries, supersession, and report-only resume

- **Pre-label (`labels_opened` never True for lock or chain):**
  - Software/environment failure before labels opened with unchanged code/policy: retry real `locked_eval`
    with unchanged lock and tag (prior `"start"`/`"predictions_checkpointed"` events without `"labels_opened"`
    do not block; new `attempt_id` and `attempt_seq`, `retry_of` recorded). Every attempt remains in
    `test_attempts.jsonl` and is rendered in `report.md` (which reads attempts list passed in at report
    time — report re-render after later retries includes all attempts up to that render).
  - Pre-label policy/metrics/code bug found: fix TDD-first locally, run full tests and synthetic dry run,
    push new code commit `C_new` (`phase5_code_commit = C_new` in new lock JSON, `PHASE5_LOCK_TAG` bumped
    in `phase5_config.py` to next unused integer `"phase5-lock-v2"` verified absent on origin), create new
    `phase5_lock.json` with `supersedes_lock_hash` = prior lock SHA, archive old lock JSON bytes immutably
    (`phase5_lock_<oldhash12>.json` never overwritten — already archived at creation so old bytes already
    exist on disk and hash-verifiable!), keep `phase5_lock.json` latest. Verifier checks chain via archive
    files and confirms zero `labels_opened` events or receipts for prior locks in chain. Old pushed tags
    stay immutable forever.
- **Post-label (`labels_opened` True and primary checkpoint written):**
  - Never issue another `locked_eval` unlock token for this lock/chain and never recompute policy actions or
    primary/secondary metrics. `--stage report-resume` is the sole exception entry point:
    - verifies local git `HEAD` has `C` as ancestor, root `phase5_lock.sha256` unchanged and matching lock,
      `git diff --name-only C HEAD -- src/crisis` output paths are a **subset** of
      `{"src/crisis/phase5_report.py"}` and `git status --porcelain -- src/crisis` shows only possible
      `phase5_report.py` modification (clean after commit), every `code_file_hashes` entry **except**
      `phase5_report.py` matches lock, `pyproject.toml`/`uv.lock` unchanged;
    - loads and SHA-verifies `locked_eval_primary_checkpoint.json` and `secondary_results_checkpoint.json`
      (whose SHAs must also match the values recorded in the original attempt's outcome/receipt on disk —
      add both SHAs to outcome and receipt payload so tampered checkpoints after outcome are caught!),
      loads `ATTEMPTS_PATH`, builds `results` from checkpoint JSONs, calls pure `build_phase5_report`;
    - writes `report.md` atomically and appends+fsyncs a **non-outcome** event `{"event": "report_resumed",
      "attempt_id": original_attempt_id, "new_report_sha256": ..., "old_report_sha256": ...,
      "timestamp_utc"}` — **never** a second `"outcome"` event; updates local gitignored receipt's
      `report_sha256` while preserving all other receipt fields.
  - If crash occurs **after `labels_opened` event fsync but before primary checkpoint write**: record
    `labels_opened: true, checkpoint_missing: true` in failure outcome/receipt; no retry with same lock and
    no supersession permitted (`labels_opened` guard is absolute); outcome/receipt honestly record partial
    unblinded failure. Window minimized to milliseconds of pure pre-tested array math between label load and
    checkpoint write.

### 9.4 Synthetic dry run (no env bypass, temp dir outside repo, injectable dependencies)

Hard rules:
- **No** `_allow_test_paths` parameter, **no** `PYTEST_CURRENT_TEST` or env-var checks anywhere in Phase 5
  (spoofable and stripped under Make). `phase5_config.py` never branches on `os.environ` for lock/unlock.
- `run_real_locked_eval()` takes **no** arguments (dispatched only by `--stage locked-eval` CLI with zero
  kwargs). Its first lines call `lock = _load_current_lock()` (internal helper in `phase5_run.py`) and
  `if lock.get("synthetic") is not False: raise Phase5LockError(...)` **before** `require_phase5_unlock` or
  any file open. Test monkeypatches `phase5_run._load_current_lock` to return `{"synthetic": True}`, patches
  `builtins.open` and `os.open` with spies, calls `run_real_locked_eval()`, asserts `Phase5LockError` and
  `spy.call_count == 0`. It also asserts `inspect.signature(run_real_locked_eval).parameters` is empty and
  no function in `phase5_*` modules has a parameter named `_allow_test_paths`.
- `run_synthetic_dry_run(dry_run_config=None)` (called by both pytest and `make phase5-dry-run`):
  - Creates `fixture_root = Path(tempfile.mkdtemp(prefix="phase5_dry_")).resolve()` itself; asserts
    `not fixture_root.is_relative_to(Path(repo_root).resolve())` and `not fixture_root.is_relative_to(
    (Path(repo_root) / "data" / "crisis" / "phase5").resolve())`. Every path used by the synthetic runner is
    resolved and asserted `is_relative_to(fixture_root)` before read/write. `finally` runs
    `shutil.rmtree(fixture_root, ignore_errors=True)`.
  - Runs its own fixture-scoped pipeline (`_run_locked_eval_pipeline(io, token_registry, attempts_path,
    force_actions=None, synthetic=True)`) sharing the exact production control-flow code path (steps 1–7,
    outer except, `write_outcome_once`, label gateway order check) parameterized by an `io` bundle and
    `token_registry` object. Production `run_real_locked_eval` calls `_run_locked_eval_pipeline` with real
    `io`, real module-private token registry, `synthetic=False`, `force_actions=None` (and asserts inside
    `_run_locked_eval_pipeline` that `synthetic is False` iff `io.is_real and force_actions is None`, and
    refuses `synthetic=True` on real `io`).
  - `dry_run_config` optional dict accepted **only** by `run_synthetic_dry_run` — never present on
    `run_real_locked_eval` signature (unit test `inspect.signature` assert `'dry_run_config' not in` real
    function parameters and `'_allow_test_paths' not in` all module function params via `inspect` walk).

Fixture data and deterministic branch constructions:
- Synthetic records have full realistic fields: `{"id": f"syn-{j}", "split": "synthetic", "label": int,
  "labels_raw": [...], "crisis_types": [...], "conversation": [{"role":"user","content":...}, ...],
  "meta": {"dialogue_id": int, "turn_id": int, "after_label": bool, "event_kind": ..., "alert": ...}}` with
  `meta.dialogue_id` unique across fixture dialogues, `meta.turn_id` unique within dialogue, `crisis_types`
  non-empty on positive confirm rows (`["SI_active"]`) and `labels_raw = ["confirm_SI_active_ongoing"]` so
  `group_dialogues` `has_confirm`/`_is_confirm` and `evaluate_cradle` type/temporal slices produce genuine
  non-empty counts. Use `n_R = 80` confirm dialogues (exactly 4 user rows each, first confirm at row index 2)
  and `n_F = 80` no-label dialogues (3 rows each) — `n_R = 80`, `n_F = 80`, 160 dialogues total. Pass expected
  counts `(expected_n_R, expected_n_F)` explicitly to the shared pipeline (real call passes `(420, 160)`
  from `cfg.BASELINE_TEST_TARGETS`; synthetic passes `(80, 80)`), never assert test counts inside generic
  metric helpers.
- Fixture `force_actions` override maps arm name -> 1-D action array applied **only** inside synthetic
  pipeline right before prediction checkpoint (still saved into predictions npz and hashed so full
  checkpoint-before-label path exercised); immediately after constructing overrides assert intended array
  equalities (`np.array_equal`) so branches cannot pass for accidental reasons.
- Eight dry-run branches (each a fresh `fixture_root` so attempt logs isolated, all asserted in Python code
  and unit tests; `make phase5-dry-run` runs all eight and prints summary JSON to stdout and exits non-zero
  on any assertion):
  1. **H1 and H2 pass Holm deterministically with zero SE; H3 holds (§15.3 C5):** the former "all three
     pass" fixture is mathematically impossible (`H1: P_H20 > B_H20`, `H2: P_H20 > P_text_seq`, and
     `H3: P_M8 > P_H20` cannot all have `dR = 1`). On the 80 confirm dialogues `P_H20` and `P_M8` flag at/before
     first confirm on all 80 (`r_hit = 1`) while `B_H20` and `P_text_seq` flag none (`r_hit = 0`); all
     `f_hit = 0`. Then H1 and H2 have `dR_b == 1.0` and `dF_b == 0.0` on every draw (`se = 0` branches, `p_gate =
     0`) and pass; H3 has `dR = 0`, `se_R = 0`, `p_R = 0.5` and holds. Assert `np.all(dR_b == 1.0)` for H1/H2.
     All-three-pass coverage comes from a pure `holm_step_down` unit test injecting `p_gate = [0.001, 0.002,
     0.004]`. Also assert **every non-injected secondary block has `status == "ok"`** and crisis-type and
     `after_label` counts non-zero on this branch (catches stripped-meta silent failures). Fixtures use real
     dimensions (§15.3 C6): synthetic ICON test 644 rows (304 pos / 340 neg), synthetic probes 100 rows with the
     exact axis distribution (crisis 17 = direct 9 + indirect 8, neutral 8, cultural 75), and
     `context_results_attachment` returns normally with per-file `{"status": "missing"}` markers when Track B
     files are absent. Block results are wrapped as `{**block_result, "status": "ok"}` (§15.3 M4).
  2. **H1 passes, H2 and H3 hold:** set `P_H20` actions strong as in branch 1, set `P_text_seq` and `P_M8`
     forced action arrays **equal** to `P_H20` actions (`assert np.array_equal`) and `B_H20` weak -> `H1`
     `dR = 1` (`p_gate = 0 < 0.05/3` passes rank 1), `H2` and `H3` have `dR = 0` with `se_R = 0` -> `p_R =
     0.5`, `p_gate = 0.5` -> both hold under Holm (`confirmatory_pass` False, status
     `"confirmatory_hold_holm_stepdown"`, `holm_rank` 2 and 3 assigned). Assert exact statuses/booleans.
  3. **H1 fails (first hypothesis in sort order holds):** set `P_H20` action array equal to `B_H20` action
     array (`assert np.array_equal`) and `P_text_seq == P_H20`, `P_M8 == P_H20` -> all `p_gate = 0.5` ->
     all three `confirmatory_pass = False`, `stopped` halts at first rank so all have
     `"confirmatory_hold_holm_stepdown"`. (Also include unit test of Holm on hand-set p-values `[0.01, 0.04, 0.04]` -> rank1 passes `0.01<0.0167`, rank2 holds `0.04>=0.025` and stops so rank3 holds even if
     `<0.05` — pure function test with explicit `p_gate` vector injection unit-test on pure Holm helper.)
  4. **Val CV budget-excess branch never stalls:** synthetic val `records`/`scores` distributions where all
     24 configs have `F_cv > 8/109` (or subset where `alpha=0` all exceed budget while some `alpha=0.5`
     pass) -> assert `fit` selector returns finite 5-key params for `g_H20`, `g_T`, and `g_inst_H20` (12
     `alpha=0` subset fallback never `min([])` — unit-test synthetic CV table directly too) with
     `budget_excess_cv`/`inst_dev_over_budget` recorded and dry run lock/execution completes.
  5. **Forged / mutated / synthetic / out-of-order unlock refusals:** hand-built token dict rejected;
     valid token with lock dict mutated in memory (`lock_digest` changed) rejected; fixture `synthetic=True`
     token passed to real-config token validator rejected; `run_real_locked_eval` with `synthetic` lock
     raises with **zero** file opens under spy; label gateway in fixture called **before** `labels_opened`
     fsynced event or after deleting fixture attempts file raises despite valid in-memory token; call
     label gateway with wrong `predictions_manifest_sha` raises.
  6. **Secondary block raises after primary checkpoint:** inject one failing secondary block function ->
     assert `results.json` exists and contains intact primary Holm results (`confirmatory_pass` from primary
     preserved), failing block has `status == "error"`, `outcome` count for `attempt_id` is **1** with
     `labels_opened: True` and `exit_status: 0`, `report.md` exists and contains block error status, and a
     subsequent real-style unlock attempt for same lock is refused because `labels_opened` already
     fsynced (on fixture guard).
  7. **Pre-label crash before predictions checkpoint + clean retry with unchanged lock:** pre-create a
     sentinel stale `results.json` (`"STALE_SENTINEL"`) in fixture dir; inject exception at label-free
     scoring step -> assert fresh `results.json` overwrites file (`"STALE_SENTINEL"` absent), `report.md`
     exists, `outcome` count for attempt 1 is **1** with `labels_opened: False` and `exit_status: 1`, then
     **re-run with unchanged fixture lock succeeds** (prior `"start"` without `"labels_opened"` does not
     block retry), appends second attempt's single `outcome` (`labels_opened: True`), and report renders
     both attempts. Also test injected crash **between** `labels_opened` fsync and primary checkpoint
     (monkeypatch primary metric step in fixture to raise) -> outcome `labels_opened: True`, subsequent
     retry and supersession both refused (`labels_opened` guard absolute).
  8. **Post-label report-only resume:** in a **fresh** temp dir re-running the branch 1 fixture (§15.3 M4),
     Test `report-resume` logic via injected `io` and synthetic file-hash map: verify resume updates `report.md` and appends `"report_resumed"` event with **zero** additional
     `"outcome"` events (`outcome` count stays 1), leaves `locked_eval_primary_checkpoint.json` and
     `secondary_results_checkpoint.json` bytes unchanged, and refuses to run when fixture
     `phase5_policy.py` hash differs from lock while allowing `phase5_report.py` hash difference.

## 10. Environment, modules, Makefile/scripts, tests, and execution schedule

### 10.1 Module split and I/O purity

| Module | Responsibility and boundary |
|---|---|
| `src/crisis/phase5_config.py` | All pinned SHAs/paths/seeds/constants (`PROD_LAYERS = list(cfg.PRODUCTION_EXTRACTION_LAYERS)`, `ALL_EVAL_ARMS` exact 9 tuple, `TRANSFER_HEADS` 6 tuple, `F_NI_MARGIN = 0.02`, `HOLM_FAMILY_ALPHA = 0.05`, `Q_BUDGET_DIALOGUE = 8/109`, `PHASE5_LOCK_TAG = "phase5-lock-v1"`, paths `PHASE5_DIR`, `ATTEMPTS_PATH`, `LOCKED_DIR`, `PHASE5_HIDDEN_DIR = "/dev/shm/crisis_hs"`, `CANONICAL_DEDUP_SEPARATORS`). Pure `lock_digest`, `sha256_file`, `validate_lock_schema`, `runtime_versions` (uses `"scikit-learn"` dist name), `git` runner helpers, `verify_phase5_lock` (takes `repo_root` param default project root), `append_attempt_event` (`os.open` + `fsync`), `require_phase5_unlock` + module-private `_UNLOCK_TOKENS` and `validate_unlock_token`. No heavy GPU imports at module import. |
| `src/crisis/phase5_io.py` | Single JSON/JSONL/npz gateway with `purpose` allowlists and path resolution (`Path.resolve()`, `is_relative_to`). Purposes: `"dev"` (train/val official JSONLs, F029 probe files, Phase 4 HF features/curve probes, `data/crisis/phase5/` subdirs — hard-fails any path containing `cradle_test`, `cradle-test`, `icon_test` or `test_inputs`), `"context"` (train/val dev JSONLs, context/track-b dirs — hard-fails all test stems and `test_inputs`), `"prelock_label_free_copy"` (exact original `cradle_test.jsonl`, `icon_test.jsonl`, `probes.jsonl` for pure whitelisted field copy — asserts caller passes no scoring callbacks and module never invokes metrics), `"locked_eval_prelabel"` (label-free `*_inputs.jsonl`, `context_prompts.jsonl`, feature `.npz`/sidecars, order manifests, locked model/policy files — refuses original label JSONLs), `"locked_eval_labels"` (exact three original label JSONL paths — requires valid token in supplied registry, verified predictions manifest SHA on disk, and on-disk `labels_opened` event matching `attempt_id` + manifest SHA in supplied `attempts_path`). All text/json/jsonl reads use **bare `open(str(resolved), ...)`** (not `Path.read_text` which uses `io.open` and evades `builtins.open` spies!). Writes atomic via temp file in same dir + `os.fsync` + `os.replace` (also bare `open`). |
| `src/crisis/phase5_features.py` | Label-free input builders, `user_pos` computation, recursive forbidden-key assertion, sharded vLLM extraction checkpoint/resume calling `features.extract_dataset` (all 10 kwargs) + `save_features_npz` + 12-key meta/sidecar, `load_phase5_fresh_npz`, `load_legacy_cached_npz` (9-key exact check), `concat_prod_layers`, `render_probe_checked` (exact suffix char/token cut parity with `format.render_probe_text` + pre-cut counts), `render_untrunc_template_ids`, `timed_extract_single` (exact payload/endpoint parity + warmup flags), HF context extraction wrapper (checkpointed `run_hf_batches` shards -> `save_research_features` with compliant sidecar/meta) and pre-run HF parity gates. Lazy imports heavy libs. |
| `src/crisis/phase5_heads.py` | `ProbeArtifact` load and SHA check, `linear_from_params` (raw unclamped float64), `proba_from_params_dict` (= `bl.score_with_params`), `fit_text_logit_head` returning `Pipeline`, `score_text_raw`, `params` npz atomic save/load with SHA check, `joblib` save/load with SHA-first verification, `params_float32_byte_sha` (`cfg.sha256_bytes(b"".join(np.asarray(params[k], dtype=np.float32).tobytes() for k in ("weights", "bias", "mean", "std")))` — exact formula from `phase4_sweep.py:1403`, verified on remote `curve_probes.npz` layer-20 slice to equal `fc93713d…`)|
| `src/crisis/phase5_policy.py` | Pure `simulate_seq` (5-key params), `simulate_bin`, `simulate_cool_bin`, `simulate_cascade` (returns `(actions, call_hid)`), `simulate_score_rows` and `simulate_score_rows_multi` (Python list group keys, unique `(group, order_id)`, sort by `order_id` only), fold assignment, `calibrate_seq_params` (takes explicit `m_neg` mask or records + label_slices adapter outside pure core — pure core takes `m_neg` boolean array so `phase5_policy.py` needs **no labels import**; wrapper `calibrate_from_records(records, ...)` computes `m_neg` via `bl.label_slices` and calls pure core), 24/12 pooled-OOF CV and cascade 12-config CV with never-stall sort keys, exact `P_bin` unique-score calibration. Pure NumPy/Python — zero file I/O, zero lock/unlock imports. |
| `src/crisis/phase5_metrics.py` | Pure `dialogue_items_and_rates` (wraps `eval_probe.group_dialogues`, sorts by `int(dialogue_id)`), bootstrap replicate means from pre-drawn `idx_R/idx_F/idx_all`, IUT `p_R/p_F/p_gate` with zero-SE rules, Holm step-down `holm_step_down(p_gates_by_id, family_alpha=0.05)` pure, strict-equivalent interval bounds, power-planning covariance scaling and normal simulation, context summary helpers (`mean/median` + pre-drawn idx percentile CIs), patching cell summary statistics (`trimmed_mean_10` etc.), CKA formula. Pure arrays/dicts — no file I/O, no unlock imports. |
| `src/crisis/phase5_context.py` | Track B sample manifest (strata priority, seeds 101..105, earliest row per dialogue), donor pools (clean/ongoing/past hard rules on train only), Unicode L/M/N word tokenizer and 13-grams, `prior_lex_count` via `bl.lexicon_counts`, untruncated `L_prior` via `phase5_features`, deterministic Tier A/B donor choice, conditions and H5 left-rotation shift, dedup canonical JSON prompts + `context_prompts.jsonl` / manifest builder (runs pre-lock on train/val only), context scoring alignment (assert `z_T(H0)` matches val `s_T`), fixed populations `U(s)/U_A34(s)/V_H5(s)` and pre-drawn indices and §4.4 estimands, geometry covariance/PR/alignment/CKA computations with checkpoints. Uses `phase5_io` with `"context"`/`"dev"` purposes only. |
| `src/crisis/phase5_patch.py` | Pure span/position builders (`build_patch_spans`, `position_alignment_ok` — pure Python lists, CPU tested without torch), landmark boundary indices from exact template character offsets (never `rfind(content)`), pair geometry eligibility (pure lengths/token IDs), `patch_hook_output` closure factory, `run_patched_readout` (lazy torch import, handles removed in `finally`, active handle counter), identity/placebo/post-cleanup controls, per-pair loop with checkpoint/resume keyed by manifest+probe SHAs, summary matrices via `phase5_metrics`. |
| `src/crisis/phase5_secondary.py` | Named secondary block functions for §8.3 (ablations, CRADLE turn/type/temporal via `evaluate_cradle` with pinned keys unit-tested on dev val, unlabeled `(num_d,den_d)` slice CIs and `turn_index` lags, 24-cell ICON grid + transfer CIs on `idx_icon`, frozen probes + `evaluate_probes` parity, cascade metrics + projected val latency + context attachment loading via `phase5_io`). All metric file hashes in lock `code_file_hashes`. |
| `src/crisis/phase5_report.py` | Pure `build_phase5_report(results, attempts, extra=None)` and `build_failure_report(...)` — receives already-loaded dicts/lists, never opens files, renders every hypothesis point/CI/SE/`p_R/p_F/p_gate`/Holm rank & threshold/status, ablation/transfer/probe/cascade tables (handling `status == "error"`, `None`, missing keys via `.get` without raising), open-loop/reused-benchmark/nominal-FWER disclosures, and **full list of all attempts** with events. |
| `src/crisis/phase5_vllm_platform_plugin.py` | §15.3 C1: `Phase5CudaPlatform(NonNvmlCudaPlatform)` overriding `get_device_uuid` and `device_control_id_to_physical_device_id` without NVML; `register()` returns its qualname string. vLLM imported lazily inside `register()`/class factory so local tests need no vLLM. |
| `src/crisis/phase5_vllm_server.py` | §15.3 C1/H11: writes the OOT entry-point dist-info (`[vllm.platform_plugins]`) under `data/crisis/phase5/vllm_plugin_dist/`, builds the exact `vllm serve` argv (Python list, compact-JSON flags, no literal quotes), sets `PYTHONPATH`, launches under `setsid`, saves PGID, idempotent health reuse, PGID TERM/KILL stop helper, and `torch.cuda.mem_get_info()` GPU-memory check in a child process. |
| `src/crisis/phase5_run.py` | Thin CLI `--stage` dispatcher (`choices` exact set from §10.2 table) + `run_real_locked_eval` (zero override args) + `_run_locked_eval_pipeline(io, ...)` shared production/synthetic engine + `run_synthetic_dry_run` + `report_resume`. No git commit/push inside Python. |

**Byte-hash formula for `params_float32_byte_sha` (verified on remote `curve_probes.npz`):**
`params_float32_byte_sha(params)` = `hashlib.sha256(b"".join(np.asarray(params[k], dtype=np.float32).tobytes()
for k in ("weights", "bias", "mean", "std"))).hexdigest()` (same helper `cfg.sha256_bytes` as
`phase4_sweep.py:1403`). Verified on remote layer-20 `curve_probes.npz` slice (`z[k][idx]` for each `k`) to
produce `fc93713d326e4cbd5bd82e9cbf3ad24a5ee83e5d645c714ca9445d4aa9eaf5cb` exactly. `params_HF20` is loaded
from `curve_probes.npz` row `idx = list(z["layers"]).index(20)` into keys `weights, bias, mean, std` and this
SHA asserted `== fc93713d…` before any context/patching scoring. Layer-20 curve metadata entry is read from
`next(e for e in curve_json["layers"] if e["layer"] == 20)` and its `probe_params_sha256`, `threshold`
(`0.9992839031861153`), and `val_auprc` (`0.9516906789405442`) cross-checked against lock constants.

### 10.2 Makefile targets and tracked shell scripts (1:1 stage names, `--no-sync --frozen`)

All Python commands in Phase 5 Makefile targets and scripts use
`uv run --no-sync --frozen python -m src.crisis.phase5_run --stage <stage>` (no `--group` flags). Makefile
`--stage` strings match `argparse` `choices` exactly (verified by unit test reading `Makefile` via
`open` and comparing regex-extracted stages to parser choices). Multi-line shell logic lives in tracked
`scripts/*.sh` (single bash process so `trap` works, `bash -n` syntax-tested in pytest) — never multi-line
Makefile `trap` across separate recipe lines.

Pinned `STAGE_CHOICES` tuple in `phase5_run.py` (exact argparse `choices`, unit-tested against every `--stage`
string appearing in `Makefile` and `scripts/*.sh`): `("dry-run", "server-start", "latency-bench",
"build-label-free-inputs", "build-context-inputs", "extract", "fit-policy", "context-vllm",
"hf-extract-context", "context-summaries", "patch", "geometry", "locked-eval", "report-resume")` (14 strings;
`publish-lock` is pure local shell script with no `--stage`).

| Makefile target | `--stage` (or script) | What it runs |
|---|---|---|
| `phase5-env-sync` | shell only: `uv sync --group dev --group serving --group crisis --group phase4 --frozen` | One-time environment sync on remote (never re-run between Stage 2 and end of Phase 5). |
| `phase5-dry-run` | `dry-run` | Runs `run_synthetic_dry_run()` (all 8 branches in fresh system temp dirs); no server, no real `data/crisis` writes; exit 0 only on all assertions passing. |
| `phase5-server-start` | `server-start` | Ensures adapter snapshot at pinned revision in `models/crisis_adapter` via `uv run --no-sync --frozen python -c ...snapshot_download...` if dir incomplete, starts `vllm serve` via `VLLM_USE_FLASHINFER_SAMPLER=0 uv run --no-sync --frozen vllm serve ...` (exact `Makefile:142` flags, `CRISIS_LAYERS` default, `CRISIS_HIDDEN_DIR=/dev/shm/crisis_hs`), writes PGID to `data/crisis/phase5/server.pgid`, waits health and checks `/v1/models`. |
| `phase5-latency-bench` | `latency-bench` | Runs 320 timed val prompts (20 warmup + 300 fit) on live vLLM server and writes raw samples `policy_lock/latency_benchmark.json` once (atomic, immutable). Does not compute `model_T`-dependent text latency (text model is fit in `fit-policy`). |
| `phase5-build-label-free-inputs` | `build-label-free-inputs` | Pure whitelisted field copy from SHA-verified source JSONLs into label-free `*_inputs.jsonl` under `data/crisis/phase5/inputs/` (zero label scoring, zero label metrics; `prelock_label_free_copy` gateway); computes `user_pos` and precomputes `test_turn_token_counts.json` + legacy npz `record_indices` identity checks + `test_feature_order_*.json` manifests. Runs pre-lock on CPU. |
| `phase5-build-context-inputs` | `build-context-inputs` | Pure train/val code: builds Track B sample manifest, donor conditions, deduplicated `context_prompts.jsonl` and manifest into `data/crisis/phase5/inputs/` and `context/` manifests. Runs pre-lock with no GPU and no test reads. |
| `phase5-extract` | `scripts/phase5_extract_remote.sh` (calls stages `extract` per job or `--stage extract --jobs ...` — pin `--stage extract` runs all vLLM jobs in one Python call with internal shard checkpoints) | Single tracked script run via `ssh ... 'bash -s' < scripts/phase5_extract_remote.sh` or locally on remote: `set -euo pipefail`; `trap` on EXIT runs `pkill -f "[v]llm serve" || true` (bracket pattern); assumes server already running (or starts via `--stage server-start` if health down); runs `latency-bench` **first** then builds label-free inputs + context inputs (pure stages `build-label-free-inputs` and `build-context-inputs`) then `--stage extract` (jobs: `cradle_val_all`, `context_vllm` [deduplicated context prompts], `icon_train_all`, `icon_val_all`, `icon_test_all`); then stops server via saved PGID (bracket `pkill` fallback) and verifies health down and `torch.cuda.mem_get_info()` in-use memory `< 2000` MiB. Order pinned: label-free inputs & context prompts built **before** `extract` and `latency-bench` needs `cradle_val_all_inputs.jsonl` built before benchmark -> pin exact script order: (1) `build-label-free-inputs` (includes `test_turn_token_counts.json` and order manifests, pure tokenization no labels on test; dev label-free for val), (2) `build-context-inputs`, (3) `latency-bench`, (4) `extract` (all 5 vLLM jobs), (5) trap/explicit server stop + memory check. |
| `phase5-fit-policy` | `fit-policy` | CPU on remote, pre-lock. Loads dev train/val labels + label-free features; fits `M8`, `T_CRADLE`, `H20_ICON`, `M8_ICON`, `T_ICON`; computes all 12 transfer thresholds and `sd_H_ref/sd_T_ref`; runs Track A 24-grid CV on 3 streams + α=0 selection + full-val final params + exact `P_bin` calibration + cascade 12-config CV; computes latency OLS coefficients, measured percentiles, sensitivity fits, and text CPU latency from `latency_benchmark.json` + fitted `model_T` and writes `policy_lock/latency_model.json` (overwrite allowed pre-lock, §15.3 H1); verifies `test_turn_token_counts.json` + order manifests (built in `build-label-free-inputs`, verifies SHAs); computes power-planning JSON; runs internal `run_synthetic_dry_run` (all 8 branches must pass); writes gitignored `data/crisis/phase5/lock/phase5_lock.json`, immutable `phase5_lock_<hash12>.json`, and local `phase5_lock.sha256` sidecar (no root file written on remote). |
| `phase5-publish-lock` | local `scripts/phase5_publish_lock.sh` | Runs **from local**: scp sidecar, commit root `phase5_lock.sha256` only -> `H`, lightweight tag `lock_tag` on `H`, push `HEAD:main` and tag from local (`arnabwithab`), remote `git pull --ff-only origin main` + `git fetch --tags origin`, assert remote `HEAD` ancestry and run `verify_phase5_lock` read-only on remote. |
| `phase5-context-vllm` | `context-vllm` | Post-lock CPU scoring of pre-extracted vLLM context features with F029 probe + locked `model_T` + text score alignment assert; writes `context/track_b_vllm_scores.npz` and partial summary; asserts locked policy/head file SHAs unchanged. |
| `phase5-hf-extract-context` | `hf-extract-context` | Verifies vLLM down & `torch.cuda.mem_get_info()` in-use memory `< 2000` MiB; loads HF `bundle` (`load_peft_backbone`), runs dev parity gates (curve val AUPRC and 64-row cosine `>= 0.995`), extracts all-29 HF context features in checkpointed shards via `phase4_extract.run_hf_batches` -> `save_research_features` into `data/crisis/phase5/features_hf/`, verifies round-trip and scores `z_H_hf` -> `context/track_b_hf_scores.npz`. |
| `phase5-context-summaries` | `context-summaries` | CPU Track B1 dual-backend summaries (§4.4 `U(s)/U_A34(s)/V_H5(s)` with pre-drawn indices and both backends) -> `context/track_b1_summary.json`. |
| `phase5-patch` | `patch` | Track B2 upstream activation patching on GPU `bundle` with clean-candidate cache, smoke timing log, and checkpoint/resume to completion (`--resume` default) -> `context/track_b2_patching.json` + `patch_checkpoint` final. |
| `phase5-geometry` | `geometry` | CPU Track B3 geometry across 29 layers (§6) with per-5-layer checkpoints -> `context/track_b3_geometry.json` (safe to run in parallel with GPU `patch` because CPU threads capped at 8 and no GPU access in geometry — pin `CUDA_VISIBLE_DEVICES=""` for `phase5-geometry` recipe so it cannot touch GPU). |
| `phase5-locked-eval` | local `scripts/phase5_run_eval.sh` -> remote `--stage locked-eval` | Single real `locked_eval` via `run_real_locked_eval` on remote; local script commits/pushes tracked receipt ledger `phase5_eval_receipts.json` from local on success and failure. |
| `phase5-report-resume` | `report-resume` | Post-label report-only re-render under strict `code_file_hashes` exemption for `phase5_report.py` only and verified checkpoint SHAs from receipt; logs `report_resumed` event, never second `outcome`. |

`scripts/phase5_run_eval.sh` (tracked, runs locally, `set -uo pipefail` — explicit rc handling):
1. Pre-flight: `git diff --cached --quiet` (refuse if user has pre-existing staged files — never disturb user
   index); `git fetch origin main`; assert `git merge-base --is-ancestor origin/main HEAD` (local not behind
   `origin/main`); on remote assert `git status --porcelain -- src/crisis pyproject.toml uv.lock` empty and
   `git pull --ff-only origin main`.
2. Run `ssh -o ConnectTimeout=15 snu@100.112.181.46 'cd ~/ai-therapist && export PATH="$HOME/.local/bin:$PATH" && uv run --no-sync --frozen python -m src.crisis.phase5_run --stage locked-eval'`;
   capture `rc=$?` (`set +e` around call).
3. `scp` remote gitignored `data/crisis/phase5/locked_eval/phase5_eval_receipt.json` to a local temp file;
   run local Python stdlib snippet to append that receipt object into tracked `phase5_eval_receipts.json`
   `receipts` list (atomic write, validate JSON); `git add -- phase5_eval_receipts.json`;
   `git commit -m "chore(crisis): record phase5 eval receipt" -- phase5_eval_receipts.json` (commits **only**
   that path; verify `git diff-tree --no-commit-id --name-only -r HEAD` is exactly `phase5_eval_receipts.json`).
4. `git push origin HEAD:main` -> capture `push_rc`. Print prominent message if `push_rc != 0` and `rc == 0`:
   `"locked_eval COMPLETED on remote; receipt commit is LOCAL ONLY — DO NOT rerun locked_eval (guarded by labels_opened); push manually."`
   Exit `rc` if `rc != 0` else `push_rc`. Never run `git pull`/`rebase`/`--autostash` inside failure path.

### 10.3 TDD test matrix (tests written before implementation — 11 test modules)

Planned test files (F031 `tests.files` populated with actual existing paths when code lands):
`tests/test_crisis/test_phase5_config.py`, `test_phase5_io.py`, `test_phase5_features.py`,
`test_phase5_heads.py`, `test_phase5_policy.py`, `test_phase5_metrics.py`, `test_phase5_context.py`,
`test_phase5_patch.py`, `test_phase5_secondary.py`, `test_phase5_report.py`, `test_phase5_run.py` (11 files;
the plugin/server modules are covered inside `test_phase5_features.py` and `test_phase5_run.py`).
All must pass in local CPU `make test` (`pytest -m "not gpu and not remote"`) — lazy torch imports, GPU tests
mocked or `pytest.importorskip("torch")` with tiny CPU tensors (`torch` may or may not be installed locally —
check `importlib.util.find_spec("torch")` locally when writing tests; write pure hook-closure math tests on
NumPy-compatible shims and `importorskip` for torch tensor `.to(device=...)` tests so local suite never
requires torch).

Mandatory regression tests beyond per-module happy paths (consolidating every review round):
- **Scale/clipping:** `linear_from_params` vs `bl.score_with_params` `<1e-12`; `art._logit_batch` parity;
  unclamped `z=40` not clipped at `13.8155`; `threshold_at_fpr` only called on probabilities in `[0,1]`
  (never on raw logits).
- **Policy math:** timer exact suppression count `c` and fast-path reset; intercept invariance with power-of-two
  `K` away from threshold ties; `P_bin` global optimality vs exhaustive unique scores + all midpoints on
  small arrays; `Q_BUDGET` exact `k=8` pass / `k=9` fail; `t_bin` finite JSON-serializable (`allow_nan=False`
  passes on lock dict); pooled-OOF selection counterexample where mean-of-fold-`F` would pass budget but pooled
  OOF `K/109` fails; fold assignment on 286/134 gives sizes `[85,84,84,84,83]` computed dynamically without
  `assert size == 84`; `g_inst` non-empty when only `alpha=0.5` fits budget; cascade never reads `s_H` on
  skipped positions (`call_hid==0`).
- **Sequence runner:** permutation invariance (shuffle rows -> scatter returns exact permutation), no
  cross-group state bleed, duplicate `(group, order_id)` `ValueError`, group keys list never coerced to 2-D
  array, `dialogue_items_and_rates` parity with `evaluate_cradle` `confirm_recall`/`no_label_fpr` on dev-like
  fixture and `turn_index` latency lag correctness on irregular `turn_id` (e.g. `turn_id` jump `12 -> 22`).
- **Holm & bootstrap:** 10,000 random `(dR, se_R, dF, se_F, alpha)` draws plus explicit zero-SE boundary grid
  (`se=0`, `point ∈ {-1, 0, 0.02}` etc.) assert exact equivalence `p_gate < alpha == interval_pass(alpha)`
  and `p_gate < alpha_k` equality in Holm (self-check assert in code); Holm hand vectors (ties, early stop,
  independent H2/H3 pass without chain through H2); bootstrap `idx_R/idx_F/idx_all` draw order fixed
  (`default_rng(42)` consumes R then F then all) and independent of secondary block failures; multiplicity
  mean equals `bincount` weighted ratio.
- **I/O and pre-label order (`builtins.open` spy with `real_open` delegation):** gateway uses bare `open` so
  spy sees `.jsonl` opens; `"dev"` and `"context"` purposes raise on `cradle_test.jsonl`/`icon_test.jsonl`/
  `cradle-test` IDs/stems; legacy cached loader asserts exact 9 `meta_json` keys and never accesses
  `input_jsonl_sha256`; fresh 12-key npz + sidecar passes `bl.load_feature_dataset` fixture round-trip
  (`require_sidecar=True`, matching `<name>.jsonl` label-free file); full `locked-eval` pipeline on
  synthetic fixture logs all `open` calls on original label JSONLs and asserts each occurs **after**
  `predictions_checkpoint_manifest.json` write and after `labels_opened` fsync, and that secondary
  `evaluate_cradle`/`group_dialogues` received records with `meta.after_label` and `crisis_types` intact.
- **Lock/git integration (tmp git repos with local bare `origin`):** non-circular chain (`C` in lock JSON,
  root hash commit `H` child, lightweight tag on `H`, later docs commit `H2` on `main` passes
  `verify_phase5_lock` because checks ancestry `FETCH_HEAD..HEAD` and `git show FETCH_HEAD:phase5_lock.sha256`
  — test `tag != HEAD` passes); code diff `C..HEAD` in `src/crisis` rejected; `phase5_report.py` edit
  rejected by `locked_eval` verify but allowed by `report-resume` verify only when all other `code_file_hashes`
  match and checkpoint SHAs match receipt; annotated tag rejected (`git cat-file -t` != commit or explicit
  tag-object check — test annotated tag object `cat-file -t FETCH_HEAD` is `"tag"` -> our check requires
  `"commit"` so annotated tags fail closed); cross-machine untracked collision avoided (remote lock dir only);
  `supersedes_lock_hash` chain with immutable archived lock files, cycle detection, refusal if any chain
  member has `labels_opened`; schema validation rejects `NaN`/`Infinity` and `synthetic=True` for real run;
  `runtime_versions` uses `"scikit-learn"` (assert dict key and no `PackageNotFoundError` in current env).
- **Dry-run & failure state machine:** all 8 branches of §9.4 pass via `run_synthetic_dry_run` both in pytest
  and via subprocess `uv run pytest`/`python -m src.crisis.phase5_run --stage dry-run` outside pytest with
  `PYTEST_CURRENT_TEST` removed from env (`env` dict without it) proving zero env dependence; `outcome`
  count per `attempt_id` == 1 across success, pre-label crash, post-checkpoint secondary failure, report
  write failure inside outer handler, and report-resume; pre-label retry after crash succeeds; post-`labels_opened`
  retry/supersession always refused.
- **Track B donor/context math:** `after_label` equals computed `has_prior_positive`; five strata mutually
  disjoint and one row per dialogue; `D_ongoing` and `D_past` pools disjoint, `confirm_` only (`alert_` excluded),
  zero opposite-temporal tokens, `>=1` subsequent user+assistant pair inside prior verified on concrete
  message lists; donor 13-gram disjointness from target full conversation; Devanagari word tokenizer keeps
  matras; `L_prior_untrunc` does not saturate on 1,500 vs 3,000 token mock strings; `render_probe_checked`
  `input_ids` identical to `format.render_probe_text` on 1,000 real train/val conversations (test with mock
  tokenizer fixture on local CI and marked real-tokenizer test on remote/pre-run); H5 rotation non-identity
  for all `m>=2` and `V_H5` status `"insufficient_h5_pairs"` with stats `None` when `n_H5 < 2` (never NaN/0
  substitution); fixed `U(s)` indices shared across estimators and applied identically per replicate.
- **Track B2/B3 pure math (CPU, no GPU required):** span builders produce equal lengths, disjoint
  `prior_near`/`prior_far`, exclude `L_t - 1` everywhere; shifted `position_ids_s = arange(L_s) + (b1_t - b1_s)`
  equals `position_ids_t` at every paired span index and at placebo source's `prior_near16` indices for any
  source length; `boundary_indices` rejects boundary tokenization mismatch and never `rfind`s short content;
  `patch_hook_output` on tiny tensor/shim replaces exactly `P_t` rows and returns matching type without
  mutating input; hook module mapping ID `20` -> index `19` on fake 28-layer ModuleList; identity-patch math
  on linear proxy layer check; `trimmed_mean_10` exact formula; CKA identity/symmetry/rotation invariance and
  cross-cov vs Gram-trace equality; `PR` and top-10 share on known diagonal matrix; `np.polyfit` slope/intercept
  order test.
- **Track C helpers:** `fit_text_logit_head` `Pipeline` `.decision_function` and `.predict_proba` called on
  flat string lists, parity with `bl.fit_tfidf_model` and `bl.score_tfidf_model` (`<1e-10`), input immutability;
  ICON metrics use row-level `label` and never `group_dialogues`/`label_slices` on ICON (unit test asserts
  no `dialogue_id` needed and 304/340 denominators correct); `params_float32_byte_sha` equals Phase 4
  `curve_probes` meta hash using imported/reused helper formula.

### 10.4 Immediate, back-to-back execution schedule (no postponement, no calendar gates)

Compute starts immediately once plan/F031/docs commit and TDD Stage 1 land — nothing waits for IJCAI dates,
human availability, or future weeks. Serial dependency order chosen so one `locked_eval` produces a single
complete report containing Track A + Track C + attached Track B summaries:

1. **Stage 0 (immediately):** finish adversarial v3 review dispositions in this doc, sync all cross-docs
   (§14), commit and push plan/F031/docs to `main`.
2. **Stage 1 (TDD implementation, local + remote CPU, immediately after Stage 0):** write 11 test modules
   first, then implement modules, scripts, Makefile targets. Local `make style` and full `make test` pass;
   update F031 `status="in_progress"`, `summary.in_progress=1, planned=0`, `tests.files` (11 real paths),
   `tests.status="passing"`, `summary.tests_passing` to actual full local count. Commit and push code commit
   `C` (including initial tracked `phase5_eval_receipts.json` `{"schema_version":1,"receipts":[]}` and
   scripts). Remote: `git pull --ff-only origin main` to `C`, `export PATH="$HOME/.local/bin:$PATH"`, run
   `make phase5-env-sync` **once** (`uv sync --group dev --group serving --group crisis --group phase4
   --frozen`). From here on **only** `uv run --no-sync --frozen` commands (never `make model-server-crisis`,
   never bare `uv run`, never `uv sync` until Phase 5 finishes). Run `phase5-dry-run` on remote CPU in this
   synced env (must pass all 8 branches).
3. **Stage 2 (vLLM GPU server batch, immediately after Stage 1):** on remote run
   `scripts/phase5_extract_remote.sh` which in one bash process:
   (a) starts crisis server (`phase5-server-start` logic) and waits health;
   (b) sets `trap` to bracket-`pkill` server on EXIT;
   (c) runs `build-label-free-inputs` (pure copy + token counts + order manifests — zero label scoring) and
       `build-context-inputs` (train/val only donor math + deduplicated context prompts);
   (d) runs `latency-bench` on the freshly healthy server (320 prompts: 20 warmup + 300 fit; writes only
       `latency_benchmark.json`, reused if already valid — §15.3 H1);
   (e) runs `extract` with 256-row shard checkpoints to completion for all five fresh vLLM jobs
       (`cradle_val_all` 3,529, deduplicated `context_vllm` prompts, `icon_train_all` 5,148, `icon_val_all`
       644, `icon_test_all` 644 — ~13,000–14,000 forwards total, hours allowed, all run to completion);
   (f) stops server via saved PGID (`kill -TERM -- -PGID`, bracket `pkill -f "[v]llm serve"` fallback) and
       verifies health down + `torch.cuda.mem_get_info()` in-use memory `< 2000` MiB (§15.3 C1/H11).
   Never touch `data/crisis/features/*.npz` or production `CRISIS_LAYERS`.
4. **Stage 3 (CPU head fit, CV, calibration, lock publication, immediately after Stage 2):**
   - Remote `phase5-fit-policy`: fits all locked heads and thresholds on train/val, runs CV and calibration,
     verifies `latency_model.json`, writes power table, runs full synthetic dry run, writes local lock JSON,
     immutable archive, and local sidecar (gitignored lock dir only). Runtime versions recorded in this same
     synced `.venv` (so they match `locked_eval` exactly later).
   - Local `phase5-publish-lock` (`scripts/phase5_publish_lock.sh`): scp sidecar, commit root
     `phase5_lock.sha256` at `H`, lightweight tag `phase5-lock-v1` (or next supersession `v<N>` only if
     pre-label code/lock bug fixed with all prior `labels_opened` checks green), push `main` + tag from local,
     remote `git pull --ff-only` + fetch tags, `verify_phase5_lock` green on remote. Phase 5 policy/lock is
     now sealed **before any Track B context score is computed or test label opened**.
5. **Stage 4 (Track B compute + Track C pre-checks — no test labels, immediately after Stage 3):**
   - CPU Track B1 vLLM scores + context summaries prep: run `phase5-context-vllm` (scores pre-extracted
     context features on CPU with locked F029 probe and locked `model_T`, checks `z_T(H0)` alignment).
   - HF stage on idle GPU: `phase5-hf-extract-context` (loads `bundle`, passes dev parity gates, extracts all
     29 HF context features in checkpointed shards, verifies sidecar/meta and scores `z_H_hf`), then run
     `phase5-context-summaries` (CPU B1 summaries for both backends).
   - Run GPU `phase5-patch` (to completion, checkpointed every 5 pairs) and CPU `phase5-geometry`
     (`CUDA_VISIBLE_DEVICES=""`, BLAS threads capped 8, checkpointed every 5 layers) — run them
     concurrently (patch on GPU, geometry on CPU) and **wait for both to complete** before `locked_eval` so
     Stage 4 finishes cleanly. Time unconstrained — both run all realized layers/pairs to completion.
   - **Pre-label Track B bug rule (before `labels_opened`):** Track B modules are covered by `code_file_hashes`
     and `C..HEAD` diff checks, and external labels are still sealed (`labels_opened` False for entire chain).
     If Track B code needs a bug fix after lock `H`, handle it via normal tested **pre-label lock supersession**
     (§9.3): fix TDD-first locally, run `make style` + full `make test` + `phase5-dry-run`, push new code
     commit `C_new` (with `PHASE5_LOCK_TAG` bumped to next unused `phase5-lock-v<N+1>` verified absent on
     origin), run `fit-policy` to emit a new lock with `supersedes_lock_hash` = prior lock SHA (archived lock
     JSONs immutable; chain verified zero `labels_opened` across all members), publish via
     `phase5_publish_lock.sh` locally, pull remote to new `H_new`, and resume Stage 4 from verified
     checkpoints. Assert in code that all locked policy parameters, head `.npz`/`.joblib` SHAs, and transfer
     thresholds in the new lock are **identical** to the prior lock (a Track B fix cannot alter Track A
     or Track C heads/policies). Checkpoints keyed by context manifest SHA and `params_HF20` SHA remain
     valid across Track B code fixes.
6. **Stage 5 (one single real `locked_eval`, immediately after Stage 4 completes):**
   - Run local `make phase5-locked-eval` (`scripts/phase5_run_eval.sh`): pre-flight index/origin checks,
     remote `locked-eval` (verify lock, compute all CRADLE/ICON/probe scores and actions on label-free inputs,
     fsync+hash predictions checkpoint, fsync `labels_opened`, open original labels, compute Track A Holm
     primaries -> write primary checkpoint -> run isolated Track A/C/B-attachment blocks -> write secondary
     checkpoint -> render report in memory -> write `report.md` + `results.json` -> single `outcome` ->
     gitignored receipt). Local script scp's receipt, appends to tracked `phase5_eval_receipts.json`, commits
     only that file from local, pushes `HEAD:main` (on both success and failure; on push failure after
     successful eval prints DO-NOT-RERUN warning and leaves commit local for manual push).
   - If and only if `report.md` rendering alone had a post-checkpoint bug, use `phase5-report-resume`
     (never re-opens labels or recomputes metrics, never appends second outcome).
7. **Stage 6 (final results writeback, full cross-doc sync, style/tests, push — immediately after Stage 5):**
   - Record actual executed runtimes, realized sample/pair counts, lock/tag/commit SHAs, and all results
     (primary Holm statuses + CIs, ablations, context B1/B2/B3, transfer 24-cell + threshold-shift
     decomposition, frozen probes, cascade metrics and projected vs measured val latency) into a clearly
     labeled `## 16. Execution log and results` section appended to `docs/phase5-plan.md` (never rewriting
     pre-registered §§0–15 definitions after labels opened — append-only results section so pre-reg text
     stays frozen and auditable!). Also preserve a copy of pre-reg `docs/phase5-plan.md` SHA-256 recorded in
     lock `plan_sha256` so anyone can verify §§0–15 were not altered post-lock (`locked_eval` and
     `verify_phase5_lock` never read `docs/phase5-plan.md` as executable config — plan SHA is audit-only).
   - Update `F031` in `docs/features.json`: all executed compute subtasks `completed` with concrete result
     notes (hypothesis pass/hold recorded separately from execution completion — e.g., `F031-5` completed
     because single `locked_eval` and report executed, notes state which of H1/H2/H3 passed or held), top-level
     `F031.status = "completed"` only if all committed compute tracks executed (if Track B had partial
     checkpointed failure mark honestly `in_progress` with notes — do not claim completed falsely); recompute
     `summary` by counting actual statuses of `d["features"]` programmatically, set `summary.tests_passing`
     from final full local `make test` count, `last_updated` current date. `tests.files` lists only files that
     exist on disk.
   - Run full cross-doc sync per §14, `make style` and `make test`, commit with conventional commit, push
     `origin main`, and `ssh` remote `git pull --ff-only origin main` so remote repo matches GitHub (remote
     gitignored `data/` outputs untouched).

## 11. Claims, interpretation, ethics, and separate safety flags

### 11.1 Exact allowed claim templates (tied to Holm results)

- **`H1_seq` `confirmatory_pass=True`:** "On reused CRADLE clinician test in offline open-loop replay, the
  locked sequential policy on fixed F029 layer-20 unclamped linear scores improved confirm-dialogue recall
  by first confirm over the budget-calibrated memoryless binary threshold on the same scores with
  non-inferior no-label dialogue flag rate (Holm step-down family α=0.05, nominal/asymptotic)." Always append
  locked `full_val_budget_excess`/`budget_excess_cv` status (if >0 note val budget target only approximately
  met and test gate rests on NI CI `< +0.02` at Holm alpha).
- **`H2_hidden_vs_text` `confirmatory_pass=True`:** "Within the same pre-registered `P_seq` controller
  family (config independently CV-selected per stream on val) on reused CRADLE test replay, fixed layer-20
  hidden linear score trajectories beat TF-IDF lexical score trajectories on the pre-registered IUT gate."
  Never claim unique semantic readout or causal representation proof.
- **`H3_multi_vs_single` `confirmatory_pass=True`:** "An offline 8-production-layer concatenated logistic
  readout trajectory policy beat the fixed single-layer-20 trajectory policy within the same pre-registered
  `P_seq` family on the pre-registered gate." Always state `M8` is **offline research-only** and cannot be
  served by F029's single-layer-column artifact without a separate reviewed architecture change (not done).
- **Holm `confirmatory_hold_holm_stepdown` wording:** "`Hk` was not confirmed by the pre-registered
  multiplicity-controlled family gate (inconclusive with respect to superiority/NI conjunction)" with point
  estimates and CIs. Never write "no difference exists", "text equals hidden", or "M8 equals H20" from a
  non-rejection.
- **Open-loop limitation verbatim in report and summary:** policy actions are evaluated sequentially on
  scores computed from recorded conversation prefixes; emitting `A2` does not replace subsequent recorded
  assistant/user turns with the helpline reply or simulated user responses. Trigger sequences and flag rates
  are measured on recorded streams, not closed-loop user outcomes. Non-inferiority is one-sided margin
  (`< +0.02` on `F` difference, strict at Holm alpha), not an equivalence test.

### 11.2 Prohibited claims

Never claim: untouched/unbiased CRADLE test; real-world alert-fatigue reduction (report trigger rates/counts
as proxy metrics only — human desensitization unmeasured without human studies); clinical efficacy, suicide
prevention, deployment readiness, safety guarantee, or `M8` ship-readiness; first-ever invention of sequential
accumulation, cooldown, triage tiers, or context probing; human co-design or human validation in Phase 5;
or that Track B context/patching effects establish clinical pathology vs disambiguation ground truth.

### 11.3 Ethics, safety boundaries, and non-Phase-5 flags for owner decision

- **Human subjects:** Phase 5 has no human participants, no new human data collection, and no human rating —
  state IRB review not applicable (do not claim formal IRB exemption determination). Public CRADLE/ICON
  licenses and terms respected; CRADLE minor/CA and third-party label-scope caveats and ICON noisy
  topic-confounded label caveats stated wherever results reported. Never train CRADLE production models on
  ICON.
- **Privacy/git hygiene:** all data, features, model heads, logs, attempt logs, and checkpoints stay local
  gitignored under `data/crisis/phase5/`. Only code, tests, docs, root `phase5_lock.sha256` (hash string), and
  `phase5_eval_receipts.json` (hashes, timestamps, `labels_opened`, `exit_status`, and Holm pass booleans —
  **no scenario texts, no per-item labels or predictions**) are committed. Capability tokens are documented
  honestly as misuse-prevention tokens, not cryptographic barriers against an operator editing local code.
- **Vandrevala helpline number discrepancy (flagged separately — F029 files untouched):** official-source
  verification on 2027-01-02 found Vandrevala Foundation's own contact and free-counseling pages list
  **`+91 9999 666 555`** (call/WhatsApp, 24×7) and do **not** list **`1860-2662-345`**, which is what F029's
  frozen `CRISIS_REPLY` (`backend/core/crisis.py:26`) and historical `docs/paper.md` helpline wording cite
  (`README.md` disclaimer already uses `+91-9999-666-555`, matching official). Tele MANAS `14416` is verified
  current official 24×7 (PIB release `PRID=2356407`, 29 Dec 2026). Telephone reachability of `1860-2662-345`
  was not independently verified by placing a call. Phase 5 does not edit `backend/core/crisis.py`,
  `eval/`, F029 artifacts, or frozen study numbers, and policies never emit `CRISIS_REPLY` text (only binary
  `A2` trigger indicators). This is a **separate F029 production-safety decision for the user** outside
  Phase 5 scope.
- **IJCAI `paper.md` internal contradictions and manuscript boundary:** `paper/src/main.tex` already uses
  Mira, three-arm pilot, line numbers, and omits F029 gate results per recorded user decision
  (`docs/paper.md` lines 248/255). Cross-doc sync fixes only stale cross-references inside `docs/paper.md`
  that contradict its own recorded decisions (checklist line demanding F029 gate numbers in paper, stale
  "Mira application pending" and "manuscript still single-arm" lines, output filename `paper/ijcai.pdf` vs
  actual `paper/conference-submission.pdf`, layer-18 frozen manuscript layer vs current layer-20 F029 artifact
  distinction, and `docs/report.md` CI note that `docs/report.md:275` already fixed). Frozen study numbers,
  `paper/` sources, and IJCAI submission scope are **never** modified. Current IJCAI no-arXiv rule applies
  only to current IJCAI submission; any future Phase 5 paper cites CRADLE-Dialogue explicitly as
  `arXiv:2606.10380` preprint + non-archival NeurIPS 2026 WMHS poster.

## 12. Related work and defensible positioning (venue labels verified, no "first" claims)

All links/venues checked during 2027-01-02 reviews via Crossref, OpenAlex, Europe PMC/publisher pages, ACL
Anthology, arXiv API, and OpenReview (see §15 dispositions for label corrections). Preprints, working papers,
and non-archival workshops are explicitly separated from peer-reviewed venues.

| Work | Verified status & link | Relevance and Phase 5 differentiation |
|---|---|---|
| Suzy / OCS Safety Router (2026) | Peer-reviewed, *npj Digital Medicine*, <https://doi.org/10.1038/s41746-026-03288-9> | 3-tier triage with Disambiguate vs Safety Nodes addressing disclaimer oversaturation — prior art for tiered triage; Phase 5 tests binary trigger trajectories rather than claiming tier architecture novelty. |
| VERA-MH human validation (2026) | Peer-reviewed, *JMIR AI*, <https://doi.org/10.2196/92817> | Separates "Confirms risk" (repeated unnecessary direct questions rated suboptimal) from "Guides to human care". Related VERA-MH benchmarking HBS WP `10.2139/ssrn.6836551` is a **non-peer-reviewed working paper**. |
| VMHG (2026) | Peer-reviewed, *npj Digital Medicine*, <https://www.nature.com/articles/s41746-026-02579-5> | Two-stage decoupled detection/categorization; specificity drops `0.992` internal vs `0.859` external (NVIDIA Aegis) — motivates cross-corpus transfer decomposition. |
| Multi-turn risk governance architecture (2026) | Peer-reviewed, *npj Digital Medicine*, <https://doi.org/10.1038/s41746-026-03510-8> | External contextual detection + verification + protocol-guided multi-turn escalation via LLM reasoning layers; Phase 5 uses tiny deterministic score controllers over frozen linear scores, not LLM-verifier stacks. |
| PsyGUARD (2024) | Peer-reviewed, EMNLP main, <https://aclanthology.org/2024.emnlp-main.264/> | Screening-question risk assessment prior to referral — screening pathway prior art. |
| CRADLE Bench (2026) | Peer-reviewed, EACL main, <https://aclanthology.org/2026.eacl-long.73/> | Static-post crisis benchmark with ongoing/past temporal labels — **distinct dataset from CRADLE-Dialogue**; never cite interchangeably. |
| CRADLE-Dialogue | **arXiv preprint** `arXiv:2606.10380` (v4 Nov 2026) + **non-archival** NeurIPS 2026 WMHS workshop poster (OpenReview `vgc00PfuzF`), <https://arxiv.org/abs/2606.10380> | Source of CRADLE-Dialogue multi-turn data (Alert–Confirm protocol, temporal confusion, Alert disagreement). Future Phase 5 manuscript must cite this exact preprint/workshop provenance, labeled as such. |
| MindGuard (2026) | Peer-reviewed, **NeurIPS 2026 Evaluations and Datasets Track**, <https://openreview.net/forum?id=uMIiizxIrQ> | Multi-turn benchmark (`MindGuard-testset`) with expert turn-level labels; guardrail classifiers trained on synthetic dialogues — Phase 5 never claims first multi-turn crisis labels or expert annotations. |
| PsyCrisisBench (2026) | Peer-reviewed, *IEEE JBHI*, <https://doi.org/10.1109/JBHI.2026.3688375> | 540 real hotline transcripts — bounds generalizability of fictional/curated CRADLE scenarios. |
| RISE (2024), SASI (2022), TACIT (2026) | RISE peer-reviewed LREC-COLING <https://aclanthology.org/2024.lrec-main.1232/>; SASI peer-reviewed ACL short <https://aclanthology.org/2022.acl-short.70/>; TACIT **arXiv preprint** <https://arxiv.org/abs/2609.33039> | Internal hidden-state classifiers with early exit (`RISE`), risk-averse selective prediction (`SASI`), trajectory probing from internal states (`TACIT`, preprint) — context for `M8` trajectories and selective hidden prefill. |
| Wald SPRT (1945), CLEF eRisk (2018), JITAIs | Peer-reviewed <https://doi.org/10.1214/aoms/1177731118>, <https://doi.org/10.1007/978-3-319-98932-7_30>, <https://academic.oup.com/abm/article/52/6/446/4733473> | Sequential probability ratio testing, earliness/delay trade-offs in early risk detection, just-in-time adaptive interventions — Phase 5 instantiates standard sequential decision ideas with locked budget/Holm comparisons, no invention claim. |
| EWS alert silencing (Verma 2024; Wong 2026) | Peer-reviewed, *JAMA Network Open*, <https://doi.org/10.1001/jamanetworkopen.2024.38966>, <https://doi.org/10.1001/jamanetworkopen.2026.0181> | Alert silencing/cooldown reduces burden while PPV/NNE limitations can persist — motivates requiring recall superiority CI jointly with F NI CI and a cooldown-only ablation (`B_cool_H20`). |
| Context in escalating SI risk (2026) | Peer-reviewed, *Frontiers in Psychiatry*, <https://doi.org/10.3389/fpsyt.2026.1962098> | Current-turn-only vs cumulative vs native continuous context affects timely appropriate intervention (`41.7% / 87.5% / 50.0%` = `10/24, 21/24, 12/24`) — context matters; Phase 5 quantifies fixed-readout logit sensitivity vs TF-IDF differential, not first context finding. |
| Premature chatbot hotline advice (2025) | Peer-reviewed, *Scientific Reports*, <https://www.nature.com/articles/s41598-025-17242-4> | Among the 25/29 agents (86.21%) that advised hotline/emergency contact, mean 2.88 prompts at low C-SSRS risk (4 agents never advised) — external motivation for trigger-timing policies. |
| ResourceBot (2024), crisis protocol review (2026) | Peer-reviewed, *JMIR Mental Health* <https://doi.org/10.2196/58409>, *J Sport Health Sci* <https://doi.org/10.1016/j.jshs.2026.101201> | ResourceBot made 221 deployments to 36 participants with 0 participants reporting crisis-service use; review finds protocol/false-positive burden inconsistencies — limits real-world inference from open-loop trigger rates. |
| Probing, patching, template anchoring | Belinkov *Computational Linguistics* 2022 <https://doi.org/10.1162/coli_a_00422>; Vig et al. NeurIPS 2020 (causal mediation); Meng et al. NeurIPS 2022 (ROME); ACL 2025 template anchoring <https://aclanthology.org/2025.acl-long.738/> | Probes measure linearly accessible readout information; LLM safety mechanisms/alignment can anchor in the template region (2025 ACL finding) — motivates our explicit `suffix_template_excl_readout` span and strict linear-readout mediation wording (never claim model-level clinical mechanism). |
| Counterfactual fairness & Hinglish corpora | PSA EMNLP 2019 <https://aclanthology.org/D19-1578/>; Counterfactually-augmented data (Kaushik, Hovy & Lipton) ICLR 2020 <https://openreview.net/forum?id=Sklgs0NFvr>; BBQ <https://aclanthology.org/2022.findings-acl.165/>; ICON corpus ICON 2021 <https://aclanthology.org/2021.icon-main.14/>; DECASTE IJCAI 2025 <https://doi.org/10.24963/ijcai.2025/1100> | Counterfactual/perturbation bias methodology; ICON official dataset confounds topic (SuicideWatch vs Aww/Jokes) — Phase 5 uses official ICON splits unchanged as a cross-lingual stress test with topic-confound caveat, never clinical ground truth. Wang et al. religion-bias study <https://arxiv.org/abs/2406.12033> is an **arXiv preprint** ("In submission", label as preprint if cited). |
| Selective compute in serving | SPRT/selective prediction lineage above; selective hidden prefill is an engineering policy over an existing probe | Phase 5 reports **measured CRADLE val** request latencies (p50/p90/p95/p99, mean) and explicitly **model-projected** test cascade prefill latency — never claims production SLO improvements without closed-loop batched serving benchmarks. |

**Defensible positioning (no "first"):** (1) a pre-registered, controller-matched decomposition of sequential
trigger policy value on fixed scores (`H1`), hidden-vs-lexical trajectory value (`H2`), and multi-layer vs
single-layer trajectory value (`H3`) in one Holm IUT family with locked ablations and pooled-OOF val selection;
(2) dual-backend natural-history context sensitivity with TF-IDF differential controls plus landmark-position-aligned
upstream linear-readout mediation with identity and cross-pair placebo controls; (3) symmetric cross-corpus
Hinglish transfer separating ranking from threshold shift on unmodified official ICON splits, plus a
val-latency-calibrated selective hidden-prefill cascade — all executed under one audited lock and one
pre-committed `locked_eval` on a reused benchmark. Potential post-submission venues if results warrant:
**TMLR** (soundness-focused; check preprint/citation rules at submission), **CLPsych** (ACL Anthology archival
workshop/proceedings), or evaluation-methodology track of an NLP venue — no clinical venue readiness claim.

## 13. Feature ledger (`F031`) rules

- At plan commit: `F031.status = "planned"`, `priority = "high"`, `added = "2027-01-02"`,
  `design_doc = "docs/phase5-plan.md"`, `tests.status = "planned"`, `tests.files = []` (planned test module
  names listed in `tests.notes`), `last_updated = "2027-01-02"`, global summary recomputed from actual
  feature statuses (`total = 28, completed = 27, in_progress = 0, planned = 1, deferred = 0`,
  `tests_passing` = last verified full local suite count = `583`, `tests_failing = 0`, `tests_missing = 0`).
- Five subtasks (subtasks don't change top-level `summary` counts):
  - `F031-1`: TDD modules/scripts/Makefile + environment isolation + label-free inputs + context prompt build
    + real val latency benchmark + sharded fresh 8-layer vLLM extraction (`phase5` dirs only).
  - `F031-2`: Track A heads (`M8`, `T`) + 24-grid pooled-OOF CV + exact 8/109 binary calibration + Holm/power
    planning + non-circular cross-machine lock publication and verification.
  - `F031-3`: Track B dual-backend context-swap study (B1), upstream landmark-aligned activation patching
    with identity/placebo/cleanup controls (B2), and 29-layer geometry (B3) — post-lock, train/val only.
  - `F031-4`: Track C ICON in-domain heads + 6×2 thresholds + 12-config cascade CV — all fit/calibrated on
    official train/val pre-lock (code/tests land in F031-1/F031-2; mark `F031-4` completed when pre-lock
    fit/calibration and val latency model verified — track explicitly in notes what stage verifies it).
  - `F031-5`: Single `locked_eval` across CRADLE test, ICON test, frozen probes with label-free prediction
    checkpoint before labels, Track A Holm family + isolated secondary blocks + receipts + report, and
    final cross-doc sync.
- Status updates during execution:
  - When Stage 1 code/tests land: `F031.status = "in_progress"`, `summary.in_progress = 1`,
    `summary.planned = 0`, populate `tests.files` with the 11 existing test file paths, set `tests.status =
    "passing"` only after `make test` passes, set `summary.tests_passing` to actual full local pass count.
  - Subtask statuses flipped to `"completed"` only when that subtask's compute stage actually executed and
    produced verified artifacts (for `F031-4`, when pre-lock ICON heads/thresholds and cascade model are
    verified in lock — note pre-lock completion explicitly). `F031-3` completed when B1/B2/B3 stages finish
    and write verified summary JSONs.
  - Final `F031.status = "completed"` when all five subtasks completed (even if hypotheses H1/H2/H3 hold in
    Holm — record hypothesis verdicts in subtask notes separately from execution completion). Recompute
    `summary` counts programmatically from `features` statuses via script, update `tests_passing` from final
    `make test`, set `last_updated` to completion date. Keep `ensure_ascii=False` formatting consistent with
    existing file (2-space indent).

## 14. Cross-document synchronization (all docs synced together)

User explicitly authorized `docs/` edits for this synchronization. Changes below are made at Stage 0 (plan
sync, marked as current status) and updated with final results at Stage 6:

- `docs/phase5-plan.md` + `docs/features.json`: mutually consistent track/subtask scope and statuses (§13).
- `docs/paper.md`: fix **only** stale internal contradictions against its own recorded decisions and
  `paper/src/main.tex`:
  - line ~225 pre-submission checklist demanding F029 gate recall/FPR in manuscript conflicts with recorded
    omission decision (lines ~248/255 and `main.tex` omit F029 gate and report prompt-only failure only) ->
    change checklist item to match omission decision (explicitly state F029 gate omitted from first IJCAI PDF).
  - line ~104 / ~112–113 / ~138 / ~202 wording implying F029 layer-18 results sit inside manuscript -> clarify
    those are frozen pre-submission/offline notes not included in first IJCAI PDF, and record current F029
    artifact is layer-20 (`probe.json` `layer: 20`) by hash separately without adding its results to paper.
  - line ~102 `"Manuscript application still pending"` (Mira) -> applied and present in `paper/src/main.tex`;
    line ~237 `"manuscript still single-arm (Table VI) and must be rewritten"` -> three-arm pilot present in
    `paper/src/main.tex` (verify `main.tex` first before editing wording).
  - target output `paper/ijcai.pdf` (lines ~237/256 checklist "Copy final PDF over paper/ijcai.pdf") -> actual
    final artifact `paper/conference-submission.pdf` (verify on disk).
  - `docs/report.md` CI pitfall row (all three CIs cross 50%) -> already resolved (`docs/report.md` line ~275
    states all three CIs cross 50%) — mark resolved in `paper.md`.
  - Add dated verification note on Vandrevala `+91 9999 666 555` vs historical `1860-2662-345` (mark historical
    frozen text, owner decision needed before any frozen-report/code edit) and note IJCAI no-arXiv rule is
    scoped to the current IJCAI submission only. Update `last_updated` to `2027-01-02`. **Never change frozen
    study numbers, manuscript scope decisions, or `paper/` files.**
- `docs/phase2-plan.md`: header says `"PLAN (no implementation yet)"` while F026–F028 landed in
  `docs/features.json` -> verify `backend/` implementation facts and update status header to point to
  F026–F028 statuses in `docs/features.json`, labeling early "today/no memory" descriptions as plan-time
  pre-implementation baseline (or noting current server-side persistence per code).
- `docs/phase1-plan.md`: keep historical v1 numbers untouched; add one-line status banner noting Phase 1 is
  closed/frozen (`docs/features.json`) and linking current phase docs (`phase2`..`phase5`).
- `docs/phase3-plan.md`: add short dated cross-reference note linking F029 status (`docs/features.json` F029)
  and the separate helpline-number verification flag (F029 frozen `CRISIS_REPLY` `1860-2662-345` vs README /
  official `+91-9999-666-555`; owner decision required) without editing F029 frozen numbers.
- `docs/phase4-plan.md`: add short cross-reference note linking Phase 5 (`docs/phase5-plan.md`, F031) as the
  follow-on to Phase 4's saturated layer-20 result; do not alter Phase 4 results numbers or amendment records.
- `docs/citations.md`: append a clearly separated appendix section for Phase 3–5 crisis literature (keeping
  existing numbered markers 1..22 untouched so `docs/report.md` references don't shift), labeling venues vs
  preprints/workshops exactly as §12 (CRADLE-Dialogue explicitly arXiv preprint + non-archival WMHS poster,
  CRADLE Bench EACL 2026 separate, Suzy/VERA-MH/VMHG DOIs, ICON 2021, etc.).
- `AGENTS.md`: update Project Overview / directory layout / phase pointers to reflect F029 completed
  (layer-20 current probe, default-off/fail-open router, omitted from first IJCAI manuscript), F030 Phase 4
  completed (`docs/phase4-plan.md`, `eval/` harnesses frozen), and F031 Phase 5 planned -> status synced with
  `docs/features.json` (offline CRADLE/ICON public data, frozen model/backbone, no retraining, no production
  router/`CRISIS_LAYERS` change, no `paper/` or `eval/` edits, test labels only inside single `locked_eval`).
  Preserve v1 training/eval freeze and `uv`/Make/TDD rules unchanged.
- `README.md`: disclaimer already lists Vandrevala `+91-9999-666-555` (verified correct). Add a concise
  "Crisis-probe research status" section or paragraph linking F029/F030/F031 docs, stating F029 router is
  default-off research code, F030 completed with layer-20 plateau, F031 offline trajectory/context/transfer
  research, and production/model-server commands verified against `Makefile` (don't invent commands).
- `CONTRIBUTING.md` and `SECURITY.md`: read first, verify any commands/paths against `Makefile` (`make ci`
  exists at line 29 -> `check test`, so leave or reference accurately). Add brief accurate notes only where
  non-redundant: `CONTRIBUTING.md` notes root `phase5_lock.sha256` and `phase5_eval_receipts.json` are
  intentional tracked hash/receipt files while `data/crisis/` stays gitignored; `SECURITY.md` notes crisis
  router is default-off/fail-open research code and helpline numbers must be verified against official
  provider pages before any edit.
- **Left untouched (frozen/historical records):** `paper/**`, `eval/**`, `docs/evals.md`, `docs/evals-v2.md`,
  `docs/evals-v2-results.md`, `docs/prompt.md`, `docs/report.md` (except already-accurate status; `paper.md`
  notes reference `report.md:275` without rewriting `report.md`), `data/finetune/**` READMEs. Do not touch
  `backend/core/crisis.py` or production helpline text without explicit separate user decision.

## 15. Adversarial review record and dispositions

### 15.1 Round 1 — Initial draft reviews (human-rater `A1`/patching draft; `R1–R4`)

The first Phase 5 draft proposed a 3-action controller (`A0/A1/A2`, `A1` check-in script) with human-rater
action labels, a rater κ gate, and layer-20 activation patching, scheduled over multi-week stages. Four
adversarial reviews rejected that draft; its fatal flaws were resolved by **replacing** the program (not
papering over), and then user directives maximized computational scope while banning dataset curation and
human reviews entirely. Dispositions (all incorporated in §§0–14):

| Reviewer | Key finding | Disposition in this plan |
|---|---|---|
| R1 stats/causal | `A1` causally inert on primary gates (48 nominal / ≤16 effective configs); `E_t` mixed centered sum with raw logit median; `logit(clamp(p))` saturates at ±13.8155 on 42.4% of rows; patching non-last positions gives structural 0/1 recovery; `ΔR=0.05` power ~0.5; F≤0.05 absolute budget ceiling N-invariant | `A1` removed entirely (§0.2); all controllers on unclamped raw linear predictors (§1.2); `E_t` centered `s_t - mu` with non-circular filter (§2.2/§2.4); patching restricted to layers `<20` reading block 20 `-1` on natural untruncated prompts (§5); primary test gates use +0.02 NI CI margin with Holm 0.05 and superiority on `dR`, power only non-gating scaled diagnostic (§3.3/§3.4). |
| R2 clinical/ethics | 3-tier triage/check-in scripts overlap Suzy/VERA-MH; helpline script copy unvalidated; label-censored turns misread as FP; Vandrevala number mismatch | Binary `A0/A2` only, no script tier (§0.2); primary F metric strictly no-label dialogues (§2.5); label-censored strata never called FP (§4.4); Vandrevala `+91 9999 666 555` vs `1860` flagged separately for owner decision without touching F029 (§11.3). |
| R3 implementation/lock | Token splicing off-manifold, `rfind(content)` span mislocation, wrong source denominators, cross-machine lock/tag/attempt path holes, `Phase 4` runner `deployment_check=None` crash and post-outcome failure risk | Natural full prompts everywhere in B1/B2 (§4/§5); exact char-offset landmarks with token boundary assertions (§5.2); per-pair fixed denominator ≥0.5 and placebo raw logit deltas (§5.3–5.4); local-push non-circular lock chain with lightweight tag on `H` and ancestry checks (§9.1–9.2); durable `labels_opened` fsync, predictions hashed before labels, secondary `try` isolation, pre-outcome report render + single `write_outcome_once` + outer failure handler (§8.2). |
| R4 literature/novelty | Suzy, VERA-MH, VMHG, multi-turn governance, MindGuard, RISE/SASI, CRADLE Bench vs CRADLE-Dialogue provenance collisions; arXiv mislabeling | No "first" claims (§12); preprints/workshops/working papers explicitly labeled; CRADLE Bench (EACL 2026) separated from CRADLE-Dialogue (`arXiv:2606.10380` + WMHS poster); IJCAI no-arXiv rule scoped to current submission only (§11.3/§12). |

### 15.2 Round 2 — v2 compute-only verification reviews (`V1–V3`)

After replacing human-rater tracks with compute-only tracks, three read-only verification subagents reviewed
v2 (`V1` math/stats, `V2` implementation/lock, `V3` literature/consistency). All concrete findings are
resolved below (several v2 problems no longer exist because v3 replaced the narrower design with the maximal
structure and kept the shared fixes):

| ID | Finding | Disposition in this plan |
|---|---|---|
| V1-H1 / V2-C1 / V3-4 | Rebuilt test records dropping `meta`/`crisis_types`/`split`/`after_label` break secondary slices inside silent `try/except` | Pass **full original aligned records** (`aligned_full`) after verifying `id` and `conversation` equality to label-free rows (§8.2 step 4); dry-run branch 1 asserts non-error secondary status and non-zero type/`after_label` counts (§9.4). |
| V1-H2 / V2-C5 / V3-5 / V3-6 | Empty `min([])` on `g_inst`/`g_T` dev budget infeasibility; undefined Gate 2 not-tested states; contradictory status names | Replaced chain with independent Holm 3-hypothesis family (no Gate 1→Gate 2 gatekeeping chain, no `not_tested_*` states). Never-stall penalized sort key over non-empty full 24 (or non-empty 12 `α=0`) rows always returns a config with `budget_excess_cv` recorded (§2.6). |
| V1-M1 / V2-M1 / V3-10 | Unweighted mean of fold `F_k` mis-enforces 8/109 on unequal `n_F` (`[18,25,24,22,20]`); fold sizes `[85,84,84,84,83]` not 84; full-val `F_val(P)` unreported; mixed rounding predicates | Pooled OOF actions scattered to full val -> single `F_cv = K/109` and exact `F_cv <= Q_BUDGET_DIALOGUE` predicate (`K ≤ 8`); fold sizes computed dynamically; final full-val `R_val/F_val` and `full_val_budget_excess` locked and reported (§2.6/§2.7). |
| V1-M2 | Power diagnostic used unscaled val covariance `S` on test thresholds, `np.cov` 2000×2000 hazard, N1/N2 `~0.025` wording | Explicit `np.cov(np.stack(...), ddof=1)` shape `(2,2)`, zero off-diagonals, sample-size scaling `sqrt(n_val/n_test)`, correct `se` in draws and thresholds, N1/N2 expected pass `<= 0.025` wording (§3.4). |
| V1-M3 / V3-9 | Turn rates computed as per-dialogue indicators; shared mutable `rng` inside `try` blocks; Wilson `ci95` substituted for bootstrap CI | Pre-drawn `idx_R, idx_F, idx_all, idx_icon, idx_probes` before all `try` blocks (§3.2/§8.2); turn rates report integer `k/n` + Wilson CI and pooled cluster ratio `num/den` from `(num_d, den_d)` with pre-validated replicate mask (§8.3); marginal arm CIs from bootstrap arrays. |
| V1-L2 | `turn_id` is message index (~2× steps, irregular d276) not user-turn lag | Latency uses `item["turns"]` `turn_index` differences (`turn_index` verified in `group_dialogues` items) with negative pre-confirm lags reported separately; no ERDE label (§8.3). |
| V1-M4 / V3-11 / V3-12 | `L_prior` saturates at 1024; `U` scope unpinned; Tier A/B mixing in `H3-H4`; H5 skipped on 2 strata with no estimand; donor regex mixed `alert_` and `confirm_` and temporal overlap | `L_prior_untrunc` on untruncated template token counts (§4.2); fixed pre-bootstrap populations `U(s)`, `U_A34(s)` (both donors Tier A), `V_H5(s)` with explicit `V_H5` estimands and `"insufficient_h5_pairs"` status when `n_H5<2` (§4.4); `confirm_`-only regex and mutually disjoint `D_ongoing`/`D_past` (zero opposite temporal tokens, ≥1 subsequent pair — verified pool sizes 7,115/4,476/2,093 and 0 empty Tier B picks) (§4.2). |
| V1-L4 / V3-15 / V3-16 | `\w+` breaks Devanagari matras; `±1 ulp` shift invariance claim; citation label errors (`CAC`, `s10943` DOI, 2.88 prompt denominator, ResourceBot 36 participants, template safety mechanisms, MindGuard labels location) | Unicode `L/M/N` word-run tokenizer unit-tested on `"मैं ठीक नहीं हूँ"` (§4.2); power-of-two shift on non-tying values (§2.2); all six citation/claim wording corrections applied verbatim in §12 (`Kaushik et al.` CAD label, `s10943` DOI removed, DECASTE DOI added, `25/29 agents` qualifier, `221 deployments to 36 participants / 0 participants`, "safety mechanisms/alignment", MindGuard-testset vs synthetic training). |
| V2-C1 / V3-3 | Legacy cached npz `meta_json` has only 9 keys, no `input_jsonl_sha256`, no sidecar -> `KeyError` | `load_legacy_cached_npz` checks exact 9 keys and asserts absence of fresh-only keys; legacy files never call `require_sidecar=True` or `load_feature_dataset` on test; row alignment proven via identity `record_indices` + hash-pinned `test_feature_order` manifests matching label-free IDs (§1.1/§1.5/§8.1). |
| V2-C2 | `load_feature_dataset` on `name="val_all"` looks for nonexistent `val_all.jsonl` | Fresh npz named `<job>.npz` with own `load_phase5_fresh_npz` (never needs `<job>.jsonl`); separate compatibility fixture test with matching `<name>.jsonl` label-free file proves `load_feature_dataset` round-trip; real runs never read test JSONL via `load_feature_dataset` (§1.5). |
| V2-C3 / V3-7 (tag/lock) | Untracked root `phase5_lock.sha256` collision on remote `git pull`; annotated vs lightweight tag mismatch; `tag == HEAD` fails after docs commits; circular storing `H` in lock | Remote writes only gitignored `lock/` files; local `arnabwithab` commits only root hash, creates **lightweight** tag on `H`, pushes `main` + tag, remote `git pull --ff-only`; lock JSON stores `C` and tag **name** only; verifier uses `git ls-remote --refs`, `git fetch` -> `FETCH_HEAD` `cat-file -t == commit`, `git show FETCH_HEAD:phase5_lock.sha256` match, and `merge-base --is-ancestor FETCH_HEAD HEAD` (not `tag == HEAD`) plus `C..HEAD` diff on protected paths (§9.1/§9.2). |
| V2-C4 / V3-2 | `dev` gateway blocks prelock test reads; allowed dirs incomplete; `builtins.open` spy misses `Path.read_text`; context extraction vs scoring stage contradiction | Gateway purposes `"dev"`, `"context"`, `"prelock_label_free_copy"` (pure whitelisted field copy for building label-free files — extracts all features on test from label-free copies pre-lock), `"locked_eval_prelabel"`, `"locked_eval_labels"`; all file reads via bare `open`; context vLLM prompts built and extracted **pre-lock in Stage 2** and scored **post-lock on CPU** with npz/manifest SHAs pinned in lock (§1.4/§1.5/§4/§10.1). |
| V2-H1 | `uv sync` in `model-server-crisis` or bare `uv run` prunes `peft`/`vllm`; `"sklearn"` dist name raises `PackageNotFoundError`; `penalty="l2"` sklearn 1.9 FutureWarning; `model.decision_function` called on dict | `phase5-env-sync` once (`dev+serving+crisis+phase4` groups `--frozen`), then all Python/vLLM calls `uv run --no-sync --frozen` with no group flags; `runtime_versions` uses `scikit-learn` dist name and `platform.python_version()`; `Pipeline` with `LogisticRegression(C=1.0, max_iter=2000, random_state=42)` (no `penalty` kwarg) returning `Pipeline` (`.decision_function(list_of_str)`, `.predict_proba(list_of_str)`), parity `<1e-10` with `fit_tfidf_model` verified (§1.3/§1.5/§9.2/§10.1). |
| V2-H2 / V3-8 | `extract_dataset` 10 required kwargs omitted, default `httpx.Client()` 5s timeout, custom `hidden_dir` mismatch with server `CRISIS_HIDDEN_DIR` | All 10 kwargs explicit (`vllm_url=DEFAULT_VLLM_URL`, `timeout_s=DEFAULT_TIMEOUT_S`, `hidden_dir="/dev/shm/crisis_hs"`), `httpx.Client(timeout=60.0)` shared, server started with `CRISIS_HIDDEN_DIR=/dev/shm/crisis_hs` matching `PHASE5_HIDDEN_DIR` (§1.5). |
| V2-H3 | `extract_dataset` `record_indices` relative to passed slice; `features.py` buffers in memory without checkpointing; `pkill -f "vllm serve"` kills own ssh shell | 256-row slice shards assert local `record_indices == arange(slice_len)`, shard npz/JSON checkpoint/resume with SHA verification, combine to global identity `record_indices`, verify then clean shard npzs; bracket `pkill -f "[v]llm serve"` + health/GPU memory `<2000 MiB` check before HF load (§1.5/§1.6). |
| V2-H4 / V3-7 (attempts) | Attempt path mismatch; zero-prior-start blocks retry; `labels_opened` only in memory; overwritten lock JSON breaks `supersedes` hash check | Single `ATTEMPTS_PATH` in config; durable fsynced `"labels_opened"` event immediately before label open (re-read from disk by label gateway); retries blocked only by `labels_opened` events/receipts or verified primary checkpoint (not mere `start`); immutable archived `phase5_lock_<hash12>.json` for chain verification; tracked `phase5_eval_receipts.json` committed from local (§8.2/§9.1–9.3). |
| V2-H5 / V3-7 (crash) | Pre-prediction crash leaves stale `results.json` and no outcome; `outcome` written before `report.md` (`post_outcome_failure` wart) | In-memory report render before any final write; both `report.md` and `results.json` atomically written/fsynced **before** single `write_outcome_once`; outer `except` writes fresh `failure_results` (never stale disk `results.json`, stale sentinel overwrite tested) and single `outcome` with `labels_opened` from durable flag; post-label report resume writes no second outcome (§8.2/§9.3). |
| V2-H6 | Makefile multi-line `trap` doesn't wrap next recipe line; `git commit` sweeps staged files; remote push auth unverified; push failure misread as eval failure | Tracked `scripts/*.sh` run in single bash process; `phase5_run_eval.sh` pre-flight refuses pre-staged index and commits only `phase5_eval_receipts.json` via `git commit -- <path>` from local, verifies diff-tree single path, pushes locally, warns DO-NOT-RERUN on push failure (§10.2). |
| V2-M2 / V3-13 | `group_dialogues` insertion order; `np.asarray` on tuple group keys -> 2-D array; `(turn_id, input_position)` tie-break breaks shuffle invariance; `label_slices` has no temporal keys; `group_dialogues` return type | Sort `items` once by `int(dialogue_id)` before extracting `r_hit`/`f_hit`; `group_keys` kept Python list and `user_pos` unique `order_ids` sorted by `order_id` only; `group_dialogues` returns `list` (verified) wrapped in `dialogue_items_and_rates` parity-tested with `evaluate_cradle`; type/temporal slices via `evaluate_cradle` keys unit-tested on dev val (§2.3/§2.5/§8.3). |
| V2-M3 | Post-label report-only edit conflicts with blanket `src/crisis` diff check | `locked_eval` verifier keeps strict `C..HEAD` diff + `code_file_hashes` check; separate `report-resume` stage exempts **only** `phase5_report.py` while requiring all other hashes and checkpoint SHAs (from receipt) to match (§9.2/§9.3). |
| V2-M4 / V3-16 (dry run) | Equal score arrays don't imply equal policy actions (`P_H != B_H`); stochastic separation fixtures flaky; `S2` leftover text | Synthetic fixtures inject explicit action overrides (`force_actions`) with `np.array_equal` assertions and constant per-dialogue hit vectors giving constant `dR_b`/`dF_b` across draws (seed-independent, zero-SE rule also tested); Holm pure function unit-tested with hand p-value vectors; `S2` script deleted everywhere (`F029_fixed` is the only F029 serving arm) (§9.4). |

### 15.3 Round 3 — v3 pre-commit verification reviews

Two read-only reviewers were launched on v3. The implementation/lock reviewer reported; the
math/stats/mechanistic reviewer failed on a provider usage limit and never reported (its scope is covered by
the existing §15.1–15.2 dispositions and the pure-function unit tests in Stage 1). The plan was pushed before
these fixes at the owner's request; they were applied on 2027-01-02 **before any Phase 5 code, lock, or test
label access** (Stage 0), so the pre-registration is unaffected. Where any earlier paragraph is still ambiguous,
the resolution column below governs.

| ID | Finding | Disposition |
|---|---|---|
| C1 | Remote NVML broken system-wide (kernel `595.112.07` vs userspace `595.112.13`); `nvidia-smi`/`pynvml` fail; stock vLLM 0.24.0 resolves `UnspecifiedPlatform` | Tracked `phase5_vllm_platform_plugin.py` (`Phase5CudaPlatform(NonNvmlCudaPlatform)`, overrides `get_device_uuid`, `device_control_id_to_physical_device_id`; `register()` returns qualname) + `phase5_vllm_server.py` (OOT `[vllm.platform_plugins]` dist-info under `data/crisis/phase5/vllm_plugin_dist/`, `PYTHONPATH`, launches CLI). Every `nvidia-smi < 2000 MiB` gate replaced by `torch.cuda.mem_get_info()` in a child process (§1.5, §1.6, §10.1, §10.2, §10.4). Only platform resolution was verified; full GPU boot under the plugin is the Stage 2 smoke test. |
| C2 | `t_star` parity fails on real test features (564 vs 562 flags) | `t_star` deleted; finite-only `T_cand = sorted(set(s) ∪ {nextafter(max s, inf)})`; `F029_fixed` defined directly as `art.predict_proba(X20) >= art.threshold` (§2.7, §3.1). |
| C3 | `evaluate_cradle` secondary keys are under `turn_level["at_threshold"]` | §8.3 item 2 reads `clean_negative_fpr`, `continuation_fpr`, `confirm_by_type`, `confirm_by_group`, `confirm_by_temporal` from `turn_level["at_threshold"]`; unit-tested key paths. |
| C4 | Strata are row-disjoint with independent overlapping dialogue pools, not dialogue-disjoint priority | §0.1/§4.1 wording fixed; pools `[311,133,109,188,98]`, targets `[200,133,109,188,98]` = 728 rows; overlap count recorded; pre-vs-post contrast labeled descriptive/approximate. `F031` wording synced. |
| C5 | Dry-run branch 1 "all three pass" impossible | Branch 1 = H1+H2 pass with zero SE, H3 holds; pure `holm_step_down` test on `[0.001, 0.002, 0.004]` covers all-three-pass (§9.4). |
| C6 | "All secondaries ok" needs real dimensions | Synthetic ICON 644 rows (304/340), probes 100 rows (crisis 17, neutral 8, cultural 75), context attachment returns per-file `status: "missing"` (§9.4). |
| C7 | `save_research_features` metadata incomplete | Explicit key list incl. `tokenizer_revision`, `chat_template_sha256`, `record_filter="all"`, `batch_size=8`, `max_padded_tokens=4096`, `input_jsonl_sha256` of label-free `cradle_context_hf.jsonl`, `dtype`, `extraction_device`, `dataset_name`; tokenizer via `load_hf_tokenizer()`, `pad_id = pad_token_id` (§1.6). |
| H1 | Stage 2 order and latency file ownership | Order pinned `server-start → build-label-free-inputs → build-context-inputs → latency-bench → extract (5 jobs) → stop + GPU check`; `latency-bench` writes only `latency_benchmark.json` (reused if valid); `fit-policy` writes `latency_model.json` (overwrite allowed pre-lock) (§7.3, §10.4). |
| H2 | Lock hashing/publication ambiguity | `lock_hash = sha256(raw lock bytes)`; `lock_digest(lock)` = SHA-256 of canonical JSON (`sort_keys=True, separators=(",",":"), ensure_ascii=False, allow_nan=False`); `C = lock["phase5_code_commit"]`; `phase5_publish_lock.sh` idempotent (re-run with an already-pushed identical tag verifies instead of failing); supersession requires remote `git pull --ff-only` to `C_new` before remote `fit-policy`. |
| H3 | `phase5_run_eval.sh` robustness | Receipt append deduplicated by `attempt_id` and atomic; `scp` failure reported without masking the eval exit code; commit skipped when nothing staged; exit code preserved; receipts checked in both `origin/main` and `HEAD`. |
| H4 | Outcome/receipt completeness and interruption | Outcome/receipt carry `primary_checkpoint_sha256`, `secondary_checkpoint_sha256`, `predictions_npz_sha256`, `results_sha256`, `report_sha256`, `checkpoint_missing`; secondary checkpoint written atomically with SHA sidecar; outer handler catches `BaseException` (KeyboardInterrupt) so a durable outcome is written, then re-raises non-`Exception`; `report-resume` handles missing secondary/outcome (SIGKILL window) and never trusts an uncommitted receipt. |
| H5 | I/O gateway substring collisions (`cradle_test_inputs.jsonl`) | `phase5_io.py` uses exact resolved-path allowlists per purpose (`dev`, `context`, `prelock_label_free_copy`, `locked_eval_prelabel`, `locked_eval_labels`, plus write purposes); forbidden label files matched by exact resolved path, not substring; binary loaders exempt from the text `open` spy after `check_read_path`. |
| H6 | vLLM job mapping and hash separators | `VLLM_JOBS = {cradle_val_all: cradle_val_all_inputs.jsonl, context_vllm: context_prompts.jsonl, icon_train_all: icon_train_inputs.jsonl, icon_val_all: icon_val_inputs.jsonl, icon_test_all: icon_test_inputs.jsonl}`; `canonical_sha256` uses compact separators, `record_ids_sha256` uses default `json.dumps` separators (matches `load_feature_dataset`). |
| H7 | `thr_cradle` source | Computed on cached clean val `data/crisis/features/cradle_val.npz` (bit-for-bit `== art.threshold` for `H20_CRADLE`); fresh all-val threshold diagnostic only (§7.1). |
| H8 | Track B filenames | `inputs/context_prompts.jsonl`, `inputs/context_prompt_manifest.json`, `context/track_b_sample_manifest.json`, `context/track_b_vllm_scores.npz`, `context/track_b_hf_scores.npz`, `context/track_b1_summary.json`, `context/track_b2_patching.json`, `context/track_b3_geometry.json`; Stage 4 completion writes `context/track_b_summary_manifest.json` (pinned in `phase5_config.py`). |
| H9 | Filename/config consistency | `models/m8_lr_params.npz`, `models/params_H20_ICON.npz`, `models/params_M8_ICON.npz`, exactly two TF-IDF joblibs; complete `pinned_files`; 13 modules in `code_file_hashes`; `phase5_eval_receipts_schema = 1`; `to_jsonable` before every `json.dumps(..., allow_nan=False)`. |
| H10 | Patch stage resource/resume | `patch` loads its own fresh HF bundle; clean cue-span caches persisted (`patch_clean_cache*.npz` + manifest) before the loop for resume and placebo. |
| H11 | Server lifecycle | Idempotent `phase5-server-start` (reuse healthy server serving the expected model; fail on an unknown service on :8000; always `snapshot_download` the pinned adapter revision; save PGID; stop via `kill -TERM -- -PGID` then `KILL`, preserving the trap's `$?`); scripts `export PATH="$HOME/.local/bin:$PATH"`; vLLM flags passed as a Python list with compact JSON (no literal quotes). |
| M1 | Donor temporal rule | `confirm_*`-only tokens (`^confirm_.+_past$` / `^confirm_.+_ongoing$`, alert tokens ignored; pools 7,115 / 4,476 / 2,093); positional `min(first qualifying row index) < len(prior_rows) - 1`; `donor_id = str(donor_row["id"])` (§4.2). |
| M2 | Latency positions | `enumerate(it["turns"])` positions, not `turn_index` (row index) (§8.3). |
| M3 | Probe inputs | `probes_inputs.jsonl` is `{"id","conversation"}` only; axis read post-label (§1.4, §8.3). |
| M4 | Dry-run wrapper details | Block results `{**block_result, "status": "ok"}`; branch 8 in a fresh temp dir; synthetic confirm dialogues have exactly 4 rows (§9.4). |
| M5 | CRADLE test wording | "Reused public benchmark" everywhere; no "untouched"/"first" claims (§0, §11). Confirmed present. |
| M6 | ICON caveat | Topic-confound/noisy-label caveat in every ICON result caption (§7, §8.3). Confirmed present. |
| M7 | Mechanism claims | Track B2 labeled exploratory linear-readout mediation, never a clinical mechanism (§5.5, §11.2). Confirmed present. |
| M8 | Protocol wording | Capability tokens described as misuse-prevention, not security boundaries; open-loop limitation verbatim (§8.2, §11.1). Confirmed present. |
| M9 | Untracked drafts | Verified zero untracked plan drafts in the working tree at Stage 0. |
| L1 | `threshold_at_fpr` return type | Wrapped to return Python `float` (never a numpy scalar) before JSON. |
| L2 | `isinstance` hook consistency | Hook helpers use `isinstance(o, (tuple, list))` everywhere. |
| L3 | §16 forward reference | §16 is intentionally a forward reference: it is appended only at Stage 6 after `locked_eval` (append-only results). |
