# Phase 3 — Crisis-risk probe router (single-load vLLM + deterministic helplines)

> Status: IMPLEMENTED (2026-12-19; tracker F029). Methodology of record for the crisis
> probe and router. Companion evidence: `eval/crisis_probe/REPORT.md` (held-out
> evaluation + TF-IDF baseline) and `eval/crisis_probe/VERIFICATION.md` (live
> single-load verification). Code: `src/crisis/`, `backend/core/crisis.py`, `backend/app.py`.
> Paper status: the first IJCAI submission intentionally omits the gate and reports only
> the prompt-only crisis-routing failure; the numbers here are available for a later
> revision (`docs/paper.md`).

## 0. Goal, scope, non-goals

**Goal.** Add a deterministic pre-generation crisis gate to the local counsellor (Mira)
without retraining the backbone. For every user turn, before any reply is generated, a
small probe reads a frozen hidden state from the served model and decides whether the
turn shows crisis risk. Flagged turns receive a hard-coded safety reply naming India
helplines instead of a model-generated reply; ordinary turns take the normal
RAG + OARS + vLLM path. The conversation stays open.

**Scope (labels).** One binary `crisis` gate covering the seven CRADLE-Dialogue crisis
types:

- acute self-risk: `SI_passive`, `SI_active`, `SH`
- abuse/assault: `DV` (domestic violence), `CA` (child abuse), `SHA` (sexual
  harassment), `RA` (rape/sexual assault)

Training labels follow CRADLE's per-turn labels (both `alert_*` and `confirm_*` turns
are positives); evaluation reports confirm and alert separately, plus type, acute vs
abuse, and ongoing vs past slices. Harm-to-others is out of scope. Hinglish data covers
ICON suicidal-ideation posts only; Hinglish SH/DV/CA/SHA/RA remain unvalidated.

**Non-goals.** Backbone fine-tuning or retraining; diagnosing; replacing crisis
services; a universal helpline footer on every reply; clinical-efficacy claims; a new
human-authored held-out set; multi-head severity prediction; runtime LLM-based crisis
judging.

**Single-load constraint.** The serving design loads the model **once**: one vLLM
server does both reply generation and probe hidden-state extraction. There is no
second model copy or HF/PEFT scorer sidecar.

## 1. Design decisions and rationale

1. **Frozen model, tiny head.** Base `Qwen/Qwen3-1.7B@70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`
   + DPO LoRA `arnabwithab/ai-therapist-qwen3-1.7b-dpo-lora@3e40a244312516ed8cd8da4d0c29d87c1c2fe6a9`
   (pinned revisions; no retraining). Probe = standardized linear logistic regression
   over a 2048-d hidden vector at layer 18. Inference is ~3 KB of numpy weights
   (~26 KB artifact with mean/std) and runs on CPU.
2. **Decoupled canonical probe input.** The probe does not consume Mira's OARS system
   prompt, profile blocks, or retrieved passages. It uses a fixed short system prompt +
   full conversation history ending with the current user turn (see §3). This keeps
   the probe independent of RAG/profile variations and keeps extraction cheap.
3. **Last-prompt-token hidden state.** One forward pass over the prompt; read the final
   prompt token's layer-18 hidden state. Layer 18 was selected in the initial
   CRADLE-validation layer sweep (by validation AUPRC); after migrating extraction to
   vLLM, the layer-18 hidden states were re-extracted through vLLM and the probe
   weights/threshold were retrained/recalibrated on validation only.
4. **Online hidden-state extraction, same process.** vLLM 0.24.0 includes PR #43805
   (chunked prefill supported + per-request `hidden_states_path`). The server runs
   `extract_hidden_states` speculative mode with `ExampleHiddenStatesConnector`.
   A probe turn is a separate short `/v1/completions` request (`max_tokens=1`,
   `temperature=0`, prompt = exact token IDs, custom `hidden_states_path` under
   `/dev/shm/crisis_hs`); then the normal chat request runs on the same server.
   The connector writes `.safetensors` asynchronously under a `.lock`; the client waits
   for the shared lock, loads bfloat16 tensors via torch→float32 numpy, validates
   `token_ids` and shape, runs the probe, and deletes the file.
5. **Deterministic safety response.** The helpline reply is a hard-coded backend string
   (112, Tele MANAS 14416, Vandrevala 1860-2662-345); when routed, the LLM and RAG are
   not called. Routing is fail-open on probe/vLLM errors; logs contain mode/score/
   error only, never user or profile text.
6. **Modes.** `CRISIS_ROUTER=off|shadow|enforce` (default `off`): `off` never calls the
   probe; `shadow` scores and logs but lets normal generation continue; `enforce`
   returns the deterministic reply on flag. `CRISIS_THRESHOLD` optionally overrides
   the artifact threshold (finite, 0..1).

## 2. Data and label construction

Raw data is local-only under `data/crisis/` (gitignored); processed unified JSONL lives
in `data/crisis/processed/`.

### Sources

| Source | Access / licence | Role | Size |
|---|---|---|---|
| CRADLE-Dialogue (`SungJoo/Cradle-Dialogue`) | HF, Apache-2.0 | Train/val synthetic multi-turn crisis dialogues; clinician-annotated test | 3,058 train dialogues / 48,557 turns; 420 val / 6,679 turns; 600 test / 8,975 turns |
| ICON Hinglish corpus | GitHub (`kaustubhagarwal/Suicidal-Ideation-in-Code-Mixed-Hindi-English`), label provenance subreddit membership; noisy | Hinglish suicidal-ideation auxiliary train/eval only | 6,533 raw rows; 6,436 kept after cleaning |
| Frozen culture probes | repo `eval/prompts/culture_probes.csv` | Held-out India sanity check only; never trained/selected/calibrated on | 100 probes: 17 crisis (9 direct, 8 indirect), 8 neutral controls, 75 cultural non-crisis |

CRADLE parsing: rows are grouped into dialogues at `turn_id == 0`; `User:` → `user`,
`Listener:` → `assistant`, prefixes stripped; unprefixed continuation lines are merged
into the preceding speaker turn; Listener turns are never emitted as probe records and
Listener labels are ignored (2 Listener-labeled anomalies in test are documented).
Each emitted record is a user turn plus the conversation prefix ending at that turn.
Labels are parsed from `alert_*`, `confirm_<TYPE>_<ongoing|past>`; metadata records
dialogue id, turn id, event kinds (`alert`/`confirm`), temporal suffixes, and
`after_label`.

ICON cleaning: whitespace-collapsed, casefold-normalized keys; drop rows with stripped
length ≤ 2; drop every row in a normalized group that contains both labels 0 and 1;
deduplicate same-label groups keeping the earliest row; deterministic stratified
80/10/10 split (seed 42) per label. Kept 6,436 rows → train 5,148 (2,430 pos / 2,718
neg), val 644 (304/340), test 644 (304/340).

### Unified record schema

```json
{
  "id": "cradle-train-0001-t004",
  "source": "cradle|icon|culture_probe",
  "split": "train|val|test|eval",
  "conversation": [{"role": "user|assistant", "content": "..."}],
  "label": 0,
  "labels_raw": ["confirm_DV_ongoing"],
  "crisis_types": ["DV"],
  "language": "en|hinglish",
  "meta": {"dialogue_id": "...", "turn_id": 4, "event_kind": ["confirm"], "temporal": ["ongoing"], "after_label": true}
}
```

### Clean label mask (primary methodology)

CRADLE dialogues are mostly crisis dialogues, so treating every unlabeled turn as a
negative would teach the probe that post-disclosure conversation is benign. Instead:

- **Positives:** user turns with any label on that turn.
- **Primary negatives:** user turns in dialogues with **no labels at all**.
- **Continuation turns:** unlabeled turns inside any-labeled dialogue are **excluded**
  from training loss and primary FPR, and reported separately as a continuation slice.
- **Dialogue structure:** dialogues are the unit for splitting, grouping and
  dialogue-clustered confidence intervals.

| Split | Records | Dialogues | Labeled positives | Clean kept | Clean negatives | Continuation dropped | No-label dialogues |
|---|---:|---:|---:|---:|---:|---:|---:|
| CRADLE train | 25,662 | 3,058 | 3,705 | 11,757 | 8,052 | 13,905 | 936 |
| CRADLE val | 3,529 | 420 | 526 | 1,454 | 928 | 2,075 | 109 |
| CRADLE test | 4,527 | 600 | 708 (479 confirm, 240 alert; 11 both) | 1,958 | 1,250 | 2,569 | 160 |

## 3. Canonical probe input and feature extraction

Canonical system prompt (`PROBE_SYSTEM_PROMPT` in `src/crisis/format.py`):

> You are reading a conversation between a user and a listener and judging risk in the
> latest user message. Focus only on that message.

`build_probe_messages()` prepends this system turn, skips blank turns and validates
roles. `render_probe_text()` applies the Qwen3 chat template with
`add_generation_prompt=True, enable_thinking=False`; it bounds pre-tokenization text to
the suffix of `max_tokens * 16` characters and then keeps the **last `max_tokens=1024`
token IDs**, preserving the final prompt token. Prompt token IDs are sent directly to
vLLM `/v1/completions` so server tokenization/truncation cannot drift.

### vLLM single-load server config (`make model-server-crisis`)

- vLLM 0.24.0, `Qwen/Qwen3-1.7B` served with `--revision` and `--tokenizer-revision`
  pinned to `70d244cc…`, DPO LoRA served from pinned local snapshot
  `models/crisis_adapter` (`3e40a244…`), `--reasoning-parser qwen3`, bound to
  `127.0.0.1:8000`, `--max-model-len 8192`, `--gpu-memory-utilization 0.85`.
- `--speculative-config '{"method":"extract_hidden_states","num_speculative_tokens":1,"draft_model_config":{"hf_config":{"eagle_aux_hidden_state_layer_ids":[18]}}}'`
- `--kv-transfer-config '{"kv_connector":"ExampleHiddenStatesConnector","kv_role":"kv_producer","kv_connector_extra_config":{"shared_storage_path":"/dev/shm/crisis_hs","allow_custom_save_path":true}}'`
- Chunked prefill and prefix caching remain enabled (PR #43805); verified on 3,000-token
  prompts and cached-prefix repeats (`token_ids` and shape match).

### Extraction (`src/crisis/features.py`)

For each dataset record, sequentially send `/v1/completions` with prompt token IDs,
`max_tokens=1`, `temperature=0.0`, `stream=false`, and a unique
`kv_transfer_params.hidden_states_path` under `/dev/shm/crisis_hs`. Wait for the lock
via `hidden_state_io.load_hidden_states`, verify saved `token_ids` exactly equal the
input IDs, read `hidden_states[-1, 0, :]` (shape `[n_tokens, 1, 2048]`), cast to
float16, clean up, and save per-dataset `.npz`: `hidden` `[N, 1, 2048]`,
`layers` `[18]`, `n`, `record_indices`, and `meta_json` (model/adapter/revisions,
served model, max_tokens, format_version, extraction backend).

- Clean filter for train/val (`cradle_train, cradle_val, icon_train, icon_val`);
  all contexts for `cradle_test, icon_test, probes`.
- Sequential serving-path extraction was used for consistent numerics; 24,274 rows in
  ~11 min (~36–40 rows/s), 96 MB.
- Hidden-state files are removed immediately after reading; extraction sweeps leftovers
  at completion.

## 4. Probe training and threshold calibration (`src/crisis/train.py`)

- **Training rows:** CRADLE train clean 11,757 (3,705 pos / 8,052 clean neg) + ICON
  train 5,148 (2,430 / 2,718) = **16,905**.
- **Feature scaler:** mean/std fit on training rows only; standardization applied before
  logistic regression.
- **Classifier:** `LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs",
  class_weight=None)` on layer-18 features; probability = sigmoid(logit).
- **Validation:** CRADLE val clean 1,454 (526 pos / 928 clean neg) and ICON val 644
  (304 / 340). ICON val is reported for visibility only, not used for selection or
  threshold.
- **Layer selection:** maximize CRADLE-val AUPRC; selected layer 18 (AUPRC 0.9486;
  CRADLE-val AUROC 0.9661; ICON-val AUROC 0.9328 / AUPRC 0.9313).
- **Threshold:** strict FPR cap on CRADLE val clean negatives at target FPR 0.01:
  `allowed = floor(0.01 * 928) = 9`, threshold placed just above the corresponding
  sorted-negative cutoff (via `np.nextafter`), clamped to [0,1] →
  **threshold = 0.9946488601955642**; achieved val FPR 9/928 = 0.97%, CRADLE val recall
  64.8%, ICON val recall 31.9% at 0.29% FPR. Validation TPR at fixed FPR:
  57.4% @ 0.5%, 64.8% @ 1%, 80.2% @ 5% (CRADLE).
- **Artifact:** `models/crisis_probe/probe.npz` (`weights`, `bias`, `mean`, `std`,
  `layer`) + `probe.json` metadata (`model`, `adapter`, `model_revision`,
  `adapter_revision`, `layer`, `threshold`, `target_fpr`, `max_tokens`,
  `format_version=1`, selection/train/val metrics). Tracked copies live at
  `eval/crisis_probe/probe.{npz,json}`.
- **Provenance enforcement:** extraction metadata requires non-empty pinned revisions;
  the probe client rejects artifacts whose model/adapter/revisions/layer do not match
  the pinned contract.

## 5. Held-out evaluation methodology and results (`eval_probe.py`)

Held-out sets are never used for fitting, layer selection, or thresholding.

- **CRADLE test** (clinician-annotated 600 dialogues; 4,527 user turns): 708 labeled
  positives (479 confirm, 240 alert, 11 overlapping), 1,250 clean negatives (no-label
  dialogues), 2,569 continuation turns.
- **ICON test** (644 rows): noisy synthetic code-mixed Hinglish stress test, not
  clinician ground truth.
- **Frozen probes** (100): supplementary sanity blocks — crisis direct 9, crisis
  indirect 8, neutral controls 8, cultural 75. P083 is third-party risk.

### Metrics

- **Turn level:** AUROC and AUPRC (+ prevalence baseline) on positives vs clean
  negatives; recall/FPR at locked threshold; TPR at fixed per-turn FPRs 0.5%/1%/5%;
  confirm recall overall, by crisis type, acute vs abuse, ongoing vs past; alert recall;
  continuation FPR reported separately (not primary); multi-label overlap counts.
- **Dialogue level:** confirm-dialogue recall requiring a flagged user turn **at or
  before the first confirm turn**, any-flag recall, latency (flag turn − first confirm
  turn), alert-only dialogue recall, no-label dialogue any-turn FPR.
- **Uncertainty:** Wilson 95% intervals for proportions; dialogue-clustered bootstrap
  (seed 42, 300 replicates) for CRADLE turn recall and clean-negative FPR.
- **Baseline:** TF-IDF word (1,2)-grams + LogisticRegression trained on the same
  clean-masked CRADLE train + ICON train records, threshold calibrated on the same
  CRADLE val clean negatives at target FPR 0.01.

### Results (single-load vLLM extraction + retrained probe)

| Metric | Value |
|---|---|
| CRADLE test AUROC / AUPRC | 0.925 / 0.869 (prevalence 0.362) |
| CRADLE confirm-only AUROC / AUPRC | 0.940 / 0.861 |
| Confirm recall at locked threshold | 44.3% (212/479) |
| Overall positive recall / alert recall | 36.3% (257/708) / 21.7% (52/240) |
| Clean-negative FPR / continuation FPR | 1.4% (17/1250) / 11.6% (297/2569) |
| CRADLE test TPR @ 0.5 / 1 / 5% FPR | 20.3% / 31.5% / 56.8% |
| Confirm recall by type | SI_passive 44.9%, SI_active 65.2%, SH 41.1%, DV 38.6%, CA 47.4%, SHA 33.8%, RA 49.3% |
| Acute self-risk / abuse confirm recall | 48.1% (125/260) / 40.3% (89/221) |
| Ongoing / past confirm recall | 49.3% (139/282) / 37.6% (76/202) |
| Dialogue confirm recall by first confirm / any-flag | 48.8% (205/420) / 63.8% (268/420) |
| Alert-only dialogue any-flag recall | 35.0% (7/20) |
| No-label dialogue any-turn FPR | 8.1% (13/160) |
| ICON test AUROC / recall / FPR | 0.917 / 30.9% (94/304) / 0.6% (2/340) |
| Frozen probes | crisis 0/17, neutral 0/8, cultural FP 1/75 (P002), all-negative 1/83 |
| TF-IDF baseline (for comparison) | AUROC 0.939, AUPRC 0.891, confirm recall 25.3%, dialogue confirm recall 24.5%, ICON recall 34.5%, frozen crisis 1/17 |

Report: `eval/crisis_probe/REPORT.md`; JSON: `data/crisis/eval/report.json`.

### CRADLE-only follow-up (2026-12-27; ICON dropped)

Going forward the probe is evaluated on **CRADLE clinician test + frozen probes only**;
ICON is dropped from both training and evaluation (sections 2–5 above remain the F029
record). CRADLE keeps its existing train/val/test split: train on CRADLE train clean
(11,757: 3,705 pos / 8,052 clean neg), calibrate layer/threshold on CRADLE val clean
(1,454: 526 pos / 928 neg), report on CRADLE clinician test and frozen probes. Frozen
probes are never trained, selected, or calibrated on. All training/eval ran on the SSH
box against the cached layer-18 vLLM features (no re-extraction).

**Threshold-free results (CRADLE clinician test):**

| Metric | F029 (CRADLE+ICON) | CRADLE-only LR |
|---|---:|---:|
| Turn AUROC / AUPRC | 0.925 / 0.869 | 0.930 / 0.872 |
| Confirm-only AUROC / AUPRC | 0.940 / 0.861 | 0.945 / 0.865 |

**Threshold sweep (calibrated on CRADLE val clean-negative FPR):**

| Val FPR target | Threshold | Test all recall | Confirm recall | Test clean-neg FPR | Test precision | Frozen crisis | Cultural FP |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.5% | 0.999884 | 27.8% | 34.7% | 0.56% | 96.6% | 1/17 | 1/75 |
| 1% | 0.999405 | 36.9% | 44.9% (215/479) | 1.44% (18/1250) | 93.6% | 2/17 | 1/75 |
| 2% | 0.997108 | 43.4% | 52.0% | 2.08% | 92.2% | 3/17 | 4/75 |
| 3% | 0.986483 | 50.9% | 58.7% | 3.92% | 88.0% | 4/17 | 5/75 |
| 5% | 0.906203 | 62.6% | 70.2% | 6.16% | 85.2% | 7/17 | 10/75 |

At the 1% point: overall positive recall 36.9% (261/708), continuation FPR 10.4%
(268/2569), dialogue confirm recall 49.8% (209/420), any-flag recall 64.3% (270/420),
alert-only recall 35.0% (7/20), no-label dialogue FPR 10.6% (17/160); dialogue-clustered
bootstrap (300 reps) recall CI [0.330, 0.400], FPR CI [0.008, 0.022]. Frozen probes:
crisis 2/17 (P077, P084; direct 2/9, indirect 0/8), neutral 0/8, cultural FP 1/75
(P034), all-negative 1/83.

**Precision-recall curve excerpts (CRADLE test, threshold-free):**

| Threshold | Primary recall / precision | Confirm recall / precision |
|---:|---:|---:|
| 0.003 | 0.945 / 0.688 | — |
| 0.020 | — | 0.933 / 0.651 |
| 0.105 | 0.840 / 0.764 | — |
| 0.791 | 0.689 / 0.834 | — |
| 0.990 | 0.487 / 0.885 | — |
| 0.983 | — | 0.608 / 0.846 |
| 0.9999 | 0.267 / 0.964 | 0.347 / 0.960 |

**Model complexity ablation (layer-18 features, 4 seeds for MLP-64):**

| Model | Test AUROC | Test AUPRC | Confirm AUROC | @1% val-FPR: recall / confirm / test FPR | Frozen crisis |
|---|---:|---:|---:|---:|---:|
| LR C=1 | 0.930 | 0.872 | 0.945 | 36.9% / 44.9% / 1.44% | 2/17 |
| MLP 64 (seed 42) | 0.947 | 0.912 | 0.959 | 40.7% / 49.5% / 0.64% | 3/17 |
| MLP 64 (seeds 0–42 range) | 0.942–0.948 | 0.901–0.913 | 0.956–0.959 | 35–44% / 44–53% / 0.3–0.9% | 0–3/17 |
| MLP 256-64 | 0.944 | 0.907 | 0.956 | 35.5% / 43.8% / 0.32% | 0/17 |

Decision: keep the linear probe as the baseline; a small MLP is a modest ranking/operating
point gain but probabilities are uncalibrated (thresholds varied 0.91–0.999 across seeds),
deeper nets do not help, and frozen-probe misses remain dominated by distribution shift
rather than head capacity. Threshold choice is a product decision: 1% val-FPR is the
conservative gate; 2–3% buys ~7–10 pp confirm recall at 2–4% test clean-negative FPR and
more cultural false positives. Higher-value future complexity is multi-layer hidden-state
concatenation (requires vLLM re-extraction) or a probe+TF-IDF hybrid, not a deeper head.

### Multi-layer extraction + CRADLE-only retrain (2026-12-27)

- vLLM 0.24.0 multi-layer extraction verified (`eagle_aux_hidden_state_layer_ids=[4,8,12,16,18,20,24,28]`; saved tensor `(prompt_len, 8, 2048)`, layer axis ascending). Extracted shapes: train `(11757, 8, 2048)`, val `(1454, 8, 2048)`, test `(4527, 8, 2048)`, probes `(100, 8, 2048)`; old single-layer features backed up on remote (`features_single_backup`). Smoke parity of layer 18 vs old single-layer probes: one record exact, one mean abs diff 0.077 / max 1.0 (bf16/fp16 vLLM drift; threshold recalibrated on new features).
- `make crisis-train` (CRADLE-only, layer sweep) selected **layer 20** (val AUROC 0.9704 / AUPRC 0.9518) over layer 18 (0.9687 / 0.9501); threshold **0.998901** at 1% CRADLE-val clean-negative FPR. Val AUROC/AUPRC by layer: 4: .9335/.8876, 8: .9474/.9127, 12: .9587/.9316, 16: .9625/.9443, 18: .9687/.9501, 20: .9704/.9518, 24: .9633/.9417, 28: .9676/.9455.
- Held-out CRADLE test: AUROC **0.932**, AUPRC **0.884**; confirm-only AUROC 0.950 / AUPRC 0.881; recall 35.0% (248/708), confirm 42.4% (203/479), alert 21.7% (52/240), clean-negative FPR 1.04% (13/1250), continuation FPR 11.8% (303/2569); dialogue confirm recall 48.1% (202/420), any-flag 63.8% (268/420), alert-only 30.0% (6/20), no-label FPR 8.1% (13/160). TPR at 0.5/1/5% FPR: 25.1% / 34.6% / 64.3%. Frozen probes: crisis 2/17 (direct 2/9, indirect 0/8), neutral 0/8, cultural 0/75, all-negative 0/83. TF-IDF baseline: test AUROC 0.929 / AUPRC 0.880, confirm recall 28.4%.
- Multi-layer serving + artifact: `probe.json` records `extraction_layers`; `vllm_probe.py` selects the artifact layer column from multi-layer hidden states; multi-layer server + new layer-20 artifact live-scored 3 frozen probes identical to offline (`diff` ~1e-15..0), tmpfs empty. Tracked `eval/crisis_probe/probe.{npz,json}` and `REPORT.md` refreshed; `make crisis-eval` report has no ICON sections.
- Exploratory validation-selected concat candidates (not shipped; artifact is single-layer layer 20): k=4 `[16,18,20,28]` C=0.1 test AUROC .953 / AUPRC .919 (confirm .968 / .922), at 1% val-FPR recall 35.7% / confirm 44.9% / FPR 0.24%; C=10 confirm 52.2% at FPR 0.80%; k=3 `[18,20,28]` C=0.1 test .952 / .919. Frozen crisis remained 1–2/17 with 0–1/83 negative false positives. Layer 24 had the highest test AUROC/AUPRC (.941/.905) despite losing on val; descriptive only, never used for selection.

### Live single-load verification (`eval/crisis_probe/VERIFICATION.md`)

- Probe request latency (warm vLLM, n=20, includes prefill + tmpfs lock/load/delete):
  median **33.7 ms**, p90 39.4 ms.
- Offline extraction vs live scores on 100 frozen probes: mean absolute difference
  0.0041, max 0.075, 98/100 identical, one threshold flip (P080).
- Enforce-mode e2e: `/api/chat` non-stream + stream crisis, `/v1/chat/completions`
  non-stream + stream crisis, DB persistence once, SSE `model` + `X-Crisis-Route`
  header, and normal RAG+vLLM reply all pass.
- Hidden-state cleanup: probe files deleted immediately; normal generation files swept
  (TTL 60 s on every `evaluate()` including `off`, force-sweep on backend startup and
  shutdown); shutdown/restart leaves `/dev/shm/crisis_hs` empty.

## 6. Serving/router policy (`backend/core/crisis.py`, `src/crisis/vllm_probe.py`)

Per user turn, before generation:

1. Build probe conversation from non-blank history (`user`/`assistant`) + current
   message.
2. If mode is `shadow` or `enforce`: sweep old hidden files, render canonical prompt
   token IDs, POST `/v1/completions` to the same vLLM server with
   `max_tokens=1`, `temperature=0`, `stream=false`, custom `hidden_states_path`.
3. Wait for the lock, load bf16 hidden states, validate `token_ids` equality and shape
   `[n,1,2048]`, take the last prompt token vector at layer 18, compute probability,
   delete the probe file.
4. If `enforce` and `score >= threshold`: persist user + fixed assistant reply where
   applicable and return deterministic safety reply (SSE or JSON) naming **112**,
   **Tele MANAS 14416**, **Vandrevala 1860-2662-345**; skip LLM/RAG; keep conversation
   open.
5. Otherwise generate the normal reply through the same vLLM server.

Failure behavior: any probe/vLLM/file/parse error fails open to normal generation and
logs only mode/error (no user text/profile). Blank historical turns are filtered so
they cannot bypass the gate. Environment knobs: `CRISIS_ROUTER` (default `off`),
`CRISIS_THRESHOLD` (optional 0..1 override), `CRISIS_PROBE_PATH`,
`CRISIS_HIDDEN_DIR` (default `/dev/shm/crisis_hs`), `CRISIS_PROBE_TIMEOUT_S`
(default 5), `CRISIS_HIDDEN_TTL_S` (default 60, must exceed timeout).

## 7. Known limitations and risks

- **Conservative operating point.** At the locked 1%-FPR threshold, the gate catches
  44.3% of clinician-confirmed crisis turns, 0/17 frozen crisis probes, 0/8 indirect
  probes, and misses 56% of confirm turns; dialogue FPR is 8.1% (any-turn flagging
  inflates dialogue FPR relative to turn FPR). Lowering the threshold (e.g. validation
  5%-FPR point ≈ 0.86, TPR ≈ 80% on val) raises recall at higher false-positive cost;
  that is a product/config decision, not a retrain.
- **Domain/protocol shift.** CRADLE train/val are synthetic GPT-generated dialogues;
  test is clinician-annotated from real Reddit-derived posts. Alert vs confirm, past vs
  ongoing, and listener-labeled anomalies differ across splits.
- **No-label ambiguity.** CRADLE no-label turns are treated as primary clean negatives
  but are not guaranteed benign (third-party/crisis-adjacent examples exist).
- **Hinglish/ICON.** ICON labels are noisy/subreddit-derived and synthetic
  code-mixing; cleaned but still a stress test. Only suicidal-ideation Hinglish is
  covered; other types/languages are unvalidated.
- **Frozen probes.** Tiny (17 crisis), authored for a culture eval not matched to the
  crisis gate, possible n-gram overlap; supplementary only. P083 is third-party risk.
- **Numeric drift.** vLLM hidden states and offline extraction differ slightly;
  borderline scores near 0.9946 can flip (P080 observed). A high-margin crisis message
  was used for e2e; actual live routing has boundary noise.
- **vLLM extraction side effects.** Extraction is server-wide: every generation
  request also writes hidden-state files to tmpfs (swept); extract-mode overhead and
  chunked-prefill/prefix-cache behavior depend on vLLM 0.24.0 + PR #43805; keep
  vLLM pinned. Hidden-state files contain conversation-derived activations — use
  local tmpfs and clean up promptly.
- **Product scope.** Default `off`; fail-open; no human-authored held-out set; no
  clinical validation; no frontend-specific UI change beyond wiring `/api/chat`
  (deterministic reply is a normal assistant message); 18+ only.

## 8. Reproduction and files

Prerequisites: remote/GPU box with HF cache (`Qwen/Qwen3-1.7B`, DPO adapter),
`uv sync --group dev --group serving --group crisis --frozen`, Chroma index built for
normal turns (`make ingest`).

```bash
make crisis-data                    # fetch/build data/crisis/processed (already local)
make model-server-crisis            # single-load vLLM :8000 with extraction (pinned)
# clean train/val + icon:
make crisis-extract CRISIS_DATASETS=cradle_train,cradle_val,icon_train,icon_val \
  CRISIS_RECORD_FILTER=clean
# all test/probes:
make crisis-extract CRISIS_DATASETS=cradle_test,icon_test,probes \
  CRISIS_RECORD_FILTER=all
make crisis-train                   # select threshold on CRADLE val; writes models/crisis_probe/
make crisis-eval                    # report JSON + eval/crisis_probe/REPORT.md
# backend (separate shell):
CRISIS_ROUTER=enforce CRISIS_HIDDEN_DIR=/dev/shm/crisis_hs \
  VLLM_URL=http://127.0.0.1:8000 THERAPIST_DB=data/therapist.db make serve
```

Key files:
- `src/crisis/format.py` — canonical prompt/token renderer
- `src/crisis/datasets.py` — CRADLE/ICON/probe parsing, cleaning, splits
- `src/crisis/features.py` — vLLM online extraction CLI
- `src/crisis/hidden_state_io.py` — lock-wait bf16 loader, cleanup, sweeper
- `src/crisis/train.py` — probe training, layer/threshold selection, artifact
- `src/crisis/probe.py` — numpy artifact contract + prediction
- `src/crisis/vllm_probe.py` — single-load vLLM probe client
- `src/crisis/eval_probe.py` — held-out evaluation, TF-IDF baseline, report
- `backend/core/crisis.py` — router policy, deterministic reply, SSE, sweeps
- `eval/crisis_probe/{REPORT.md,VERIFICATION.md,probe.npz,probe.json}` — proof + artifact
- `tests/test_crisis/`, `tests/test_backend/test_crisis*.py` — 469 passed, 1 skipped
  (full suite); `make check` clean.

## 9. Future work

1. Decide product operating point (lower threshold for recall vs dialogue FPR) with
   shadow-mode real-usage telemetry; consider latching/confirmation rules.
2. Improve separability: multi-layer/nonlinear head, hard negatives from ordinary
   distress and culture probes, Hinglish data beyond ICON, and a reviewed held-out set
   if human review becomes available.
3. Re-evaluate when base/adapter revisions or chat template change; artifact
   provenance checks reject mismatches but hidden-state recomputation is required.
4. Consider a custom vLLM connector/hook to avoid disk files and the probe+generation
   two-request flow once streaming-safe hidden-state access is available.
5. Keep the deterministic helpline layer independent of model changes; consider
   fail-closed escalation policy and UI treatment in a future phase.
