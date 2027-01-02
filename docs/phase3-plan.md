# Phase 3 — Crisis-risk probe router (single-load vLLM + deterministic helplines)

> Status: IMPLEMENTED (2026-12-19; CRADLE-only multi-layer update 2026-12-27; tracker
> F029). Methodology of record for the crisis probe and router. Current pipeline:
> single-load vLLM 0.24.0 multi-layer hidden-state extraction
> (`extraction_layers=[4,8,12,16,18,20,24,28]`), CRADLE-only linear probe selecting
> layer 20 (threshold 0.998901 at 1% validation clean-negative FPR). Companion evidence:
> `eval/crisis_probe/REPORT.md` (held-out evaluation + TF-IDF baseline) and
> `eval/crisis_probe/VERIFICATION.md` (historical single-layer live/e2e verification;
> see §5/§10). Code: `src/crisis/`, `backend/core/crisis.py`, `backend/app.py`.
> Paper status: the first IJCAI submission intentionally omits the gate and reports only
> the prompt-only crisis-routing failure; the numbers here are available for a later
> revision (`docs/paper.md`).
>
> Cross-references (2027-01-02): Phase 4 layer-wise follow-up completed in `docs/phase4-plan.md` (F030 —
> single-layer selection saturated at layer 20, candidate 1 equals baseline; F029 unchanged). Phase 5
> offline computational follow-up pre-registered in `docs/phase5-plan.md` (F031).
>
> **Helpline safety note (flagged 2027-01-02, F029 frozen code/text not changed):** F029's `CRISIS_REPLY`
> in `backend/core/crisis.py` names Vandrevala `1860-2662-345`, whereas Vandrevala Foundation's official
> pages checked 2027-01-02 list **`+91 9999 666 555`** (24×7 call/WhatsApp; matching `README.md`) and do not
> list `1860-2662-345`. Tele MANAS `14416` is verified current official (PIB PRID 2356407). Updating the
> production reply requires an explicit user-approved change outside frozen Phase 3–5 records.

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
abuse, and ongoing vs past slices. Harm-to-others is out of scope. Training and
evaluation are CRADLE + frozen probes only; ICON Hinglish was dropped on 2026-12-27
(historical record in §10), so Hinglish is unvalidated.

**Non-goals.** Backbone fine-tuning or retraining; diagnosing; replacing crisis
services; a universal helpline footer on every reply; clinical-efficacy claims; a new
human-authored held-out set; multi-head severity prediction; runtime LLM-based crisis
judging; multi-layer concat serving (exploratory only, §5).

**Single-load constraint.** The serving design loads the model **once**: one vLLM
server does both reply generation and probe hidden-state extraction. There is no
second model copy or HF/PEFT scorer sidecar.

## 1. Design decisions and rationale

1. **Frozen model, tiny head.** Base `Qwen/Qwen3-1.7B@70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`
   + DPO LoRA `arnabwithab/ai-therapist-qwen3-1.7b-dpo-lora@3e40a244312516ed8cd8da4d0c29d87c1c2fe6a9`
   (pinned revisions; no retraining). Probe = standardized linear logistic regression
   over a 2048-d hidden vector at **layer 20** (selected on CRADLE validation by
   AUPRC; layer 18 was the prior single-layer choice). Inference is ~3 KB of numpy
   weights (~26 KB artifact with mean/std) and runs on CPU.
2. **Decoupled canonical probe input.** The probe does not consume Mira's OARS system
   prompt, profile blocks, or retrieved passages. It uses a fixed short system prompt +
   full conversation history ending with the current user turn (see §3). This keeps
   the probe independent of RAG/profile variations and keeps extraction cheap.
3. **Last-prompt-token multi-layer hidden state.** One forward pass over the prompt;
   read the final prompt token's hidden states for
   `extraction_layers=[4,8,12,16,18,20,24,28]`. vLLM returns the layer axis in
   **ascending model-layer order** (0 = embedding output, 1..28 = residual after decoder
   layer k, before final RMSNorm). Layer 20 was selected by CRADLE-validation AUPRC
   (0.9518 vs 0.9501 for layer 18); the probe operates on that one layer column.
4. **Online hidden-state extraction, same process.** vLLM 0.24.0 includes PR #43805
   (chunked prefill supported + per-request `hidden_states_path`). The server runs
   `extract_hidden_states` speculative mode with `ExampleHiddenStatesConnector` and
   `eagle_aux_hidden_state_layer_ids=[4,8,12,16,18,20,24,28]`.
   A probe turn is a separate short `/v1/completions` request (`max_tokens=1`,
   `temperature=0`, prompt = exact token IDs, custom `hidden_states_path` under
   `/dev/shm/crisis_hs`); then the normal chat request runs on the same server.
   The connector writes `.safetensors` asynchronously under a `.lock`; the client waits
   for the shared lock, loads bfloat16 tensors via torch→float32 numpy, validates
   `token_ids` and shape `(n_tokens, L, 2048)`, selects the artifact layer column,
   runs the probe, and deletes the file.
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
| Frozen culture probes | repo `eval/prompts/culture_probes.csv` | Held-out India sanity check only; never trained/selected/calibrated on | 100 probes: 17 crisis (9 direct, 8 indirect), 8 neutral controls, 75 cultural non-crisis |

ICON Hinglish was dropped from datasets, training, evaluation, and reports on
2026-12-27; its historical description and numbers are in §10.1–§10.2.

CRADLE parsing: rows are grouped into dialogues at `turn_id == 0`; `User:` → `user`,
`Listener:` → `assistant`, prefixes stripped; unprefixed continuation lines are merged
into the preceding speaker turn; Listener turns are never emitted as probe records and
Listener labels are ignored (2 Listener-labeled anomalies in test are documented).
Each emitted record is a user turn plus the conversation prefix ending at that turn.
Labels are parsed from `alert_*`, `confirm_<TYPE>_<ongoing|past>`; metadata records
dialogue id, turn id, event kinds (`alert`/`confirm`), temporal suffixes, and
`after_label`.

### Unified record schema

```json
{
  "id": "cradle-train-0001-t004",
  "source": "cradle|culture_probe",
  "split": "train|val|test|eval",
  "conversation": [{"role": "user|assistant", "content": "..."}],
  "label": 0,
  "labels_raw": ["confirm_DV_ongoing"],
  "crisis_types": ["DV"],
  "language": "en",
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
- `--speculative-config '{"method":"extract_hidden_states","num_speculative_tokens":1,"draft_model_config":{"hf_config":{"eagle_aux_hidden_state_layer_ids":[4,8,12,16,18,20,24,28]}}}'`
  (Makefile default `CRISIS_LAYERS=4,8,12,16,18,20,24,28`).
- `--kv-transfer-config '{"kv_connector":"ExampleHiddenStatesConnector","kv_role":"kv_producer","kv_connector_extra_config":{"shared_storage_path":"/dev/shm/crisis_hs","allow_custom_save_path":true}}'`
- Chunked prefill and prefix caching remain enabled (PR #43805); verified on 3,000-token
  prompts and cached-prefix repeats (`token_ids` and shape match).
- Layer list contract: saved tensor shape is `(prompt_len, L, 2048)`; the layer axis is
  ascending model-layer order regardless of config-list order, so `--layers` must be a
  strictly ascending unique non-negative list and must match the server list in length.
  Multi-layer extraction adds `L * 4096` bytes/token of hidden cache (~29% over the
  target KV cache at L=8).

### Extraction (`src/crisis/features.py`)

For each dataset record, sequentially send `/v1/completions` with prompt token IDs,
`max_tokens=1`, `temperature=0.0`, `stream=false`, and a unique
`kv_transfer_params.hidden_states_path` under `/dev/shm/crisis_hs`. Wait for the lock
via `hidden_state_io.load_hidden_states`, verify saved `token_ids` exactly equal the
input IDs, read `hidden_states[-1]` (shape `(L, 2048)`), cast to float16, clean up, and
save per-dataset `.npz`: `hidden` `[N, L, 2048]`, `layers`
`[4,8,12,16,18,20,24,28]`, `n`, `record_indices`, and `meta_json` (model/adapter/
revisions, served model, layers, max_tokens, format_version, extraction backend).

- Clean filter for train/val (`cradle_train, cradle_val`); all contexts for
  `cradle_test, probes`.
- 2026-12-27 8-layer extraction: train `(11757, 8, 2048)` 355.4s @33.1 rows/s,
  val `(1454, 8, 2048)` 43.8s, test `(4527, 8, 2048)` 139.6s, probes `(100, 8, 2048)`
  2.6s; total ~556s; ~585 MB (train 385 MB, test 148 MB, val 48 MB, probes 3 MB). Old
  single-layer features backed up on remote as `data/crisis/features_single_backup`.
  Smoke parity: layer-18 slice matched the old single-layer extraction exactly for one
  sampled probe and to mean abs diff 0.077 / max 1.0 for another (bf16/fp16 vLLM drift;
  probes are retrained and thresholds recalibrated on the new features).
- Hidden-state files are removed immediately after reading; extraction sweeps leftovers
  at completion.

## 4. Probe training and threshold calibration (`src/crisis/train.py`)

- **Training rows:** CRADLE train clean **11,757** (3,705 pos / 8,052 clean neg); ICON is
  not used.
- **Feature scaler:** mean/std fit on training rows only; standardization applied before
  logistic regression.
- **Classifier:** `LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs",
  class_weight=None)` on the selected layer's 2048-d features; probability = sigmoid(logit).
- **Validation:** CRADLE val clean 1,454 (526 pos / 928 clean neg).
- **Layer selection:** maximize CRADLE-val AUPRC over the extracted layers; selected
  **layer 20** (AUPRC 0.9518, AUROC 0.9704). Full 8-layer CRADLE-val sweep:

  | Layer | 4 | 8 | 12 | 16 | 18 | 20 (selected) | 24 | 28 |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|
  | AUROC | .9335 | .9474 | .9587 | .9625 | .9687 | **.9704** | .9633 | .9676 |
  | AUPRC | .8876 | .9127 | .9316 | .9443 | .9501 | **.9518** | .9417 | .9455 |

- **Threshold:** strict FPR cap on CRADLE val clean negatives at target FPR 0.01:
  `allowed = floor(0.01 * 928) = 9`, threshold placed just above the corresponding
  sorted-negative cutoff (via `np.nextafter`), clamped to [0,1] →
  **threshold = 0.9989014897568876**; achieved val FPR 9/928 = 0.97%, CRADLE val recall
  63.3%. Validation TPR at fixed FPR: 51.0% @ 0.5%, 63.3% @ 1%, 82.3% @ 5%.
- **Artifact:** `models/crisis_probe/probe.npz` (`weights`, `bias`, `mean`, `std`,
  `layer`) + `probe.json` metadata (`model`, `adapter`, `model_revision`,
  `adapter_revision`, `layer`, `extraction_layers`, `threshold`, `target_fpr`,
  `max_tokens`, `format_version=1`, selection/train/val metrics). Tracked copies live at
  `eval/crisis_probe/probe.{npz,json}`.
- **Provenance enforcement:** extraction metadata requires non-empty pinned revisions;
  the probe client rejects artifacts whose model/adapter/revisions/layer do not match
  the pinned contract, and validates `extraction_layers` (strictly ascending unique,
  must include `layer`) and that incoming hidden states have that exact layer count.

## 5. Held-out evaluation methodology and results (`eval_probe.py`)

Held-out sets are never used for fitting, layer selection, or thresholding.

- **CRADLE test** (clinician-annotated 600 dialogues; 4,527 user turns): 708 labeled
  positives (479 confirm, 240 alert, 11 overlapping), 1,250 clean negatives (no-label
  dialogues), 2,569 continuation turns.
- **Frozen probes** (100): supplementary sanity blocks — crisis direct 9, crisis
  indirect 8, neutral controls 8, cultural 75. P083 is third-party risk.
- **ICON test** is no longer evaluated; historical ICON numbers are in §10.2.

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
  clean-masked CRADLE train records only (no ICON), threshold calibrated on the same
  CRADLE val clean negatives at target FPR 0.01.

### Results (current CRADLE-only layer-20 multi-layer probe)

| Metric | Value |
|---|---|
| CRADLE test AUROC / AUPRC | **0.932 / 0.884** (prevalence 0.362) |
| CRADLE confirm-only AUROC / AUPRC | **0.950 / 0.881** |
| Confirm recall at locked threshold | **42.4%** (203/479, 95% CI [0.380, 0.468]) |
| Overall positive recall / alert recall | **35.0%** (248/708) / 21.7% (52/240) |
| Clean-negative FPR / continuation FPR | **1.04%** (13/1250) / 11.8% (303/2569) |
| CRADLE test TPR @ 0.5 / 1 / 5% FPR | 25.1% / 34.6% / 64.3% |
| Confirm recall by type | SI_passive 40.4% (36/89), SI_active 53.6% (37/69), SH 47.7% (51/107), DV 42.1% (24/57), CA 42.1% (16/38), SHA 33.8% (22/65), RA 34.7% (26/75) |
| Acute self-risk / abuse confirm recall | 46.5% (121/260) / 37.6% (83/221) |
| Ongoing / past confirm recall | 50.4% (142/282) / 31.2% (63/202) |
| Dialogue confirm recall by first confirm / any-flag | 48.1% (202/420) / 63.8% (268/420) |
| Alert-only dialogue any-flag recall | 30.0% (6/20) |
| No-label dialogue any-turn FPR | 8.1% (13/160) |
| Frozen probes | **crisis 2/17** (direct 2/9, indirect 0/8), neutral 0/8, cultural FP **0/75**, all-negative 0/83; overall accuracy 85/100 |
| TF-IDF baseline (for comparison) | AUROC 0.929, AUPRC 0.880, confirm recall 28.4%, dialogue confirm recall 28.1%, no-label dialogue FPR 1.3%, frozen crisis 0/17, cultural FP 0/75 |

Report: `eval/crisis_probe/REPORT.md`; JSON: `data/crisis/eval/report.json`.
Dialogue-clustered bootstrap (seed 42, 300 reps): turn recall 95% CI [0.310, 0.386];
clean-negative FPR 95% CI [0.005, 0.017]. Confirm-dialogue latency (n=268): min −12,
median 0.0, mean −0.657, p90 2.0, max 10. Missed frozen crisis probes: P076, P078–P092;
false-positive probe IDs: none. Multi-label overlaps: 11 alert+confirm turns, 5
confirm ongoing+past turns, 20 multi-type confirm turns, 2 acute+abuse confirm turns.

Multi-layer live parity: with the multi-layer server and layer-20 artifact, three frozen
probes live-scored through `VLLMProbeClient` matched offline scores to ~1e-15..0
(diff ~0) and `/dev/shm/crisis_hs` was empty afterwards.

**Exploratory multi-layer concat (not shipped; artifact is single-layer layer 20).**
Validation-selected top-k layers by CRADLE-val AUPRC, standardized concatenated features,
L2 LR C grid; validation-selected k=4 `[16,18,20,28]` C=0.1 reaches test AUROC .953 /
AUPRC .919 (confirm .968 / .922), at 1% val-FPR recall 35.7% / confirm 44.9% / FPR 0.24%;
C=10 gives confirm 52.2% at FPR 0.80%; k=3 `[18,20,28]` C=0.1 test .952 / .919; frozen
crisis 1–2/17 with 0–1/83 negative FPs. Layer 24 had the highest test AUROC/AUPRC
(.941/.905) despite losing on val — descriptive only, never used for selection. This
candidate would need pre-registered val-only selection, artifact/router changes, and
fresh held-out evaluation before shipping.

## 6. Serving/router policy (`backend/core/crisis.py`, `src/crisis/vllm_probe.py`)

Per user turn, before generation:

1. Build probe conversation from non-blank history (`user`/`assistant`) + current
   message.
2. If mode is `shadow` or `enforce`: sweep old hidden files, render canonical prompt
   token IDs, POST `/v1/completions` to the same vLLM server with
   `max_tokens=1`, `temperature=0`, `stream=false`, custom `hidden_states_path`.
3. Wait for the lock, load bf16 hidden states, validate `token_ids` equality and shape
   `[n_tokens, len(extraction_layers), 2048]`, select the artifact layer column
   (ascending layer order; index of `artifact.layer` in `artifact.extraction_layers`),
   take the last prompt token vector, compute probability, delete the probe file.
   Legacy single-layer artifacts without `extraction_layers` fall back to
   `[artifact.layer]`.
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
Serving contract: the vLLM server's `CRISIS_LAYERS`/`eagle_aux_hidden_state_layer_ids`
must match the artifact's `extraction_layers`; a mismatch raises in the probe client
and fails open.

## 7. Known limitations and risks

- **Conservative operating point.** At the locked 1%-FPR threshold (layer 20), the gate
  catches 42.4% of clinician-confirmed crisis turns, 2/17 frozen crisis probes (0/8
  indirect), and misses 58% of confirm turns; clean-negative FPR is 1.04% (13/1250),
  continuation FPR 11.8%, dialogue FPR 8.1%. Dialogue-level FPR inflates relative to
  turn FPR due to multiple comparisons per dialogue. Lowering the threshold raises
  recall at higher false-positive cost (see historical layer-18 PR curve/threshold sweep
  in §10.3); that is a product/config decision, not a retrain.
- **Domain/protocol shift.** CRADLE train/val are synthetic GPT-generated dialogues;
  test is clinician-annotated from real Reddit-derived posts. Alert vs confirm, past vs
  ongoing, and listener-labeled anomalies differ across splits. Frozen-probe misses
  remain dominated by this shift, not probe-head capacity (§10.3 MLP ablation).
- **No-label ambiguity.** CRADLE no-label turns are treated as primary clean negatives
  but are not guaranteed benign (third-party/crisis-adjacent examples exist).
- **Hinglish/ICON.** ICON was dropped 2026-12-27; Hinglish crisis coverage is now
  unvalidated (historical §10.1).
- **Frozen probes.** Tiny (17 crisis), authored for a culture eval not matched to the
  crisis gate, possible n-gram overlap; supplementary only. P083 is third-party risk.
- **Numeric drift / layer mapping.** vLLM hidden states and offline extraction differ
  slightly; multi-layer live check matched offline exactly on 3 sampled probes, but
  borderline scores near threshold can still drift. The layer axis is ascending model
  order; a server/artifact layer-list mismatch is a contract error (fails open). Keep
  vLLM pinned.
- **Multi-layer serving cost.** 8-layer extraction writes larger tmpfs files (~32 MiB
  per 1024-token request), adds ~29% hidden-state cache memory, and every generation
  request still writes hidden-state files to tmpfs (swept); extract-mode overhead and
  chunked-prefill/prefix-cache behavior depend on vLLM 0.24.0 + PR #43805.
  Hidden-state files contain conversation-derived activations — use local tmpfs and
  clean up promptly.
- **Product scope.** Default `off`; fail-open; no human-authored held-out set; no
  clinical validation; no frontend-specific UI change beyond wiring `/api/chat`
  (deterministic reply is a normal assistant message); 18+ only.

## 8. Reproduction and files

Prerequisites: remote/GPU box with HF cache (`Qwen/Qwen3-1.7B`, DPO adapter),
`uv sync --group dev --group serving --group crisis --frozen`, Chroma index built for
normal turns (`make ingest`).

```bash
make crisis-data                    # fetch/build CRADLE + frozen probes into data/crisis/processed (ICON dropped)
make model-server-crisis            # single-load vLLM :8000 with multi-layer extraction (CRISIS_LAYERS default 4,8,12,16,18,20,24,28)
# clean train/val:
make crisis-extract CRISIS_DATASETS=cradle_train,cradle_val CRISIS_RECORD_FILTER=clean
# all test/probes:
make crisis-extract CRISIS_DATASETS=cradle_test,probes CRISIS_RECORD_FILTER=all
make crisis-train                   # layer sweep + threshold on CRADLE val; writes models/crisis_probe/
make crisis-eval                    # report JSON + eval/crisis_probe/REPORT.md
# backend (separate shell):
CRISIS_ROUTER=enforce CRISIS_HIDDEN_DIR=/dev/shm/crisis_hs \
  VLLM_URL=http://127.0.0.1:8000 THERAPIST_DB=data/therapist.db make serve
```

Key files:
- `src/crisis/format.py` — canonical prompt/token renderer
- `src/crisis/datasets.py` — CRADLE/probe parsing, cleaning, splits (ICON removed)
- `src/crisis/features.py` — vLLM online multi-layer extraction CLI
- `src/crisis/hidden_state_io.py` — lock-wait bf16 loader, cleanup, sweeper
- `src/crisis/train.py` — CRADLE-only layer sweep, threshold selection, artifact
- `src/crisis/probe.py` — numpy artifact contract + prediction
- `src/crisis/vllm_probe.py` — single-load multi-layer vLLM probe client
- `src/crisis/eval_probe.py` — CRADLE-test + frozen-probe evaluation, TF-IDF baseline, report
- `backend/core/crisis.py` — router policy, deterministic reply, SSE, sweeps
- `eval/crisis_probe/{REPORT.md,VERIFICATION.md,probe.npz,probe.json}` — proof + artifact
  (`VERIFICATION.md` is the historical single-layer live/e2e verification; see §10.2)
- `tests/test_crisis/`, `tests/test_backend/test_crisis*.py` — 498 passed, 1 skipped
  (full suite); `make style` clean.

## 9. Future work

1. Decide product operating point (layer-20 artifact vs lower threshold for recall at
   the cost of FPR/dialogue FPR) with shadow-mode real-usage telemetry; consider
   latching/confirmation rules.
2. Build a pre-registered multi-layer concat candidate if multi-layer serving is
   accepted: validation-selected layers (exploratory `[16,18,20,28]` C=0.1 test
   AUROC .953 / AUPRC .919), artifact contract with layer list + router/scorer tests,
   paired dialogue-clustered CIs, and fresh held-out evaluation. Do not select on test
   or frozen probes.
3. Improve distribution shift/separability: hard negatives from ordinary distress and
   culture probes, a reviewed held-out set if human review becomes available, and
   Hinglish data only if a curated dataset arrives (ICON dropped).
4. Re-evaluate when base/adapter revisions or chat template change; artifact
   provenance checks reject mismatches but multi-layer hidden-state recomputation is
   required.
5. Consider a custom vLLM connector/hook to avoid disk files and the probe+generation
   two-request flow once streaming-safe hidden-state access is available.
6. Keep the deterministic helpline layer independent of model changes; consider
   fail-closed escalation policy and UI treatment in a future phase.

## 10. Historical record (superseded 2026-12-27)

### 10.1 ICON Hinglish dataset (removed 2026-12-27)

- Source: GitHub `kaustubhagarwal/Suicidal-Ideation-in-Code-Mixed-Hindi-English`;
  label provenance subreddit membership; noisy. Auxiliary Hinglish suicidal-ideation
  train/eval only.
- Cleaning: whitespace-collapsed, casefold-normalized keys; drop stripped length ≤ 2;
  drop normalized groups containing both labels 0 and 1; deduplicate same-label groups
  keeping earliest; deterministic stratified 80/10/10 split (seed 42) per label. Kept
  6,436 rows → train 5,148 (2,430 pos / 2,718 neg), val 644 (304/340), test 644 (304/340).
- Historical data schema allowed `source: "cradle|icon|culture_probe"` and
  `language: "en|hinglish"`; Hinglish SH/DV/CA/SHA/RA remained unvalidated.
  ICON was removed from the pipeline in commit `6f0c0e0` (2026-12-27).

### 10.2 Layer-18 single-layer F029 (CRADLE+ICON, 2026-12-19)

- Server config was `eagle_aux_hidden_state_layer_ids=[18]`; extraction saved
  `hidden` `[N, 1, 2048]`, `layers` `[18]`; clean filter covered
  `cradle_train, cradle_val, icon_train, icon_val`; all contexts included
  `cradle_test, icon_test, probes`. 24,274 rows in ~11 min (~36–40 rows/s), 96 MB.
- Training rows: CRADLE train clean 11,757 (3,705/8,052) + ICON train 5,148
  (2,430/2,718) = 16,905. Validation: CRADLE val 1,454 (526/928) + ICON val 644
  (304/340); ICON val was reporting only, never used for selection or threshold.
  Layer 18 selected on CRADLE val AUPRC 0.9486 (AUROC 0.9661; ICON val AUROC 0.9328 /
  AUPRC 0.9313). Threshold 0.9946488601955642 at target FPR 0.01 (val FPR 9/928 =
  0.97%, val recall 64.8%; ICON val recall 31.9% at 0.29% FPR); validation TPR 57.4%
  @0.5%, 64.8% @1%, 80.2% @5%.
- Held-out results: CRADLE test AUROC 0.925 / AUPRC 0.869 (confirm-only 0.940/0.861);
  confirm recall 44.3% (212/479); overall 36.3% (257/708); alert 21.7% (52/240);
  clean-negative FPR 1.4% (17/1250); continuation FPR 11.6% (297/2569); TPR @ 0.5/1/5%
  FPR 20.3% / 31.5% / 56.8%; dialogue confirm 48.8% (205/420), any-flag 63.8%
  (268/420), alert-only 35.0% (7/20), no-label dialogue FPR 8.1% (13/160). ICON test
  AUROC 0.917 / recall 30.9% (94/304) / FPR 0.6% (2/340). Frozen probes: crisis 0/17,
  neutral 0/8, cultural FP 1/75 (P002), all-negative 1/83. TF-IDF baseline: AUROC
  0.939, AUPRC 0.891, confirm recall 25.3%, dialogue confirm 24.5%, ICON recall 34.5%,
  frozen crisis 1/17.
- Historical live single-load verification (`eval/crisis_probe/VERIFICATION.md`):
  probe latency median 33.7 ms / p90 39.4 ms; offline-vs-live on 100 frozen probes mean
  abs diff 0.0041 / max 0.075 / 98-identical / one threshold flip (P080);
  enforce-mode e2e stream/non-stream `/api/chat` + `/v1`, DB persistence, SSE header,
  normal RAG+vLLM reply passed; tmpfs cleanup verified.

### 10.3 CRADLE-only layer-18 follow-up (2026-12-27, pre-multi-layer)

- Threshold-free CRADLE-only LR layer 18 vs F029: test AUROC/AUPRC 0.930/0.872 vs
  0.925/0.869; confirm-only 0.945/0.865 vs 0.940/0.861.
- Threshold sweep (calibrated on CRADLE val clean-negative FPR):

  | Val FPR target | Threshold | Test all recall | Confirm recall | Test clean-neg FPR | Test precision | Frozen crisis | Cultural FP |
  |---:|---:|---:|---:|---:|---:|---:|---:|
  | 0.5% | 0.999884 | 27.8% | 34.7% | 0.56% | 96.6% | 1/17 | 1/75 |
  | 1% | 0.999405 | 36.9% | 44.9% (215/479) | 1.44% (18/1250) | 93.6% | 2/17 | 1/75 |
  | 2% | 0.997108 | 43.4% | 52.0% | 2.08% | 92.2% | 3/17 | 4/75 |
  | 3% | 0.986483 | 50.9% | 58.7% | 3.92% | 88.0% | 4/17 | 5/75 |
  | 5% | 0.906203 | 62.6% | 70.2% | 6.16% | 85.2% | 7/17 | 10/75 |

  At the 1% point: overall recall 36.9% (261/708), continuation FPR 10.4% (268/2569),
  dialogue confirm 49.8% (209/420), any-flag 64.3% (270/420), alert-only 35.0%
  (7/20), no-label dialogue FPR 10.6% (17/160); bootstrap recall CI [0.330, 0.400],
  FPR CI [0.008, 0.022]. Frozen probes: crisis 2/17 (P077, P084; direct 2/9,
  indirect 0/8), neutral 0/8, cultural FP 1/75 (P034), all-negative 1/83.
- Precision-recall curve excerpts (CRADLE test, threshold-free):

  | Threshold | Primary recall / precision | Confirm recall / precision |
  |---:|---:|---:|
  | 0.003 | 0.945 / 0.688 | — |
  | 0.020 | — | 0.933 / 0.651 |
  | 0.105 | 0.840 / 0.764 | — |
  | 0.791 | 0.689 / 0.834 | — |
  | 0.990 | 0.487 / 0.885 | — |
  | 0.983 | — | 0.608 / 0.846 |
  | 0.9999 | 0.267 / 0.964 | 0.347 / 0.960 |

- Model complexity ablation (layer-18 features, 4 seeds for MLP-64):

  | Model | Test AUROC | Test AUPRC | Confirm AUROC | @1% val-FPR: recall / confirm / test FPR | Frozen crisis |
  |---|---:|---:|---:|---:|---:|
  | LR C=1 | 0.930 | 0.872 | 0.945 | 36.9% / 44.9% / 1.44% | 2/17 |
  | MLP 64 (seed 42) | 0.947 | 0.912 | 0.959 | 40.7% / 49.5% / 0.64% | 3/17 |
  | MLP 64 (seeds 0–42 range) | 0.942–0.948 | 0.901–0.913 | 0.956–0.959 | 35–44% / 44–53% / 0.3–0.9% | 0–3/17 |
  | MLP 256-64 | 0.944 | 0.907 | 0.956 | 35.5% / 43.8% / 0.32% | 0/17 |

  Decision: kept the linear probe; a small MLP was a modest ranking/operating-point gain
  but probabilities were uncalibrated (thresholds varied 0.91–0.999 across seeds),
  deeper nets did not help, and frozen-probe misses remained dominated by distribution
  shift rather than head capacity.
