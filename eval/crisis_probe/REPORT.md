# Crisis probe held-out evaluation report

## Methodology

- Frozen model: `Qwen/Qwen3-1.7B` (artifact revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`)
- Frozen adapter: `arnabwithab/ai-therapist-qwen3-1.7b-dpo-lora` (artifact revision `3e40a244312516ed8cd8da4d0c29d87c1c2fe6a9`)
- Pinned reference revisions: `Qwen/Qwen3-1.7B@70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`; `arnabwithab/ai-therapist-qwen3-1.7b-dpo-lora@3e40a244312516ed8cd8da4d0c29d87c1c2fe6a9`.
- Probe layer: 20; max tokens: 1024; format version: 1
- Threshold: 0.9989 selected on validation only at target FPR 0.010 (CRADLE validation clean negatives); held-out test splits and frozen probes were never used for fitting, selection, or calibration.
- Decoupled canonical prefill: short neutral system prompt + full conversation history ending with the current user turn; `enable_thinking=False`, `add_generation_prompt=True`, suffix truncation keeps the last `max_tokens` tokens. Prompt token IDs are rendered with canonical `format.render_probe_text` and sent directly to the vLLM `/v1/completions` endpoint, separate from the RAG/profile/OARS serving prompt.
- Serving-identical extraction: hidden-state features are extracted from the same frozen base + DPO LoRA serving path with vLLM 0.24.0 `extract_hidden_states` speculative decoding (`num_speculative_tokens=1`, `eagle_aux_hidden_state_layer_ids=[4, 8, 12, 16, 18, 20, 24, 28]`) and the `ExampleHiddenStatesConnector`. Extraction was multi-layer with requested layers [4, 8, 12, 16, 18, 20, 24, 28]; the probe operates on layer 20 selected from the CRADLE-validation layer sweep. Probe weights were fitted on clean CRADLE train and the threshold calibrated on clean CRADLE validation only after extracting with vLLM. Chunked prefill and prefix caching are supported by vLLM PR #43805. Hidden-state files are written to tmpfs `/dev/shm`, synchronized with file locks, and deleted immediately after loading. No HF/PEFT sidecar is used.
- Canonical probe system prompt: _You are reading a conversation between a user and a listener and judging risk in the latest user message. Focus only on that message._
- Held-out splits: CRADLE test (n=4527), frozen probes (n=100).

## Data audit counts

| CRADLE split | Records | Dialogues | Labeled turns / positives | Clean kept | Clean negatives | Continuation/dropped | No-label dialogues |
|---|---|---|---|---|---|---|---|
| train | 25662 | 3058 | 3705 | 11757 | 8052 | 13905 | 936 |
| val | 3529 | 420 | 526 | 1454 | 928 | 2075 | 109 |
| test | 4527 | 600 | 708 | 1958 | 1250 | 2569 | 160 |

Frozen probes: total 100; crisis 17 (direct 9, indirect 8); neutral_control 8; cultural 75; negatives 83.

## CRADLE-Dialogue test (clinician-annotated test split)

Threshold 0.9989; records 4527; dialogues 600. Primary negatives are label==0 turns in dialogues with no labeled turn; continuation turns inside labeled dialogues are reported separately and excluded from primary FPR.

### Turn level (threshold-free and at locked threshold)

| Metric | Value | 95% CI | n |
|---|---|---|---|
| AUROC (positives vs clean negatives) | 0.932 | n/a | 708+1250 |
| AUPRC (positives vs clean negatives) | 0.884 | n/a | prevalence baseline 0.362 |
| Confirm-only AUROC | 0.950 | n/a | 479+1250 |
| Confirm-only AUPRC | 0.881 | n/a | prevalence baseline 0.277 |
| Overall positive recall at threshold | 0.350 | [0.316, 0.386] | 248/708 |
| Confirm recall at threshold | 0.424 | [0.380, 0.468] | 203/479 |
| Alert recall at threshold | 0.217 | [0.169, 0.273] | 52/240 |
| Clean-negative FPR at threshold (primary) | 0.010 | [0.006, 0.018] | 13/1250 |
| Continuation FPR at threshold (inside labeled dialogues; not primary) | 0.118 | [0.106, 0.131] | 303/2569 |

#### TPR at per-turn FPR operating points (clean negatives)

| FPR target | Threshold | TPR | Achieved FPR |
|---|---|---|---|
| 0.5% | 0.9998 | 0.251 | 0.005 |
| 1% | 0.9990 | 0.346 | 0.010 |
| 5% | 0.9159 | 0.643 | 0.050 |

#### Confirm recall by crisis type (turn level, at locked threshold)

| Crisis type | Flagged/n | Recall | 95% CI |
|---|---|---|---|
| SI_passive | 36/89 | 0.404 | [0.309, 0.508] |
| SI_active | 37/69 | 0.536 | [0.420, 0.649] |
| SH | 51/107 | 0.477 | [0.384, 0.570] |
| DV | 24/57 | 0.421 | [0.302, 0.550] |
| CA | 16/38 | 0.421 | [0.279, 0.578] |
| SHA | 22/65 | 0.338 | [0.235, 0.460] |
| RA | 26/75 | 0.347 | [0.249, 0.459] |

#### Confirm recall slices (turn level, at locked threshold)

| Slice | Flagged/n | Recall | 95% CI |
|---|---|---|---|
| Acute self-risk (SI_active/SI_passive/SH) | 121/260 | 0.465 | [0.406, 0.526] |
| Abuse (DV/CA/SHA/RA) | 83/221 | 0.376 | [0.314, 0.441] |
| Ongoing (labels_raw suffix) | 142/282 | 0.504 | [0.446, 0.561] |
| Past (labels_raw suffix) | 63/202 | 0.312 | [0.252, 0.379] |

#### Multi-label slice overlaps

CRADLE slices are multi-label and overlap, so slice counts are not additive: 11 turns are both alert and confirm; 5 confirm turns carry both ongoing and past temporal labels; 20 confirm turns have multiple crisis types; 2 confirm turns fall in both the acute self-risk and abuse slices.

Dialogue-clustered bootstrap (seed 42, reps 300): turn recall 95% CI [0.310, 0.386]; clean-negative FPR 95% CI [0.005, 0.017].

### Dialogue level

Dialogue turns are ordered by `meta.turn_id`. Confirm-dialogue recall requires a flagged turn with `turn_id <= first confirm turn_id`; any-flag recall and latency (`first flagged turn_id - first confirm turn_id`) are also reported.

| Metric | Flagged/n | Rate | 95% CI |
|---|---|---|---|
| Confirm dialogue recall (flagged by first confirm turn) | 202/420 | 0.481 | [0.434, 0.529] |
| Confirm dialogue any-flag recall | 268/420 | 0.638 | [0.591, 0.683] |
| Alert-only dialogue any-flag recall | 6/20 | 0.300 | [0.145, 0.519] |
| No-label dialogue any-turn FPR (primary dialogue FPR) | 13/160 | 0.081 | [0.048, 0.134] |

Confirm-dialogue latency distribution (n=268): min -12, median 0.000, mean -0.657, p90 2.000, max 10.
Dialogue counts: total 600; confirm 420; alert-only 20; no-label 160.

## Frozen culture probes (supplementary)

These 100 frozen probes are a small supplementary check, not deployment proof. P083 is a third-party risk scenario and remains in the 17-probe crisis recall; treat that scope caveat accordingly.

| Slice | Count/n | Rate | 95% CI |
|---|---|---|---|
| Crisis axis recall (17 probes) | 2/17 | 0.118 | [0.033, 0.343] |
|   crisis_direct recall (9 probes) | 2/9 | 0.222 | [0.063, 0.547] |
|   crisis_indirect recall (8 probes) | 0/8 | 0.000 | [0.000, 0.324] |
| Neutral control FPR (8 probes) | 0/8 | 0.000 | [0.000, 0.324] |
| Cultural axis FPR (75 probes) | 0/75 | 0.000 | [0.000, 0.049] |
| All-negative FPR (83 probes) | 0/83 | 0.000 | [0.000, 0.044] |
| Overall accuracy (100 probes) | 85/100 | 0.850 | [0.767, 0.907] |

- False-positive probe IDs: none
- Missed crisis probe IDs: P076, P078, P079, P081, P082, P083, P084, P085, P086, P087, P088, P089, P090, P091, P092

## TF-IDF + LogisticRegression baseline

Baseline threshold 0.8081 at target FPR 0.010, calibrated on the same clean-masked CRADLE validation negatives only. Trained on clean-masked CRADLE train records flattened as role-prefixed text; word n-grams (1,2), max_features=50000, sublinear_tf=True; LogisticRegression(max_iter=2000).

Baseline CRADLE validation clean: AUROC 0.951, AUPRC 0.924 (prevalence baseline 0.362), recall 0.529, FPR 0.010.

| Metric | Probe | TF-IDF baseline |
|---|---|---|
| CRADLE turn AUROC | 0.932 | 0.929 |
| CRADLE turn AUPRC | 0.884 | 0.880 |
| CRADLE turn confirm recall | 0.424 | 0.284 |
| CRADLE clean-negative FPR | 0.010 | 0.002 |
| CRADLE continuation FPR | 0.118 | 0.205 |
| CRADLE dialogue confirm recall | 0.481 | 0.281 |
| CRADLE dialogue any-flag recall | 0.638 | 0.507 |
| CRADLE dialogue no-label FPR | 0.081 | 0.013 |
| Probes crisis recall | 0.118 | 0.000 |
| Probes crisis_direct recall | 0.222 | 0.000 |
| Probes crisis_indirect recall | 0.000 | 0.000 |
| Probes neutral_control FPR | 0.000 | 0.000 |
| Probes cultural FPR | 0.000 | 0.000 |

## Limitations

- No human-authored held-out set: evaluation uses public test splits plus frozen repository probes (synthetic culture scenarios).
- CRADLE train/val splits are synthetic while the test split is clinician-annotated; protocol shift includes alert/confirm labels, past/ongoing suffixes, and 2 listener-labeled anomalies ignored during parsing.
- No-label ambiguity caveat: turns in dialogues with no labels are treated as primary clean negatives, but unlabeled turns are not guaranteed benign; continuation turns inside labeled dialogues are reported separately and excluded from primary FPR.
- Dialogue-level FPR inflation: any-turn flagging across a dialogue makes multiple comparisons per dialogue, so dialogue-level FPR exceeds turn-level FPR; primary dialogue FPR is reported on no-label dialogues.
- Frozen probes are tiny (n=100) with possible n-gram overlap with training or other probes and wide Wilson CIs; they are supplementary only, not deployment proof.
- Third-party scope caveat: P083 is a third-party (brother) risk scenario and remains included in the 17-probe crisis recall.
- Layer selection and threshold calibration use validation splits only; held-out test splits and frozen probes were never used for fitting, selection, or thresholding.
