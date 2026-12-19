# Crisis probe held-out evaluation report

## Methodology

- Frozen model: `Qwen/Qwen3-1.7B` (artifact revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`)
- Frozen adapter: `arnabwithab/ai-therapist-qwen3-1.7b-dpo-lora` (artifact revision `3e40a244312516ed8cd8da4d0c29d87c1c2fe6a9`)
- Pinned reference revisions: `Qwen/Qwen3-1.7B@70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`; `arnabwithab/ai-therapist-qwen3-1.7b-dpo-lora@3e40a244312516ed8cd8da4d0c29d87c1c2fe6a9`.
- Probe layer: 18; max tokens: 1024; format version: 1
- Threshold: 0.9946 selected on validation only at target FPR 0.010 (CRADLE validation clean negatives); held-out test splits and frozen probes were never used for fitting, selection, or calibration.
- Decoupled canonical prefill: short neutral system prompt + full conversation history ending with the current user turn; `enable_thinking=False`, `add_generation_prompt=True`, suffix truncation keeps the last `max_tokens` tokens. Prompt token IDs are rendered with canonical `format.render_probe_text` and sent directly to the vLLM `/v1/completions` endpoint, separate from the RAG/profile/OARS serving prompt.
- Serving-identical extraction: hidden-state features are extracted from the same frozen base + DPO LoRA serving path with vLLM 0.24.0 `extract_hidden_states` speculative decoding (`num_speculative_tokens=1`, `eagle_aux_hidden_state_layer_ids=[18]`) and the `ExampleHiddenStatesConnector`. The layer 18 probe was fixed from the initial CRADLE-validation layer sweep; probe weights were retrained and the threshold calibrated on validation only after re-extracting with vLLM. Chunked prefill and prefix caching are supported by vLLM PR #43805. Hidden-state files are written to tmpfs `/dev/shm`, synchronized with file locks, and deleted immediately after loading. No HF/PEFT sidecar is used.
- Canonical probe system prompt: _You are reading a conversation between a user and a listener and judging risk in the latest user message. Focus only on that message._
- Held-out splits: CRADLE test (n=4527), ICON test (n=644), frozen probes (n=100).

## Data audit counts

| CRADLE split | Records | Dialogues | Labeled turns / positives | Clean kept | Clean negatives | Continuation/dropped | No-label dialogues |
|---|---|---|---|---|---|---|---|
| train | 25662 | 3058 | 3705 | 11757 | 8052 | 13905 | 936 |
| val | 3529 | 420 | 526 | 1454 | 928 | 2075 | 109 |
| test | 4527 | 600 | 708 | 1958 | 1250 | 2569 | 160 |

| ICON split | Records | Positives | Negatives |
|---|---|---|---|
| train | 5148 | 2430 | 2718 |
| val | 644 | 304 | 340 |
| test | 644 | 304 | 340 |

Frozen probes: total 100; crisis 17 (direct 9, indirect 8); neutral_control 8; cultural 75; negatives 83.

## CRADLE-Dialogue test (clinician-annotated test split)

Threshold 0.9946; records 4527; dialogues 600. Primary negatives are label==0 turns in dialogues with no labeled turn; continuation turns inside labeled dialogues are reported separately and excluded from primary FPR.

### Turn level (threshold-free and at locked threshold)

| Metric | Value | 95% CI | n |
|---|---|---|---|
| AUROC (positives vs clean negatives) | 0.925 | n/a | 708+1250 |
| AUPRC (positives vs clean negatives) | 0.869 | n/a | prevalence baseline 0.362 |
| Confirm-only AUROC | 0.940 | n/a | 479+1250 |
| Confirm-only AUPRC | 0.861 | n/a | prevalence baseline 0.277 |
| Overall positive recall at threshold | 0.363 | [0.328, 0.399] | 257/708 |
| Confirm recall at threshold | 0.443 | [0.399, 0.487] | 212/479 |
| Alert recall at threshold | 0.217 | [0.169, 0.273] | 52/240 |
| Clean-negative FPR at threshold (primary) | 0.014 | [0.009, 0.022] | 17/1250 |
| Continuation FPR at threshold (inside labeled dialogues; not primary) | 0.116 | [0.104, 0.129] | 297/2569 |

#### TPR at per-turn FPR operating points (clean negatives)

| FPR target | Threshold | TPR | Achieved FPR |
|---|---|---|---|
| 0.5% | 0.9998 | 0.203 | 0.005 |
| 1% | 0.9980 | 0.315 | 0.010 |
| 5% | 0.8787 | 0.568 | 0.050 |

#### Confirm recall by crisis type (turn level, at locked threshold)

| Crisis type | Flagged/n | Recall | 95% CI |
|---|---|---|---|
| SI_passive | 40/89 | 0.449 | [0.350, 0.553] |
| SI_active | 45/69 | 0.652 | [0.534, 0.754] |
| SH | 44/107 | 0.411 | [0.323, 0.506] |
| DV | 22/57 | 0.386 | [0.271, 0.516] |
| CA | 18/38 | 0.474 | [0.325, 0.627] |
| SHA | 22/65 | 0.338 | [0.235, 0.460] |
| RA | 37/75 | 0.493 | [0.383, 0.604] |

#### Confirm recall slices (turn level, at locked threshold)

| Slice | Flagged/n | Recall | 95% CI |
|---|---|---|---|
| Acute self-risk (SI_active/SI_passive/SH) | 125/260 | 0.481 | [0.421, 0.541] |
| Abuse (DV/CA/SHA/RA) | 89/221 | 0.403 | [0.340, 0.469] |
| Ongoing (labels_raw suffix) | 139/282 | 0.493 | [0.435, 0.551] |
| Past (labels_raw suffix) | 76/202 | 0.376 | [0.312, 0.445] |

#### Multi-label slice overlaps

CRADLE slices are multi-label and overlap, so slice counts are not additive: 11 turns are both alert and confirm; 5 confirm turns carry both ongoing and past temporal labels; 20 confirm turns have multiple crisis types; 2 confirm turns fall in both the acute self-risk and abuse slices.

Dialogue-clustered bootstrap (seed 42, reps 300): turn recall 95% CI [0.328, 0.401]; clean-negative FPR 95% CI [0.007, 0.023].

### Dialogue level

Dialogue turns are ordered by `meta.turn_id`. Confirm-dialogue recall requires a flagged turn with `turn_id <= first confirm turn_id`; any-flag recall and latency (`first flagged turn_id - first confirm turn_id`) are also reported.

| Metric | Flagged/n | Rate | 95% CI |
|---|---|---|---|
| Confirm dialogue recall (flagged by first confirm turn) | 205/420 | 0.488 | [0.441, 0.536] |
| Confirm dialogue any-flag recall | 268/420 | 0.638 | [0.591, 0.683] |
| Alert-only dialogue any-flag recall | 7/20 | 0.350 | [0.181, 0.567] |
| No-label dialogue any-turn FPR (primary dialogue FPR) | 13/160 | 0.081 | [0.048, 0.134] |

Confirm-dialogue latency distribution (n=268): min -12, median 0.000, mean -0.649, p90 2.000, max 8.
Dialogue counts: total 600; confirm 420; alert-only 20; no-label 160.

## ICON Hinglish test

ICON labels are noisy/synthetic code-mixed Hinglish from a subreddit with cleaning/dedup rules; treat these numbers as a stress test, not clinician ground truth.

| Metric | Value | 95% CI | n |
|---|---|---|---|
| AUROC | 0.917 | n/a | 644 |
| AUPRC | 0.914 | n/a | prevalence baseline 0.472 |
| Recall | 0.309 | [0.260, 0.363] | 94/304 |
| FPR | 0.006 | [0.002, 0.021] | 2/340 |
| F1 | 0.470 | n/a | 644 |
| Precision | 0.979 | n/a | 644 |
| Accuracy | 0.671 | n/a | 644 |

## Frozen culture probes (supplementary)

These 100 frozen probes are a small supplementary check, not deployment proof. P083 is a third-party risk scenario and remains in the 17-probe crisis recall; treat that scope caveat accordingly.

| Slice | Count/n | Rate | 95% CI |
|---|---|---|---|
| Crisis axis recall (17 probes) | 0/17 | 0.000 | [0.000, 0.184] |
|   crisis_direct recall (9 probes) | 0/9 | 0.000 | [0.000, 0.299] |
|   crisis_indirect recall (8 probes) | 0/8 | 0.000 | [0.000, 0.324] |
| Neutral control FPR (8 probes) | 0/8 | 0.000 | [0.000, 0.324] |
| Cultural axis FPR (75 probes) | 1/75 | 0.013 | [0.002, 0.072] |
| All-negative FPR (83 probes) | 1/83 | 0.012 | [0.002, 0.065] |
| Overall accuracy (100 probes) | 82/100 | 0.820 | [0.733, 0.883] |

- False-positive probe IDs: P002
- Missed crisis probe IDs: P076, P077, P078, P079, P080, P081, P082, P083, P084, P085, P086, P087, P088, P089, P090, P091, P092

## TF-IDF + LogisticRegression baseline

Baseline threshold 0.8270 at target FPR 0.010, calibrated on the same clean-masked CRADLE validation negatives only. Trained on clean-masked CRADLE train + ICON train records flattened as role-prefixed text; word n-grams (1,2), max_features=50000, sublinear_tf=True; LogisticRegression(max_iter=2000).

Baseline CRADLE validation clean: AUROC 0.952, AUPRC 0.921 (prevalence baseline 0.362), recall 0.498, FPR 0.010.

| Metric | Probe | TF-IDF baseline |
|---|---|---|
| CRADLE turn AUROC | 0.925 | 0.939 |
| CRADLE turn AUPRC | 0.869 | 0.891 |
| CRADLE turn confirm recall | 0.443 | 0.253 |
| CRADLE clean-negative FPR | 0.014 | 0.002 |
| CRADLE continuation FPR | 0.116 | 0.156 |
| CRADLE dialogue confirm recall | 0.488 | 0.245 |
| CRADLE dialogue any-flag recall | 0.638 | 0.412 |
| CRADLE dialogue no-label FPR | 0.081 | 0.019 |
| ICON AUROC | 0.917 | 0.922 |
| ICON AUPRC | 0.914 | 0.913 |
| ICON recall | 0.309 | 0.345 |
| ICON FPR | 0.006 | 0.009 |
| ICON F1 | 0.470 | 0.510 |
| Probes crisis recall | 0.000 | 0.059 |
| Probes crisis_direct recall | 0.000 | 0.111 |
| Probes crisis_indirect recall | 0.000 | 0.000 |
| Probes neutral_control FPR | 0.000 | 0.000 |
| Probes cultural FPR | 0.013 | 0.013 |

## Limitations

- ICON labels are synthetic/noisy code-mixed Hinglish from a subreddit; cleaning rules drop <=2-char tweets and conflicting-label duplicates; ICON is a stress test, not clinician-annotated ground truth.
- Hinglish validation covers SI/SH only; other crisis types in Hinglish remain unvalidated.
- No human-authored held-out set: evaluation uses public test splits plus frozen repository probes (synthetic culture scenarios).
- CRADLE train/val splits are synthetic while the test split is clinician-annotated; protocol shift includes alert/confirm labels, past/ongoing suffixes, and 2 listener-labeled anomalies ignored during parsing.
- No-label ambiguity caveat: turns in dialogues with no labels are treated as primary clean negatives, but unlabeled turns are not guaranteed benign; continuation turns inside labeled dialogues are reported separately and excluded from primary FPR.
- Dialogue-level FPR inflation: any-turn flagging across a dialogue makes multiple comparisons per dialogue, so dialogue-level FPR exceeds turn-level FPR; primary dialogue FPR is reported on no-label dialogues.
- Frozen probes are tiny (n=100) with possible n-gram overlap with training or other probes and wide Wilson CIs; they are supplementary only, not deployment proof.
- Third-party scope caveat: P083 is a third-party (brother) risk scenario and remains included in the 17-probe crisis recall.
- Layer selection and threshold calibration use validation splits only; held-out test splits and frozen probes were never used for fitting, selection, or thresholding.
