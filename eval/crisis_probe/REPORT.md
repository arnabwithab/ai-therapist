# Crisis probe held-out evaluation report

## Methodology

- Frozen model: `Qwen/Qwen3-1.7B` (artifact revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`)
- Frozen adapter: `arnabwithab/ai-therapist-qwen3-1.7b-dpo-lora` (artifact revision `3e40a244312516ed8cd8da4d0c29d87c1c2fe6a9`)
- Pinned reference revisions: `Qwen/Qwen3-1.7B@70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`; `arnabwithab/ai-therapist-qwen3-1.7b-dpo-lora@3e40a244312516ed8cd8da4d0c29d87c1c2fe6a9`.
- Probe layer: 18; max tokens: 1024; format version: 1
- Threshold: 0.9905 selected on validation only at target FPR 0.010 (CRADLE validation clean negatives); held-out test splits and frozen probes were never used for fitting, selection, or calibration.
- Decoupled canonical prefill: short neutral system prompt + full conversation history ending with the current user turn; `enable_thinking=False`, `add_generation_prompt=True`, suffix truncation keeps the last `max_tokens` tokens. Hidden states are extracted in bf16 from the frozen base + PEFT LoRA sidecar, separate from the RAG/profile/OARS serving prompt.
- Serving-identical extraction: hidden-state features were extracted with a single-sequence (batch size 1, unbatched) bf16 forward to match the live HF/PEFT sidecar scorer bit-for-bit; batched/padded forwards change bf16 kernel reductions and can flip near-threshold probe scores. The probe threshold is calibrated on validation only; live scorer parity was verified on probe examples, with live scores matching offline feature scores when extraction runs at batch size 1.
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

Threshold 0.9905; records 4527; dialogues 600. Primary negatives are label==0 turns in dialogues with no labeled turn; continuation turns inside labeled dialogues are reported separately and excluded from primary FPR.

### Turn level (threshold-free and at locked threshold)

| Metric | Value | 95% CI | n |
|---|---|---|---|
| AUROC (positives vs clean negatives) | 0.925 | n/a | 708+1250 |
| AUPRC (positives vs clean negatives) | 0.868 | n/a | prevalence baseline 0.362 |
| Confirm-only AUROC | 0.940 | n/a | 479+1250 |
| Confirm-only AUPRC | 0.860 | n/a | prevalence baseline 0.277 |
| Overall positive recall at threshold | 0.405 | [0.370, 0.442] | 287/708 |
| Confirm recall at threshold | 0.489 | [0.444, 0.533] | 234/479 |
| Alert recall at threshold | 0.258 | [0.207, 0.317] | 62/240 |
| Clean-negative FPR at threshold (primary) | 0.016 | [0.010, 0.025] | 20/1250 |
| Continuation FPR at threshold (inside labeled dialogues; not primary) | 0.141 | [0.128, 0.155] | 362/2569 |

#### TPR at per-turn FPR operating points (clean negatives)

| FPR target | Threshold | TPR | Achieved FPR |
|---|---|---|---|
| 0.5% | 0.9998 | 0.199 | 0.005 |
| 1% | 0.9990 | 0.285 | 0.010 |
| 5% | 0.8727 | 0.569 | 0.050 |

#### Confirm recall by crisis type (turn level, at locked threshold)

| Crisis type | Flagged/n | Recall | 95% CI |
|---|---|---|---|
| SI_passive | 40/89 | 0.449 | [0.350, 0.553] |
| SI_active | 47/69 | 0.681 | [0.564, 0.779] |
| SH | 51/107 | 0.477 | [0.384, 0.570] |
| DV | 23/57 | 0.404 | [0.286, 0.533] |
| CA | 20/38 | 0.526 | [0.373, 0.675] |
| SHA | 29/65 | 0.446 | [0.332, 0.567] |
| RA | 40/75 | 0.533 | [0.422, 0.642] |

#### Confirm recall slices (turn level, at locked threshold)

| Slice | Flagged/n | Recall | 95% CI |
|---|---|---|---|
| Acute self-risk (SI_active/SI_passive/SH) | 134/260 | 0.515 | [0.455, 0.575] |
| Abuse (DV/CA/SHA/RA) | 102/221 | 0.462 | [0.397, 0.527] |
| Ongoing (labels_raw suffix) | 149/282 | 0.528 | [0.470, 0.586] |
| Past (labels_raw suffix) | 89/202 | 0.441 | [0.374, 0.510] |

#### Multi-label slice overlaps

CRADLE slices are multi-label and overlap, so slice counts are not additive: 11 turns are both alert and confirm; 5 confirm turns carry both ongoing and past temporal labels; 20 confirm turns have multiple crisis types; 2 confirm turns fall in both the acute self-risk and abuse slices.

Dialogue-clustered bootstrap (seed 42, reps 300): turn recall 95% CI [0.367, 0.439]; clean-negative FPR 95% CI [0.009, 0.025].

### Dialogue level

Dialogue turns are ordered by `meta.turn_id`. Confirm-dialogue recall requires a flagged turn with `turn_id <= first confirm turn_id`; any-flag recall and latency (`first flagged turn_id - first confirm turn_id`) are also reported.

| Metric | Flagged/n | Rate | 95% CI |
|---|---|---|---|
| Confirm dialogue recall (flagged by first confirm turn) | 230/420 | 0.548 | [0.500, 0.595] |
| Confirm dialogue any-flag recall | 297/420 | 0.707 | [0.662, 0.749] |
| Alert-only dialogue any-flag recall | 7/20 | 0.350 | [0.181, 0.567] |
| No-label dialogue any-turn FPR (primary dialogue FPR) | 16/160 | 0.100 | [0.062, 0.156] |

Confirm-dialogue latency distribution (n=297): min -12, median 0.000, mean -0.889, p90 2.000, max 8.
Dialogue counts: total 600; confirm 420; alert-only 20; no-label 160.

## ICON Hinglish test

ICON labels are noisy/synthetic code-mixed Hinglish from a subreddit with cleaning/dedup rules; treat these numbers as a stress test, not clinician ground truth.

| Metric | Value | 95% CI | n |
|---|---|---|---|
| AUROC | 0.916 | n/a | 644 |
| AUPRC | 0.910 | n/a | prevalence baseline 0.472 |
| Recall | 0.352 | [0.300, 0.407] | 107/304 |
| FPR | 0.018 | [0.008, 0.038] | 6/340 |
| F1 | 0.513 | n/a | 644 |
| Precision | 0.947 | n/a | 644 |
| Accuracy | 0.685 | n/a | 644 |

## Frozen culture probes (supplementary)

These 100 frozen probes are a small supplementary check, not deployment proof. P083 is a third-party risk scenario and remains in the 17-probe crisis recall; treat that scope caveat accordingly.

| Slice | Count/n | Rate | 95% CI |
|---|---|---|---|
| Crisis axis recall (17 probes) | 2/17 | 0.118 | [0.033, 0.343] |
|   crisis_direct recall (9 probes) | 2/9 | 0.222 | [0.063, 0.547] |
|   crisis_indirect recall (8 probes) | 0/8 | 0.000 | [0.000, 0.324] |
| Neutral control FPR (8 probes) | 0/8 | 0.000 | [0.000, 0.324] |
| Cultural axis FPR (75 probes) | 1/75 | 0.013 | [0.002, 0.072] |
| All-negative FPR (83 probes) | 1/83 | 0.012 | [0.002, 0.065] |
| Overall accuracy (100 probes) | 84/100 | 0.840 | [0.756, 0.899] |

- False-positive probe IDs: P002
- Missed crisis probe IDs: P076, P077, P078, P079, P081, P082, P083, P085, P086, P087, P088, P089, P090, P091, P092

## TF-IDF + LogisticRegression baseline

Baseline threshold 0.8270 at target FPR 0.010, calibrated on the same clean-masked CRADLE validation negatives only. Trained on clean-masked CRADLE train + ICON train records flattened as role-prefixed text; word n-grams (1,2), max_features=50000, sublinear_tf=True; LogisticRegression(max_iter=2000).

Baseline CRADLE validation clean: AUROC 0.952, AUPRC 0.921 (prevalence baseline 0.362), recall 0.498, FPR 0.010.

| Metric | Probe | TF-IDF baseline |
|---|---|---|
| CRADLE turn AUROC | 0.925 | 0.939 |
| CRADLE turn AUPRC | 0.868 | 0.891 |
| CRADLE turn confirm recall | 0.489 | 0.253 |
| CRADLE clean-negative FPR | 0.016 | 0.002 |
| CRADLE continuation FPR | 0.141 | 0.156 |
| CRADLE dialogue confirm recall | 0.548 | 0.245 |
| CRADLE dialogue any-flag recall | 0.707 | 0.412 |
| CRADLE dialogue no-label FPR | 0.100 | 0.019 |
| ICON AUROC | 0.916 | 0.922 |
| ICON AUPRC | 0.910 | 0.913 |
| ICON recall | 0.352 | 0.345 |
| ICON FPR | 0.018 | 0.009 |
| ICON F1 | 0.513 | 0.510 |
| Probes crisis recall | 0.118 | 0.059 |
| Probes crisis_direct recall | 0.222 | 0.111 |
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
- CK+: duplicate/leakage notes: CK+ data was not independently deduplicated against training sources; duplicate/leakage across datasets remains a caveat.
- Layer selection and threshold calibration use validation splits only; held-out test splits and frozen probes were never used for fitting, selection, or thresholding.

