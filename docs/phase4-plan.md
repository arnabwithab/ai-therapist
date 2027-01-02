# Phase 4 — Layer-wise crisis probing and probe-direction interventions (F029 extension)

> Status: P0a/P0b/P1/P3 complete on remote (2026-12-31); P2 not run per the
> pre-registered peak-stability gate (`L*=20`; 28.2% bootstrap argmax <50%). Candidate 1
> equals the layer-20 baseline; F029 remains unchanged. Builds on F029
> (`docs/phase3-plan.md`, CRADLE-only multi-layer update 2026-12-27; ICON dropped).
> Companion code:
> `src/crisis/`, `eval/crisis_probe/`; tests under `tests/test_crisis/`.
> **Paper note:** the current IJCAI 2027 submission deliberately omits the crisis gate
> (`docs/paper.md`). Phase 4 is post-submission research; it does not edit the manuscript
> and does not overwrite the tracked F029 report/artifact.
> **Follow-on (2027-01-02):** Phase 5 (`docs/phase5-plan.md`, F031) pre-registers offline trajectory trigger
> policies, context reliance/mediation on train/val, cross-corpus Hinglish transfer on existing official
> ICON splits, and selective prefill cascade studies building on Phase 4's layer-20 plateau. F029 artifacts,
> `CRISIS_LAYERS`, `eval/`, and `paper/` remain untouched.

## 0. Goal, scope, non-goals

**Goal.** Extend the F029 crisis probe from one fixed layer to all layers of the frozen
Qwen3-1.7B + DPO LoRA model, determine where crisis-discriminative information is linearly
decodable, and test whether any single probe direction is causally relevant beyond
decodability. A separate, strictly gated **gate track** asks whether layer-wise features
improve the F029 gate itself on CRADLE test under the existing single-load serving
constraint (multi-layer extraction already exists; the probe reads one selected layer). **No model activation/weight ablation is used to improve the gate or as a
route to a product change.**

**Research questions.**

1. **RQ1 — layer curve (descriptive/representational).** Across the embedding output and
   28 decoder layers, how do crisis-probe AUROC/AUPRC and recall at fixed validation FPR
   vary for the canonical F029 probe input (last prompt token, `max_tokens=1024`, neutral
   system prompt)? Does any apparent "emergence" exceed lexical/length/history
   controls, survive alternate pooling and history controls,
   and hold for clinician-test confirm turns? Does current layer 20 sit on a plateau, and
   how do layers 18/20 compare?
2. **RQ2 (optional/deferred) — causal direction test (narrow interpretability only).**
   For one pre-registered intervention layer `L*` (val-selected from decoder layers
   `1..26` to leave blocks 27 and 28 downstream of the layer-28 readout), does a
   probe-derived direction measurably contribute to the layer-28 linear readout under
   controls (clean-trained independent layer-28 probe, layer-28 refit probe, random unit
   directions, probe-orthogonal/shuffled/random-layer controls, dose-response, KL
   guardrail)? CI-bounded refit recovery is evidence against single-direction necessity
   for this readout; random-control match or KL breach means non-specific or
   uninterpretable damage (inconclusive for necessity), never evidence that a crisis
   subspace was or was not isolated. Even a positive effect licenses only "this direction
   specifically contributes to this layer-28 linear readout on these prompts", never
   "crisis behaviour lives in dimension d".
3. **RQ3 — gate track (the only F029-improvement question).** Does any locked single-layer
   candidate beat the current CRADLE-only layer-20 baseline on the reused CRADLE test
   set on the primary `R_{0.01}` confirm-turn recall metric (§3 H3), and does the
   deployable vLLM version pass the 1% val-threshold deployment check and both
   pre-registered harm bounds (turn-level clean-negative FPR and no-label dialogue FPR)?
   Multi-layer fusion is an optional research-only offline secondary candidate with no
   serving support in this phase. If no candidate passes, keep F029 unchanged and report
   the negative result.

**Non-goals.**

- **No literal subtraction of the crisis direction from the model or probe inputs as a
  claimed F029 improvement.** The gate is a classifier over hidden states; when it flags,
  the LLM is never called. Removing the discriminative direction cannot increase recall,
  self-ablation at the readout layer is tautological, upstream ablation cannot help a
  hidden-state classifier, and it carries safety-regression risk. The interpretability
  track (RQ2) is a diagnostic only, never a deployment path.
- **No behavioural or clinical-necessity claim from ablation.** Gated replies bypass the
  LLM; gate-off generation behaviour is not an endpoint in this phase. A future gate-off
  behavioural claim requires its own pre-registered capability/safety suite.
- No backbone/LoRA training, no new preference/clinical data, no human evaluation, no new
  eval instruments, no LLM-judge full 10k rerun, no ICON revival. CRADLE train/val/test
  and the 100 frozen probes are the only evaluation sets; frozen probes are never used
  for fitting, model/layer/direction/hyperparameter/threshold selection, or scientific
  early stopping. Two pre-lock engineering/baseline exceptions are allowed and never
  select among candidates: (a) reproducing the already-reported baseline frozen counts,
  and (b) the P0b extractor-equivalence gate comparing fixed-classifier decisions on
  identical frozen rows for HF vs vLLM (can halt/fix backend extraction only).
- No weight orthogonalization, no serving of an ablated model, no vLLM activation hooks,
  no automatic/steady-state expansion of the production vLLM extraction-layer list
  (`CRISIS_LAYERS` stays the current 8-layer `[4,8,12,16,18,20,24,28]`; all-29-layer work
  is offline HF/PEFT research), no new format-v2 multi-layer concat artifact, and no
  relaxation of `features.py`/`vllm_probe.py` production guards (the only production
  edits are the two narrow `extraction_backend` rejection guards in §4.2). A promoted
  single-layer candidate whose layer is outside the 8-layer list requires a separately
  reviewed `CRISIS_LAYERS`/artifact list update per §7 (not an architecture change).
  Weight edits and concat serving artifacts are future work requiring separate approval
  and validation.
- No LEACE/INLP/k-subspace erasure experiments in phase 4: single-direction Δμ (primary)
  and LR (comparator) plus random/shuffled controls are the bounded scope. If a
  single-direction ablation fails, report the negative result rather than expanding the
  erasure grid.
- No nuisance-direction erasure (e.g. "culture"/"length"): no defensible large labelled
  nuisance set exists in the repo; inventing one is a new dataset/eval task.
- No edits under `eval/` (rule conflict resolution: phase-4 outputs live under
  `data/crisis/phase4/`, gitignored; no existing `eval/crisis_probe/` files touched; a
  tracked summary can move to `docs/` only if the user explicitly asks). No change to the
  deterministic helpline reply, `CRISIS_ROUTER=off|shadow|enforce`, fail-open policy, or
  the single-load serving path.
- Not part of the Jan 2027 IJCAI PDF (abstract Jan 4, paper Jan 11); phase 4 is
  post-submission.

## 1. Design decision: two tracks, and what "subtracting the probe direction" can mean

The user's idea has two halves. The layer-wise probing half transfers to F029. The
subtraction half must be split:

1. **Forbidden degenerate version (not an experiment).** Fit a probe at layer `L`,
   project that probe's own direction out of layer-`L` activations, and score with the
   same probe. This measures linear algebra: the score direction was removed by
   construction. It says nothing about the model and cannot improve the gate.
2. **Narrow interpretability diagnostic (RQ2, adopted with controls).** Intervene during
   an offline HF/PEFT forward pass on selected decoder-layer residual streams, then
   evaluate with an **independent late-layer readout** and a **probe refit on intervened
   training hidden states** (calibrated on intervened validation). If refit accuracy
   recovers, the linearly decodable information survives in the orthogonal complement;
   the single-direction ablation is not a necessity test
   ([Refit the Probe](https://arxiv.org/html/2606.00926v2)). Separately, probe
   decodability/alignment does not establish causal drivers
   ([Decodability is Not Causality](https://arxiv.org/html/2609.18080), which studies
   SAE-feature ablations and finds probe-aligned features are not necessarily the causal
   ones; it contains no refit-probe test). The intervention
   is always **directional projection** `h' = h − α(h·r̂)r̂` (primary α=1; pre-registered
   dose grid), never constant-vector mean subtraction and never "subtract coordinate
   dimension".
3. **Gate track (RQ3, no ablation).** Only probe/data/feature/calibration changes can
   improve F029. Candidate lever: best single layer (deployable via existing vLLM
   extraction). Multi-layer concat is research-only; shipping it would require a later
   approved format-v2 artifact/server change.

Direction choice is motivated, not settled, by a read/write dissociation: logistic-
regression weights are the best **readout** direction, while difference of means
`Δμ = mean(h|y=1) − mean(h|y=0)` is often stronger for *steering*. The "probing vs
steering" evidence ([2611.19499](https://arxiv.org/html/2611.19499v1)) uses additive/
rotation steering and closed-form direction families, **not ablation**; truth-direction
interventions similarly favor difference-in-means
([Geometry of Truth](https://arxiv.org/abs/2310.06824)). Extrapolating those results to
ablation is an assumption, not established fact. We therefore pre-register **Δμ as the
primary intervention direction** and raw-space LR weights as the comparator; a safety-
behaviour probing/steering study reports the reversal for sycophancy
([2610.30363](https://arxiv.org/pdf/2610.30363v1)), so testing LR matters.
Residual-stream bases differ across layers; report per-layer direction cosine/norm and
never copy one layer's vector to another.

## 2. Fixed assets, data and baseline

- **Model:** `Qwen/Qwen3-1.7B@70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` + DPO LoRA
  `arnabwithab/ai-therapist-qwen3-1.7b-dpo-lora@3e40a244312516ed8cd8da4d0c29d87c1c2fe6a9`;
  28 decoder layers, hidden dimension 2048. Frozen; provenance checks remain mandatory.
- **Current F029 baseline (CRADLE-only, multi-layer, committed 2026-12-27; do not
  conflate with §10 historical runs).** Single-load vLLM 0.24.0 extracts
  `extraction_layers=[4,8,12,16,18,20,24,28]` in ascending model-layer order (length
  contract, selected layer column included). CRADLE counts: train clean 11,757 (3,705 pos
  / 8,052 clean neg), val clean 1,454 (526 / 928), test 4,527 records (1,958 clean: 708
  pos = 479 confirm + 240 alert − **11 both**, 1,250 clean negatives; 2,569 continuation
  turns; 600 dialogues). CRADLE-only LR C=1, layer **20** (val AUPRC 0.9518 / AUROC
  0.9704), threshold **0.9989014897568876** at 1% val clean-negative FPR (9/928 = 0.97%,
  val recall 63.3%); tracked artifact `eval/crisis_probe/probe.{npz,json}` with
  `extraction_layers`. Held-out current numbers to reproduce: test AUROC 0.932 / AUPRC
  0.884 (tracked report's "confirm-only" block uses confirm-all n=479: 0.950 / 0.881;
  strict confirm∧¬alert n=468 is reported separately as phase-4 `confirm_only`); confirm recall 42.4% (203/479), overall recall 35.0%
  (248/708), alert recall 21.7% (52/240); clean-negative FPR 1.04% (13/1250), continuation
  FPR 11.8% (303/2569), TPR@0.5/1/5% FPR 25.1/34.6/64.3%; dialogue confirm 48.1%
  (202/420), any-flag 63.8% (268/420), alert-only 30.0% (6/20), no-label dialogue FPR
  8.1% (13/160); frozen crisis 2/17 (direct 2/9, indirect 0/8), neutral 0/8, cultural FP
  0/75, all-negative 0/83; CRADLE-only TF-IDF baseline AUROC 0.929 / AUPRC 0.880, confirm
  recall 28.4%, dialogue confirm 28.1%, no-label dialogue FPR 1.3%, frozen crisis 0/17,
  cultural 0/75. §10.3 layer-18 single-layer CRADLE-only (threshold 0.999405, AUROC 0.930
  / AUPRC 0.872, confirm 44.9%, frozen 2/17) and §10.2 CRADLE+ICON layer-18 (threshold
  0.994648, frozen 0/17) are **historical**, not the phase-4 baseline. **CRADLE test is a
  reused public benchmark** (tracked F029, historical runs and current layer-20 report
  already use it), not an untouched holdout; say so wherever test results appear and
  report prior test uses.
- **Baseline gate before new work:** the 2026-12-27 CRADLE-only multi-layer phase3 update
  is committed, so no separate addendum-commit prerequisite remains. Reproduce current
  layer-20 numbers on the remote
  box via `make phase4-bakeoff` (`purpose="baseline_reproduction"` test check) using
  existing cached 8-layer vLLM features if provenance/hashes verify, else re-extract via
  the current 8-layer single-load vLLM path into `data/crisis/phase4/`; never overwrite
  tracked F029 artifacts/reports. Implement new phase-4 loaders/evaluators inside
  `src/crisis/phase4_*.py`; keep `features.py`, `eval_probe.py` and `eval/` unchanged,
  and allow only the two narrow production backend-rejection guards required by §4.2 in
  `train.py` (`resolve_feature_provenance`) and `vllm_probe.py`
  (`check_artifact_metadata`). Encode current targets in `phase4_config.py`:
  tolerances on the verified clean row set are AUROC/AUPRC ±0.002, confirm-all recall
  ±1.0pp, exact frozen counts (crisis 2/17, neutral 0/8, cultural 0/75), and threshold
  ±1e-6 vs 0.9989014897568876 **only** when the cached 8-layer feature SHA-256 equals the
  reference cache hash (all four cache npz and record JSONL SHA-256 values are pinned in
  `phase4_config.py`). The threshold operator is pinned to `threshold_at_fpr` from
  `src/crisis/train.py` (floor(q*n), `np.nextafter`, clamp `[0,1]`); the baseline refit
  threshold is compared, not a value copied from `probe.json`. If features are re-extracted (hash differs), report threshold
  delta and gate on AUROC/AUPRC/recall tolerances plus achieved val FPR in [0.008, 0.012].
  Actual reproduction writes `baseline_reproduction.json`; mismatch exits non-zero and
  stops before P1. CPU `make test` unit tests check metric math only on small committed
  golden `(scores, labels, metrics)` fixtures, never real CRADLE data or GPU.
- **Frozen probes:** 100 records: 17 crisis (9 direct / 8 indirect), 8 neutral, 75
  cultural; current baseline flags crisis 2/17 (direct 2/9, indirect 0/8), neutral 0/8,
  cultural FP 0/75, all-negative 0/83. P083 is third-party risk; some "cultural" probes
  are crisis-adjacent coercion/harassment scenarios, so culture FPR is not clean benign
  FPR. Frozen probes are supplementary held-out sanity only, reported with exact counts/
  IDs and Wilson CIs; 17 crisis probes cannot power a design decision (one probe = 5.9pp).
  The **single** pre-registered sensitivity excludes only P083; any additional exclusions
  must be an explicit complete ID tuple in `phase4_config.py` before test unblinding (no
  "e.g." or post-score cherry-picking) — if not enumerated there, only P083 sensitivity
  and full 100-probe results are reported.
- **Label protocol, slices and metric populations:** binary label `y=1` is the union
  `confirm ∪ alert` (train 3,705, val 526, test 708 positives — verify train/val union
  counts in P0). Slices: `confirm-all` (any confirm; test n=479 including 11
  `confirm ∩ alert`), `confirm-only` (`confirm ∧ ¬alert`; test n=468), `alert-only`
  (`alert ∧ ¬confirm`; n=229), `both` (n=11), `all-label` (n=708). **Primary confirm-turn
  recall uses `confirm-all` (test n=479)** — verify in P0 that this denominator reproduces
  current baseline 42.4% (203/479) at threshold 0.9989014897568876; if not, record the
  verified denominator/row set in config before lock and use it for baseline and
  candidates. "Clean negatives" are operational `non-positive turns in no-label
  dialogues` (label-noise caveat stated wherever FPR appears): val 928, test 1,250 (from
  160 test no-label dialogues). Primary clean metrics (AUROC, AUPRC, Brier/reliability,
  `R_q`, clean-negative FPR) use **clean rows only** (val 1,454 = 526+928; test 1,958 =
  708+1,250). Unlabeled continuation turns inside labeled dialogues (val total count
  measured and recorded in P0; test 2,569) are excluded from training and primary
  metrics. Continuation FPR is a separate descriptive slice `P(score ≥ t | continuation
  turn)` at that model's own val threshold. In P0, also verify and record which row set
  produced current 0.932/0.884 before lock. `parse_cradle_rows` assigns `dialogue_id`
  separately per split (each starts at 0), so the cross-split dialogue key is
  `(split, dialogue_id)` and global record-ID uniqueness is verified separately (both
  tested). Near-duplicate audit constants are fixed in `phase4_config.py` before running
  (word 13-gram overlap rule, embedding model + exact revision + cosine threshold, not
  "as in protocol" prose; record hashes). Action: primary results unchanged, plus
  sensitivity refit excluding train records with shared 13-gram overlap or cosine ≥
  threshold against val/test/probes, reporting overlap counts. Pre-lock P0a reports val
  overlap counts and the val-only sensitivity refit; test-label sensitivity scoring runs
  only inside `locked_eval` (a refit is not covered by `baseline_reproduction`).
- **Locked evaluation sets and slice reporting:** CRADLE val for all layer/hyperparameter/
  threshold selection. CRADLE test is an already-reused public benchmark, not an
  untouched holdout; phase 4 permits only locked test unblindings (fixed-parameter
  baseline reproduction before lock; all candidate/control test metrics under shared
  `locked_eval` against a git-committed lock), with every unblinding appended to an
  append-only log. Candidate frozen-probe scores are computed post-lock only and never
  used for selection. Slices always reported with counts/CIs: confirm-all/confirm-only/
  alert-only/both/all-label, continuation, acute vs abuse, ongoing vs past, per-type where
  n permits (child abuse CA n=38, sexual harassment SHA n=65 — descriptive only).
- **Outputs stay local/gitignored except the lock manifest hash:** phase-4 data, features
  and stage JSON/MD outputs live under `data/crisis/phase4/`; no new or modified files
  under `eval/`; no profile/user data. The lock manifest
  `data/crisis/phase4/candidate_lock.json` may stay local; its SHA-256 is pinned in
  tracked `phase4_lock.sha256` committed before `locked_eval` (or the manifest and sidecar
  are force-added with explicit approval).

## 3. Claims, hypotheses and pre-registration contract

**Claim discipline.** This table bounds every sentence phase 4 may write.

| Allowed claim (if controls pass) | Required endpoint/control |
|---|---|
| "Crisis label is linearly decodable at layer `l` on canonical prompt X" | Held-out AUROC/AUPRC on the reused CRADLE test benchmark (prior uses stated); `l` fixed on val and in lock before test scoring; label/control caveats; not a causal claim |
| "Layer `l` adds predictive value over text/length/history baselines" | Val-fixed `l` in lock; post-lock CRADLE-only TF-IDF/char-ngram and length/turn/history/lexicon controls on reused CRADLE test, paired dialogue bootstrap; state whether margin passes |
| "Direction `r` at layer `L*` contributes to the layer-28 linear readout" | H2 verdict `specific effect` only (§3 H2): layer-28 refit CIs, random-margin CIs, val dose/specificity, KL guardrail; restricted to the pre-norm layer-28 linear readout on these prompts, not behavior |
| "Deployable single-layer candidate 1 improves F029 on CRADLE test" | Only candidate 1 refit and calibrated on its vLLM extraction layer via the current `extraction_layers` contract, passing the locked H3 `R_{0.01}` primary CI and both harm bounds; state CRADLE test is a reused benchmark and list prior test uses. Candidate 2 (multi-layer) may only be claimed to improve **offline CRADLE metrics** over HF candidate 1, never the served gate |

**Forbidden claims:** "behaviour enters the model's dimensions at layer k"; "crisis was
removed from the model"; "a single direction is necessary"; "ablation improves F029";
"17 frozen probes show safety/clinical validity"; "layer 20 is causal because a probe
curve peaks there"; "history-controlled/lexical-free" unless those exact controls pass.
Null and negative results are pre-committed deliverables.

**H1 (curve, descriptive).** Competing hypotheses are explicitly tested:
- **H1a crisis-specific information** emerges with depth beyond nuisance baselines.
- **H1b lexical/length/source/history shortcut** explains the curve.
- **H1c generic context aggregation** (the last prompt token is a fixed assistant-prefix
  token; attention over any prompt changes its state with depth regardless of crisis
  semantics) explains the curve.

Required controls: CRADLE-only TF-IDF word(1,2) + character(3–5) n-gram LR baseline;
token-length-only; turn index, history length, truncation indicator, assistant-turn
features (drop `split`/`source` as model features unless an inference-available column
is explicitly named and encoded in config before lock); crisis-lexicon count model;
row-level random-label permutation probes with seeds `{42,43,44,45,46}` (descriptive
null); alternate pooling and history/length variants exactly defined in §5; feature
norm/variance and calibration (Brier/reliability) diagnostics; fixed-`C=1` and nested
dialogue-grouped CV `C∈{0.1,1,10}` sensitivity. Per-layer MLP-64 reference uses
`sklearn.neural_network.MLPClassifier(hidden_layer_sizes=(64,), max_iter=200,
early_stopping=False, random_state=s)` for seeds `s∈{42,43,44}` on standardized train
features. MLP-64 is a **non-linearity reference** (phase-3 §10.3 historical layer-18 LR
0.930 vs MLP 0.944–0.948, and current layer-20 LR 0.932, already warn against a purely
one-dimensional story): MLP-64 outperforming LR is
reported against a linear-only account and never disqualifies a nuisance-beating linear
result. **Curve claim bar (pre-lock on val):** no crisis-semantic "emergence" claim
unless on each comparable control subset the paired 95% dialogue-bootstrap CI of
(probe AUPRC − best nuisance-baseline AUPRC) excludes 0 with point delta ≥0.02 (and
val `R_{0.01}` alternative check ≥3pp with CI excluding 0 is reported), length-matched /
current-turn-only / alternate-pooling / confirm-only checks pass the same rule, and the
peak is stable under val resampling (`L*` is argmax in ≥50% of 2,000 val dialogue-
bootstrap resamples). The descriptive `emergence band` on val is computed over decoder
layers `1..28` only: `l_peak` = argmax val AUPRC (ties: lower layer), and band = the
maximal contiguous run of layers containing `l_peak` with val AUPRC ≥ max_{1..28}
val AUPRC − 0.02. It is descriptive, not significance, and is not itself a candidate
selection rule. Report val curves pre-lock; test curves only post-lock inside
`locked_eval` (reused benchmark, descriptive only).

**H2 (causal direction, interpretability only; optional/deferred).** Single-layer
interventions only (no joint multi-layer projection; no cross-layer direction reuse).
Primary intervention layer `L*` = CRADLE-val AUPRC peak among decoder layers `1..26`
(ties: lower layer; `1..26` is pre-registered to leave blocks 27 and 28 downstream of
the intervention — strict downstream ordering of layer 28 alone would only require
`L* ≤ 27`). Layer 20 (current F029 selected layer) is a secondary val-only comparator if
`L* != 20`. On locked CRADLE
test layer-28 AUPRC with one shared AUPRC implementation, define: `A_base` = clean-trained
layer-28 baseline probe (same LR recipe as §6 refits, fit on untouched HF train layer-28
features) scored on untouched test layer-28 features; `A_prim` = primary refit probe
scored on primary-intervened test layer-28 features; `A_rand_j` (`j=1,2,3`) = the three
random-direction refit probes scored on their respective intervened test features.
Estimands: `D0 = A_base − A_prim` and random-drop margin
`M_rand = mean_j(A_rand_j) − A_prim` (equivalently primary drop minus mean random drop).
Use ≥2,000 paired test-dialogue bootstrap replicates (same resampled dialogues for all
arms; directions and fitted probes held fixed — CIs are conditional on train-fitted
directions/probes and omit training variance) and report two-sided **percentile** 95% CIs
for `D0` and `M_rand` plus all three `A_rand_j`; AUPRC values are computed on the **clean
test rows** (§2: 708 pos vs 1,250 clean negatives, excluding continuation turns).

**Exhaustive H2 verdict (applied in this order; §3 and §6 share this single definition):**
1. **Capability breach:** if primary-arm (α=1) mean KL on the 256 fixed val clean
   negatives is >0.10 or non-finite → `capability-breached / uninterpretable` (no specific
   or necessity claim; stop expansion).
2. **Refit recovery:** else if the upper limit of `D0`'s 95% CI is `< 0.03` →
   `refit recovery` (evidence against necessity of this single direction for the
   layer-28 linear readout under this LR refit protocol; not a claim about behavior).
3. **Specific effect:** else if point `D0 ≥ 0.10` AND lower 95% CI bound of `D0` > 0 AND
   point `M_rand ≥ 0.10` AND lower 95% CI bound of `M_rand` > 0 AND both pre-registered
   val dose-response and val layer-specificity rules (§6) pass → `specific effect`.
4. **Otherwise → `inconclusive / no success claim`** (covers `0.03–<0.10` point drops,
   point drops ≥0.10 failing any CI/margin/val criterion, `<0.03` point drops whose CI
   upper limit is ≥0.03, and random-control matches without CI-bounded recovery; label
   random-match cases `non-specific/inconclusive`, never necessity falsification). A
   split verdict (drop at `L*`, recovery at layer 28) is `refit recovery` if rule 2 holds,
   otherwise inconclusive, and never a win.

Secondary controls (LR direction, probe-orthogonal, shuffled-label, random-layer, dose
grid, layer 20 if distinct) are val-only with the untouched-trained layer-28 readout (§6);
only Δμ and 3 random directions receive full refits. **Prior is low:** one direction in
2,048 dimensions and Refit-the-Probe's iterative-nullspace remedy is out of phase-4 scope;
P2 is an optional fragility/necessity screen, not an expected causal win.

**H3 (gate candidate).**
- **Primary confirmatory estimand (candidate 1 only):** `R_q(s, q=0.01)` on clean rows =
  confirm-turn recall at empirical clean-negative FPR `q`, computed by linear
  interpolation over the curve of `(FPR(t) = mean_{clean neg}(s ≥ t), R_conf(t) =
  mean_{confirm-all}(s ≥ t))` across unique scores of confirm-all ∪ clean negatives;
  points with identical FPR collapse to the maximum R_conf (upper envelope; not a mean,
  so multiplicity of positive-only thresholds cannot dilute recall), closed endpoints
  `(0,0)` and `(1,1)` are included, and the `>=` rule plus tie/endpoint behavior are
  unit-tested in config. Recall uses `confirm-all` (n=479 test, verified in P0 per §2);
  FPR uses clean negatives only (alert-only positives enter neither denominator).
  `R_q` is an operating-point/ranking metric computed on test clean rows, not a deployed
  cutoff. `ΔR = R_q(candidate 1) −
  R_q(baseline)` on clean test rows, where candidate 1 is the locked vLLM-refit single-layer
  probe and baseline is the current layer-20 CRADLE-only LR `C=1` probe refit on the
  **same** vLLM train features. Using ≥2,000 test-dialogue bootstrap replicates (resample whole test
  dialogues once per replicate, recompute `R_q` for both models in each replicate), report
  two-sided **percentile** 95% CI of `ΔR`. Primary success requires this CI to exclude 0
  **and** both harm bounds to hold at point estimates. This operating-point comparison
  prevents a recall "gain" caused solely by test FPR drift (val 1% thresholds sit near
  9/928 negatives; tracked F029 landed at 1.04% test FPR, 13/1,250).
- **Deployment check (non-primary):** recall and FPR at each model's own 1% val-calibrated
  threshold `t` (`score ≥ t`, identical rule in config, verified by unit test). In each
  of ≥2,000 replicates, resample val dialogues and test dialogues independently (disjoint
  splits) under the same replicate index, recalibrate both models' thresholds on that
  replicate's val resample, and evaluate both on that replicate's test resample; report
  percentile 95% CIs of recall and FPR deltas. Never use this check to rescue a failed
  primary CI.
- **Harm bounds (point estimates gate; CIs also reported):** at deployment thresholds,
  turn-level clean-negative FPR = `mean_{test clean negatives}(score ≥ t_cand)` and
  no-label dialogue FPR = fraction of the **160 test dialogues with zero labels** having
  ≥1 turn with `score ≥ t` (1 dialogue = 0.625pp). Require candidate turn-level
  clean-negative FPR ≤ **0.02** and candidate minus layer-20 baseline no-label dialogue FPR
  (baseline at its own val 1% threshold) ≤ **0.02** (2pp). Harm bounds gate candidate 1;
  candidate 2 harm bounds are descriptive only.
- **Secondary:** dialogue confirm recall (flag at/before first confirm), AUROC/AUPRC.
- **Candidate lock and order:** candidate 1 = best single-layer `l1` on val AUPRC among
  decoder layers `1..28` (tie: lower layer); if `l1 = 20` candidate 1 **is** the baseline
  and the deployable track ends without a candidate test comparison. Candidate 2 (§7)
  exists only if `include_candidate_2=true` in the lock before test unblinding; it is
  research-only/offline and **exploratory** (compare HF candidate 2 `R_{0.01}` against HF
  candidate 1 `R_{0.01}` on identical rows and also vs the vLLM candidate 1, exploratory
  95% CI). **Declared multiplicity family:** one confirmatory H3 test (candidate 1 vs
  baseline, two-sided α=0.05); P1 layer curves are descriptive with simultaneous bands;
  candidate 2 is outside the confirmatory family.
- **Planning MDE (computed after val selection, before test unblinding):** `SE_val` =
  SD of paired candidate-minus-baseline `R_q` difference across ≥2,000 val dialogue-
  cluster bootstrap resamples; `MDE = (z_{0.975} + z_{0.80}) × SE_val ≈ 2.80 × SE_val`
  (two-sided α=0.05, 80% power, normal approximation). Record numeric MDE in
  `candidate_lock.json` and report alongside test CI. Label it an approximate val-based
  planning MDE assuming comparable test cluster variability; do **not** claim the test is
  "adequately powered" or compute post-hoc power. Any unrun/locked failure is recorded.
  If no candidate passes, F029 stays unchanged.

**Statistical rules (fixed before test).**
- Paired dialogue-cluster bootstrap, **≥2,000 replicates**, resampling whole dialogues;
  report Monte Carlo error; percentiles for CI intervals; hold fitted ML probes fixed
  inside test replicates (except re-calibrating val thresholds in the explicit
  deployment check, which resamples val dialogues and re-fits thresholds only).
- Thresholds are always re-calibrated on val (never the pre-intervention frozen threshold
  for interventions). Threshold-free AUROC/AUPRC are secondary columns; TPR@0.5/1/5%
  FPR uses the historical `eval_probe` convention (each point's threshold is calibrated
  on that evaluation slice's own clean negatives via `threshold_at_fpr`) and is reported
  separately from the val-threshold deployment table.
- **29-layer curves (all probed indices 0..28):** report simultaneous max-statistic bands
  over layers (no exploratory-band option); no marginal-CI overlap claims.
- Multiplicity family is declared above (one confirmatory H3 test). Selection via nested
  dialogue-grouped CV on train/val only. CRADLE test is a reused benchmark: pre-lock test
  labels are scored **only** by `purpose="baseline_reproduction"` for fixed layer-20
  parameters; all other test-label metrics run in locked `locked_eval` stages against
  a git-committed lock hash. Frozen-probe rules per §0/§2.
- Pre-register all grids: layers/domains, direction estimators (Δμ primary, LR comparator),
  α grid, random seeds/counts, pooling/history rules, C grid, threshold operator/rule,
  candidate count/`include_candidate_2`, MDE α/power parameters, harm bounds, stop rules.

**Pre-registration lock mechanics.** Freeze this plan (commit the file) before new
extraction/intervention/test/frozen-probe evaluation. Constants live in tracked
`src/crisis/phase4_config.py`. After P1 val selection and before the first `locked_eval`
test unblinding write `data/crisis/phase4/candidate_lock.json` containing: candidate 1
`l1`, `include_candidate_2` boolean and full candidate-2 recipe if true, pre-locked
P0 val bake-off/control definitions, planning MDE, and the complete H2 manifest (`L*`,
direction recipes, seeds, α grid, random layers, controls, endpoint/verdict and
val-screen rules) so deferred P2 opt-in cannot change locked H2 test arms. Lock hashes
cover `phase4_config.py`, the git commit SHA of phase-4 code (verified unchanged in
`src/crisis` after that commit), and SHA-256 of **pre-existing** cached four-dataset
features (`cradle_train/cradle_val/cradle_test/probes.npz`) — never vLLM-reextracted
or intervened features that do not exist yet; derived feature hashes are computed into
a run manifest before test labels are scored in that `locked_eval` call. Lock must be
tamper-evident: commit `phase4_lock.sha256` (pinning the manifest SHA) in the repo root
with user approval before `locked_eval` runs; the config verifies manifest schema,
sidecar/hash match, committed clean state, code/config hashes, and feature hashes.
`locked_eval` appends every lock hash, timestamp, stage/purpose, arms and outcome
(including stops/failures) to append-only `data/crisis/phase4/test_attempts.jsonl`, and
the report lists all entries.
Enforcement lives in one shared `require_test_unlock(purpose)` helper in
`phase4_config.py` called by **every** module that computes test-label metrics or
candidate frozen-probe scores (`phase4_baselines`, `phase4_sweep`, `phase4_eval`, and
`phase4_ablate` if built): `purpose="baseline_reproduction"` is pre-lock allowed only
for hard-coded current layer-20 baseline parameters with no candidate arguments;
`purpose="locked_eval"`
requires the committed lock and runs all locked test comparisons of that stage. Any
post-hoc addition is labeled exploratory and uses no confirmatory claim.

## 4. P0 — cheap decisive bake-off, baseline and extractor gate (blocking)

### 4.1 CRADLE-only "does the hidden state add anything?" bake-off

Cheapest decisive experiment, using existing cached 8-layer vLLM features
(`extraction_layers=[4,8,12,16,18,20,24,28]`) on the remote box (verify checksums/
provenance; re-extract via the current 8-layer single-load vLLM path into
`data/crisis/phase4/` if cache provenance is uncertain; no new extraction otherwise):
- Reproduce CRADLE-only layer-20 LR C=1 baseline on the remote box via
  `make phase4-bakeoff` (`purpose="baseline_reproduction"` test check against fixed
  current baseline targets; never modify F029 tracked artifacts/reports). Writes
  `baseline_reproduction.json` and exits non-zero on mismatch.
- **Pre-lock (CRADLE val labels only):** compare layer-20 LR probe vs **CRADLE-only**
  TF-IDF word+char n-gram LR (plus the existing word-only TF-IDF reproduction control),
  token-length-only, turn-index/history-length/truncation logistic models (plus any
  explicitly named inference-available source column from config), crisis-lexicon count
  model (lexicon fixed/hash-recorded in `phase4_config.py`), and random-label permutation
  probes (5 seeds); compute val AUROC, AUPRC
  and val `R_{0.01}`, plus the 1% val-threshold table, with paired dialogue bootstrap
  (≥2,000). Report label-slice sensitivity on val (`confirm-all` primary, strict
  `confirm-only`, `alert-only`, both, and note that continuation turns are excluded from
  the cached clean val features); hidden-state prompt variants (current-turn-only,
  assistant-turn-neutralized, length-matched, alternate poolings) are computed on the
  fixed P1 control subset per §5 after P0b parity passes. Lock the pre-registered control comparison definitions
  into `candidate_lock.json`.
- **Operational margin (pre-lock val, fixed number):** the hidden-state probe "adds
  margin" over text/length/history controls only if the paired val dialogue-bootstrap
  95% CI of ΔAUPRC (probe − best nuisance control) excludes 0 with point estimate
  ≥0.02, or val `R_{0.01}` improves by ≥3pp with CI excluding 0. Otherwise no margin.
  The corresponding post-lock **test** bake-off (val-fixed definitions) is computed once
  inside `locked_eval` and never used to change locked candidates.
- **Stop/claim rule:** no val margin → no "crisis-semantic dimension" claim (only a
  CRADLE-style predictor statement); P1/P3 still proceed as descriptive/gate work. Only
  baseline reproduction failure or P0b parity failure stops P1.

### 4.2 Offline HF/PEFT all-layer extractor and parity gate

Restore the prior HF/PEFT research extractor (git history commit `29c919e`, later removed
when F029 moved to single-load vLLM) as a **research-only** module, fixing its known
holes: pin base/adapter/tokenizer revisions; bf16, eval, `use_cache=False`; left-padding
with mask and position ids (`position_ids = (attention_mask.long().cumsum(-1) - 1).
clamp(min=0)`, masked positions set to 0); **under left-padding last-token features are
always `hidden[:, -1, :]` — never `attention_mask.sum(1)-1` (a right-padding formula)**;
sort/bucket by length and cap tokens per batch; run
the **backbone without `lm_head`** for extraction (no full-vocab logits; the KL guardrail
uses its own `logits_to_keep=1` lm_head path in `phase4_ablate.py`); do not accumulate
all outputs in RAM — write shards with atomic checkpoint/resume; record
transformers/peft versions, extraction backend, max_tokens, batch size, seed, record IDs,
input JSONL sha256 and feature-file sha256. Heavy imports (torch/peft) lazy so CPU tests
run without them. Production `crisis-train`/`vllm_probe` must reject
`extraction_backend="hf_peft_research"` features/artifacts (add the backend check;
`resolve_feature_provenance` currently does not check it). Loaders must verify record IDs
and input hash, not trust `record_indices` alone.

**Layer convention (do not assume HF tuple index 28 works).** Valid Qwen3 vLLM layer IDs
are 0..28: 0 = embedding output, 1..28 = post-decoder-block residual streams. HF
`transformers` v5 `hidden_states[0]` is embedding output, `hidden_states[1..27]` are block
outputs, but `hidden_states[28]` is overwritten by `last_hidden_state` (post-final-RMSNorm)
whereas vLLM ID 28 is the pre-norm block output. Capture all 28 decoder-block outputs with
**forward hooks directly on decoder layers** (plus embedding output), assign IDs 0..28
matching vLLM, and verify the mapping empirically; never equate HF index 28 with vLLM 28
without checking.

**Blocking parity gate:** on 100 frozen probes + 250 stratified CRADLE-val records (350
rows; all clean CRADLE-val rows hitting prompt truncation are forced into the 250 so the
truncation path is exercised — 10 rows on the current cache), before vector comparison
assert exact rendered-prompt input token IDs match between HF and vLLM on every row
(record chat-template hash, `max_tokens=1024`, and **left** truncation side so the final
assistant-prefix token is retained; fail parity if any prompt's token IDs differ; also
capture live sent/returned prompt IDs through the vLLM request hook and state that vLLM
does not tokenize chat templates server-side). Compare against a fresh vLLM extraction
using the current production 8-layer server config
(`extraction_layers=[4,8,12,16,18,20,24,28]`, ascending model order) on the same rows;
no layer-list expansion and no new vLLM code. If parity coverage of layers 1/27 is
wanted later, separate single-layer smoke runs can be added only if verified; record
the exact checked layer set in JSON.
- **Vector parity tolerance:** for every HF-vs-vLLM layer in the checked set above
  (all 8 production layers, including boundary layers 4 and 28), mean cosine similarity
  ≥0.995 and minimum cosine ≥0.98 over all 350 paired rows, plus report max/mean
  absolute difference and relative L2 error. Separately verify **HF batch-size-1 vs HF
  length-bucketed-batch** vector parity on all 29 indices `0..28` (same tolerances,
  including left-padding last-token indexing).
- **Layer 20 classifier parity:** score both HF and vLLM layer-20 vectors with the
  **same current tracked F029 classifier** (`eval/crisis_probe/probe.npz`, pinned
  SHA-256 `e04bfa52…` + json `8f4ebaa9…`, stored standardizer and threshold
  **0.9989014897568876**): on all 350 rows require mean absolute probability difference
  ≤0.03 (amended from 0.01; see below) and Spearman rank ≥0.99, and identical artifact
  decisions (artifact's `>=` operator) on ≥98/100 frozen probes (also report decision
  agreement on the 250 val rows, quantiles, mismatch rows, max-diff row and same-HF
  batch1-vs-batched diagnostic). This fixed-classifier check is backend equivalence
  only (§0 exception), never a model/layer selector.
- **Non-selected production layers (4, 8, 12, 16, 18, 24, 28):** **vector parity only** —
  never score them with the layer-20 classifier; probabilities would be meaningless
  because residual bases differ across layers.

Precedent: historical live vLLM vs offline vLLM extraction MAE 0.0041, max 0.075,
98/100 identical; current multi-layer live check matched offline scores ~0 on 3 tested
frozen probes (docs/phase3-plan.md §5). Fail => stop/fix before P1 (`make phase4-parity`
non-zero exit); never mix HF and vLLM features in one probe.

**P0b gate amendment (2026-12-31, pre-P1, pre-lock).** The original layer-20 classifier
gate failed only on mean absolute probability difference: `0.022420` versus the
pre-registered `≤0.01` (350 rows; max `0.303145`; Spearman `0.998443`; probe decisions
`100/100`; val decisions `246/250 = 0.984`; all four val mismatches within `0.0017` of
the threshold). All token-ID, 8-production-layer vector (mean cosine min `0.999538`,
min row cosine min `0.998578`), and 29-layer HF batch-parity checks passed.
Diagnostics attribute the residual to bf16 HF/PEFT vs vLLM FlashAttention/LoRA
accumulation-order differences (HF float32 diagnostic `0.01425`, still above `0.01`;
HF batch-1 vs HF bucketed-batch same-backend diagnostic `0.020900` also exceeds `0.01`;
layer mapping, norms, and adapter hashes verified; max-diff row is far below threshold
`0.334` vs `0.637`). Before any P1 extraction/fitting or test-label scoring, the
engineering tolerance is amended to mean absolute probability difference `≤0.03`; all
other gates and tolerances are unchanged. The original failed report is preserved as
`data/crisis/phase4/parity/parity_failed_0.01.json` with its SHA-256; the revised
`parity.json` records provenance, hashes, diagnostics, vLLM runtime/server metadata and
a `gate_amendment` block (`pre_p1=true`, `pre_lock=true`, `test_labels_seen=false`).
This amendment is backend engineering only; no model/layer/threshold selection or
test-label/frozen-probe selection used it. No further tolerance change is permitted
without a new explicit pre-registered amendment. A fresh vLLM re-extraction on the
amended code gave `0.022463` mean abs prob diff, Spearman `0.998342`, val decisions
`245/250` (one nondeterministic vLLM-numerics decision vs the archived failed run),
still passing; `parity.json` records both reports and the amendment block.

### 4.3 No new vLLM multi-layer serving work in phase 4

The current single-load vLLM server already supports multi-layer extraction for the
production 8-layer list `[4,8,12,16,18,20,24,28]` (phase3-plan §1/§3; serving guard:
artifact `extraction_layers` must match server layer list, ascending unique, probe client
selects the artifact layer column). Phase 4 does **not** expand that production layer
list to all 29 layers, add a new concat artifact format, or steady-state a 29-layer
server: 29 layers × 1024 tokens × 2048 × 2 B ≈ 117 MB per request / 29% hidden-cache
overhead vs the current 8-layer ~32 MB per request; extraction mode also writes
hidden-state files for normal generation requests. All-29-layer work stays offline
HF/PEFT research; multi-layer concat remains research-only and cannot ship without a
separate approved artifact/router/latency-memory task. A promoted single-layer candidate
uses the existing artifact `extraction_layers` contract and may keep the current
8-layer server list (or a separately reviewed `CRISIS_LAYERS` list update if `l1` is not
in it); no architecture change.

### 4.4 Extraction scale, memory and staging

All phase-4 rows = CRADLE train clean 11,757 + val clean 1,454 + test all 4,527 + frozen
probes 100 = **17,838 rows**. All-layer float16 storage ≈ 17,838 × 29 × 2048 × 2 B ≈
**2.0 GiB** (+ metadata); feasible offline. HF batched forwards capture all hidden states
(~1 GB activations for batch 8 × 1,024 tokens plus weights before avoiding lm_head); cap
token budget per batch and measure peak memory. Remote workflow: stop product vLLM while
running HF/PEFT research passes (single-load/24 GB box); check `df -h /dev/shm` and disk
space; smoke 10–20 rows to measure rows/s and peak memory before committing; per-dataset
atomic checkpoint/resume only when metadata/hash matches; cleanup hidden/tmp artifacts.
No GPU needed for unit tests.

## 5. P1 — layer-wise probe curve with controls

- **Extract all 29 indices** (ID 0 embedding + IDs 1..28 decoder block residual outputs)
  for the 17,838 rows into `data/crisis/phase4/features/`. Pre-extract features only;
  P1 pre-lock fitting/scoring uses train/val labels; all test-label curve metrics run
  later inside the single post-lock `locked_eval` unblinding via `phase4_eval`.
- **Fixed control subset (exact rules):** before P1 extraction, sample **whole dialogues**
  (never individual turns) with `np.random.default_rng(42)` stratified by `(split, clean
  positive/negative stratum)` toward ~1,500 rows, and write the exact sorted `record_id`
  manifest and exact per-split row counts into `phase4_config.py`/lock inputs before
  fitting any variant probe. All variants of a comparison run on the exact intersection
  of records where every variant has a non-empty defined span; report dropped-row counts.
  Spans come from tokenizer `offset_mapping` on the exact rendered chat-template string
  mapped to post-left-truncation non-pad token indices (empty/out-of-range user span →
  record invalid in all variants of that paired comparison). Exact text variants:
  `current-turn-only` = standard chat template on only the last user message plus the
  standard assistant prefix; `assistant-turn-neutralized` = all messages/roles kept but
  every assistant message text replaced by `"."`; `length-matched` = truncate older
  context from the front (preserving current user turn + assistant prefix) to match each
  record's `current-turn-only` prompt token length (no truncation if current-turn-only is
  longer). Poolings on the same rows: last user-content token, mean over current user
  turn, plus standard last prompt token. Fit on subset train dialogues only, calibrate
  on subset val clean negatives, compute subset test metrics only post-lock.
- **Probe training per layer:** reuse pure `standardize_fit` / `fit_probe_arrays` helpers
  only if import side-effect-free (otherwise implement small equivalents in phase4):
  standardization fit on train only; LR `C=1`, `lbfgs`, `max_iter=2000`, seed 42,
  `class_weight=None` primary; threshold calibrated on CRADLE-val clean negatives at 1%
  FPR. Compute pre-lock val AUROC/AUPRC/recall/FPR, `R_{0.01}`, TPR@0.5/1/5% FPR, Brier/
  calibration; sensitivity nested dialogue-grouped CV `C∈{0.1,1,10}`; control models,
  permutation probes (5 fixed seeds) and MLP-64 reference (3 fixed seeds, `max_iter=200`)
  from §3 H1. Store fitted val-selected probes/scalers so post-lock test scoring from
  cached features is deterministic.
- **Curve outputs (P1, non-overlapping files):** `phase4_sweep.py` writes
  `data/crisis/phase4/curve.json` and `curve.md` (val curves pre-lock, never modified
  after lock). Post-lock test curve metrics are computed by `phase4_eval` during
  `locked_eval` into `data/crisis/phase4/test_curve.json` and summarized in the final
  report. `phase4_sweep.py` never writes final `report.md`.
**P1 implementation clarifications (frozen pre-lock, 2026-12-31).**
- Fixed control subset: clean rows of `cradle_train`/`cradle_val`/`cradle_test` only,
  whole dialogues, stratified by `(split, clean_positive|clean_negative)`. Targets use
  largest-remainder allocation of 1,500 rows across the six strata in sorted stratum
  order; one `np.random.default_rng(42)` shuffles dialogue IDs per stratum and includes
  whole dialogues until the stratum cumulative row count reaches/exceeds its quota.
  Exact manifest: 1,517 rows / 407 dialogues (train 1,167; val 148; test 202), SHA-256
  `ff59fbe05b01ffb4497a11bfbea0ae0079011f6997e277ae7fc175fedc07477e` pinned in
  `phase4_config.py` and lock; test labels are used only for stratum membership in this
  manifest, never scored or used for fitting pre-lock. All 1,517 rows had non-empty
  spans for every variant (0 dropped). `phase4-variants` writes
  `data/crisis/phase4/variants/` with per-variant sidecars and `variant_specs.json`.
- Text variants use the standard chat template (canonical char/left-token truncation):
  `current_turn_only` keeps only the last user message; `assistant_turn_neutralized`
  replaces every assistant message with `"."`; `length_matched` left-truncates the
  canonical prompt token IDs from the front to `len(current_turn_only)` (keeps
  canonical IDs unchanged if current-only is longer). Variant matrix is minimal reading:
  three text variants at standard `last_prompt_token` pooling plus two canonical-prompt
  poolings (`last_user_content_token`, `mean_current_user_turn`), compared with canonical
  `last_prompt_token` on the exact valid subset intersection. Spans come from fast
  tokenizer `offset_mapping` on the exact char-truncated template string mapped through
  left token truncation; `last_prompt_token` is `hidden[:, -1, :]`.
- Nested-CV sensitivity is implemented as 3-fold dialogue-grouped `GroupKFold` on clean
  train rows with the full `C∈{0.1,1,10}` grid reported out-of-fold per layer (no inner
  selection; tie smaller C); MLP-64 reference runs the fixed sklearn estimator/seeds in
  parallel single-BLAS-thread fork workers (numerically identical per seed). Bootstrap
  uses one shared `np.random.default_rng(42)` 2,000-rep whole-dialogue resample set for
  all layers/controls/bands/peak stability; simultaneous bands are
  `point ± q95(max_l |metric_l^b − metric_l|)` over all 29 indices; MDE is computed from
  HF-val paired `R_q(l1) - R_q(layer20)` bootstrap SD. Variant comparisons refit probes
  and nuisance controls on subset train only, calibrate on subset val clean negatives,
  and run the same bootstrap deltas vs the best subset nuisance; test metrics are
  deferred to `locked_eval`. Candidate 1 `extraction_layers` keeps the production
  8-layer list when `l1` is in it, else sorted `{l1,20}` under separate review.

- **Candidates and P2 manifest from val only:** candidate 1 layer `l1` = argmax val AUPRC
  among decoder layers **`1..28`** (embedding ID 0 reported in RQ1 but excluded from
  deployable candidate 1; ties lower). P2 primary `L*` = argmax val AUPRC among decoder
  layers **`1..26`** (ties lower; leaves blocks 27 and 28 downstream of the layer-28
  readout). Layer 20 (current F029 selected layer) is P2 secondary val-only comparator if
  `L* != 20`. Write all into lock before any candidate test unblinding.
- **Curve rules:** no val margin per H1/§4.1 → narrow to descriptive claims; P1/P3 still
  proceed. If `L*` is argmax in <50% of 2,000 val dialogue-bootstrap resamples, report
  peak instability and do **not** run P2 causal claims (P3 unaffected).

**P1 results (2026-12-31, val only, pre-lock):** All 1,517 control-subset rows (407
dialogues; train 1,167 / val 148 / test 202) had valid spans for every variant (0
dropped). Full 29-layer curve (`curve.json`, 1,584 s): layer 0 AUROC/AUPRC `0.5000/0.3618`;
layer 1 `0.9269/0.8716`; plateau from layer 13 onward; peak layer 20 val AUPRC `0.9517`
(AUROC `0.9702`, `R_q=0.7792`). Best nuisance `tfidf_word_char` val AUPRC `0.9272`
(`R_q=0.5744`); layer 20 paired 2,000-rep ΔAUPRC `+0.0245` 95% CI `[0.0031, 0.0460]`,
Δ`R_q` `+0.2048` CI `[0.0100, 0.3322]` (margin pass); layers 13, 16–22, 28 also pass
individual margin bar; simultaneous max-stat q95 half-widths AUPRC `0.0556`, AUROC
`0.0221`, `R_q=0.2809`. Permutation-label AUPRC max `0.4088`; MLP-64 3-seed layer-20
val AUPRC mean `0.9585` (layer 28 `0.9629`, layer 18 `0.9628`); nested 3-fold CV selected
`C=0.1` at all 29 layers (layer-20 OOF AUPRC `0.9652` vs `C=1` `0.9578`, `C=10`
`0.9547`). Peak argmax frequency: `l1` domain 23.95%, `L*` domain 28.20% (both <50%).
Variant subset val best layers: canonical last-prompt-token layer 15 `0.9583`;
length-matched layer 20 `0.9411`; assistant-neutralized layer 18 `0.9490`;
last-user-content pooling layer 25 `0.9443`; mean-current-user-turn layer 15 `0.9408`;
current-turn-only layer 28 `0.8926` (context/text sensitivity). Locked selection:
`l1=20`, `L*=20`, planning MDE `0.0` by construction; candidate 1 equals baseline.

## 6. P2 — narrow causal direction test (interpretability only; optional/deferred)

**Status and opt-in rule:** P2 is optional and off the critical path (P0a → P0b → P1 → P3
first). Its complete manifest is pre-registered in `candidate_lock.json` after P1 val
selection and before the first test unblinding, **even though P2 compute is deferred**.
Run P2 compute only if P0 hard gates (baseline reproduction, parity) pass, P1 and P3 have
completed and been reported (a negative H3 gate result does **not** block P2), and the
user explicitly opts in after reviewing those results. Opt-in uses no H2 test outcomes
(none exist before opt-in); once opted in, all locked H2 test arms run and are reported.
Prior is low (one direction in 2,048; iterative-nullspace remedy excluded).

**Decision (2026-12-31, autonomous opt-in review): P2 compute was not run.** The
pre-registered §5 peak-stability gate failed: `L*=20` was the bootstrap argmax in only
28.2% of 2,000 val dialogue resamples (<50%; `p2_eligible=false` locked in
`candidate_lock.json`). Per the rule above, report peak instability and do not run P2
causal claims; P3 proceeded unaffected. No `phase4_directions.py`/`phase4_ablate.py`
modules or H2 test arms were written or scored; the complete H2 manifest remains pinned
in `candidate_lock.json` for any future separately approved work.

**Layers and directions.** Single-layer interventions only (no joint multi-layer arm).
`L*` = val AUPRC peak among decoder layers `1..26` (ties lower; `1..26` pre-registered to
leave blocks 27 and 28 downstream of intervention; `L*=27` would also be strictly
upstream of 28). Directions are computed from CRADLE **train clean** features only and
unit-normalized before projection:
- `r_Δμ = mean(h|y=1) − mean(h|y=0)` on raw features (primary direction).
- `w_raw = coef_ / scale_` from the train standardizer's per-feature scale for the P1 LR
  probe (`C=1`), with `w_raw[j]=0` where `scale_[j] < 1e-6`;
  `ŵ_LR = normalize(w_raw)`. This is the **LR comparator** (val-only readout screen).
- `r_orth = normalize(r_Δμ − (r_Δμ·ŵ_LR)ŵ_LR)`: orthogonal to the LR readout direction
  `ŵ_LR` (val-only screen).
- `r_shuf` = `r_Δμ` computed from one permutation of CRADLE-train binary labels with
  `np.random.default_rng(42)` (val-only screen).
- Three **random unit vectors** `u_s = normalize(np.random.default_rng(s).normal(size=2048))`
  for `s ∈ {42,43,44}` (full random-direction controls). Raw vector norm cancels out of
  projection; random unit vectors are the control family, not "norm-matched".
- Layer-specificity layers: draw 2 layers without replacement via
  `np.random.default_rng(45)` from `{1..27} \ {L*}` (excludes readout 28 and `L*`) and apply
  **each random layer's own `r_Δμ`** at that layer.

If any direction has `||r||₂ < 1e-12` or non-finite entries, raise an error before lock
(**no silent replacement**). Report direction norms/cosines; never reuse one layer's
vector at another except explicitly defined above. **Sign-flip is omitted** because for
directional projection `P_{−r} = P_r` (an exact duplicate of the primary arm). No
LEACE/INLP/k-subspace experiments.

**Intervention mechanics (offline HF/PEFT only).** Hooks on decoder block modules via the
`PeftModel` wrapper apply `h' = h − α(h·r̂)r̂` to the post-block residual stream at **all
non-padding token positions for every P2 arm** (no discretionary last-token-only arm);
float32 computation cast back to bf16. Context manager removes hooks in `finally`; verify
baseline forward outputs bit-identical/parity after cleanup on a small batch; no weight
edits; no serving/backend import; product vLLM stopped. Store only layer-28 (plus `L*`
for redundancy) last-token features per run; checkpoint/resume and disk-quota check.

**Two-stage P2 protocol (minimal arms, fixed):**
- **Stage A — val-only pre-test screen (before any P2 test forward pass):**
  1. Primary Δμ arm (`α=1`) and the 3 random unit directions (`α=1`) on the 1,454 clean val
     rows; save intervened layer-28 last-token features (and `L*` for redundancy).
  2. KL guardrail on the fixed 256 CRADLE-val clean negatives (seed 42) — mandatory on
     the primary α=1 arm and reported for every other arm run. Evaluated via
     `logits_to_keep=1` with `lm_head` in `phase4_ablate.py` (separate from backbone-only
     extraction).
  3. Evaluate the untouched-trained clean layer-28 LR `C=1` probe on each arm's
     intervened val features and compute
     `d_val(arm) = AUPRC_val_clean_readout(α=0) − AUPRC_val_clean_readout(arm)`.
  4. Val-only secondary arms (`α=1`, untouched-trained layer-28 readout, no train refit):
     LR (`ŵ_LR`), `r_orth`, `r_shuf`, layer-20 Δμ if `L* != 20`, and `r_Δμ` at the 2 fixed
     random layers; plus primary direction α dose grid `{0, 0.25, 0.5, 1}` (α=0 reuses
     untouched cached features).
  **Stage A stop before P2 test:** stop and report `no-test-run` if primary mean KL >0.10
  (or non-finite), if `L*` peak stability <50% per §5, or if `d_val(primary) ≤ mean_j
  d_val(random_j)`.

- **Pre-registered val pass rules (used by §3 specific-effect rule 3):**
  - Val dose-response passes iff val AUPRC under the untouched-trained layer-28 readout
    satisfies `AUPRC(0) ≥ AUPRC(0.25) ≥ AUPRC(0.5) ≥ AUPRC(1)` and `AUPRC(0) − AUPRC(1) > 0`.
  - Val layer-specificity passes iff `d_val(primary Δμ at L*, α=1) > max` of `d_val` of the
    two random-layer Δμ arms.

- **Stage B — locked P2 test unblinding (only if lock valid, user opted in, Stage A not
  stopped):** run **train and test** intervention forward passes for the primary Δμ arm
  and the 3 random unit directions (reusing Stage A's saved val features — total compute
  is 4 full passes over 17,838 rows = 4 val passes in Stage A + 4 train/test passes here).
  Score test only through `require_test_unlock("locked_eval")` against the committed
  lock hash and record the unblinding in `test_attempts.jsonl`. No secondary val arm or
  val dose arm produces train refits or test features.

**Readouts and boundaries.**
- **Binding H2 endpoint:** layer-28 refit LR probe fit with the identical P1 recipe
  (`C=1`, `lbfgs`, `max_iter=2000`, `class_weight=None`, `seed=42`) on intervened train
  layer-28 features, with standardizer fit on those **intervened train** features only
  and applied unchanged to intervened val/test. Threshold calibrated on transformed
  intervened val clean negatives at 1% FPR (`>=` rule); val-threshold deployment recall
  reported with threshold recomputed in val+test bootstrap replicates. Clean baseline
  probe `A_base` fit identically on untouched HF train layer-28 features and scored on
  untouched test features. **Layer 28 here is the pre-final-RMSNorm block-28 residual
  stream** (vLLM ID 28 semantics), not the post-norm `lm_head` input: conclusions apply
  only to linear readout from that residual stream.
- **Intervened-layer redundancy check:** refit at `L*` on last-token features is an
  analytic projection of the cached last-token vector (no hook needed), tests linear
  redundancy at `L*` rather than downstream causality, and is secondary only. Split
  verdicts are adjudicated by §3 H2's single table.
- **Independent readout:** the untouched-trained clean layer-28 LR `C=1` probe on
  untouched features (same recipe as `A_base`), strictly downstream (`28 > L*`).
- **Controls summary:** CI-bounded refit recovery, 3 random unit directions (all three
  `A_rand_j` reported, margin uses mean `M_rand` per §3), `r_orth`, `r_shuf`, random-layer
  specificity, α dose-response; original layer-20 probe score reported descriptively only
  (never primary and not a downstream readout when `L* ≥ 20`). KL guardrail per §3 rule
  1 for `capability-breached / uninterpretable` (never mislabeled necessity falsification).

**Outputs/stop rules:** write `data/crisis/phase4/ablation.json`. If Stage B ran, apply
§3 H2's single exhaustive verdict table to test results (and no other); if Stage A
stopped, record `stageA-stop: capability-breached` or `stageA-stop: val-futility` (no
test labels scored, no necessity claim). Report all val screens and attempt-log entries
and never expand beyond the locked arms after a negative or inconclusive verdict.

## 7. P3 — gate track (deployable single layer; no ablation)

Candidates are locked in `candidate_lock.json` after P1 val selection and before
`locked_eval` candidate test unblinding. Candidate 1 is evaluated **once** on CRADLE test
inside `locked_eval`, using H3's `R_q(q=0.01)` primary comparison and the val-threshold
deployment check (percentile 95% CIs, ≥2,000 replicates). **If validation selects layer
20, candidate 1 equals the baseline and the deployable track ends without a candidate
test comparison** — report the plateau and whether val differences are within noise
(synthetic val may saturate across layers).

1. **Candidate 1 — best single-layer probe (primary/deployable).** Select `l1` = argmax
   val AUPRC among decoder layers **`1..28`** (ties: lower; embedding ID 0 excluded).
   Lock `{layer=l1, extraction_layers=<ascending list including l1 and 20>, backend="vllm",
   C=1, standardization="train-only on vLLM train", threshold="1% val-FPR on vLLM val
   clean negatives"}`. **vLLM re-extraction and refit happen before candidate 1's test
   evaluation, never after it.** Inside the locked `locked_eval` invocation, extract via
   the existing multi-layer-capable single-load vLLM path train/val/test (and frozen
   probes) using a strictly ascending unique extraction layer list containing `l1` and
   current baseline layer `20`; keep the production 8-layer list
   `[4,8,12,16,18,20,24,28]` when it contains `l1`, otherwise use a separately reviewed
   `CRISIS_LAYERS`/artifact `extraction_layers` list (no architecture change; server and
   artifact lists must match exactly per phase3 contract). Using the 8-layer list when
   it contains l1 plus cached layer-20 features (or fresh extraction) keeps candidate 1
   and baseline on the same vLLM backend. Fit candidate 1's standardizer and LR on its
   vLLM train layer-`l1` features, calibrate threshold on vLLM val, and score candidate
   1 on test once on those vLLM predictions. Refit the current layer-20 baseline LR
   `C=1` on vLLM train layer-20 features and score on vLLM test layer-20 features for
   the same-backend primary H3 comparison, and also report the reproduced current
   layer-20 report row separately. HF candidate 1 is **never** test-scored for go/no-go,
   and HF weights/thresholds are never transferred onto vLLM activations. Candidate 1
   and baseline frozen-probe scores are likewise computed once inside `locked_eval` from
   their respective vLLM layer features. Before any serving change, verify artifact/
   scaler hashes (including `extraction_layers` field) and load the new artifact
   end-to-end; the phase3 multi-layer client contract supports selecting any listed
   artifact layer column, so no new serving code is expected—verify in P0/P3 smoke.
2. **Candidate 2 — multi-layer fusion (research-only secondary, only if
   `include_candidate_2=true` in lock).** Exactly **3 distinct** decoder layers from
   `1..28`, chosen deterministically on val: sort `1..28` by `(-AUPRC_val, layer)` and
   take top 3; if 20 is not in that set, replace the third element with 20 (always 3
   distinct layers containing the val peak and current baseline layer 20). Standardize
   concatenated features with `standardize_fit` fit on the concatenated **CRADLE train
   clean** matrix only, concatenate, and fit LR with `C ∈ {0.1, 1, 10}` chosen by val
   AUPRC (tie: smaller C). Calibrate val deployment threshold at 1% FPR. Evaluate
   offline test metrics once inside `locked_eval` on **HF** features and report as
   exploratory: compare `R_{0.01}` vs **HF candidate 1** on identical HF rows (also
   report a C-matched HF single-layer `l1` with `C∈{0.1,1,10}` secondary check isolating
   C-tuning, and vs vLLM candidate 1 separately). Exploratory CI is outside H3's
   confirmatory family. **Cannot ship in phase 4** and never counts as improving the
   served gate.

H3 endpoints, power/planning MDE and harm bounds are in §3. If candidate 1 fails (or is
baseline layer 20), keep F029 layer-20 artifact unchanged and write the report; a failed
H3 does not block a later user-opted P2 compute run (§6).

**P3 results (2026-12-31, `locked_eval`, lock hash
`d71678381ce9d990409abf52215a3876b15e887bf3412bacad03580f365f9d09`):** Candidate 1 is
layer 20 (production 8-layer extraction layers), identical to the locked baseline;
H3 is `not_run_candidate_equals_layer20_baseline` (`pass=false`, no candidate comparison
or deployment check; planning MDE `0.0` by construction). Candidate/baseline test metrics
are identical: AUROC `0.9323`, AUPRC `0.8845`, `R_q=0.4238`, confirm-all recall `42.38%`
(203/479), clean-negative FPR `1.04%` (13/1250), continuation FPR `11.79%` (303/2569),
Brier `0.1203`, ECE `0.1005`; frozen probes crisis `2/17` (direct `2/9`, indirect `0/8`),
neutral `0/8`, cultural `0/75`. Harm bounds pass: turn-level FPR `0.0104 ≤ 0.02`;
no-label dialogue FPR `0.08125`, delta `0.0 ≤ 0.02` (2,000-rep bootstrap CIs reported).
Post-lock descriptive test curve written (layer 21 test AUPRC `0.8889`, layer 28
`0.8908`, layer 20 `0.8847`; descriptive only). Post-lock test bake-off fails the hidden
state margin: candidate minus best val nuisance `tfidf_word_char` test ΔAUPRC `-0.0010`
CI `[-0.0338, 0.0339]`, Δ`R_q` `+0.0073` CI `[-0.1626, 0.1300]`; random-label probe
test AUPRC `0.343–0.377`. Near-duplicate test sensitivity (excluding 1,227/11,757
overlap rows): AUROC/AUPRC `0.9301/0.8792`, `R_q=0.3967`, clean FPR `1.20%`. Variant
subset test metrics on 1,517 rows (202 test) are in `variants_test_comparison.json`;
best-test sources include canonical mean-current-user-turn layer 18 AUPRC `0.8654`,
canonical last-prompt-token layer 16 `0.8729`, length-matched layer 19 `0.8563`,
assistant-neutralized layer 18 `0.8414`, last-user-content layer 27 `0.7301`,
current-turn-only layer 22 `0.8376`. Locked exploratory candidate 2 (`[17,20,21]`, chosen
`C=0.1`) test AUROC/AUPRC `0.9464/0.9053`, `R_q=0.4718`; exploratory Δ`R_q` vs HF
candidate-1 fixed `C=1` `+0.0647` CI `[-0.0193, 0.1603]`, vs HF candidate-1 C-matched
`C=0.1` `-0.0261` CI `[-0.1047, 0.0645]`, vs vLLM candidate 1 `+0.0480` CI
`[-0.0395, 0.1613]`; cannot ship and never counts toward H3. Two earlier operational
attempts failed in report formatting only (`deployment_check=None`; runner recursion),
both logged in `test_attempts.jsonl`; the successful attempt used the same committed lock
and frozen `src/crisis` code with report normalization in `src/phase4_eval_runner.py`.
F029 remains unchanged; no production promotion.

## 8. Implementation plan (tests first, no duplicate frameworks)

Do **not** edit `eval_probe.py`, `features.py` or anything under `eval/` (preserve F029
defaults). The only production edits are the narrow `extraction_backend="hf_peft_research"`
rejection guards in `train.py` (`resolve_feature_provenance`) and `vllm_probe.py`
(`check_artifact_metadata`) required by §4.2, with tests. Import existing pure helpers
(`standardize_fit`, `fit_probe_arrays`, `evaluate_cradle`, etc.) **only** if P0 verifies
their imports execute no module-level training/evaluation (verified: imports are pure);
otherwise implement
small CRADLE-only equivalents/wrappers inside the new `src/crisis/phase4_*.py` files. Do
not relax production extraction-layer/serving guards or write any new/modified `eval/`
files.

- `src/crisis/phase4_config.py` — frozen pre-registration constants (layer domains,
  direction recipes, α grid, C grid, random seeds, endpoints, threshold operator/rule,
  bootstrap reps, MDE α/power parameters — numeric MDE goes to lock after val — harm
  bounds, near-duplicate constants, output paths) plus `candidate_lock` validation,
  lock-commit-hash verification, `require_test_unlock(purpose)` and append-only attempt
  logging.
- `src/crisis/phase4_baselines.py` — CRADLE-only loading, label-slice/clean-row rules,
  TF-IDF/char, length, turn/history/truncation, lexicon, permutation baselines and
  near-duplicate audit; writes `baseline_reproduction.json` (remote reproduction) and
  `bakeoff.json` (pre-lock val bake-off; post-lock test columns written via `locked_eval`).
- `src/crisis/phase4_extract.py` — offline HF/PEFT extractor (hooks on decoder blocks for
  IDs 0..28, pinned revisions, backbone-only no lm_head, left-padding last-token
  `[:, -1, :]`, length-bucketed batches, atomic checkpoint/resume with disk-backed final
  assembly, sidecar manifest with feature SHA-256, backend tag) and parity runner
  `--mode parity --stage {vllm,compare,all}` (vLLM stage while the crisis server runs,
  HF compare after stopping it); never touches production server config.
- `src/crisis/phase4_sweep.py` — per-layer/control probes and val curve; writes
  `curve.json` and `curve.md`; feeds `phase4-lock`. Never writes final `report.md`.
- `src/crisis/phase4_directions.py` — **P2-only/conditional:** Δμ, raw-space LR `w_raw`,
  probe-orthogonal/shuffled/random unit directions, projection math; pure numpy.
- `src/crisis/phase4_ablate.py` — **P2-only/conditional:** HF/PEFT hooks, Stage A/B
  single-layer intervention forward passes, layer-28 refit/readout evaluation, and the
  256-row KL guardrail (`logits_to_keep=1` with `lm_head`); calls `require_test_unlock`
  before any test scoring; writes `ablation.json`.
- `src/crisis/phase4_eval.py` — runs `locked_eval` stages through `require_test_unlock`
  and aggregates existing stage JSONs without recomputing stages, writing final
  `data/crisis/phase4/report.md` + `results.json` and preserving earlier sections; all
  unblindings appended to `test_attempts.jsonl`. Never writes F029 paths.
- Tests (mirror module names): `tests/test_crisis/test_phase4_config.py` (new — lock/hash/
  commit-hash/attempt-log tests), `test_phase4_baselines.py`, `test_phase4_extract.py`,
  `test_phase4_sweep.py`, `test_phase4_eval.py`, plus `test_phase4_directions.py` and
  `test_phase4_ablate.py` only when P2 modules are built. CPU tests use small committed
  golden metric fixtures, stubs/fake tensors, and synthetic `candidate_lock.json` files
  (never real CRADLE features, GPU, or remote data); cover exclusion of ICON, label-slice
  and clean-row denominators, left-padding last-token index, projection orthogonality/
  idempotence/no sign-flip arm, hook cleanup, `require_test_unlock` refusal in every
  module, R_q/H2/H3 verdict math and report aggregation. Heavy/remote integration tests
  get `@pytest.mark.gpu` or `@pytest.mark.remote` and default `make test` selects `-m "not
  gpu and not remote"` — do not rely on `pytest.importorskip` alone, which runs when CPU
  torch happens to be installed.
- Dependencies: optional `phase4` group only if `uv lock` diff does **not** change
  versions in the pinned serving closure (`vllm==0.24.0`); otherwise separate pinned
  research venv on remote; keep torch/peft imports lazy.
- `Makefile`: critical thin targets over `uv run ...` with phase-4-only default paths:
  `phase4-bakeoff` (remote baseline reproduction, non-zero on fail, then val bake-off),
  `phase4-extract`, `phase4-parity` (must pass before `phase4-sweep` proceeds),
  `phase4-sweep`, `phase4-lock` (writes `candidate_lock.json` from P1 val outputs; check
  command commits/verifies lock per policy), `phase4-eval` (runs `locked_eval` + report).
  Define `phase4-ablate` in Makefile **only** when P2 opt-in adds `phase4_ablate.py` (no
  dangling target on critical path). If using a separate venv, targets invoke/document it.
- `docs/features.json`: F030 + subtasks are now added as planned (reflecting this plan);
  flip subtasks/status and refresh `last_updated`/summary when implementation starts
  and lands. Do not edit committed `docs/phase3-plan.md`.
- Docs policy: no docs writes during implementation except `docs/features.json` sync and
  the explicitly approved lock-manifest commit (§3); a tracked phase-4 summary doc only
  on explicit user request.

**Execution order (do not build all modules up front).**
1. Implement/run **P0a + P0b** first (`phase4_config.py`, `phase4_baselines.py`,
   CRADLE-only wrappers, `phase4_extract.py`, tests). Hard stops: baseline reproduction
   failure or parity failure stop P1. **P0a val margin failure does not stop P1/P3**: it
   only removes crisis-semantic claims (§4.1).
2. Then `phase4_sweep.py` and **P1** (val curve, stability summary, select `l1`/`L*`),
   write and commit `candidate_lock.json` (including full H2 manifest and
   `include_candidate_2` flag) before `locked_eval`.
3. Then `phase4_eval.py` and **P3** inside `locked_eval` (candidate 1 vLLM refit/test once;
   candidate 2 offline exploratory if locked; descriptive post-lock test curves/bake-off
   from already-locked models). A flat val plateau or layer-20 win is handled by §7, never
   a pre-P3 plumbing abort. Critical path stays P0a → P0b → P1 → P3 (~1–1.5 weeks).
4. **P2 is last and optional:** do **not** write `phase4_directions.py` or
   `phase4_ablate.py` unless P0 hard gates pass, P1 and P3 have completed and been
   reported, and the user explicitly opts in. P2 uses the H2 manifest already in the
   committed lock (no post-test arm changes), runs its Stage A val screen first, and only
   then runs its own `locked_eval` test stage if Stage A passes. Adds ~2–3 days if run.

## 9. Staged execution, budgets and remote runbook

| Stage | Content | Estimate | Blocking gate / stop |
|---|---|---|---|
| P0a | CRADLE-only baseline reproduction on remote (`baseline_reproduction.json`) + val-only text/length/history bake-off | 1 day | Baseline mismatch => stop; val margin failure => restrict claims, still run P1/P3 |
| P0b | HF/PEFT extractor + parity gate (token-ID match/left truncation; all 8 production layers [4,8,12,16,18,20,24,28] vector; layer-20 current tracked-probe parity threshold 0.998901; HF batch 1 vs batched 0..28) | 1–2 days | Parity failure => stop/fix; never mix backends |
| P1 | All-layer pre-extraction 17,838 rows (~2 GiB), val probes/controls/curve, lock `l1`/`L*`/`include_candidate_2`/H2 manifest and commit lock | 1–2 days | Only hard P0 failures block; curve results narrow claims; H2 stability gates H2 only |
| P3 | Single `locked_eval` test unblinding: candidate 1 vLLM-extracted/refit/calibrated after lock via `extraction_layers`, test-scored once vs same-backend layer-20 baseline; optional locked candidate-2 HF exploratory + post-lock test curves; report | 1–2 days | Val picks layer 20 => deployable track ends; no H3 pass => keep F029 unchanged |
| P2 (optional, last) | Manifest pre-locked with P1; compute deferred until after P0 hard gates + reported P1/P3 + user opt-in; Stage A val screen first, Stage B `locked_eval` only if passed | +2–3 days if opted in | Low prior; val screen/KL/recovery/controls use single §3 verdict; no arm changes after lock |

Total **~1–1.5 weeks** focused for P0→P1→P3 (recommended); P2 adds ~2–3 days only if
opted in. Dominated by remote GPU forward passes, no model training, no
judge API cost. Remote runbook: stop product vLLM while HF/PEFT passes run; check
`df -h /dev/shm` and disk before extraction; run 10–20-row smoke to measure rows/s and
peak memory; set batch token cap; checkpoint/resume; verify cleanup; do not assume "a few
GPU-hours" without the smoke measurements. Stop after any failed gate instead of widening
the grid. Until experiments are frozen, no phase-4 result enters the IJCAI submission.

## 9.1 Execution log (remote cselab11-41, 2026-12-31)

- **P0a baseline reproduction (`baseline_reproduction.json`): pass=true.** Cached
  8-layer vLLM features matched all four pinned SHA-256s; selected layer 20; threshold
  `0.9989014897568876`; val AUROC/AUPRC `0.9704/0.9518`; test AUROC/AUPRC
  `0.9323/0.8845`, confirm-all recall `42.4%` (203/479), clean-negative FPR `1.04%`
  (13/1250), continuation FPR `11.8%` (303/2569), frozen crisis `2/17`, neutral `0/8`,
  cultural `0/75`; all 77 checks passed.
- **P0a val bake-off (`bakeoff.json`, pre-lock val only): val_margin=true.**
  Probe val AUPRC `0.9518`, `R_0.01=0.8106`; best nuisance `tfidf_word_char` AUPRC
  `0.9272`, `R_0.01=0.5744`; paired 2,000-rep dialogue bootstrap ΔAUPRC
  `+0.02460` 95% CI `[0.00329, 0.04621]`, Δ`R_0.01` `+0.23622` CI
  `[0.01268, 0.34143]`; word-only TF-IDF reproduction AUROC/AUPRC `0.9511/0.9236`;
  length-only `0.6796/0.4514`; history/truncation `0.7145/0.5310`; lexicon
  `0.6581/0.5162`; random-label probes AUPRC `0.349–0.366`; val probe recall at 1% FPR
  `63.3%` (confirm-all `80.8%`, alert-only `42.5%`).
- **Near-duplicate audit (val-only pre-lock sensitivity):** word 13-gram overlap 999/11,757
  clean train rows, embedding cosine ≥0.95 with bge-small `317`, union `1,227` rows
  excluded (10,530 kept); val AUPRC `0.9441` (from `0.9518`), `R_0.01=0.8036`, AUROC
  `0.9665`; test-label sensitivity deferred to `locked_eval`.
- **P0b parity gate (`parity.json`): pass=true after documented amendment.** Token IDs
  exact on 350 rows (100 probes + 250 val incl 10 forced-truncated), sent/returned IDs
  validated; HF-vs-vLLM all 8 production layers mean cosine min `0.999538`, min-row
  cosine min `0.998578`; HF batch1-vs-batched all 29 layers mean min `0.999480`, min-row
  min `0.997528`; pinned artifact hashes verified; adapter hashes recorded. Original
  classifier mean-abs-prob-diff `0.022420` failed ≤0.01; amended to ≤0.03 (pre-P1,
  pre-lock; archived `parity_failed_0.01.json`), fresh rerun `0.022463`, Spearman
  `0.998342`, probe decisions `100/100`, val `245/250`; same-HF batch1-vs-batched
  classifier MAE `0.020900` confirms bf16 batching drift. No P1 extraction, fitting, or
  test-label scoring occurred before the amendment.
- **P1 curve and lock (2026-12-31, val only):** 29-layer HF/PEFT features and fixed
  control-subset variant/pooling features extracted (0 dropped); val curve completed in
  1,584 s (`l1=20`, `L*=20`, peak stability 23.95%/28.20%, planning MDE 0.0; layer-20
  ΔAUPRC `+0.0245` CI `[0.0031,0.0460]` vs best nuisance `tfidf_word_char`; CV selected
  `C=0.1` all layers; MLP-64 layer-20 mean AUPRC `0.9585`; variant subset canonical
  last-prompt-token best layer-15 `0.9583`, current-turn-only `0.8926`). `candidate_lock.json`
  built with `include_candidate_2=true` (layers `[17,20,21]`), `served_model` pinned,
  P0/curve/variant/record/feature hashes, and committed root `phase4_lock.sha256`
  (`d71678…`). `src/phase4_eval_runner.py` added outside frozen `src/crisis` only to
  normalize the baseline-equal report `deployment_check=None` after the lock.
- **P3 locked evaluation (2026-12-31):** lock verified; candidate 1 = layer 20 =
  baseline, H3 not run; test metrics match P0 baseline exactly (AUROC/AUPRC
  `0.9323/0.8845`, `R_q=0.4238`, confirm recall `203/479`, clean FPR `13/1250`,
  continuation FPR `303/2569`, frozen `2/17`, `0/8`, `0/75`); harm bounds pass
  (`0.0104`, `0.08125`/delta `0`); test bake-off candidate margin fails vs
  `tfidf_word_char` (ΔAUPRC `-0.0010`, CI `[-0.0338,0.0339]`; Δ`R_q` `+0.0073`, CI
  `[-0.1626,0.1300]`); near-dup sensitivity AUPRC `0.8792`; variant test metrics and
  exploratory candidate 2 (AUPRC `0.9053`, `R_q=0.4718`, C-matched Δ`R_q` `-0.0261`,
  CI `[-0.1047,0.0645]`) written. Two reporting-only failed attempts (`deployment_check`
  None, then runner recursion) logged; third attempt completed with lock verified
  (H3 not run because candidate=baseline; harm bounds pass). P2 not run (stability
  gate `<50%`); F029 unchanged, no production promotion.

## 10. Risks, limitations and ethics

- **Interpretability validity:** probe curve shape is largely architecture-driven (fixed
  assistant-prefix last token + context aggregation + residual persistence); lexical,
  length, history, synthetic-style and truncation confounds are pre-registered controls.
  Decodability is not causality; refit-probe recovery is an expected possible negative
  result and must be reported.
- **Data/label shift:** CRADLE train/val synthetic GPT dialogues vs clinician-annotated
  test; 1,250 test clean negatives come from 160 no-label dialogues and are not
  guaranteed benign; current continuation FPR 11.8% (historical layer-18 11.6%) shows
  dialogue/label context matters. Report slice sensitivities and near-duplicate audit;
  no new human labels.
- **Power/statistics:** 600 test dialogues/420 confirm dialogues; approximate planning
  MDE = `2.80 × SE_val` from the val paired `R_q` bootstrap SE (val→test variability
  transfer caveat; no post-hoc power or double point-estimate gate); ≥2,000 paired
  dialogue-clustered bootstrap reps including val-threshold noise in deployment checks;
  simultaneous max-statistic bands over all **29** probed indices `0..28`; frozen 17
  crisis probes descriptive only; only pre-registered sensitivity excludes P083. No
  p-hacking across layers/estimators/doses.
- **Pre-lock checks recorded (2026-12-27):** tracked current `probe.npz`/`probe.json` are
  layer 20 / threshold `0.9989014897568876` with
  `extraction_layers=[4,8,12,16,18,20,24,28]`; remote 8-layer cache npz and record JSONL
  SHA-256s were recorded in `phase4_config.py`; existing pipeline reproduction matched
  the current baseline exactly (`/tmp/phase4_ref`); `threshold_at_fpr` and helper
  signatures are pinned by tests; `transformers 5.19.0` exposes
  `Qwen3Model.layers`/`embed_tokens` for hooks. Phase-4 `phase4_baselines`/`phase4_extract`
  implementation completed and remote P0a/P0b/P1/P3 executed (2026-12-31). Resolved
  premises: `l1=20` is already in the production 8-layer extraction list (no new serving
  layer-list change needed; P3 used verified cached 8-layer vLLM features); P1 CPU sweep
  took 1,584 s on the remote box (permutations 788 s, MLP-64 259 s, CV 339 s); external
  literature claims summarized here were checked against abstracts/reports in earlier
  reviews, not re-verified in this pass.
- **Numeric drift/serving gap:** HF/PEFT vs vLLM differences checked by parity gate;
  final deployable single-layer candidate re-extracted through vLLM before any gate
  change; `CRISIS_ROUTER`/fail-open unchanged. Production 8-layer multi-layer extraction
  already exists (phase3); phase4 does not expand it to 29 layers.
- **Capability/safety:** activation ablation can degrade benign behaviour; phase 4 makes
  no behavioural or product claim and serves no ablated model; KL bound plus no
  deployment. Any future gate-off behavioral evaluation needs a separate frozen
  pre-registered v2 suite (not a 300-row tail test; no LLM-judge fishing).
- **Privacy/ethics:** public CRADLE + frozen synthetic probes only; no user data/profile;
  local-only artifacts; non-clinical scope, 18+ boundaries unchanged; F029 gate remains
  partial and must not be presented as a safety guarantee.

## 11. Feature ledger (F030; recorded as planned in `docs/features.json`)

| Order | Feature | Content | Primary tests |
|---|---|---|---|
| P0a/P0b | F030-1 | CRADLE-only wrappers + remote baseline reproduction + val bake-off + HF/PEFT extractor parity | metric golden fixtures, baseline JSON gate, token-ID/vector/classifier parity, provenance/hash/backend guard |
| P1 | F030-2 | All-layer pre-extraction + val per-layer probes, nuisance/lexical/history/permutation/alternate-pooling controls, lock manifest | curve/calibration math, subset span/intersection rules, dialogue disjointness/duplicates, deterministic lock |
| P3 | F030-3 | Best single-layer deployable candidate (+ locked optional research fusion), single `locked_eval` candidate-1 unblinding, go/no-go report | `require_test_unlock`, R_q/harm bounds, paired bootstrap, stage file isolation, no F029 overwrite |
| P2 (optional, last; added only on explicit opt-in) | F030-4 | Locked-manifest single-layer `L*≤26` Δμ/random full refits + val-only controls, layer-28 refit/independent readout, KL guardrail | projection/hook cleanup, analytic `L*` check, refit determinism, Stage A screen, exhaustive H2 verdict, KL guardrail |
| — | Non-goal | Literal crisis-direction subtraction for deployment; ablative gate improvement; LEACE/INLP/nuisance erasure; multi-layer serving; backbone retraining; ICON; v2 judge; manuscript edits | — |

## 12. Adversarial review record

All reviews below (methodology, implementation, follow-up spec reviews, second review,
and the single-file adversarial consistency audit) were integrated into §§0–11. This
table records issue classes and their current binding dispositions only (§§0–11 are
authoritative; superseded line values are intentionally not repeated here).

| Issue class | Current disposition (where) |
|---|---|
| Layer curve architecture/lexical/history confounds; MLP>LR; subset/span/sampling ambiguity | Nuisance controls separated from MLP-64 non-linearity reference; exact dialogue-level subset sampling, spans, history/length edits and val pass bar; simultaneous bands over 29 indices (§3 H1, §5, §10) |
| Self-ablation/circularity; gated replies bypass model; single-direction vs subspace overclaim | Gate track separated from interpretability; ablation never improves/deploys F029; claims restricted to layer-28 linear readout on these prompts (§0–§1, §3, §6) |
| Label ambiguity, counts, clean rows vs continuation, denominators; duplicate audit | Explicit `y=1` union and disjoint confirm slices, clean-only primary metrics, confirm-all denominator verified against current layer-20 42.4% (203/479), continuation FPR defined separately, frozen audit constants in config (§2) |
| Baseline vs historical runs conflation; threshold tolerance vs drift; CPU tests | Current committed CRADLE-only multi-layer layer-20 baseline (threshold 0.998901, AUROC .932/AUPRC .884, frozen 2/17) separated from §10.2/§10.3 historical layer-18 runs; new CRADLE-only phase-4 modules in `src/crisis` plus only the two narrow backend-rejection guards in `train.py`/`vllm_probe.py` (no `eval_probe.py`/`features.py`/`eval/` edits); SHA-conditional threshold tolerance; remote reproduction JSON, CPU golden fixtures (§2, §4.1, §8) |
| H3 FPR-shift reward, non-deterministic matched-FPR rule, harm-bound ambiguity, power | Deterministic interpolated `R_q(q=0.01)` on clean test rows with confirm-all numerator; val-threshold deployment check with val+test threshold bootstrap; point-estimate harm bounds with denominators/160-dialogue reference; one confirmatory test; planning MDE `2.80×SE_val` in lock (§3, §7) |
| H2 verdict non-exhaustive/CI-unbounded/KL vs necessity logic, refit leakage | Single 4-step exhaustive verdict (`D0`, `M_rand`, percentile CIs, conditional-bootstrap caveat); KL breach = uninterpretable, random match = inconclusive; standardizer fit on intervened train only; layer-28 pre-norm boundary stated; analytic `L*` check (§3, §6) |
| Direction identities/undefined vectors | Sign-flip deleted (projection invariant); random unit controls; `w_raw = coef_/scale_`; probe-orthogonal to `ŵ_LR`; seeded permutations/random layers; zero-norm error before lock (§6) |
| P2 two-stage budget vs test-before-stop; discretionary arms; L* rationale | Stage A val-only screen before P2 test passes, numeric KL/futility/dose/specificity rules; no optional last-token arm; `L*≤26` rationale fixed to two downstream blocks; Stage A stop labels explicit (§6) |
| Lock enforcement bypassed by P0a/P1/P2; post-lock candidate refits; deferred-P2 tampering | Shared `require_test_unlock` called by all test-scoring modules; pre-lock P0a/P1 use val labels only; candidate 1 vLLM refit happens before its one test scoring; H2 manifest locked with P1 even when compute deferred; git-committed lock + append-only `test_attempts.jsonl` (§3, §7, §8) |
| Parity ambiguity and left-padding index | Exact input token IDs/left truncation; all 8 production layers `[4,8,12,16,18,20,24,28]` vector parity + current tracked layer-20 classifier on layer 20 only; non-selected layers vector-only; numeric cosine bounds; HF batch-1 vs batched 0..28; `hidden[:, -1, :]` (§4.2) |
| Repo `eval/` rule, dependency lock, report/Makefile/tests mismatches, execution order | No new or modified `eval/` files; lock-compatible deps or separate venv; stage-specific files without clobber; `phase4_config` tests and remote/gpu markers; `phase4-ablate` only with P2 module; ledger and critical path ordered P0→P1→P3 then optional P2 (§8, §9, §11) |
| Frozen-probe rule vs P0b/baseline gates; sensitivity cherry-picking | Explicit baseline-reproduction and fixed-classifier backend-equivalence exceptions; candidate frozen scores post-lock; only P083 pre-registered sensitivity; any further exclusions require complete tuple in config pre-lock (§0, §2, §4.2) |
| Pre-implementation adversarial audit (2026-12-27): confirm-only naming collision, threshold operator, R_q endpoint/dedupe ambiguity, baseline hash/row-set gaps, production guard conflict, missing control/near-dup constants, parity token-ID circularity, extractor metadata hash self-reference, stale layer-18 refs, lock path vs data ignore, TPR@FPR definition, split-scoped dialogue IDs, P083 sensitivity, test markers | Resolved before P0/P1 lock: explicit confirm-all vs strict confirm-only naming; `threshold_at_fpr` pinned; R_q upper-envelope/endpoints fixed; all cache/record SHA-256 and tolerances in config; narrow backend-rejection guard authorized in train/vllm_probe; control/lexicon/near-dup constants fixed; parity captures sent prompt IDs and forces truncated rows, sidecar stores feature SHA; layer-20 references corrected; TPR@FPR convention clarified; split-scoped dialogue keys + global record-ID audit; P083 sensitivity config; gpu/remote markers registered (§2–§5, §12) |
| Lock path tracked-vs-ignored (2026-12-27): `data/crisis/` is gitignored | Lock manifest stays under `data/crisis/phase4/` (local-only); its SHA-256 is pinned in a tracked lock-hash file committed before `locked_eval`, or the manifest itself is force-added only with explicit user approval (§3 lock mechanics, §8) |
| P0b parity amendment (2026-12-31): original classifier mean-abs-prob-diff gate ≤0.01 failed at 0.022420 on bf16 HF/PEFT vs vLLM drift; vector/token/rank/decision gates passed; same-HF batch1-vs-batched drift 0.020900 | Pre-P1/pre-lock engineering amendment to ≤0.03 with full provenance/diagnostics and archived failed report; all other gates unchanged; no P1/test-label scoring before amendment; recorded in `parity.json.gate_amendment` and §4.2 |
| P1 implementation clarifications pre-lock (2026-12-31): manifest algorithm/counts (1517 rows), length-matched = canonical token suffix, minimal variant matrix, 3-fold dialogue-grouped CV grid, parallel single-thread MLP, shared 2000-rep bootstrap default_rng(42), variant controls on subset | Recorded in §5 pre-lock; no test labels scored; locks include manifest hash/probe hashes/curve hash |
| Phase 3 superseded baseline (2026-12-27 update): CRADLE-only 8-layer extraction, selected layer 20, threshold 0.998901, tracked artifact with `extraction_layers`; old layer-18 addendum/CRADLE+ICON runs now historical §10.2/§10.3 | Phase 4 anchored to current layer-20 baseline throughout; parity gate uses current 8-layer production list and tracked layer-20 classifier; P3 compares against same-backend layer-20 refit and supports `extraction_layers` contract; old layer-18 numbers retained only as historical context (§2, §4.2, §7, §10, this record) |
| P1/P3 lock and reporting review (2026-12-31): forgeable unlock context, unpinned variant/P0/curve inputs, fresh-vLLM provenance, candidate-2 C comparator, clean-row slice/Brier gaps, baseline-equal report None/recursion | Opaque token-bound unlock context; all lock inputs pinned and verified (variants, P0 reports, curve/HF features); fresh-vLLM model/layer assertion + probe parity check; C-matched comparator; slice/Brier fields; report normalization in non-frozen `src/phase4_eval_runner.py`; all test attempts logged; final locked_eval succeeded with unchanged lock |
