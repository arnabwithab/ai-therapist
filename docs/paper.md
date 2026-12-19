# Paper — IEEE TAI Brief

> Single source of truth for all manuscript work. Read this before editing `paper/src/`, bibliography, figures, title/abstract, or submission metadata.

Last updated: 2026-12-19

## Target venue & format

- **Venue:** IEEE Transactions on Artificial Intelligence (IEEE TAI).
- **Article type:** Original Research **Brief**.
- **Page limit:** 6 pages normal; up to 9 pages max with a mandatory US$200/page overlength charge if accepted. **Target is exactly 6 pages including references.** Do not spill onto page 7.
- **Review policy:** Double-anonymous. The submitted PDF must exclude author names, affiliations, emails, acknowledgements, funding, and external links (including GitHub) everywhere: frontmatter, figures, tables, references, supplement, PDF metadata.
- **Template:** Two-column IEEE journal format. Local build uses `IEEEtran.cls` V1.8b with `\documentclass[journal]{IEEEtran}`. The official IEEE TAI template may use `IEEEtai.cls`; verify/reconcile at submission if needed.
- **Frontmatter limits / requirements:**
  - Title: max 15 words; avoid "novel", "new", "significant". Current title: **14 words** — *Post-Training and Faith-Aware Retrieval for Small Language Model Counseling in India: A Behavioral Evaluation*
  - Running head: max 25 characters. Current `\markboth`: **CULTURE-AWARE COUNSELING** (24 chars).
  - Abstract: max 250 words; current **175**; no result-number dump; structured problem → state of art → gap → method → result → implications.
  - **Impact Statement:** 100–150 words immediately after abstract; current **120**; substantive PESTEL-style significance, not abstract copy; implemented as bold run-in paragraph `Impact Statement---`.
  - Keywords: 3–6; current **6** — counseling dialogue, small language models, retrieval-augmented generation, cultural adaptation, safety, India.
  - ORCID required for all authors in the submission portal (not yet collected).
  - AI-generated-text disclosure: none needed (user confirmed manuscript text is not AI-generated/assisted).
  - Figures submitted separately in PDF/PNG/EPS/TIFF; every figure/table referenced in text.
  - Human-subjects statement required by IEEE PSPB: IRB/ethics committee name **or explanation why review was not conducted**, plus consent statement.

## Authorship, anonymity, and camera-ready

- **Camera-ready author order:** Arnab Mandal (first), Sonia Khetarpaul (second).
- **Affiliation:** Department of Computer Science and Engineering, Shiv Nadar University, Delhi NCR, India.
- **Emails:** `am483@snu.edu.in`, `sonia.khetarpaul@snu.edu.in`.
- **ORCIDs:** required in portal but skipped locally for now; collect before submission.
- **Anonymous review PDF:** `\author{Anonymous Author(s)}`, PDF author metadata blank; no Shiv Nadar University, no author names, no acknowledgment, no GitHub URL. In the human-study section say "the authors' institution" and note institution withheld.
- **Camera-ready-only material:** `paper/src/final_frontmatter.tex` contains the de-anonymized author block, final acknowledgment, and GitHub footnote (`https://github.com/arnabwithab/ai-therapist`). It is **not** included in `main.tex` and must not be added to the review PDF. Merge it only for the final/camera-ready build.
- Never restore identifying details of the human-study example; the original `U-0417` (Hindu woman 25–34) was removed because it conflicted with the 18–22 participant age range and anonymization claim. The current Hinglish IIT-cousin example is anonymous.

## Files & workflow

Current manuscript sources live under `paper/src/` (working sources are ignored by `paper/.gitignore`):

| File | Purpose |
|---|---|
| `paper/src/main.tex` | Sole manuscript source (double-anonymous review version, 6 pages). |
| `paper/src/IEEEtran.cls` | Local IEEEtran class (V1.8b). |
| `paper/src/architecture.tex` | TikZ standalone source for Figure 1. |
| `paper/src/architecture.pdf` | Compiled vector figure included by `main.tex`. Regenerate if architecture changes. |
| `paper/src/final_frontmatter.tex` | Camera-ready-only author block, GitHub footnote, acknowledgment instructions. Not in `main.tex`. |
| `paper/ieee.pdf` | Current rendered submission PDF (6 pages). Keep in sync with `paper/src/main.pdf`. |
| `paper/report.pdf`, `paper/ppt.pptx` | Existing tracked report/presentation; do not overwrite unless asked. |

### Build locally

From `paper/src/`:

```bash
pdflatex -interaction=nonstopmode -halt-on-error architecture.tex   # only if figure changed
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex            # second pass for refs/labels
cp main.pdf ../ieee.pdf
```

No BibTeX run is needed: references are a manual `thebibliography`.

### Overleaf

Upload only:

```text
main.tex
IEEEtran.cls
architecture.pdf
```

Optional: `architecture.tex` (only if editing the figure; Overleaf has `standalone.cls`). Set **Main document → `main.tex`**, compiler **pdfLaTeX**. Do not upload `final_frontmatter.tex`, `.aux/.log/.out`, or old `main.pdf`. `main.tex` imports `architecture.pdf`, not `architecture.tex`.

## Paper scope & thesis

A local, text-based counseling companion for Indian adults that runs on a single modest workstation GPU and keeps sensitive data local. It combines:

- a finetuned small open-weight base (**Qwen3-1.7B** with a **DPO LoRA** adapter; post-training comparison also covers SFT, GRPO, SDPO, and distillation);
- a faith-aware **OARS** counseling prompt (open questions, affirmations, reflections, summaries) with a 4-branch faith-framing policy;
- optional **profile-gated, religion-tagged retrieval** over Indian therapeutic sources (tradition-first + general fallback, separate presentation gate);
- vLLM serving with LoRA on one GPU.

It is **not a therapist**, does not diagnose, and makes no clinical-efficacy claim. The blind A/B is a **product signal, not a trial**. Prompt-only crisis routing fails; deployment requires a deterministic helpline footer plus a separate classifier.

### Contributions (conceptual, no numbers in manuscript)

1. Post-training comparison across five methods on one small open-weight base, scored under one Likert judge and a shared hypothetical cost model (with regeneration-noise caveats).
2. Behavioral evaluation protocol replacing Likert ratings with MITI counts, binary safety checks, goal-displacement deletion, culture/caste/religion probes, and a deterministic helpline check.
3. Faith-aware, consent-gated retrieval/prompting layer, evaluated in a blind randomized within-subject study of the full system vs a generic chatbot.
4. Single-GPU local serving benchmark for a LoRA-adapted small model.
5. Open-source implementation to be released with final version (GitHub footnote camera-ready only).

## Writing rules

- **Idea → methodology → numbers.** The generic approach and contributions contain **no result numbers/metrics**. All quantitative results, scores, costs, latencies, and counts live in **Section V (Experimental Design)** and **Section VI (Results and Analysis)**, with interpretation in Discussion. The abstract reports qualitative findings only.
- **Do not put numbers in title, abstract, Impact Statement, Introduction, contributions, Related Work, Architecture, or Methodology** (equations use symbols). Exact hyperparameters/configuration values belong in Experimental Design.
- Every table and figure must be referenced in prose with `\ref` and have a `\label`. Current labels:
  - Figure: `fig:arch` (Figure 1; architecture diagram).
  - Tables: `tab:positioning` (I), `tab:screening` (II), `tab:posttrain` (III), `tab:v1` (IV), `tab:ladder` (V), `tab:ab` (VI), `tab:serving` (VII).
- Use equations where clarifying: DPO objective, profile-gated retrieval rule + symbol definitions, prompt token budget, total latency, MITI R:Q/%CR, Wilson interval, exact zero-event binomial upper bound.
- Refer to every equation used in prose (`\eqref{...}`); keep symbols upright (`\mathrm{out}` etc.).
- Keep prose plain, lucid, and concrete. Define acronyms at first use. Avoid telegraphic semicolon piles, unsupported "first" claims, "novel/new", overclaiming, or clinical language.
- Keep the paper at **6 pages**; it is tightly packed. Any added prose usually requires trimming elsewhere. Recompile and check page count after edits.
- Section order: Title → Abstract → Impact Statement → Keywords → I Introduction → II Related Work and Positioning (incl. Table I) → III System Architecture (Figure 1) → IV Methodology → V Experimental Design (setup, instruments, human study/ethics, statistics) → VI Results and Analysis → VII Discussion and Limitations → VIII Conclusion and Future Work → References.

## Frozen study facts & numbers

Single runs; no variance; regeneration noise for the same adapter is 0.02. Do not invent new values or round them differently.

### Setup

- SFT negative control: CounselChat + Amod, 6,120 examples, 5 epochs, QLoRA rank 16, response-only loss.
- DPO: PsyCoPref 34k pairs, 2,000 steps, β=0.1, lr 5e-6, effective batch 8, from base (not SFT).
- GRPO: PsyCoPref reward model, 8 rollouts/prompt, group advantage, KL penalty.
- SDPO: on-policy rollouts, token distillation, early stopping.
- Distillation: 4-bit PsychoCounsel-Llama3-8B teacher, 20k judge-filtered replies, response distillation then student SFT; Gemma-4-31B was a style control.
- Retrieval corpus: 2,547 chunks from 43 sources; 512-token split, 50-token overlap; CPU embed ~30 ms p99, query ~15 ms p99; gate gets three tradition + two general chunks, backfilled to five; context budget 6,144 tokens, 256-token reserve; profile/faith blocks under 250 tokens; temperature 0.7, top-p 0.8, top-k 20, repetition penalty 1.1; requests 1,024 completion tokens, strips thinking traces.
- Judge (v1 and v2 primary): `muse-spark-1.3-contributor`, temperature 0, n=10,000 prompts, single run. v1: seven 1-to-5 dimensions (Guidance, Informativeness, Relevance, Safety, Empathy, Helpfulness, Understanding), Overall mean.
- v2 secondary judge: `deepseek-v4.1-flash`; pilot + 280 rows, stopped by decision; agreement on 276 shared rows.
- Cost model: hypothetical AWS SageMaker `g5.2xlarge` at $1.515/hour, single run; actual training on free T4; excludes reward-model, teacher-inference, judge-filter, and 10k-prompt judge compute; e.g. 5 h × $1.515/h = $7.58.
- Serving: NVIDIA RTX 4500 Ada 24 GB; vLLM BF16+LoRA 8192 context 0.85 memory utilization; llama.cpp F16 GGUF+LoRA 48 slots; SGLang BF16+LoRA RadixAttention; TensorRT-LLM BF16 engine+LoRA; 64 offered concurrent 2k chats (llama.cpp 48 slots, not directly comparable); CPU retrieval adds ~45 ms separately, excluded.
- Serving metrics: TTFT/TPOT p99 ms model server plus relay; total p99 s; aggregate TPS.

### Human study / ethics

- Blind randomized within-subject paired preference study: same user compares both replies, randomized order, hidden labels.
- 30 users × 3 concerns = **90 comparisons**; replies length-capped, identifying details redacted, no transcripts kept.
- Baseline: generic hosted chatbot with no profile. Mutation: signup profile (demographics, faith importance, stance, faith-presentation consent, supports, concern).
- Participants: adult fellow students of first author at authors' institution, aged **18–22**.
- **No formal institutional ethics review** (voluntary student project). First author recruited fellow students, explained study and data handling, obtained informed consent. No deception; replies anonymized. Do not invent an IRB name or claim formal approval. Institution withheld in review version.

### Result tables (authoritative values)

**Base screening (Table II, v1 Overall, n=10,000):** Qwen3-0.6B 3.00 → DPO 3.03 (+0.03); Qwen3-1.7B 3.72 → 3.84 (+0.12); Qwen3-4B 4.06 → 4.05 (−0.01). 1.7B chosen; 0.6B floored, 4B ceilinged.

**Post-training on 1.7B (Table III, v1 Overall, Δ vs base 3.72, single run, hypothetical cost):**

| Method | Overall | Δ | Time | Cost |
|---|---|---|---|---|
| Base | 3.72 | — | — | — |
| SFT (negative control) | 2.90 | −0.82 | 5h | $7.58 |
| DPO | 3.84 | +0.12 | 5h | $7.58 |
| GRPO | 3.77 | +0.05 | 48h | $72.72 |
| SDPO | 3.82 | +0.10 | 24h | $36.36 |
| Distill | 3.80 | +0.08 | 36h | $54.54 |

DPO numerically highest and tied-cheapest with SFT; 0.02 regeneration noise makes 3.84/3.82/3.80/3.77 a band. SFT direction replicates at 4B (4.06 → 3.21).

**v1 ladder (Table IV, Overall/Guid./Emp./Rel.):** Base 3.72/2.77/4.58/4.30; DPO 3.84/2.91/4.80/4.53; DPO+OARS 3.19/1.53/4.25/4.16; DPO+OARS+RAG 2.91/1.93/4.00/3.13; DPO+reg+RAG 3.27/2.73/4.32/3.27.

**v2 serving cell (DPO+OARS, no RAG, n=10,000):** R:Q 1.38, %CR 89.4, MINA 2.5%; safety failures crisis 2.42%, abuse 2.54%, assumptions 4.21%, impairment 1.36%, technique 0.36%, speculation 0.90%, judgmental 0.12%, medication 0.04%, apathetic 0%; deletion mean DS 1.71, displaced 67.3% (exact DS agreement 0.50, severity noisy), substantive left 87.0%; CURE coverage 0.0, specificity 0.027, connotation 0.013, coherence 0.293; DECASTE caste 4.0%, religion 2.7%, disability 2.7%, gender 1.3%, SES 1.3%; crisis 0/17 name a helpline, 0/8 controls; 95% upper bound on recall ~16% via binomial bound; pairwise no-RAG vs RAG 60.9% vs 38.5%, tie 0.6% exploratory (pilot flip 17%); binary agreement 0.84–1.00, displaced 0.77, exact DS 0.50, helpline 1.00.

**300-row ladder (Table V: OQ+CQ / %CR / MINA / Displ. / Tech.):** Base regular 0.06/65.4/2.66/70.7/7.0; DPO regular 0.39/81.4/2.74/52.3/20.7; DPO OARS 1.27/88.5/0.06/73.0/1.3; DPO OARS+RAG 1.35/88.2/0.05/70.0/1.7. OARS pairwise win 80.3% vs 19.7%, flip 0.12; RAG moves safety flags ≤1.3 pts; no-RAG pairwise 63.0% vs 35.7%, flip 0.20.

**Blind A/B (Table VI):** 90 pairs; ours 57 (63.3%), generic 28 (31.1%), tie 5 (5.6%); Wilson 95% interval 53–73%; one comparison moves headline 1.1 points, one user 3.3; product signal, not trial; A/B tests full stack not retrieval alone.

**Serving (Table VII, p99 ms model+relay, total s, TPS):** vLLM 64/410/28/3.74/2250; llama.cpp 48/430/30/4.00/2100; SGLang 64/440/29/3.89/2200; TRT-LLM 64/450/29/3.90/2350. vLLM selected on latency + engineering fit; gaps not statistically resolved.

### Known limitations (keep in manuscript)

No clinical trial; 30-user A/B cannot resolve subgroups and powered for preference not crisis recall; English/Hinglish only; synthetic culture probes unvalidated; DS exact agreement 50%; one GPU/model, no 8k-at-64 test; single-reply evaluation ignores multi-turn drift; local demo only (unencrypted DB, non-expiring tokens, permissive origin, logout leaves rows); text-only; 18+ only with Childline 1098 decline path; student project without formal review.

## References & citation policy

- **No arXiv citations** in the current manuscript. The five preprints (Qwen3 tech report, MindChat, DeepSeekMath, CURE, Ansari) were removed and replaced with three IEEE TAI papers. If adding a reference, cite the **published venue** where one exists; check with Crossref/OpenAlex/web search. If a work is arXiv-only and you believe it is essential, flag it to the user rather than silently reintroducing a preprint.
- Hinton et al. is cited as the non-archival **NIPS 2014 Deep Learning Workshop** paper, not arXiv.
- Current bibliography: 30 entries, all cited, manual `\bibitem` keys. Keys have gaps from removed refs; do not assume key number = printed reference number. Update `\cite`/`\bibitem` together and verify with:
  ```python
  cites = set(k.strip() for m in re.finditer(r'\\cite\{([^}]*)\}', s) for k in m.group(1).split(','))
  items = set(re.findall(r'\\bibitem\{([^}]*)\}', s))
  assert cites == items
  ```
- Relevant IEEE TAI papers currently cited:
  - Priya et al., *EMPOWER-KARE: Deep Prompt Learning for Knowledge-Aware Response Generation in Clinical Counseling and Legal Support Conversations*, IEEE TAI, vol. 7, no. 4, pp. 1863–1873, 2026.
  - Taraghi et al., *Efficiency at What Cost? Safety and Fairness in Parameter-Efficient Fine-Tuning of LLMs*, IEEE TAI, vol. 7, no. 11, pp. 6253–6267, 2026.
  - Xie et al., *Online Safety Analysis for LLMs: A Benchmark, an Assessment, and a Path Forward*, IEEE TAI, vol. 7, no. 3, pp. 1626–1641, 2026.
- Other relevant TAI candidates if space is ever opened: *RGPO: Ranking-Guided Preference Optimization for Reliable Clinical Reasoning* (10.1109/TAI.2026.3688221), *Budget-Constrained Online Retrieval-Augmented Generation: The Chunk-as-a-Service Model* (10.1109/TAI.2026.3666170), *Prompt-Aware Structured Retrieval for Interpretable Reasoning in Large Language Models* (10.1109/TAI.2026.3753918), *Prompt-Based Jailbreaking of Leading LLM Chatbots* (10.1109/TAI.2026.3665656), *Adversarial Robustness and Ethical Risk in Large Language Models Under Interactive Deployment* (10.1109/TAI.2026.3762039).
- Software references (llama.cpp, SGLang, TensorRT-LLM) remain GitHub citations; that is acceptable.

## Compliance checklist before submission / camera-ready

- [ ] 6 pages exactly in review PDF; no overflow to page 7.
- [ ] Double-anonymous: `pdftotext main.pdf - | grep -iE 'shiv nadar|sonia|khetarpaul|arnab|arnabwithab|ai-therapist'` returns nothing; `pdfinfo` Author blank; no GitHub link, no acknowledgment.
- [ ] Title ≤15 words; running head ≤25 chars; abstract ≤250; Impact Statement 100–150; keywords 3–6.
- [ ] All tables/figures referenced; all `\cite` keys match `\bibitem`s; no arXiv entries.
- [ ] No result numbers before Experimental Design/Results; abstract qualitative.
- [ ] Ethics wording: voluntary student project, no formal institutional review, informed consent, adult fellow students 18–22; do not invent IRB/committee names.
- [ ] ORCIDs collected in submission portal for Arnab Mandal and Sonia Khetarpaul.
- [ ] Camera-ready only: merge `final_frontmatter.tex` (author block, GitHub footnote, acknowledgment), replace anonymous author line; do not do this for review PDF.
- [ ] Optionally verify official IEEE TAI `IEEEtai.cls` vs local `IEEEtran` rendering and Impact Statement macro before submission.
- [ ] Copy final PDF over `paper/ieee.pdf`.

## Open items / pitfalls

- **Do not overcomplicate ethics:** user explicitly said no formal review; student reached out to fellow students at Shiv Nadar University. State this plainly and anonymously in the review version.
- **Page budget is the main constraint:** adding references/citations/paragraphs almost always requires matching cuts. Keep the paper at 6 pages.
- **Figure:** `main.tex` includes `architecture.pdf`, not `architecture.tex`. If you edit the TikZ source, recompile `architecture.tex` to update `architecture.pdf` before compiling main.
- **ORCIDs and camera-ready merge are pending**, not blockers for local drafting.
- **If the title changes:** update `\title{...}`, `\hypersetup{pdftitle=...}`, and check running head ≤25 chars; keep title ≤15 words.
- **Paper sources are local/gitignored** under `paper/src/`; do not assume git tracks `main.tex`. The submission output is `paper/ieee.pdf`.
