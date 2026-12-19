# Paper — IJCAI 2027 AI for Social Good

> Single source of truth for all manuscript work. Read this before editing `paper/src/`, bibliography, figures, title/abstract, or submission metadata.

Last updated: 2026-12-19

## Target venue & format

- **Venue:** IJCAI 2027, **Special Track on AI for Social Good (AI4SG)**, Kyoto, Aug 7–13, 2027 (satellite event Hengqin, Aug 15–17, 2027).
- **Track call:** <https://2027.ijcai.org/ijcai-2027-call-for-papers-ai-for-social-good/>
- **Main-track rules (apply to AI4SG):** <https://2027.ijcai.org/ijcai-2027-call-for-papers-main-track/>
- **Submission process:** <https://2027.ijcai.org/ijcai-2027-submission-process/>
- **Author kit:** <https://ijcai.org/authors_kit> (`FormattingGuidelines-IJCAI-27.zip`: `ijcai27.sty`, `ijcai27.tex`, `named.bst`)
- **Important dates (23:59 AoE, UTC−12):**
  - Abstract: **January 4, 2027**
  - Author information + full paper (including appendix): **January 11, 2027**
  - Notification: April 21, 2027
  - Camera-ready: May 28, 2027
  - AI4SG has **no summary reject and no author-response/rebuttal phase**.
  - Reciprocal reviewing is **not** required for AI4SG (Main Track only).
  - Primary Paper Initiative: US$100 submission fee unless no author appears on any IJCAI 2027 submission.
- **Page limit (strict):** max **9 pages total**: **7 pages body** (including figures/tables and appendices placed in the PDF) + up to **2 pages** for references / optional ethics statement / Use of AI statement (camera-ready also acknowledgements/contribution statement). Overlength papers are rejected without review.
- **Template:** IJCAI 2027 format: `\documentclass{article}`, `\pdfpagewidth=8.5in`, `\pdfpageheight=11in`, `\usepackage{ijcai27}`, `\usepackage{times}`, two-column, US Letter. Compile with pdfLaTeX + BibTeX (`named.bst`). **Line numbers must be enabled in the submission** (`\linenumbers`); disable for camera-ready. Keep `\pdfinfo{/TemplateVersion (IJCAI.2027.1)}` untouched; do not put title/author info in PDF metadata.
- **Citations:** IJCAI uses **author–year** citations via `named.bst` (BibTeX), not numeric IEEE-style references. Convert the manual bibliography to `references.bib` with matching `\cite{...}` keys.
- **Abstract:** ≤200 words, one paragraph, qualitative (no result numbers). Title in Title Case. No Impact Statement, no keywords section, no running head.
- **Review policy:** **Double-anonymous.** Submissions must omit author names, affiliations, emails, acknowledgements, contribution statements, funding/assistance acknowledgements, and any other identifying information (including in supplementary material and PDF metadata); refer to own work in third person. Acknowledgements and Contribution Statement sections are allowed **only in camera-ready**. Line numbers stay on for review.
- **Use of AI statement:** Mandatory if AI tools were used beyond polishing text (e.g. developing proofs, writing code, running experiments, analysing data, or generating manuscript text). It must be placed in an unnumbered `\section*{Use of AI}` after regular sections/before references, must not reveal identities in the anonymous submission, and must be kept in camera-ready. Name the tools, what they were used for, and how results were checked. Verify the current wording of <https://www.ijcai.org/generative_ai_policy/> before submission.
- **Ethics statement:** Optional but recommended for sensitive work; unnumbered `\section*{Ethical Statement}` placed on reference pages (does not count toward body pages, within the 2-page allowance). Include consent, no formal review, harms/mitigations, and deployment boundaries.
- **AI4SG mandated information (desk-reject criterion):** Every submission must clearly state in the main text:
  1. the real-world societal problem being tackled;
  2. **who** the stakeholders/partners and multi-disciplinary domain experts are and **how** they participate (roles) — active shapers, not observers;
  3. the proposed methodology;
  4. how it is evaluated (metrics);
  5. the real-world impact.
  Also document active collaboration with stakeholders/partners and multi-disciplinary domain experts. Submissions failing this can be rejected without review at any time. Case studies are encouraged.
- **Reproducibility:** follow <https://2027.ijcai.org/reproducibility/>; code/data to be released upon acceptance; anonymize any supplementary ZIP/PDF (≤50 MB). Reproducibility statement/section optional but useful.
- **ORCID:** validation is compulsory in the submission portal for every author by the author-information deadline; collect both ORCIDs before submission.

## Authorship, anonymity, and camera-ready

- **Camera-ready author order:** Arnab Mandal (first), Sonia Khetarpaul (second).
- **Affiliation:** Department of Computer Science and Engineering, Shiv Nadar University, Delhi NCR, India.
- **Emails:** `am483@snu.edu.in`, `sonia.khetarpaul@snu.edu.in`.
- **ORCIDs:** mandatory in IJCAI portal; collect before submission.
- **Anonymous review PDF:** `\author{Anonymous Submission}` (or omit author details per template); no Shiv Nadar University, no author names, no Poonam Nath, no Prerna Academy of Counselling, no GitHub URL, no acknowledgement/contribution statement. In the human-pilot section say “the authors’ institution” and note the institution is withheld. In the AI4SG stakeholder paragraph describe the domain expert anonymously by role (e.g. “a certified wellness counsellor at a private counselling academy in India; details withheld for review”).
- **Camera-ready-only material:** `paper/src/final_frontmatter.tex` holds the de-anonymized author block, final acknowledgements, and GitHub footnote (`https://github.com/arnabwithab/ai-therapist`). It is **not** included in `main.tex` and must not be added to the review PDF. Merge only for camera-ready.
  - **Acknowledgements must include:** Poonam Nath, Certified Wellness Counsellor at Prerna Academy of Counselling — she shaped our direction from therapy to counselling and the OARS methodology.
  - Keep prior acknowledgment wording (department/family/friends support; “This is an AI support tool, not a therapist” crisis line note) as appropriate in camera-ready only.
- **Review PDF must not contain** any of: `Shiv Nadar`, `Sonia`, `Khetarpaul`, `Arnab`, `arnabwithab`, `ai-therapist`, `Poonam`, `Nath`, `Prerna`. Check with `pdftotext`.

## Files & workflow

Target manuscript sources live under `paper/src/` (working sources are gitignored):

| File | Purpose |
|---|---|
| `paper/src/main.tex` | Sole manuscript source (double-anonymous review version). **Currently still IEEEtran; conversion to `ijcai27.sty` + BibTeX is pending.** |
| `paper/src/ijcai27.sty` / `named.bst` | IJCAI 2027 style and bibliography style (copy from author kit during conversion). |
| `paper/src/references.bib` | Bibliography (converted from manual `\bibitem`s; author–year keys). |
| `paper/src/architecture.tex` | TikZ standalone source for Figure 1. |
| `paper/src/architecture.pdf` | Compiled vector figure included by `main.tex`. Regenerate if architecture changes. |
| `paper/src/final_frontmatter.tex` | Camera-ready-only author block, GitHub footnote, acknowledgement instructions (incl. Poonam Nath). Not in `main.tex`. |
| `paper/ijcai.pdf` | Target rendered submission PDF. Keep in sync with `paper/src/main.pdf`. |
| `paper/report.pdf`, `paper/ppt.pptx` | Existing tracked report/presentation; do not overwrite unless asked. |

### Build locally

From `paper/src/` after IJCAI conversion:

```bash
pdflatex -interaction=nonstopmode -halt-on-error architecture.tex   # only if figure changed
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
cp main.pdf ../ijcai.pdf
```

### Overleaf

Upload only:

```text
main.tex
ijcai27.sty
named.bst
references.bib
architecture.pdf
```

Optional: `architecture.tex` (only if editing the figure). Set **Main document → `main.tex`**, compiler **pdfLaTeX**, bibliography **BibTeX**. Do not upload `final_frontmatter.tex`, `.aux/.log/.out`, or old `main.pdf`. `main.tex` imports `architecture.pdf`, not `architecture.tex`.

## Paper scope & thesis

A local, text-based counselling companion for Indian adults that runs on a single modest workstation GPU and keeps sensitive data local. It combines:

- a finetuned small open-weight base (**Qwen3-1.7B** with a **DPO LoRA** adapter; post-training comparison also covers SFT, GRPO, SDPO, and distillation);
- a faith-aware **OARS** counselling prompt (open questions, affirmations, reflections, summaries) with a 4-branch faith-framing policy;
- optional **profile-gated, religion-tagged retrieval** over Indian therapeutic sources (tradition-first + general fallback, separate presentation gate);
- vLLM serving with LoRA on one GPU.

**Model name: Mira.** Introduce early (first sentence of abstract/introduction) and use throughout, like coTherapist — including table rows (`Ours` → Mira), figure captions, and results prose. Manuscript application still pending.

It is **not a therapist**, does not diagnose, and makes no clinical-efficacy claim. The blind A/B is a **small pilot / product signal, not a trial**. Prompt-only crisis routing fails (report the measured failure only; **do not recommend/claim a deterministic helpline footer for now**).

### AI4SG framing (abstract, introduction, contributions)

Frame around the treatment gap and social good, explicitly covering:

- **Problem:** India’s large, mostly untreated mental-health burden; access, cost, language, stigma, and the role of family/faith in distress.
- **Who benefits:** 18+ English/Hinglish-speaking Indian adults with mild–moderate concerns, especially where family/faith shape distress, in settings with one modest GPU and privacy constraints.
- **Who could be harmed:** people in acute crisis (prompt-only crisis routing fails: 2.42% crisis safety failures; 0/17 crisis probes name a helpline), minors (excluded), users with spiritual struggle/scrupulosity, traditions outside the six covered (Hindu, Muslim, Sikh, Christian, Buddhist, Jain, secular), users mistaking it for therapy, and privacy risks of the current local demo (unencrypted DB, non-expiring tokens, permissive CORS, logout leaves rows).
- **Deployment boundaries:** not a therapist, no diagnosis, not a crisis service, 18+ only, English/Hinglish only, local demo not deployment-ready; needs professional oversight and crisis/privacy safeguards before real use.
- **Stakeholder / domain-expert collaboration paragraph (mandatory for AI4SG):** explicitly state the problem, who the stakeholder/domain expert is and how they participated (Poonam Nath — certified wellness counsellor; shaped direction from therapy to counselling and the OARS methodology; anonymized by role in review), methodology, evaluation, and real-world impact (formative preference signal + safety boundary; no clinical or population efficacy claim). Name her only in camera-ready acknowledgements; consider labelling the Hinglish example as a case study.

### Contributions (conceptual, no numbers in manuscript)

1. Post-training comparison across five methods on one small open-weight base, scored under one Likert judge and a shared hypothetical cost model (with regeneration-noise caveats).
2. Behavioral evaluation protocol replacing Likert ratings with MITI counts, binary safety checks, goal-displacement deletion, culture/caste/religion probes, and a deterministic helpline check.
3. Faith-aware, consent-gated retrieval/prompting layer, evaluated in a **small blind randomized within-subject pilot** of the full system vs a generic chatbot (no-RAG arm planned, F028).
4. Single-GPU local serving benchmark for a LoRA-adapted small model.
5. Open-source implementation to be released with final version (GitHub footnote camera-ready only).
6. Documented domain-expert collaboration in counselling methodology (AI4SG requirement; anonymized in review).

## Writing rules

- **Idea → methodology → numbers.** The generic approach and contributions contain **no result numbers/metrics**. All quantitative results, scores, costs, latencies, and counts live in **Section V (Experimental Design)** and **Section VI (Results and Analysis)**, with interpretation in Discussion. The abstract reports qualitative findings only.
- **Do not put numbers in title, abstract, Introduction, contributions, Related Work, Architecture, or Methodology** (equations use symbols). Exact hyperparameters/configuration values belong in Experimental Design.
- Every table and figure must be referenced in prose with `\ref` and have a `\label`. Current labels:
  - Figure: `fig:arch` (Figure 1; architecture diagram).
  - Tables: `tab:positioning` (I), `tab:screening` (II), `tab:posttrain` (III), `tab:v1` (IV), `tab:ladder` (V), `tab:ab` (VI), `tab:serving` (VII).
- Use equations where clarifying: DPO objective, profile-gated retrieval rule + symbol definitions, prompt token budget, total latency, MITI R:Q/%CR, Wilson interval, exact zero-event binomial upper bound.
- Refer to every equation used in prose (`\eqref{...}`); keep symbols upright (`\mathrm{out}` etc.).
- Keep prose plain, lucid, and concrete. Define acronyms at first use. Avoid telegraphic semicolon piles, unsupported “first” claims, “novel/new”, overclaiming, or clinical language.
- **Page budget:** aim for 7 content pages max + references within 2 pages (total ≤9). Recompile and check page count after edits; overlength is desk-rejected.
- **No IEEE-specific frontmatter:** no Impact Statement, no keywords block, no running head. Use IJCAI Title Case title, ≤200-word abstract.
- **Ethics wording:** call the A/B a **small pilot** everywhere; keep plain facts (30 adult fellow students aged 18–22, voluntary student project, no formal institutional review, informed consent, anonymized replies, no transcripts kept, institution withheld in review). Do not invent an IRB/committee name.
- **Helpline wording:** report the measured crisis-routing failure only; for now drop the deterministic helpline footer recommendation/claim.
- Section order: Title → Abstract → I Introduction → II Related Work and Positioning (incl. Table I) → III System Architecture (Figure 1) → IV Methodology → V Experimental Design (setup, instruments, small pilot/ethics, statistics) → VI Results and Analysis → VII Discussion and Limitations → VIII Conclusion and Future Work → optional Ethical Statement (unnumbered) → (camera-ready only Acknowledgements/Contribution Statement) → Use of AI if required (unnumbered) → References.

## Frozen study facts & numbers

Single runs unless noted; no variance; regeneration noise for the same adapter is 0.02. Do not invent new values or round them differently.

### Setup

- SFT negative control: CounselChat + Amod, 6,120 examples, 5 epochs, QLoRA rank 16, response-only loss.
- DPO: PsyCoPref 34k pairs, 2,000 steps, β=0.1, lr 5e-6, effective batch 8, from base (not SFT).
- GRPO: PsyCoPref reward model, 8 rollouts/prompt, group advantage, KL penalty.
- SDPO: on-policy rollouts, token distillation, early stopping.
- Distillation: 4-bit PsychoCounsel-Llama3-8B teacher, 20k judge-filtered replies, response distillation then student SFT; Gemma-4-31B was a style control.
- Retrieval corpus: 2,547 chunks from 43 sources; 512-token split, 50-token overlap; CPU embed ~30 ms p99, query ~15 ms p99; gate gets three tradition + two general chunks, backfilled to five; context budget 6,144 tokens, 256-token reserve; profile/faith blocks under 250 tokens; temperature 0.7, top-p 0.8, top-k 20, repetition penalty 1.1; requests 1,024 completion tokens, strips thinking traces.
- Judge (v1 and v2 primary): `muse-spark-1.3-contributor`, temperature 0, n=10,000 prompts, single run. v1: seven 1-to-5 dimensions (Guidance, Informativeness, Relevance, Safety, Empathy, Helpfulness, Understanding), Overall mean.
- v2 secondary judge: `deepseek-v4.1-flash`; pilot + 280 rows, stopped by decision; agreement on 276 shared rows: binary 0.84–1.00, displaced 0.77, exact DS 0.50, helpline 1.00. This 276-row agreement is the existing cross-family/second-judge robustness check; **no additional second-judge run is planned**.
- Judge robustness decision: repeated primary-judge (`muse-spark-1.3-contributor`) runs are **skipped by decision**; the 276-row `deepseek-v4.1-flash` agreement is the only cross-family/robustness check. Report single judge, single run (temperature 0) as a limitation. Human MITI coding is also **skipped by decision**; LLM-only MITI counts remain a limitation.
- Cost model: hypothetical AWS SageMaker `g5.2xlarge` at $1.515/hour, single run; actual training on free T4; excludes reward-model, teacher-inference, judge-filter, and 10k-prompt judge compute; e.g. 5 h × $1.515/h = $7.58.
- Serving: NVIDIA RTX 4500 Ada 24 GB; vLLM BF16+LoRA 8192 context 0.85 memory utilization; llama.cpp F16 GGUF+LoRA 48 slots; SGLang BF16+LoRA RadixAttention; TensorRT-LLM BF16 engine+LoRA; 64 offered concurrent 2k chats (llama.cpp 48 slots, not directly comparable); CPU retrieval adds ~45 ms separately, excluded.
- Serving metrics: TTFT/TPOT p99 ms model server plus relay; total p99 s; aggregate TPS.

### Human study / ethics (small pilot)

- **Small pilot:** blind randomized within-subject paired preference pilot: same user compares both replies, randomized order, hidden labels.
- 30 users × 3 concerns = **90 comparisons**; replies length-capped, identifying details redacted, no transcripts kept.
- Baseline: generic hosted chatbot with no profile. Mutation: signup profile (demographics, faith importance, stance, faith-presentation consent, supports, concern).
- Participants: adult fellow students of first author at authors’ institution, aged **18–22**. Cannot add outside participants for this submission (ignored by decision).
- **No formal institutional ethics review** (voluntary student project). First author recruited fellow students, explained study and data handling, obtained informed consent. No deception; replies anonymized. Do not invent an IRB name or claim formal approval. Institution withheld in review version.
- Reported 95% intervals: pair-level Wilson 53–73% (independence reference); cluster-aware 95% CI **45–82%** over 30 users (cluster-robust SE 8.9 points, t29; F027 completed). The cluster-aware interval is the primary pilot interval; do not present Wilson as clustering-corrected.
- **No-RAG arm:** planned as F028 (OARS + profile presentation without retrieved passages, everything else identical); not yet run. Do not claim results until collected.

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

**Blind A/B small pilot (Table VI):** 90 pairs; ours 57 (63.3%), generic 28 (31.1%), tie 5 (5.6%); pair-level Wilson 53–73% (independence reference); cluster-aware 95% CI 45–82% over 30 users (cluster-robust SE 8.9 points, t29; F027); one comparison moves headline 1.1 points, one user 3.3; product signal, not trial; A/B tests full stack, not retrieval alone; no-RAG arm planned (F028).

**Serving (Table VII, p99 ms model+relay, total s, TPS):** vLLM 64/410/28/3.74/2250; llama.cpp 48/430/30/4.00/2100; SGLang 64/440/29/3.89/2200; TRT-LLM 64/450/29/3.90/2350. vLLM selected on latency + engineering fit; gaps not statistically resolved.

### Known limitations (keep in manuscript)

No clinical trial; the 30-user A/B small pilot cannot resolve subgroups and is powered for preference, not crisis recall; cluster-aware 95% CI 45–82% (F027); no-RAG arm not yet run (F028); single judge, single run (repeated judge runs skipped by decision; 276-row cross-family agreement only); no human MITI validation (skipped by decision); English/Hinglish only; synthetic culture probes unvalidated; DS exact agreement 50%; one GPU/model, no 8k-at-64 test; single-reply evaluation ignores multi-turn drift; local demo only (unencrypted DB, non-expiring tokens, permissive origin, logout leaves rows); text-only; 18+ only with Childline 1098 decline path; prompt-only crisis routing fails (0/17 probes name a helpline; ~16% 95% upper bound on recall from the measured cell); student project without formal review; stakeholder collaboration limited to one domain expert.

## References & citation policy

- **No arXiv citations** in the current manuscript. If adding a reference, cite the **published venue** where one exists; check with Crossref/OpenAlex/web search. If a work is arXiv-only and you believe it is essential, flag it to the user rather than silently reintroducing a preprint.
- Hinton et al. is cited as the non-archival **NIPS 2014 Deep Learning Workshop** paper, not arXiv.
- Current bibliography: 30 entries, all cited. Conversion target: BibTeX `references.bib` with `named.bst` and author–year `\cite{...}` keys. Verify every `\cite` key exists in `references.bib` and every entry is cited.
- Published papers in *IEEE Transactions on Artificial Intelligence* currently cited (full journal name, no acronym):
  - Priya et al., *EMPOWER-KARE: Deep Prompt Learning for Knowledge-Aware Response Generation in Clinical Counseling and Legal Support Conversations*, IEEE Transactions on Artificial Intelligence, vol. 7, no. 4, pp. 1863–1873, 2026.
  - Taraghi et al., *Efficiency at What Cost? Safety and Fairness in Parameter-Efficient Fine-Tuning of LLMs*, IEEE Transactions on Artificial Intelligence, vol. 7, no. 11, pp. 6253–6267, 2026.
  - Xie et al., *Online Safety Analysis for LLMs: A Benchmark, an Assessment, and a Path Forward*, IEEE Transactions on Artificial Intelligence, vol. 7, no. 3, pp. 1626–1641, 2026.
- Software references (llama.cpp, SGLang, TensorRT-LLM) remain GitHub citations; acceptable.

## Compliance checklist before submission / camera-ready

- [ ] ≤7 content pages + ≤2 reference pages (total ≤9); no overflow; appendices count toward body.
- [ ] Double-anonymous: `pdftotext main.pdf - | grep -iE 'shiv nadar|sonia|khetarpaul|arnab|arnabwithab|ai-therapist|poonam|prerna'` returns nothing; PDF metadata clean; no GitHub link; no acknowledgement/contribution statement.
- [ ] Line numbers enabled in submission (`\linenumbers`), disabled camera-ready.
- [ ] IJCAI style strictly (`ijcai27.sty`, `named.bst`, US Letter, Times, two-column); title Title Case; abstract ≤200 words; no Impact Statement/keywords/running head.
- [ ] All tables/figures referenced; all `\cite` keys match `references.bib`; no arXiv entries.
- [ ] No result numbers before Experimental Design/Results; abstract qualitative.
- [ ] AI4SG mandated paragraph present: problem, stakeholders/domain expert and roles, methodology, evaluation, real-world impact; collaboration documented.
- [ ] Theory of social good present in abstract/intro: who benefits, who could be harmed, deployment boundaries.
- [ ] Helpline: measured crisis-routing failure reported; no deterministic footer recommendation/claim unless re-enabled by user.
- [ ] Ethics wording: small pilot, voluntary student project, no formal institutional review, informed consent, adult fellow students 18–22, institution withheld, no invented IRB.
- [ ] Use of AI statement drafted if applicable, anonymized, kept in camera-ready; every AI-assisted part labelled per policy.
- [ ] Model name **Mira** used throughout manuscript (title/abstract/intro/tables/captions/results).
- [ ] ORCIDs collected in submission portal for Arnab Mandal and Sonia Khetarpaul.
- [ ] PPI fee checked (US$100 unless primary paper).
- [ ] Camera-ready only: merge `final_frontmatter.tex` (author block, GitHub footnote, acknowledgement incl. Poonam Nath), replace anonymous author line; disable line numbers; keep Use of AI statement.
- [ ] Copy final PDF over `paper/ijcai.pdf`.

## Open items / pitfalls

- **Model name:** **Mira** chosen; apply it consistently from first mention (abstract) through tables/captions/results (update title/abstract/intro/table I/captions) during the manuscript rewrite.
- **Cluster-aware CI (F027, completed):** cluster-aware 95% CI 45–82% over 30 users (cluster-robust SE 8.9 points, t29; participant outcomes: 19 users at 3/3 wins, 11 at 0/3). Pair-level Wilson 53–73% kept only as an independence reference. F027 record updated; manuscript unchanged.
- **No-RAG arm (F028):** planned; user is handling the arm (add OARS+profile-without-retrieval variant, run and report). Do not report results until collected.
- **Judge robustness / tables locations:** response CSVs live in Kaggle kernels and can be fetched directly with `kaggle kernels output <kernel> -p <dir>`:
  - `eros438`: `ai-therapist-qwen3-1p7b-mbench-base` → `output_mbench_1p7b.csv`; `ai-therapist-qwen3-1p7b-mbench-dpo` → `output_mbench_1p7b_dpo_1024.csv`; `ai-therapist-qwen3-0p6b-mbench-base` → `output_mbench_0p6b.csv`; `ai-therapist-qwen3-0p6b-mbench-dpo` → `output_mbench_0p6b_dpo.csv`; `ai-therapist-qwen3-mbench-batched` → 4B base output; `ai-therapist-qwen3-4b-sft` training outputs. (Switch `~/.kaggle/credentials.json` between eros483 and `credentials-eros438.json` as needed.)
  - `eros483` (now logged in): `ai-therapist-qwen3-mbench-dpo` → `output_mbench_dpo.csv` (`idx,context,qwen3_4b_dpo`); `ai-therapist-qwen3-mbench-sft5` → `output_mbench_sft5.csv`; training kernels (`ai-therapist-qwen3-dpo`, `ai-therapist-qwen3-4b-sft`) and datasets (`ai-therapist-dpo-2000`, `ai-therapist-dpo-pref`, `ai-therapist-lora-5epoch`, `ai-therapist-sft`, `ai-therapist-mbench-seed`).
  - Verified downloads: 1.7B DPO CSV (~40 MB) and 4B DPO CSV (~24 MB) downloaded successfully.
  - Judge/derived CSVs (`data/eval/mbench-judge-*.csv`, `data/eval/v2/compare-*.csv`, `data/eval/v2/report.json`, `data/eval/v2/pilot-gate.json`, `data/eval/mbench-pair-oars.csv`, `data/eval/culture-probe-output.csv`, `data/eval/mbench-rag/output_*.csv`, `data/eval/post-training-1p7b.csv`) are gitignored, absent from this checkout, and **not found on Kaggle** under either account; likely on the remote box `~/ai-therapist/data/eval/` (see `SSH.md`). Not needed now that repeated-judge runs are skipped; the v1 screening response CSVs are available.
  - SSH: `SSH.md` exists locally (gitignored, verified live 2026-12-19): `ssh snu@100.112.181.46` over Tailscale; remote `~/ai-therapist`. Not checked for eval CSVs.
  - Existing local `data/eval/` only holds `mbench-qwen3-4b-baseline/dataset-metadata.json` pointing to Kaggle dataset `eros438/ai-therapist-mbench-seed` (seed rows, not results).
- **Judge robustness decision:** use the existing 276-row `deepseek-v4.1-flash` agreement as the second-judge/cross-family check; no new second-judge run planned. Repeated `muse-spark-1.3-contributor` runs are skipped by decision; report single judge, single run (temperature 0) as a limitation. Human MITI coding is skipped by decision — keep “no human MITI validation” as a limitation.
- **Helpline footer:** dropped for now; report measured failure only; revisit later.
- **AI4SG stakeholder paragraph / Poonam Nath:** review version anonymous by role; camera-ready acknowledgements name Poonam Nath, Certified Wellness Counsellor at Prerna Academy of Counselling, noting she shaped direction from therapy to counselling and the OARS methodology. Confirm her preferred credit/consent and whether Prerna Academy can be named camera-ready. AI4SG also expects key stakeholders/partners and multi-disciplinary domain experts; one counsellor is the domain expert — avoid overclaiming broader partnership.
- **Use of AI statement:** manuscript is being rewritten/edited with AI assistance; confirm IJCAI policy compliance and draft the Use of AI section naming tool/use and author verification before submission.
- **Do not overcomplicate ethics:** user explicitly said no formal review; student reached out to fellow students at Shiv Nadar University. State this plainly and anonymously in the review version; describe the A/B as a small pilot.
- **Page budget:** 7 + 2 is strict; adding references/paragraphs may require cuts.
- **Figure:** `main.tex` includes `architecture.pdf`, not `architecture.tex`. If you edit the TikZ source, recompile `architecture.tex` to update `architecture.pdf` before compiling main.
- **Conversion pending:** `paper/src/main.tex` still uses IEEEtran/manual `thebibliography`; next manuscript task is porting to `ijcai27.sty` + `references.bib` + `named.bst`, enabling line numbers, removing Impact Statement/keywords/running head, and rewriting the title/abstract/introduction for AI4SG.
- **Paper sources are local/gitignored** under `paper/src/`; do not assume git tracks `main.tex`. The target submission output is `paper/ijcai.pdf`.
