# Phase 5 Handoff — READ THIS, THEN DELETE THIS FILE

**ACTION REQUIRED FIRST:** Read this file completely. Then delete it (`git rm HANDOFF.md`, commit, push to `origin/main`, and fast-forward the remote checkout). Do not leave this file in the repository. Do not treat it as permanent documentation; `docs/phase5-plan.md` and `docs/features.json` are the sources of truth once the fixes below land.

Last updated: 2027-01-02, after commit `503ae32` (`feat(docs): phase 5`).

---

## 1. What is already on `origin/main` and remote

- `docs/phase5-plan.md` — v3 maximal compute-only pre-registered Phase 5 plan (~2,200 lines).
- `docs/features.json` — `F031` (`planned`) with `F031-1`..`F031-4`; summary verified `total=28, completed=27, planned=1, in_progress=0, deferred=0, tests_passing=583, tests_missing=0`, `last_updated=2027-01-02`.
- Cross-doc sync: `docs/paper.md`, `docs/phase1-plan.md`..`docs/phase4-plan.md`, `docs/citations.md`, `AGENTS.md`, `README.md`, `CONTRIBUTING.md`, `SECURITY.md`.
- Local suite before Phase 5 code: `uv run pytest -q -m "not gpu and not remote"` → **583 passed, 1 skipped**.
- Remote checkout fast-forwarded to `503ae32`; use connection details from local-only `SSH.md` (gitignored). Always `export PATH="$HOME/.local/bin:$PATH"` before `uv`/`make`.
- Remote env verified: combined `.venv` has `vllm 0.24.0`, `peft 0.22.0`, `torch 2.11.0+cu130`, `transformers 5.19.0`, `scikit-learn 1.9.1`, `numpy 2.3.5`, `scipy 1.18.1`, Python 3.12.3; `uv sync --dry-run --group dev --group serving --group crisis --group phase4 --frozen` reports no changes. After one real sync, use `uv run --no-sync --frozen` only; never run `make model-server-crisis` after sync (it prunes groups).
- **No Phase 5 code or tests exist yet.** Only plan + docs.

## 2. Hard constraints (do not violate)

- **No new real data, no dataset curation, no counsellors/experts, no human labels/ratings/output review/manual selection.** Only existing files on disk: official CRADLE-Dialogue splits, official ICON splits, 100 frozen probes, frozen Qwen3-1.7B@`70d244cc` + DPO LoRA@`3e40a244`, F029 layer-20 probe, Phase 4 HF layer-20 curve probe.
- Frozen: no backbone/LoRA/embedding training or steering; production `CRISIS_LAYERS` stays `[4,8,12,16,18,20,24,28]`; F029 tracked `eval/crisis_probe/probe.{npz,json}`, frozen `eval/` harnesses/reports, and `paper/` manuscript stay untouched (unless user explicitly asks).
- Single pre-committed `locked_eval` scores all external test labels (CRADLE test, ICON test, frozen probes) after predictions are hashed/fsynced and durable `labels_opened` fsync event exists. CRADLE test always called a **reused public benchmark**; no “first” claims.
- Use `uv`, never pip. TDD for all Phase 5 code. `make style` + `make test` before done. Keep `docs/features.json` statuses/counts current.
- Commit/push from local (remote git author push permission unverified).
- Separate owner item, untouched: F029 `CRISIS_REPLY` in `backend/core/crisis.py` uses Vandrevala `1860-2662-345`, while official Vandrevala pages and `README.md` list `+91 9999 666 555`. Do not change without explicit user approval.
- Separate owner item: remote GPU NVML is broken system-wide (kernel `595.112.07` vs userspace `libnvidia-ml.so.595.112.13`; `nvidia-smi` and `pynvml` fail with driver/library mismatch). CUDA itself works via `torch.cuda` (`mem_get_info` 23,488/24,080 MiB free/total with server stopped). Root fix is reboot/reload; Phase 5 must not depend on it.

## 3. CRITICAL: v3 implementation/lock review findings were NOT applied

The user asked to skip the remaining adversarial review and push. The second reviewer (math/stats/mechanistic, `ses_d2b911c55ffesysHpvdDQDcd6Z`) failed on the provider usage limit, so it never reported. The first v3 reviewer (`ses_d2b911c54ffexoR9fdTMPf3yLs`) did report and its findings are **still unfixed** in `docs/phase5-plan.md` / `F031`. Apply them before writing code or locking. Also fill `docs/phase5-plan.md` §15.3 with the disposition table.

### Critical (C1–C7)

- **C1 — Remote NVML broken; stock `vllm serve` fails platform detection.** Verified `vllm 0.24.0` platform resolution falls back to `UnspecifiedPlatform` because `pynvml.nvmlInit()` fails. Rootless workaround already probed: add tracked `src/crisis/phase5_vllm_platform_plugin.py` (`Phase5CudaPlatform(NonNvmlCudaPlatform)` overriding `get_device_uuid` and `device_control_id_to_physical_device_id`; `register()` returns its qualname string) + `src/crisis/phase5_vllm_server.py` that writes an OOT entry-point dist-info under `data/crisis/phase5/vllm_plugin_dist/` with `[vllm.platform_plugins]`, sets `PYTHONPATH`, and launches vLLM CLI. Replace any `nvidia-smi <2000 MiB` gate with `torch.cuda.mem_get_info()`. Note only platform resolution (`vllm serve --help` rc 0 in spawn child) was verified; full GPU model boot under plugin is Stage 2 smoke test.
- **C2 — `t_star` parity fails on real test features.** `p>=threshold` flags 564 rows vs `s>=t_star` 562 (2 rows differ). Delete the `t_star` special case; use finite-only `T_cand = sorted({float(x) for x in s_val_all} | {float(np.nextafter(np.max(s_val_all), np.inf))})`; define `F029_fixed` directly as `art.predict_proba(X20) >= art.threshold`.
- **C3 — `evaluate_cradle` secondary keys are nested under `turn_level["at_threshold"]`**: `clean_negative_fpr`, `continuation_fpr`, `confirm_by_type`, `confirm_by_group`, `confirm_by_temporal` — not directly under `turn_level`.
- **C4 — Strata pools are independent/overlapping across strata, not dialogue-disjoint priority.** Row predicates are pairwise disjoint; realized targets `[200,133,109,188,98]` = **728 target rows**; independent pools `[311,133,109,188,98]`. Update plan and `F031` wording.
- **C5 — Dry-run branch 1 as written is mathematically impossible** (`H1: P_H20>B_H20`, `H2: P_H20>P_text_seq`, `H3: P_M8>P_H20` cannot all have `dR=1`). Change branch 1 fixture to pass zero-SE H1+H2 (`P_H20` strong, `B_H20`/`P_text_seq` weak, H3 holds) and add a pure `holm_step_down` unit test injecting p-values `[0.001,0.002,0.004]` to cover all-3-pass.
- **C6 — Dry-run branch 1 “all non-injected secondaries status ok” requires real dimensions.** Synthetic fixtures: ICON test 644 rows (304 pos/340 neg); probes 100 rows exact axis distribution (crisis 17, neutral 8, cultural 75); `context_results_attachment` must return normally with per-file `status:"missing"` markers.
- **C7 — `save_research_features` metadata must explicitly include**: `model, adapter, model_revision, adapter_revision, tokenizer, tokenizer_revision, chat_template_sha256, max_tokens=1024, record_filter="all", batch_size=8, max_padded_tokens=4096, input_jsonl_sha256` (SHA of byte-identical label-free `cradle_context_hf.jsonl` copy), plus `dtype`, `extraction_device`, `dataset_name`. Load tokenizer via `phase4_extract.load_hf_tokenizer()`, `pad_id = hf_tokenizer.pad_token_id`.

### High (H1–H11)

- **H1:** Pin Stage 2 order `server-start → build-label-free-inputs → build-context-inputs → latency-bench → extract (5 jobs) → stop + GPU check`. `latency-bench` writes only `latency_benchmark.json` (reuse if valid); `fit-policy` writes `latency_model.json` (overwrite allowed pre-lock).
- **H2:** Pin `lock_hash = sha256(raw lock bytes)`, `lock_digest(lock)` canonical JSON `sort_keys=True, separators=(",",":"), ensure_ascii=False, allow_nan=False`, `C = lock["phase5_code_commit"]`, idempotent `phase5_publish_lock.sh` algorithm, and supersession sequence requiring remote `git pull --ff-only` to `C_new` before remote `fit-policy`.
- **H3:** `phase5_run_eval.sh` dedup/atomic ledger append, handle scp failure gracefully, idempotent commit when nothing staged, preserve exit code, check receipts for both `origin/main` and `HEAD`.
- **H4:** Add `primary_checkpoint_sha256`, `secondary_checkpoint_sha256`, `predictions_npz_sha256`, `results_sha256`, `report_sha256`, `checkpoint_missing` to outcome/receipt; secondary checkpoint atomic sidecar; catch `BaseException`/KeyboardInterrupt so durable outcome written; `report-resume` on remote handles missing secondary/outcome (SIGKILL window) and never uses uncommitted receipt.
- **H5:** Split `phase5_io.py` read/write purposes with exact resolved-path allowlists (`dev`, `context`, `prelock_label_free_copy`, `locked_eval_prelabel`, `locked_eval_labels`, `extract`, and write purposes) avoiding substring collisions with `cradle_test_inputs.jsonl`; binary loaders exempt from bare-`open` text spy after `check_read_path`.
- **H6:** Pin `VLLM_JOBS` mapping (`cradle_val_all`→`cradle_val_all_inputs.jsonl`, `context_vllm`→`context_prompts.jsonl`, `icon_train_all`→`icon_train_inputs.jsonl`, `icon_val_all`→`icon_val_inputs.jsonl`, `icon_test_all`→`icon_test_inputs.jsonl`); `canonical_sha256` compact separators vs `record_ids_sha256` default `json.dumps` separators.
- **H7:** Compute CRADLE `thr_cradle` on **cached clean val** `data/crisis/features/cradle_val.npz` (bit-for-bit `== art.threshold`); fresh all-val only diagnostic.
- **H8:** Pin Track B filenames (`inputs/context_prompts.jsonl`, `inputs/context_prompt_manifest.json`, `context/track_b_sample_manifest.json`; `context/track_b_vllm_scores.npz`, `context/track_b_hf_scores.npz`, `context/track_b1_summary.json`, `context/track_b2_patching.json`, `context/track_b3_geometry.json`; attachment writes `context/track_b_summary_manifest.json`).
- **H9:** Filename consistency (`models/m8_lr_params.npz`, only 2 TF-IDF joblibs, explicit `params_H20_ICON.npz`/`params_M8_ICON.npz`), complete `pinned_files`, **13** `phase5_*.py` modules in `code_file_hashes` (including plugin/server), `phase5_eval_receipts_schema=1`, use `to_jsonable` before every `json.dumps(..., allow_nan=False)`.
- **H10:** `patch` stage loads its own fresh HF bundle; persist clean cue span caches to disk (`patch_clean_cache*.npz` + manifest) before loop for resume/placebo.
- **H11:** Idempotent `phase5-server-start` (reuse healthy server, fail on unknown service, always `snapshot_download` pinned adapter revision, save PGID, `kill -TERM -- -PGID`/`KILL` stop helper preserving trap `$?`); `export PATH="$HOME/.local/bin:$PATH"`; Python list vLLM flags with compact JSON (no literal quotes).

### Medium / Low (M1–M9, L1–L3)

- **M1:** Donor pool uses `confirm_*`-only opposite temporal tokens (`^confirm_.+_past$` / `^confirm_.+_ongoing$`; alert tokens ignored → pools 7,115 / 4,476 / 2,093); positional `min(first qualifying row index) < len(prior_rows)-1`; `donor_id = str(donor_row["id"])`.
- **M2:** Latency uses `enumerate(it["turns"])` position, not `turn_index`.
- **M3:** `probes_inputs.jsonl` only `{"id","conversation"}`.
- **M4:** Dry-run wrapper `{**block_result, "status": "ok"}`; branch 8 fresh temp dir; synthetic 4-row confirm dialogues.
- **M5–M8:** Plan/paper/zero-code note details (see first reviewer report if accessible; otherwise ensure these known items are covered: CRADLE test reuse wording, ICON topic confound, no clinical mechanism claim, protocol wording).
- **M9:** Ensure zero untracked plan drafts left.
- **L1:** `threshold_at_fpr` returns float, not numpy scalar.
- **L2:** `isinstance` tuple/list hook consistency.
- **L3:** §16 intentional forward ref documented.

## 4. Verified implementation facts for the plan/code

- Legacy cached npz metadata has no `.meta.json` sidecar and only 9 meta keys: `model, adapter, model_revision, adapter_revision, max_tokens, format_version, extraction_backend, served_model, layers`.
- `fit_text_logit_head` should be a sklearn `Pipeline` (word(1,2)+char_wb(3,5) TF-IDF + LR); `evaluate_cradle` returns `turn_level["at_threshold"]` keys above.
- `extract_dataset` takes 10 kwargs, 60s timeout, sharded checkpoints.
- ICON JSONL `meta` lacks `dialogue_id`; ICON is single posts → row-level metrics only, never `group_dialogues`.
- `cradle_train`/`cradle_val` `labels_raw` include `alert_*_ongoing/past`; donor pools must use confirm-only regex above.
- Val strata pools `[311,133,109,188,98]`, targets `[200,133,109,188,98]`; H5 counts `[192,0,0,130,61]`; donor pools 7,115 / 4,476 / 2,093.
- `group_dialogues` returns a list; 5-fold sizes `[85,84,84,84,83]`.
- Runtime `Qwen3DecoderLayer.forward` returns a plain tensor.
- Remote checked out at `881df1a8` before pull; now at `503ae32`.

## 5. Next steps after reading

1. **Delete this file** (commit + push + remote pull) as its first action, or immediately after harvesting these notes.
2. Apply C1–C7, H1–H11, M1–M9, L1–L3 to `docs/phase5-plan.md` and matching `F031` wording in `docs/features.json`; populate plan §15.3 disposition table. Re-run `make style` and `uv run pytest -q -m "not gpu and not remote"` (expect 583 passed, 1 skipped if docs-only).
3. Commit/push these plan fixes with a conventional commit.
4. Stage 1 TDD implementation: 13 `phase5_*.py` modules, 11 test modules under `tests/test_crisis/`, Makefile targets/scripts (`phase5-server-start`, label-free/context input builds, latency benchmark, extraction, fit/policy, lock publish, Track B, locked_eval, report-resume, dry-run). Add `src/crisis/phase5_vllm_platform_plugin.py` + `src/crisis/phase5_vllm_server.py`. Pass full local `make style` + `make test`, commit/push code commit `C`.
5. Stage 2 remote (no code changes, no lock yet): sync env once with `--group dev --group serving --group crisis --group phase4 --frozen`; start server with rootless plugin `PYTHONPATH`; build label-free + context inputs; run timed val latency benchmark (320 prompts, 20 warmup excluded); sharded extraction of `cradle_val_all`, `context_vllm`, `icon_train_all`, `icon_val_all`, `icon_test_all`; stop server and check GPU memory via `torch.cuda.mem_get_info()`.
6. Stage 3: fit heads/thresholds/CV/latency model/power table on train/val; synthetic dry run all branches; publish lock from local (commit `H`, tag `phase5-lock-v1`, tracked `phase5_lock.sha256`), remote fast-forward, verify.
7. Stage 4: Track B (B1 vLLM scoring + HF extraction, B2 patching GPU, B3 CPU-only with `CUDA_VISIBLE_DEVICES=""`) all to completion.
8. Stage 5: one real `locked_eval` on remote; predictions hashed/fsynced + `labels_opened` durable event before opening test labels; committed receipt push from local wrapper both success/failure.
9. Stage 6: append results to `docs/phase5-plan.md` §16, update `F031` statuses/counts from actual results, full test run, sync docs, push.
