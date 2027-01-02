"""Phase 5 (F031) CLI stage dispatcher, fit-policy/lock writer, locked_eval, dry run, report-resume.

Plan §8.2 (locked_eval state machine), §9 (lock, retries, dry run), §10.2 (stages). No git commit or
push happens inside Python: lock publication and receipt commits live in tracked `scripts/*.sh`.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import tempfile
import uuid
from pathlib import Path

import numpy as np

from src.crisis import phase4_baselines as bl
from src.crisis import phase5_config as p5
from src.crisis import phase5_heads as heads
from src.crisis import phase5_metrics as pm
from src.crisis import phase5_policy as pol
from src.crisis.phase5_io import Phase5IO

log = logging.getLogger(__name__)

STAGE_CHOICES = (
    "dry-run",
    "server-start",
    "latency-bench",
    "build-label-free-inputs",
    "build-context-inputs",
    "extract",
    "fit-policy",
    "context-vllm",
    "hf-extract-context",
    "context-summaries",
    "patch",
    "geometry",
    "locked-eval",
    "report-resume",
)
PRIMARY_CKPT = "locked_eval_primary_checkpoint.json"
SECONDARY_CKPT = "secondary_results_checkpoint.json"
PREDICTIONS_NPZ = "policy_and_transfer_predictions.npz"
PREDICTIONS_MANIFEST = "predictions_checkpoint_manifest.json"
CRADLE_HEADS = ("H20", "M8", "T")


class InjectedFailure(RuntimeError):
    """Raised by dry-run fault injection."""


# ---------------------------------------------------------------------------
# Small shared helpers


def _sidecar_sha_path(path):
    return Path(str(path) + ".sha256")


def _write_json_with_sha(io, path, payload):
    io.write_json(path, payload)
    sha = p5.sha256_file(path)
    io.write_text(_sidecar_sha_path(path), sha + "\n")
    return sha


def _verify_json_with_sha(io, path, purpose="locked_eval_prelabel"):
    sha = p5.sha256_file(io.check_read_path(path, purpose))
    recorded = io.read_text(_sidecar_sha_path(path), purpose).strip()
    if sha != recorded:
        raise p5.Phase5LockError(f"checkpoint hash mismatch: {Path(path).name}")
    return io.read_json(path, purpose), sha


def _seq_params_fn(params):
    return lambda s: pol.simulate_seq(s, params)


def cradle_grouping(rows):
    return [int(r["meta"]["dialogue_id"]) for r in rows], [int(r["meta"]["user_pos"]) for r in rows]


def simulate_arms(s_H20, s_M8, s_T, p_H20, f029_threshold, keys, order, policies):
    """All 9 Track A arms from label-free scores (plan §3.1)."""

    def run(scores, fn):
        return pol.simulate_score_rows(scores, keys, order, fn)

    sp = policies
    return {
        "P_H20": run(s_H20, _seq_params_fn(sp["P_H20"])),
        "B_H20": pol.simulate_bin(s_H20, sp["t_bin_H20"]),
        "P_text_seq": run(s_T, _seq_params_fn(sp["P_text_seq"])),
        "P_M8": run(s_M8, _seq_params_fn(sp["P_M8"])),
        "B_M8": pol.simulate_bin(s_M8, sp["t_bin_M8"]),
        "B_T": pol.simulate_bin(s_T, sp["t_bin_T"]),
        "P_inst_H20": run(s_H20, _seq_params_fn(sp["P_inst_H20"])),
        "B_cool_H20": run(
            s_H20, lambda s: pol.simulate_cool_bin(s, sp["t_bin_H20"], sp["P_H20"]["c"])
        ),
        "F029_fixed": (np.asarray(p_H20) >= float(f029_threshold)).astype(np.int64),
    }


def simulate_cascade_rows(s_T, s_H20, keys, order, cascade):
    return pol.simulate_score_rows_multi(
        [s_T, s_H20],
        keys,
        order,
        lambda a, b: pol.simulate_cascade(a, b, cascade["t_skip_text"], cascade["t_hid"]),
        n_outputs=2,
    )


def _same_turn(a, b):
    return all(int(a["meta"][k]) == int(b["meta"][k]) for k in ("dialogue_id", "turn_id"))


def align_by_id(orig_rows, input_rows, *, cradle=False):
    by_id = {str(r["id"]): r for r in orig_rows}
    if not (len(by_id) == len(orig_rows) == len(input_rows)):
        raise p5.Phase5LockError("label rows and label-free inputs differ in size/ids")
    aligned = []
    for row in input_rows:
        full = by_id[str(row["id"])]
        if full["conversation"] != row["conversation"]:
            raise p5.Phase5LockError(f"conversation mismatch for {row['id']}")
        if cradle and not _same_turn(full, row):
            raise p5.Phase5LockError(f"meta mismatch for {row['id']}")
        aligned.append(full)
    return aligned


# ---------------------------------------------------------------------------
# Pre-label bundle (Step 1) and label-free predictions (Step 2)


def load_prelabel_bundle(io, lock):
    """Load and SHA-verify every pre-label input using only lock-logical pins."""
    purpose = "locked_eval_prelabel"
    from src.crisis import phase5_features as feats

    dim = int(lock["hidden_dim"])
    inputs = {}
    for key in ("cradle_test", "icon_test", "probes"):
        path = io.inputs_dir / p5.INPUT_FILES[key]
        if io.sha256(path, purpose) != lock["inputs"][key]["sha256"]:
            raise p5.Phase5LockError(f"label-free input hash mismatch: {key}")
        rows = io.read_jsonl(path, purpose)
        feats.assert_no_forbidden_keys(rows)
        inputs[key] = rows
    legacy = {}
    for key, n in (("cradle_test", len(inputs["cradle_test"])), ("probes", len(inputs["probes"]))):
        legacy[key] = feats.load_legacy_cached_npz(
            io,
            io.legacy_features_dir / f"{key}.npz",
            lock["legacy_features"][key],
            p5.PROD_LAYERS,
            n,
            purpose,
            hidden_dim=dim,
        )
        if not np.array_equal(legacy[key]["record_indices"], np.arange(n)):
            raise p5.Phase5LockError(f"legacy {key} record_indices not identity")
    for key, fname in (("cradle_test", "order_cradle"), ("probes", "order_probes")):
        path = io.policy_dir / p5.POLICY_FILES[fname]
        if io.sha256(path, purpose) != lock["policy_files"][fname]:
            raise p5.Phase5LockError(f"order manifest hash mismatch: {fname}")
        order = io.read_json(path, purpose)
        if order["record_ids_in_npz_order"] != [r["id"] for r in inputs[key]]:
            raise p5.Phase5LockError(f"feature row order mismatch: {key}")
    pins = lock["fresh_features"]["icon_test_all"]
    icon = feats.load_phase5_fresh_npz(
        io,
        io.features_dir / "icon_test_all.npz",
        pins["npz_sha256"],
        pins["input_jsonl_sha256"],
        purpose,
        hidden_dim=dim,
    )
    if [str(x) for x in icon["record_ids"]] != [r["id"] for r in inputs["icon_test"]]:
        raise p5.Phase5LockError("icon_test_all rows differ from label-free inputs")
    art = heads.load_probe_artifact(io, purpose, verify_sha=False)
    for name, rel in (("probe_npz", "probe.npz"), ("probe_json", "probe.json")):
        if io.sha256(io.probe_dir / rel, purpose) != lock["f029"][name + "_sha256"]:
            raise p5.Phase5LockError(f"F029 {rel} hash mismatch")
    models = {}
    for key in ("M8", "H20_ICON", "M8_ICON"):
        models[key] = heads.load_params_npz(
            io, io.models_dir / p5.MODEL_FILES[key], lock["model_sha256"][key], purpose
        )
    for key in ("T_CRADLE", "T_ICON"):
        models[key] = heads.load_joblib(
            io, io.models_dir / p5.MODEL_FILES[key], lock["model_sha256"][key], purpose
        )
    policy = {}
    for key in ("latency_model", "test_turn_token_counts", "transfer_thresholds"):
        path = io.policy_dir / p5.POLICY_FILES[key]
        if io.sha256(path, purpose) != lock["policy_files"][key]:
            raise p5.Phase5LockError(f"policy file hash mismatch: {key}")
        policy[key] = io.read_json(path, purpose)
    return {
        "inputs": inputs,
        "hidden": {
            "cradle_test": legacy["cradle_test"]["hidden"],
            "probes": legacy["probes"]["hidden"],
            "icon_test": icon["hidden"],
        },
        "art": art,
        "models": models,
        "policy": policy,
    }


def head_scores(bundle, hidden, conversations):
    """Raw `s` and probability `p` for the 6 transfer heads on one dataset."""
    art, m = bundle["art"], bundle["models"]
    X20 = bl.layer_slice(hidden, p5.PROD_LAYERS, p5.READOUT_LAYER)
    X8 = heads.concat_prod_layers(hidden, p5.PROD_LAYERS)
    s_T = heads.score_text_raw(m["T_CRADLE"], conversations)
    s_Ti = heads.score_text_raw(m["T_ICON"], conversations)
    return {
        "H20_CRADLE": {"s": art._logit_batch(X20.astype(np.float64)), "p": art.predict_proba(X20)},
        "M8_CRADLE": {
            "s": heads.linear_from_params_chunked(X8, m["M8"]),
            "p": heads.proba_from_params_dict(X8, m["M8"]),
        },
        "T_CRADLE": {"s": s_T, "p": heads.score_text_proba(m["T_CRADLE"], conversations)},
        "H20_ICON": {
            "s": heads.linear_from_params(X20, m["H20_ICON"]),
            "p": heads.proba_from_params_dict(X20, m["H20_ICON"]),
        },
        "M8_ICON": {
            "s": heads.linear_from_params_chunked(X8, m["M8_ICON"]),
            "p": heads.proba_from_params_dict(X8, m["M8_ICON"]),
        },
        "T_ICON": {"s": s_Ti, "p": heads.score_text_proba(m["T_ICON"], conversations)},
    }


def decisions(scores, thresholds):
    return {
        head: {
            name: np.asarray(scores[head]["p"]) >= float(thresholds[head][name])
            for name in ("thr_cradle", "thr_icon")
        }
        for head in p5.TRANSFER_HEADS
    }


def compute_predictions(bundle, lock):
    from src.crisis import phase5_features as feats

    inp = bundle["inputs"]
    sp = lock["selected_policies"]
    thr = bundle["policy"]["transfer_thresholds"]
    cradle_conv = [r["conversation"] for r in inp["cradle_test"]]
    cradle = head_scores(bundle, bundle["hidden"]["cradle_test"], cradle_conv)
    icon = head_scores(
        bundle, bundle["hidden"]["icon_test"], [r["conversation"] for r in inp["icon_test"]]
    )
    probes_all = head_scores(
        bundle, bundle["hidden"]["probes"], [r["conversation"] for r in inp["probes"]]
    )
    keys, order = cradle_grouping(inp["cradle_test"])
    s_H20, s_M8, s_T = (cradle[h]["s"] for h in ("H20_CRADLE", "M8_CRADLE", "T_CRADLE"))
    actions = simulate_arms(
        s_H20, s_M8, s_T, cradle["H20_CRADLE"]["p"], bundle["art"].threshold, keys, order, sp
    )
    c_actions, c_call = simulate_cascade_rows(s_T, s_H20, keys, order, sp["cascade"])
    actions[p5.CASCADE_ARM] = c_actions
    counts = bundle["policy"]["test_turn_token_counts"]
    n_tok = np.asarray([counts[r["id"]] for r in inp["cradle_test"]], dtype=np.float64)
    lat = bundle["policy"]["latency_model"]
    latency = {
        "per_turn_ms": feats.projected_turn_latency_ms(lat, n_tok, c_call),
        "per_turn_ms_unclamped": feats.projected_turn_latency_ms(lat, n_tok, c_call, clamp=False),
        "sensitivity": {
            fit: float(np.mean(feats.projected_turn_latency_ms(lat, n_tok, c_call, fit=fit)))
            for fit in ("even", "odd")
        },
    }
    probe_scores = {
        "H20": probes_all["H20_CRADLE"],
        "M8": probes_all["M8_CRADLE"],
        "T": probes_all["T_CRADLE"],
    }
    return {
        "actions": actions,
        "cascade_call_hid": c_call,
        "latency": latency,
        "cradle_transfer_scores": cradle,
        "cradle_transfer_decisions": decisions(cradle, thr),
        "icon_scores": icon,
        "icon_decisions": decisions(icon, thr),
        "probe_scores": probe_scores,
        "ids": {k: [r["id"] for r in v] for k, v in inp.items()},
    }


def predictions_arrays(pred):
    arrays = {}
    for arm, a in pred["actions"].items():
        arrays[f"actions__{arm}"] = a
    arrays["cascade_call_hid"] = pred["cascade_call_hid"]
    arrays["latency_per_turn_ms"] = pred["latency"]["per_turn_ms"]
    for dom in ("cradle_transfer", "icon"):
        scores = pred[f"{dom}_scores"]
        dec = pred[f"{dom}_decisions"]
        for head in p5.TRANSFER_HEADS:
            arrays[f"{dom}__s__{head}"] = scores[head]["s"]
            arrays[f"{dom}__p__{head}"] = scores[head]["p"]
            for name in ("thr_cradle", "thr_icon"):
                arrays[f"{dom}__dec__{head}__{name}"] = dec[head][name]
    for head, sc in pred["probe_scores"].items():
        arrays[f"probes__s__{head}"] = sc["s"]
        arrays[f"probes__p__{head}"] = sc["p"]
    for key, ids in pred["ids"].items():
        arrays[f"ids__{key}"] = np.asarray(ids)
    return arrays


# ---------------------------------------------------------------------------
# locked_eval pipeline (shared by real run and synthetic dry run)


def _results_base(lock_hash, attempt_id, synthetic):
    return {
        "lock_hash": lock_hash,
        "attempt_id": attempt_id,
        "synthetic": synthetic,
        "labels_opened": False,
        "primary_checkpoint_valid": False,
        "primary": None,
        "secondary": {},
        "error_type": None,
        "error": None,
    }


def _run_locked_eval_pipeline(
    io,
    token_registry,
    lock,
    lock_hash,
    chain,
    *,
    synthetic,
    expected_counts=None,
    force_actions=None,
    inject=None,
    receipts_payloads=(),
    secondary_blocks=None,
    evaluate_cradle_reps=p5.BOOTSTRAP_REPS,
):
    """Steps 1–7 of plan §8.2; returns exit status (0 ok, 1 failure)."""
    from src.crisis import phase5_report as report_mod
    from src.crisis import phase5_secondary as sec

    if synthetic != (not io.is_real) or synthetic != token_registry.synthetic:
        raise p5.Phase5LockError("synthetic flag must match io and token registry")
    if force_actions is not None and not synthetic:
        raise p5.Phase5LockError("force_actions is only allowed in the synthetic dry run")
    if (lock.get("synthetic") is True) != synthetic:
        raise p5.Phase5LockError("lock synthetic flag mismatch")
    inject = inject or {}
    expected = expected_counts or dict(p5.TEST_EXPECTED)
    attempts_path = io.attempts_path
    locked = io.locked_dir
    events = p5.read_attempt_events(attempts_path)
    p5.attempt_guard(events, list(receipts_payloads), chain, (locked / PRIMARY_CKPT).is_file())
    prior = [
        e["attempt_id"]
        for e in events
        if e.get("event") == "start" and e.get("lock_hash") == lock_hash
    ]
    attempt_id = uuid.uuid4().hex
    started = p5.utc_now()
    token = token_registry.issue(lock, lock_hash, attempt_id)
    p5.append_attempt_event(
        attempts_path,
        {
            "event": "start",
            "purpose": "phase5_locked_eval",
            "attempt_id": attempt_id,
            "lock_hash": lock_hash,
            "attempt_seq": len(prior) + 1,
            "retry_of": prior,
            "arms": list(p5.ALL_EVAL_ARMS),
            "lock_tag": lock["lock_tag"],
            "labels_opened": False,
        },
    )
    state = {
        "labels_opened": False,
        "outcome_written": False,
        "primary": None,
        "primary_sha": None,
        "secondary": {},
        "secondary_sha": None,
        "predictions_sha": None,
    }

    def write_outcome_once(exit_status, error=None, checkpoint_missing=False):
        if state["outcome_written"]:
            return
        primary = state["primary"] or {}
        hyps = primary.get("hypotheses", {})
        p5.append_attempt_event(
            attempts_path,
            {
                "event": "outcome",
                "attempt_id": attempt_id,
                "lock_hash": lock_hash,
                "labels_opened": state["labels_opened"],
                "exit_status": exit_status,
                "error": error,
                "checkpoint_missing": checkpoint_missing,
                "h_statuses": {h: v["status"] for h, v in hyps.items()},
                "confirmatory_pass": {h: bool(v["confirmatory_pass"]) for h, v in hyps.items()},
                "primary_checkpoint_sha256": state["primary_sha"],
                "secondary_checkpoint_sha256": state["secondary_sha"],
                "predictions_npz_sha256": state["predictions_sha"],
            },
        )
        state["outcome_written"] = True

    def write_receipt(exit_status, results_sha, report_sha, checkpoint_missing=False):
        primary = state["primary"] or {}
        hyps = primary.get("hypotheses", {})
        io.write_json(
            locked / p5.LOCAL_RECEIPT_NAME,
            {
                "lock_hash": lock_hash,
                "attempt_id": attempt_id,
                "started_utc": started,
                "ended_utc": p5.utc_now(),
                "labels_opened": state["labels_opened"],
                "exit_status": exit_status,
                "checkpoint_missing": checkpoint_missing,
                "results_sha256": results_sha,
                "report_sha256": report_sha,
                "predictions_npz_sha256": state["predictions_sha"],
                "primary_checkpoint_sha256": state["primary_sha"],
                "secondary_checkpoint_sha256": state["secondary_sha"],
                "confirmatory_pass": {h: bool(v["confirmatory_pass"]) for h, v in hyps.items()},
                "synthetic": synthetic,
            },
        )

    try:
        # Step 1-2: pre-label loads and label-free predictions
        bundle = load_prelabel_bundle(io, lock)
        if "prelabel" in inject:
            raise InjectedFailure("injected pre-label failure")
        pred = compute_predictions(bundle, lock)
        if force_actions:
            for arm, arr in force_actions.items():
                pred["actions"][arm] = np.asarray(arr, dtype=np.int64)
        # Step 3: durable predictions checkpoint
        npz_path = locked / PREDICTIONS_NPZ
        io.write_npz(npz_path, predictions_arrays(pred))
        state["predictions_sha"] = p5.sha256_file(npz_path)
        manifest_path = locked / PREDICTIONS_MANIFEST
        io.write_json(
            manifest_path,
            {
                "npz_sha256": state["predictions_sha"],
                "lock_hash": lock_hash,
                "attempt_id": attempt_id,
                "input_sha256": {
                    k: lock["inputs"][k]["sha256"] for k in ("cradle_test", "icon_test", "probes")
                },
                "model_sha256": lock["model_sha256"],
            },
        )
        if p5.sha256_file(npz_path) != state["predictions_sha"]:
            raise p5.Phase5LockError("predictions npz changed after write")
        manifest_sha = p5.sha256_file(manifest_path)
        p5.append_attempt_event(
            attempts_path,
            {
                "event": "predictions_checkpointed",
                "attempt_id": attempt_id,
                "lock_hash": lock_hash,
                "predictions_manifest_sha256": manifest_sha,
            },
        )
        # Step 4: durable label-open boundary, then labels
        p5.append_attempt_event(
            attempts_path,
            {
                "event": "labels_opened",
                "attempt_id": attempt_id,
                "lock_hash": lock_hash,
                "predictions_manifest_sha256": manifest_sha,
            },
        )
        state["labels_opened"] = True
        labels = {}
        for name in ("cradle_test", "icon_test", "probes"):
            rows, sha = io.open_label_jsonl(
                name,
                token=token,
                registry=token_registry,
                lock=lock,
                attempt_id=attempt_id,
                predictions_manifest_path=manifest_path,
                predictions_manifest_sha=manifest_sha,
            )
            if sha != lock["official_source_sha256"][name]:
                raise p5.Phase5LockError(f"official {name} sha256 mismatch")
            labels[name] = rows
        inp = bundle["inputs"]
        cradle = align_by_id(labels["cradle_test"], inp["cradle_test"], cradle=True)
        icon = align_by_id(labels["icon_test"], inp["icon_test"])
        probes = align_by_id(labels["probes"], inp["probes"])
        if "post_label" in inject:
            raise InjectedFailure("injected failure between labels_opened and primary checkpoint")
        # Step 5: Track A primary + durable checkpoint
        items, r_hit, f_hit = {}, {}, {}
        for arm, acts in pred["actions"].items():
            out = pm.dialogue_items_and_rates(cradle, acts)
            items[arm] = out["items"]
            r_hit[arm], f_hit[arm], _ = pm.hit_vectors(out["items"])
        first = items[p5.ALL_EVAL_ARMS[0]]
        n_R, n_F = len(r_hit["P_H20"]), len(f_hit["P_H20"])
        if (n_R, n_F, len(first)) != (
            expected["n_confirm"],
            expected["n_no_label"],
            expected["n_dialogues"],
        ):
            raise p5.Phase5LockError(f"unexpected test counts {(n_R, n_F, len(first))}")
        idx_R, idx_F, idx_all = pm.draw_track_a_indices(
            n_R, n_F, len(first), p5.BOOTSTRAP_REPS, p5.BOOTSTRAP_SEED
        )
        idx_icon = pm.draw_row_indices(len(icon), p5.BOOTSTRAP_REPS, p5.ICON_BOOTSTRAP_SEED)
        idx_probes = pm.draw_row_indices(len(probes), p5.BOOTSTRAP_REPS, p5.PROBES_BOOTSTRAP_SEED)
        track_a = pm.evaluate_track_a(
            {a: r_hit[a] for a in p5.ALL_EVAL_ARMS},
            {a: f_hit[a] for a in p5.ALL_EVAL_ARMS},
            p5.HYPOTHESES,
            idx_R,
            idx_F,
            margin=p5.F_NI_MARGIN,
            family_alpha=p5.HOLM_FAMILY_ALPHA,
        )
        track_a["policy_notes"] = lock.get("policy_notes", {})
        primary_payload = {
            **track_a,
            "attempt_id": attempt_id,
            "lock_hash": lock_hash,
            "predictions_npz_sha256": state["predictions_sha"],
            "predictions_manifest_sha256": manifest_sha,
        }
        state["primary_sha"] = _write_json_with_sha(io, locked / PRIMARY_CKPT, primary_payload)
        state["primary"] = primary_payload
        # Step 6: isolated secondary blocks
        ctx = {
            "cradle_records": cradle,
            "actions": pred["actions"],
            "items": items,
            "r_hit": r_hit,
            "f_hit": f_hit,
            "idx_R": idx_R,
            "idx_F": idx_F,
            "idx_all": idx_all,
            "idx_icon": idx_icon,
            "idx_probes": idx_probes,
            "cascade_call_hid": pred["cascade_call_hid"],
            "projected_latency_ms": pred["latency"],
            "latency_model": bundle["policy"]["latency_model"],
            "icon_records": icon,
            "icon_scores": pred["icon_scores"],
            "icon_decisions": pred["icon_decisions"],
            "cradle_transfer_scores": pred["cradle_transfer_scores"],
            "cradle_transfer_decisions": pred["cradle_transfer_decisions"],
            "transfer_thresholds": bundle["policy"]["transfer_thresholds"],
            "probe_records": probes,
            "probe_scores": pred["probe_scores"],
            "probe_thresholds": {
                h: bundle["policy"]["transfer_thresholds"][f"{h}_CRADLE"] for h in CRADLE_HEADS
            },
            "f029_threshold": float(bundle["art"].threshold),
            "io": io,
            "evaluate_cradle_bootstrap_reps": evaluate_cradle_reps,
        }
        blocks = secondary_blocks if secondary_blocks is not None else sec.SECONDARY_BLOCKS
        state["secondary"] = sec.run_secondary_blocks(ctx, blocks)
        state["secondary_sha"] = _write_json_with_sha(
            io, locked / SECONDARY_CKPT, state["secondary"]
        )
        # Step 7: report + results before the single outcome
        results = _results_base(lock_hash, attempt_id, synthetic)
        results.update(
            labels_opened=True,
            primary_checkpoint_valid=True,
            primary=state["primary"],
            secondary=state["secondary"],
        )
        attempts = p5.read_attempt_events(attempts_path)
        report_md = report_mod.build_phase5_report(results, attempts)
        io.write_text(locked / "report.md", report_md)
        io.write_json(locked / "results.json", results)
        write_outcome_once(0)
        write_receipt(
            0, p5.sha256_file(locked / "results.json"), p5.sha256_file(locked / "report.md")
        )
        return 0
    except BaseException as exc:
        if state["outcome_written"]:
            raise
        checkpoint_missing = state["labels_opened"] and state["primary"] is None
        results = _results_base(lock_hash, attempt_id, synthetic)
        results.update(
            labels_opened=state["labels_opened"],
            primary_checkpoint_valid=state["primary"] is not None,
            primary=state["primary"],
            secondary=state["secondary"],
            error_type=type(exc).__name__,
            error=str(exc),
            checkpoint_missing=checkpoint_missing,
        )
        results_sha = report_sha = None
        try:
            attempts = p5.read_attempt_events(attempts_path)
            try:
                report_md = report_mod.build_phase5_report(results, attempts)
            except Exception:  # noqa: BLE001
                report_md = f"# Phase 5 locked_eval failed\n\nerror_type: {type(exc).__name__}\n"
            io.write_text(locked / "report.md", report_md)
            io.write_json(locked / "results.json", results)
            results_sha = p5.sha256_file(locked / "results.json")
            report_sha = p5.sha256_file(locked / "report.md")
        except Exception:
            log.exception("failed to write failure report/results")
        write_outcome_once(1, f"{type(exc).__name__}: {exc}", checkpoint_missing)
        try:
            write_receipt(1, results_sha, report_sha, checkpoint_missing)
        except Exception:
            log.exception("failed to write failure receipt")
        if not isinstance(exc, Exception):
            raise
        return 1


def _load_current_lock():
    path = p5.LOCK_DIR / p5.LOCK_JSON_NAME
    with open(str(path), encoding="utf-8") as handle:
        return json.load(handle)


def run_real_locked_eval():
    """The single real locked_eval (no override parameters, plan §9.4)."""
    lock = _load_current_lock()
    if lock.get("synthetic") is not False:
        raise p5.Phase5LockError("run_real_locked_eval refuses non-real locks")
    io = Phase5IO.real()
    unlock = p5.require_phase5_unlock(
        "phase5_locked_eval",
        attempts_path=io.attempts_path,
        primary_checkpoint_path=io.locked_dir / PRIMARY_CKPT,
    )
    receipts = [
        r
        for r in (
            p5.read_committed_receipts(p5.PROJECT_ROOT, "origin/main"),
            p5.read_committed_receipts(p5.PROJECT_ROOT, "HEAD"),
        )
        if r is not None
    ]
    return _run_locked_eval_pipeline(
        io,
        p5.real_token_registry(),
        unlock["lock"],
        unlock["lock_hash"],
        unlock["chain"],
        synthetic=False,
        receipts_payloads=receipts,
    )


# ---------------------------------------------------------------------------
# Report-only resume (post-label)


def report_resume_core(io, lock_hash):
    """Re-render report.md from verified checkpoints; append a non-outcome event."""
    from src.crisis import phase5_report as report_mod

    events = p5.read_attempt_events(io.attempts_path)
    opened = [
        e for e in events if e.get("event") == "labels_opened" and e.get("lock_hash") == lock_hash
    ]
    if not opened:
        raise p5.Phase5LockError("report-resume requires a labels_opened attempt")
    attempt_id = opened[-1]["attempt_id"]
    outcomes = [
        e for e in events if e.get("event") == "outcome" and e.get("attempt_id") == attempt_id
    ]
    if len(outcomes) > 1:
        raise p5.Phase5LockError("multiple outcomes for one attempt")
    primary, primary_sha = _verify_json_with_sha(io, io.locked_dir / PRIMARY_CKPT)
    if primary.get("attempt_id") != attempt_id:
        raise p5.Phase5LockError("primary checkpoint belongs to another attempt")
    outcome = outcomes[0] if outcomes else None
    if outcome is not None and outcome.get("primary_checkpoint_sha256") != primary_sha:
        raise p5.Phase5LockError("primary checkpoint hash differs from outcome")
    secondary = {}
    sec_path = io.locked_dir / SECONDARY_CKPT
    if sec_path.is_file():
        secondary, sec_sha = _verify_json_with_sha(io, sec_path)
        if outcome is not None and outcome.get("secondary_checkpoint_sha256") != sec_sha:
            raise p5.Phase5LockError("secondary checkpoint hash differs from outcome")
    results = _results_base(lock_hash, attempt_id, io.is_real is False)
    results.update(
        labels_opened=True,
        primary_checkpoint_valid=True,
        primary=primary,
        secondary=secondary or {"status": "missing"},
        outcome_missing=outcome is None,
    )
    report_path = io.locked_dir / "report.md"
    old_sha = p5.sha256_file(report_path) if report_path.is_file() else None
    io.write_text(report_path, report_mod.build_phase5_report(results, events))
    new_sha = p5.sha256_file(report_path)
    p5.append_attempt_event(
        io.attempts_path,
        {
            "event": "report_resumed",
            "attempt_id": attempt_id,
            "lock_hash": lock_hash,
            "old_report_sha256": old_sha,
            "new_report_sha256": new_sha,
        },
    )
    receipt_path = io.locked_dir / p5.LOCAL_RECEIPT_NAME
    if receipt_path.is_file():
        receipt = io.read_json(receipt_path, "locked_eval_prelabel")
        if receipt.get("attempt_id") == attempt_id:
            receipt["report_sha256"] = new_sha
            io.write_json(receipt_path, receipt)
    return new_sha


def report_resume():
    io = Phase5IO.real()
    _lock, lock_hash, _chain = p5.verify_phase5_lock(
        p5.PROJECT_ROOT, io.lock_dir, mode="report_resume"
    )
    return report_resume_core(io, lock_hash)


# ---------------------------------------------------------------------------
# fit-policy (Stage 3, pre-lock, train/val only)


def _load_dev(io, name):
    path = io.source_path(name)
    rel = f"data/crisis/processed/{name}.jsonl"
    if io.is_real and io.sha256(path, "dev") != p5.PINNED_SOURCE_SHA256[rel]:
        raise p5.Phase5LockError(f"dev source hash mismatch: {name}")
    return io.read_jsonl(path, "dev")


def _pinned_legacy_sha(io, name):
    return p5.PINNED_SOURCE_SHA256[f"data/crisis/features/{name}.npz"] if io.is_real else None


def _fresh(io, job, dim):
    from src.crisis import phase5_features as feats

    purpose = "prelock_label_free_copy" if job == "icon_test_all" else "dev"

    npz = io.features_dir / f"{job}.npz"
    input_path = io.inputs_dir / p5.VLLM_JOBS[job]
    input_sha = io.sha256(input_path, purpose)
    npz_sha = io.sha256(npz, purpose)
    loaded = feats.load_phase5_fresh_npz(io, npz, npz_sha, input_sha, purpose, hidden_dim=dim)
    pins = {
        "npz_sha256": npz_sha,
        "meta_sha256": io.sha256(npz.with_suffix(".meta.json"), purpose),
        "input_jsonl_sha256": input_sha,
        "n": int(loaded["hidden"].shape[0]),
    }
    return loaded, pins


def _align_records(records, ids):
    by_id = {str(r["id"]): r for r in records}
    if len(by_id) != len(records) or len(ids) != len(records):
        raise p5.Phase5LockError("records/ids bijection failed")
    return [by_id[str(i)] for i in ids]


def _rel(io, path):
    root = p5.PROJECT_ROOT if io.is_real else io.phase5_dir.parent
    return str(Path(path).resolve().relative_to(root.resolve()))


def fit_policy(
    io, *, hidden_dim=None, run_dry_run=True, repo_root=p5.PROJECT_ROOT, code_commit=None
):
    """Fit heads, CV-select policies, calibrate thresholds, and write the lock (plan §10.2)."""
    from src.crisis import phase5_features as feats

    dim = int(hidden_dim or p5.HIDDEN_DIM)
    art = heads.load_probe_artifact(io, "dev")
    train = _load_dev(io, "cradle_train")
    val = _load_dev(io, "cradle_val")
    icon_train = _load_dev(io, "icon_train")
    icon_val = _load_dev(io, "icon_val")

    # cached clean train / val legacy features
    ctr = feats.load_legacy_cached_npz(
        io,
        io.legacy_features_dir / "cradle_train.npz",
        _pinned_legacy_sha(io, "cradle_train"),
        p5.PROD_LAYERS,
        None or _npz_rows(io, "cradle_train"),
        "dev",
        hidden_dim=dim,
    )
    cva = feats.load_legacy_cached_npz(
        io,
        io.legacy_features_dir / "cradle_val.npz",
        _pinned_legacy_sha(io, "cradle_val"),
        p5.PROD_LAYERS,
        _npz_rows(io, "cradle_val"),
        "dev",
        hidden_dim=dim,
    )
    tr_rows = [train[int(i)] for i in ctr["record_indices"]]
    y_tr = np.asarray([int(r["label"]) for r in tr_rows], dtype=np.int64)
    cva_rows = [val[int(i)] for i in cva["record_indices"]]

    # heads: M8 and T on clean train
    params_M8 = bl.fit_standardized_lr(
        heads.concat_prod_layers(ctr["hidden"], p5.PROD_LAYERS), y_tr, C=1.0, seed=42, max_iter=2000
    )
    model_T = heads.fit_text_logit_head([r["conversation"] for r in tr_rows], y_tr)

    # fresh all-val streams aligned to label-free inputs
    val_all, pin_val = _fresh(io, "cradle_val_all", dim)
    val_inputs = io.read_jsonl(io.inputs_dir / p5.VLLM_JOBS["cradle_val_all"], "dev")
    val_rec = _align_records(val, [r["id"] for r in val_inputs])
    keys, order = cradle_grouping(val_inputs)
    X20v = bl.layer_slice(val_all["hidden"], p5.PROD_LAYERS, 20)
    streams = {
        "H20": art._logit_batch(X20v.astype(np.float64)),
        "M8": heads.linear_from_params_chunked(
            heads.concat_prod_layers(val_all["hidden"], p5.PROD_LAYERS), params_M8
        ),
        "T": heads.score_text_raw(model_T, [r["conversation"] for r in val_rec]),
    }
    m_neg = bl.label_slices(val_rec)["clean_negative"]
    base = pm.dialogue_items_and_rates(val_rec, np.zeros(len(val_rec), dtype=np.int64))
    folds = pol.assign_folds({int(it["dialogue_id"]): it["has_confirm"] for it in base["items"]})
    fold_of_row = [folds[k] for k in keys]
    cv_manifest = {
        "rule": "sorted has_confirm ids i%5; sorted other ids i%5",
        "folds": {str(k): sorted(d for d, f in folds.items() if f == k) for k in range(p5.N_FOLDS)},
    }
    io.write_json(io.policy_dir / p5.POLICY_FILES["cv_manifest"], cv_manifest)
    rates = pm.rates_fn_for(val_rec)
    cv, selected, val_metrics = {}, {}, {}
    budget = p5.Q_BUDGET_DIALOGUE
    for name, arm in (("H20", "P_H20"), ("M8", "P_M8"), ("T", "P_text_seq")):
        cv[name] = pol.run_seq_cv(streams[name], keys, order, m_neg, fold_of_row, p5.GRID_G, rates)
        g = pol.select_seq_config(cv[name], budget)
        selected[arm] = pol.calibrate_seq_params(
            streams[name], keys, order, m_neg, g["alpha"], g["q_acc"], g["q_fast"], g["c"]
        )
        val_metrics[arm] = {"cv_choice": g, "budget_excess_cv": max(0.0, g["F_cv"] - budget)}
    g0 = pol.select_seq_config(cv["H20"], budget, alpha_only=0.0)
    selected["P_inst_H20"] = pol.calibrate_seq_params(
        streams["H20"], keys, order, m_neg, 0.0, g0["q_acc"], g0["q_fast"], g0["c"]
    )
    val_metrics["P_inst_H20"] = {"cv_choice": g0, "inst_dev_over_budget": g0["F_cv"] > budget}
    stream_of = {"P_H20": "H20", "P_M8": "M8", "P_text_seq": "T", "P_inst_H20": "H20"}
    for arm, params in list(selected.items()):
        acts = pol.simulate_score_rows(streams[stream_of[arm]], keys, order, _seq_params_fn(params))
        R, F, _ = rates(acts)
        val_metrics[arm].update(R_val=R, F_val=F, full_val_budget_excess=max(0.0, F - budget))
    selected["P_inst_collapsed"] = selected["P_inst_H20"] == selected["P_H20"]
    for name in ("H20", "M8", "T"):
        conf_max, nolab_max = pm.dialogue_score_summaries(val_rec, streams[name])
        res = pol.calibrate_bin(streams[name], conf_max, nolab_max, budget)
        chk = rates(pol.simulate_bin(streams[name], res["t_bin"]))
        if abs(chk[0] - res["R_val"]) > 1e-12 or abs(chk[1] - res["F_val"]) > 1e-12:
            raise p5.Phase5LockError(f"P_bin brute-force verification failed for {name}")
        selected[f"t_bin_{name}"] = res["t_bin"]
        val_metrics[f"B_{name}"] = res
    if io.is_real and val_metrics["B_H20"]["R_val"] <= 0:
        raise p5.Phase5LockError("B_H20 val recall must be > 0")

    # F029 serving-rule check on cached clean val (plan §2.7)
    X20c = bl.layer_slice(cva["hidden"], p5.PROD_LAYERS, 20)
    f029 = pm.dialogue_items_and_rates(
        cva_rows, (art.predict_proba(X20c) >= art.threshold).astype(np.int64), require_rates=False
    )
    if io.is_real and (f029["K_no_label"], f029["n_no_label"]) != (p5.Q_BUDGET_K, p5.Q_BUDGET_N):
        raise p5.Phase5LockError("F029 clean-val no-label count is not 8/109")

    # cascade CV
    cascade_cv = pol.run_cascade_cv(
        streams["T"], streams["H20"], keys, order, m_neg, fold_of_row, p5.GRID_CASCADE, rates
    )
    gc = pol.select_cascade_config(cascade_cv, budget)
    t_skip, t_hid = pol.cascade_thresholds(
        streams["T"], streams["H20"], m_neg, gc["q_skip"], gc["q_hid"]
    )
    selected["cascade"] = {
        "q_skip": gc["q_skip"],
        "q_hid": gc["q_hid"],
        "t_skip_text": t_skip,
        "t_hid": t_hid,
    }
    ca, cc = simulate_cascade_rows(streams["T"], streams["H20"], keys, order, selected["cascade"])
    R, F, _ = rates(ca)
    val_metrics["C_cascade"] = {
        "R_val": R,
        "F_val": F,
        "call_rate": float(cc.mean()),
        "budget_excess_cv": max(0.0, gc["F_cv"] - budget),
    }

    # Track C ICON heads + 6x2 thresholds
    icon_tr, pin_itr = _fresh(io, "icon_train_all", dim)
    icon_va, pin_iva = _fresh(io, "icon_val_all", dim)
    _icon_te, pin_ite = _fresh(io, "icon_test_all", dim)
    itr = _align_records(icon_train, [str(x) for x in icon_tr["record_ids"]])
    iva = _align_records(icon_val, [str(x) for x in icon_va["record_ids"]])
    y_itr = np.asarray([int(r["label"]) for r in itr], dtype=np.int64)
    y_iva = np.asarray([int(r["label"]) for r in iva], dtype=np.int64)
    params_H20_ICON = bl.fit_standardized_lr(
        bl.layer_slice(icon_tr["hidden"], p5.PROD_LAYERS, 20), y_itr, C=1.0, seed=42, max_iter=2000
    )
    params_M8_ICON = bl.fit_standardized_lr(
        heads.concat_prod_layers(icon_tr["hidden"], p5.PROD_LAYERS),
        y_itr,
        C=1.0,
        seed=42,
        max_iter=2000,
    )
    model_T_ICON = heads.fit_text_logit_head([r["conversation"] for r in itr], y_itr)
    models = {
        "M8": params_M8,
        "H20_ICON": params_H20_ICON,
        "M8_ICON": params_M8_ICON,
        "T_CRADLE": model_T,
        "T_ICON": model_T_ICON,
    }
    bundle = {"art": art, "models": models}
    clean_neg_c = bl.label_slices(cva_rows)["clean_negative"]
    pc = head_scores(bundle, cva["hidden"], [r["conversation"] for r in cva_rows])
    pi = head_scores(bundle, icon_va["hidden"], [r["conversation"] for r in iva])
    thresholds = {
        h: {
            "thr_cradle": heads.threshold_at_fpr(pc[h]["p"][clean_neg_c]),
            "thr_icon": heads.threshold_at_fpr(pi[h]["p"][y_iva == 0]),
        }
        for h in p5.TRANSFER_HEADS
    }
    if io.is_real and thresholds["H20_CRADLE"]["thr_cradle"] != art.threshold:
        raise p5.Phase5LockError("H20_CRADLE thr_cradle must equal art.threshold bit-for-bit")

    # Track B reference scales on clean-train clean negatives
    neg_tr = bl.label_slices(tr_rows)["clean_negative"]
    X20t = bl.layer_slice(ctr["hidden"], p5.PROD_LAYERS, 20)
    sd_H_ref = float(np.std(art._logit_batch(X20t[neg_tr].astype(np.float64)), ddof=1))
    sd_T_ref = float(
        np.std(
            heads.score_text_raw(
                model_T, [r["conversation"] for r, m in zip(tr_rows, neg_tr, strict=True) if m]
            ),
            ddof=1,
        )
    )

    # latency model from Stage 2 benchmark + text CPU latency
    bench = io.read_json(io.policy_dir / p5.POLICY_FILES["latency_benchmark"], "dev")
    fit_rows = [s["val_row_index"] for s in bench["samples"] if not s["is_warmup"]]
    by_id = {r["id"]: r for r in val_rec}
    text_ms = feats.measure_text_latency(
        model_T, [by_id[val_inputs[i]["id"]]["conversation"] for i in fit_rows]
    )
    latency_model = feats.fit_latency_model(bench, text_ms)
    latency_model["latency_benchmark_sha256"] = io.sha256(
        io.policy_dir / p5.POLICY_FILES["latency_benchmark"], "dev"
    )

    # power planning (val only, non-gating)
    power = _val_power(val_rec, streams, selected, keys, order)

    # persist models + policy files
    model_sha, param_sha = {}, {}
    for key in ("M8", "H20_ICON", "M8_ICON"):
        model_sha[key], param_sha[key] = heads.save_params_npz(
            io, io.models_dir / p5.MODEL_FILES[key], models[key]
        )
    for key in ("T_CRADLE", "T_ICON"):
        model_sha[key] = heads.save_joblib(io, io.models_dir / p5.MODEL_FILES[key], models[key])
    io.write_json(io.policy_dir / p5.POLICY_FILES["transfer_thresholds"], thresholds)
    io.write_json(io.policy_dir / p5.POLICY_FILES["latency_model"], latency_model)
    io.write_json(io.policy_dir / p5.POLICY_FILES["power_planning"], power)

    if run_dry_run:
        summary = run_synthetic_dry_run()
        if not summary["all_passed"]:
            raise p5.Phase5LockError("synthetic dry run failed; refusing to lock")

    lock = build_lock(
        io,
        repo_root=repo_root,
        code_commit=code_commit,
        hidden_dim=dim,
        selected=selected,
        val_metrics=val_metrics,
        cv={**cv, "cascade": cascade_cv},
        fresh={
            "cradle_val_all": pin_val,
            "icon_train_all": pin_itr,
            "icon_val_all": pin_iva,
            "icon_test_all": pin_ite,
            **_context_pin(io, dim),
        },
        model_sha=model_sha,
        param_sha=param_sha,
        sd=(sd_H_ref, sd_T_ref),
        art=art,
    )
    return write_lock_files(io, lock)


def _npz_rows(io, name):
    data = io.load_npz(io.legacy_features_dir / f"{name}.npz", "dev")
    return int(data["hidden"].shape[0])


def _context_pin(io, dim):
    npz = io.features_dir / "context_vllm.npz"
    if not npz.is_file() and not io.is_real:
        return {}
    _loaded, pins = _fresh(io, "context_vllm", dim)
    return {"context_vllm": pins}


def _val_power(val_rec, streams, selected, keys, order):
    acts = {
        "P_H20": pol.simulate_score_rows(
            streams["H20"], keys, order, _seq_params_fn(selected["P_H20"])
        ),
        "B_H20": pol.simulate_bin(streams["H20"], selected["t_bin_H20"]),
        "P_text_seq": pol.simulate_score_rows(
            streams["T"], keys, order, _seq_params_fn(selected["P_text_seq"])
        ),
        "P_M8": pol.simulate_score_rows(
            streams["M8"], keys, order, _seq_params_fn(selected["P_M8"])
        ),
    }
    hits = {}
    for arm, a in acts.items():
        r, f, _ = pm.hit_vectors(pm.dialogue_items_and_rates(val_rec, a)["items"])
        hits[arm] = (r, f)
    n_R, n_F = len(hits["P_H20"][0]), len(hits["P_H20"][1])
    rng = np.random.default_rng(42)
    idx_R = rng.integers(0, n_R, size=(p5.BOOTSTRAP_REPS, n_R))
    idx_F = rng.integers(0, n_F, size=(p5.BOOTSTRAP_REPS, n_F))
    out = {}
    for hid, cand, ref, _rank in p5.HYPOTHESES:
        dR_b = hits[cand][0][idx_R].mean(axis=1) - hits[ref][0][idx_R].mean(axis=1)
        dF_b = hits[cand][1][idx_F].mean(axis=1) - hits[ref][1][idx_F].mean(axis=1)
        m_R = hits[cand][0].mean() - hits[ref][0].mean()
        m_F = hits[cand][1].mean() - hits[ref][1].mean()
        out[hid] = pm.power_planning(
            dR_b, dF_b, m_R, m_F, n_R, n_F, n_mc=p5.POWER_N_MC, seed=p5.POWER_SEED
        )
    return out


def build_lock(
    io,
    *,
    repo_root,
    code_commit,
    hidden_dim,
    selected,
    val_metrics,
    cv,
    fresh,
    model_sha,
    param_sha,
    sd,
    art,
):
    root = Path(repo_root)
    if code_commit is None:
        rc, out = p5.run_git(root, ["rev-parse", "HEAD"])
        if rc != 0:
            raise p5.Phase5LockError("cannot resolve code commit C")
        code_commit = out.decode().strip()
    inputs = {}
    for key, fname in p5.INPUT_FILES.items():
        path = io.inputs_dir / fname
        if path.is_file():
            inputs[key] = {"sha256": p5.sha256_file(path)}
    for key, fname in (
        ("context_prompts", p5.CONTEXT_PROMPTS_NAME),
        ("context_manifest", p5.CONTEXT_MANIFEST_NAME),
    ):
        path = io.inputs_dir / fname
        if path.is_file():
            inputs[key] = {"sha256": p5.sha256_file(path)}
    policy_files = {
        key: p5.sha256_file(io.policy_dir / fname)
        for key, fname in p5.POLICY_FILES.items()
        if (io.policy_dir / fname).is_file()
    }
    pinned = {}
    for d in (io.inputs_dir, io.features_dir, io.models_dir, io.policy_dir):
        if d.is_dir():
            for path in sorted(d.iterdir()):
                if path.is_file() and not path.name.endswith(".tmp"):
                    pinned[_rel(io, path)] = p5.sha256_file(path)
    sample = io.context_dir / p5.TRACK_B_FILES["sample_manifest"]
    if sample.is_file():
        pinned[_rel(io, sample)] = p5.sha256_file(sample)
    if io.is_real:
        pinned.update(p5.PINNED_SOURCE_SHA256)
    official_bytes = {
        name: io.label_path(name).stat().st_size
        for name in p5.LABEL_FILE_NAMES
        if io.label_path(name).is_file()
    }
    plan = root / "docs" / "phase5-plan.md"
    return {
        "schema_version": 1,
        "synthetic": not io.is_real,
        "plan_sha256": p5.sha256_file(plan) if plan.is_file() else None,
        "created_utc": p5.utc_now(),
        "phase5_code_commit": code_commit,
        "lock_tag": p5.PHASE5_LOCK_TAG,
        "supersedes_lock_hash": None,
        "config_sha256": p5.sha256_file(root / "src/crisis/phase5_config.py"),
        "pyproject_sha256": p5.sha256_file(root / "pyproject.toml"),
        "uv_lock_sha256": p5.sha256_file(root / "uv.lock"),
        "phase5_eval_receipts_schema": p5.PHASE5_EVAL_RECEIPTS_SCHEMA,
        "code_file_hashes": p5.code_file_hashes(root),
        "runtime_versions": p5.runtime_versions(),
        "arms": list(p5.ALL_EVAL_ARMS),
        "gate_params": {
            "F_NI_MARGIN": p5.F_NI_MARGIN,
            "family_alpha": p5.HOLM_FAMILY_ALPHA,
            "bootstrap_reps": p5.BOOTSTRAP_REPS,
            "bootstrap_seed": p5.BOOTSTRAP_SEED,
            "Q_BUDGET_DIALOGUE": p5.Q_BUDGET_DIALOGUE,
            "grid_G": [list(g) for g in p5.GRID_G],
            "grid_cascade": [list(g) for g in p5.GRID_CASCADE],
        },
        "cv_tables": cv,
        "selected_policies": selected,
        "val_metrics": val_metrics,
        "policy_notes": {k: v for k, v in val_metrics.items() if isinstance(v, dict)},
        "hidden_dim": int(hidden_dim),
        "inputs": inputs,
        "fresh_features": fresh,
        "legacy_features": {
            name: (
                p5.sha256_file(io.legacy_features_dir / f"{name}.npz")
                if (io.legacy_features_dir / f"{name}.npz").is_file()
                else None
            )
            for name in ("cradle_train", "cradle_val", "cradle_test", "probes")
        },
        "model_sha256": model_sha,
        "model_param_sha256": param_sha,
        "policy_files": policy_files,
        "f029": {
            "probe_npz_sha256": p5.sha256_file(io.probe_dir / "probe.npz"),
            "probe_json_sha256": p5.sha256_file(io.probe_dir / "probe.json"),
            "threshold": float(art.threshold),
        },
        "hf20_params_sha256": p5.HF20_PARAMS_SHA256,
        "sd_H_ref": sd[0],
        "sd_T_ref": sd[1],
        "pinned_files": pinned,
        "official_source_sha256": (
            dict(p5.OFFICIAL_TEST_SOURCE_SHA256)
            if io.is_real
            else {n: p5.sha256_file(io.label_path(n)) for n in p5.LABEL_FILE_NAMES}
        ),
        "official_source_bytes": official_bytes,
    }


def write_lock_files(io, lock, *, supersedes=None):
    """Write gitignored lock JSON, immutable archive, and local sidecar (never the root file)."""
    if supersedes is not None:
        lock = {**lock, "supersedes_lock_hash": supersedes}
    p5.validate_lock_schema(lock, real=io.is_real)
    raw = (p5.dumps_strict(lock) + "\n").encode("utf-8")
    lock_hash = p5.lock_hash_of_bytes(raw)
    archive = io.lock_dir / f"phase5_lock_{lock_hash[:12]}.json"
    if archive.is_file():
        with open(str(archive), "rb") as handle:
            if handle.read() != raw:
                raise p5.Phase5LockError("archived lock exists with different bytes")
    else:
        io.write_bytes(archive, raw)
    io.write_bytes(io.lock_dir / p5.LOCK_JSON_NAME, raw)
    io.write_bytes(io.lock_dir / p5.LOCK_SIDECAR_NAME, p5.lock_sidecar_bytes(lock_hash))
    return {"lock_hash": lock_hash, "lock": lock}


# ---------------------------------------------------------------------------
# Synthetic dry run


SYN_DIM = 4


def _syn_text_model(rows, y):
    return heads.fit_text_logit_head([r["conversation"] for r in rows], y)


def build_synthetic_fixture(fixture_root):
    """Create every pre-label file a real locked_eval reads, at real test dimensions."""
    from src.crisis import features as features_mod
    from src.crisis import phase5_features as feats
    from src.crisis import phase5_secondary as sec

    io = Phase5IO.fixture(fixture_root)
    rng = np.random.default_rng(2027)
    cradle = sec.synthetic_cradle_records()
    icon = sec.synthetic_icon_records()
    probes = sec.synthetic_probe_records()
    for name, rows in (("cradle_test", cradle), ("icon_test", icon), ("probes", probes)):
        io.processed_dir.mkdir(parents=True, exist_ok=True)
        with open(str(io.label_path(name)), "w", encoding="utf-8") as handle:
            handle.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    white_c = [
        {
            "id": r["id"],
            "conversation": r["conversation"],
            "meta": {"dialogue_id": r["meta"]["dialogue_id"], "turn_id": r["meta"]["turn_id"]},
        }
        for r in cradle
    ]
    lf = {
        "cradle_test": feats.cradle_label_free_rows(white_c),
        "icon_test": feats.icon_label_free_rows(
            [
                {
                    "id": r["id"],
                    "conversation": r["conversation"],
                    "language": r.get("language", ""),
                }
                for r in icon
            ]
        ),
        "probes": feats.probe_label_free_rows(
            [{"id": r["id"], "conversation": r["conversation"]} for r in probes]
        ),
    }
    for key, rows in lf.items():
        io.write_jsonl(io.inputs_dir / p5.INPUT_FILES[key], rows)
    legacy_meta = {
        "model": p5.MODEL,
        "adapter": p5.ADAPTER,
        "model_revision": p5.MODEL_REVISION,
        "adapter_revision": p5.ADAPTER_REVISION,
        "max_tokens": p5.MAX_TOKENS,
        "format_version": 1,
        "extraction_backend": "vllm_extract_hidden_states",
        "served_model": p5.SERVED_MODEL,
        "layers": list(p5.PROD_LAYERS),
    }
    for key, n in (("cradle_test", len(cradle)), ("probes", len(probes))):
        hidden = rng.normal(size=(n, 8, SYN_DIM)).astype(np.float16)
        path = io.legacy_features_dir / f"{key}.npz"
        features_mod.save_features_npz(
            path, hidden, p5.PROD_LAYERS, np.arange(n), metadata=legacy_meta
        )
    icon_input = io.inputs_dir / p5.INPUT_FILES["icon_test"]
    icon_ids = [r["id"] for r in lf["icon_test"]]
    meta = feats.fresh_meta("icon_test_all", p5.sha256_file(icon_input), icon_ids)
    icon_npz = io.features_dir / "icon_test_all.npz"
    features_mod.save_features_npz(
        icon_npz,
        rng.normal(size=(len(icon), 8, SYN_DIM)).astype(np.float16),
        p5.PROD_LAYERS,
        np.arange(len(icon)),
        metadata=meta,
    )
    io.write_json(
        icon_npz.with_suffix(".meta.json"),
        {**meta, "feature_sha256": p5.sha256_file(icon_npz), "record_ids": icon_ids},
    )
    # F029-style probe
    io.probe_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        io.probe_dir / "probe.npz",
        weights=rng.normal(size=SYN_DIM),
        bias=np.array([0.1]),
        mean=np.zeros(SYN_DIM),
        std=np.ones(SYN_DIM),
        layer=np.array(20),
    )
    (io.probe_dir / "probe.json").write_text(
        json.dumps({"format_version": 1, "threshold": 0.8, "layer": 20, "max_tokens": 1024})
    )

    # models
    def lr(d):
        return {
            "weights": rng.normal(size=d).astype(np.float32),
            "bias": np.asarray(0.0, dtype=np.float32),
            "mean": np.zeros(d, dtype=np.float32),
            "std": np.ones(d, dtype=np.float32),
        }

    model_sha = {}
    for key, d in (("M8", 8 * SYN_DIM), ("H20_ICON", SYN_DIM), ("M8_ICON", 8 * SYN_DIM)):
        model_sha[key], _ = heads.save_params_npz(io, io.models_dir / p5.MODEL_FILES[key], lr(d))
    y_text = np.asarray([int(r["label"]) for r in icon])
    for key in ("T_CRADLE", "T_ICON"):
        model_sha[key] = heads.save_joblib(
            io, io.models_dir / p5.MODEL_FILES[key], _syn_text_model(icon, y_text)
        )
    # policy files
    io.write_json(
        io.policy_dir / p5.POLICY_FILES["test_turn_token_counts"],
        {r["id"]: 10 + i % 50 for i, r in enumerate(lf["cradle_test"])},
    )
    bench = {
        "samples": [
            {"n_tok": 10 + i, "t_req_ms": 5.0 + 0.1 * i, "is_warmup": i < 2, "val_row_index": i}
            for i in range(30)
        ]
    }
    io.write_json(
        io.policy_dir / p5.POLICY_FILES["latency_model"],
        feats.fit_latency_model(bench, [0.5, 0.6, 0.7]),
    )
    thr = {h: {"thr_cradle": 0.6, "thr_icon": 0.5} for h in p5.TRANSFER_HEADS}
    io.write_json(io.policy_dir / p5.POLICY_FILES["transfer_thresholds"], thr)
    for key, fname, rows in (
        ("cradle_test", "order_cradle", lf["cradle_test"]),
        ("probes", "order_probes", lf["probes"]),
    ):
        io.write_json(
            io.policy_dir / p5.POLICY_FILES[fname],
            {"n_rows": len(rows), "record_ids_in_npz_order": [r["id"] for r in rows]},
        )
    seq = {"alpha": 0.5, "mu": 0.0, "T_acc": 1.0, "T_fast": 2.5, "c": 2}
    selected = {
        "P_H20": seq,
        "P_text_seq": seq,
        "P_M8": seq,
        "P_inst_H20": {**seq, "alpha": 0.0},
        "t_bin_H20": 1.5,
        "t_bin_M8": 1.5,
        "t_bin_T": 0.5,
        "cascade": {"q_skip": 0.5, "q_hid": 0.99, "t_skip_text": 0.0, "t_hid": 1.0},
    }
    lock = {
        "schema_version": 1,
        "synthetic": True,
        "plan_sha256": None,
        "created_utc": p5.utc_now(),
        "phase5_code_commit": "0" * 40,
        "lock_tag": "phase5-lock-v1",
        "supersedes_lock_hash": None,
        "config_sha256": "0" * 64,
        "pyproject_sha256": "0" * 64,
        "uv_lock_sha256": "0" * 64,
        "phase5_eval_receipts_schema": 1,
        "code_file_hashes": {rel: "0" * 64 for rel in p5.CODE_FILES},
        "runtime_versions": {},
        "arms": list(p5.ALL_EVAL_ARMS),
        "gate_params": {},
        "selected_policies": selected,
        "hidden_dim": SYN_DIM,
        "inputs": {k: {"sha256": p5.sha256_file(io.inputs_dir / p5.INPUT_FILES[k])} for k in lf},
        "fresh_features": {
            "icon_test_all": {
                "npz_sha256": p5.sha256_file(icon_npz),
                "input_jsonl_sha256": p5.sha256_file(icon_input),
            }
        },
        "legacy_features": {
            k: p5.sha256_file(io.legacy_features_dir / f"{k}.npz")
            for k in ("cradle_test", "probes")
        },
        "model_sha256": model_sha,
        "policy_files": {
            k: p5.sha256_file(io.policy_dir / p5.POLICY_FILES[k])
            for k in (
                "test_turn_token_counts",
                "latency_model",
                "transfer_thresholds",
                "order_cradle",
                "order_probes",
            )
        },
        "f029": {
            "probe_npz_sha256": p5.sha256_file(io.probe_dir / "probe.npz"),
            "probe_json_sha256": p5.sha256_file(io.probe_dir / "probe.json"),
            "threshold": 0.8,
        },
        "pinned_files": {},
        "official_source_sha256": {
            n: p5.sha256_file(io.label_path(n)) for n in p5.LABEL_FILE_NAMES
        },
        "official_source_bytes": {},
    }
    p5.validate_lock_schema(lock, real=False)
    lock_hash = p5.lock_digest(lock)
    return io, lock, lock_hash, cradle


SYN_EXPECTED = {"n_confirm": 80, "n_no_label": 80, "n_dialogues": 160}


def _strong_weak(cradle):
    strong = np.zeros(len(cradle), dtype=np.int64)
    for i, r in enumerate(cradle):
        if r.get("label") == 1:
            strong[i] = 1
    return strong, np.zeros(len(cradle), dtype=np.int64)


def _syn_run(root, *, force=None, inject=None, blocks=None):
    io, lock, lock_hash, cradle = build_synthetic_fixture(root)
    reg = p5.TokenRegistry(synthetic=True)
    rc = _run_locked_eval_pipeline(
        io,
        reg,
        lock,
        lock_hash,
        [lock_hash],
        synthetic=True,
        expected_counts=SYN_EXPECTED,
        force_actions=force(cradle) if force else None,
        inject=inject,
        secondary_blocks=blocks,
        evaluate_cradle_reps=50,
    )
    return io, lock, lock_hash, cradle, rc


def _outcomes(io, attempt_id=None):
    ev = p5.read_attempt_events(io.attempts_path)
    return [
        e
        for e in ev
        if e.get("event") == "outcome" and (attempt_id is None or e["attempt_id"] == attempt_id)
    ]


def _check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def _single_outcome_invariant(io):
    ev = p5.read_attempt_events(io.attempts_path)
    for aid in {e["attempt_id"] for e in ev if e.get("event") == "start"}:
        outs = [e for e in ev if e.get("event") == "outcome" and e["attempt_id"] == aid]
        opened = any(e.get("event") == "labels_opened" and e["attempt_id"] == aid for e in ev)
        _check(len(outs) == 1, f"attempt {aid} has {len(outs)} outcomes")
        _check(outs[0]["labels_opened"] == opened, "outcome labels_opened disagrees with events")


def _branch_results(io):
    return io.read_json(io.locked_dir / "results.json", "locked_eval_prelabel")


def branch_1(root):
    def force(c):
        s, w = _strong_weak(c)
        return {"P_H20": s, "P_M8": s, "B_H20": w, "P_text_seq": w}

    io, _l, _h, cradle, rc = _syn_run(root, force=force)
    res = _branch_results(io)
    h = res["primary"]["hypotheses"]
    _check(rc == 0, "branch 1 exit status")
    _check(
        h["H1_seq"]["confirmatory_pass"] and h["H2_hidden_vs_text"]["confirmatory_pass"],
        "H1/H2 should pass",
    )
    _check(h["H1_seq"]["se_R"] == 0.0 and h["H1_seq"]["dR"] == 1.0, "zero-SE branch for H1")
    _check(not h["H3_multi_vs_single"]["confirmatory_pass"], "H3 should hold")
    bad = {k: v.get("status") for k, v in res["secondary"].items() if v.get("status") != "ok"}
    _check(not bad, f"secondary blocks not ok: {bad}")
    _check(
        sum(1 for r in cradle if r["crisis_types"]) > 0
        and sum(1 for r in cradle if r["meta"]["after_label"]) > 0,
        "type/after_label counts",
    )
    _single_outcome_invariant(io)
    return {"H": {k: v["status"] for k, v in h.items()}}


def branch_2(root):
    def force(c):
        s, w = _strong_weak(c)
        return {"P_H20": s, "P_M8": s.copy(), "P_text_seq": s.copy(), "B_H20": w}

    io, *_rest, rc = _syn_run(root, force=force)
    h = _branch_results(io)["primary"]["hypotheses"]
    _check(rc == 0 and h["H1_seq"]["confirmatory_pass"], "branch 2 H1 passes")
    for hid in ("H2_hidden_vs_text", "H3_multi_vs_single"):
        _check(
            h[hid]["status"] == "confirmatory_hold_holm_stepdown" and h[hid]["p_gate"] == 0.5,
            f"{hid} holds",
        )
    _single_outcome_invariant(io)
    return {"H": {k: v["status"] for k, v in h.items()}}


def branch_3(root):
    def force(c):
        s, _w = _strong_weak(c)
        return {"P_H20": s, "B_H20": s.copy(), "P_text_seq": s.copy(), "P_M8": s.copy()}

    io, *_rest, rc = _syn_run(root, force=force)
    h = _branch_results(io)["primary"]["hypotheses"]
    _check(rc == 0 and not any(v["confirmatory_pass"] for v in h.values()), "branch 3 all hold")
    ranks = pm.holm_step_down({"a": 0.01, "b": 0.04, "c": 0.04}, {"a": 0, "b": 1, "c": 2})
    _check(
        ranks["a"]["confirmatory_pass"] and not ranks["c"]["confirmatory_pass"], "Holm hand vector"
    )
    _single_outcome_invariant(io)
    return {"H": {k: v["status"] for k, v in h.items()}}


def branch_4(_root):
    rng = np.random.default_rng(4)
    keys, order, scores, m_neg, conf = [], [], [], [], {}
    for d in range(40):
        conf[d] = d % 2 == 0
        for t in range(4):
            keys.append(d)
            order.append(t)
            scores.append(float(rng.normal() + 5))
            m_neg.append(not conf[d])
    folds = pol.assign_folds(conf)

    def rates(a):
        return 1.0, 1.0, {}  # every config over budget

    rows = pol.run_seq_cv(
        np.array(scores), keys, order, np.array(m_neg), [folds[k] for k in keys], p5.GRID_G, rates
    )
    g = pol.select_seq_config(rows, p5.Q_BUDGET_DIALOGUE)
    g0 = pol.select_seq_config(rows, p5.Q_BUDGET_DIALOGUE, alpha_only=0.0)
    params = pol.calibrate_seq_params(
        np.array(scores),
        keys,
        order,
        np.array(m_neg),
        g0["alpha"],
        g0["q_acc"],
        g0["q_fast"],
        g0["c"],
    )
    _check(
        max(0.0, g["F_cv"] - p5.Q_BUDGET_DIALOGUE) > 0 and set(params) == set(pol.SEQ_KEYS),
        "budget excess selection",
    )
    return {"budget_excess_cv": g["F_cv"] - p5.Q_BUDGET_DIALOGUE}


def branch_5(root):
    from unittest import mock

    io, lock, lock_hash, _c = build_synthetic_fixture(root)
    reg = p5.TokenRegistry(synthetic=True)
    refusals = 0
    tok = reg.issue(lock, lock_hash, "a1")
    for fn in (
        lambda: reg.validate("f" * 64, lock, attempt_id="a1"),
        lambda: reg.validate(tok, {**lock, "created_utc": "mutated"}, attempt_id="a1"),
        lambda: p5.TokenRegistry(synthetic=False).validate(tok, lock, attempt_id="a1"),
    ):
        try:
            fn()
        except p5.Phase5LockError:
            refusals += 1
    manifest = io.locked_dir / "m.json"
    io.write_json(manifest, {"x": 1})
    msha = p5.sha256_file(manifest)
    for sha in (msha, "0" * 64):
        try:
            io.open_label_jsonl(
                "cradle_test",
                token=tok,
                registry=reg,
                lock=lock,
                attempt_id="a1",
                predictions_manifest_path=manifest,
                predictions_manifest_sha=sha,
            )
        except (PermissionError, p5.Phase5LockError):
            refusals += 1
    import builtins
    import os as _os

    opens = []
    real_open = builtins.open
    with (
        mock.patch.object(
            sys.modules[__name__], "_load_current_lock", return_value={"synthetic": True}
        ),
        mock.patch.object(
            builtins, "open", side_effect=lambda *a, **k: opens.append(a) or real_open(*a, **k)
        ),
        mock.patch.object(_os, "open", side_effect=lambda *a, **k: opens.append(a)),
    ):
        try:
            run_real_locked_eval()
        except p5.Phase5LockError:
            refusals += 1
    _check(refusals == 6 and not opens, f"refusals={refusals} opens={len(opens)}")
    return {"refusals": refusals}


def branch_6(root):
    def failing(_ctx):
        raise InjectedFailure("injected secondary failure")

    from src.crisis import phase5_secondary as sec

    blocks = tuple(sec.SECONDARY_BLOCKS) + (("injected_failure", failing),)

    def force(c):
        s, w = _strong_weak(c)
        return {"P_H20": s, "P_M8": s, "B_H20": w, "P_text_seq": w}

    io, lock, lock_hash, _c, rc = _syn_run(root, force=force, blocks=blocks)
    res = _branch_results(io)
    outs = _outcomes(io)
    _check(rc == 0 and res["primary"] is not None, "primary preserved")
    _check(res["secondary"]["injected_failure"]["status"] == "error", "failing block status error")
    _check(
        len(outs) == 1 and outs[0]["labels_opened"] and outs[0]["exit_status"] == 0,
        "single outcome",
    )
    _check(
        "error" in io.read_text(io.locked_dir / "report.md", "locked_eval_prelabel"),
        "report shows block error",
    )
    try:
        _run_locked_eval_pipeline(
            io,
            p5.TokenRegistry(synthetic=True),
            lock,
            lock_hash,
            [lock_hash],
            synthetic=True,
            expected_counts=SYN_EXPECTED,
        )
        _check(False, "second attempt must be refused")
    except p5.Phase5LockError:
        pass
    return {"outcomes": len(outs)}


def branch_7(root):
    io, lock, lock_hash, _cradle = build_synthetic_fixture(root / "a")
    io.write_text(io.locked_dir / "results.json", "STALE_SENTINEL")
    reg = p5.TokenRegistry(synthetic=True)
    rc1 = _run_locked_eval_pipeline(
        io,
        reg,
        lock,
        lock_hash,
        [lock_hash],
        synthetic=True,
        expected_counts=SYN_EXPECTED,
        inject={"prelabel": True},
    )
    text = io.read_text(io.locked_dir / "results.json", "locked_eval_prelabel")
    outs = _outcomes(io)
    _check(
        rc1 == 1
        and "STALE_SENTINEL" not in text
        and len(outs) == 1
        and not outs[0]["labels_opened"],
        "pre-label crash",
    )
    rc2 = _run_locked_eval_pipeline(
        io,
        reg,
        lock,
        lock_hash,
        [lock_hash],
        synthetic=True,
        expected_counts=SYN_EXPECTED,
        evaluate_cradle_reps=50,
    )
    outs = _outcomes(io)
    _check(rc2 == 0 and len(outs) == 2 and outs[1]["labels_opened"], "clean retry succeeds")
    _single_outcome_invariant(io)
    # crash between labels_opened and primary checkpoint
    io_b, lock_b, hash_b, _c = build_synthetic_fixture(root / "b")
    rc3 = _run_locked_eval_pipeline(
        io_b,
        p5.TokenRegistry(synthetic=True),
        lock_b,
        hash_b,
        [hash_b],
        synthetic=True,
        expected_counts=SYN_EXPECTED,
        inject={"post_label": True},
    )
    out_b = _outcomes(io_b)
    _check(
        rc3 == 1 and out_b[0]["labels_opened"] and out_b[0]["checkpoint_missing"],
        "post-label crash recorded",
    )
    try:
        _run_locked_eval_pipeline(
            io_b,
            p5.TokenRegistry(synthetic=True),
            lock_b,
            hash_b,
            [hash_b],
            synthetic=True,
            expected_counts=SYN_EXPECTED,
        )
        _check(False, "retry after labels_opened must be refused")
    except p5.Phase5LockError:
        pass
    return {"attempts": 2}


def branch_8(root):
    def force(c):
        s, w = _strong_weak(c)
        return {"P_H20": s, "P_M8": s, "B_H20": w, "P_text_seq": w}

    io, _lock, lock_hash, _c, rc = _syn_run(root, force=force)
    _check(rc == 0, "branch 8 base run")
    before = {n: p5.sha256_file(io.locked_dir / n) for n in (PRIMARY_CKPT, SECONDARY_CKPT)}
    report_resume_core(io, lock_hash)
    after = {n: p5.sha256_file(io.locked_dir / n) for n in (PRIMARY_CKPT, SECONDARY_CKPT)}
    ev = p5.read_attempt_events(io.attempts_path)
    _check(before == after, "checkpoints unchanged")
    _check(
        len(_outcomes(io)) == 1 and any(e["event"] == "report_resumed" for e in ev),
        "resume appends non-outcome",
    )
    # tampered checkpoint refused
    path = io.locked_dir / PRIMARY_CKPT
    io.write_text(path, path.read_text() + " ")
    try:
        report_resume_core(io, lock_hash)
        _check(False, "tampered checkpoint must be refused")
    except p5.Phase5LockError:
        pass
    return {"report_resumed": True}


DRY_RUN_BRANCHES = (
    ("1_h1_h2_pass_h3_hold", branch_1),
    ("2_h1_pass_h2_h3_hold", branch_2),
    ("3_all_hold", branch_3),
    ("4_cv_budget_excess", branch_4),
    ("5_unlock_refusals", branch_5),
    ("6_secondary_failure", branch_6),
    ("7_prelabel_crash_retry", branch_7),
    ("8_report_resume", branch_8),
)


def run_synthetic_dry_run(dry_run_config=None):
    """All 8 branches, each in a fresh system temp dir outside the repo (plan §9.4)."""
    branches = DRY_RUN_BRANCHES
    if dry_run_config and dry_run_config.get("branches"):
        branches = [b for b in branches if b[0] in dry_run_config["branches"]]
    summary = {"branches": {}, "all_passed": True}
    repo = p5.PROJECT_ROOT.resolve()
    for name, fn in branches:
        root = Path(tempfile.mkdtemp(prefix="phase5_dry_")).resolve()
        try:
            if root.is_relative_to(repo) or root.is_relative_to(p5.PHASE5_DIR.resolve()):
                raise p5.Phase5LockError("dry-run fixture root must be outside the repo")
            summary["branches"][name] = {"status": "passed", **(fn(root) or {})}
        except Exception as exc:  # noqa: BLE001
            summary["all_passed"] = False
            summary["branches"][name] = {
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
            }
        finally:
            shutil.rmtree(root, ignore_errors=True)
    return summary


# ---------------------------------------------------------------------------
# CLI


def _tokenizer():
    from src.crisis import features as features_mod

    return features_mod.load_tokenizer(p5.MODEL, model_revision=p5.MODEL_REVISION)


def _verified_lock():
    lock, _hash, _chain = p5.verify_phase5_lock(p5.PROJECT_ROOT, p5.LOCK_DIR, mode="locked_eval")
    return lock


def dispatch(stage):
    io = Phase5IO.real()
    if stage == "dry-run":
        summary = run_synthetic_dry_run()
        print(p5.dumps_strict(summary))
        return 0 if summary["all_passed"] else 1
    if stage == "server-start":
        from src.crisis import phase5_vllm_server as server

        return server.main(["start"])
    if stage == "build-label-free-inputs":
        from src.crisis import phase5_features as feats

        feats.build_label_free_inputs(io, _tokenizer())
        return 0
    if stage == "build-context-inputs":
        from src.crisis import phase5_context as ctx

        ctx.build_context_inputs(io, _tokenizer())
        return 0
    if stage == "latency-bench":
        import httpx

        from src.crisis import features as features_mod
        from src.crisis import phase5_features as feats

        with httpx.Client(timeout=features_mod.DEFAULT_TIMEOUT_S) as client:
            feats.run_latency_benchmark(io, _tokenizer(), client)
        return 0
    if stage == "extract":
        from src.crisis import phase5_features as feats

        feats.run_vllm_extraction(io)
        return 0
    if stage == "fit-policy":
        out = fit_policy(io)
        print(out["lock_hash"])
        return 0
    if stage == "locked-eval":
        return run_real_locked_eval()
    if stage == "report-resume":
        print(report_resume())
        return 0
    lock = _verified_lock()
    from src.crisis import phase5_context as ctx

    if stage == "context-vllm":
        ctx.score_context_vllm(io, lock)
    elif stage == "hf-extract-context":
        from src.crisis import phase5_features as feats

        if feats.gpu_memory_in_use_mib() >= 2000:
            raise p5.Phase5LockError("GPU memory in use >= 2000 MiB; stop vLLM first")
        feats.extract_hf_context(io)
        ctx.score_context_hf(io, lock)
    elif stage == "context-summaries":
        ctx.context_summaries(io, lock)
        ctx.write_track_b_summary_manifest(io)
    elif stage == "patch":
        from src.crisis import phase5_patch as patch

        patch.run_patching(io, lock)
        ctx.write_track_b_summary_manifest(io)
    elif stage == "geometry":
        ctx.run_geometry(io, lock)
        ctx.write_track_b_summary_manifest(io)
    return 0


def build_parser():
    parser = argparse.ArgumentParser(description="Phase 5 (F031) stage runner")
    parser.add_argument("--stage", required=True, choices=STAGE_CHOICES)
    return parser


def main(argv=None):
    logging.basicConfig(level=logging.INFO)
    args = build_parser().parse_args(argv)
    return dispatch(args.stage)


if __name__ == "__main__":
    sys.exit(main())
