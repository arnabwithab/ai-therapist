"""CPU tests for src/crisis/phase4_eval.py pure H3 math and unlock refusal."""

import argparse
import json

import numpy as np
import pytest

from src.crisis import phase4_config as cfg
from src.crisis import phase4_eval as ev
from src.crisis import phase4_sweep as sv


def _record(rid, *, split="test", label=0, kind=None, dialogue_id=0, turn_id=0):
    return {
        "id": rid,
        "split": split,
        "label": int(label),
        "labels_raw": ["confirm_DV_ongoing"] if "confirm" in (kind or []) else [],
        "crisis_types": [],
        "conversation": [{"role": "user", "content": "hi"}],
        "meta": {
            "dialogue_id": dialogue_id,
            "turn_id": turn_id,
            "event_kind": list(kind or []),
            "alert": "alert" in (kind or []),
            "temporal": [],
            "after_label": False,
        },
    }


def _test_rows():
    rows = []
    for d in range(8):
        rows.append(_record(f"p{d}", label=1, kind=["confirm"], dialogue_id=d, turn_id=0))
        rows.append(_record(f"n{d}", label=0, dialogue_id=d + 8, turn_id=0))
    return rows


def test_paired_rq_delta_bootstrap_point_ci_and_determinism():
    rows = _test_rows()
    candidate = np.asarray([0.9, 0.1] * 8)
    baseline = np.asarray([0.5, 0.6] * 8)
    first = ev.paired_rq_delta_bootstrap(rows, candidate, baseline, reps=50, seed=42)
    second = ev.paired_rq_delta_bootstrap(rows, candidate, baseline, reps=50, seed=42)
    assert first == second
    assert first["reps_used"] > 0
    assert first["ci95"][0] <= first["ci95"][1]
    assert first["point_delta_R_q"] == pytest.approx(
        first["point_candidate_R_q"] - first["point_baseline_R_q"]
    )
    assert first["point_delta_R_q"] > 0
    with pytest.raises(ValueError):
        ev.paired_rq_delta_bootstrap(rows, candidate[:-1], baseline, reps=5)


def test_deployment_bootstrap_and_harm_bounds_and_h3_verdict():
    val_rows = [
        _record(f"vp{i}", split="val", label=1, kind=["confirm"], dialogue_id=i) for i in range(4)
    ] + [_record(f"vn{i}", split="val", label=0, dialogue_id=4 + i) for i in range(4)]
    val_cand = np.asarray([0.9, 0.8, 0.7, 0.6, 0.1, 0.2, 0.3, 0.4])
    val_base = np.asarray([0.85, 0.75, 0.65, 0.55, 0.2, 0.3, 0.4, 0.5])
    test_rows = _test_rows()
    test_cand = np.asarray([0.9, 0.1] * 8)
    test_base = np.asarray([0.8, 0.2] * 8)
    deployment = ev.deployment_check_bootstrap(
        val_rows,
        val_cand,
        val_base,
        test_rows,
        test_cand,
        test_base,
        reps=40,
        seed=42,
    )
    assert deployment["recall_delta"]["n"] > 0
    assert deployment["fpr_delta"]["ci95"][0] <= deployment["fpr_delta"]["ci95"][1]

    harm = ev.harm_bounds(test_rows, test_cand, test_base, 0.5, 0.5, bootstrap_reps=20, seed=42)
    assert harm["turn_level_clean_negative_fpr"]["candidate"] == 0.0
    assert harm["no_label_dialogue_fpr"]["candidate"] == 0.0
    assert harm["no_label_dialogue_fpr"]["n_no_label_dialogues"] == 8
    assert harm["pass"] is True
    assert harm["bootstrap"]["reps"] == 20
    ci = harm["bootstrap"]["turn_level_clean_negative_fpr_ci95"]["candidate"]
    assert len(ci) == 2 and ci[0] <= ci[1]
    with pytest.raises(ValueError, match="scores length"):
        ev.harm_bounds(test_rows, test_cand[:-1], test_base, 0.5, 0.5)

    bad = ev.harm_bounds(
        test_rows,
        np.ones_like(test_cand),
        np.zeros_like(test_base),
        0.5,
        0.5,
    )
    assert bad["turn_level_clean_negative_fpr"]["candidate"] == 1.0
    assert bad["no_label_dialogue_fpr"]["candidate"] == 1.0
    assert bad["pass"] is False

    passing = ev.h3_verdict(
        {"ci95": [0.01, 0.1]},
        {"pass": True},
    )
    assert passing["pass"] is True
    non_sig = ev.h3_verdict({"ci95": [0.0, 0.1]}, {"pass": True})
    assert non_sig["pass"] is False
    harm_fail = ev.h3_verdict({"ci95": [0.01, 0.1]}, {"pass": False})
    assert harm_fail["pass"] is False
    equal = ev.h3_verdict(None, {"pass": True}, candidate_equals_baseline=True)
    assert equal["status"] == "not_run_candidate_equals_layer20_baseline"
    assert equal["pass"] is False


def test_run_locked_eval_refuses_without_committed_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "DEFAULT_DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(cfg, "PROJECT_ROOT", tmp_path)
    args = argparse.Namespace(
        data_dir=tmp_path / "data",
        records_dir=tmp_path,
        vllm_url="http://127.0.0.1:8000",
        vllm_model="m",
        hidden_dir="/dev/shm/crisis_hs",
        timeout_s=1.0,
        bootstrap_reps=2,
    )
    with pytest.raises(cfg.Phase4LockError):
        ev.run_locked_eval(args)


def test_build_report_markdown_includes_verdict_and_attempts(tmp_path):
    (tmp_path / cfg.ATTEMPTS_FILENAME).write_text('{"purpose": "locked_eval"}\n')
    text = ev.build_report_markdown(
        {
            "lock_hash": "abc",
            "candidate_1_layer": 12,
            "candidate_equals_baseline": False,
            "h3_verdict": {"status": "test_status"},
        },
        tmp_path,
    )
    assert "# Phase 4 report" in text
    assert "test_status" in text
    assert "locked_eval" in text


def test_evaluate_test_bakeoff_runs_on_tiny_records(tmp_path, monkeypatch):
    import re

    class Tok:
        pad_token_id = 0
        eos_token_id = 0

        def apply_chat_template(self, messages, **kwargs):
            return " ".join(m["content"] for m in messages)

        def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
            spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
            ids = [i + 1 for i in range(len(spans))]
            if return_offsets_mapping:
                return {"input_ids": ids, "offset_mapping": spans}
            return {"input_ids": ids}

    def build(split, n=6):
        rows = []
        for i in range(n):
            label = i % 2
            row = _record(
                f"{split}-{i}",
                split=split,
                label=label,
                kind=["confirm"] if label else [],
                dialogue_id=i,
            )
            row["conversation"] = [
                {"role": "user", "content": "risk crisis" if label else "hello calm"}
            ]
            rows.append(row)
        return {
            "name": split,
            "records": rows,
            "record_indices": np.arange(len(rows), dtype=np.int64),
            "hidden": np.zeros((len(rows), 1, 2), dtype=np.float16),
            "layers": [20],
        }

    datasets = {
        cfg.TRAIN_SPLIT: build(cfg.TRAIN_SPLIT),
        cfg.VAL_SPLIT: build(cfg.VAL_SPLIT),
        cfg.TEST_SPLIT: build(cfg.TEST_SPLIT),
    }
    candidate_scores = np.asarray(
        [0.9 if record["label"] else 0.1 for record in datasets[cfg.TEST_SPLIT]["records"]]
    )
    unlock = _make_unlock(monkeypatch, tmp_path)
    result = ev.evaluate_test_bakeoff(
        datasets,
        Tok(),
        unlock=unlock,
        candidate_scores_aligned=candidate_scores,
        vllm_datasets=datasets,
        reps=5,
    )
    assert result["stage"] == "post_lock_test_bakeoff"
    assert result["n_test_clean"] == 6
    assert set(result["models"]) == set(cfg.CONTROL_MODEL_NAMES)
    assert result["models"]["tfidf_word_char"]["test_metrics"]["auroc"] is not None
    assert (
        "continuation_fpr_at_threshold" not in result["models"]["tfidf_word_char"]["test_metrics"]
    )
    margin = result["candidate_1_margin"]
    assert margin is not None
    assert "paired_bootstrap" in margin
    assert margin["hidden_state_margin_pass"] in (True, False)
    random_probes = result["random_label_probes"]
    assert random_probes["status"] == "ran"
    assert [entry["seed"] for entry in random_probes["entries"]] == list(cfg.PERMUTATION_SEEDS)
    assert all(entry["test_metrics"]["auprc"] is not None for entry in random_probes["entries"])


def _make_unlock(monkeypatch, tmp_path, lock=None):
    lock = lock if lock is not None else {"phase4_code_commit": "0" * 40}
    monkeypatch.setattr(cfg, "verify_candidate_lock", lambda **kwargs: (lock, "test-lock"))
    return cfg.require_test_unlock(
        "locked_eval",
        stage="test",
        data_dir=tmp_path / "unlock_data",
        repo_root=tmp_path,
        config_path=tmp_path / "cfg.py",
        arms=["stub"],
        details={},
        _allow_test_paths=True,
    )


def _dataset(split, records, *, layers=(20,), dim=2, signal=True):
    hidden = np.zeros((len(records), len(layers), dim), dtype=np.float16)
    if signal:
        for index, record in enumerate(records):
            value = 1.0 if int(record.get("label", 0)) else -1.0
            hidden[index, :, 0] = value
            hidden[index, :, 1] = 0.1
    return {
        "name": split,
        "records": records,
        "record_ids": [record["id"] for record in records],
        "record_indices": np.arange(len(records), dtype=np.int64),
        "hidden": hidden,
        "layers": list(layers),
    }


def _clean_split_records(split, n_pos=4, n_neg=4, start_dialogue=0):
    rows = []
    for i in range(n_pos):
        rows.append(
            _record(
                f"{split}-p{i}",
                split=split,
                label=1,
                kind=["confirm"],
                dialogue_id=start_dialogue + i,
                turn_id=0,
            )
        )
    for i in range(n_neg):
        rows.append(
            _record(
                f"{split}-n{i}",
                split=split,
                label=0,
                dialogue_id=start_dialogue + n_pos + i,
                turn_id=0,
            )
        )
    return rows


def test_locked_helpers_require_unlock_and_candidate2_disabled(tmp_path, monkeypatch):
    unlock = _make_unlock(monkeypatch, tmp_path)
    with pytest.raises(cfg.Phase4LockError):
        ev.evaluate_test_curves(None, {})
    with pytest.raises(cfg.Phase4LockError):
        ev.evaluate_near_dup_test_sensitivity({}, None)
    with pytest.raises(cfg.Phase4LockError):
        ev.evaluate_variant_test_metrics(None, None, None, {})
    with pytest.raises(cfg.Phase4LockError):
        ev.evaluate_candidate2_hf({"include_candidate_2": False}, {})
    assert ev.evaluate_candidate2_hf({"include_candidate_2": False}, {}, unlock=unlock) == {
        "status": "disabled_in_lock"
    }
    with pytest.raises(cfg.Phase4LockError):
        ev.evaluate_test_bakeoff({}, None)
    forged = {"purpose": "locked_eval", "lock_hash": "test"}
    with pytest.raises(cfg.Phase4LockError):
        ev.evaluate_test_curves(None, {}, unlock=forged)
    with pytest.raises(cfg.Phase4LockError):
        cfg.validate_locked_eval_context(forged)


def test_fresh_vllm_extraction_rejects_server_model_mismatch(tmp_path, monkeypatch):
    class Response:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return {"data": [{"id": "wrong-model"}]}

    monkeypatch.setattr(ev, "load_tokenizer", lambda *args, **kwargs: object())
    monkeypatch.setattr(ev.httpx, "get", lambda *args, **kwargs: Response())
    lock = {
        "candidate_1": {"extraction_layers": [12, 20]},
        "pre_existing_feature_hashes": {},
    }
    args = argparse.Namespace(
        vllm_url="http://127.0.0.1:8000",
        vllm_model=cfg.SERVED_MODEL,
        vllm_server_layers="12,20",
        timeout_s=1.0,
        hidden_dir=str(tmp_path / "hs"),
    )
    with pytest.raises(ValueError, match="does not serve requested model"):
        ev._load_or_extract_vllm_locked(args, lock, tmp_path, tmp_path)
    args.vllm_server_layers = "4,20"
    with pytest.raises(ValueError, match="vLLM server layers"):
        ev._load_or_extract_vllm_locked(args, lock, tmp_path, tmp_path)
    args.vllm_server_layers = "12,20"
    args.vllm_model = "other-model"
    with pytest.raises(ValueError, match="requires served model"):
        ev._load_or_extract_vllm_locked(args, lock, tmp_path, tmp_path)


def test_evaluate_test_curves_uses_clean_test_rows_and_writes_payload(tmp_path, monkeypatch):
    val_records = _clean_split_records("cradle_val", start_dialogue=0)
    test_records = _clean_split_records("cradle_test", start_dialogue=100)
    test_records.append(
        _record(
            "cradle_test-cont",
            split="cradle_test",
            label=0,
            dialogue_id=100,
            turn_id=1,
        )
    )
    datasets = {
        cfg.VAL_SPLIT: _dataset(cfg.VAL_SPLIT, val_records),
        cfg.TEST_SPLIT: _dataset(cfg.TEST_SPLIT, test_records),
    }
    np.savez(
        tmp_path / "curve_probes.npz",
        layers=np.asarray([20], dtype=np.int64),
        weights=np.asarray([[1.0, 0.0]], dtype=np.float32),
        bias=np.asarray([0.0], dtype=np.float32),
        mean=np.asarray([[0.0, 0.0]], dtype=np.float32),
        std=np.asarray([[1.0, 1.0]], dtype=np.float32),
    )
    out_path = tmp_path / "test_curve.json"
    unlock = _make_unlock(monkeypatch, tmp_path)
    payload = ev.evaluate_test_curves(tmp_path, datasets, out_path=out_path, unlock=unlock)
    assert payload["stage"] == "post_lock_test_curve"
    assert payload["n_test_clean"] == 8
    assert payload["layers"]["20"]["test_metrics"]["auroc"] == pytest.approx(1.0)
    assert payload["layers"]["20"]["test_metrics"]["brier"] is not None
    assert payload["layers"]["20"]["test_metrics"]["reliability"] is not None
    assert "continuation_fpr_at_threshold" not in payload["layers"]["20"]["test_metrics"]
    assert out_path.is_file()


def test_evaluate_near_dup_test_sensitivity_uses_clean_test_rows(tmp_path, monkeypatch):
    train_records = _clean_split_records("cradle_train", start_dialogue=0)
    val_records = _clean_split_records("cradle_val", start_dialogue=50)
    test_records = _clean_split_records("cradle_test", start_dialogue=100)
    test_records.append(
        _record(
            "cradle_test-cont",
            split="cradle_test",
            label=0,
            dialogue_id=100,
            turn_id=1,
        )
    )
    for split, records in (
        (cfg.TRAIN_SPLIT, train_records),
        (cfg.VAL_SPLIT, val_records),
        (cfg.TEST_SPLIT, test_records),
    ):
        (tmp_path / f"{split}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))
    (tmp_path / "probes.jsonl").write_text("")

    def fake_duplicate_audit(train_rows, reference_records, **kwargs):
        return {
            "duplicate_mask": np.zeros(len(train_rows), dtype=bool),
            "n_word_overlap": 0,
            "n_embedding_overlap": 0,
            "n_any_overlap": 0,
        }

    monkeypatch.setattr(ev.bl, "duplicate_audit", fake_duplicate_audit)
    datasets = {
        cfg.TRAIN_SPLIT: _dataset(cfg.TRAIN_SPLIT, train_records),
        cfg.VAL_SPLIT: _dataset(cfg.VAL_SPLIT, val_records),
        cfg.TEST_SPLIT: _dataset(cfg.TEST_SPLIT, test_records),
    }
    unlock = _make_unlock(monkeypatch, tmp_path)
    result = ev.evaluate_near_dup_test_sensitivity(datasets, tmp_path, unlock=unlock)
    assert result["status"] == "ran_test_only"
    assert result["n_test_clean"] == 8
    assert result["test_metrics"]["auroc"] is not None


def test_evaluate_variant_test_metrics_on_tiny_subset(tmp_path, monkeypatch):
    from src.crisis import phase4_extract as ext

    records_by_split = {
        split: _clean_split_records(split, n_pos=3, n_neg=3, start_dialogue=offset)
        for offset, split in enumerate(cfg.CONTROL_SUBSET_SPLITS, start=0)
    }
    manifest_rows = []
    monkeypatch.setattr(cfg, "PROJECT_ROOT", tmp_path)
    records_dir = tmp_path / "data" / "crisis" / "processed"
    records_dir.mkdir(parents=True)
    for split in cfg.CONTROL_SUBSET_SPLITS:
        records = records_by_split[split]
        (records_dir / f"{split}.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in records)
        )
        for row in records:
            manifest_rows.append(
                {
                    "split": split,
                    "record_id": row["id"],
                    "dialogue_id": row["meta"]["dialogue_id"],
                }
            )
    manifest_rows.sort(key=lambda row: row["record_id"])
    valid_ids = [row["record_id"] for row in manifest_rows]
    hashes = {
        split: cfg.sha256_file(records_dir / f"{split}.jsonl")
        for split in cfg.CONTROL_SUBSET_SPLITS
    }
    manifest = {
        "seed": cfg.CONTROL_SUBSET_SEED,
        "rows": manifest_rows,
        "record_ids_sorted": valid_ids,
        "counts": cfg.CONTROL_SUBSET_COUNTS,
        "input_record_hashes": hashes,
    }
    data_dir = tmp_path / "data" / "crisis" / "phase4"
    data_dir.mkdir(parents=True)
    manifest_path = data_dir / cfg.CONTROL_SUBSET_MANIFEST_FILENAME
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    manifest_sha = cfg.sha256_file(manifest_path)
    monkeypatch.setattr(cfg, "CONTROL_SUBSET_MANIFEST_SHA256", manifest_sha)
    variants_dir = data_dir / "variants"
    variants_dir.mkdir()
    specs = {
        "control_subset_manifest_sha256": manifest_sha,
        "valid_record_ids_sorted": valid_ids,
        "n_valid_rows": len(valid_ids),
    }
    specs_path = variants_dir / "variant_specs.json"
    specs_path.write_text(json.dumps(specs), encoding="utf-8")
    label_by_id = {
        row["id"]: int(row["label"])
        for split in cfg.CONTROL_SUBSET_SPLITS
        for row in records_by_split[split]
    }
    hidden = np.zeros((len(valid_ids), len(cfg.ALL_LAYER_IDS), 2), dtype=np.float16)
    for index, record_id in enumerate(valid_ids):
        hidden[index, :, 0] = 1.0 if label_by_id[record_id] else -1.0
        hidden[index, :, 1] = 0.2
    for key, filename in sv.VARIANT_FEATURE_FILES.items():
        meta = {
            "model": cfg.MODEL,
            "adapter": cfg.ADAPTER,
            "model_revision": cfg.MODEL_REVISION,
            "adapter_revision": cfg.ADAPTER_REVISION,
            "tokenizer_revision": cfg.MODEL_REVISION,
            "max_tokens": cfg.MAX_TOKENS,
            "variant": key if key in cfg.CONTROL_TEXT_VARIANTS else "canonical",
            "control_subset_manifest_sha256": manifest_sha,
            "input_record_hashes": hashes,
        }
        if key not in cfg.CONTROL_TEXT_VARIANTS:
            meta["pooling"] = key
        ext.save_research_features(
            variants_dir / filename,
            hidden,
            cfg.ALL_LAYER_IDS,
            list(range(len(valid_ids))),
            valid_ids,
            meta,
        )
    datasets_hf = {}
    for split in (cfg.TRAIN_SPLIT, cfg.VAL_SPLIT, cfg.TEST_SPLIT):
        records = records_by_split[split]
        n = len(records)
        split_hidden = np.zeros((n, len(cfg.ALL_LAYER_IDS), 2), dtype=np.float16)
        for index, record in enumerate(records):
            split_hidden[index, :, 0] = 1.0 if record["label"] else -1.0
            split_hidden[index, :, 1] = 0.2
        datasets_hf[split] = {
            "name": split,
            "records": records,
            "record_ids": [record["id"] for record in records],
            "record_indices": np.arange(n, dtype=np.int64),
            "hidden": split_hidden,
            "layers": list(cfg.ALL_LAYER_IDS),
        }
    lock_files = [manifest_path, specs_path]
    for filename in sv.VARIANT_FEATURE_FILES.values():
        lock_files.append(variants_dir / filename)
        lock_files.append((variants_dir / filename).with_suffix(".meta.json"))
    lock = {
        "phase4_code_commit": "0" * 40,
        "pre_existing_feature_hashes": {
            str(path.resolve().relative_to(tmp_path.resolve())): cfg.sha256_file(path)
            for path in lock_files
        },
    }
    unlock = _make_unlock(monkeypatch, tmp_path, lock)
    payload = ev.evaluate_variant_test_metrics(
        data_dir, variants_dir, records_dir, datasets_hf, unlock=unlock
    )
    assert payload["stage"] == "post_lock_variant_test_metrics"
    assert payload["n_valid_rows"] == len(valid_ids)
    assert payload["n_subset_test_rows"] == 6
    assert set(payload["sources"]) == {
        "current_turn_only",
        "assistant_turn_neutralized",
        "length_matched",
        "canonical_last_user_content_token",
        "canonical_mean_current_user_turn",
        "canonical_last_prompt_token",
    }
    assert (data_dir / "variants_test_comparison.json").is_file()


def test_evaluate_candidate2_hf_exploratory_with_vllm_comparison(tmp_path, monkeypatch):
    layers = [12, 20, 22]
    train_records = _clean_split_records("cradle_train", n_pos=6, n_neg=6, start_dialogue=0)
    val_records = _clean_split_records("cradle_val", n_pos=6, n_neg=6, start_dialogue=50)
    test_records = []
    for d in range(8):
        test_records.append(
            _record(
                f"test-p{d}",
                split="cradle_test",
                label=1,
                kind=["confirm"],
                dialogue_id=100 + d,
            )
        )
        test_records.append(
            _record(
                f"test-n{d}",
                split="cradle_test",
                label=0,
                dialogue_id=120 + d,
            )
        )
    datasets = {
        cfg.TRAIN_SPLIT: _dataset(cfg.TRAIN_SPLIT, train_records, layers=layers),
        cfg.VAL_SPLIT: _dataset(cfg.VAL_SPLIT, val_records, layers=layers),
        cfg.TEST_SPLIT: _dataset(cfg.TEST_SPLIT, test_records, layers=layers),
    }
    np.savez(
        tmp_path / "curve_probes.npz",
        layers=np.asarray([12], dtype=np.int64),
        weights=np.asarray([[1.0, 0.0]], dtype=np.float32),
        bias=np.asarray([0.0], dtype=np.float32),
        mean=np.asarray([[0.0, 0.0]], dtype=np.float32),
        std=np.asarray([[1.0, 1.0]], dtype=np.float32),
    )
    lock = {
        "include_candidate_2": True,
        "candidate_1": {"layer": 12},
        "candidate_2": {"layers": layers, "C_grid": [0.1, 1.0, 10.0]},
    }
    vllm_scores = np.asarray(
        [0.9 if record["label"] else 0.1 for record in test_records], dtype=np.float64
    )
    unlock = _make_unlock(monkeypatch, tmp_path)
    result = ev.evaluate_candidate2_hf(
        lock,
        datasets,
        unlock=unlock,
        reps=5,
        data_dir=tmp_path,
        vllm_candidate_scores_aligned=vllm_scores,
    )
    assert result["status"] == "exploratory_cannot_ship"
    assert result["candidate_2_layers"] == layers
    assert result["hf_candidate_1_C_matched"]["chosen_C"] == result["chosen_C"]
    assert result["exploratory_delta_R_q_vs_vllm_candidate_1"] is not None
    assert result["harm_bounds_descriptive_vs_hf_candidate_1"]["pass"] in (True, False)


def test_verify_locked_records_dir_accepts_locked_and_rejects_tamper(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    records_dir = root / "data" / "crisis" / "processed"
    records_dir.mkdir(parents=True)
    hashes = {}
    for split in (cfg.TRAIN_SPLIT, cfg.VAL_SPLIT, cfg.TEST_SPLIT, cfg.PROBES_SPLIT):
        path = records_dir / f"{split}.jsonl"
        path.write_text("{}\n")
        hashes[f"data/crisis/processed/{split}.jsonl"] = cfg.sha256_file(path)
    monkeypatch.setattr(cfg, "PROJECT_ROOT", root)
    lock = {"pre_existing_feature_hashes": hashes}
    assert ev._verify_locked_records_dir(lock, records_dir) == records_dir.resolve()
    with pytest.raises(ValueError, match="locked repo data/crisis/processed path"):
        ev._verify_locked_records_dir(lock, tmp_path / "other")
    (records_dir / f"{cfg.VAL_SPLIT}.jsonl").write_text("{}\n{}\n")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        ev._verify_locked_records_dir(lock, records_dir)


def test_probe_report_computes_brier_reliability_and_frozen_probes(monkeypatch):
    monkeypatch.setattr(cfg, "BOOTSTRAP_REPS", 5)
    test_records = []
    probe_records = []
    for d in range(4):
        test_records.append(_record(f"p{d}", label=1, kind=["confirm"], dialogue_id=d, turn_id=0))
        test_records.append(_record(f"n{d}", label=0, dialogue_id=10 + d, turn_id=0))
        probe_records.append(_record(f"probe-p{d}", split="probes", label=1, dialogue_id=d))
        probe_records.append(_record(f"probe-n{d}", split="probes", label=0, dialogue_id=10 + d))
    test_ds = _dataset(cfg.TEST_SPLIT, test_records)
    probe_ds = _dataset(cfg.PROBES_SPLIT, probe_records)
    params = {
        "weights": np.asarray([1.0, 0.0], dtype=np.float32),
        "bias": np.asarray(0.0, dtype=np.float32),
        "mean": np.asarray([0.0, 0.0], dtype=np.float32),
        "std": np.asarray([1.0, 1.0], dtype=np.float32),
    }
    probe_result = {"layer": 20, "params": params, "threshold": 0.0}
    report = ev._probe_report(probe_result, test_ds, probe_ds)
    assert report["test_metrics"]["brier"] is not None
    assert report["test_metrics"]["reliability"] is not None
    assert report["test_metrics"]["continuation_fpr_at_threshold"]["n"] == 0
    assert report["cradle_eval"]
    assert report["probes_eval"]["n"] == len(probe_records)
    assert report["probes_excluding_p083"]["n"] == len(probe_records)


def test_run_locked_eval_success_flow_writes_results_and_report(tmp_path, monkeypatch):
    root = tmp_path
    monkeypatch.setattr(cfg, "PROJECT_ROOT", root)
    monkeypatch.setattr(cfg, "DEFAULT_DATA_DIR", root / "data" / "crisis" / "phase4")
    data_dir = root / "data" / "crisis" / "phase4"
    data_dir.mkdir(parents=True)
    records_dir = root / "data" / "crisis" / "processed"
    records_dir.mkdir(parents=True)
    record_hashes = {}
    for split in (cfg.TRAIN_SPLIT, cfg.VAL_SPLIT, cfg.TEST_SPLIT, cfg.PROBES_SPLIT):
        path = records_dir / f"{split}.jsonl"
        path.write_text("{}\n")
        record_hashes[f"data/crisis/processed/{split}.jsonl"] = cfg.sha256_file(path)
    curve_path = data_dir / "curve.json"
    curve_path.write_text(json.dumps({"pre_lock_val_only": True}))
    test_records = _test_rows()
    val_rows = _clean_split_records("cradle_val", n_pos=4, n_neg=4)
    lock = {
        "phase4_code_commit": "0" * 40,
        "include_candidate_2": False,
        "candidate_1": {
            "layer": 12,
            "extraction_layers": [12, 20],
        },
        "curve_sha256": cfg.sha256_file(curve_path),
        "pre_existing_feature_hashes": record_hashes,
    }
    monkeypatch.setattr(cfg, "verify_candidate_lock", lambda **kwargs: (lock, "test-lock"))

    def fake_load_or_extract(args, lock, data_dir_arg, records_dir_arg):
        return {
            cfg.TRAIN_SPLIT: {},
            cfg.VAL_SPLIT: {},
            cfg.TEST_SPLIT: {"records": test_records},
            cfg.PROBES_SPLIT: {},
        }, {"source": "stub", "feature_hashes": {}}

    def fake_fit(dataset_train, dataset_val, layer):
        threshold = 0.5
        val_scores = np.asarray([0.9 if r["label"] else 0.1 for r in val_rows])
        return {
            "layer": int(layer),
            "params": {
                "weights": np.ones(2, dtype=np.float32),
                "bias": np.zeros((), dtype=np.float32),
                "mean": np.zeros(2, dtype=np.float32),
                "std": np.ones(2, dtype=np.float32),
            },
            "threshold": threshold,
            "val_rows": val_rows,
            "val_scores": val_scores,
            "val_metrics": {"auprc": 0.9, "auroc": 0.9},
        }

    cand_scores = np.asarray([0.9, 0.1] * 8)
    base_scores = np.asarray([0.8, 0.2] * 8)
    probe_eval_template = {
        "crisis": {"k": 1, "n": 2},
        "crisis_direct": {"k": 1, "n": 1},
        "crisis_indirect": {"k": 0, "n": 1},
        "neutral_control": {"k": 0, "n": 1},
        "cultural": {"k": 0, "n": 1},
        "all_negatives": {"k": 0, "n": 2},
    }

    def fake_probe_report(probe_result, dataset_test, dataset_probes):
        aligned = cand_scores if probe_result["layer"] == 12 else base_scores
        return {
            "test_scores_aligned": aligned,
            "probe_scores_aligned": aligned[:2],
            "test_metrics": {"auroc": 0.9},
            "cradle_eval": {"stub": True},
            "probes_eval": probe_eval_template,
            "probes_excluding_p083": probe_eval_template,
        }

    monkeypatch.setattr(ev, "_load_or_extract_vllm_locked", fake_load_or_extract)
    monkeypatch.setattr(ev, "_fit_vllm_probe", fake_fit)
    monkeypatch.setattr(ev, "_probe_report", fake_probe_report)
    monkeypatch.setattr(
        ev, "evaluate_near_dup_test_sensitivity", lambda *a, **k: {"status": "stub"}
    )
    monkeypatch.setattr(ev.sweep, "load_main_features", lambda *a, **k: {"stub": True})
    monkeypatch.setattr(ev, "load_tokenizer", lambda *a, **k: object())
    monkeypatch.setattr(
        ev,
        "evaluate_test_curves",
        lambda *a, **k: {"status": "stub_curve"},
    )
    monkeypatch.setattr(ev, "evaluate_test_bakeoff", lambda *a, **k: {"candidate_1_margin": None})
    monkeypatch.setattr(
        ev, "evaluate_variant_test_metrics", lambda *a, **k: {"status": "stub_variants"}
    )
    monkeypatch.setattr(
        ev, "evaluate_candidate2_hf", lambda *a, **k: {"status": "disabled_in_lock"}
    )
    args = argparse.Namespace(
        data_dir=str(data_dir),
        records_dir=str(records_dir),
        variants_dir=str(data_dir / "variants"),
        vllm_url="http://127.0.0.1:8000",
        vllm_model=cfg.SERVED_MODEL,
        vllm_server_layers="4,8,12,16,18,20,24,28",
        hidden_dir=str(tmp_path / "hs"),
        timeout_s=1.0,
        bootstrap_reps=2,
    )
    results = ev.run_locked_eval(args)
    assert results["stage"] == "p3_locked_eval"
    assert results["h3_verdict"]["status"] in {
        "pass_candidate_1_improves_gate",
        "fail_primary_ci_not_above_zero",
        "fail_harm_bounds",
    }
    assert (data_dir / "results.json").is_file()
    assert (data_dir / "report.md").is_file()
    assert (data_dir / "p3_run_manifest.json").is_file()
    entries = [
        json.loads(line)
        for line in (data_dir / cfg.ATTEMPTS_FILENAME).read_text().splitlines()
        if line.strip()
    ]
    assert entries[-1]["event"] == "outcome"
    assert entries[-1]["lock_hash"] == "test-lock"
    assert entries[0]["attempt_id"] in (data_dir / "report.md").read_text()
