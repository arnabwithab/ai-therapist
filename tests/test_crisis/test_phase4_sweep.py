"""CPU tests for src/crisis/phase4_sweep.py P1 utilities."""

import json

import numpy as np
import pytest

from src.crisis import phase4_config as cfg
from src.crisis import phase4_sweep as sw


def _record(rid, split, dialogue_id, label, kind=None):
    return {
        "id": rid,
        "split": split,
        "label": label,
        "labels_raw": ["confirm_DV_ongoing"] if label else [],
        "conversation": [{"role": "user", "content": "hi"}],
        "meta": {
            "dialogue_id": dialogue_id,
            "turn_id": 0,
            "event_kind": list(kind or (["confirm"] if label else [])),
            "alert": False,
        },
    }


def test_select_control_subset_is_whole_dialogue_stratified_and_deterministic():
    records_by_split = {
        "cradle_train": [
            _record("tr-p0", "train", 0, 1, ["confirm"]),
            _record("tr-p1", "train", 1, 1, ["confirm"]),
            _record("tr-p2", "train", 1, 1, ["confirm"]),
            _record("tr-n0", "train", 2, 0),
            _record("tr-n1", "train", 3, 0),
            _record("tr-n2", "train", 4, 0),
            _record("tr-cont", "train", 0, 0),
        ],
        "cradle_val": [
            _record("va-p0", "val", 0, 1, ["confirm"]),
            _record("va-n0", "val", 1, 0),
            _record("va-n1", "val", 2, 0),
        ],
        "cradle_test": [
            _record("te-p0", "test", 0, 1, ["confirm"]),
            _record("te-n0", "test", 1, 0),
        ],
    }
    first = sw.select_control_subset(records_by_split, target_rows=6, seed=42)
    second = sw.select_control_subset(records_by_split, target_rows=6, seed=42)
    assert first == second
    assert first["record_ids_sorted"] == sorted(first["record_ids_sorted"])
    assert first["counts"]["total_rows"] >= 6
    selected_ids = set(first["record_ids_sorted"])
    # Whole-dialogue: train dialogue 1 has two rows -> both or neither.
    assert ("tr-p1" in selected_ids) == ("tr-p2" in selected_ids)
    # Continuation row is not a clean row and must never be selected.
    assert "tr-cont" not in selected_ids
    # Both classes represented across the selected subset.
    by_stratum = first["counts"]["by_stratum"]
    assert all(
        value["rows"] == 0 or value["rows"] >= value["target_rows"] for value in by_stratum.values()
    )
    assert first["counts"]["by_split"].keys() == set(cfg.CONTROL_SUBSET_SPLITS)


def test_select_control_subset_rejects_bad_args_and_handles_missing_splits():
    records_by_split = {
        "cradle_train": [_record("tr-p", "train", 0, 1, ["confirm"])],
        "cradle_val": [],
        "cradle_test": [],
    }
    with pytest.raises(ValueError):
        sw.select_control_subset({}, target_rows=1)
    with pytest.raises(ValueError):
        sw.select_control_subset(records_by_split, target_rows=0)
    with pytest.raises(ValueError):
        sw.select_control_subset(records_by_split, target_rows=1, seed=True)


def test_write_control_subset_manifest_sets_input_hashes_and_sha(tmp_path):
    records_dir = tmp_path / "records"
    records_dir.mkdir()
    for split in cfg.CONTROL_SUBSET_SPLITS:
        records = [_record(f"{split}-p", split.split("_")[1], 0, 1, ["confirm"])]
        records.append(_record(f"{split}-n", split.split("_")[1], 1, 0))
        (records_dir / f"{split}.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in records)
        )
    out = tmp_path / "manifest.json"
    manifest = sw.write_control_subset_manifest(records_dir, out, target_rows=3, seed=42)
    assert out.is_file()
    loaded = json.loads(out.read_text())
    assert loaded["counts"] == manifest["counts"]
    assert set(manifest["input_record_hashes"]) == set(cfg.CONTROL_SUBSET_SPLITS)
    assert manifest["manifest_sha256"] == cfg.sha256_file(out)
    assert all(
        manifest["input_record_hashes"][split] == cfg.sha256_file(records_dir / f"{split}.jsonl")
        for split in cfg.CONTROL_SUBSET_SPLITS
    )


def test_collect_variant_specs_and_load_variant_features(tmp_path):
    import re

    from src.crisis import phase4_extract as ext

    # Fake span tokenizer matching extract tests.

    class Tok:
        pad_token_id = 0
        eos_token_id = 0
        chat_template = "fake"

        def apply_chat_template(self, messages, **kwargs):
            return (
                " ".join(f"<{m['role']}> {m['content']} </{m['role']}>" for m in messages)
                + " <assistant>"
            )

        def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
            spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
            ids = [sum(ord(ch) for ch in text[s:e]) % 997 + 1 for s, e in spans]
            if return_offsets_mapping:
                return {"input_ids": ids, "offset_mapping": spans}
            return {"input_ids": ids}

    tokenizer = Tok()
    records_by_split = {
        "cradle_train": {
            "tr1": {"id": "tr1", "conversation": [{"role": "user", "content": "hello there"}]},
            "tr2": {"id": "tr2", "conversation": [{"role": "user", "content": "risk"}]},
        },
        "cradle_val": {},
        "cradle_test": {},
    }
    manifest = {
        "rows": [
            {"split": "cradle_train", "record_id": "tr1", "dialogue_id": 0},
            {"split": "cradle_train", "record_id": "tr2", "dialogue_id": 1},
        ]
    }
    valid, dropped = sw.collect_variant_specs(tokenizer, records_by_split, manifest, max_tokens=128)
    assert len(valid) == 2 and dropped == []
    assert all(row["spec"]["valid"] for row in valid)
    assert [row["record_id"] for row in valid] == ["tr1", "tr2"]

    record_ids = [row["record_id"] for row in valid]
    meta = {
        "model": cfg.MODEL,
        "adapter": cfg.ADAPTER,
        "model_revision": cfg.MODEL_REVISION,
        "adapter_revision": cfg.ADAPTER_REVISION,
        "tokenizer_revision": cfg.MODEL_REVISION,
        "max_tokens": cfg.MAX_TOKENS,
        "variant": "current_turn_only",
        "control_subset_manifest_sha256": "a" * 64,
        "input_record_hashes": dict(cfg.BASELINE_RECORD_SHA256),
    }
    out = tmp_path / "variant.npz"
    ext.save_research_features(
        out,
        np.zeros((2, len(cfg.ALL_LAYER_IDS), 4), dtype=np.float16),
        cfg.ALL_LAYER_IDS,
        [0, 1],
        record_ids,
        meta,
    )
    loaded = sw.load_variant_features(
        out,
        record_ids,
        expected_variant="current_turn_only",
        expected_manifest_sha256="a" * 64,
        expected_input_record_hashes=dict(cfg.BASELINE_RECORD_SHA256),
    )
    assert loaded["hidden"].shape == (2, 29, 4)
    assert loaded["record_ids"] == record_ids
    with pytest.raises(ValueError, match="record_ids mismatch"):
        sw.load_variant_features(out, ["tr2", "tr1"])
    with pytest.raises(ValueError, match="control manifest SHA-256 mismatch"):
        sw.load_variant_features(out, record_ids, expected_manifest_sha256="b" * 64)
    with pytest.raises(ValueError, match="input_record_hashes mismatch"):
        sw.load_variant_features(
            out, record_ids, expected_input_record_hashes={"cradle_train": "0" * 64}
        )
    with pytest.raises(ValueError, match="variant mismatch"):
        sw.load_variant_features(out, record_ids, expected_variant="length_matched")
    legacy_meta = {key: value for key, value in meta.items() if key != "input_record_hashes"}
    legacy_out = tmp_path / "legacy.npz"
    ext.save_research_features(
        legacy_out,
        np.zeros((2, len(cfg.ALL_LAYER_IDS), 4), dtype=np.float16),
        cfg.ALL_LAYER_IDS,
        [0, 1],
        record_ids,
        legacy_meta,
    )
    legacy_loaded = sw.load_variant_features(
        legacy_out,
        record_ids,
        expected_manifest_sha256="a" * 64,
        expected_input_record_hashes=dict(cfg.BASELINE_RECORD_SHA256),
    )
    assert legacy_loaded["hidden"].shape == (2, 29, 4)


def test_load_control_subset_manifest_validates_sorting_and_seed(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text(
        json.dumps(
            {
                "seed": cfg.CONTROL_SUBSET_SEED,
                "rows": [
                    {"split": "cradle_train", "record_id": "b", "dialogue_id": 1},
                    {"split": "cradle_train", "record_id": "a", "dialogue_id": 0},
                ],
                "record_ids_sorted": ["a", "b"],
            }
        )
    )
    with pytest.raises(ValueError, match="sorted"):
        sw.load_control_subset_manifest(path)


def test_verify_manifest_input_record_hashes_requires_all_splits_and_detects_change(tmp_path):
    records_dir = tmp_path / "records"
    records_dir.mkdir()
    hashes = {}
    for split in cfg.CONTROL_SUBSET_SPLITS:
        path = records_dir / f"{split}.jsonl"
        path.write_text("{}\n")
        hashes[split] = cfg.sha256_file(path)
    manifest = {"input_record_hashes": hashes}
    sw.verify_manifest_input_record_hashes(manifest, records_dir)
    with pytest.raises(ValueError, match="cover all"):
        sw.verify_manifest_input_record_hashes(
            {"input_record_hashes": {"cradle_train": hashes["cradle_train"]}}, records_dir
        )
    (records_dir / "cradle_val.jsonl").write_text("{}\n{}\n")
    with pytest.raises(ValueError, match="records JSONL changed"):
        sw.verify_manifest_input_record_hashes(manifest, records_dir)


def test_compute_planning_mde_rejects_insufficient_replicates_or_classes():
    rows = [
        _record("p0", "val", 0, 1, ["confirm"]),
        _record("n0", "val", 1, 0),
    ]
    scores = np.asarray([0.9, 0.1])
    with pytest.raises(ValueError, match="at least two valid"):
        sw.compute_planning_mde(rows, scores, scores, candidate_layer=12, baseline_layer=20, reps=1)
    with pytest.raises(ValueError, match="confirm positives and clean negatives"):
        sw.compute_planning_mde(
            [_record("p0", "val", 0, 1, ["confirm"])],
            np.asarray([0.9]),
            np.asarray([0.9]),
            candidate_layer=12,
            baseline_layer=20,
            reps=10,
        )


def test_write_candidate_lock_rejects_bad_selection_or_missing_mde(tmp_path, monkeypatch):
    layers = [{"layer": layer, "val_auprc": 0.50} for layer in cfg.ALL_LAYER_IDS]
    layers[20]["val_auprc"] = 0.95
    base_curve = {
        "pre_lock_val_only": True,
        "layers": layers,
        "candidate_1": {"layer": 12},
        "p2_L_star": {"layer": 20},
        "planning_mde": _mde_payload(0.04, candidate_layer=12),
        "bootstrap": {},
    }
    repo, data_dir = _make_lock_repo(tmp_path / "a", base_curve)
    manifest = data_dir / cfg.CONTROL_SUBSET_MANIFEST_FILENAME
    monkeypatch.setattr(cfg, "CONTROL_SUBSET_MANIFEST_SHA256", cfg.sha256_file(manifest))
    with pytest.raises(ValueError, match="candidate_1 layer"):
        sw.write_candidate_lock(data_dir=data_dir, repo_root=repo)
    bad_layers = [{"layer": layer, "val_auprc": 0.50} for layer in cfg.ALL_LAYER_IDS]
    bad_layers[0]["val_auprc"] = None
    bad_curve = {
        **base_curve,
        "candidate_1": {"layer": 20},
        "planning_mde": _mde_payload(0.0, candidate_layer=20),
        "layers": bad_layers,
    }
    repo2, data_dir2 = _make_lock_repo(tmp_path / "b", bad_curve)
    manifest2 = data_dir2 / cfg.CONTROL_SUBSET_MANIFEST_FILENAME
    monkeypatch.setattr(cfg, "CONTROL_SUBSET_MANIFEST_SHA256", cfg.sha256_file(manifest2))
    with pytest.raises(ValueError, match="invalid val_auprc"):
        sw.write_candidate_lock(data_dir=data_dir2, repo_root=repo2)
    no_mde_curve = {
        **base_curve,
        "candidate_1": {"layer": 20},
        "planning_mde": _mde_payload(0.0, candidate_layer=20),
    }
    no_mde_curve.pop("planning_mde")
    repo3, data_dir3 = _make_lock_repo(tmp_path / "c", no_mde_curve)
    manifest3 = data_dir3 / cfg.CONTROL_SUBSET_MANIFEST_FILENAME
    monkeypatch.setattr(cfg, "CONTROL_SUBSET_MANIFEST_SHA256", cfg.sha256_file(manifest3))
    with pytest.raises(ValueError, match="computed planning_mde"):
        sw.write_candidate_lock(data_dir=data_dir3, repo_root=repo3)


def test_fast_auroc_and_ap_match_sklearn_with_ties():
    from sklearn.metrics import average_precision_score, roc_auc_score

    rng = np.random.default_rng(7)
    for _ in range(20):
        y = rng.integers(0, 2, size=80)
        y[:3] = [0, 1, 1]
        scores = rng.integers(0, 8, size=80).astype(float) / 7.0
        assert sw.fast_auroc(y, scores) == pytest.approx(roc_auc_score(y, scores), abs=1e-12)
        assert sw.fast_average_precision(y, scores) == pytest.approx(
            average_precision_score(y, scores), abs=1e-12
        )
    assert sw.fast_auroc([0, 0], [0.1, 0.2]) is None
    assert sw.fast_average_precision([1, 1], [0.1, 0.2]) is None
    assert sw.fast_average_precision([0, 1], [0.5, 0.5]) == pytest.approx(0.5)


def test_brier_reliability_and_feature_stats():
    y = [0, 0, 1, 1]
    p = [0.1, 0.2, 0.8, 0.9]
    assert sw.brier_score(y, p) == pytest.approx((0.1**2 + 0.2**2 + 0.2**2 + 0.1**2) / 4)
    rel = sw.reliability_summary(y, p, bins=5)
    assert rel["ece"] == pytest.approx(0.15, abs=1e-12)
    stats = sw.feature_stats(np.asarray([[3.0, 4.0], [0.0, 0.0]]))
    assert stats["mean_norm"] == pytest.approx(2.5)
    assert stats["max_norm"] == pytest.approx(5.0)


def _mde_payload(value, *, candidate_layer=20, method="test"):
    return {
        "value": value,
        "se_val": value / cfg.MDE_MULTIPLIER,
        "multiplier": cfg.MDE_MULTIPLIER,
        "replicates": cfg.BOOTSTRAP_REPS,
        "reps_used": 0 if candidate_layer == cfg.BASELINE_LAYER else cfg.BOOTSTRAP_REPS,
        "method": method,
        "candidate_layer": candidate_layer,
        "baseline_layer": cfg.BASELINE_LAYER,
        "backend": cfg.EXTRACTION_BACKEND_RESEARCH,
    }


def _make_lock_repo(tmp_path, curve_payload):
    import subprocess

    repo = tmp_path / "repo"
    (repo / "src" / "crisis").mkdir(parents=True)
    (repo / "src" / "crisis" / "phase4_config.py").write_text("# config\n")
    (repo / "data" / "crisis" / "processed").mkdir(parents=True)
    for split in (*cfg.CRADLE_SPLITS, "probes"):
        (repo / "data" / "crisis" / "processed" / f"{split}.jsonl").write_text("{}\n")
    (repo / "data" / "crisis" / "features").mkdir(parents=True)
    data_dir = repo / "data" / "crisis" / "phase4"
    (data_dir / "features").mkdir(parents=True)
    for name in cfg.PREEXISTING_FEATURE_BASENAMES:
        (repo / "data" / "crisis" / "features" / name).write_bytes(b"cached")
        (data_dir / "features" / name).write_bytes(b"hf")
    hf_feature_hashes = {
        split: cfg.sha256_file(data_dir / "features" / f"{split}.npz")
        for split in (cfg.TRAIN_SPLIT, cfg.VAL_SPLIT, cfg.TEST_SPLIT, cfg.PROBES_SPLIT)
    }
    curve_payload = {**curve_payload, "feature_hashes": hf_feature_hashes}
    (data_dir / "curve.json").write_text(json.dumps(curve_payload))
    np.savez(data_dir / "curve_probes.npz", layers=np.asarray([20]), weights=np.zeros((1, 2)))
    (data_dir / "curve_probes.meta.json").write_text(
        json.dumps(
            {
                "npz_sha256": cfg.sha256_file(data_dir / "curve_probes.npz"),
                "feature_hashes": hf_feature_hashes,
            }
        )
    )
    (data_dir / "baseline_reproduction.json").write_text("{}")
    (data_dir / "bakeoff.json").write_text("{}")
    (data_dir / "parity").mkdir(parents=True)
    (data_dir / "parity" / "parity.json").write_text("{}")
    (data_dir / "variants").mkdir()
    (data_dir / "variants" / "variant_specs.json").write_text("{}")
    for filename in sw.VARIANT_FEATURE_FILES.values():
        (data_dir / "variants" / filename).write_bytes(b"variant")
        (data_dir / "variants" / filename).with_suffix(".meta.json").write_text("{}")
    (data_dir / "variants_comparison.json").write_text("{}")
    input_hashes = {
        split: cfg.sha256_file(repo / "data" / "crisis" / "processed" / f"{split}.jsonl")
        for split in cfg.CONTROL_SUBSET_SPLITS
    }
    (data_dir / cfg.CONTROL_SUBSET_MANIFEST_FILENAME).write_text(
        json.dumps(
            {
                "seed": cfg.CONTROL_SUBSET_SEED,
                "rows": [],
                "record_ids_sorted": [],
                "counts": cfg.CONTROL_SUBSET_COUNTS,
                "input_record_hashes": input_hashes,
            }
        )
    )
    subprocess.run(["git", "-C", str(repo), "init"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@e"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "T"], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "commit", "-m", "init"], check=True, capture_output=True
    )
    return repo, data_dir


def test_compute_planning_mde_zero_and_paired_formula():
    records = []
    for d in range(6):
        records.append(_record(f"p{d}", "val", d, 1, ["confirm"]))
        records.append(_record(f"n{d}", "val", d + 6, 0))
    base = np.asarray([0.9, 0.1] * 6)
    zero = sw.compute_planning_mde(records, base, base, candidate_layer=20, reps=20)
    assert zero["value"] == 0.0
    assert zero["se_val"] == 0.0
    assert zero["multiplier"] == pytest.approx(cfg.MDE_MULTIPLIER)
    cand = np.asarray([0.85, 0.15] * 6)
    res = sw.compute_planning_mde(records, cand, base, candidate_layer=12, reps=40)
    assert res["reps_used"] > 0
    assert res["value"] == pytest.approx(cfg.MDE_MULTIPLIER * res["se_val"])
    assert res["se_val"] >= 0


def test_write_candidate_lock_builds_valid_lock_and_candidate_two(tmp_path, monkeypatch):
    layers = [{"layer": layer, "val_auprc": 0.50} for layer in cfg.ALL_LAYER_IDS]
    overrides = {12: 0.95, 20: 0.94, 22: 0.93, 28: 0.96}
    for entry in layers:
        if entry["layer"] in overrides:
            entry["val_auprc"] = overrides[entry["layer"]]
    curve = {
        "pre_lock_val_only": True,
        "layers": layers,
        "candidate_1": {"layer": 28},
        "p2_L_star": {"layer": 12},
        "planning_mde": _mde_payload(0.04, candidate_layer=28),
        "bootstrap": {
            "peak_stability": {
                "p2_L_star_domain_1_26": {
                    "peak_stable_ge_50pct": True,
                    "n_resamples": 2000,
                }
            }
        },
    }
    repo, data_dir = _make_lock_repo(tmp_path, curve)
    manifest = data_dir / cfg.CONTROL_SUBSET_MANIFEST_FILENAME
    monkeypatch.setattr(cfg, "CONTROL_SUBSET_MANIFEST_SHA256", cfg.sha256_file(manifest))
    result = sw.write_candidate_lock(data_dir=data_dir, repo_root=repo, include_candidate_2=True)
    lock = result["lock"]
    cfg.validate_candidate_lock(lock)
    assert lock["candidate_1"]["layer"] == 28
    assert lock["candidate_1"]["extraction_layers"] == list(cfg.PRODUCTION_EXTRACTION_LAYERS)
    assert lock["candidate_2"]["layers"] == [12, 20, 28]
    assert lock["h2_manifest"]["L_star"] == 12
    assert lock["h2_manifest"]["p2_eligible"] is True
    assert lock["h2_manifest"]["random_layers"] == cfg.deterministic_random_layers(12)
    assert result["lock_hash"] == cfg.sha256_file(result["lock_path"])
    assert cfg.sha256_file(result["lock_path"]) in result["hash_path"].read_text()
    assert cfg.sha256_file(result["lock_path"]) in result["root_hash_path"].read_text()
    assert "data/crisis/phase4/features/cradle_train.npz" in lock["pre_existing_feature_hashes"]
    assert "data/crisis/features/cradle_train.npz" in lock["pre_existing_feature_hashes"]


def test_write_candidate_lock_rejects_dirty_src_crisis(tmp_path, monkeypatch):
    layers = [{"layer": layer, "val_auprc": 0.50} for layer in cfg.ALL_LAYER_IDS]
    layers[20]["val_auprc"] = 0.95
    curve = {
        "pre_lock_val_only": True,
        "layers": layers,
        "candidate_1": {"layer": 20},
        "p2_L_star": {"layer": 20},
        "planning_mde": _mde_payload(0.0, candidate_layer=20, method="zero"),
        "bootstrap": {},
    }
    repo, data_dir = _make_lock_repo(tmp_path, curve)
    manifest = data_dir / cfg.CONTROL_SUBSET_MANIFEST_FILENAME
    monkeypatch.setattr(cfg, "CONTROL_SUBSET_MANIFEST_SHA256", cfg.sha256_file(manifest))
    (repo / "src" / "crisis" / "phase4_sweep.py").write_text("# dirty\n")
    with pytest.raises(ValueError, match="uncommitted"):
        sw.write_candidate_lock(data_dir=data_dir, repo_root=repo)


def test_write_candidate_lock_checks_curve_bindings_and_p0_artifacts(tmp_path, monkeypatch):
    layers = [{"layer": layer, "val_auprc": 0.50} for layer in cfg.ALL_LAYER_IDS]
    layers[20]["val_auprc"] = 0.95
    curve = {
        "pre_lock_val_only": True,
        "layers": layers,
        "candidate_1": {"layer": 20},
        "p2_L_star": {"layer": 20},
        "planning_mde": _mde_payload(0.0, candidate_layer=20),
        "bootstrap": {},
    }
    repo, data_dir = _make_lock_repo(tmp_path / "a", curve)
    manifest = data_dir / cfg.CONTROL_SUBSET_MANIFEST_FILENAME
    monkeypatch.setattr(cfg, "CONTROL_SUBSET_MANIFEST_SHA256", cfg.sha256_file(manifest))
    stored_curve = json.loads((data_dir / "curve.json").read_text())
    stored_curve["feature_hashes"][cfg.TRAIN_SPLIT] = "0" * 64
    (data_dir / "curve.json").write_text(json.dumps(stored_curve))
    with pytest.raises(ValueError, match="curve.json feature_hashes"):
        sw.write_candidate_lock(data_dir=data_dir, repo_root=repo)
    repo2, data_dir2 = _make_lock_repo(tmp_path / "b", curve)
    manifest2 = data_dir2 / cfg.CONTROL_SUBSET_MANIFEST_FILENAME
    monkeypatch.setattr(cfg, "CONTROL_SUBSET_MANIFEST_SHA256", cfg.sha256_file(manifest2))
    (data_dir2 / "baseline_reproduction.json").unlink()
    with pytest.raises(FileNotFoundError, match="required P0 artifact missing"):
        sw.write_candidate_lock(data_dir=data_dir2, repo_root=repo2)


def test_write_candidate_lock_accepts_legacy_zero_mde_without_multiplier(tmp_path, monkeypatch):
    layers = [{"layer": layer, "val_auprc": 0.50} for layer in cfg.ALL_LAYER_IDS]
    layers[20]["val_auprc"] = 0.95
    mde = _mde_payload(0.0, candidate_layer=20)
    mde.pop("multiplier")
    curve = {
        "pre_lock_val_only": True,
        "layers": layers,
        "candidate_1": {"layer": 20},
        "p2_L_star": {"layer": 20},
        "planning_mde": mde,
        "bootstrap": {},
    }
    repo, data_dir = _make_lock_repo(tmp_path, curve)
    manifest = data_dir / cfg.CONTROL_SUBSET_MANIFEST_FILENAME
    monkeypatch.setattr(cfg, "CONTROL_SUBSET_MANIFEST_SHA256", cfg.sha256_file(manifest))
    result = sw.write_candidate_lock(data_dir=data_dir, repo_root=repo)
    assert result["lock"]["planning_mde"]["multiplier"] == pytest.approx(cfg.MDE_MULTIPLIER)
    cfg.validate_candidate_lock(result["lock"])


def test_write_curve_outputs_strips_private_keys_and_writes_probes(tmp_path):
    result = {
        "layers": [
            {
                "layer": 20,
                "val_metrics": {
                    "auroc": 0.9,
                    "auprc": 0.8,
                    "rq_0.01": 0.5,
                    "threshold": 0.4,
                    "recall_at_threshold": {"rate": 0.6},
                    "clean_negative_fpr_at_threshold": {"rate": 0.01},
                },
                "curve_claim_bar": {"any_margin_pass": True},
            }
        ],
        "candidate_1": {"layer": 20},
        "p2_L_star": {"layer": 12},
        "bootstrap": {"seed": 42, "reps": 2, "reps_used": {"auprc": 2}, "peak_stability": {}},
        "_fitted_params": {
            20: {
                "weights": np.ones(2, dtype=np.float32),
                "bias": np.zeros((), dtype=np.float32),
                "mean": np.zeros(2, dtype=np.float32),
                "std": np.ones(2, dtype=np.float32),
            }
        },
    }
    out = tmp_path / "out"
    paths = sw.write_curve_outputs(result, out, feature_hashes={"x": "y"})
    curve = json.loads(paths["curve_json"].read_text())
    assert not any(key.startswith("_") for key in curve)
    assert curve["feature_hashes"] == {"x": "y"}
    meta = json.loads((out / "curve_probes.meta.json").read_text())
    assert meta["npz_sha256"] == cfg.sha256_file(out / "curve_probes.npz")
    assert paths["curve_md"].is_file()


class _SimpleTokenizer:
    pad_token_id = 0
    eos_token_id = 0

    def apply_chat_template(self, messages, **kwargs):
        return " ".join(m["content"] for m in messages)

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        import re

        spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
        ids = [i + 1 for i in range(len(spans))]
        if return_offsets_mapping:
            return {"input_ids": ids, "offset_mapping": spans}
        return {"input_ids": ids}


def test_compute_val_curve_and_outputs_on_tiny_synthetic_data(tmp_path):
    rng = np.random.default_rng(0)
    layers = [0, 12, 20, 26]
    train_records = [_record(f"tr-p{i}", "train", i, 1, ["confirm"]) for i in range(6)] + [
        _record(f"tr-n{i}", "train", 6 + i, 0) for i in range(6)
    ]
    val_records = [_record(f"va-p{i}", "val", i, 1, ["confirm"]) for i in range(4)] + [
        _record(f"va-n{i}", "val", 4 + i, 0) for i in range(4)
    ]
    for row in train_records + val_records:
        row["conversation"] = [
            {"role": "user", "content": "risk crisis" if row["label"] else "calm hello"}
        ]
    train_hidden = rng.normal(scale=0.1, size=(12, len(layers), 4)).astype(np.float16)
    val_hidden = rng.normal(scale=0.1, size=(8, len(layers), 4)).astype(np.float16)
    for i, row in enumerate(train_records):
        train_hidden[i, layers.index(12), 0] = 2.0 if row["label"] else -2.0
        train_hidden[i, layers.index(20), 0] = 1.5 if row["label"] else -1.5
    for i, row in enumerate(val_records):
        val_hidden[i, layers.index(12), 0] = 2.0 if row["label"] else -2.0
        val_hidden[i, layers.index(20), 0] = 1.5 if row["label"] else -1.5
    datasets = {
        cfg.TRAIN_SPLIT: {
            "name": cfg.TRAIN_SPLIT,
            "records": train_records,
            "record_indices": np.arange(12, dtype=np.int64),
            "hidden": train_hidden,
            "layers": layers,
        },
        cfg.VAL_SPLIT: {
            "name": cfg.VAL_SPLIT,
            "records": val_records,
            "record_indices": np.arange(8, dtype=np.int64),
            "hidden": val_hidden,
            "layers": layers,
        },
    }
    result = sw.compute_val_curve(
        datasets,
        _SimpleTokenizer(),
        bootstrap_reps=20,
        include_cv=True,
        include_mlp=False,
        include_permutations=True,
        progress=lambda _message: None,
    )
    assert len(result["layers"]) == 4
    assert result["candidate_1"]["layer"] in layers
    assert result["p2_L_star"]["layer"] in cfg.P2_INTERVENTION_LAYER_DOMAIN
    assert set(result["controls"]) == set(cfg.CONTROL_MODEL_NAMES)
    assert result["best_nuisance_model"] in cfg.NUISANCE_MODEL_NAMES
    assert "planning_mde" not in result
    assert result["emergence_band"]["layers"]
    paths = sw.write_curve_outputs(result, tmp_path / "out")
    assert paths["curve_json"].is_file()
    assert paths["curve_md"].is_file()
    assert paths["curve_probes_meta"]["layers"] == layers
