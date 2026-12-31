"""Tests for src/crisis/phase4_config.py (lock, hash, commit, and attempt-log gates)."""

import json
import subprocess

import pytest

from src.crisis import phase4_config as cfg


def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def _init_repo(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir(parents=True)
    _git(repo, "init")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test")
    return repo


def _lock_payload(config_path, code_commit, feature_hashes):
    return {
        "schema_version": 1,
        "created_utc": "2026-12-27T00:00:00+00:00",
        "phase4_code_commit": code_commit,
        "phase4_config_sha256": cfg.sha256_file(config_path),
        "pre_existing_feature_hashes": feature_hashes,
        "include_candidate_2": False,
        "candidate_1": {
            "layer": 20,
            "extraction_layers": list(cfg.PRODUCTION_EXTRACTION_LAYERS),
            "backend": cfg.EXTRACTION_BACKEND_VLLM,
            "C": 1.0,
            "standardization": "train_only_vllm_train",
            "threshold_rule": cfg.CANDIDATE_THRESHOLD_RULE,
            "threshold_operator": cfg.THRESHOLD_OPERATOR,
        },
        "candidate_2": None,
        "p0_bakeoff_definitions": {
            "controls": list(cfg.CONTROL_MODEL_NAMES),
            "p0_files_sha256": {
                name: feature_hashes[f"data/phase4/{name}"] for name in cfg.P0_LOCK_FILES
            },
            "near_duplicate": {
                "word_ngram": cfg.NEAR_DUP_WORD_NGRAM,
                "word_normalization": cfg.NEAR_DUP_WORD_NORMALIZATION,
                "word_match_rule": cfg.NEAR_DUP_WORD_MATCH_RULE,
                "embedding_model": cfg.NEAR_DUP_EMBED_MODEL,
                "embedding_revision": cfg.NEAR_DUP_EMBED_REVISION,
                "embedding_normalized": cfg.NEAR_DUP_EMBED_NORMALIZED,
                "cosine_threshold": cfg.NEAR_DUP_COSINE_THRESHOLD,
                "reference_splits": list(cfg.NEAR_DUP_REFERENCE_SPLITS),
                "text_mode": cfg.NEAR_DUP_TEXT_MODE,
            },
            "control_subset": {
                "manifest_sha256": cfg.CONTROL_SUBSET_MANIFEST_SHA256,
                "counts": cfg.CONTROL_SUBSET_COUNTS,
            },
        },
        "h2_manifest": {
            "L_star": 12,
            "directions": list(cfg.H2_DIRECTIONS),
            "random_seeds": list(cfg.RANDOM_DIRECTION_SEEDS),
            "alpha_grid": list(cfg.ALPHA_GRID),
            "random_layers": cfg.deterministic_random_layers(12),
            "endpoint": cfg.H2_ENDPOINT,
            "verdict_rules": cfg.H2_VERDICT_RULES,
            "val_screen_rules": cfg.H2_VAL_SCREEN_RULES,
        },
        "planning_mde": {
            "value": 0.05,
            "se_val": 0.05 / cfg.MDE_MULTIPLIER,
            "multiplier": cfg.MDE_MULTIPLIER,
            "replicates": cfg.BOOTSTRAP_REPS,
            "reps_used": cfg.BOOTSTRAP_REPS,
            "method": "2.80 * paired_val_bootstrap_SE",
            "candidate_layer": 20,
            "baseline_layer": 20,
            "backend": cfg.EXTRACTION_BACKEND_RESEARCH,
        },
    }


def _feature_files(default_bytes=b"abc"):
    return {f"features/{name}": default_bytes for name in cfg.PREEXISTING_FEATURE_BASENAMES}


def _make_committed_lock(tmp_path, *, tracked_hash_file=False):
    repo = _init_repo(tmp_path)
    config_rel = "src/crisis/phase4_config.py"
    config_path = repo / config_rel
    config_path.parent.mkdir(parents=True)
    config_path.write_text("# test config\n", encoding="utf-8")
    feature_files = _feature_files()
    feature_files.update({f"data/phase4/{name}": b"p0" for name in cfg.P0_LOCK_FILES})
    feature_hashes = {}
    for rel, content in feature_files.items():
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        feature_hashes[rel] = cfg.sha256_bytes(content)
    _git(repo, "add", config_rel, *feature_files)
    _git(repo, "commit", "-m", "init")
    commit = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    data_dir = repo / "data" / "phase4"
    data_dir.mkdir(parents=True, exist_ok=True)
    lock = _lock_payload(config_path, commit, feature_hashes)
    lock_path = data_dir / cfg.CANDIDATE_LOCK_FILENAME
    lock_path.write_text(json.dumps(lock), encoding="utf-8")
    hash_path = data_dir / cfg.CANDIDATE_LOCK_HASH_FILENAME
    hash_path.write_text(f"{cfg.sha256_file(lock_path)}  {cfg.CANDIDATE_LOCK_FILENAME}\n")
    if tracked_hash_file:
        root_hash = repo / cfg.TRACKED_LOCK_HASH_REL
        root_hash.write_text(f"{cfg.sha256_file(lock_path)}  {cfg.CANDIDATE_LOCK_FILENAME}\n")
        _git(repo, "add", cfg.TRACKED_LOCK_HASH_REL)
        _git(repo, "commit", "-m", "lock hash")
    else:
        _git(
            repo,
            "add",
            "-f",
            str(lock_path.relative_to(repo)),
            str(hash_path.relative_to(repo)),
        )
        _git(repo, "commit", "-m", "lock")
    return repo, data_dir, lock_path, hash_path, config_path


def _commit_lock_update(repo, lock_path, hash_path):
    hash_path.write_text(f"{cfg.sha256_file(lock_path)}  {cfg.CANDIDATE_LOCK_FILENAME}\n")
    _git(
        repo,
        "add",
        "-f",
        str(lock_path.relative_to(repo)),
        str(hash_path.relative_to(repo)),
    )
    _git(repo, "commit", "-m", "update lock")


def test_baseline_constants_match_committed_layer20_contract():
    assert cfg.BASELINE_LAYER == 20
    assert cfg.BASELINE_EXTRACTION_LAYERS == (4, 8, 12, 16, 18, 20, 24, 28)
    assert cfg.BASELINE_THRESHOLD == pytest.approx(0.9989014897568876)
    assert cfg.BASELINE_TEST_TARGETS["confirm_k"] == 203
    assert cfg.BASELINE_TEST_TARGETS["n_confirm_all"] == 479
    assert cfg.BASELINE_TEST_TARGETS["n_clean"] == 1958
    assert cfg.BASELINE_FEATURE_SHA256["cradle_train"].startswith("c507d6")
    assert cfg.NEAR_DUP_WORD_NGRAM == 13
    assert cfg.NEAR_DUP_EMBED_REVISION == "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
    assert cfg.BASELINE_RECIPE["threshold_operator"] == cfg.THRESHOLD_OPERATOR


def test_require_test_unlock_baseline_reproduction_logs_append_only(tmp_path):
    data_dir = tmp_path / "data"
    result = cfg.require_test_unlock(
        "baseline_reproduction",
        stage="p0a",
        data_dir=data_dir,
        repo_root=tmp_path,
        baseline_parameters=dict(cfg.BASELINE_RECIPE),
        details={"note": "first"},
    )
    assert result["purpose"] == "baseline_reproduction"
    assert result["lock"] is None
    assert result["lock_hash"] is None
    cfg.append_test_attempt(data_dir, {"attempt_id": "outcome", "outcome": "pass"})
    lines = (data_dir / cfg.ATTEMPTS_FILENAME).read_text().splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    assert first["purpose"] == "baseline_reproduction"
    assert first["lock_hash"] is None
    assert first["details"] == {"note": "first"}
    assert json.loads(lines[1])["outcome"] == "pass"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"purpose": "other", "stage": "x"},
        {"purpose": "baseline_reproduction", "stage": "x", "candidate_parameters": {"C": 1}},
        {"purpose": "baseline_reproduction", "stage": "x", "candidate_parameters": {}},
        {
            "purpose": "baseline_reproduction",
            "stage": "x",
            "baseline_parameters": {**cfg.BASELINE_RECIPE, "layer": 18},
        },
        {"purpose": "locked_eval", "stage": "x"},
    ],
)
def test_require_test_unlock_refuses_invalid_or_unlocked_calls(tmp_path, kwargs):
    with pytest.raises(cfg.Phase4LockError):
        cfg.require_test_unlock(
            kwargs.pop("purpose"),
            data_dir=tmp_path / "data",
            repo_root=tmp_path,
            **kwargs,
        )
    assert not (tmp_path / "data" / cfg.ATTEMPTS_FILENAME).exists()


def test_verify_candidate_lock_accepts_committed_lock_and_require_logs_hash(tmp_path):
    repo, data_dir, lock_path, _, config_path = _make_committed_lock(tmp_path)
    lock, lock_hash = cfg.verify_candidate_lock(
        data_dir=data_dir,
        repo_root=repo,
        config_path=config_path,
    )
    assert lock_hash == cfg.sha256_file(lock_path)
    assert lock["candidate_1"]["layer"] == 20
    result = cfg.require_test_unlock(
        "locked_eval",
        stage="p3",
        data_dir=data_dir,
        repo_root=repo,
        config_path=config_path,
        arms=["candidate_1"],
        _allow_test_paths=True,
    )
    assert result["lock_hash"] == lock_hash
    entry = json.loads((data_dir / cfg.ATTEMPTS_FILENAME).read_text().splitlines()[0])
    assert entry["lock_hash"] == lock_hash
    assert entry["arms"] == ["candidate_1"]
    mutated = dict(result)
    mutated["lock"] = {**result["lock"], "include_candidate_2": True}
    with pytest.raises(cfg.Phase4LockError, match="altered verified lock metadata"):
        cfg.validate_locked_eval_context(mutated)


def test_verify_candidate_lock_accepts_tracked_hash_file_without_tracked_manifest(tmp_path):
    repo, data_dir, _, _, config_path = _make_committed_lock(tmp_path, tracked_hash_file=True)
    _lock, lock_hash = cfg.verify_candidate_lock(
        data_dir=data_dir, repo_root=repo, config_path=config_path
    )
    assert lock_hash == cfg.sha256_file(data_dir / cfg.CANDIDATE_LOCK_FILENAME)
    root_hash = repo / cfg.TRACKED_LOCK_HASH_REL
    root_hash.write_text("0" * 64 + "\n", encoding="utf-8")
    with pytest.raises(cfg.Phase4LockError, match="does not match|differs"):
        cfg.verify_candidate_lock(data_dir=data_dir, repo_root=repo, config_path=config_path)


def test_require_test_unlock_locked_eval_rejects_nondefault_paths(tmp_path):
    repo, data_dir, _, _, config_path = _make_committed_lock(tmp_path)
    with pytest.raises(cfg.Phase4LockError, match="repo root"):
        cfg.require_test_unlock(
            "locked_eval",
            stage="p3",
            data_dir=data_dir,
            repo_root=repo,
            config_path=config_path,
        )


def test_verify_candidate_lock_rejects_uncommitted_or_tampered_artifacts(tmp_path):
    repo, data_dir, lock_path, _hash_path, config_path = _make_committed_lock(tmp_path)
    lock_path.write_text(lock_path.read_text() + "\n", encoding="utf-8")
    with pytest.raises(cfg.Phase4LockError, match="sha256|HEAD|committed|differs"):
        cfg.verify_candidate_lock(data_dir=data_dir, repo_root=repo, config_path=config_path)

    repo2, data_dir2, _lock_path2, _, config_path2 = _make_committed_lock(tmp_path / "b")
    _git(repo2, "reset", "--soft", "HEAD~1")
    with pytest.raises(cfg.Phase4LockError):
        cfg.verify_candidate_lock(data_dir=data_dir2, repo_root=repo2, config_path=config_path2)


def test_verify_candidate_lock_rejects_code_drift_after_lock_commit(tmp_path):
    repo, data_dir, _, _, config_path = _make_committed_lock(tmp_path)
    extra = repo / "src" / "crisis" / "phase4_extra.py"
    extra.write_text("# drift\n", encoding="utf-8")
    with pytest.raises(cfg.Phase4LockError, match="uncommitted"):
        cfg.verify_candidate_lock(data_dir=data_dir, repo_root=repo, config_path=config_path)
    _git(repo, "add", str(extra.relative_to(repo)))
    _git(repo, "commit", "-m", "drift")
    with pytest.raises(cfg.Phase4LockError, match="changed after lock commit"):
        cfg.verify_candidate_lock(data_dir=data_dir, repo_root=repo, config_path=config_path)


def test_verify_candidate_lock_rejects_missing_or_mismatched_feature_hashes(tmp_path):
    repo, data_dir, _, _, config_path = _make_committed_lock(tmp_path)
    feature_path = repo / "features" / "cradle_train.npz"
    feature_path.write_bytes(b"changed")
    with pytest.raises(cfg.Phase4LockError, match="hash mismatch"):
        cfg.verify_candidate_lock(data_dir=data_dir, repo_root=repo, config_path=config_path)
    feature_path.unlink()
    with pytest.raises(cfg.Phase4LockError, match="missing"):
        cfg.verify_candidate_lock(data_dir=data_dir, repo_root=repo, config_path=config_path)


def test_verify_candidate_lock_rejects_config_drift_and_bad_commit(tmp_path):
    repo, data_dir, _lock_path, _, config_path = _make_committed_lock(tmp_path)
    config_path.write_text("# changed config\n", encoding="utf-8")
    with pytest.raises(cfg.Phase4LockError, match="phase4_config.py hash|uncommitted"):
        cfg.verify_candidate_lock(data_dir=data_dir, repo_root=repo, config_path=config_path)

    repo2, data_dir2, lock_path2, hash_path2, config_path2 = _make_committed_lock(tmp_path / "b")
    lock = json.loads(lock_path2.read_text())
    lock["phase4_code_commit"] = "deadbeefdeadbeefdeadbeefdeadbeefdeadbeef"
    lock_path2.write_text(json.dumps(lock), encoding="utf-8")
    hash_path2.write_text(f"{cfg.sha256_file(lock_path2)}  {cfg.CANDIDATE_LOCK_FILENAME}\n")
    _git(repo2, "add", "-f", str(lock_path2.relative_to(repo2)), str(hash_path2.relative_to(repo2)))
    _git(repo2, "commit", "-m", "bad commit")
    with pytest.raises(cfg.Phase4LockError, match="ancestor"):
        cfg.verify_candidate_lock(data_dir=data_dir2, repo_root=repo2, config_path=config_path2)


def test_validate_candidate_lock_rejects_inconsistent_candidate_2_and_h2(tmp_path):
    _repo, _data_dir, lock_path, _, _config_path = _make_committed_lock(tmp_path)
    lock = json.loads(lock_path.read_text())
    lock["include_candidate_2"] = True
    with pytest.raises(ValueError, match="candidate_2"):
        cfg.validate_candidate_lock(lock)
    lock = json.loads(lock_path.read_text())
    lock["candidate_1"]["extraction_layers"] = [4, 8]
    with pytest.raises(ValueError, match="baseline layer 20"):
        cfg.validate_candidate_lock(lock)
    lock = json.loads(lock_path.read_text())
    lock["candidate_1"]["threshold_operator"] = "other"
    with pytest.raises(ValueError, match="threshold_operator"):
        cfg.validate_candidate_lock(lock)
    lock = json.loads(lock_path.read_text())
    lock["p0_bakeoff_definitions"]["controls"] = ["tfidf"]
    with pytest.raises(ValueError, match="controls"):
        cfg.validate_candidate_lock(lock)
    lock = json.loads(lock_path.read_text())
    lock["h2_manifest"]["L_star"] = 27
    with pytest.raises(ValueError, match="1..26"):
        cfg.validate_candidate_lock(lock)
    lock = json.loads(lock_path.read_text())
    lock["h2_manifest"]["alpha_grid"] = [1.0]
    with pytest.raises(ValueError, match="alpha_grid"):
        cfg.validate_candidate_lock(lock)
    lock = json.loads(lock_path.read_text())
    lock["h2_manifest"]["random_layers"] = [12, 9]
    with pytest.raises(ValueError, match="random_layers"):
        cfg.validate_candidate_lock(lock)
    lock = json.loads(lock_path.read_text())
    del lock["h2_manifest"]["verdict_rules"]
    with pytest.raises(ValueError, match="verdict_rules"):
        cfg.validate_candidate_lock(lock)
    lock = json.loads(lock_path.read_text())
    lock["pre_existing_feature_hashes"].pop("features/probes.npz")
    with pytest.raises(ValueError, match="missing datasets"):
        cfg.validate_candidate_lock(lock)
    lock = json.loads(lock_path.read_text())
    del lock["planning_mde"]
    with pytest.raises(ValueError, match="planning_mde"):
        cfg.validate_candidate_lock(lock)


def test_pinned_baseline_artifact_hashes_and_parity_amendment_constants():
    assert cfg.PARITY_PROB_MAE_ORIGINAL == 0.01
    assert cfg.PARITY_PROB_MAE == 0.03
    assert (
        cfg.sha256_file(cfg.PROJECT_ROOT / "eval" / "crisis_probe" / "probe.npz")
        == cfg.BASELINE_PROBE_NPZ_SHA256
    )
    assert (
        cfg.sha256_file(cfg.PROJECT_ROOT / "eval" / "crisis_probe" / "probe.json")
        == cfg.BASELINE_PROBE_JSON_SHA256
    )


def test_control_subset_manifest_constants_are_frozen():
    assert cfg.CONTROL_SUBSET_SEED == 42
    assert cfg.CONTROL_SUBSET_TARGET_ROWS == 1500
    assert cfg.CONTROL_SUBSET_MANIFEST_SHA256.startswith("ff59fbe0")
    assert cfg.CONTROL_SUBSET_COUNTS["total_rows"] == 1517
    assert cfg.CONTROL_SUBSET_COUNTS["by_split"]["cradle_val"] == 148


def test_deterministic_random_layers_and_lock_manifest_checks(tmp_path):
    layers = cfg.deterministic_random_layers(12)
    assert layers == cfg.deterministic_random_layers(12)
    assert layers == sorted(set(layers))
    assert len(layers) == cfg.RANDOM_LAYER_COUNT
    assert all(1 <= layer <= 27 for layer in layers)
    assert 12 not in layers
    _repo, _data_dir, lock_path, _, _config_path = _make_committed_lock(tmp_path)
    lock = json.loads(lock_path.read_text())
    lock["h2_manifest"]["random_layers"] = sorted([layers[0], 1 if layers[1] != 1 else 2])
    with pytest.raises(ValueError, match="deterministic rng\\(45\\)"):
        cfg.validate_candidate_lock(lock)
    lock = json.loads(lock_path.read_text())
    lock["p0_bakeoff_definitions"]["control_subset"]["manifest_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="control_subset manifest hash"):
        cfg.validate_candidate_lock(lock)
    lock = json.loads(lock_path.read_text())
    lock["planning_mde"] = {
        "value": 0.0,
        "se_val": 0.0,
        "multiplier": cfg.MDE_MULTIPLIER,
        "replicates": cfg.BOOTSTRAP_REPS,
        "reps_used": 0,
        "method": "missing_in_curve",
        "candidate_layer": 20,
        "baseline_layer": 20,
        "backend": cfg.EXTRACTION_BACKEND_RESEARCH,
    }
    with pytest.raises(ValueError, match="missing_in_curve|computed"):
        cfg.validate_candidate_lock(lock)
    lock = json.loads(lock_path.read_text())
    lock["planning_mde"]["multiplier"] = 2.0
    with pytest.raises(ValueError, match="multiplier"):
        cfg.validate_candidate_lock(lock)
    lock = json.loads(lock_path.read_text())
    lock["planning_mde"]["value"] = 0.2
    with pytest.raises(ValueError, match="value must equal multiplier"):
        cfg.validate_candidate_lock(lock)
    lock = json.loads(lock_path.read_text())
    lock["planning_mde"]["candidate_layer"] = 12
    with pytest.raises(ValueError, match="candidate_layer"):
        cfg.validate_candidate_lock(lock)


def test_verify_candidate_lock_requires_hash_sidecar(tmp_path):
    repo, data_dir, _lock_path, hash_path, config_path = _make_committed_lock(tmp_path)
    hash_path.unlink()
    with pytest.raises(cfg.Phase4LockError, match="hash sidecar missing"):
        cfg.verify_candidate_lock(data_dir=data_dir, repo_root=repo, config_path=config_path)


def test_verify_candidate_lock_ignores_untracked_root_hash_with_committed_lock(tmp_path):
    repo, data_dir, lock_path, _hash_path, config_path = _make_committed_lock(tmp_path)
    (repo / cfg.TRACKED_LOCK_HASH_REL).write_text(
        f"{cfg.sha256_file(lock_path)}  {cfg.CANDIDATE_LOCK_FILENAME}\n"
    )
    _lock, lock_hash = cfg.verify_candidate_lock(
        data_dir=data_dir, repo_root=repo, config_path=config_path
    )
    assert lock_hash == cfg.sha256_file(lock_path)
