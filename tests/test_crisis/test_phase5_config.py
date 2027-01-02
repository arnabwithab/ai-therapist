import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from src.crisis import phase5_config as p5


def test_constants_pinned():
    assert p5.PROD_LAYERS == [4, 8, 12, 16, 18, 20, 24, 28]
    assert len(p5.ALL_EVAL_ARMS) == 9 and p5.ALL_EVAL_ARMS[0] == "P_H20"
    assert len(p5.PHASE5_MODULES) == 13 and len(p5.CODE_FILES) == 16
    assert p5.Q_BUDGET_DIALOGUE == 8 / 109
    assert p5.VLLM_JOBS["context_vllm"] == "context_prompts.jsonl"
    assert sorted(p5.MODEL_FILES.values()).count("text_T_CRADLE.joblib") == 1
    assert sum(1 for v in p5.MODEL_FILES.values() if v.endswith(".joblib")) == 2


def test_hash_separators_differ():
    ids = ["a", "b"]
    assert p5.record_ids_sha256(ids) == p5.sha256_bytes(json.dumps(ids).encode())
    assert p5.canonical_json({"b": 1, "a": [1, 2]}) == '{"a":[1,2],"b":1}'
    assert p5.canonical_sha256(ids) != p5.record_ids_sha256(ids)


def test_dumps_strict_refuses_nan_and_handles_numpy():
    assert json.loads(p5.dumps_strict({"x": np.float64(1.5), "y": np.int64(2)})) == {
        "x": 1.5,
        "y": 2,
    }
    with pytest.raises(ValueError):
        p5.dumps_strict({"x": float("nan")})
    with pytest.raises(p5.Phase5LockError):
        p5.assert_json_finite({"a": [1.0, float("inf")]})


def test_runtime_versions_uses_scikit_learn_dist_name():
    versions = p5.runtime_versions()
    assert "scikit-learn" in versions and "sklearn" not in versions
    assert versions["scikit-learn"] is not None


def test_attempt_events_append_fsync_and_labels_opened(tmp_path):
    path = tmp_path / "a" / "test_attempts.jsonl"
    p5.append_attempt_event(path, {"event": "start", "lock_hash": "h1"})
    p5.append_attempt_event(path, {"event": "labels_opened", "lock_hash": "h1"})
    events = p5.read_attempt_events(path)
    assert [e["event"] for e in events] == ["start", "labels_opened"]
    assert p5.labels_opened_in(events, ["h1"]) and not p5.labels_opened_in(events, ["h2"])
    with pytest.raises(p5.Phase5LockError):
        p5.attempt_guard(events, [], ["h1"], False)
    p5.attempt_guard(events[:1], [], ["h1"], False)
    receipts = {"schema_version": 1, "receipts": [{"lock_hash": "h9", "labels_opened": True}]}
    with pytest.raises(p5.Phase5LockError):
        p5.attempt_guard([], [receipts], ["h9"], False)
    with pytest.raises(p5.Phase5LockError):
        p5.attempt_guard([], [], ["h9"], True)


def _lock_stub(**kw):
    lock = {
        "schema_version": 1,
        "synthetic": False,
        "plan_sha256": "0" * 64,
        "created_utc": "2027-01-02T00:00:00+00:00",
        "phase5_code_commit": "a" * 40,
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
        "selected_policies": {},
        "pinned_files": {},
        "official_source_sha256": dict(p5.OFFICIAL_TEST_SOURCE_SHA256),
        "official_source_bytes": {},
    }
    lock.update(kw)
    return lock


def test_token_registry_refusals():
    lock = _lock_stub()
    reg = p5.TokenRegistry(synthetic=False)
    tok = reg.issue(lock, "h", "att1")
    reg.validate(tok, lock, attempt_id="att1")
    with pytest.raises(p5.Phase5LockError):
        reg.validate("f" * 64, lock, attempt_id="att1")
    with pytest.raises(p5.Phase5LockError):
        reg.validate(tok, {**lock, "created_utc": "x"}, attempt_id="att1")
    with pytest.raises(p5.Phase5LockError):
        reg.validate(tok, lock, attempt_id="other")
    syn = p5.TokenRegistry(synthetic=True)
    stok = syn.issue(lock, "h", "att1")
    with pytest.raises(p5.Phase5LockError):
        reg.validate(stok, lock, attempt_id="att1")


def test_lock_schema_validation():
    p5.validate_lock_schema(_lock_stub())
    with pytest.raises(p5.Phase5LockError):
        p5.validate_lock_schema(_lock_stub(synthetic=True))
    with pytest.raises(p5.Phase5LockError):
        p5.validate_lock_schema(_lock_stub(code_file_hashes={}))
    with pytest.raises(p5.Phase5LockError):
        p5.validate_lock_schema(_lock_stub(gate_params={"x": float("nan")}))
    with pytest.raises(p5.Phase5LockError):
        p5.validate_lock_schema({"schema_version": 1})


# ---------------------------------------------------------------------------
# git integration: tmp repo + bare origin


def _git(cwd, *args):
    subprocess.run(["git", *args], cwd=str(cwd), check=True, capture_output=True)


def _out(cwd, *args):
    return (
        subprocess.run(["git", *args], cwd=str(cwd), check=True, capture_output=True)
        .stdout.decode()
        .strip()
    )


def _write_lock(lock_dir, lock):
    lock_dir.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(lock, sort_keys=True, indent=2) + "\n").encode()
    h = p5.lock_hash_of_bytes(raw)
    (lock_dir / p5.LOCK_JSON_NAME).write_bytes(raw)
    (lock_dir / f"phase5_lock_{h[:12]}.json").write_bytes(raw)
    (lock_dir / p5.LOCK_SIDECAR_NAME).write_bytes(p5.lock_sidecar_bytes(h))
    return h


@pytest.fixture
def locked_repo(tmp_path):
    origin = tmp_path / "origin.git"
    repo = tmp_path / "repo"
    _git(tmp_path, "init", "--bare", "-b", "main", str(origin))
    _git(tmp_path, "init", "-b", "main", str(repo))
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "t")
    _git(repo, "remote", "add", "origin", str(origin))
    for rel in p5.CODE_FILES + ("pyproject.toml", "uv.lock"):
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"# {rel}\n")
    (repo / p5.ROOT_RECEIPTS_REL).write_text('{"schema_version": 1, "receipts": []}\n')
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "code C")
    commit = _out(repo, "rev-parse", "HEAD")
    lock = _lock_stub(
        phase5_code_commit=commit,
        config_sha256=p5.sha256_file(repo / "src/crisis/phase5_config.py"),
        pyproject_sha256=p5.sha256_file(repo / "pyproject.toml"),
        uv_lock_sha256=p5.sha256_file(repo / "uv.lock"),
        code_file_hashes=p5.code_file_hashes(repo),
    )
    lock_dir = repo / "data" / "crisis" / "phase5" / "lock"
    h = _write_lock(lock_dir, lock)
    (repo / p5.ROOT_LOCK_HASH_REL).write_bytes(p5.lock_sidecar_bytes(h))
    _git(repo, "add", p5.ROOT_LOCK_HASH_REL)
    _git(repo, "commit", "-m", "pin lock", "--", p5.ROOT_LOCK_HASH_REL)
    _git(repo, "tag", "phase5-lock-v1")
    _git(repo, "push", "-q", "origin", "HEAD:main", "refs/tags/phase5-lock-v1")
    return repo, lock_dir, lock, h


def _verify(repo, lock_dir, **kw):
    return p5.verify_phase5_lock(repo, lock_dir, check_runtime=False, **kw)


def test_verify_lock_happy_path_and_later_docs_commit(locked_repo):
    repo, lock_dir, _lock, h = locked_repo
    _lock2, lock_hash, chain = _verify(repo, lock_dir)
    assert lock_hash == h and chain == [h]
    (repo / "docs.md").write_text("later docs\n")
    _git(repo, "add", "docs.md")
    _git(repo, "commit", "-m", "docs H2")
    _verify(repo, lock_dir)  # tag != HEAD passes via ancestry


def test_verify_lock_rejects_code_diff(locked_repo):
    repo, lock_dir, _lock, _h = locked_repo
    (repo / "src/crisis/phase5_policy.py").write_text("# changed\n")
    _git(repo, "commit", "-am", "tamper")
    with pytest.raises(p5.Phase5LockError):
        _verify(repo, lock_dir)


def test_report_resume_exempts_only_report_module(locked_repo):
    repo, lock_dir, _lock, _h = locked_repo
    (repo / p5.REPORT_MODULE).write_text("# report fix\n")
    _git(repo, "commit", "-am", "report fix")
    with pytest.raises(p5.Phase5LockError):
        _verify(repo, lock_dir)
    _verify(repo, lock_dir, mode="report_resume")
    (repo / "src/crisis/phase5_policy.py").write_text("# changed\n")
    _git(repo, "commit", "-am", "policy change")
    with pytest.raises(p5.Phase5LockError):
        _verify(repo, lock_dir, mode="report_resume")


def test_annotated_tag_rejected(tmp_path, locked_repo):
    repo, _lock_dir, lock, _h = locked_repo
    _git(repo, "tag", "-a", "phase5-lock-v2", "-m", "annotated")
    _git(repo, "push", "-q", "origin", "refs/tags/phase5-lock-v2")
    lock2 = {**lock, "lock_tag": "phase5-lock-v2"}
    lock_dir2 = tmp_path / "lock2"
    h2 = _write_lock(lock_dir2, lock2)
    (repo / p5.ROOT_LOCK_HASH_REL).write_bytes(p5.lock_sidecar_bytes(h2))
    with pytest.raises(p5.Phase5LockError):
        _verify(repo, lock_dir2)


def test_root_hash_mismatch_and_sidecar(locked_repo):
    repo, lock_dir, _lock, _h = locked_repo
    (lock_dir / p5.LOCK_SIDECAR_NAME).write_bytes(b"bad\n")
    with pytest.raises(p5.Phase5LockError):
        _verify(repo, lock_dir)


def test_supersession_chain_and_cycle(tmp_path):
    lock_dir = tmp_path / "lock"
    parent = _lock_stub()
    h1 = _write_lock(lock_dir, parent)
    child = _lock_stub(supersedes_lock_hash=h1, lock_tag="phase5-lock-v2")
    h2 = _write_lock(lock_dir, child)
    lock, _raw, lock_hash = p5.load_lock_files(lock_dir)
    assert lock_hash == h2
    assert p5.lock_chain_hashes(lock, lock_hash, lock_dir) == [h2, h1]
    (lock_dir / f"phase5_lock_{h1[:12]}.json").write_text("tampered")
    with pytest.raises(p5.Phase5LockError):
        p5.lock_chain_hashes(lock, lock_hash, lock_dir)
    with pytest.raises(p5.Phase5LockError):
        p5.lock_chain_hashes({"supersedes_lock_hash": h2}, h2, lock_dir)


def test_no_env_branching_in_config_source():
    src = Path(p5.__file__).read_text()
    assert "os.environ" not in src and "PYTEST_CURRENT_TEST" not in src
