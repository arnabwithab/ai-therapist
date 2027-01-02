import builtins
import json

import numpy as np
import pytest

from src.crisis import phase5_config as p5
from src.crisis.phase5_io import Phase5IO, Phase5IOError


@pytest.fixture
def io(tmp_path):
    io = Phase5IO.fixture(tmp_path)
    io.processed_dir.mkdir(parents=True)
    for name in ("cradle_train", "cradle_val", "cradle_test", "icon_test", "probes", "icon_val"):
        (io.processed_dir / f"{name}.jsonl").write_text(
            json.dumps({"id": f"{name}-1", "label": 1, "conversation": [], "meta": {}}) + "\n"
        )
    io.inputs_dir.mkdir(parents=True)
    (io.inputs_dir / "cradle_test_inputs.jsonl").write_text('{"id": "x"}\n')
    (io.inputs_dir / "cradle_val_all_inputs.jsonl").write_text('{"id": "v"}\n')
    return io


@pytest.mark.parametrize("purpose", ["dev", "context", "locked_eval_prelabel"])
def test_label_files_refused_outside_label_purposes(io, purpose):
    for name in ("cradle_test", "icon_test", "probes"):
        with pytest.raises(Phase5IOError):
            io.read_jsonl(io.label_path(name), purpose)


def test_dev_refuses_label_free_test_inputs_but_not_by_substring(io):
    with pytest.raises(Phase5IOError):
        io.read_jsonl(io.inputs_dir / "cradle_test_inputs.jsonl", "dev")
    assert io.read_jsonl(io.inputs_dir / "cradle_val_all_inputs.jsonl", "dev") == [{"id": "v"}]
    assert io.read_jsonl(io.source_path("cradle_val"), "dev")[0]["id"] == "cradle_val-1"
    # prelabel may read label-free test inputs (exact-path allowlist, no substring collision)
    assert io.read_jsonl(io.inputs_dir / "cradle_test_inputs.jsonl", "locked_eval_prelabel")


def test_prelock_copy_whitelists_fields(io):
    rows = list(io.iter_jsonl_fields(io.label_path("cradle_test"), ("id", "conversation")))
    assert rows == [{"id": "cradle_test-1", "conversation": []}]


def test_locked_eval_labels_only_label_files(io):
    with pytest.raises(Phase5IOError):
        io.check_read_path(io.source_path("cradle_val"), "locked_eval_labels")
    assert io.check_read_path(io.label_path("probes"), "locked_eval_labels")


def test_paths_outside_allowlist_refused(io, tmp_path):
    other = tmp_path / "elsewhere.json"
    other.write_text("{}")
    for purpose in ("dev", "locked_eval_prelabel", "prelock_label_free_copy"):
        with pytest.raises(Phase5IOError):
            io.read_json(other, purpose)
    with pytest.raises(Phase5IOError):
        io.write_json(other, {})
    with pytest.raises(Phase5IOError):
        io.read_json(other, "bogus")


def test_reads_use_bare_open_spy(io, monkeypatch):
    seen = []
    real_open = builtins.open

    def spy(file, *a, **k):
        seen.append(str(file))
        return real_open(file, *a, **k)

    monkeypatch.setattr(builtins, "open", spy)
    io.read_jsonl(io.source_path("cradle_train"), "dev")
    assert any(s.endswith("cradle_train.jsonl") for s in seen)


def test_atomic_writes_and_npz_roundtrip(io):
    path = io.policy_dir / "x.json"
    io.write_json(path, {"a": np.float64(1.0)})
    assert io.read_json(path, "dev") == {"a": 1.0}
    with pytest.raises(ValueError):
        io.write_json(path, {"a": float("nan")})
    io.write_npz(io.features_dir / "f.npz", {"a": np.arange(3)})
    assert io.load_npz(io.features_dir / "f.npz", "dev")["a"].tolist() == [0, 1, 2]
    io.write_jsonl(io.inputs_dir / "r.jsonl", [{"b": 1}, {"b": 2}])
    assert io.read_jsonl(io.inputs_dir / "r.jsonl", "dev") == [{"b": 1}, {"b": 2}]


def test_label_gateway_requires_durable_event(io):
    lock = {"synthetic": True}
    reg = p5.TokenRegistry(synthetic=True)
    tok = reg.issue(lock, "h", "att")
    manifest = io.locked_dir / "predictions_checkpoint_manifest.json"
    io.write_json(manifest, {"x": 1})
    msha = p5.sha256_file(manifest)
    kwargs = {
        "token": tok,
        "registry": reg,
        "lock": lock,
        "attempt_id": "att",
        "predictions_manifest_path": manifest,
        "predictions_manifest_sha": msha,
    }
    with pytest.raises(Phase5IOError):
        io.open_label_jsonl("cradle_test", **kwargs)
    p5.append_attempt_event(
        io.attempts_path,
        {"event": "labels_opened", "attempt_id": "att", "predictions_manifest_sha256": msha},
    )
    rows, sha = io.open_label_jsonl("cradle_test", **kwargs)
    assert rows[0]["label"] == 1 and len(sha) == 64
    with pytest.raises(Phase5IOError):
        io.open_label_jsonl("cradle_test", **{**kwargs, "predictions_manifest_sha": "0" * 64})
    io.attempts_path.write_text("")
    with pytest.raises(Phase5IOError):
        io.open_label_jsonl("cradle_test", **kwargs)
    real_reg = p5.TokenRegistry(synthetic=False)
    with pytest.raises(p5.Phase5LockError):
        io.open_label_jsonl("cradle_test", **{**kwargs, "registry": real_reg})
