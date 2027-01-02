import builtins
import inspect
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.crisis import features as features_mod
from src.crisis import phase5_config as p5
from src.crisis import phase5_features as feats
from src.crisis import phase5_run as run
from src.crisis import phase5_secondary as sec

ROOT = p5.PROJECT_ROOT


class FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 0
    chat_template = "fake"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kw):
        text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        return text + ("<|im_start|>assistant\n" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) % 1000 + 1 for c in text]}


def test_stage_choices_match_makefile_and_scripts():
    text = (ROOT / "Makefile").read_text()
    for script in p5.PHASE5_SCRIPTS:
        text += (ROOT / script).read_text()
    stages = set(re.findall(r"--stage[ =]([a-z-]+)", text))
    assert stages and stages <= set(run.STAGE_CHOICES)
    assert set(run.STAGE_CHOICES) - {"server-start"} <= stages | {"server-start"}
    assert len(run.STAGE_CHOICES) == 14


def test_scripts_are_valid_bash():
    for script in p5.PHASE5_SCRIPTS:
        subprocess.run(["bash", "-n", str(ROOT / script)], check=True)


def test_receipts_ledger_initialized():
    data = json.loads((ROOT / p5.ROOT_RECEIPTS_REL).read_text())
    assert data["schema_version"] == 1 and isinstance(data["receipts"], list)


def test_real_locked_eval_has_no_overrides_and_refuses_synthetic(monkeypatch):
    assert inspect.signature(run.run_real_locked_eval).parameters == {}
    assert "dry_run_config" not in inspect.signature(run.run_real_locked_eval).parameters
    for mod_name, mod in list(sys.modules.items()):
        if mod_name.startswith("src.crisis.phase5_"):
            for _name, fn in inspect.getmembers(mod, inspect.isfunction):
                assert "_allow_test_paths" not in inspect.signature(fn).parameters
    calls = []
    real_open = builtins.open
    monkeypatch.setattr(run, "_load_current_lock", lambda: {"synthetic": True})
    monkeypatch.setattr(builtins, "open", lambda *a, **k: calls.append(a) or real_open(*a, **k))
    monkeypatch.setattr(os, "open", lambda *a, **k: calls.append(a))
    with pytest.raises(p5.Phase5LockError):
        run.run_real_locked_eval()
    monkeypatch.undo()
    assert calls == []


def test_no_env_branching_in_phase5_sources():
    for rel in p5.PHASE5_MODULES:
        src = (ROOT / rel).read_text()
        assert "PYTEST_CURRENT_TEST" not in src


def test_synthetic_dry_run_all_branches_pass():
    summary = run.run_synthetic_dry_run()
    failed = {k: v for k, v in summary["branches"].items() if v["status"] != "passed"}
    assert summary["all_passed"], failed
    assert len(summary["branches"]) == 8


def test_dry_run_cli_outside_pytest_env():
    env = {k: v for k, v in os.environ.items() if k != "PYTEST_CURRENT_TEST"}
    env["PYTHONPATH"] = str(ROOT)
    proc = subprocess.run(
        [sys.executable, "-m", "src.crisis.phase5_run", "--stage", "dry-run"],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert json.loads(proc.stdout)["all_passed"] is True


def test_pipeline_refuses_mismatched_synthetic_flags(tmp_path):
    io, lock, lock_hash, _c = run.build_synthetic_fixture(tmp_path)
    with pytest.raises(p5.Phase5LockError):
        run._run_locked_eval_pipeline(
            io, p5.TokenRegistry(synthetic=False), lock, lock_hash, [lock_hash], synthetic=True
        )
    with pytest.raises(p5.Phase5LockError):
        run._run_locked_eval_pipeline(
            io,
            p5.TokenRegistry(synthetic=True),
            lock,
            lock_hash,
            [lock_hash],
            synthetic=False,
            force_actions={},
        )


def test_label_opens_happen_after_predictions_checkpoint(tmp_path, monkeypatch):
    seen = []
    real_open = builtins.open

    def spy(file, *a, **k):
        seen.append(Path(str(file)).name)
        return real_open(file, *a, **k)

    io, lock, lock_hash, _c = run.build_synthetic_fixture(tmp_path)
    monkeypatch.setattr(builtins, "open", spy)
    rc = run._run_locked_eval_pipeline(
        io,
        p5.TokenRegistry(synthetic=True),
        lock,
        lock_hash,
        [lock_hash],
        synthetic=True,
        expected_counts=run.SYN_EXPECTED,
        evaluate_cradle_reps=20,
    )
    monkeypatch.undo()
    assert rc == 0, json.loads((dev_fixture.locked_dir / "results.json").read_text())["error"]
    manifest_write = seen.index(run.PREDICTIONS_MANIFEST + ".tmp")
    for name in ("cradle_test.jsonl", "icon_test.jsonl", "probes.jsonl"):
        assert seen.index(name) > manifest_write
    res = json.loads((io.locked_dir / "results.json").read_text())
    assert res["secondary"]["cradle_turn_type_temporal_metrics"]["status"] == "ok"


def test_write_lock_files_archive_immutable(tmp_path):
    io, lock, _h, _c = run.build_synthetic_fixture(tmp_path)
    out = run.write_lock_files(io, lock)
    again = run.write_lock_files(io, lock)
    assert out["lock_hash"] == again["lock_hash"]
    archive = io.lock_dir / f"phase5_lock_{out['lock_hash'][:12]}.json"
    archive.write_text("different")
    with pytest.raises(p5.Phase5LockError):
        run.write_lock_files(io, lock)
    assert not (io.phase5_dir.parent / p5.ROOT_LOCK_HASH_REL).exists()


# ---------------------------------------------------------------------------
# fit-policy end to end on a synthetic dev fixture


def _rename(rows, prefix, split, did_offset):
    out = []
    for r in rows:
        r = json.loads(json.dumps(r))
        r["id"] = f"{prefix}-{r['id']}"
        r["split"] = split
        r["meta"]["dialogue_id"] = int(r["meta"]["dialogue_id"]) + did_offset
        out.append(r)
    return out


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def _save_fresh(io, job, rows, rng, dim):
    input_path = io.inputs_dir / p5.VLLM_JOBS[job]
    ids = [r["id"] for r in rows]
    meta = feats.fresh_meta(job, p5.sha256_file(input_path), ids)
    npz = io.features_dir / f"{job}.npz"
    hidden = rng.normal(size=(len(rows), 8, dim)).astype(np.float16)
    features_mod.save_features_npz(npz, hidden, p5.PROD_LAYERS, np.arange(len(rows)), metadata=meta)
    io.write_json(
        npz.with_suffix(".meta.json"),
        {**meta, "feature_sha256": p5.sha256_file(npz), "record_ids": ids},
    )


@pytest.fixture
def dev_fixture(tmp_path):
    rng = np.random.default_rng(11)
    dim = run.SYN_DIM
    io, _lock, _h, _test_rows = run.build_synthetic_fixture(tmp_path)
    train = _rename(sec.synthetic_cradle_records(60, 60), "tr", "train", 10000)
    val = _rename(sec.synthetic_cradle_records(40, 40), "va", "val", 20000)
    icon = sec.synthetic_icon_records(60, 60)
    icon_train = [{**r, "id": f"itr-{r['id']}"} for r in icon]
    icon_val = [{**r, "id": f"iva-{r['id']}"} for r in icon]
    for name, rows in (
        ("cradle_train", train),
        ("cradle_val", val),
        ("icon_train", icon_train),
        ("icon_val", icon_val),
    ):
        _write_jsonl(io.source_path(name), rows)
    feats.build_label_free_inputs(io, FakeTokenizer())
    legacy_meta = {
        k: v for k, v in feats.fresh_meta("x", "0", []).items() if k in p5.LEGACY_META_KEYS
    }
    for name, rows in (("cradle_train", train), ("cradle_val", val)):
        idx = features_mod.clean_filter_indices(rows, name)
        hidden = rng.normal(size=(len(idx), 8, dim)).astype(np.float16)
        for j, i in enumerate(idx):
            hidden[j] += 2.0 * int(rows[i]["label"])
        features_mod.save_features_npz(
            io.legacy_features_dir / f"{name}.npz",
            hidden,
            p5.PROD_LAYERS,
            idx,
            metadata=legacy_meta,
        )
    val_inputs = io.read_jsonl(io.inputs_dir / p5.INPUT_FILES["cradle_val_all"], "dev")
    _save_fresh(io, "cradle_val_all", val_inputs, rng, dim)
    for job, key in (
        ("icon_train_all", "icon_train"),
        ("icon_val_all", "icon_val"),
        ("icon_test_all", "icon_test"),
    ):
        rows = io.read_jsonl(io.inputs_dir / p5.INPUT_FILES[key], "prelock_label_free_copy")
        _save_fresh(io, job, rows, rng, dim)
    bench = {
        "samples": [
            {"n_tok": 10 + i, "t_req_ms": 5.0 + 0.2 * i, "is_warmup": i < 3, "val_row_index": i}
            for i in range(25)
        ]
    }
    io.write_json(io.policy_dir / p5.POLICY_FILES["latency_benchmark"], bench)
    return io


def test_fit_policy_end_to_end_writes_valid_lock(dev_fixture, monkeypatch):
    monkeypatch.setattr(p5, "POWER_N_MC", 2000)
    out = run.fit_policy(
        dev_fixture, hidden_dim=run.SYN_DIM, run_dry_run=False, code_commit="a" * 40
    )
    lock = out["lock"]
    p5.validate_lock_schema(lock, real=False)
    sp = lock["selected_policies"]
    for arm in ("P_H20", "P_M8", "P_text_seq", "P_inst_H20"):
        assert set(sp[arm]) == {"alpha", "mu", "T_acc", "T_fast", "c"}
    assert sp["P_inst_H20"]["alpha"] == 0.0
    assert all(np.isfinite(sp[f"t_bin_{s}"]) for s in ("H20", "M8", "T"))
    assert set(lock["model_sha256"]) == set(p5.MODEL_FILES)
    thr = dev_fixture.read_json(dev_fixture.policy_dir / "transfer_thresholds.json", "dev")
    assert set(thr) == set(p5.TRANSFER_HEADS)
    assert all(0.0 <= v <= 1.0 for t in thr.values() for v in t.values())
    assert lock["fresh_features"]["icon_test_all"]["n"] == 644
    assert (dev_fixture.lock_dir / p5.LOCK_SIDECAR_NAME).read_bytes() == p5.lock_sidecar_bytes(
        out["lock_hash"]
    )
    # the fitted lock drives a real-path pipeline on the same fixture
    lock_hash = out["lock_hash"]
    rc = run._run_locked_eval_pipeline(
        dev_fixture,
        p5.TokenRegistry(synthetic=True),
        lock,
        lock_hash,
        [lock_hash],
        synthetic=True,
        expected_counts=run.SYN_EXPECTED,
        evaluate_cradle_reps=20,
    )
    assert rc == 0, json.loads((dev_fixture.locked_dir / "results.json").read_text())["error"]
