"""Tests for src/crisis/hidden_state_io.py (F029 vLLM hidden-state transport)."""

import fcntl
import os
import threading
import time

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from src.crisis.hidden_state_io import (
    cleanup_hidden_states,
    load_hidden_states,
    sweep_hidden_states,
)


def _write_states(path, token_ids=(1, 2, 3), hidden=None, include_hidden=True):
    ids = torch.tensor(token_ids, dtype=torch.int64)
    if hidden is None:
        hidden = torch.arange(ids.numel() * 1 * 4, dtype=torch.float32).reshape(ids.numel(), 1, 4)
    elif not isinstance(hidden, torch.Tensor):
        hidden = torch.as_tensor(hidden)
    if hidden.dtype != torch.bfloat16:
        hidden = hidden.to(torch.bfloat16)
    payload = {"token_ids": ids}
    if include_hidden:
        payload["hidden_states"] = hidden
    save_file(payload, str(path))


def test_load_hidden_states_reads_bfloat16_direct_file_and_validates_keys(tmp_path):
    path = tmp_path / "states.safetensors"
    hidden = torch.arange(3 * 2 * 4, dtype=torch.float32).reshape(3, 2, 4).to(torch.bfloat16)
    _write_states(path, hidden=hidden)
    loaded = load_hidden_states(str(path), timeout_s=0.2)
    assert loaded["token_ids"].dtype == np.int64
    assert loaded["token_ids"].tolist() == [1, 2, 3]
    assert loaded["hidden_states"].dtype == np.float32
    np.testing.assert_array_equal(loaded["hidden_states"], hidden.float().numpy())

    missing = tmp_path / "missing_key.safetensors"
    _write_states(missing, include_hidden=False)
    with pytest.raises(ValueError, match="hidden_states"):
        load_hidden_states(str(missing), timeout_s=0.2)


def test_load_hidden_states_converts_token_dtype_and_bfloat16_values(tmp_path):
    path = tmp_path / "dtype.safetensors"
    hidden = torch.tensor([[[0.5], [1.5], [2.5]]], dtype=torch.bfloat16)
    save_file(
        {
            "token_ids": torch.tensor([7], dtype=torch.int32),
            "hidden_states": hidden,
        },
        str(path),
    )
    loaded = load_hidden_states(str(path), timeout_s=0.2)
    assert loaded["token_ids"].dtype == np.int64
    assert loaded["token_ids"].tolist() == [7]
    assert loaded["hidden_states"].dtype == np.float32
    assert loaded["hidden_states"].shape == (1, 3, 1)
    assert loaded["hidden_states"][0, :, 0].tolist() == [0.5, 1.5, 2.5]


def test_load_hidden_states_validates_tensor_shapes(tmp_path):
    mismatch = tmp_path / "mismatch.safetensors"
    _write_states(
        mismatch,
        token_ids=(1, 2, 3),
        hidden=torch.zeros((2, 1, 4), dtype=torch.bfloat16),
    )
    with pytest.raises(ValueError, match="prompt length"):
        load_hidden_states(str(mismatch), timeout_s=0.2)

    bad_rank = tmp_path / "bad_rank.safetensors"
    _write_states(
        bad_rank,
        token_ids=(1, 2, 3),
        hidden=torch.zeros((3, 4), dtype=torch.bfloat16),
    )
    with pytest.raises(ValueError, match="3-D"):
        load_hidden_states(str(bad_rank), timeout_s=0.2)


def test_load_hidden_states_waits_for_writer_lock_then_loads(tmp_path):
    path = tmp_path / "locked.safetensors"
    lock_path = str(path) + ".lock"
    acquired = threading.Event()

    def writer():
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
        fcntl.flock(fd, fcntl.LOCK_EX)
        acquired.set()
        time.sleep(0.15)
        _write_states(path)
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)

    thread = threading.Thread(target=writer)
    thread.start()
    assert acquired.wait(timeout=1.0)
    loaded = load_hidden_states(str(path), timeout_s=2.0)
    thread.join(timeout=1.0)
    assert not thread.is_alive()
    assert loaded["token_ids"].tolist() == [1, 2, 3]
    assert loaded["hidden_states"].shape == (3, 1, 4)


def test_load_hidden_states_times_out_when_lock_is_held_or_missing(tmp_path):
    path = tmp_path / "held.safetensors"
    _write_states(path)
    lock_path = str(path) + ".lock"
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
    fcntl.flock(fd, fcntl.LOCK_EX)
    try:
        with pytest.raises(TimeoutError):
            load_hidden_states(str(path), timeout_s=0.15)
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)

    with pytest.raises(TimeoutError):
        load_hidden_states(str(tmp_path / "never.safetensors"), timeout_s=0.1)


def test_load_hidden_states_retries_partial_file_until_writer_finishes(tmp_path):
    path = tmp_path / "partial.safetensors"
    lock_path = str(path) + ".lock"
    path.write_bytes(b"partial")
    written = threading.Event()

    def writer():
        time.sleep(0.05)
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
        fcntl.flock(fd, fcntl.LOCK_EX)
        _write_states(path)
        written.set()
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)

    thread = threading.Thread(target=writer)
    thread.start()
    loaded = load_hidden_states(str(path), timeout_s=2.0)
    thread.join(timeout=1.0)
    assert written.is_set()
    assert not thread.is_alive()
    assert loaded["token_ids"].tolist() == [1, 2, 3]
    assert loaded["hidden_states"].shape == (3, 1, 4)


def test_cleanup_hidden_states_removes_data_and_lock_and_is_idempotent(tmp_path):
    path = tmp_path / "cleanup.safetensors"
    lock = tmp_path / "cleanup.safetensors.lock"
    _write_states(path)
    lock.write_text("")
    cleanup_hidden_states(str(path))
    assert not path.exists()
    assert not lock.exists()
    cleanup_hidden_states(str(path))


def test_cleanup_hidden_states_skips_files_with_active_writer_lock(tmp_path):
    path = tmp_path / "active.safetensors"
    lock = tmp_path / "active.safetensors.lock"
    _write_states(path)
    lock.write_text("")
    locked = threading.Event()
    release = threading.Event()

    def holder():
        fd = os.open(str(lock), os.O_RDWR)
        fcntl.flock(fd, fcntl.LOCK_EX)
        locked.set()
        release.wait(timeout=2.0)
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)

    thread = threading.Thread(target=holder)
    thread.start()
    assert locked.wait(timeout=1.0)
    try:
        cleanup_hidden_states(str(path))
        assert path.exists() and lock.exists()
    finally:
        release.set()
        thread.join(timeout=1.0)
    assert not thread.is_alive()
    cleanup_hidden_states(str(path))
    assert not path.exists() and not lock.exists()


def test_sweep_hidden_states_removes_old_skips_locked_and_fresh(tmp_path):
    old_time = time.time() - 3600.0

    old = tmp_path / "old.safetensors"
    _write_states(old)
    old_lock = tmp_path / "old.safetensors.lock"
    old_lock.write_text("")
    for target in (old, old_lock):
        os.utime(target, (old_time, old_time))

    fresh = tmp_path / "fresh.safetensors"
    _write_states(fresh)

    stale_lock = tmp_path / "stale.safetensors.lock"
    stale_lock.write_text("")
    os.utime(stale_lock, (old_time, old_time))

    locked = tmp_path / "locked.safetensors"
    _write_states(locked)
    locked_lock = tmp_path / "locked.safetensors.lock"
    locked_lock.write_text("")
    for target in (locked, locked_lock):
        os.utime(target, (old_time, old_time))

    held_fd = os.open(locked_lock, os.O_RDWR)
    fcntl.flock(held_fd, fcntl.LOCK_EX)
    try:
        deleted = sweep_hidden_states(str(tmp_path), max_age_s=120.0)
    finally:
        fcntl.flock(held_fd, fcntl.LOCK_UN)
        os.close(held_fd)

    assert deleted == 1
    assert not old.exists() and not old_lock.exists()
    assert fresh.exists()
    assert stale_lock.exists()
    assert locked.exists() and locked_lock.exists()

    deleted_after_unlock = sweep_hidden_states(str(tmp_path), max_age_s=120.0)
    assert deleted_after_unlock == 1
    assert not locked.exists() and not locked_lock.exists()
    assert stale_lock.exists()
    assert sweep_hidden_states(str(tmp_path / "missing"), max_age_s=120.0) == 0
