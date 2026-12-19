"""Lock-synchronized vLLM hidden-state files for F029 extraction.

vLLM's ExampleHiddenStatesConnector holds LOCK_EX on `<path>.lock` while it
writes `<path>.safetensors` asynchronously after the completion response
returns. Readers wait for a shared lock, then load and clean up. The saved
`hidden_states` tensor is bfloat16, so loading uses torch with lazy imports.
"""

import fcntl
import os
import time

from safetensors import SafetensorError

_REQUIRED_KEYS = ("token_ids", "hidden_states")
_POLL_INTERVAL_S = 0.01
_TRANSIENT_LOAD_ERRORS = (OSError, SafetensorError)


def _validate_shapes(token_ids, hidden_states, path):
    if token_ids.ndim != 1:
        raise ValueError(
            f"hidden states file {path}: token_ids must be 1-D, got shape {token_ids.shape}"
        )
    if hidden_states.ndim != 3:
        raise ValueError(
            f"hidden states file {path}: hidden_states must be 3-D "
            f"(prompt_len, num_layers, hidden), got shape {hidden_states.shape}"
        )
    if hidden_states.shape[0] != token_ids.shape[0]:
        raise ValueError(
            f"hidden states file {path}: hidden_states prompt length "
            f"{hidden_states.shape[0]} != token_ids length {token_ids.shape[0]}"
        )
    if hidden_states.shape[1] < 1 or hidden_states.shape[2] < 1:
        raise ValueError(
            f"hidden states file {path}: hidden_states must have non-zero layer "
            f"and hidden dims, got shape {hidden_states.shape}"
        )


def _load_states(path):
    import torch
    from safetensors.torch import load_file

    tensors = load_file(path)
    missing = [key for key in _REQUIRED_KEYS if key not in tensors]
    if missing:
        raise ValueError(f"hidden states file {path} missing keys: {missing}")
    token_ids = tensors["token_ids"].to(torch.int64).cpu().numpy()
    hidden_states = tensors["hidden_states"].float().cpu().numpy()
    _validate_shapes(token_ids, hidden_states, path)
    return {"token_ids": token_ids, "hidden_states": hidden_states}


def load_hidden_states(path: str, timeout_s: float = 30.0) -> dict:
    """Wait for the writer lock to clear, then load and validate the file."""
    path = os.fspath(path)
    lock_path = path + ".lock"
    deadline = time.monotonic() + max(0.0, float(timeout_s))

    while True:
        loaded = None
        if os.path.exists(lock_path):
            try:
                fd = os.open(lock_path, os.O_RDONLY)
            except OSError:
                fd = None
            if fd is not None:
                try:
                    fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
                except OSError:
                    os.close(fd)
                else:
                    try:
                        if os.path.exists(path):
                            try:
                                loaded = _load_states(path)
                            except _TRANSIENT_LOAD_ERRORS:
                                loaded = None
                    finally:
                        fcntl.flock(fd, fcntl.LOCK_UN)
                        os.close(fd)
        elif os.path.exists(path):
            try:
                candidate = _load_states(path)
            except _TRANSIENT_LOAD_ERRORS:
                candidate = None
            # A writer may create its lock while we read an unlocked file.
            if candidate is not None and not os.path.exists(lock_path):
                loaded = candidate

        if loaded is not None:
            return loaded
        if time.monotonic() >= deadline:
            raise TimeoutError(f"timed out waiting for hidden states file: {path}")
        time.sleep(_POLL_INTERVAL_S)


def cleanup_hidden_states(path: str) -> None:
    """Delete the hidden-state file only when no writer holds its lock."""
    path = os.fspath(path)
    lock_path = path + ".lock"
    if os.path.exists(lock_path):
        try:
            fd = os.open(lock_path, os.O_RDWR)
        except FileNotFoundError:
            fd = None
        except OSError:
            return
        if fd is not None:
            try:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError:
                    return
                for candidate in (path, lock_path):
                    try:
                        os.unlink(candidate)
                    except FileNotFoundError:
                        pass
            finally:
                _close_lock(fd)
            return
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass


def _try_exclusive_lock(lock_path):
    try:
        fd = os.open(lock_path, os.O_RDWR)
    except OSError:
        return None
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(fd)
        return None
    return fd


def _close_lock(fd):
    try:
        fcntl.flock(fd, fcntl.LOCK_UN)
    except OSError:
        pass
    os.close(fd)


def sweep_hidden_states(directory: str, max_age_s: float = 120.0) -> int:
    """Delete stale hidden-state files (and stale orphan locks); return count."""
    directory = os.fspath(directory)
    cutoff = time.time() - float(max_age_s)
    try:
        entries = list(os.scandir(directory))
    except OSError:
        return 0

    deleted = 0
    for entry in entries:
        name = entry.name
        try:
            if not entry.is_file(follow_symlinks=False):
                continue
            mtime = entry.stat(follow_symlinks=False).st_mtime
        except OSError:
            continue
        if mtime >= cutoff:
            continue

        elif name.endswith(".safetensors"):
            data_path = os.path.join(directory, name)
            lock_path = data_path + ".lock"
            if os.path.exists(lock_path):
                fd = _try_exclusive_lock(lock_path)
                if fd is None:
                    continue
                try:
                    try:
                        os.unlink(data_path)
                    except FileNotFoundError:
                        pass
                    else:
                        deleted += 1
                    try:
                        os.unlink(lock_path)
                    except FileNotFoundError:
                        pass
                finally:
                    _close_lock(fd)
            else:
                try:
                    os.unlink(data_path)
                except FileNotFoundError:
                    pass
                else:
                    deleted += 1
    return deleted
