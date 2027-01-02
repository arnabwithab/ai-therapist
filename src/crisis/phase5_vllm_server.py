"""Phase 5 crisis vLLM server lifecycle with the NVML-free platform plugin (§15.3 C1/H11).

Idempotent start (reuse a healthy server that serves the expected model, refuse an unknown service
on :8000), pinned adapter snapshot, `setsid` launch with saved PGID, PGID TERM/KILL stop, and a
`torch.cuda.mem_get_info()` GPU-memory check. Every network/process call is injectable.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from src.crisis import phase5_config as p5

PLUGIN_DIST_NAME = "phase5_vllm_platform_plugin-0.0.0.dist-info"
ENTRY_POINT = "phase5_cuda = src.crisis.phase5_vllm_platform_plugin:register"
ADAPTER_DIR_REL = "models/crisis_adapter"
GPU_FREE_MIB = 2000
PORT = 8000
HOST = "127.0.0.1"


class ServerError(RuntimeError):
    """Server lifecycle failure."""


def write_plugin_dist(dist_dir):
    """Write an OOT entry-point dist-info declaring the vLLM platform plugin."""
    info = Path(dist_dir) / PLUGIN_DIST_NAME
    info.mkdir(parents=True, exist_ok=True)
    (info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: phase5-vllm-platform-plugin\nVersion: 0.0.0\n",
        encoding="utf-8",
    )
    (info / "entry_points.txt").write_text(
        f"[vllm.platform_plugins]\n{ENTRY_POINT}\n", encoding="utf-8"
    )
    (info / "top_level.txt").write_text("src\n", encoding="utf-8")
    return info


def _compact(obj):
    return json.dumps(obj, separators=(",", ":"))


def build_serve_argv(
    adapter_dir,
    *,
    layers=None,
    hidden_dir=p5.PHASE5_HIDDEN_DIR,
    host=HOST,
    port=PORT,
):
    """Exact `model-server-crisis` flags as a Python list (no shell quoting)."""
    layers = [int(x) for x in (layers if layers is not None else p5.PROD_LAYERS)]
    speculative = {
        "method": "extract_hidden_states",
        "num_speculative_tokens": 1,
        "draft_model_config": {"hf_config": {"eagle_aux_hidden_state_layer_ids": layers}},
    }
    kv_transfer = {
        "kv_connector": "ExampleHiddenStatesConnector",
        "kv_role": "kv_producer",
        "kv_connector_extra_config": {
            "shared_storage_path": str(hidden_dir),
            "allow_custom_save_path": True,
        },
    }
    return [
        "uv",
        "run",
        "--no-sync",
        "--frozen",
        "vllm",
        "serve",
        p5.MODEL,
        "--revision",
        p5.MODEL_REVISION,
        "--tokenizer-revision",
        p5.MODEL_REVISION,
        "--host",
        str(host),
        "--port",
        str(port),
        "--max-model-len",
        "8192",
        "--gpu-memory-utilization",
        "0.85",
        "--enable-lora",
        "--lora-modules",
        f"{p5.SERVED_MODEL}={adapter_dir}",
        "--served-model-name",
        p5.SERVED_MODEL,
        "--reasoning-parser",
        "qwen3",
        "--speculative-config",
        _compact(speculative),
        "--kv-transfer-config",
        _compact(kv_transfer),
    ]


def build_env(base_env, dist_dir, repo_root):
    """PYTHONPATH = plugin dist + repo root (+ existing); flashinfer sampler off; ~/.local/bin."""
    env = dict(base_env)
    parts = [str(dist_dir), str(repo_root)]
    if env.get("PYTHONPATH"):
        parts.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(parts)
    env["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    local_bin = str(Path.home() / ".local" / "bin")
    if local_bin not in env.get("PATH", "").split(os.pathsep):
        env["PATH"] = os.pathsep.join([local_bin, env.get("PATH", "")])
    return env


def _http_get(url, timeout=5.0):
    import httpx

    try:
        response = httpx.get(url, timeout=timeout)
    except httpx.HTTPError:
        return None, None
    try:
        body = response.json()
    except ValueError:
        body = None
    return response.status_code, body


def probe_service(http_get=_http_get, base_url=p5.VLLM_URL):
    """Return 'down', 'ours', or 'unknown' for whatever listens on the server port."""
    status, _ = http_get(base_url.rstrip("/") + "/health")
    if status is None:
        return "down"
    m_status, body = http_get(base_url.rstrip("/") + "/v1/models")
    ids = []
    if m_status == 200 and isinstance(body, dict):
        ids = [str(item.get("id")) for item in body.get("data", []) if isinstance(item, dict)]
    if status == 200 and p5.SERVED_MODEL in ids:
        return "ours"
    return "unknown"


def _snapshot(adapter_dir):
    from huggingface_hub import snapshot_download

    snapshot_download(p5.ADAPTER, revision=p5.ADAPTER_REVISION, local_dir=str(adapter_dir))


def server_start(
    *,
    repo_root=p5.PROJECT_ROOT,
    phase5_dir=p5.PHASE5_DIR,
    http_get=_http_get,
    popen=subprocess.Popen,
    snapshot=_snapshot,
    getpgid=os.getpgid,
    sleep=time.sleep,
    clock=time.monotonic,
    timeout_s=600.0,
    hidden_dir=p5.PHASE5_HIDDEN_DIR,
    base_env=None,
):
    """Idempotent start; returns {'status': 'reused'|'started', ...}."""
    state = probe_service(http_get)
    if state == "ours":
        return {"status": "reused"}
    if state == "unknown":
        raise ServerError("an unknown service is listening on :8000; refusing to start")
    repo_root = Path(repo_root)
    phase5_dir = Path(phase5_dir)
    Path(hidden_dir).mkdir(parents=True, exist_ok=True)
    adapter_dir = repo_root / ADAPTER_DIR_REL
    snapshot(adapter_dir)
    dist_dir = phase5_dir / "vllm_plugin_dist"
    write_plugin_dist(dist_dir)
    env = build_env(base_env if base_env is not None else os.environ, dist_dir, repo_root)
    argv = build_serve_argv(adapter_dir, hidden_dir=hidden_dir)
    phase5_dir.mkdir(parents=True, exist_ok=True)
    log = open(str(phase5_dir / "server.log"), "ab")  # noqa: SIM115 (handed to the child)
    try:
        proc = popen(
            argv,
            cwd=str(repo_root),
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    finally:
        log.close()
    pgid = int(getpgid(proc.pid))
    (phase5_dir / "server.pgid").write_text(f"{pgid}\n", encoding="utf-8")
    deadline = clock() + float(timeout_s)
    while clock() < deadline:
        if proc.poll() is not None:
            raise ServerError(f"vLLM server exited early with code {proc.returncode}")
        if probe_service(http_get) == "ours":
            return {"status": "started", "pgid": pgid, "argv": argv}
        sleep(5.0)
    raise ServerError("vLLM server did not become healthy within timeout")


def server_stop(
    *,
    phase5_dir=p5.PHASE5_DIR,
    killpg=os.killpg,
    http_get=_http_get,
    runner=subprocess.run,
    sleep=time.sleep,
    grace_s=30.0,
    poll_s=1.0,
):
    """Stop via saved PGID (TERM, then KILL after grace); bracket pkill fallback."""
    pgid_path = Path(phase5_dir) / "server.pgid"
    result = {"method": None, "killed": False}
    if pgid_path.is_file():
        pgid = int(pgid_path.read_text(encoding="utf-8").strip())
        result["method"] = "pgid"
        result["pgid"] = pgid
        try:
            killpg(pgid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        waited = 0.0
        while waited < grace_s and probe_service(http_get) != "down":
            sleep(poll_s)
            waited += poll_s
        if probe_service(http_get) != "down":
            try:
                killpg(pgid, signal.SIGKILL)
                result["killed"] = True
            except ProcessLookupError:
                pass
        pgid_path.unlink()
    else:
        result["method"] = "pkill"
        runner(["pkill", "-f", "[v]llm serve"], check=False)
    result["health_down"] = probe_service(http_get) == "down"
    return result


def wait_gpu_free(
    *, measure=None, sleep=time.sleep, timeout_s=180.0, poll_s=5.0, limit=GPU_FREE_MIB
):
    """Poll `torch.cuda.mem_get_info()` in-use MiB until below `limit` (never NVML)."""
    if measure is None:
        from src.crisis.phase5_features import gpu_memory_in_use_mib as measure
    waited = 0.0
    used = measure()
    while used >= limit and waited < timeout_s:
        sleep(poll_s)
        waited += poll_s
        used = measure()
    return {"in_use_mib": float(used), "ok": bool(used < limit)}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Phase 5 crisis vLLM server lifecycle")
    parser.add_argument("command", choices=("start", "stop", "check-gpu"))
    args = parser.parse_args(argv)
    if args.command == "start":
        print(json.dumps(server_start(), default=str))
        return 0
    if args.command == "stop":
        result = server_stop()
        print(json.dumps(result))
        return 0 if result["health_down"] else 1
    result = wait_gpu_free()
    print(json.dumps(result))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
