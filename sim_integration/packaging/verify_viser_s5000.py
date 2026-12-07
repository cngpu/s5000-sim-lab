#!/usr/bin/env python3
"""End-to-end automated verifier for headless Viser (mjviser) on MTT S5000.

Launches run_viser_s5000.py in a clean subprocess with UNSET PYTHONPATH and UNSET
LD_LIBRARY_PATH for both Mjlab-Cartpole-Balance and Mjlab-Velocity-Flat-Unitree-G1:
  1. Confirms Viser HTTP server returns HTTP 200 with valid Viser frontend HTML.
  2. Confirms non-zero mesh/body visual handles populated on the Viser server
     (including >= 35 meshes for Unitree G1).
  3. Confirms >= 50 GPU physics steps + live Viser pose syncs with finite states,
     non-zero motion (max_qpos_delta > 0), and measurable step+sync FPS.
  4. Confirms clean shutdown with zero zombie processes and GPU memory released to 0 MiB.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request


def _port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) == 0


def _query_gpu_mem_mib(gpu_id: int) -> int | None:
    """Parse GPU memory usage in MiB for `gpu_id` from mthreads-gmi."""
    try:
        out = subprocess.check_output(["mthreads-gmi"], text=True, stderr=subprocess.STDOUT)
    except Exception:
        return None
    # Match lines like: "1    MTT S5000   |00000000:3a:00.0 |0%    0MiB(81920MiB)"
    pattern = re.compile(rf"^\s*{gpu_id}\s+.*?\|\s*\d+%\s+(\d+)MiB\(", re.MULTILINE)
    m = pattern.search(out)
    return int(m.group(1)) if m else None


def verify_task(
    *,
    python_bin: str,
    runner_script: Path,
    task: str,
    num_envs: int,
    max_steps: int,
    host: str,
    port: int,
    gpu_id: int,
    warp_cache_path: str | None,
    min_meshes: int = 0,
    startup_timeout: float = 300.0,
    finish_timeout: float = 300.0,
) -> dict:
    with tempfile.TemporaryDirectory(prefix="viser-verify-") as tmpdir:
        ready_file = Path(tmpdir) / "ready.json"
        metrics_file = Path(tmpdir) / "metrics.json"

        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env.pop("LD_LIBRARY_PATH", None)
        env["MUSA_VISIBLE_DEVICES"] = str(gpu_id)
        env["MUJOCO_GL"] = "disable"
        if warp_cache_path:
            env["WARP_CACHE_PATH"] = warp_cache_path

        cmd = [
            python_bin,
            str(runner_script),
            "--task",
            task,
            "--num-envs",
            str(num_envs),
            "--host",
            host,
            "--port",
            str(port),
            "--max-steps",
            str(max_steps),
            "--hold-after-steps",
            "2.0",
            "--ready-file",
            str(ready_file),
            "--metrics-json",
            str(metrics_file),
        ]

        print(f"\n=== Verifying Viser live on GPU {gpu_id}: {task} (num_envs={num_envs}, steps={max_steps}) ===", flush=True)
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )

        http_status: int | None = None
        http_bytes = 0
        http_title = ""
        http_ok = False
        try:
            # 1. Wait until Viser server & scene report ready.
            t0 = time.perf_counter()
            while not ready_file.exists():
                if proc.poll() is not None:
                    out = proc.stdout.read() if proc.stdout else ""
                    raise RuntimeError(
                        f"{task}: runner exited prematurely with code {proc.returncode}:\n{out}"
                    )
                if time.perf_counter() - t0 > startup_timeout:
                    proc.terminate()
                    raise TimeoutError(f"{task}: timed out waiting {startup_timeout}s for Viser ready")
                time.sleep(0.2)

            ready_info = json.loads(ready_file.read_text(encoding="utf-8"))
            url = ready_info["url"]

            # 2. Fetch Viser HTTP frontend while server is live.
            with urllib.request.urlopen(url, timeout=10.0) as resp:
                http_status = int(resp.status)
                body = resp.read().decode("utf-8", errors="replace")
                http_bytes = len(body)
                title_match = re.search(r"<title>(.*?)</title>", body, re.IGNORECASE | re.DOTALL)
                http_title = title_match.group(1).strip() if title_match else ""
                lower = body.lower()
                http_ok = (
                    http_status == 200
                    and ("<html" in lower or "<!doctype html" in lower)
                    and ("viser" in lower or 'id="root"' in lower or "<script" in lower)
                )
            if not http_ok:
                raise RuntimeError(
                    f"{task}: Viser HTTP check failed: status={http_status}, bytes={http_bytes}, title={http_title!r}"
                )
            print(
                f"  [HTTP OK] {url} -> HTTP {http_status}, {http_bytes} bytes, title={http_title!r}",
                flush=True,
            )

            # 3. Wait for bounded steps + clean shutdown.
            stdout, _ = proc.communicate(timeout=finish_timeout)
            print(stdout.rstrip(), flush=True)
            if proc.returncode != 0:
                raise RuntimeError(f"{task}: runner exited with non-zero code {proc.returncode}")

        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()

        # 4. Verify metrics, handles, finite state, and clean port/GPU release.
        if not metrics_file.exists():
            raise RuntimeError(f"{task}: metrics file was not written")
        metrics = json.loads(metrics_file.read_text(encoding="utf-8"))

        handles = metrics["handles"]
        if handles["dynamic_mesh_groups"] <= 0 or handles["total_visual_handles"] <= 0:
            raise RuntimeError(f"{task}: expected non-zero visual handles, got {handles}")
        if metrics["nmesh"] < min_meshes:
            raise RuntimeError(f"{task}: expected >= {min_meshes} meshes, got {metrics['nmesh']}")
        if metrics["steps_completed"] < max_steps or metrics["sync_count"] < max_steps:
            raise RuntimeError(f"{task}: expected >= {max_steps} steps/syncs, got {metrics}")
        if not metrics["all_finite"]:
            raise RuntimeError(f"{task}: encountered non-finite simulation state")
        if metrics["max_qpos_delta"] <= 0.0:
            raise RuntimeError(f"{task}: simulation state did not advance (max_qpos_delta=0)")
        if "site-packages/warp/" not in metrics["warp_file"]:
            raise RuntimeError(
                f"{task}: expected warp imported from installed wheel site-packages, got {metrics['warp_file']}"
            )

        # Wait briefly for socket/GPU teardown.
        for _ in range(20):
            if not _port_open(host, port):
                break
            time.sleep(0.1)
        if _port_open(host, port):
            raise RuntimeError(f"{task}: port {port} still open after shutdown (zombie process?)")

        gpu_mem = _query_gpu_mem_mib(gpu_id)
        for _ in range(20):
            if gpu_mem is None or gpu_mem == 0:
                break
            time.sleep(0.2)
            gpu_mem = _query_gpu_mem_mib(gpu_id)
        if gpu_mem is not None and gpu_mem != 0:
            raise RuntimeError(f"{task}: GPU {gpu_id} memory not released after shutdown ({gpu_mem} MiB)")

        metrics["http_status"] = http_status
        metrics["http_bytes"] = http_bytes
        metrics["http_title"] = http_title
        metrics["gpu_mem_after_shutdown_mib"] = gpu_mem
        print(
            f"  [PASS] {task}: handles={handles['dynamic_mesh_groups']} dynamic groups "
            f"({handles['dynamic_mesh_instances']} instances), nmesh={metrics['nmesh']}, "
            f"steps={metrics['steps_completed']}, FPS={metrics['step_and_sync_fps']}, "
            f"max_qpos_delta={metrics['max_qpos_delta']}, GPU{gpu_id}_after={gpu_mem} MiB",
            flush=True,
        )
        return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", type=str, default=sys.executable, help="Python executable to test")
    parser.add_argument("--gpu", type=int, default=1, help="Physical MUSA GPU index (default: 1)")
    parser.add_argument("--num-envs", type=int, default=16, help="Number of parallel environments")
    parser.add_argument("--max-steps", type=int, default=60, help="Physics+sync steps per task")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host")
    parser.add_argument("--base-port", type=int, default=8085, help="Starting port number")
    parser.add_argument("--warp-cache-path", type=str, default=None, help="Optional WARP_CACHE_PATH")
    parser.add_argument("--summary-json", type=str, default=None, help="Optional output JSON summary")
    args = parser.parse_args()

    runner_script = Path(__file__).resolve().parent / "run_viser_s5000.py"
    if not runner_script.exists():
        raise FileNotFoundError(f"Missing runner script: {runner_script}")

    tasks = [
        ("Mjlab-Cartpole-Balance", 0),
        ("Mjlab-Velocity-Flat-Unitree-G1", 35),
    ]
    results = []
    for idx, (task_id, min_meshes) in enumerate(tasks):
        res = verify_task(
            python_bin=args.python,
            runner_script=runner_script,
            task=task_id,
            num_envs=args.num_envs,
            max_steps=args.max_steps,
            host=args.host,
            port=args.base_port + idx,
            gpu_id=args.gpu,
            warp_cache_path=args.warp_cache_path,
            min_meshes=min_meshes,
        )
        results.append(res)

    if args.summary_json:
        Path(args.summary_json).write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n=== ALL VISER S5000 VERIFICATIONS PASSED ===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
