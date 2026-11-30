"""Launch dual-GPU Qwen3-14B servers with strict GPU/port/identity checks.

Never overwrites prior server output directories; each launch writes a fresh
timestamped server log directory and records exact PID/UID/start_ticks/argv
in servers/active_services.json for safe shutdown.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

BASE = Path(__file__).resolve().parent
PLAN = json.loads((BASE / "plan.json").read_text(encoding="utf-8"))
RUNTIME = PLAN["runtime"]
PROJECT = Path(PLAN["project_dir"])
SERVERS_DIR = BASE / "servers"
ACTIVE_FILE = SERVERS_DIR / "active_services.json"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def proc_alive_matching(entry: dict) -> bool:
    pid = entry.get("pid")
    if not pid:
        return False
    proc = Path("/proc") / str(pid)
    if not proc.exists():
        return False
    try:
        stat = (proc / "stat").read_text().split()
        if stat[2] == "Z":
            return False
        argv = [x.decode() for x in (proc / "cmdline").read_bytes().split(b"\0")[:-1]]
        return (
            proc.stat().st_uid == os.getuid()
            and argv == entry.get("argv")
            and stat[21] == entry.get("proc_start_ticks")
        )
    except OSError:
        return False


def wait_ready(slot: str, entry: dict, deadline_seconds: int = 240) -> dict:
    import requests
    session = requests.Session()
    session.trust_env = False
    url = f"http://127.0.0.1:{entry['port']}/health"
    deadline = time.monotonic() + deadline_seconds
    gpu_cfg = RUNTIME["gpus"][slot]
    expected = {
        "status": "ready",
        "model": RUNTIME["model"],
        "model_revision": RUNTIME["model_revision"],
        "model_path": str(Path(RUNTIME["model_path"]).resolve()),
        "dtype": "bfloat16",
        "attention": "sdpa",
        "enable_thinking": False,
        "do_sample": False,
        "seed": 42,
        "context_limit_tokens": RUNTIME["context_limit_tokens"],
        "max_output_tokens": RUNTIME["max_output_tokens"],
        "max_requests": gpu_cfg["max_requests"],
        "max_generation_seconds": 180,
        "generation_protocol": RUNTIME["generation_protocol"],
        "suppressed_token_ids": [151667, 151668],
        "torch": RUNTIME["torch"],
        "transformers": RUNTIME["transformers"],
        "gpu_uuid": gpu_cfg["gpu_uuid"],
        "gpu_name": gpu_cfg["gpu_name"],
        "pid": entry["pid"],
    }
    while True:
        if not proc_alive_matching(entry):
            raise RuntimeError(f"Model server {slot} (pid={entry['pid']}) exited before becoming ready. Check {entry['console_log']}")
        try:
            resp = session.get(url, timeout=5, allow_redirects=False)
            if resp.status_code == 200:
                health = resp.json()
                mismatches = {k: (health.get(k), v) for k, v in expected.items() if health.get(k) != v}
                if mismatches:
                    raise ValueError(f"Server {slot} health mismatch: {mismatches}")
                return health
        except requests.RequestException:
            pass
        if time.monotonic() > deadline:
            raise TimeoutError(f"Server {slot} on port {entry['port']} did not become ready within {deadline_seconds}s")
        time.sleep(2)


def main() -> None:
    if sys.executable != RUNTIME["model_python"]:
        raise ValueError(f"Must run with {RUNTIME['model_python']}, got {sys.executable}")
    import torch
    import transformers
    if torch.__version__ != RUNTIME["torch"] or transformers.__version__ != RUNTIME["transformers"]:
        raise ValueError(f"Runtime mismatch: torch={torch.__version__}, transformers={transformers.__version__}")

    SERVERS_DIR.mkdir(parents=True, exist_ok=True)
    if ACTIVE_FILE.exists():
        prev = json.loads(ACTIVE_FILE.read_text(encoding="utf-8"))
        still_up = {k: v for k, v in prev.get("services", {}).items() if proc_alive_matching(v)}
        if still_up:
            raise RuntimeError(
                f"Existing model server(s) still running: {list(still_up)}. "
                "Stop them first with stop_services.py before launching again."
            )

    gpu_before = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,name,memory.used,memory.free", "--format=csv"],
        text=True,
    )
    compute = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,process_name,used_memory", "--format=csv,noheader"],
        text=True,
    )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    services: dict[str, dict] = {}
    for slot, gpu_cfg in RUNTIME["gpus"].items():
        uuid = gpu_cfg["gpu_uuid"]
        port = gpu_cfg["port"]
        line = next((ln for ln in gpu_before.splitlines()[1:] if uuid in ln), None)
        if not line:
            raise RuntimeError(f"GPU {slot} ({uuid}) not found in nvidia-smi")
        fields = [s.strip() for s in line.split(",")]
        mem_used = int(fields[3].split()[0])
        mem_free = int(fields[4].split()[0])
        if fields[2] != gpu_cfg["gpu_name"] or mem_used > 100 or mem_free < 51200:
            raise RuntimeError(f"GPU {slot} ({uuid}) is not idle with >=50GiB free: {line}")
        if uuid in compute:
            raise RuntimeError(f"GPU {slot} ({uuid}) already has an active compute process")
        with socket.socket() as probe:
            try:
                probe.bind(("127.0.0.1", port))
            except OSError as exc:
                raise RuntimeError(f"Port 127.0.0.1:{port} is already in use") from exc

        out_dir = SERVERS_DIR / f"{slot}_{stamp}"
        console_log = SERVERS_DIR / f"{slot}_{stamp}_console.log"
        argv = [
            RUNTIME["model_python"], "-m", "rsi.local_server",
            "--model", RUNTIME["model_path"],
            "--revision", RUNTIME["model_revision"],
            "--gpu-uuid", uuid,
            "--output", str(out_dir),
            "--port", str(port),
            "--context", str(RUNTIME["context_limit_tokens"]),
            "--max-output", str(RUNTIME["max_output_tokens"]),
            "--max-requests", str(gpu_cfg["max_requests"]),
            "--generation-protocol", RUNTIME["generation_protocol"],
        ]
        overrides = {
            "PYTHONPATH": str(PROJECT / "src"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUNBUFFERED": "1",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
        with console_log.open("wb") as stream:
            proc = subprocess.Popen(
                argv,
                cwd=PROJECT,
                env={**os.environ, **overrides},
                stdin=subprocess.DEVNULL,
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        start_ticks = (Path("/proc") / str(proc.pid) / "stat").read_text().split()[21]
        services[slot] = {
            "slot": slot,
            "pid": proc.pid,
            "uid": os.getuid(),
            "proc_start_ticks": start_ticks,
            "gpu_uuid": uuid,
            "gpu_name": gpu_cfg["gpu_name"],
            "port": port,
            "output_dir": str(out_dir),
            "console_log": str(console_log),
            "argv": argv,
            "launched_utc": now(),
        }

    record = {
        "launch_id": stamp,
        "launched_utc": now(),
        "services": services,
    }
    ACTIVE_FILE.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (SERVERS_DIR / f"launch_{stamp}.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Wait for both servers to finish loading Qwen3-14B in parallel.
    healths = {}
    for slot, entry in services.items():
        print(f"[launch] Waiting for {slot} ({entry['gpu_name']}, port {entry['port']}, pid {entry['pid']})...", flush=True)
        healths[slot] = wait_ready(slot, entry)
        print(f"[launch] {slot} READY (loaded in {healths[slot]['loaded_seconds']:.1f}s)", flush=True)

    record["health_ready_utc"] = now()
    record["health"] = healths
    ACTIVE_FILE.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "BOTH_SERVERS_READY", "launch_id": stamp, "ports": {k: v["port"] for k, v in services.items()}}, ensure_ascii=False))


if __name__ == "__main__":
    main()