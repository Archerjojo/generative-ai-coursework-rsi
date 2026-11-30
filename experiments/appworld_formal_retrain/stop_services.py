"""Safely stop ONLY the verified model servers launched by this experiment."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time

BASE = Path(__file__).resolve().parent
SERVERS_DIR = BASE / "servers"
ACTIVE_FILE = SERVERS_DIR / "active_services.json"


def stop_one(slot: str, entry: dict) -> dict:
    pid = entry["pid"]
    port = entry["port"]
    proc = Path("/proc") / str(pid)
    signaled = False
    if proc.exists():
        try:
            stat = (proc / "stat").read_text().split()
            argv = [p.decode() for p in (proc / "cmdline").read_bytes().split(b"\0")[:-1]]
            if proc.stat().st_uid != os.getuid() or argv != entry["argv"] or stat[21] != entry["proc_start_ticks"]:
                raise ValueError(f"Identity mismatch for {slot} pid={pid}; refusing to signal")
            if stat[2] != "Z":
                os.kill(pid, signal.SIGINT)
                signaled = True
                for _ in range(60):
                    if not proc.exists():
                        break
                    try:
                        if (proc / "stat").read_text().split()[2] == "Z":
                            break
                    except OSError:
                        break
                    time.sleep(0.25)
        except FileNotFoundError:
            pass

    active = False
    if proc.exists():
        try:
            active = (proc / "stat").read_text().split()[2] != "Z"
        except OSError:
            active = False

    with socket.socket() as client:
        client.settimeout(1)
        listening = client.connect_ex(("127.0.0.1", port)) == 0

    stopped_path = Path(entry["output_dir"]) / "server_stopped.json"
    stopped_rec = json.loads(stopped_path.read_text(encoding="utf-8")) if stopped_path.exists() else None
    return {
        "slot": slot,
        "pid": pid,
        "port": port,
        "signaled": signaled,
        "process_active": active,
        "port_listening": listening,
        "server_stopped_record": stopped_rec,
    }


def main() -> None:
    if not ACTIVE_FILE.exists():
        print(json.dumps({"status": "NO_ACTIVE_SERVICES_RECORD"}))
        return
    record = json.loads(ACTIVE_FILE.read_text(encoding="utf-8"))
    results = {}
    for slot, entry in record.get("services", {}).items():
        results[slot] = stop_one(slot, entry)

    apps = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,process_name,used_memory", "--format=csv,noheader"],
        text=True,
    )
    gpus = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,name,memory.used,memory.free", "--format=csv"],
        text=True,
    )
    summary = {
        "checked_utc": datetime.now(timezone.utc).isoformat(),
        "launch_id": record.get("launch_id"),
        "services": results,
        "compute_apps_after": apps.strip(),
        "gpu_after": gpus.strip(),
    }
    (SERVERS_DIR / "last_stop_verification.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    for slot, res in results.items():
        if res["process_active"] or res["port_listening"]:
            raise RuntimeError(f"Service {slot} did not stop cleanly: {res}")


if __name__ == "__main__":
    main()