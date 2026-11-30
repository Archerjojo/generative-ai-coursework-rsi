#!/usr/bin/env python3
"""Register and run the isolated six-arm local train/dev pilot.

This entry intentionally has no freeze, test, or final-evaluation action.
An attempted arm without a complete saved result is never replayed.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import fcntl
import hashlib
import os
from pathlib import Path
import random
import signal
import socket
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from rsi.io import atomic_json, canonical, digest, read_json
from rsi.local_client import LocalClientConfig
from rsi.runner import implementation_hashes

ARMS = {"finer": ["baseline", "ace", "mce"],
        "appworld": ["baseline", "ace", "mce"]}
MODEL = ROOT.parent.parent / "work/models/Qwen3-14B"
REVISION = "40c069824f4251a91eefaf281ebe4c544efd3e18"
GPU_UUID = "GPU-088300e0-f5e6-f36b-d0ae-9594318f7d28"
PORT = 8766
MAX_REQUESTS = 1400
SERVER_SECONDS = 6 * 60 * 60
SERVER_PYTHON = Path("/home/linjiasu/miniconda3/envs/verl310/bin/python")
ORCHESTRATION_FILES = ("scripts/local_pilot.py", "scripts/report_local_pilot.py")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_hashes() -> dict[str, str]:
    return {name: sha256(ROOT / name) for name in ORCHESTRATION_FILES}


def protocols() -> dict[str, dict]:
    common = {
        "stage": "pilot", "backend": "local_qwen3",
        "protocol_revision": "local-pilot-v4-exact-evidence",
        "seed": 42, "ace_epochs": 1, "mce_iterations": 2, "patience": 2,
        "context_bytes": 12000, "with_training_ground_truth": True,
        "max_learning_calls": 50, "eval_workers": 1,
        "role_contract": "frozen-context-v1",
        "training_feedback_protocol": "exact-core-paged-v1",
        "evidence_page_bytes": 4096,
        "max_evidence_reads_per_completion": 6,
        "max_evidence_reads_total": 60,
        "learning_dialogue_reserve_tokens": 4096,
    }
    return {
        "finer": {**common, "dataset": "finer", "train_limit": 4,
            "val_limit": 8, "sample_order": "seeded_shuffle",
            "max_run_seconds": 1800},
        "appworld": {**common, "dataset": "appworld", "train_scenarios": 1,
            "val_scenarios": 1, "max_steps": 40, "environment_seed": 123,
            "environment_timeout_seconds": 100, "prompt_variant": "matched",
            "max_run_seconds": 3600},
    }


def provider(run_dir: Path) -> dict:
    return {
        "backend": "local_openai", "base_url": f"http://127.0.0.1:{PORT}/v1",
        "model": "Qwen3-14B-local", "model_path": str(MODEL.resolve()),
        "model_revision": REVISION,
        "ledger_file": str((run_dir / "usage.sqlite3").resolve()),
        "context_limit_tokens": 32768, "max_output_tokens": 4096,
        "max_requests": MAX_REQUESTS, "timeout_seconds": 240,
        "connect_timeout_seconds": 5, "cache_namespace": "qwen3-bf16-local-pilot-v4",
        "enable_thinking": False, "temperature": 0, "top_p": 1, "seed": 42,
        "answer_parser": "strict_nonthinking_v1",
        "generation_protocol": "suppress_think_tokens_v1",
    }


def selected_ids(protocol: dict) -> dict[str, list[str]]:
    """Load only train/dev membership and rows; no test split is requested."""
    if protocol["dataset"] == "finer":
        from rsi.finer import load_examples
        train = load_examples(ROOT / "data/finer", "train")
        val = load_examples(ROOT / "data/finer", "val")
        random.Random(protocol["seed"]).shuffle(train)
        random.Random(protocol["seed"] + 1).shuffle(val)
        return {"train": [row.id for row in train[:protocol["train_limit"]]],
                "val": [row.id for row in val[:protocol["val_limit"]]]}
    from rsi.appworld_env import DEFAULT_ROOT, list_task_ids, select_scenarios
    return {
        "train": select_scenarios(list_task_ids(DEFAULT_ROOT, "train"),
                                  protocol["train_scenarios"], protocol["seed"]),
        "val": select_scenarios(list_task_ids(DEFAULT_ROOT, "dev"),
                                protocol["val_scenarios"], protocol["seed"]),
    }


def data_sources() -> dict:
    finer = read_json(ROOT / "data/finer/manifest.json")
    finer_source = {"revision": finer["revision"], "effective_train_count": finer["effective_train_count"],
        "files": {name: finer["files"][name] for name in
                  ("train.jsonl", "val.jsonl", "upstream_finer_context.py")}}
    from rsi.appworld_env import DEFAULT_ROOT
    return {"finer": finer_source,
            "appworld": read_json(DEFAULT_ROOT / "DATA_SOURCE.json")}


def registry_for(run_dir: Path) -> dict:
    protocols_by_dataset = protocols()
    provider_config = asdict(LocalClientConfig(**provider(run_dir)))
    return {
        "kind": "local_qwen3_pilot_v4",
        "final_test_allowed": False,
        "test_or_freeze_actions": False,
        "arms": ARMS,
        "protocols": protocols_by_dataset,
        "provider": provider_config,
        "server": {"gpu_uuid": GPU_UUID, "port": PORT,
            "max_requests": MAX_REQUESTS, "max_generation_seconds": 180,
            "wall_seconds": SERVER_SECONDS, "dtype": "bfloat16", "attention": "sdpa"},
        "budgets": {"learner_calls_per_arm": 50,
            "actual_generations_all_arms": MAX_REQUESTS,
            "evidence_reads_per_role_call": 6, "evidence_reads_per_arm": 60,
            "finer_seconds_per_arm": 1800, "appworld_seconds_per_arm": 3600,
            "failure_policy": "stop_without_retry; retain evidence"},
        "implementation_hashes": implementation_hashes(),
        "orchestration_hashes": source_hashes(),
        "data_sources": data_sources(),
        "task_ids": {dataset: selected_ids(protocol) for dataset, protocol in protocols_by_dataset.items()},
        "semantic_review_protocol_sha256": sha256(ROOT / "docs/LOCAL_PILOT_SEMANTIC_AUDIT.md"),
        "no_test_membership_or_answers_registered": True,
        "no_positive_gain_requirement": True,
        "original_model_reproduction": False,
    }


def register(run_dir: Path) -> dict:
    run_dir = run_dir.resolve()
    if run_dir.exists():
        raise FileExistsError("Refuse to replace an existing pilot identity")
    if not MODEL.is_dir() or not SERVER_PYTHON.is_file():
        raise FileNotFoundError("Pinned local model or verified inference Python is unavailable")
    cfg = LocalClientConfig(**provider(run_dir))
    if cfg.model_revision != REVISION or cfg.max_requests != MAX_REQUESTS:
        raise ValueError("Pilot provider differs from the registered limits")
    reg = registry_for(run_dir)
    for dataset, membership in reg["task_ids"].items():
        if not membership["train"] or not membership["val"]:
            raise ValueError(f"Empty train/dev membership for {dataset}")
        if set(membership["train"]) & set(membership["val"]):
            raise ValueError(f"Train/dev overlap in {dataset}")
    run_dir.mkdir(parents=True)
    atomic_json(run_dir / "registry.json", reg)
    atomic_json(run_dir / "registry_digest.json", {"digest": digest(reg)})
    atomic_json(run_dir / "provider.json", cfg.__dict__)
    for dataset, protocol in reg["protocols"].items():
        atomic_json(run_dir / f"{dataset}.json", protocol)
    import shutil
    for relative in reg["implementation_hashes"]:
        target = run_dir / "source_snapshot" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, target)
    return {"registered": True, "registry_digest": digest(reg),
            "arms": [f"{dataset}_{method}" for dataset, methods in ARMS.items() for method in methods],
            "train_dev_only": True}


def verify_registry(run_dir: Path) -> dict:
    run_dir = run_dir.resolve()
    reg = read_json(run_dir / "registry.json")
    if reg.get("kind") != "local_qwen3_pilot_v4" or reg.get("final_test_allowed") is not False:
        raise ValueError("Not an isolated v4 train/dev pilot")
    if read_json(run_dir / "registry_digest.json") != {"digest": digest(reg)}:
        raise ValueError("Pilot registry digest mismatch")
    if reg.get("arms") != ARMS or reg.get("test_or_freeze_actions") is not False:
        raise ValueError("Pilot scope differs from the fixed six-arm protocol")
    if reg.get("implementation_hashes") != implementation_hashes():
        raise ValueError("Implementation changed after pilot registration")
    if reg.get("orchestration_hashes") != source_hashes():
        raise ValueError("Pilot orchestration changed after registration")
    if reg.get("semantic_review_protocol_sha256") != sha256(ROOT / "docs/LOCAL_PILOT_SEMANTIC_AUDIT.md"):
        raise ValueError("Semantic review protocol changed after registration")
    if reg.get("protocols") != protocols() or reg.get("provider") != read_json(run_dir / "provider.json"):
        raise ValueError("Provider or protocol differs from the registered copy")
    if reg.get("data_sources") != data_sources():
        raise ValueError("Pinned train/dev data source changed")
    for dataset, protocol in reg["protocols"].items():
        if read_json(run_dir / f"{dataset}.json") != protocol:
            raise ValueError("Dataset protocol copy differs from registration")
        if selected_ids(protocol) != reg["task_ids"][dataset]:
            raise ValueError("Train/dev membership differs from registration")
    for relative, expected in reg["implementation_hashes"].items():
        if sha256(run_dir / "source_snapshot" / relative) != expected:
            raise ValueError("Saved source snapshot differs from registry")
    return reg


def preflight_arms(run_dir: Path, reg: dict) -> list[tuple[str, str]]:
    from report_local_pilot import summarize_arm
    pending = []
    for dataset, methods in ARMS.items():
        for method in methods:
            workspace = run_dir / f"{dataset}_{method}"
            marker = run_dir / "attempts" / f"{dataset}_{method}.json"
            if workspace.exists():
                result_path = workspace / "result.json"
                if not result_path.exists() or read_json(result_path).get("status") != "complete":
                    raise RuntimeError(f"Incomplete arm is immutable; no replay: {workspace.name}")
                row = summarize_arm(run_dir, dataset, method, reg)
                if not row["identity_matches_registry"] or row["unexpected_test_artifacts"]:
                    raise ValueError(f"Completed arm fails identity or isolation check: {workspace.name}")
                continue
            if marker.exists():
                raise RuntimeError(f"An attempted arm cannot be replayed: {workspace.name}")
            pending.append((dataset, method))
    return pending


def assert_gpu_free() -> None:
    query = subprocess.run(["nvidia-smi", "--query-gpu=uuid,memory.used", "--format=csv,noheader,nounits"],
                           check=True, text=True, capture_output=True)
    rows = [line.strip().split(",") for line in query.stdout.splitlines() if line.strip()]
    target = next((row for row in rows if row[0].strip() == GPU_UUID), None)
    if target is None or int(target[1].strip()) > 512:
        raise RuntimeError("Selected A800 is unavailable or has another allocation; no server started")
    processes = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
                               check=True, text=True, capture_output=True)
    if any(line.split(",", 1)[0].strip() == GPU_UUID for line in processes.stdout.splitlines() if line.strip()):
        raise RuntimeError("Selected A800 has a compute process; no server started")


def assert_port_closed() -> None:
    with socket.socket() as sock:
        sock.settimeout(0.5)
        if sock.connect_ex(("127.0.0.1", PORT)) == 0:
            raise RuntimeError(f"Loopback port {PORT} is already serving another process")


def wait_for_health(proc: subprocess.Popen, provider_config: dict, seconds: int = 1200) -> dict:
    import requests
    session = requests.Session()
    session.trust_env = False
    deadline = time.monotonic() + seconds
    url = provider_config["base_url"].removesuffix("/v1") + "/health"
    last_error = None
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Local model server exited during startup ({proc.returncode})")
        try:
            response = session.get(url, timeout=5, allow_redirects=False)
            if response.status_code == 200:
                health = response.json()
                expected = {"status": "ready", "model": provider_config["model"],
                    "model_path": provider_config["model_path"], "model_revision": REVISION,
                    "dtype": "bfloat16", "attention": "sdpa", "gpu_uuid": GPU_UUID,
                    "enable_thinking": False, "do_sample": False, "seed": 42,
                    "context_limit_tokens": 32768, "max_output_tokens": 4096,
                    "max_requests": MAX_REQUESTS, "generation_protocol": "suppress_think_tokens_v1",
                    "suppressed_token_ids": [151667, 151668]}
                if any(health.get(key) != value for key, value in expected.items()):
                    raise ValueError("Server health identity differs from the pilot registration")
                return health
        except (requests.RequestException, ValueError) as exc:
            last_error = type(exc).__name__
        time.sleep(2)
    raise TimeoutError(f"Model server was not ready within {seconds} seconds ({last_error})")


def stop_child_group(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    os.killpg(proc.pid, signal.SIGINT)
    try:
        proc.wait(timeout=35)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=10)


def run_arm(run_dir: Path, reg: dict, dataset: str, method: str, deadline: float) -> None:
    workspace = run_dir / f"{dataset}_{method}"
    marker = run_dir / "attempts" / f"{dataset}_{method}.json"
    atomic_json(marker, {"dataset": dataset, "method": method,
        "registry_digest": digest(reg), "started_utc": datetime.now(timezone.utc).isoformat()})
    protocol_path = run_dir / f"{dataset}.json"
    interpreter = ROOT / (".venv-appworld" if dataset == "appworld" else ".venv") / "bin/python"
    limit = int(reg["protocols"][dataset]["max_run_seconds"])
    command = ["timeout", "--signal=INT", "--kill-after=30s", f"{limit + 120}s",
        str(interpreter), "-u", "-m", "rsi.local_runner", "--protocol", str(protocol_path),
        "--provider", str(run_dir / "provider.json"), "--workspace", str(workspace), "--method", method]
    run_dir.joinpath("logs").mkdir(exist_ok=True)
    log_path = run_dir / "logs" / f"{dataset}_{method}.log"
    started = time.monotonic()
    atomic_json(run_dir / "queue_status.json", {"status": "running", "dataset": dataset,
        "method": method, "started_utc": datetime.now(timezone.utc).isoformat()})
    with log_path.open("x", encoding="utf-8") as log:
        child = subprocess.Popen(command, cwd=ROOT, start_new_session=True,
            env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
            stdout=log, stderr=subprocess.STDOUT)
        try:
            child.wait(timeout=max(0.01, min(limit + 160, deadline - time.monotonic())))
        finally:
            stop_child_group(child)
    event = {"dataset": dataset, "method": method, "exit_code": child.returncode,
        "elapsed_seconds": time.monotonic() - started, "log": str(log_path.relative_to(run_dir))}
    with (run_dir / "events.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(canonical(event) + "\n")
    result_path = workspace / "result.json"
    if child.returncode or not result_path.exists() or read_json(result_path).get("status") != "complete":
        atomic_json(run_dir / "queue_status.json", {"status": "stopped", **event,
            "reason": "arm_failed_or_interrupted; no_retry"})
        raise RuntimeError(f"Pilot stopped after {dataset}/{method}; see {log_path}")
    from report_local_pilot import summarize_arm
    row = summarize_arm(run_dir, dataset, method, reg)
    if not row["identity_matches_registry"] or row["unexpected_test_artifacts"]:
        raise RuntimeError(f"Arm identity or train/dev isolation check failed: {dataset}/{method}")
    atomic_json(run_dir / "queue_status.json", {"status": "arm_complete", **event})


def _run_locked(run_dir: Path) -> dict:
    run_dir = run_dir.resolve()
    reg = verify_registry(run_dir)
    pending = preflight_arms(run_dir, reg)
    if not pending:
        return {"status": "all_arms_already_complete", "pilot_registry_digest": digest(reg)}
    if (run_dir / "server_launch.json").exists() or (run_dir / "server").exists():
        raise RuntimeError("A server attempt already exists; diagnose it and do not relaunch in this identity")
    assert_port_closed()
    assert_gpu_free()
    server_python = str(SERVER_PYTHON)
    command = [server_python, "-u", "-m", "rsi.local_server", "--model", str(MODEL.resolve()),
        "--revision", REVISION, "--gpu-uuid", GPU_UUID, "--port", str(PORT),
        "--context", "32768", "--max-output", "4096", "--max-requests", str(MAX_REQUESTS),
        "--generation-protocol", "suppress_think_tokens_v1", "--output", str(run_dir / "server")]
    atomic_json(run_dir / "server_launch.json", {"command": command, "owner": os.environ.get("USER"),
        "started_utc": datetime.now(timezone.utc).isoformat(), "max_lifetime_seconds": SERVER_SECONDS})
    log_path = run_dir / "server_console.log"
    server = None
    shutdown = "not_started"
    started = time.monotonic()
    deadline = started + SERVER_SECONDS
    timer = None
    run_dir.mkdir(exist_ok=True)
    try:
        with log_path.open("x", encoding="utf-8") as log:
            server = subprocess.Popen(command, cwd=ROOT,
                env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
                stdout=log, stderr=subprocess.STDOUT)
            def expire_server():
                if server.poll() is None:
                    server.send_signal(signal.SIGINT)
            timer = threading.Timer(SERVER_SECONDS, expire_server)
            timer.daemon = True
            timer.start()
            atomic_json(run_dir / "server_process.json", {"pid": server.pid,
                "owner": os.environ.get("USER"), "command": command})
            try:
                wait_for_health(server, reg["provider"])
                atomic_json(run_dir / "server_ready.json", {"ready_utc": datetime.now(timezone.utc).isoformat(),
                    "pid": server.pid, "health": wait_for_health(server, reg["provider"], seconds=5)})
                for dataset, method in pending:
                    if time.monotonic() >= deadline or server.poll() is not None:
                        raise TimeoutError("Pilot server lifetime exhausted or server exited")
                    verify_registry(run_dir)
                    run_arm(run_dir, reg, dataset, method, deadline)
                import report_local_pilot
                report = report_local_pilot.snapshot(run_dir)
                atomic_json(run_dir / "pilot_snapshot.json", report)
                if not report["automatic_checks_passed"]:
                    raise RuntimeError("Pilot automatic checks did not pass; semantic approval is blocked")
                atomic_json(run_dir / "queue_status.json", {"status": "complete",
                    "pilot_registry_digest": digest(reg), "automatic_checks_passed": report["automatic_checks_passed"],
                    "finished_utc": datetime.now(timezone.utc).isoformat()})
            finally:
                if server.poll() is None:
                    server.send_signal(signal.SIGINT)
                    try:
                        server.wait(timeout=60)
                        shutdown = "SIGINT_clean_exit"
                    except subprocess.TimeoutExpired:
                        server.kill()
                        server.wait(timeout=10)
                        shutdown = "SIGKILL_exact_child_after_SIGINT_timeout"
                else:
                    shutdown = f"already_exited_{server.returncode}"
    except BaseException as exc:
        current = read_json(run_dir / "queue_status.json") if (run_dir / "queue_status.json").exists() else {}
        atomic_json(run_dir / "queue_status.json", {**current, "status": "stopped",
            "error_class": type(exc).__name__, "no_retry": True})
        raise
    finally:
        if timer is not None:
            timer.cancel()
        if server is not None:
            time.sleep(0.2)
            atomic_json(run_dir / "server_shutdown.json", {"pid": server.pid,
                "returncode": server.returncode, "method": shutdown,
                "elapsed_seconds": time.monotonic() - started,
                "server_stopped_record": read_json(run_dir / "server/server_stopped.json")
                    if (run_dir / "server/server_stopped.json").exists() else None,
                "finished_utc": datetime.now(timezone.utc).isoformat()})
            if server.poll() is None:
                raise RuntimeError("Server child remains alive after exact-PID shutdown")
    return read_json(run_dir / "queue_status.json")


def run(run_dir: Path) -> dict:
    run_dir = run_dir.resolve()
    with (run_dir / "coordinator.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another pilot coordinator holds this run") from None
        return _run_locked(run_dir)


def main() -> None:
    def interrupted(_signum, _frame):
        raise KeyboardInterrupt("Pilot coordinator received termination")
    signal.signal(signal.SIGTERM, interrupted)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "verify", "run"))
    parser.add_argument("--run-dir", required=True, type=Path)
    args = parser.parse_args()
    if args.action == "register":
        result = register(args.run_dir)
    elif args.action == "verify":
        reg = verify_registry(args.run_dir)
        result = {"valid": True, "pilot_registry_digest": digest(reg),
                  "train_dev_only": True, "final_test_allowed": False}
    else:
        run(args.run_dir)
        result = read_json(args.run_dir / "queue_status.json")
    print(canonical(result), flush=True)


if __name__ == "__main__":
    main()
