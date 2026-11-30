#!/usr/bin/env python3
"""Execute the predeclared study with a barrier before every final test.

Uses existing CLI gates, per-run logs and bounded worker processes. It never
reads a credential itself. A failed/interrupted selection prevents all tests.
Restarting this coordinator resumes identical manifests and skips saved tests.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import subprocess
import os
import time


ROOT = Path(__file__).resolve().parents[1]
ARMS = {"finer": ("baseline", "ace", "mce", "ace_no_reflection", "ace_rewrite", "mce_fixed_skill"),
        "appworld": ("baseline", "ace", "mce", "mce_fixed_skill")}


def preflight_selection(workspace: Path) -> None:
    """Reject an exhausted failed attempt before an ordinary resume can call the API.

    A legal archive starts a fresh attempt with recovery.json but no terminal
    evidence. It is allowed to run even at the final recovery count.
    """
    result_path = workspace / "result.json"
    result = json.loads(result_path.read_text()) if result_path.exists() else {}
    if result.get("status") == "complete":
        return
    recovery_path = workspace / "recovery.json"
    if not recovery_path.exists():
        return
    recovery = json.loads(recovery_path.read_text())
    replay_count = recovery.get("transport_replay_count", 0)
    if replay_count < 2:
        return
    terminal = bool(result) or (workspace / "interrupted.json").exists()
    learning_result = workspace / "learning" / "result.json"
    if learning_result.exists():
        learned = json.loads(learning_result.read_text())
        terminal |= learned.get("stop_reason") not in {"epoch_limit", "iteration_limit", "validation_patience"}
        terminal |= any(row.get("status") != "complete" or row.get("item_failures", 0)
                        for row in learned.get("history", []))
    if not terminal:
        terminal = any(json.loads(path.read_text()).get("status") in {"failed", "stopped"}
                       for path in workspace.glob("learning/**/record.json"))
    if terminal:
        raise RuntimeError(
            f"Bounded transport recovery exhausted for {workspace.name} "
            f"(transport_replay_count={replay_count}). Ordinary --resume is blocked; "
            "preserve the attempt and diagnose it before any registered archival recovery. "
            "Do not reset recovery counts or edit failed checkpoints.")


def execute(dataset: str, method: str, action: str, split: str | None = None) -> dict:
    workspace = ROOT / "runs" / f"formal_{dataset}_{method}"
    if action == "run":
        preflight_selection(workspace)
    if action == "run" and (workspace / "result.json").exists():
        saved = json.loads((workspace / "result.json").read_text())
        if saved.get("status") == "complete":
            from rsi.runner import implementation_hashes
            identity = json.loads((workspace / "experiment.json").read_text())
            expected = json.loads((ROOT / "configs" / f"formal_{dataset}.json").read_text())
            expected["method"] = method
            if identity["protocol"] != expected or identity["implementation_hashes"] != implementation_hashes():
                raise RuntimeError("Completed selection differs from the registered implementation/protocol")
            output = {"dataset": dataset, "method": method, "action": action, "split": split,
                      "exit_code": 0, "elapsed_seconds": 0, "status": "complete", "score": saved["score"],
                      "reuse_completed_selection": True}
            print(json.dumps(output), flush=True)
            return output
    interpreter = ROOT / (".venv-appworld" if dataset == "appworld" else ".venv") / "bin" / "python"
    command = [str(interpreter), str(ROOT / "scripts" / "diagnose_cli.py"), action, "--workspace", str(workspace)]
    if action == "run":
        command += ["--protocol", str(ROOT / "configs" / f"formal_{dataset}.json"),
                    "--provider", str(ROOT / "configs" / "relay.usage.json"), "--method", method]
        if (workspace / "experiment.json").exists():
            command += ["--resume"]
    if split:
        command += ["--split", split]
    log_path = ROOT / "runs" / "coordinator_logs" / f"{dataset}_{method}_{action}_{split or 'selection'}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    started = time.clock_gettime(time.CLOCK_MONOTONIC)
    with log_path.open("a") as log:
        completed = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    output = {"dataset": dataset, "method": method, "action": action, "split": split,
              "exit_code": completed.returncode, "elapsed_seconds": time.clock_gettime(time.CLOCK_MONOTONIC)-started,
              "log": str(log_path.relative_to(ROOT))}
    if action == "run" and (workspace / "result.json").exists():
        result = json.loads((workspace / "result.json").read_text())
        output.update(status=result["status"], score=result["score"])
    print(json.dumps(output), flush=True)
    return output


def main() -> None:
    registry = json.loads((ROOT / "runs" / "FORMAL_REGISTRY.json").read_text())
    from rsi.runner import implementation_hashes
    from rsi.io import digest
    if implementation_hashes() != registry["implementation_hashes"]:
        raise RuntimeError("Implementation differs from the preregistered study")
    for dataset, methods in ARMS.items():
        protocol = json.loads((ROOT / "configs" / f"formal_{dataset}.json").read_text())
        if digest(protocol) != registry["protocol_digests"][dataset] or list(methods) != registry["arms"][dataset]:
            raise RuntimeError("Protocol or arms differ from preregistration")
    jobs = [(dataset, method) for method_index in range(6)
            for dataset, methods in ARMS.items() for method in methods[method_index:method_index+1]]
    # Check every arm before dispatching any worker. Otherwise a later failed
    # preflight could leave unrelated selection processes making paid requests.
    for dataset, method in jobs:
        preflight_selection(ROOT / "runs" / f"formal_{dataset}_{method}")
    results = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(execute, dataset, method, "run") for dataset, method in jobs]
        for future in as_completed(futures):
            results.append(future.result())
    if any(result["exit_code"] or result.get("status") != "complete" for result in results):
        raise RuntimeError("At least one selection is incomplete: no final tests unlocked")
    # Freeze all selected artifacts before exposing any final-test task.
    for dataset, method in jobs:
        if execute(dataset, method, "freeze")["exit_code"]:
            raise RuntimeError("Freeze failed: no final tests unlocked")
    evaluations = [(dataset, method, split) for dataset, method in jobs
                   for split in (("test",) if dataset == "finer" else ("test_normal", "test_challenge"))]
    # One split per artifact at a time, avoiding two processes writing the same
    # task workspace. Different methods use separate AppWorld experiment names.
    for dataset, method in jobs:
        for split in (("test",) if dataset == "finer" else ("test_normal", "test_challenge")):
            if execute(dataset, method, "evaluate", split)["exit_code"]:
                raise RuntimeError("Final evaluation interrupted; preserve evidence and resume identical protocol")
    (ROOT / "runs" / "STUDY_COMPLETED.json").write_text(json.dumps({"registry_digest": digest(registry),
         "selection_results": results, "evaluations": evaluations, "complete": True}, indent=2) + "\n")


if __name__ == "__main__":
    main()
