"""Artifact locking and split gates independent of any model provider."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .io import atomic_json, digest, read_json


def lock_run(workspace: Path, identity: dict[str, Any], *, resume: bool) -> None:
    file = workspace / "experiment.json"
    if file.exists():
        if not resume:
            raise ValueError("Run already exists. Use --resume with identical configuration")
        if read_json(file) != identity:
            raise ValueError("Configuration/data changed: choose a new run directory")
    else:
        if resume:
            raise ValueError("Cannot resume a run without an experiment manifest")
        atomic_json(file, identity)


def freeze_run(workspace: Path) -> dict[str, Any]:
    identity = read_json(workspace / "experiment.json")
    if identity["protocol"]["stage"] != "formal":
        raise ValueError("Pilot artifacts cannot authorize a final test. Lock a formal protocol first")
    result = read_json(workspace / "result.json")
    if result.get("status") != "complete":
        raise ValueError("Only a completed learning/selection run can be frozen")
    frozen = {"identity_digest": digest(identity), "artifact_digest": digest(result["artifact"]),
              "result_digest": digest(result), "test_used_for_selection": False}
    target = workspace / "frozen.json"
    if target.exists() and read_json(target) != frozen:
        raise ValueError("A frozen run cannot be replaced with another artifact")
    atomic_json(target, frozen)
    return frozen


def verify_test_gate(workspace: Path) -> None:
    frozen = read_json(workspace / "frozen.json")
    identity, result = read_json(workspace / "experiment.json"), read_json(workspace / "result.json")
    if (identity["protocol"]["stage"] != "formal"
        or frozen["identity_digest"] != digest(identity)
        or frozen["artifact_digest"] != digest(result["artifact"])
        or frozen["result_digest"] != digest(result)):
        raise ValueError("Frozen manifest or artifact has changed; final test is blocked")
