"""Probe orchestration fault injection; no model, resource, network or process runs."""
from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from rsi.ace import Bullet, Playbook
from rsi.io import atomic_json, read_json


@pytest.fixture
def probe(tmp_path, monkeypatch):
    script = Path(__file__).resolve().parents[1] / "scripts/check_capacity_rejection.py"
    spec = importlib.util.spec_from_file_location("capacity_rejection_probe_fault_test", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    parent = tmp_path / "parent"
    model = tmp_path / "mock-model"
    model.mkdir()
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "PARENT", parent)
    atomic_json(parent / "provider.json", {
        "base_url": "http://127.0.0.1:8766/v1", "model": "mock-model",
        "model_path": str(model), "model_revision": "fixture-only",
        "ledger_file": str(parent / "unused-ledger.sqlite3"),
    })
    atomic_json(parent / "registry_digest.json", {"digest": "parent-fixture"})
    before = Playbook((Bullet("one", "rules", "preserved training rule"),))
    for index in module.INDICES:
        item = parent / f"finer_ace/learning/epoch_002/item_{index:05d}"
        view = {"id": str(index), "split": "train",
                "_training_evidence": {"record_id": str(index)}}
        atomic_json(item / "generator.json", {"rollout": view})
        atomic_json(item / "record.json", {"playbook": before.to_dict()})
        atomic_json(item / "reflector_01.json", {"response": json.dumps({
            "analysis": "fixture", "lessons": [], "bullet_feedback": []})})
        atomic_json(parent / f"finer_ace/training_evidence/{index}.json", view)

    state = SimpleNamespace(fail_case=None, completed=0, statuses=None,
                            missing_usage=0, halt_reason=None, outcomes={})
    def summary():
        statuses = state.statuses
        if statuses is None:
            statuses = ({"complete": {"requests": state.completed}} if state.completed else {})
        return {"by_status": statuses, "requests": state.completed,
                "halt_reason": state.halt_reason, "missing_usage_requests": state.missing_usage}
    ledger = SimpleNamespace(summary=summary)
    monkeypatch.setattr(module, "LocalUsageLedger", Mock(return_value=ledger))
    monkeypatch.setattr(module, "LocalChatClient", Mock(side_effect=lambda cfg, ledger, **kw:
        SimpleNamespace(config=cfg, ledger=ledger)))
    tokenizer = Mock()
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoTokenizer=SimpleNamespace(
        from_pretrained=Mock(return_value=tokenizer))))
    experiment = SimpleNamespace(started=0.0, _training_view=lambda raw: raw,
                                 completion=Mock(side_effect=AssertionError("No model request permitted")))
    monkeypatch.setattr(module, "experiment", Mock(return_value=experiment))

    class ScriptedLearner:
        def __init__(self, config, complete, generate, validate, workspace):
            self.workspace = workspace
            self._calls = 1
        def _update(self, directory, task, view, reflection, playbook):
            if directory.name == state.fail_case:
                raise RuntimeError("Injected case failure")
            state.completed += 1
            atomic_json(directory / "update_outcome.json", {
                "outcome": state.outcomes.get(directory.name, "accepted")})
            return playbook
    monkeypatch.setattr(module, "ACELearner", ScriptedLearner)
    source = {"source.py": "stable"}
    source_hashes = Mock(side_effect=[source, source])
    formal_hashes = Mock(side_effect=[source, source])
    monkeypatch.setattr(module, "implementation_hashes", source_hashes)
    monkeypatch.setattr(module.local_study, "hashes", formal_hashes)
    monkeypatch.setattr(module.time, "monotonic", lambda: 0.0)
    timer = Mock()
    monkeypatch.setattr(module.threading, "Timer", Mock(return_value=timer))
    proc = SimpleNamespace(pid=43210, returncode=0)
    popen = Mock(return_value=proc)
    monkeypatch.setattr(module.subprocess, "Popen", popen)
    resource_check = Mock()
    stop = Mock(return_value="SIGINT_clean_exit")
    monkeypatch.setattr(module.supervisor, "assert_resources", resource_check)
    monkeypatch.setattr(module.supervisor, "server_command", Mock(return_value=["mock-server"]))
    monkeypatch.setattr(module.supervisor, "wait_ready", Mock(return_value={"status": "ready"}))
    monkeypatch.setattr(module.supervisor, "stop_owned_group", stop)
    monkeypatch.setattr(module.supervisor, "group_alive", Mock(return_value=False))
    snapshots = []
    def capture(path, value):
        if path.name == "result.json":
            snapshots.append(copy.deepcopy(value))
        return atomic_json(path, value)
    monkeypatch.setattr(module, "atomic_json", capture)
    output = tmp_path / "probe-output"
    monkeypatch.setattr(sys, "argv", [str(script), "--output", str(output)])
    return SimpleNamespace(module=module, state=state, output=output, snapshots=snapshots,
        source_hashes=source_hashes, formal_hashes=formal_hashes, stop=stop,
        resource_check=resource_check, timer=timer, proc=proc, popen=popen)


def test_only_finished_checks_and_verified_cleanup_publish_all_pass(probe):
    probe.module.main()
    result = read_json(probe.output / "result.json")
    assert len(result["cases"]) == 4 and all(row["passed"] for row in result["cases"])
    assert result["all_pass"] is True
    assert result["checks_finished"] is True and result["cleanup_verified"] is True
    assert result["ledger_complete"] is True and result["overall_error_class"] is None
    assert all(snapshot["all_pass"] is False for snapshot in probe.snapshots[:-1])
    assert any(len(snapshot["cases"]) == 4 and not snapshot["checks_finished"]
               for snapshot in probe.snapshots[:-1])
    assert probe.resource_check.call_count == 2
    probe.stop.assert_called_once_with(probe.proc)
    probe.timer.start.assert_called_once()
    probe.timer.cancel.assert_called_once()


@pytest.mark.parametrize("hash_kind", ["source", "formal"])
def test_four_passing_cases_do_not_hide_final_source_drift(probe, hash_kind):
    hashes = probe.source_hashes if hash_kind == "source" else probe.formal_hashes
    hashes.side_effect = [{"source.py": "stable"}, {"source.py": "changed"}]
    with pytest.raises(RuntimeError, match="Implementation changed"):
        probe.module.main()
    result = read_json(probe.output / "result.json")
    assert len(result["cases"]) == 4 and all(row["passed"] for row in result["cases"])
    assert result["all_pass"] is False and result["checks_finished"] is False
    assert result["cleanup_verified"] is True
    assert result["overall_error_class"] == "RuntimeError"
    assert not any(snapshot["all_pass"] for snapshot in probe.snapshots)
    probe.stop.assert_called_once_with(probe.proc)


def test_four_passing_cases_do_not_hide_cleanup_exception(probe):
    probe.stop.side_effect = RuntimeError("Injected cleanup failure")
    with pytest.raises(RuntimeError, match="Injected cleanup failure"):
        probe.module.main()
    result = read_json(probe.output / "result.json")
    assert len(result["cases"]) == 4 and all(row["passed"] for row in result["cases"])
    assert result["checks_finished"] is True
    assert result["cleanup_verified"] is False and result["all_pass"] is False
    assert result["overall_error_class"] == "RuntimeError"
    assert not any(snapshot["all_pass"] for snapshot in probe.snapshots)
    probe.timer.cancel.assert_called_once()


@pytest.mark.parametrize("failed_case", ["ace_5", "ace_11"])
def test_unfinished_cases_never_publish_all_pass(probe, failed_case):
    probe.state.fail_case = failed_case
    with pytest.raises(RuntimeError, match="Injected case failure"):
        probe.module.main()
    result = read_json(probe.output / "result.json")
    assert len(result["cases"]) < 4
    assert result["cases"][-1]["passed"] is False
    assert result["checks_finished"] is False and result["all_pass"] is False
    assert result["cleanup_verified"] is True
    assert not any(snapshot["all_pass"] for snapshot in probe.snapshots)


@pytest.mark.parametrize("problem", ["reserved", "uncertain", "missing_usage", "hold"])
def test_complete_cases_require_a_complete_usage_ledger(probe, problem):
    if problem in {"reserved", "uncertain"}:
        probe.state.statuses = {"complete": {"requests": 4}, problem: {"requests": 1}}
    elif problem == "missing_usage":
        probe.state.missing_usage = 1
    else:
        probe.state.halt_reason = "Unreconciled request"
    probe.module.main()
    result = read_json(probe.output / "result.json")
    assert result["checks_finished"] is True and result["cleanup_verified"] is True
    assert result["ledger_complete"] is False and result["all_pass"] is False
    assert not any(snapshot["all_pass"] for snapshot in probe.snapshots)


def test_failure_before_first_case_cannot_publish_all_pass(probe, monkeypatch):
    monkeypatch.setattr(probe.module.supervisor, "wait_ready",
                        Mock(side_effect=TimeoutError("Injected startup failure")))
    with pytest.raises(TimeoutError, match="Injected startup failure"):
        probe.module.main()
    result = read_json(probe.output / "result.json")
    assert result["cases"] == [] and probe.state.completed == 0
    assert result["checks_finished"] is False and result["all_pass"] is False
    assert result["cleanup_verified"] is True and result["ledger_complete"] is False
    assert result["overall_error_class"] == "TimeoutError"


def test_empty_control_must_be_accepted_rather_than_capacity_rejected(probe):
    probe.state.outcomes["ace_empty_control"] = "rejected_capacity"
    with pytest.raises(ValueError, match="control"):
        probe.module.main()
    result = read_json(probe.output / "result.json")
    assert result["cases"][-1]["case"] == "ace_empty_control"
    assert result["cases"][-1]["passed"] is False
    assert result["all_pass"] is False and result["checks_finished"] is False
    assert result["cleanup_verified"] is True
