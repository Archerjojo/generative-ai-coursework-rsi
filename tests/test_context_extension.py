"""Independent synthetic checks for the 40K engineering continuation.

Fixtures contain no benchmark task, model output, network or CUDA dependency.
The original project and its historical studies are never modified.
"""
from copy import deepcopy
from dataclasses import replace
import importlib.util
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from rsi.client import BudgetExceeded
from rsi.io import atomic_json, digest, read_json
from rsi.local_runner import LocalExperiment
from rsi.local_client import LocalChatClient, LocalClientConfig, LocalUsageLedger


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "context_extension_formal_core_tests", ROOT / "scripts/local_study.py")
core = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(core)
sys.path.insert(0, str(ROOT / "scripts"))
import context_extension as extension
from mce_output_contract import POLICY as MCE_RESPONSE_POLICY, mce_task_spec


def _evidence_experiment(tmp_path, context, count):
    experiment = LocalExperiment.__new__(LocalExperiment)
    experiment.protocol = dict(core.EVIDENCE_PROTOCOL)
    experiment.client = SimpleNamespace(
        config=SimpleNamespace(context_limit_tokens=context, max_output_tokens=4096),
        _input_tokens=Mock(return_value=count))
    experiment.workspace = tmp_path
    return experiment


def _evidence_messages():
    return [{"role": "system", "content": "You are the MCE base-agent."},
            {"role": "user", "content": json.dumps({
                "training_rollouts": [{"id": "synthetic-train", "label": "source-label",
                    "prediction": "attempt", "score": 0,
                    "_training_evidence": {"schema": "training-evidence-v1",
                                           "record_id": "a" * 64}}],
                "complete_history": ["first candidate", "second candidate"]})}]


@pytest.mark.parametrize("context,count,admitted", [
    (32768, 24576, True), (32768, 24577, False),
    (32768, 24852, False), (40960, 24852, True),
    (40960, 32768, True), (40960, 32769, False),
])
def test_learning_admission_keeps_both_reserves_and_exact_boundary(
        tmp_path, context, count, admitted):
    experiment = _evidence_experiment(tmp_path, context, count)
    messages = _evidence_messages()
    original = deepcopy(messages)
    with patch("rsi.runner.Experiment.completion", return_value='{"done": true}') as send:
        if admitted:
            assert experiment._evidence_completion("synthetic", messages) == '{"done": true}'
            assert send.call_count == 1
            sent = send.call_args.kwargs["messages"]
            assert sent[1:] == messages[1:]
            assert sent[0]["content"].startswith(messages[0]["content"])
        else:
            with pytest.raises(BudgetExceeded, match="output and dialogue reserves"):
                experiment._evidence_completion("synthetic", messages)
            send.assert_not_called()
    assert messages == original
    assert experiment.client.config.max_output_tokens == 4096
    assert experiment.protocol["learning_dialogue_reserve_tokens"] == 4096


def test_safe_old_request_has_identical_full_prompt_under_both_windows(tmp_path):
    prompts = []
    for context in (32768, 40960):
        experiment = _evidence_experiment(tmp_path, context, 6867)
        with patch("rsi.runner.Experiment.completion", return_value='{"done": true}') as send:
            experiment._evidence_completion("synthetic", _evidence_messages())
        prompts.append(send.call_args.kwargs)
    assert prompts[0] == prompts[1]


class _SyntheticSession:
    def __init__(self):
        self.calls = []

    def post(self, url, **kwargs):
        self.calls.append((url, deepcopy(kwargs["json"])))
        body = ({"count": 10} if url.endswith("/tokenize") else {
            "model": "synthetic-model", "id": f"synthetic-{len(self.calls)}",
            "choices": [{"message": {"content": "synthetic response"},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}})
        return SimpleNamespace(status_code=200, json=lambda: body)


def test_raising_window_preserves_wire_payload_but_does_not_relabel_old_cache(tmp_path):
    config = LocalClientConfig(base_url="http://127.0.0.1:8766/v1", model="synthetic-model",
        model_path=str(tmp_path), model_revision="fixed-synthetic-revision",
        ledger_file=str(tmp_path / "synthetic.sqlite3"), context_limit_tokens=32768,
        max_output_tokens=4096, cache_namespace="same-namespace", max_requests=10)
    ledger = LocalUsageLedger(config.ledger_file, config.max_requests)
    session = _SyntheticSession()
    for context in (32768, 40960):
        client = LocalChatClient(replace(config, context_limit_tokens=context), ledger, session=session)
        assert client.complete(config.model, [{"role": "user", "content": "synthetic input"}])
        assert client.last_metadata["cache_hit"] is False
    assert len(session.calls) == 4
    assert session.calls[1][1] == session.calls[3][1]
    with ledger.connect() as db:
        rows = db.execute("SELECT cache_key,json_extract(metadata,'$.context_limit_tokens') "
                          "FROM requests ORDER BY created,id").fetchall()
    assert {row[1] for row in rows} == {32768, 40960}
    assert len({row[0] for row in rows}) == 2


def _gate_fixture(tmp_path):
    study = tmp_path / "continuation"
    study.mkdir()
    common = {"stage": "formal", "backend": "local_qwen3", "seed": 42,
              "context_bytes": 12000, "capacity_policy": "strict",
              **core.EVIDENCE_PROTOCOL}
    registry = {"kind": "local-qwen3-formal-v2", "arms": deepcopy(core.ARMS),
        "protocols": {dataset: {**common, "dataset": dataset} for dataset in core.ARMS},
        "provider": {"context_limit_tokens": 40960, "max_output_tokens": 4096,
                     "cache_namespace": "synthetic-40k", "max_requests": 11592},
        "data_sources": {dataset: {"revision": "synthetic-source"} for dataset in core.ARMS},
        "implementation_hashes": {"src/rsi/synthetic.py": "a" * 64},
        "task_ids": {
            "finer": {"train": ["train-a"], "val": ["val-a"],
                      "test": {"test": ["test-a"]}},
            "appworld": {"train": ["train-b_1"], "val": ["val-b_1"],
                         "test": {"test_normal": ["normal_1"],
                                  "test_challenge": ["challenge_1"]}}}}
    return study, registry


def _gate_selection(study, registry, dataset, method):
    workspace = study / f"{dataset}_{method}"
    atomic_json(workspace / "experiment.json", core.expected_identity(registry, dataset, method))
    artifact = ({"kind": "empty"} if method == "baseline" else
                {"kind": "ace", "playbook": {"bullets": [], "next_id": 1}}
                if method.startswith("ace") else
                {"kind": "mce", "files": {"rules.md": "synthetic"}, "skill": "synthetic"})
    result = {"status": "complete", "score": .5, "artifact": artifact,
              "final_test_completed": False, "original_model_reproduction": False}
    atomic_json(workspace / "result.json", result)
    return workspace, result


def test_inherited_two_selections_do_not_open_global_freeze(tmp_path):
    study, registry = _gate_fixture(tmp_path)
    for method in ("baseline", "ace"):
        workspace, _ = _gate_selection(study, registry, "finer", method)
        atomic_json(workspace / "inheritance.json", {"schema": "inherited-selection-v1"})
    with patch.object(core, "load_registry", return_value=registry), \
            patch.object(core, "freeze_run", wraps=core.freeze_run) as freeze:
        with pytest.raises((ValueError, FileNotFoundError)):
            core.freeze_all(study)
        freeze.assert_not_called()
    assert not list(study.rglob("frozen.json"))
    assert not (study / "all_frozen.json").exists()


def test_continuation_still_requires_ten_selections_and_fourteen_finals(tmp_path):
    study, registry = _gate_fixture(tmp_path)
    for dataset, methods in registry["arms"].items():
        for method in methods:
            _gate_selection(study, registry, dataset, method)
    with patch.object(core, "load_registry", return_value=registry):
        core.freeze_all(study)
        core.all_frozen(study, registry)
        final_paths = []
        for dataset, methods in registry["arms"].items():
            for method in methods:
                workspace = study / f"{dataset}_{method}"
                result = read_json(workspace / "result.json")
                for split, ids in registry["task_ids"][dataset]["test"].items():
                    target = workspace / f"evaluation_{split}.json"
                    atomic_json(target, {"split": split, "count": len(ids), "score": .5,
                        "per_example_scores": [{"id": identifier, "score": .5} for identifier in ids],
                        "identity_digest": digest(core.expected_identity(registry, dataset, method)),
                        "artifact_digest": digest(result["artifact"])})
                    final_paths.append(target)
        assert len(final_paths) == 14
        omitted = final_paths[-1].read_bytes()
        final_paths[-1].unlink()
        with pytest.raises((ValueError, FileNotFoundError)):
            core.verify(study, completed=True)
        final_paths[-1].write_bytes(omitted)
        assert core.verify(study, completed=True)["completed"] is True
        result_path = study / "finer_mce/result.json"
        result = read_json(result_path)
        result["artifact"]["files"]["rules.md"] += " changed after freeze"
        atomic_json(result_path, result)
        with pytest.raises(ValueError, match="changed|differs"):
            core.verify(study, completed=True)


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture
def continuation(tmp_path, monkeypatch):
    """Real preparation/validation, replacing only dataset/parent authorities.

    The external parent verifier is a trusted synthetic report here; authority
    trees, manifests, identities, evidence files and child SQLite are all real.
    Independent existing tests cover the real ACE 80-transaction verifier.
    """
    candidate = tmp_path / "candidate"
    parent_root = tmp_path / "original"
    parent = parent_root / "runs/parent"
    parent.mkdir(parents=True)
    candidate.mkdir()
    model = tmp_path / "synthetic-model"
    atomic_json(model / "config.json", {"max_position_embeddings": 40960,
        "rope_scaling": None, "rope_theta": 1000000})
    for root in (candidate, parent_root):
        for relative, data in {
            "src/rsi/local_server.py": b"# identical synthetic frozen model server\n",
            "scripts/local_study.py": b"# child extension adapter\n" if root == candidate else b"# parent 32K adapter\n",
            "scripts/context_extension.py": b"# candidate extension\n",
            "scripts/probe_context_40k.py": b"# synthetic resource probe identity\n",
            "scripts/probe_context_40k_positions.py": b"# synthetic position resource identity\n",
            "scripts/mce_output_contract.py": (ROOT / "scripts/mce_output_contract.py").read_bytes(),
            "scripts/audit_local_execution.py": b"# synthetic external auditor identity\n",
        }.items():
            file = root / relative
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(data)
    child_hashes = {relative: _hash(candidate / relative) for relative in (
        "src/rsi/local_server.py", "scripts/local_study.py", "scripts/context_extension.py",
        "scripts/mce_output_contract.py")}
    parent_hashes = {relative: _hash(parent_root / relative) for relative in (
        "src/rsi/local_server.py", "scripts/local_study.py")}
    common = {"stage": "formal", "backend": "local_qwen3", "seed": 42,
        "context_bytes": 12000, "ace_epochs": 2, "mce_iterations": 2,
        "patience": 2, "capacity_policy": "reject_update", **core.EVIDENCE_PROTOCOL}
    registry = {"kind": "local-qwen3-formal-v2", "arms": deepcopy(core.ARMS),
        "protocols": {dataset: {**common, "dataset": dataset} for dataset in core.ARMS},
        "provider": {"base_url": "http://127.0.0.1:8766/v1", "backend": "local_openai",
            "model": "synthetic-model", "model_path": str(model), "model_revision": "fixed",
            "ledger_file": str(parent / "usage.sqlite3"), "cache_namespace": "original32k",
            "context_limit_tokens": 32768, "max_output_tokens": 4096, "max_requests": 12000,
            "enable_thinking": False, "temperature": 0, "top_p": 1, "seed": 42,
            "answer_parser": "strict_nonthinking_v1", "generation_protocol": "suppress_think_tokens_v1"},
        "implementation_hashes": parent_hashes,
        "data_sources": {dataset: {"revision": "fixed-synthetic-data"} for dataset in core.ARMS},
        "task_ids": {dataset: {"train": [f"{dataset}-train"], "val": [f"{dataset}-val"],
            "test": {"test": ["test-a"]} if dataset == "finer" else
                    {"test_normal": ["normal_1"], "test_challenge": ["challenge_1"]}}
                     for dataset in core.ARMS},
        "server_limits": {"max_requests": 12000, "wall_seconds": 172800,
                          "generation_seconds": 180},
        "request_budget_scope": {"scope": "all actual generations"}}
    atomic_json(parent / "registry.json", registry)
    atomic_json(parent / "registry_digest.json", {"digest": digest(registry)})
    atomic_json(parent / "provider.json", registry["provider"])
    for relative in parent_hashes:
        path = parent / "source_snapshot" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((parent_root / relative).read_bytes())
    for method, calls, cache_hits in (("baseline", 20, 0), ("ace", 305, 20)):
        workspace = parent / f"finer_{method}"
        atomic_json(workspace / "experiment.json", core.expected_identity(registry, "finer", method))
        atomic_json(workspace / "result.json", {"status": "complete", "score": .5,
            "artifact": {"kind": "empty"} if method == "baseline" else
                {"kind": "ace", "playbook": {"bullets": [], "next_id": 1}},
            "stop_reason": "baseline_evaluated" if method == "baseline" else "epoch_limit",
            "final_test_completed": False, "original_model_reproduction": False})
        events = [{"purpose": f"finer:{method}:finer_{method}:learning_and_validation",
                   "phase": "learning_and_validation", "cache_hit": index < cache_hits,
                   "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
                   "request_digest": digest([method, index])} for index in range(calls)]
        (workspace / "completion_events.jsonl").write_text(
            "".join(json.dumps(event) + "\n" for event in events))
        if method == "ace":
            atomic_json(workspace / "learning/epoch_001/item_00000/reflector_01.json",
                        {"request_hash": "synthetic", "response": "synthetic train-only role"})
    LocalUsageLedger(parent / "usage.sqlite3", 12000)
    with sqlite3.connect(parent / "usage.sqlite3") as db:
        db.executemany("INSERT INTO requests VALUES (?,?,?,?,?,?,?,?)", [
            (f"old-{index}", f"old-cache-{index}", float(index), "complete", 0, 0,
             json.dumps({"context_limit_tokens": 32768}), None) for index in range(408)])
    atomic_json(parent / "server/generations.jsonl", {"kind": "opaque-synthetic-parent-generation-records"})
    atomic_json(parent / "server/server_identity.json", {"context_limit_tokens": 32768,
        "max_output_tokens": 4096, "model_revision": "fixed"})
    atomic_json(parent / "shutdown.json", {"elapsed_seconds": 4000.})
    atomic_json(parent / "finer_mce/learning/iteration_001/bundle.json",
                {"files": {"rules.md": "synthetic existing training rule"}})
    info = {"registry": registry, "official_verify": {"valid": True, "completed": False},
        "audit": {"failures": [], "checks": {"registry_digest": True,
                "server_identity": True, "ledger_limits": True},
            "ledger": {"requests": 408, "statuses": {"complete": 408},
                "completed_usage": {"prompt_tokens": 4080, "completion_tokens": 816,
                                    "total_tokens": 4896}},
            "server": {"complete_records": 408},
            "pending": [{"code": "unmaterialized_learner_attempts",
                         "path": "finer_mce/learning/calls.json", "attempts": 1}],
            "saved_roles": {"ACE Curator": 85, "ACE Reflector": 80},
            "arms": [{"dataset": "finer", "method": "baseline", "selection_status": "complete",
                      "events": 20, "cache_hits": 0, "uncached_events": 20},
                     {"dataset": "finer", "method": "ace", "selection_status": "complete",
                      "events": 305, "cache_hits": 20, "uncached_events": 285,
                      "stable_training_records": {"complete": 78, "rejected_capacity": 2},
                      "generator_calls": 80}]},
        "learning_seconds": {"finer_baseline": 78., "finer_ace": 2598., "finer_mce": 487.},
        "shutdown_elapsed": 4000.}
    monkeypatch.setattr(extension, "ROOT", candidate)
    monkeypatch.setattr(extension, "FIXED_PARENT", parent)
    monkeypatch.setattr(extension, "PARENT_REGISTRY_DIGEST", digest(registry))
    monkeypatch.setattr(extension, "PARENT_AUDITOR_SHA256",
                        _hash(parent_root / "scripts/audit_local_execution.py"))
    monkeypatch.setattr(extension, "PARENT_RUNTIME_SHA256", {
        relative: _hash(parent / relative) for relative in extension.PARENT_RUNTIME_SHA256})
    monkeypatch.setattr(extension, "MODEL_FILE_SHA256", {"config.json": _hash(model / "config.json")})
    monkeypatch.setattr(extension, "_parent_validation", lambda unused: deepcopy(info))
    monkeypatch.setattr(extension, "_core", lambda: core)
    monkeypatch.setattr(core, "hashes", lambda: deepcopy(child_hashes))
    monkeypatch.setattr(core, "data_sources", lambda: deepcopy(registry["data_sources"]))
    monkeypatch.setattr(core, "task_ids", lambda protocol: deepcopy(registry["task_ids"][protocol["dataset"]]))
    live = candidate / extension.LIVE_PROBE_PATH
    offline = candidate / "reports/offline.json"
    approval = candidate / "reports/approval.json"
    failed = candidate / extension.FAILED_PROBE_PATH
    atomic_json(failed, {"all_pass": False, "inference_calls": 1, "total_elapsed_seconds": 180.,
        "cases": [{"name": "actual_blocked_base3", "input_tokens": 24852,
                   "generated_tokens": 4096, "ended_with_eos": False, "seconds": 167.}]})
    monkeypatch.setattr(extension, "FAILED_PROBE_SHA256", _hash(failed))
    for name in ["vocab.json", "merges.txt"] + [f"model-{index:05d}-of-00008.safetensors" for index in range(1, 9)]:
        (model / name).write_bytes(b"synthetic identity fixture: " + name.encode())
    identity_path = candidate / extension.MODEL_IDENTITY_PATH
    model_files = {path.name: {"sha256": _hash(path), "bytes": path.stat().st_size,
                              "mtime_ns": path.stat().st_mtime_ns} for path in model.iterdir()}
    atomic_json(identity_path, {"kind": "qwen3-local-model-identity-v1", "model_path": str(model),
        "model_revision": "fixed", "no_files_modified": True, "files": model_files})
    monkeypatch.setattr(extension, "MODEL_IDENTITY_SHA256", _hash(identity_path))
    failed_format = candidate / extension.FAILED_FORMAT_PROBE_PATH
    action_output = json.dumps({"action": "write", "path": "rules.md",
                                "content": "synthetic concise training rule"})
    format_cases = [
        {"name": "actual_blocked_base3", "synthetic": False, "input_tokens": 24997,
         "max_new_tokens": 4096, "generated_tokens": 1034, "ended_with_eos": True,
         "valid_base_action": True, "passed": True, "resource_stress_only": False,
         "no_unexpected_think_tags": True, "forced_decode": False,
         "seconds": 45.89485003100708, "peak_reserved_bytes": 39158022144,
         "input_ids_sha256": "35bc03de31297f3a24de5d137828c29c67ad6b090e66ce086c00289afbd34ce6",
         "output_sha256": hashlib.sha256(action_output.encode()).hexdigest()},
        {"name": "synthetic_32k_learning_boundary", "synthetic": True,
         "input_tokens": 32768, "max_new_tokens": 4096, "generated_tokens": 4030,
         "ended_with_eos": False, "passed": False, "resource_stress_only": False,
         "no_unexpected_think_tags": True, "forced_decode": False,
         "seconds": 180.04726927098818, "peak_reserved_bytes": 42135977984}]
    format_seconds = 247.72812174400315
    atomic_json(failed_format, {"kind": "40k-resource-probe-v1", "all_pass": False,
        "status": "failed", "inference_calls": 2, "cases": format_cases,
        "mce_response_policy": MCE_RESPONSE_POLICY,
        "mce_contract_sha256": _hash(candidate / "scripts/mce_output_contract.py"),
        "final_test_accessed": False, "included_in_study_scores": False,
        "script_sha256": _hash(candidate / "scripts/probe_context_40k.py"),
        "parent_failed_probe": {"path": extension.FAILED_PROBE_PATH, "sha256": _hash(failed)},
        "model_identity_manifest": {"path": extension.MODEL_IDENTITY_PATH, "sha256": _hash(identity_path)},
        "context_limit_tokens": 40960, "max_output_tokens": 4096,
        "dialogue_reserve_tokens": 4096, "original_blocked_input_tokens": 24852,
        "actual_failure_offline_replay": [{"limit": limit, "input_tokens": 24997,
            "total_required": 33189, "admitted_to_stub_only": limit == 40960,
            "actual_inference_calls": 0} for limit in (32768, 40960)],
        "total_elapsed_seconds": format_seconds})
    atomic_json(failed_format.parent / "actual_blocked_base3_output.json",
                {"metadata": format_cases[0], "output": action_output})
    atomic_json(failed_format.parent / "synthetic_32k_learning_boundary_output.json",
                {"metadata": format_cases[1], "output": "synthetic non-EOS repetitive observation"})
    monkeypatch.setattr(extension, "FAILED_FORMAT_PROBE_SHA256", _hash(failed_format))
    for report in (failed, failed_format):
        (report.parent / "probe_source.py").write_bytes(
            (candidate / "scripts/probe_context_40k.py").read_bytes())
    old_plan = candidate / "reports/context_40k_mce_format_probe_registration.json"
    atomic_json(old_plan, {"kind": "40k-mce-format-probe-registration-v1",
        "policy": MCE_RESPONSE_POLICY, "attempts": 1, "max_actual_generations": 5})
    plan_path = candidate / extension.PROBE_PLAN_PATH
    plan_cases = [{"name": "synthetic_40k_position_kv_stress",
                   "input_tokens": 40959, "max_new_tokens": 1}]
    atomic_json(plan_path, {"kind": "40k-combined-admission-registration-v1",
        "policy": MCE_RESPONSE_POLICY, "attempts": 1, "max_actual_generations": 1,
        "cases": plan_cases, "no_final_test_access": True, "prior_failed_probes_preserved": True,
        "source_sha256": {relative: _hash(candidate / relative) for relative in (
            "scripts/probe_context_40k_positions.py", "scripts/probe_context_40k.py",
            "scripts/mce_output_contract.py", extension.FAILED_PROBE_PATH,
            "reports/context_40k_resource_probe_v1/probe_source.py",
            extension.FAILED_FORMAT_PROBE_PATH,
            "reports/context_40k_mce_format_probe_v2/probe_source.py",
            "reports/context_40k_mce_format_probe_v2/actual_blocked_base3_output.json",
            "reports/context_40k_mce_format_probe_v2/synthetic_32k_learning_boundary_output.json",
            "reports/context_40k_mce_format_probe_registration.json", extension.MODEL_IDENTITY_PATH)}})
    monkeypatch.setattr(extension, "PROBE_PLAN_SHA256", _hash(plan_path))
    cases = [{**plan_cases[0], "synthetic": True, "generated_tokens": 1, "passed": True,
        "seconds": 5., "resource_stress_only": True, "semantic_completion_claimed": False,
        "ended_with_eos": False, "peak_reserved_bytes": 30 * 1024**3}]
    current_usage = {"prompt_tokens": 40959, "completion_tokens": 1, "total_tokens": 40960}
    atomic_json(live, {"kind": "40k-position-resource-v3", "all_pass": True,
        "context_limit_tokens": 40960, "max_output_tokens": 4096,
        "model_files_sha256": extension.MODEL_FILE_SHA256, "inference_calls": 1,
        "mce_response_policy": MCE_RESPONSE_POLICY,
        "mce_contract_sha256": _hash(candidate / "scripts/mce_output_contract.py"),
        "parent_failed_probe": {"path": extension.FAILED_PROBE_PATH, "sha256": _hash(failed)},
        "failed_format_probe": {"path": extension.FAILED_FORMAT_PROBE_PATH, "sha256": _hash(failed_format)},
        "model_identity_manifest": {"path": extension.MODEL_IDENTITY_PATH, "sha256": _hash(identity_path)},
        "plan_sha256": _hash(plan_path), "total_elapsed_seconds": 40.,
        "script_sha256": _hash(candidate / "scripts/probe_context_40k_positions.py"),
        "status": "complete", "final_test_accessed": False, "included_in_study_scores": False,
        "dialogue_reserve_tokens": 4096, "semantic_completion_claimed": False,
        "cases": cases, "token_usage": current_usage})
    atomic_json(offline, {"all_pass": True, "implementation_hashes": child_hashes,
        "extension_source_hashes": extension.extension_sources(), "test_count": 32,
        "final_test_accessed": False})
    atomic_json(approval, {"kind": "context-extension-review-v1", "decision": "pass",
        "parent_registry_digest": digest(registry), "implementation_hashes": child_hashes,
        "extension_source_hashes": extension.extension_sources(), "live_report_sha256": _hash(live),
        "offline_report_sha256": _hash(offline), "final_test_accessed": False,
        "checks": {key: True for key in extension.REVIEW_CHECKS}})
    return SimpleNamespace(candidate=candidate, parent=parent, registry=registry, model=model,
        study=candidate / "runs/continuation", approval=approval, live=live, offline=offline, failed=failed,
        info=info, current_usage=current_usage, plan=plan_path, failed_format=failed_format,
        format_seconds=format_seconds,
        prepare=lambda: extension.prepare_context_extension(candidate / "runs/continuation",
            parent_study=parent, approval=approval, live_probe=live, offline_report=offline))


def _validate_fixture(fixture):
    return extension.validate_context_extension(fixture.study, read_json(fixture.study / "registry.json"))


def _rewrite_child_registry(fixture, mutate):
    registry = read_json(fixture.study / "registry.json")
    mutate(registry)
    atomic_json(fixture.study / "registry.json", registry)
    atomic_json(fixture.study / "registry_digest.json", {"digest": digest(registry)})
    atomic_json(fixture.study / "provider.json", registry["provider"])
    for name, protocol in registry["protocols"].items():
        atomic_json(fixture.study / f"{name}.json", protocol)


def test_prepare_preserves_exact_two_arms_old_identity_and_cumulative_costs(continuation):
    fixture = continuation
    result = fixture.prepare()
    manifest = _validate_fixture(fixture)
    assert result["registered"] is True
    assert result["accounting"]["new_max_requests"] == 12000 - 408 - 1 - 2 - 1
    assert result["accounting"]["new_server_wall_seconds"] == 172800 - math.ceil(4000 + 180 + fixture.format_seconds + 40)
    assert result["accounting"]["probe_actual_generations"] == 4
    assert result["accounting"]["prior_failed_probe_actual_generations"] == 1
    assert result["accounting"]["current_probe_actual_generations"] == 1
    assert result["accounting"]["failed_format_probe_actual_generations"] == 2
    assert result["accounting"]["probe_token_usage"] == {
        "prompt_tokens": 24852 + 57765 + fixture.current_usage["prompt_tokens"],
        "completion_tokens": 4096 + 5064 + fixture.current_usage["completion_tokens"],
        "total_tokens": 28948 + 62829 + fixture.current_usage["total_tokens"]}
    assert result["accounting"]["inherited_actual_generations"] == 305
    assert result["accounting"]["discarded_parent_mce_generations"] == 103
    assert len(manifest["fresh_arms"]) == 8 and "finer_mce" in manifest["fresh_arms"]
    assert not (fixture.study / "finer_mce").exists()
    assert read_json(fixture.parent / "provider.json")["context_limit_tokens"] == 32768
    registry = read_json(fixture.study / "registry.json")
    assert registry["provider"]["context_limit_tokens"] == 40960
    assert registry["provider"]["max_output_tokens"] == 4096
    assert registry["data_sources"] == fixture.registry["data_sources"]
    for arm in extension.INHERITED_ARMS:
        inherited = read_json(fixture.study / arm / "inheritance.json")
        original = fixture.parent / arm
        for relative, meta in inherited["parent_files_sha256"].items():
            assert _hash(original / relative) == meta["sha256"]
            copied = "inherited_parent_identity.json" if relative == "experiment.json" else relative
            assert (fixture.study / arm / copied).read_bytes() == (original / relative).read_bytes()
        old = read_json(fixture.study / arm / "inherited_parent_identity.json")
        new = read_json(fixture.study / arm / "experiment.json")
        assert old["provider"]["context_limit_tokens"] == 32768
        assert new["provider"]["context_limit_tokens"] == 40960
        assert new["provider"]["ledger_file"] != old["provider"]["ledger_file"]
    with sqlite3.connect(fixture.study / "usage.sqlite3") as db:
        assert db.execute("SELECT COUNT(*) FROM requests").fetchone() == (0,)
        assert db.execute("SELECT max_requests FROM limits").fetchone() == (11588,)


@pytest.mark.parametrize("which,value", [("offline", {"all_pass": False}),
    ("live", {"all_pass": False}), ("approval", {"decision": "draft"})])
def test_preparation_requires_passed_independent_evidence_before_creation(continuation, which, value):
    target = getattr(continuation, which)
    current = read_json(target)
    current.update(value)
    atomic_json(target, current)
    if which in {"live", "offline"}:
        review = read_json(continuation.approval)
        review["live_report_sha256" if which == "live" else "offline_report_sha256"] = _hash(target)
        atomic_json(continuation.approval, review)
    with pytest.raises(ValueError):
        continuation.prepare()
    assert not continuation.study.exists()


@pytest.mark.parametrize("name", ["all_frozen.json", "STUDY_COMPLETED.json",
    "finer_baseline/frozen.json", "finer_ace/started_test.json", "finer_ace/evaluation_test.json"])
def test_parent_final_access_refuses_preparation(continuation, name):
    atomic_json(continuation.parent / name, {})
    with pytest.raises(ValueError, match="freeze|final-test"):
        continuation.prepare()
    assert not continuation.study.exists()


@pytest.mark.parametrize("change", ["output", "reserve", "data", "rope", "position", "ledger"])
def test_post_registration_changes_cannot_hide_behind_updated_registry_digest(continuation, change):
    fixture = continuation
    fixture.prepare()
    if change == "output":
        _rewrite_child_registry(fixture, lambda reg: reg["provider"].update(max_output_tokens=2048))
    elif change == "reserve":
        _rewrite_child_registry(fixture, lambda reg: reg["protocols"]["finer"].update(
            learning_dialogue_reserve_tokens=0))
    elif change == "data":
        _rewrite_child_registry(fixture, lambda reg: reg["task_ids"]["finer"].update(train=["other-train"]))
    elif change in {"rope", "position"}:
        config = read_json(fixture.model / "config.json")
        config.update({"rope_scaling": {"type": "yarn", "factor": 4}} if change == "rope" else
                      {"max_position_embeddings": 131072})
        atomic_json(fixture.model / "config.json", config)
    else:
        with sqlite3.connect(fixture.study / "usage.sqlite3") as db:
            db.execute("UPDATE limits SET max_requests=12000")
    with pytest.raises(ValueError):
        _validate_fixture(fixture)


@pytest.mark.parametrize("change", ["deleted_role", "cross_arm", "status", "score", "parent_role", "old_identity"])
def test_inherited_file_loss_swap_or_rewritten_result_is_rejected(continuation, change):
    fixture = continuation
    fixture.prepare()
    role = "learning/epoch_001/item_00000/reflector_01.json"
    ace = fixture.study / "finer_ace"
    if change == "deleted_role":
        (ace / role).unlink()
    elif change == "cross_arm":
        (ace / "result.json").write_bytes((fixture.study / "finer_baseline/result.json").read_bytes())
    elif change in {"status", "score"}:
        result = read_json(ace / "result.json")
        result.update({"status": "interrupted"} if change == "status" else {"score": .99})
        atomic_json(ace / "result.json", result)
    elif change == "parent_role":
        (fixture.parent / "finer_ace" / role).write_text("changed parent evidence")
    else:
        identity = read_json(ace / "inherited_parent_identity.json")
        identity["provider"]["context_limit_tokens"] = 40960
        atomic_json(ace / "inherited_parent_identity.json", identity)
    with pytest.raises((ValueError, FileNotFoundError)):
        _validate_fixture(fixture)


def test_self_consistent_forged_inheritance_map_still_fails_original_authority(continuation):
    fixture = continuation
    fixture.prepare()
    arm = fixture.study / "finer_ace"
    result = read_json(arm / "result.json")
    result["score"] = .99
    atomic_json(arm / "result.json", result)
    inheritance = read_json(arm / "inheritance.json")
    inheritance["inherited_files_sha256"]["result.json"] = {
        "sha256": _hash(arm / "result.json"), "bytes": (arm / "result.json").stat().st_size}
    atomic_json(arm / "inheritance.json", inheritance)
    manifest = read_json(fixture.study / "context_extension.json")
    manifest["inherited_arms"]["finer_ace"]["sha256"] = _hash(arm / "inheritance.json")
    atomic_json(fixture.study / "context_extension.json", manifest)
    _rewrite_child_registry(fixture, lambda reg: reg["context_extension"].update(
        sha256=_hash(fixture.study / "context_extension.json")))
    registry = read_json(fixture.study / "registry.json")
    for inherited_arm in extension.INHERITED_ARMS:
        dataset, method = inherited_arm.split("_", 1)
        atomic_json(fixture.study / inherited_arm / "experiment.json",
                    core.expected_identity(registry, dataset, method))
    with pytest.raises(ValueError, match="origin|manifest|changed"):
        _validate_fixture(fixture)


def test_failed_length_probe_remains_blocked_even_with_passing_reviewer(continuation):
    fixture = continuation
    live = read_json(fixture.live)
    live.update(all_pass=False, inference_calls=1,
        actual_blocked_base3={"finish_reason": "length", "ended_with_eos": False,
                             "completion_tokens": 4096, "json_valid": False,
                             "generation_seconds": 167.})
    atomic_json(fixture.live, live)
    review = read_json(fixture.approval)
    review["live_report_sha256"] = _hash(fixture.live)
    atomic_json(fixture.approval, review)
    with pytest.raises(ValueError):
        fixture.prepare()
    assert not fixture.study.exists()


@pytest.mark.parametrize("change", ["old_id", "old_key", "old_context"])
def test_fresh_child_ledger_refuses_imported_parent_cache_or_request_identity(continuation, change):
    fixture = continuation
    fixture.prepare()
    request_id = "old-0" if change == "old_id" else "new-0"
    cache_key = "old-cache-0" if change == "old_key" else "new-cache-0"
    metadata = {"context_limit_tokens": 32768 if change == "old_context" else 40960,
                "max_tokens": 4096, "model_revision": "fixed"}
    with sqlite3.connect(fixture.study / "usage.sqlite3") as db:
        db.execute("INSERT INTO requests VALUES (?,?,?,?,?,?,?,?)", (
            request_id, cache_key, 1., "complete", 0, 0, json.dumps(metadata), None))
    with pytest.raises(ValueError, match="Old cache/request"):
        _validate_fixture(fixture)


def test_extra_unregistered_role_file_is_not_accepted_as_inherited_source(continuation):
    fixture = continuation
    fixture.prepare()
    atomic_json(fixture.study / "finer_ace/learning/epoch_001/item_00000/reflector_02.json",
                {"response": "unregistered synthetic train role"})
    with pytest.raises(ValueError, match="Unexpected added"):
        _validate_fixture(fixture)


def test_mce_response_contract_is_explicit_and_legacy_task_is_exact():
    for dataset in ("finer", "appworld"):
        legacy = f"{dataset}: improve the learning procedure using only training feedback and aggregate validation scores."
        assert mce_task_spec(dataset) == legacy
        amended = mce_task_spec(dataset, MCE_RESPONSE_POLICY)
        assert amended.startswith(legacy)
        assert "4096-token" in amended and "12000-byte" in amended
        assert "do not" in amended and "shortening the supplied history" in amended
        assert mce_task_spec(dataset, MCE_RESPONSE_POLICY) == amended
    with pytest.raises(ValueError):
        mce_task_spec("finer", "unregistered-trial-2")


@pytest.mark.parametrize("evolve_skills", [True, False])
def test_both_mce_variants_receive_same_task_and_hash_complete_role_payloads(tmp_path, evolve_skills):
    from rsi.mce import EvaluationResult, MCEConfig, MCELearner, _digest
    task = mce_task_spec("finer", MCE_RESPONSE_POLICY)
    captured = []
    train_source = {"id": "synthetic-train", "split": "train", "query": "source query",
                    "label": "source label", "prediction": "attempt", "score": 0}

    def completion(*, model, messages):
        captured.append((model, deepcopy(messages)))
        payload = json.loads(messages[1]["content"])
        assert payload["task"] == task
        if "meta-agent" in messages[0]["content"]:
            return json.dumps({"skill": "synthetic training-based engineering skill"})
        assert payload["training_rollouts"] == [train_source]
        return json.dumps({"action": "finish"})

    def evaluate(context, split):
        return EvaluationResult(.5, [train_source] if split == "train" else ())

    learner = MCELearner(MCEConfig(meta_model="synthetic", base_model="synthetic",
        iterations=2, patience=2, max_llm_calls=10, max_artifact_bytes=12000,
        evolve_skills=evolve_skills), completion, evaluate, tmp_path / "learning")
    result = learner.run(task)
    assert len(result.history) == 2
    assert all(row["status"] == "complete" for row in result.history)
    base_calls = [call for call in captured if "base-agent" in call[1][0]["content"]]
    assert len(base_calls) == 2
    saved = list((tmp_path / "learning").glob("iteration_*/*call*.json"))
    assert len(saved) == len(captured)
    expected = {_digest({"model": model, "messages": messages}) for model, messages in captured}
    assert {read_json(path)["request_hash"] for path in saved} == expected
    # Exact role schema and registered action semantics remain the existing MCE ones.
    assert all("BASE CONTEXT ENGINEER RESPONSE DISCIPLINE" not in messages[0]["content"]
               for _, messages in captured)


@pytest.mark.parametrize("role", ["You are an XBRL task solver.",
    "You are the ACE Reflector.", "You are the ACE Curator."])
def test_mce_response_policy_does_not_change_baseline_or_ace_messages(tmp_path, role):
    from rsi.ace import _REFLECTOR, _CURATOR
    prompt = _REFLECTOR if "Reflector" in role else _CURATOR if "Curator" in role else role
    messages = [{"role": "system", "content": prompt}, _evidence_messages()[1]]
    sent = []
    for policy in (None, MCE_RESPONSE_POLICY):
        experiment = _evidence_experiment(tmp_path, 40960, 100)
        experiment.protocol.update(role_contract="frozen-context-v1")
        if policy is not None:
            experiment.protocol["mce_response_policy"] = policy
        experiment.dataset = "finer"
        experiment.train = [SimpleNamespace(context="Synthetic public tag catalog")]
        with patch("rsi.runner.Experiment.completion", return_value='{"done": true}') as call:
            experiment.completion(model="synthetic", messages=messages)
        sent.append(call.call_args.kwargs)
    assert sent[0] == sent[1]


@pytest.mark.parametrize("change", ["missing_policy", "wrong_policy", "helper_changed", "prior_erased"])
def test_new_probe_cannot_drop_registered_contract_or_failed_probe_provenance(continuation, change):
    fixture = continuation
    live = read_json(fixture.live)
    if change == "missing_policy":
        live.pop("mce_response_policy")
    elif change == "wrong_policy":
        live["mce_response_policy"] = "unregistered-alternative"
    elif change == "helper_changed":
        helper = fixture.candidate / "scripts/mce_output_contract.py"
        helper.write_text(helper.read_text() + "\n# changed after probe registration\n")
    else:
        live.pop("parent_failed_probe")
    atomic_json(fixture.live, live)
    review = read_json(fixture.approval)
    review["live_report_sha256"] = _hash(fixture.live)
    atomic_json(fixture.approval, review)
    with pytest.raises(ValueError):
        fixture.prepare()
    assert not fixture.study.exists()


def test_cumulative_request_and_service_budgets_count_all_three_probes_at_boundary(continuation):
    fixture = continuation
    live = read_json(fixture.live)
    live["inference_calls"] = 12000 - 408 - 1 - 2 - 1
    accounting = extension._accounting(fixture.info, live)
    assert accounting["new_max_requests"] == 1
    live["inference_calls"] += 1
    with pytest.raises(ValueError, match="budget is exhausted"):
        extension._accounting(fixture.info, live)
    live = read_json(fixture.live)
    live["total_elapsed_seconds"] = 172800 - 4000 - 180 - fixture.format_seconds - 1
    assert extension._accounting(fixture.info, live)["new_server_wall_seconds"] == 1
    live["total_elapsed_seconds"] += 1
    with pytest.raises(ValueError, match="budget is exhausted"):
        extension._accounting(fixture.info, live)


@pytest.mark.parametrize("change", ["missing_case", "wrong_case", "semantic_claim", "extra_call", "score_used"])
def test_passing_label_cannot_replace_unique_probe_scope_or_output_evidence(continuation, change):
    fixture = continuation
    live = read_json(fixture.live)
    if change == "missing_case":
        live["cases"].pop()
    elif change == "wrong_case":
        live["cases"][0]["name"] = "unregistered_resource_retry"
    elif change == "semantic_claim":
        live["cases"][0]["semantic_completion_claimed"] = True
    elif change == "extra_call":
        live["inference_calls"] += 1
    else:
        live["included_in_study_scores"] = True
    atomic_json(fixture.live, live)
    review = read_json(fixture.approval)
    review["live_report_sha256"] = _hash(fixture.live)
    atomic_json(fixture.approval, review)
    with pytest.raises(ValueError):
        fixture.prepare()
    assert not fixture.study.exists()


def test_second_probe_output_directory_cannot_authorize_revision(continuation):
    fixture = continuation
    alternate = fixture.candidate / "reports/another_attempt/results.json"
    alternate.parent.mkdir()
    alternate.write_bytes(fixture.live.read_bytes())
    review = read_json(fixture.approval)
    review["live_report_sha256"] = _hash(alternate)
    atomic_json(fixture.approval, review)
    with pytest.raises(ValueError, match="unique preregistered"):
        extension.prepare_context_extension(fixture.study, parent_study=fixture.parent,
            approval=fixture.approval, live_probe=alternate, offline_report=fixture.offline)
    assert not fixture.study.exists()


def test_parent_audit_missing_checks_cannot_vacuously_authorize_inheritance(continuation):
    continuation.info["audit"]["checks"] = {}
    with pytest.raises(ValueError, match="audited 408"):
        continuation.prepare()
    assert not continuation.study.exists()


def test_composite_acceptance_preserves_failed_history_and_never_claims_resource_semantics(continuation):
    fixture = continuation
    before = {path: path.read_bytes() for path in (fixture.failed, fixture.failed_format)}
    fixture.prepare()
    manifest = _validate_fixture(fixture)
    v2 = read_json(fixture.failed_format)
    resource = read_json(fixture.live)
    assert all(path.read_bytes() == raw for path, raw in before.items())
    assert v2["all_pass"] is False and v2["status"] == "failed"
    assert v2["cases"][0]["ended_with_eos"] is True
    assert v2["cases"][0]["valid_base_action"] is True
    assert v2["cases"][1]["ended_with_eos"] is False
    assert v2["cases"][1]["passed"] is False
    assert resource["cases"][0]["ended_with_eos"] is False
    assert resource["semantic_completion_claimed"] is False
    assert resource["cases"][0]["semantic_completion_claimed"] is False
    assert manifest["evidence"]["failed_format_probe"] == {
        "path": extension.FAILED_FORMAT_PROBE_PATH, "sha256": _hash(fixture.failed_format)}
    accounting = manifest["accounting"]
    assert accounting["failed_format_probe_token_usage"] == {
        "prompt_tokens": 57765, "completion_tokens": 5064, "total_tokens": 62829}
    assert accounting["failed_format_probe_active_service_seconds"] == fixture.format_seconds
    assert accounting["probe_token_usage"]["total_tokens"] == 28948 + 62829 + 40960
    assert accounting["probe_actual_generations"] == 4


@pytest.mark.parametrize("change", ["pass_label", "status", "missing_call", "case_order",
    "actual_no_eos", "actual_invalid_action", "actual_resource_only", "synthetic_promoted"])
def test_self_consistently_rehashed_v2_cannot_erase_original_failure_or_semantic_predicate(
        continuation, monkeypatch, change):
    fixture = continuation
    value = read_json(fixture.failed_format)
    if change == "pass_label":
        value["all_pass"] = True
    elif change == "status":
        value["status"] = "complete"
    elif change == "missing_call":
        value["inference_calls"] = 1
    elif change == "case_order":
        value["cases"].reverse()
    elif change == "actual_no_eos":
        value["cases"][0]["ended_with_eos"] = False
    elif change == "actual_invalid_action":
        value["cases"][0]["valid_base_action"] = False
    elif change == "actual_resource_only":
        value["cases"][0]["resource_stress_only"] = True
    else:
        value["cases"][1].update(ended_with_eos=True, passed=True)
    atomic_json(fixture.failed_format, value)
    # Rebinding the test authority reaches production structural checks, so a
    # rejection cannot be satisfied solely by the outer immutable-report SHA.
    monkeypatch.setattr(extension, "FAILED_FORMAT_PROBE_SHA256", _hash(fixture.failed_format))
    with pytest.raises(ValueError, match="two distinct observations"):
        extension._failed_format_probe()


@pytest.mark.parametrize("output", ["{incomplete", "[]", '{"action":"unregistered"}',
    '{"action":"write","path":"../escape.md","content":"x"}'])
def test_v2_semantic_observation_validates_complete_existing_action_without_execution(
        continuation, monkeypatch, output):
    fixture = continuation
    report = read_json(fixture.failed_format)
    report["cases"][0]["output_sha256"] = hashlib.sha256(output.encode()).hexdigest()
    atomic_json(fixture.failed_format, report)
    atomic_json(fixture.failed_format.parent / "actual_blocked_base3_output.json",
                {"metadata": report["cases"][0], "output": output})
    monkeypatch.setattr(extension, "FAILED_FORMAT_PROBE_SHA256", _hash(fixture.failed_format))
    with pytest.raises(ValueError):
        extension._failed_format_probe()


@pytest.mark.parametrize("change", ["report_semantics", "resource_flag", "wrong_input",
    "wrong_output_cap", "zero_output", "failed_case", "time_limit", "memory_limit", "missing_tokens"])
def test_single_resource_result_cannot_exceed_its_registered_predicate(continuation, change):
    fixture = continuation
    value = read_json(fixture.live)
    case = value["cases"][0]
    if change == "report_semantics":
        value["semantic_completion_claimed"] = True
    elif change == "resource_flag":
        case["resource_stress_only"] = False
    elif change == "wrong_input":
        case["input_tokens"] = 40958
    elif change == "wrong_output_cap":
        case["max_new_tokens"] = 4096
    elif change == "zero_output":
        case["generated_tokens"] = 0
    elif change == "failed_case":
        case["passed"] = False
    elif change == "time_limit":
        case["seconds"] = 195
    elif change == "memory_limit":
        case["peak_reserved_bytes"] = 78 * 1024**3
    else:
        value["token_usage"]["prompt_tokens"] -= 1
    with pytest.raises(ValueError):
        extension._probe_plan(fixture.live, value)


@pytest.mark.parametrize("change", ["attempts", "extra_case", "generation_count"])
def test_rehashed_registration_cannot_authorize_retry_or_broaden_scope(continuation, monkeypatch, change):
    fixture = continuation
    plan = read_json(fixture.plan)
    if change == "attempts":
        plan["attempts"] = 2
    elif change == "extra_case":
        plan["cases"].append(deepcopy(plan["cases"][0]))
    else:
        plan["max_actual_generations"] = 2
    atomic_json(fixture.plan, plan)
    monkeypatch.setattr(extension, "PROBE_PLAN_SHA256", _hash(fixture.plan))
    live = read_json(fixture.live)
    live["plan_sha256"] = _hash(fixture.plan)
    with pytest.raises(ValueError):
        extension._probe_plan(fixture.live, live)
