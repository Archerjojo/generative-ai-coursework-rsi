"""Reporting must not promote an incomplete pilot or invent complete usage."""
import importlib.util
import json
from pathlib import Path
import sqlite3

import pytest


spec = importlib.util.spec_from_file_location(
    "report_local_pilot", Path(__file__).parents[1] / "scripts" / "report_local_pilot.py")
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def fixture_run(tmp_path):
    registry = {"kind": "fixture_local_pilot", "final_test_allowed": False,
        "arms": {"finer": ["baseline", "ace", "mce"]}, "implementation_hashes": {"module": "hash"},
        "protocols": {"finer": {"dataset": "finer", "seed": 42, "method": "baseline",
            "ace_epochs": 1, "mce_iterations": 2}},
        "provider": {"ledger_file": str(tmp_path / "usage.sqlite3"),
            "model": "local-test", "cache_namespace": "fixture"}}
    write(tmp_path / "registry.json", registry)
    write(tmp_path / "registry_digest.json", {"digest": report.digest(registry)})
    for method in registry["arms"]["finer"]:
        workspace = tmp_path / ("finer_" + method)
        write(workspace / "experiment.json", {"protocol": {**registry["protocols"]["finer"], "method": method},
            "implementation_hashes": registry["implementation_hashes"],
            "provider": {**registry["provider"], "cache_namespace": "fixture:finer:seed-42"},
            "train_ids": ["train1"], "val_ids": ["val1"]})
        write(workspace / "result.json", {"status": "complete", "score": 0.5,
            "final_test_completed": False})
    item = tmp_path / "finer_ace/learning/epoch_001/item_00000"
    for name in ("record.json", "generator.json", "reflector_01.json", "curator_01.json"):
        write(item / name, {"status": "complete"})
    for iteration in (1, 2):
        directory = tmp_path / f"finer_mce/learning/iteration_{iteration:03d}"
        write(directory / "record.json", {"status": "complete", "iteration": iteration,
            "skill": "Analyze error and edit external context", "files": {"rule.md": "fact"},
            "engineering_trace": [{"action": "write"}, {"action": "finish"}]})
        write(directory / "meta_call.json", {})
        write(directory / "base_call_001.json", {})
    with sqlite3.connect(tmp_path / "usage.sqlite3") as db:
        db.execute("CREATE TABLE local_backend(id INTEGER,backend TEXT)")
        db.execute("INSERT INTO local_backend VALUES (1,'local_openai')")
        db.execute("CREATE TABLE limits(id INTEGER,max_requests INTEGER)")
        db.execute("INSERT INTO limits VALUES(1,100)")
        db.execute("CREATE TABLE holds(id INTEGER,reason TEXT)")
        db.execute("CREATE TABLE requests(status TEXT,metadata TEXT,response TEXT)")
        db.execute("INSERT INTO requests VALUES(?,?,?)", ("complete", json.dumps({"purpose": "arm"}),
            json.dumps({"metadata": {"usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}}})))
    return registry


def test_complete_structure_still_requires_semantic_review_and_formal_registration(tmp_path):
    fixture_run(tmp_path)
    value = report.snapshot(tmp_path)
    assert value["automatic_checks_passed"] is True
    assert value["semantic_review_required"] is True
    assert value["formal_study_registered"] is False
    assert "不是最终测试" in report.markdown(value)


def test_missing_arm_and_role_do_not_pass(tmp_path):
    fixture_run(tmp_path)
    (tmp_path / "finer_mce/result.json").unlink()
    (tmp_path / "finer_ace/learning/epoch_001/item_00000/reflector_01.json").unlink()
    value = report.snapshot(tmp_path)
    assert not value["automatic_checks_passed"]
    assert not value["automatic_checks"]["all_registered_arms_complete"]
    assert not value["automatic_checks"]["mechanism_artifacts_complete"]


def test_interrupted_fallback_score_is_not_reported_as_completed_method_result(tmp_path):
    fixture_run(tmp_path)
    write(tmp_path / "finer_mce/result.json", {"status": "interrupted", "score": .5,
        "final_test_completed": False})
    value = report.snapshot(tmp_path)
    row = next(row for row in value["arms"] if row["method"] == "mce")
    assert row["selected_validation_score"] == .5
    assert row["score_is_completed_method_result"] is False
    assert "未完成（保留值 0.5）" in report.markdown(value)


def test_altered_model_and_unexpected_test_artifacts_fail_checks(tmp_path):
    fixture_run(tmp_path)
    path = tmp_path / "finer_baseline/experiment.json"
    manifest = report.read_json(path)
    manifest["provider"]["model"] = "other-model"
    write(path, manifest)
    write(tmp_path / "finer_baseline/metrics/test/hidden.json", {})
    value = report.snapshot(tmp_path)
    assert not value["automatic_checks"]["all_arm_identities_match"]
    assert not value["automatic_checks"]["no_final_test_or_freeze"]


def test_unknown_usage_keeps_known_subtotal(tmp_path):
    fixture_run(tmp_path)
    with sqlite3.connect(tmp_path / "usage.sqlite3") as db:
        db.execute("INSERT INTO requests VALUES(?,?,?)", ("reserved", json.dumps({"purpose": "arm"}), None))
    value = report.snapshot(tmp_path)
    group = value["ledger"]["by_purpose"]["arm"]
    assert group["all_request_tokens"] is None
    assert group["missing_usage_requests"] == 1
    assert group["known_token_subtotal"]["total_tokens"] == 8
    assert not value["automatic_checks"]["local_request_accounting_clean"]


def test_refuses_other_revision_ledger_without_opening_it(tmp_path):
    registry = fixture_run(tmp_path)
    registry["provider"]["ledger_file"] = str(tmp_path.parent / "relay_usage.sqlite3")
    write(tmp_path / "registry.json", registry)
    with pytest.raises(ValueError, match="selected run directory"):
        report.snapshot(tmp_path)


def test_registry_digest_is_checked(tmp_path):
    fixture_run(tmp_path)
    write(tmp_path / "registry_digest.json", {"digest": "changed"})
    assert not report.snapshot(tmp_path)["automatic_checks"]["registry_digest_matches"]


@pytest.mark.parametrize("value", [True, -1, "2"])
def test_malformed_token_count_is_rejected(value):
    with pytest.raises(ValueError, match="token count"):
        report.token_accounting([("complete", "arm", json.dumps({"prompt_tokens": value}))])
