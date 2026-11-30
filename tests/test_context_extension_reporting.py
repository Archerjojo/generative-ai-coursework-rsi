"""Synthetic 32K inheritance/40K reporting; no inference or benchmark access."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import sys
import time

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_local_results as analysis
import audit_local_execution as audit
import context_extension_reporting as reporting
import local_study_progress as progress
import local_delivery_readiness as readiness
import package_local_delivery as delivery
from test_audit_local_execution import fixture, put, SOLVER_SECRET, TRAIN_SECRET


def bound(path):
    return {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size}


def inherited_fixture(tmp_path):
    parent_root = tmp_path / "parent_project"
    parent, parent_reg, _, generation_file = fixture(parent_root)
    for protocol in parent_reg["protocols"].values():
        protocol["mce_iterations"] = 2
    put(parent / "registry.json", parent_reg)
    put(parent / "registry_digest.json", {"digest": analysis.digest(parent_reg)})
    put(parent / "finer_ace/result.json", {"status": "complete", "score": .5, "artifact": {"kind": "empty"}})
    for arm in ("finer_baseline", "finer_ace"):
        put(parent / arm / "experiment.json", {"original_provider": parent_reg["provider"]})
    put(parent / "finer_baseline/result.json", {"status": "complete", "score": .4, "artifact": {"kind": "empty"}})
    (parent / "finer_baseline/completion_events.jsonl").write_bytes(b"")
    # A discarded parent row and malformed opaque MCE payload must contribute
    # cost, but never be imported into inherited execution consistency.
    with sqlite3.connect(parent / "usage.sqlite3") as db:
        row = list(db.execute("SELECT * FROM requests").fetchone())
        row[0], row[1] = "discarded", "discarded-key"
        metadata = json.loads(row[6]); metadata["purpose"] = "finer:mce:finer_mce:learning_and_validation"
        response = json.loads(row[7]); response["metadata"]["provider_request_id"] = "discarded-mce"
        row[6], row[7] = json.dumps(metadata), json.dumps(response)
        db.execute("INSERT INTO requests VALUES (?,?,?,?,?,?,?,?)", row)
    with generation_file.open("ab") as stream:
        stream.write(audit.canonical({"request_id": "discarded-mce", "payload": "EXCLUDED_MCE_OPAQUE"}) + b"\n")
    root = tmp_path / "child_project"
    study = root / "runs/child_40k"
    study.mkdir(parents=True)
    shutil.copytree(parent / "source_snapshot", study / "source_snapshot")
    reg = deepcopy(parent_reg)
    reg["provider"].update(context_limit_tokens=40960, cache_namespace="fresh-child", ledger_file=str(study / "usage.sqlite3"))
    inheritance = {}
    for arm in ("finer_baseline", "finer_ace"):
        shutil.copytree(parent / arm, study / arm)
        (study / arm / "experiment.json").rename(study / arm / "inherited_parent_identity.json")
        files = {path.relative_to(study / arm).as_posix(): bound(path) for path in (study / arm).rglob("*") if path.is_file()}
        spec = {"schema": "inherited-selection-v1", "arm": arm, "parent_study": str(parent),
                "parent_registry_digest": analysis.digest(parent_reg), "inherited_files_sha256": files,
                "parent_files_sha256": {}, "actual_generations": int(arm == "finer_ace")}
        put(study / arm / "inheritance.json", spec)
        put(study / arm / "experiment.json", {"new_provider": reg["provider"]})
        inheritance[arm] = {"path": arm + "/inheritance.json", "sha256": bound(study / arm / "inheritance.json")["sha256"]}
    with sqlite3.connect(parent / "usage.sqlite3") as source, sqlite3.connect(study / "usage.sqlite3") as target:
        source.backup(target)
        target.execute("DELETE FROM requests")
    identity = json.loads((parent / "server/server_identity.json").read_bytes())
    identity["context_limit_tokens"] = 40960
    put(study / "server/server_identity.json", identity)
    (study / "server/generations.jsonl").write_bytes(b"")
    manifest = {"schema": "admission-40k-v1", "parent_study": str(parent), "parent_registry_digest": analysis.digest(parent_reg),
                "inherited_arms": inheritance, "model_files_sha256": {},
                "parent_evidence_sha256": {str(path): bound(path)["sha256"] for path in (
                    parent / "registry.json", parent / "usage.sqlite3", generation_file, parent / "server/server_identity.json")},
                "accounting": {"probe_actual_generations": 1, "probe_token_usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13},
                               "probe_output_usable": False, "total_request_limit": 12000}}
    put(study / "context_extension.json", manifest)
    reg["context_extension"] = {"path": "context_extension.json", "sha256": bound(study / "context_extension.json")["sha256"]}
    put(study / "registry.json", reg)
    put(study / "registry_digest.json", {"digest": analysis.digest(reg)})
    return root, study, reg, parent


def add_child_final(study, reg):
    now = time.time() - 10
    payload = {"model": reg["provider"]["model"], "messages": [{"role": "system", "content": SOLVER_SECRET}],
               "max_tokens": 4096, "temperature": 0, "top_p": 1, "seed": 42, "stream": False,
               "generation_protocol": reg["provider"]["generation_protocol"], "chat_template_kwargs": {"enable_thinking": False}}
    generation = {"request_id": "child-final-generation", "created_at": audit.datetime.fromtimestamp(now, audit.timezone.utc).isoformat(),
                  "status": "complete", "path": "/v1/chat/completions", "payload": payload, "ended_with_eos": True,
                  "generation_seconds": 1, "response": {"id": "child-final-generation", "model": "synthetic",
                      "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
                      "choices": [{"finish_reason": "stop", "message": {"content": SOLVER_SECRET}}]}}
    put(study / "server/generations.jsonl", generation)
    parsed = audit._server_row(audit.canonical(generation))
    meta = {key: reg["provider"][key] for key in ("backend", "model_path", "model_revision", "context_limit_tokens", "enable_thinking", "generation_protocol")}
    meta.update(purpose="finer:ace:finer_ace:test", requested_model="synthetic", max_tokens=4096, prompt_tokens_checked=100)
    out = {**meta, "actual_model": "synthetic", "usage": generation["response"]["usage"], "provider_request_id": generation["request_id"],
           "finish_reason": "stop", "seconds": 1, "output_usable": True, "parser_error": None, "think_open_count": 0, "think_close_count": 0,
           "raw_output_sha256": hashlib.sha256(SOLVER_SECRET.encode()).hexdigest(), "answer_parser": reg["provider"]["answer_parser"],
           "pricing_status": "local_no_api_charge", "accounted_cost": 0}
    with sqlite3.connect(study / "usage.sqlite3") as db:
        db.execute("INSERT INTO requests VALUES (?,?,?,?,?,?,?,?)", ("child-final-ledger", audit._cache_key(parsed, reg["provider"], "finer", reg["protocols"]["finer"]), now,
                   "complete", 0, 0, json.dumps(meta), json.dumps({"text": SOLVER_SECRET, "metadata": out})))
    event = {"purpose": meta["purpose"], "phase": "test", "epoch_time": now + 2, "cache_hit": False,
             "usage": out["usage"], "actual_model": "synthetic", "elapsed_seconds": 1,
             "request_digest": analysis.digest({"model": "synthetic", "messages": payload["messages"]})}
    with (study / "finer_ace/completion_events.jsonl").open("ab") as stream:
        stream.write(audit.canonical(event) + b"\n")


def test_parent_32k_roles_and_cache_are_checked_without_discarded_mce_or_solver_decode(tmp_path, monkeypatch):
    root, study, reg, _ = inherited_fixture(tmp_path)
    original = audit._server_row
    def selected_only(raw):
        assert b"EXCLUDED_MCE_OPAQUE" not in raw
        return original(raw)
    monkeypatch.setattr(audit, "_server_row", selected_only)
    report = audit.audit(study, root=root)
    assert report["observed_consistent"] and not report["pending"] and not report["passed"]
    assert report["ledger"]["current_study_requests"] == 0
    assert report["ledger"]["inherited_source_requests"] == 1
    assert report["saved_roles"]["ACE Reflector"] == 1
    assert SOLVER_SECRET not in json.dumps(report) and TRAIN_SECRET not in json.dumps(report)
    costs = report["cumulative_accounting"]
    assert costs["parent_total"]["actual_generations"] == 2
    assert costs["inherited_selections"]["actual_generations"] == 1
    assert costs["discarded_parent_attempt"]["actual_generations"] == 1
    assert costs["engineering_probe"]["actual_generations"] == 1
    assert costs["cumulative"]["actual_generations"] == 3
    assert costs["cumulative"]["complete_generation_tokens"]["total_tokens"] == 253


def test_inherited_events_prefix_and_child_final_suffix_use_different_providers(tmp_path):
    root, study, reg, _ = inherited_fixture(tmp_path)
    add_child_final(study, reg)
    rejected = audit.audit(study, root=root)
    assert "completion_event_source_mismatch" in {row["code"] for row in rejected["failures"]}
    put(study / "all_frozen.json", {"synthetic_gate": True})
    report = audit.audit(study, root=root)
    assert report["observed_consistent"] and not report["pending"]
    assert report["ledger"]["current_study_requests"] == 1 and report["ledger"]["inherited_source_requests"] == 1
    assert report["cumulative_accounting"]["cumulative"]["actual_generations"] == 4


def test_changed_inherited_prefix_is_rejected(tmp_path):
    root, study, _, _ = inherited_fixture(tmp_path)
    path = study / "finer_ace/completion_events.jsonl"
    path.write_bytes(path.read_bytes().replace(b'"cache_hit":false', b'"cache_hit":true'))
    report = audit.audit(study, root=root)
    assert not report["observed_consistent"]
    assert "inherited_file_source_mismatch" in {row["code"] for row in report["failures"]}


def test_draft_analysis_and_progress_disclose_inheritance_and_do_not_double_count(tmp_path):
    _, study, _, _ = inherited_fixture(tmp_path)
    result = analysis.build_analysis(study)
    assert result["selection_complete"] == 2 and not result["final_scores_read"]
    assert result["arms"][1]["selection_origin"]["context_limit_tokens"] == 32768
    assert result["arms"][2]["selection_origin"]["context_limit_tokens"] == 40960
    assert result["cumulative_accounting"]["cumulative"]["actual_generations"] == 3
    assert "继承选择不冒充40K重跑" in analysis.render_report(result)
    state = progress.snapshot(study)
    assert state["cumulative_accounting"] == result["cumulative_accounting"]
    assert next(row for row in state["rows"] if row["dataset"] == "finer" and row["method"] == "ace")["selection_origin"] == "inherited_32k"


def test_parent_ledger_export_contains_only_inherited_scalar_metadata(tmp_path):
    _, _, _, parent = inherited_fixture(tmp_path)
    rows = delivery.ledger_without_text(parent / "usage.sqlite3", arms={"finer_baseline", "finer_ace"})
    assert len(rows) == 1 and rows[0]["request_metadata"]["context_limit_tokens"] == 32768
    assert SOLVER_SECRET not in json.dumps(rows) and TRAIN_SECRET not in json.dumps(rows)


def test_missing_probe_usage_is_unknown_and_never_counted_as_zero(tmp_path):
    _, study, reg, _ = inherited_fixture(tmp_path)
    manifest = reporting.extension(study, reg)
    manifest["accounting"]["probe_token_usage"] = {}
    costs = reporting.cumulative_accounting(study, reg, manifest=manifest)
    assert costs["engineering_probe"]["actual_generations"] == 1
    assert all(value is None for value in costs["cumulative"]["complete_generation_tokens"].values())


def test_composite_probe_cost_keeps_three_phases_and_counts_four_calls_once(tmp_path):
    _, study, reg, _ = inherited_fixture(tmp_path)
    manifest = reporting.extension(study, reg)
    prior = {"prompt_tokens": 24852, "completion_tokens": 4096, "total_tokens": 28948}
    failed_format = {"prompt_tokens": 57765, "completion_tokens": 5064, "total_tokens": 62829}
    resource = {"prompt_tokens": 40959, "completion_tokens": 1, "total_tokens": 40960}
    aggregate = {key: prior[key] + failed_format[key] + resource[key] for key in reporting.TOKENS}
    manifest["accounting"] = {
        "probe_actual_generations": 4, "probe_token_usage": aggregate,
        "prior_failed_probe_actual_generations": 1, "prior_failed_probe_token_usage": prior,
        "failed_format_probe_actual_generations": 2, "failed_format_probe_token_usage": failed_format,
        "failed_format_probe_active_service_seconds": 247.728121744,
        "failed_format_probe_all_pass": False,
        "current_probe_actual_generations": 1, "current_probe_token_usage": resource,
        "current_probe_semantic_completion_claimed": False,
    }
    costs = reporting.cumulative_accounting(study, reg, manifest=manifest)
    probe = costs["engineering_probe"]
    assert probe["actual_generations"] == 4
    assert probe["complete_generation_tokens"] == aggregate
    for prefix, count, usage in (("prior_failed_probe", 1, prior), ("failed_format_probe", 2, failed_format), ("current_probe", 1, resource)):
        assert probe["registered_breakdown"][prefix + "_actual_generations"] == count
        assert probe["registered_breakdown"][prefix + "_token_usage"] == usage
    assert probe["registered_breakdown"]["failed_format_probe_all_pass"] is False
    assert probe["registered_breakdown"]["current_probe_semantic_completion_claimed"] is False
    assert costs["parent_total"]["actual_generations"] == 2
    assert costs["inherited_selections"]["actual_generations"] == 1
    assert costs["cumulative"]["actual_generations"] == 6
    assert costs["cumulative"]["complete_generation_tokens"]["total_tokens"] == 240 + 132737


def test_extension_still_refuses_final_and_zip_without_real_completed_marker(tmp_path):
    root, study, _, _ = inherited_fixture(tmp_path)
    with pytest.raises(analysis.AnalysisError, match="STUDY_COMPLETED"):
        analysis.build_analysis(study, final=True)
    output = root / "delivery/forbidden.zip"
    with pytest.raises(analysis.AnalysisError, match="STUDY_COMPLETED"):
        delivery.package(study, output, root=root)
    assert not output.exists()


@pytest.mark.parametrize("forged_execution", [False, True])
def test_extension_delivery_requires_fresh_final_execution_audit(tmp_path, monkeypatch, forged_execution):
    # Isolate this extra gate after the unchanged official completion gate.
    # The stubs are synthetic authority seams, never claims about a real run.
    root, study, reg, _ = inherited_fixture(tmp_path)
    artifacts = {}
    for dataset, methods in analysis.ARMS.items():
        for method in methods:
            put(study / f"{dataset}_{method}/result.json", {"status": "complete", "artifact": {"kind": "empty"}})
            artifacts[f"{dataset}/{method}"] = analysis.digest({"kind": "empty"})
    final_statistics = {"schema": "local-formal-score-analysis-v1", "status": "complete_verified", "study": study.name,
        "registry_digest": analysis.digest(reg), "identity_verification": {"valid": True, "completed": True, "registry_digest": analysis.digest(reg)},
        "selection_complete": 10, "selection_total": 10, "final_evaluations_verified": 14, "final_evaluation_total": 14,
        "final_scores_read": True, "all_frozen_present": True}
    monkeypatch.setattr(analysis, "build_analysis", lambda *a, **k: final_statistics)
    review = {"schema": readiness.SCHEMA, "status": "final_complete", "study": study.name,
              "registry_digest": analysis.digest(reg), "selected_artifact_digests": artifacts}
    if forged_execution:
        path = root / "reports/forged_execution.json"
        put(path, {"schema": "local-formal-execution-audit-v1", "study": study.name, "registry_digest": analysis.digest(reg),
                   "mode": "final", "status": "final_verified", "passed": True, "observed_consistent": True, "failures": [], "pending": []})
        review["execution_audit"] = {"path": "reports/forged_execution.json", "sha256": bound(path)["sha256"]}
        monkeypatch.setattr(audit, "audit", lambda *a, **k: {"passed": False})
    review_path = root / "reports/review.json"
    put(review_path, review)
    with pytest.raises(readiness.ReadinessError, match="execution_audit|final execution audit"):
        readiness.validate_delivery_readiness(study, review_path, root=root)
