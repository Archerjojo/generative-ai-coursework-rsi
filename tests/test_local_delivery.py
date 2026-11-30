"""Small synthetic audit fixtures only; none of these numbers is a model result."""
import json
from pathlib import Path
import sqlite3
import sys
import zipfile

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import analyze_local_results as analysis
import package_local_delivery as delivery


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False))


def make_registry(root):
    study = root / "runs" / "synthetic_local_study"
    source = b"# synthetic registered source, not a research result\n"
    path = study / "source_snapshot/src/rsi/fixture.py"
    path.parent.mkdir(parents=True)
    path.write_bytes(source)
    import hashlib
    reg = {"kind": "local-qwen3-formal-v2", "arms": analysis.ARMS,
           "provider": {"ledger_file": str(study / "usage.sqlite3"), "backend": "local_openai", "model": "synthetic"},
           "protocols": {dataset: {"dataset": dataset, "seed": 42} for dataset in analysis.ARMS},
           "implementation_hashes": {"src/rsi/fixture.py": hashlib.sha256(source).hexdigest()},
           "data_sources": {"fixture": "synthetic, no benchmark data"},
           "task_ids": {"finer": {"train": ["train-a"], "val": ["val-a"], "test": {"test": ["0", "1", "2"]}},
                        "appworld": {"train": ["train_1"], "val": ["val_1"], "test": {"test_normal": ["a_1", "a_2", "a_3"], "test_challenge": ["b_1", "b_2", "b_3"]}}}}
    write(study / "registry.json", reg)
    write(study / "registry_digest.json", {"digest": analysis.digest(reg)})
    return study, reg


def evaluation(ids, split, dataset):
    rows = [{"id": key, "score": 1, "format_error": False,
             "query": "FINAL_QUESTION_MUST_NOT_ESCAPE", "reference": "FINAL_REFERENCE_MUST_NOT_ESCAPE"} for key in ids]
    value = {"split": split, "count": len(ids), "score": 1, "per_example_scores": rows}
    if dataset == "appworld":
        value["metrics"] = {"task_goal_completion": 100, "scenario_goal_completion": 100}
    return value


def complete_fixture(root, monkeypatch):
    study, reg = make_registry(root)
    for dataset, methods in analysis.ARMS.items():
        for method in methods:
            workspace = study / f"{dataset}_{method}"
            write(workspace / "result.json", {"status": "complete", "score": 1, "history": [], "learning_seconds": 1,
                                               "artifact": {"kind": "empty"}})
            write(workspace / "experiment.json", {"fixture_identity": True})
            write(workspace / "frozen.json", {"fixture_freeze": True})
            for split, ids in reg["task_ids"][dataset]["test"].items():
                write(workspace / f"evaluation_{split}.json", evaluation(ids, split, dataset))
    write(study / "all_frozen.json", {"fixture": True})
    write(study / "STUDY_COMPLETED.json", {"complete": True, "registry_digest": analysis.digest(reg),
          "selections": 10, "final_evaluations": 14, "finished_epoch": 1})
    for name, value in (("provider.json", reg["provider"]), ("finer.json", reg["protocols"]["finer"]), ("appworld.json", reg["protocols"]["appworld"])):
        write(study / name, value)
    for name in delivery.TOOLS:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# synthetic reporting tool\n")
    (root / "pyproject.toml").write_text("# synthetic project metadata\n")
    for name in ("requirements-appworld.lock", "requirements-research.lock"):
        path = root / "configs" / name
        path.parent.mkdir(exist_ok=True)
        path.write_text("# synthetic fixed dependencies\n")
    write(study / "server_ready.json", {"health": {"torch": "2.9.0+cu128", "transformers": "4.56.2"}})
    calls = []
    def verified(target):
        calls.append(target)
        return {"valid": True, "registry_digest": analysis.digest(reg), "completed": True}
    monkeypatch.setattr(analysis, "_verify_completed", verified)
    return study, reg, calls


def final_review_fixture(root, monkeypatch, study, reg, calls, *, repeats=20):
    # Exercise the real readiness schema/validator with score-only synthetic data.
    from test_local_delivery_readiness import complete_review
    return complete_review(root, monkeypatch, study_fixture=(study, reg, calls), repeats=repeats)


def test_draft_never_parses_final_files_or_claims_completion(tmp_path, monkeypatch):
    study, _ = make_registry(tmp_path)
    workspace = study / "finer_baseline"
    write(workspace / "result.json", {"status": "complete", "score": .5})
    (workspace / "evaluation_test.json").write_text("this must never be parsed")
    monkeypatch.setattr(analysis, "_verify_completed", lambda _: pytest.fail("Draft invoked completed verification"))
    result = analysis.build_analysis(study)
    assert result["status"] == "incomplete_draft"
    assert result["selection_complete"] == 1
    assert result["final_evaluations_verified"] == 0 and not result["final_scores_read"]
    assert result["paired_comparisons"] == []
    assert "未完成草稿" in analysis.render_report(result)
    assert "withheld" in result["arms"][0]["evaluations"]["test"]["status"]


def test_incomplete_study_never_creates_a_ready_package(tmp_path):
    study, _ = make_registry(tmp_path)
    output = tmp_path / "delivery" / "ready.zip"
    with pytest.raises(analysis.AnalysisError, match="STUDY_COMPLETED"):
        delivery.package(study, output, root=tmp_path)
    assert not output.exists() and not output.parent.exists()


def test_marker_is_insufficient_and_independent_verifier_runs(tmp_path, monkeypatch):
    study, reg = make_registry(tmp_path)
    write(study / "STUDY_COMPLETED.json", {"complete": True, "registry_digest": analysis.digest(reg),
          "selections": 10, "final_evaluations": 14, "finished_epoch": 1})
    def reject(_):
        raise ValueError("Synthetic frozen identity mismatch")
    monkeypatch.setattr(analysis, "_verify_completed", reject)
    output = tmp_path / "ready.zip"
    with pytest.raises(ValueError, match="identity mismatch"):
        delivery.package(study, output, root=tmp_path)
    assert not output.exists()


def test_real_verify_adapter_passes_completed_true(tmp_path, monkeypatch):
    import types
    received = []
    fake = types.SimpleNamespace(verify=lambda study, **kwargs: received.append((study, kwargs)) or {"verified": True})
    monkeypatch.setattr(analysis.importlib, "import_module", lambda name: fake if name == "local_study" else pytest.fail(name))
    assert analysis._verify_completed(tmp_path) == {"verified": True}
    assert received == [(tmp_path, {"completed": True})]


def test_synthetic_complete_report_pairs_same_members_without_text(tmp_path, monkeypatch):
    study, _, calls = complete_fixture(tmp_path, monkeypatch)
    write(study / "finer_ace/result.json", {"status": "complete", "score": 1, "capacity_policy": "reject_update",
          "item_capacity_rejections": 2, "history": [{"epoch": 1, "status": "complete", "item_capacity_rejections": 2}]})
    result = analysis.build_analysis(study, final=True, repeats=20)
    assert calls == [study]
    assert result["selection_complete"] == 10 and result["final_evaluations_verified"] == 14
    assert all(metric["delta_pp"] == metric["ci_low_pp"] == metric["ci_high_pp"] == 0
               for comparison in result["paired_comparisons"] for metric in comparison["metrics"].values())
    assert "FINAL_QUESTION_MUST_NOT_ESCAPE" not in json.dumps(result)
    assert result["arms"][1]["history"][0]["item_capacity_rejections"] == 2
    assert result["arms"][1]["history"][0]["capacity_policy"] == "reject_update"
    text = analysis.render_report(result)
    assert "最终官方均分" in text and "整批拒绝rejected_capacity" in text
    assert "成功completion调用" in text and "成功逻辑调用" not in text


def test_pairing_rejects_missing_ids_and_resamples_whole_scenarios():
    with pytest.raises(analysis.AnalysisError, match="Paired IDs"):
        analysis.paired_interval({"0": 0}, {"1": 1}, "finer", repeats=20)
    base = {"a_1": 0, "a_2": 0, "a_3": 0, "b_1": 0, "b_2": 0, "b_3": 0}
    changed = {**base, "a_1": 1, "a_2": 1, "a_3": 1}
    first = analysis.paired_interval(base, changed, "appworld", repeats=1000)
    assert first == analysis.paired_interval(base, dict(reversed(list(changed.items()))), "appworld", repeats=1000)
    assert first["units"] == 2 and first["task_count"] == 6
    assert first["metrics"]["TGC"] == first["metrics"]["SGC"] == {"delta_pp": 50, "ci_low_pp": 0, "ci_high_pp": 100}
    with pytest.raises(analysis.AnalysisError, match="complete three-task"):
        analysis.paired_interval({"a_1": 0, "a_2": 0}, {"a_1": 1, "a_2": 1}, "appworld", repeats=20)


def test_cached_source_seconds_not_mistaken_for_actual_elapsed(tmp_path):
    path = tmp_path / "events.jsonl"
    row = {"cache_hit": True, "usage": {"prompt_tokens": 8, "completion_tokens": 2, "total_tokens": 10},
           "phase": "learning_and_validation", "elapsed_seconds": .25, "seconds": 999}
    path.write_text(json.dumps(row) + "\n")
    result = analysis.completion_accounting(path)
    assert result["successful_completions"]["summed_call_elapsed_seconds"] == .25
    assert result["cache_hits"]["calls"] == 1 and result["uncached_successful"]["calls"] == 0
    assert result["successful_completions"]["tokens"]["total_tokens"] == 10


def test_capacity_rejection_is_separate_from_failed_training(tmp_path):
    workspace = tmp_path / "finer_ace"
    item = workspace / "learning/epoch_001/item_00000"
    write(item / "record.json", {"status": "rejected_capacity"})
    write(item / "update_outcome.json", {"outcome": "rejected_capacity"})
    for attempt in (1, 2):
        write(item / f"curator_error_{attempt:02d}.json", {"attempt": attempt, "error_class": "ACEError",
              "detail": "Playbook rendered UTF-8 byte limit exceeded: actual=12005, limit=12000, excess=5. PRIVATE_DETAIL"})
    result = analysis.learning_metadata(workspace, "ace")
    assert result["record_statuses"] == {"rejected_capacity": 1}
    assert result["update_outcomes"] == {"rejected_capacity": 1}
    assert result["whole_update_capacity_rejections"] == 1
    assert result["outcome_capacity_rejections"] == 1 and result["capacity_counts_consistent"]
    assert result["capacity_candidate_error_attempts"] == 2 and result["capacity_candidate_error_cases"] == 1
    assert result["capacity_rejections"][0]["excess"] == 5
    assert "PRIVATE_DETAIL" not in json.dumps(result)


def add_ledger(study):
    db = sqlite3.connect(study / "usage.sqlite3")
    db.execute("CREATE TABLE local_backend(id INTEGER,backend TEXT)")
    db.execute("INSERT INTO local_backend VALUES(1,'local_openai')")
    db.execute("CREATE TABLE requests(id TEXT,cache_key TEXT,created REAL,status TEXT,charged REAL,reserved REAL,metadata TEXT,response TEXT)")
    metadata = {"purpose": "finer:ace:synthetic:learning_and_validation", "prompt_tokens_checked": 5}
    response = {"text": "RAW_LEDGER_TEXT_MUST_NOT_ESCAPE", "metadata": {"usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
                "seconds": .75, "finish_reason": "stop", "output_usable": True, "raw_output_sha256": "abc"}}
    db.execute("INSERT INTO requests VALUES(?,?,?,?,?,?,?,?)", ("id1", "cache1", 1, "complete", 0, 0, json.dumps(metadata), json.dumps(response)))
    db.execute("INSERT INTO requests VALUES(?,?,?,?,?,?,?,?)", ("id2", "cache2", 2, "uncertain", 0, 0, json.dumps(metadata), None))
    db.commit()
    db.close()


def test_local_ledger_status_tokens_and_time_are_not_response_text(tmp_path):
    study, reg = make_registry(tmp_path)
    add_ledger(study)
    result = analysis.ledger_accounting(study, reg)
    assert result["by_status"] == {"complete": 1, "uncertain": 1}
    assert result["actual_generations"] == 1 and result["reserved_or_sent_requests"] == 2
    assert result["complete_generation_tokens"]["total_tokens"] == 7
    assert result["summed_completed_request_roundtrip_seconds"] == .75
    assert "RAW_LEDGER_TEXT" not in json.dumps(result)


def test_package_keeps_full_training_audit_and_excludes_final_text_and_histories(tmp_path, monkeypatch):
    study, reg, calls = complete_fixture(tmp_path, monkeypatch)
    item = study / "finer_ace/learning/epoch_001/item_00000"
    write(item / "record.json", {"status": "complete"})
    training = b'{"query":"SYNTHETIC_TRAINING_AUDIT","reference":"training-only fixture"}\n'
    (item / "generator.json").write_bytes(training)
    write(item / "curator_01.json", {"response": "synthetic learning candidate"})
    write(study / "finer_ace/training_evidence/page.json", {"split": "train", "evidence": "fixture"})
    write(study / "finer_ace/episodes/test/should_not_ship.json", {"query": "UNSELECTED_FINAL_EPISODE"})
    write(tmp_path / "runs/old_api/result.json", {"old": "OLD_API_RESULT_MUST_NOT_ESCAPE"})
    add_ledger(study)
    # A synthetic amendment chain is referenced by SHA, never copied as old
    # benchmark scores; engineering scripts/tests/design are archive members.
    import hashlib
    for name in delivery.ENGINEERING_FILES:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# synthetic engineering support\n")
    old_evidence = tmp_path / "reports/old_capacity_result.json"
    write(old_evidence, {"score": "OLD_API_RESULT_MUST_NOT_ESCAPE"})
    previous = tmp_path / "reports/previous_amendment.json"
    write(previous, {"evidence_sha256": {"reports/old_capacity_result.json": hashlib.sha256(old_evidence.read_bytes()).hexdigest()}})
    parent_registry = {"fixture_parent": True}
    write(tmp_path / "runs/old_api/registry.json", parent_registry)
    write(tmp_path / "runs/old_api/registry_digest.json", {"digest": analysis.digest(parent_registry)})
    current = tmp_path / "reports/current_amendment.json"
    write(current, {"parent_study": "runs/old_api", "parent_registry_digest": analysis.digest(parent_registry),
          "previous_amendment": {"path": "reports/previous_amendment.json", "sha256": hashlib.sha256(previous.read_bytes()).hexdigest()}})
    reg["engineering_amendment"] = {"path": "reports/current_amendment.json", "sha256": hashlib.sha256(current.read_bytes()).hexdigest()}
    reg["protocols"]["finer"]["capacity_policy"] = "reject_update"
    write(study / "registry.json", reg)
    write(study / "registry_digest.json", {"digest": analysis.digest(reg)})
    write(study / "STUDY_COMPLETED.json", {"complete": True, "registry_digest": analysis.digest(reg),
          "selections": 10, "final_evaluations": 14, "finished_epoch": 1})
    review_fixture = final_review_fixture(tmp_path, monkeypatch, study, reg, calls)
    review_path, review = review_fixture[2], review_fixture[3]
    # Packaging must use the reviewed bytes, with no new renderer/timestamp.
    monkeypatch.setattr(analysis, "figure_artifacts", lambda *_a, **_k: pytest.fail("Package regenerated reviewed figures"))
    output = tmp_path / "local_delivery.zip"
    result = delivery.package(study, output, root=tmp_path, repeats=20, review_path=review_path)
    assert result["status"] == "delivery_ready" and result["execution_status"] == "execution_complete_verified"
    assert calls == [study, study, study]
    with zipfile.ZipFile(output) as archive:
        names = archive.namelist()
        assert archive.read("evidence/finer_ace/learning/epoch_001/item_00000/generator.json") == training
        assert "evidence/finer_ace/training_evidence/page.json" in names
        assert set(delivery.ENGINEERING_FILES).issubset(names)
        assert "configs/requirements-appworld.lock" in names and "configs/requirements-research.lock" in names
        runtime_lock = archive.read("configs/requirements-local-inference-core.lock")
        assert b"torch==2.9.0+cu128" in runtime_lock and b"transformers==4.56.2" in runtime_lock
        references = json.loads(archive.read("provenance/engineering_chain_references.json"))["references"]
        assert {row["path"] for row in references} >= {"reports/current_amendment.json", "reports/previous_amendment.json", "reports/old_capacity_result.json", "runs/old_api/registry.json"}
        assert "reports/old_capacity_result.json" not in names
        assert not any("old_api" in name or "paper" in name or name.endswith(".sqlite3") for name in names)
        content = b"\n".join(archive.read(name) for name in names)
        for forbidden in (b"FINAL_QUESTION_MUST_NOT_ESCAPE", b"FINAL_REFERENCE_MUST_NOT_ESCAPE", b"UNSELECTED_FINAL_EPISODE", b"RAW_LEDGER_TEXT_MUST_NOT_ESCAPE", b"OLD_API_RESULT_MUST_NOT_ESCAPE"):
            assert forbidden not in content
        requests = json.loads(archive.read("logs/ledger_requests_without_text.json"))
        assert requests[0]["id"] == "id1" and requests[0]["response_metadata"]["usage"]["total_tokens"] == 7
        assert requests[1]["status"] == "uncertain"
        manifest = json.loads(archive.read("MANIFEST.json"))
        assert manifest["status"] == manifest["delivery_status"] == "delivery_ready"
        assert manifest["execution_status"] == "execution_complete_verified"
        final = review["final_analysis"]
        for field, alias in (("statistics", "analysis/analysis.json"), ("report", "analysis/analysis.md"), ("figure_manifest", "analysis/figures/manifest.json")):
            path = final[field]["path"]
            assert archive.read(alias) == archive.read("review/" + path) == (tmp_path / path).read_bytes()
        assert archive.read("review/" + review_path.relative_to(tmp_path).as_posix()) == review_path.read_bytes()
        assert "analysis/figures/paired_differences.svg" in names
        import hashlib
        for name, expected in manifest["members_sha256"].items():
            assert hashlib.sha256(archive.read(name)).hexdigest() == expected


def test_tampered_source_or_credential_like_content_refuses_archive(tmp_path, monkeypatch):
    study, reg, calls = complete_fixture(tmp_path, monkeypatch)
    review_path = final_review_fixture(tmp_path, monkeypatch, study, reg, calls, repeats=10)[2]
    source = study / "source_snapshot/src/rsi/fixture.py"
    original = source.read_bytes()
    source.write_bytes(b"tampered")
    with pytest.raises(delivery.DeliveryError, match="snapshot SHA256"):
        delivery.package(study, tmp_path / "tampered.zip", root=tmp_path, repeats=10, review_path=review_path)
    source.write_bytes(original)
    (tmp_path / delivery.TOOLS[0]).write_bytes(b"token=" + b"sk-" + b"x" * 32)
    with pytest.raises(delivery.DeliveryError, match="Credential-like"):
        delivery.package(study, tmp_path / "secret.zip", root=tmp_path, repeats=10, review_path=review_path)
    assert not (tmp_path / "tampered.zip").exists() and not (tmp_path / "secret.zip").exists()


def test_training_symlink_and_output_overwrite_are_rejected(tmp_path, monkeypatch):
    study, reg, calls = complete_fixture(tmp_path, monkeypatch)
    review_path = final_review_fixture(tmp_path, monkeypatch, study, reg, calls, repeats=10)[2]
    target = tmp_path / "outside.json"
    target.write_text("{}")
    tree = study / "finer_ace/learning"
    tree.mkdir()
    (tree / "generator.json").symlink_to(target)
    with pytest.raises(delivery.DeliveryError, match="symlink|escapes"):
        delivery.package(study, tmp_path / "symlink.zip", root=tmp_path, repeats=10, review_path=review_path)
    output = tmp_path / "existing.zip"
    output.write_bytes(b"keep existing artifact")
    with pytest.raises(delivery.DeliveryError, match="new .zip"):
        delivery.package(study, output, root=tmp_path)
    assert output.read_bytes() == b"keep existing artifact"


def test_draft_figures_preserve_recorded_numbers_and_never_plot_final_scores(tmp_path):
    study, _ = make_registry(tmp_path)
    workspace = study / "finer_ace"
    write(workspace / "result.json", {"status": "interrupted", "score": .5})
    item = workspace / "learning/epoch_001/item_00000"
    write(item / "record.json", {"status": "rejected_capacity"})
    write(item / "update_outcome.json", {"outcome": "rejected_capacity"})
    (item / "playbook.md").write_bytes(b"abc")
    for attempt in (1, 2):
        write(item / f"curator_error_{attempt:02d}.json", {"attempt": attempt, "detail": "Playbook rendered UTF-8 byte limit exceeded: actual=12005, limit=12000, excess=5"})
    events = [{"cache_hit": False, "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
               "phase": "learning_and_validation", "elapsed_seconds": .75, "seconds": .75},
              {"cache_hit": True, "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
               "phase": "learning_and_validation", "elapsed_seconds": .03, "seconds": 999}]
    (workspace / "completion_events.jsonl").write_text("\n".join(json.dumps(row) for row in events))
    (workspace / "evaluation_test.json").write_text("FINAL_FILE_MUST_NOT_BE_PARSED")
    result = analysis.build_analysis(study)
    # A stale/injected comparison does not turn a draft into a final-score plot.
    result["paired_comparisons"] = [{"forbidden": "UNVERIFIED_FINAL_SCORE"}]
    data = analysis.chart_data(result)
    resource = next(row for row in data["resources"] if row["arm"] == "finer/ace")
    assert resource["uncached_tokens"] == resource["cache_hit_tokens"] == 7
    assert resource["uncached_seconds"] == .75 and resource["cache_hit_seconds"] == .03
    context = next(row for row in data["contexts"] if row["arm"] == "finer/ace")
    assert context["points"][0]["bytes"] == 3
    capacity = next(row for row in data["capacity"] if row["arm"] == "finer/ace")
    assert (capacity["candidate_capacity_errors"], capacity["whole_update_rejections"], capacity["failed_or_stopped_records"]) == (2, 1, 0)
    assert not data["final_score_figures"] and "final_scores" not in data and "paired_comparisons" not in data
    artifacts = analysis.figure_artifacts(result)
    assert "final_scores.svg" not in artifacts and "paired_differences.svg" not in artifacts
    assert b"UNVERIFIED_FINAL_SCORE" not in b"\n".join(artifacts.values())
    assert artifacts["completion_costs.png"].startswith(b"\x89PNG\r\n\x1a\n")
    assert artifacts["completion_costs.pdf"].startswith(b"%PDF-")
    assert b"INCOMPLETE DRAFT" in artifacts["completion_costs.svg"]
    manifest = json.loads(artifacts["manifest.json"])
    import hashlib
    assert len(manifest["captions"]) == 4
    for name, expected in manifest["members_sha256"].items():
        assert hashlib.sha256(artifacts[name]).hexdigest() == expected


def test_final_figures_include_direct_ace_mce_pair_and_require_verified_evidence(tmp_path, monkeypatch):
    study, _, calls = complete_fixture(tmp_path, monkeypatch)
    result = analysis.build_analysis(study, final=True, repeats=20)
    assert calls == [study]
    direct = [row for row in result["paired_comparisons"] if row["reference"] == "ace" and row["candidate"] == "mce"]
    assert len(direct) == 3 and {row["dataset"] for row in direct} == {"finer", "appworld"}
    artifacts = analysis.figure_artifacts(result, formats=("svg",))
    assert "final_scores.svg" in artifacts and "paired_differences.svg" in artifacts
    assert b"VERIFIED FINAL" in artifacts["final_scores.svg"]
    data = json.loads(artifacts["chart_data.json"])
    assert data["final_score_figures"] and len(data["final_scores"]) == 14
    result["identity_verification"] = None
    with pytest.raises(analysis.AnalysisError, match="completed verification"):
        analysis.chart_data(result)


def test_analysis_environment_delegates_only_official_completed_verification(tmp_path, monkeypatch):
    import types
    received = []
    def missing_dependencies(_name):
        raise ModuleNotFoundError("Synthetic missing AppWorld dependency")
    def run(command, **kwargs):
        received.append((command, kwargs))
        return types.SimpleNamespace(returncode=0, stdout=json.dumps({"valid": True, "completed": True}))
    monkeypatch.setattr(analysis.importlib, "import_module", missing_dependencies)
    monkeypatch.setattr(analysis.subprocess, "run", run)
    assert analysis._verify_completed(tmp_path) == {"valid": True, "completed": True}
    command, kwargs = received[0]
    assert Path(command[0]).name == "python" and ".venv-appworld" in command[0]
    assert command[1:] == [str(analysis.ROOT / "scripts/local_study.py"), "verify", "--study", str(tmp_path), "--completed"]
    assert kwargs["timeout"] == 600 and kwargs["capture_output"] is True
    monkeypatch.setattr(analysis.subprocess, "run", lambda *_args, **_kwargs: types.SimpleNamespace(returncode=1))
    with pytest.raises(analysis.AnalysisError, match="Official completed verification failed"):
        analysis._verify_completed(tmp_path)


def test_plot_formats_reject_invalid_or_duplicate_choices(tmp_path):
    study, _ = make_registry(tmp_path)
    result = analysis.build_analysis(study)
    for formats in ((), ("svg", "svg"), ("html",)):
        with pytest.raises(analysis.AnalysisError, match="distinct SVG/PNG/PDF"):
            analysis.figure_artifacts(result, formats=formats)


def test_finer_fractional_official_scores_are_not_binary_accuracy(tmp_path):
    base = {"0": 0, "1": .5, "2": 1}
    changed = {"0": .5, "1": .75, "2": 1}
    interval = analysis.paired_interval(base, changed, "finer", repeats=100)
    assert set(interval["metrics"]) == {"official_mean_token_match"}
    assert interval["metrics"]["official_mean_token_match"]["delta_pp"] == 25
    assert interval["resampling_unit"] == "example"
    path = tmp_path / "fractional_scores.json"
    write(path, {"split": "test", "count": 3, "score": .75,
                 "per_example_scores": [{"id": key, "score": value, "format_error": False} for key, value in changed.items()]})
    summary, saved = analysis.load_scores(path, "finer", "test", list(changed))
    assert saved == changed and summary["score"] == .75
    assert summary["score_metric"] == "official_mean_token_match" and summary["fully_correct"] == 1


def test_report_distinguishes_phase_roundtrip_and_selection_wallclock(tmp_path):
    study, _ = make_registry(tmp_path)
    workspace = study / "finer_ace"
    write(workspace / "result.json", {"status": "complete", "score": .5, "learning_seconds": 17})
    rows = [{"cache_hit": False, "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
             "phase": "learning_and_validation", "elapsed_seconds": .75},
            {"cache_hit": True, "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
             "phase": "test", "elapsed_seconds": .25}]
    (workspace / "completion_events.jsonl").write_text("\n".join(json.dumps(row) for row in rows))
    add_ledger(study)
    report = analysis.render_report(analysis.build_analysis(study))
    assert "选择阶段墙钟/秒（含训练+验证）" in report
    assert "| finer/ace | learning_and_validation | 1 | 1 | 0 | 7 | 0 | 0.75 | 0 |" in report
    assert "| finer/ace | test | 1 | 0 | 1 | 0 | 7 | 0 | 0.25 |" in report
    assert "已记账完成请求往返耗时合计：0.75秒" in report
    assert "真实生成耗时合计" not in report and "学习耗时/秒" not in report
    assert "受方法执行顺序影响" in report and "方法固有效率" in report


def test_figure_statistics_binding_excludes_only_timestamp(tmp_path):
    study, _ = make_registry(tmp_path)
    result = analysis.build_analysis(study)
    expected = analysis.statistics_digest(result)
    changed_time = {**result, "generated_beijing": "different render time"}
    assert analysis.statistics_digest(changed_time) == expected
    assert analysis.statistics_digest({**result, "selection_complete": 1}) != expected
    artifacts = analysis.figure_artifacts(result, formats=("svg",))
    data, manifest = (json.loads(artifacts[name]) for name in ("chart_data.json", "manifest.json"))
    assert data["source_statistics_sha256"] == manifest["source_statistics_sha256"] == expected
    assert len(manifest["figures"]) == 4
    import hashlib
    for figure in manifest["figures"]:
        assert figure["source_statistics_sha256"] == expected
        assert manifest["layout_checks"][figure["name"]]["visible_text_within_canvas"]
        assert not manifest["layout_checks"][figure["name"]]["outside_text"]
        for fmt, ref in figure["files"].items():
            assert ref["path"] == figure["name"] + "." + fmt
            assert hashlib.sha256(artifacts[ref["path"]]).hexdigest() == ref["sha256"]


def test_execution_complete_without_review_never_creates_delivery_path(tmp_path, monkeypatch):
    study, _, calls = complete_fixture(tmp_path, monkeypatch)
    output = tmp_path / "new_delivery_directory/ready.zip"
    with pytest.raises(delivery.DeliveryError, match="review is required"):
        delivery.package(study, output, root=tmp_path, repeats=20)
    assert calls == [study]
    assert not output.exists() and not output.parent.exists()


def test_package_rejects_reviewed_file_change_before_any_output(tmp_path, monkeypatch):
    study, reg, calls = complete_fixture(tmp_path, monkeypatch)
    fixture = final_review_fixture(tmp_path, monkeypatch, study, reg, calls)
    narrative = tmp_path / fixture[3]["final_analysis"]["report"]["path"]
    narrative.write_text(narrative.read_text() + "\n审阅后更改，必须重新审阅。")
    output = tmp_path / "unchanged_delivery_directory/ready.zip"
    with pytest.raises(analysis.AnalysisError, match="SHA256 mismatch"):
        delivery.package(study, output, root=tmp_path, repeats=20, review_path=fixture[2])
    assert not output.exists() and not output.parent.exists()


def test_package_accepts_real_generated_figures_with_exact_reviewed_bytes(tmp_path, monkeypatch):
    study, reg, calls = complete_fixture(tmp_path, monkeypatch)
    fixture = final_review_fixture(tmp_path, monkeypatch, study, reg, calls)
    # A real plotting run of SYNTHETIC final statistics, never live benchmark data.
    figures = analysis.figure_artifacts(fixture[4], formats=("svg", "png", "pdf"))
    directory = fixture[5].parent
    for name, content in figures.items():
        (directory / name).write_bytes(content)
    import hashlib
    fixture[3]["final_analysis"]["figure_manifest"]["sha256"] = hashlib.sha256(fixture[5].read_bytes()).hexdigest()
    write(fixture[2], fixture[3])
    monkeypatch.setattr(analysis, "figure_artifacts", lambda *_a, **_k: pytest.fail("Packaging rerendered figures"))
    output = tmp_path / "real_synthetic_figures.zip"
    result = delivery.package(study, output, root=tmp_path, repeats=20, review_path=fixture[2])
    assert result["status"] == "delivery_ready"
    with zipfile.ZipFile(output) as archive:
        for name, content in figures.items():
            assert archive.read("analysis/figures/" + name) == content
        manifest = json.loads(archive.read("MANIFEST.json"))
        stats_sha = hashlib.sha256(archive.read("analysis/analysis.json")).hexdigest()
        assert manifest["reviewed_statistics_sha256"] == stats_sha
        for name, expected in manifest["members_sha256"].items():
            assert hashlib.sha256(archive.read(name)).hexdigest() == expected


def test_supplementary_review_sources_keep_sha_only_without_historical_payload(tmp_path, monkeypatch):
    study, reg, calls = complete_fixture(tmp_path, monkeypatch)
    fixture = final_review_fixture(tmp_path, monkeypatch, study, reg, calls)
    old = tmp_path / "reports/old_api_scores.json"
    write(old, {"old_score": "OLD_API_RESULT_MUST_NOT_ESCAPE"})
    import hashlib
    ref = {"path": old.relative_to(tmp_path).as_posix(), "sha256": hashlib.sha256(old.read_bytes()).hexdigest()}
    fixture[3]["semantic_source_audit"]["evidence_files"] = [ref]
    write(fixture[2], fixture[3])
    output = tmp_path / "sha_only_sources.zip"
    delivery.package(study, output, root=tmp_path, repeats=20, review_path=fixture[2])
    with zipfile.ZipFile(output) as archive:
        names = archive.namelist()
        assert "review/" + ref["path"] not in names
        assert b"OLD_API_RESULT_MUST_NOT_ESCAPE" not in b"\n".join(archive.read(name) for name in names)
        audit_metadata = json.loads(archive.read("analysis/delivery_readiness.json"))
        assert audit_metadata["external_evidence_references"] == [ref]
