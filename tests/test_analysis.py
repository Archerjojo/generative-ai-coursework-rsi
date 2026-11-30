"""Synthetic score-only fixtures verify reporting; none is a benchmark result."""
import importlib.util
import json
from pathlib import Path
import sqlite3

import pytest


SPEC = importlib.util.spec_from_file_location("analyze_results", Path(__file__).resolve().parents[1] / "scripts" / "analyze_results.py")
analysis = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analysis)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def evaluation(scores, split="test", dataset="finer"):
    result = {"split": split, "count": len(scores), "score": sum(scores.values()) / len(scores),
              "per_example_scores": [{"id": key, "score": value, "format_error": False} for key, value in scores.items()]}
    if dataset == "appworld":
        groups = analysis.scenario_groups(scores)
        result["metrics"] = {"task_goal_completion": result["score"] * 100,
                             "scenario_goal_completion": sum(all(scores[key] for key in ids) for ids in groups.values()) * 100 / len(groups)}
    return result


def frozen_run(root, dataset, method, scores, split="test"):
    workspace = root / "runs" / f"formal_{dataset}_{method}"
    manifest = {"protocol": {"stage": "formal", "dataset": dataset, "method": method}}
    if dataset == "appworld":
        manifest["test_ids"] = {split: list(scores)}
    write_json(workspace / "experiment.json", manifest)
    write_json(workspace / "frozen.json", {"identity_digest": analysis.canonical_digest(manifest), "test_used_for_selection": False})
    write_json(workspace / f"evaluation_{split}.json", evaluation(scores, split, dataset))
    return workspace


def test_identical_paired_scores_have_exact_zero_interval():
    scores = {"0": 0, "1": 1, "2": 0.5}
    result = analysis.paired_bootstrap(scores, scores, dataset="finer", repeats=250)
    assert result["metrics"]["accuracy"] == {"delta_pp": 0, "ci_low_pp": 0, "ci_high_pp": 0}


def test_paired_bootstrap_aligns_shuffled_ids_and_is_reproducible():
    reference = {"0": 0, "1": 1, "2": 0}
    candidate = {"2": 1, "0": 1, "1": 1}
    first = analysis.paired_bootstrap(reference, candidate, dataset="finer", repeats=300, seed=3)
    second = analysis.paired_bootstrap(reference, dict(reversed(list(candidate.items()))), dataset="finer", repeats=300, seed=3)
    assert first == second
    assert first["metrics"]["accuracy"]["delta_pp"] == pytest.approx(200 / 3)


@pytest.mark.parametrize("candidate", [{"0": 1}, {"0": 1, "2": 0}, {}])
def test_pairing_rejects_missing_extra_or_empty_ids(candidate):
    with pytest.raises(analysis.AnalysisError, match="IDs differ"):
        analysis.paired_bootstrap({"0": 0, "1": 1}, candidate, dataset="finer", repeats=10)


def test_appworld_resamples_complete_scenarios_not_independent_tasks():
    base = {"a_1": 0, "a_2": 0, "a_3": 0, "b_1": 0, "b_2": 0, "b_3": 0}
    candidate = {**base, "a_1": 1, "a_2": 1, "a_3": 1}
    result = analysis.paired_bootstrap(base, candidate, dataset="appworld", repeats=1000)
    assert result["resampling_units"] == 2
    assert result["task_count"] == 6
    assert result["metrics"]["TGC"] == result["metrics"]["SGC"] == {"delta_pp": 50, "ci_low_pp": 0, "ci_high_pp": 100}


def test_incomplete_scenario_or_nonbinary_score_is_rejected():
    for bad in ({"a_1": 1, "a_2": 1}, {"a_1": 1, "a_2": 0.5, "a_3": 0}, {"a_1": 1, "a_2": 1, "a_4": 1}):
        with pytest.raises(analysis.AnalysisError):
            analysis.paired_bootstrap(bad, bad, dataset="appworld", repeats=10)


def test_tgc_and_sgc_differences_are_computed_separately():
    base = {"a_1": 0, "a_2": 0, "a_3": 0}
    candidate = {"a_1": 1, "a_2": 1, "a_3": 0}
    result = analysis.paired_bootstrap(base, candidate, dataset="appworld", repeats=100)
    assert result["metrics"]["TGC"]["delta_pp"] == pytest.approx(200 / 3)
    assert result["metrics"]["SGC"]["delta_pp"] == 0


def test_evaluation_rejects_duplicate_id_count_mismatch_and_wrong_aggregate(tmp_path):
    path = tmp_path / "evaluation_test.json"
    good = evaluation({"0": 0, "1": 1})
    bad_values = [dict(good, count=3), dict(good, count=2.0), dict(good, score=1),
                  dict(good, per_example_scores=[{"score": 1, "format_error": False}]),
                  dict(good, per_example_scores=[good["per_example_scores"][0]] * 2)]
    for bad in bad_values:
        write_json(path, bad)
        with pytest.raises(analysis.AnalysisError):
            analysis.load_evaluation(path, dataset="finer", split="test")


def test_official_appworld_metrics_must_match_cluster_recomputation(tmp_path):
    path = tmp_path / "evaluation_test_normal.json"
    raw = evaluation({"a_1": 1, "a_2": 1, "a_3": 0}, "test_normal", "appworld")
    raw["metrics"]["scenario_goal_completion"] = 100
    write_json(path, raw)
    with pytest.raises(analysis.AnalysisError, match="scenario_goal_completion"):
        analysis.load_evaluation(path, dataset="appworld", split="test_normal")


def test_missing_real_results_remain_pending_and_do_not_generate_numeric_tex(tmp_path):
    report = analysis.analyze(tmp_path, repeats=10, finer_test_count=2)
    assert len(report["formal_results"]) == 14
    assert all(row["status"] == "PENDING" for row in report["formal_results"])
    analysis.write_reports(report, tmp_path / "reports", tex_output=tmp_path / "results.tex", figures=False)
    assert "\\begin{table}" not in (tmp_path / "results.tex").read_text()
    assert report["monetary_cost"] is None


def test_formal_evaluations_require_matching_frozen_identity_and_full_ids(tmp_path):
    workspace = frozen_run(tmp_path, "finer", "baseline", {"0": 0, "1": 1})
    report = analysis.analyze(tmp_path, repeats=20, finer_test_count=2)
    assert report["formal_results"][0]["score_percent"] == 50
    (workspace / "experiment.json").write_text('{"protocol":{"stage":"pilot"}}')
    with pytest.raises(analysis.AnalysisError, match="identity mismatch"):
        analysis.analyze(tmp_path, repeats=20, finer_test_count=2)


def test_changed_frozen_formal_manifest_is_rejected(tmp_path):
    workspace = frozen_run(tmp_path, "finer", "baseline", {"0": 0, "1": 1})
    manifest = json.loads((workspace / "experiment.json").read_text())
    manifest["protocol"]["seed"] = 999
    write_json(workspace / "experiment.json", manifest)
    with pytest.raises(analysis.AnalysisError, match="Frozen experiment identity mismatch"):
        analysis.analyze(tmp_path, repeats=20, finer_test_count=2)


def test_registered_bootstrap_settings_cannot_silently_change(tmp_path):
    write_json(tmp_path / "runs" / "FORMAL_REGISTRY.json", {"registered_before_any_final_test": True,
               "bootstrap_draws": 10_000, "analysis_seed": 20261123})
    with pytest.raises(analysis.AnalysisError, match="registered analysis"):
        analysis.analyze(tmp_path, repeats=20, finer_test_count=2)


def test_incomplete_formal_coverage_is_refused_instead_of_paired_subset(tmp_path):
    frozen_run(tmp_path, "finer", "baseline", {"0": 0, "1": 1})
    frozen_run(tmp_path, "finer", "mce", {"0": 1})
    with pytest.raises(analysis.AnalysisError, match="full coverage"):
        analysis.analyze(tmp_path, repeats=20, finer_test_count=2)


def test_usage_keeps_cache_tokens_phase_and_actual_elapsed_separate(tmp_path):
    path = tmp_path / "completion_events.jsonl"
    events = [
        {"phase": "learning_and_validation", "cache_hit": False, "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}, "elapsed_seconds": 4, "seconds": 4},
        {"phase": "test", "cache_hit": True, "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}, "elapsed_seconds": 0.01, "seconds": 4},
        {"phase": "test", "cache_hit": False, "usage": {"prompt_tokens": 20, "completion_tokens": 3, "total_tokens": 23}, "elapsed_seconds": 5, "seconds": 5},
    ]
    path.write_text("\n".join(json.dumps(event) for event in events))
    report = analysis.completion_accounting(path)
    assert report["logical_calls"] == 3
    assert report["api_calls"] == 2
    assert report["logical_tokens"]["total_tokens"] == 47
    assert report["api_tokens"]["total_tokens"] == 35
    assert report["cache_hit_tokens"]["total_tokens"] == 12
    assert report["by_phase"]["test"]["logical_summed_call_elapsed_seconds"] == pytest.approx(5.01)
    assert report["cache_hit_summed_call_elapsed_seconds"] == 0.01
    assert report["actual_monetary_cost"] is None


def test_missing_usage_remains_unknown_instead_of_zero(tmp_path):
    path = tmp_path / "events.jsonl"
    path.write_text(json.dumps({"cache_hit": False, "usage": {}}) + "\n")
    report = analysis.completion_accounting(path)
    assert report["api_calls"] == 1
    assert report["api_tokens"]["total_tokens"] is None
    assert report["api_summed_call_elapsed_seconds"] is None


def test_analysis_never_reads_result_artifacts_or_task_files(tmp_path):
    workspace = frozen_run(tmp_path, "finer", "baseline", {"0": 0, "1": 1})
    # Invalid JSON proves neither the result artifact nor the hypothetical data is parsed.
    (workspace / "result.json").write_text("do not read learned training content")
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "test.json").write_text("do not read labels")
    report = analysis.analyze(tmp_path, repeats=10, finer_test_count=2)
    assert report["formal_results"][0]["status"] == "complete"


def test_paired_comparison_uses_scores_by_id_in_completed_formal_runs(tmp_path):
    frozen_run(tmp_path, "finer", "baseline", {"0": 0, "1": 1})
    frozen_run(tmp_path, "finer", "mce", {"1": 1, "0": 1})
    report = analysis.analyze(tmp_path, repeats=50, finer_test_count=2)
    comparison = next(row for row in report["paired_comparisons"] if row["dataset"] == "finer" and row["method"] == "mce" and row["reference"] == "baseline")
    assert comparison["status"] == "complete"
    assert comparison["metrics"]["accuracy"]["delta_pp"] == 50


def test_publication_figures_render_saved_scores_and_intervals_only_in_temporary_workspace(tmp_path):
    pytest.importorskip("matplotlib")
    frozen_run(tmp_path, "finer", "baseline", {"0": 0, "1": 1})
    frozen_run(tmp_path, "finer", "mce", {"0": 1, "1": 1})
    for method, scores in (("baseline", {"a_1": 0, "a_2": 0, "a_3": 0}),
                           ("mce", {"a_1": 1, "a_2": 1, "a_3": 0})):
        frozen_run(tmp_path, "appworld", method, scores, "test_normal")
    report = analysis.analyze(tmp_path, repeats=20, finer_test_count=2)
    result = analysis.make_figures(report, tmp_path / "synthetic_software_check_only")
    assert result["status"] == "complete"
    assert len(result["paths"]) == 4
    assert all(Path(path).stat().st_size > 1000 for path in result["paths"])


def event_file(path, purpose, tokens, *, cached=False, phase="learning_and_validation", epoch_time=None):
    path.mkdir(parents=True, exist_ok=True)
    record = {"purpose": purpose + ":" + phase, "phase": phase, "cache_hit": cached,
              "usage": {"prompt_tokens": tokens - 2, "completion_tokens": 2, "total_tokens": tokens},
              "elapsed_seconds": 0.01 if cached else 1}
    if epoch_time is not None:
        record["epoch_time"] = epoch_time
    (path / "completion_events.jsonl").write_text(json.dumps(record) + "\n")


def fake_provider_ledger(root, records):
    path = root / "runs" / "relay_usage.sqlite3"
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE requests (metadata TEXT, status TEXT, response TEXT)")
        for purpose, status, tokens in records:
            usage = {"prompt_tokens": tokens - 2, "completion_tokens": 2, "total_tokens": tokens} if tokens is not None else None
            response = json.dumps({"text": "Generated training content must never enter the report", "metadata": {"usage": usage}}) if usage else None
            db.execute("INSERT INTO requests VALUES (?,?,?)", (json.dumps({"purpose": purpose}), status, response))


def test_recovery_keeps_selected_scores_and_counts_failed_attempt_overhead_and_unknown_tokens(tmp_path):
    selected = frozen_run(tmp_path, "finer", "mce", {"0": 0, "1": 1})
    attempt1 = tmp_path / "runs" / "attempts" / "formal_finer_mce_attempt1"
    attempt2 = tmp_path / "runs" / "attempts" / "formal_finer_mce_attempt2"
    selected_prefix = "finer:mce:formal_finer_mce_recovered"
    original_prefix, retry_prefix = "finer:mce:formal_finer_mce", "finer:mce:formal_finer_mce_retry1"
    event_file(selected, selected_prefix, 12, phase="test")
    event_file(attempt1, original_prefix, 23)
    event_file(attempt2, retry_prefix, 12, cached=True)
    write_json(attempt1 / "interrupted.json", {"error_class": "ProviderError"})
    write_json(attempt2 / "interrupted.json", {"error_class": "ProviderError"})
    # An obsolete evaluation must never substitute for the canonical score.
    write_json(attempt1 / "evaluation_test.json", evaluation({"0": 1, "1": 1}))
    write_json(selected / "recovery.json", {"attempt_paths": [str(attempt1.relative_to(tmp_path)), str(attempt2.relative_to(tmp_path))]})
    fake_provider_ledger(tmp_path, [
        (selected_prefix + ":test", "complete", 12),
        (original_prefix + ":learning_and_validation", "complete", 23),
        (original_prefix + ":learning_and_validation", "uncertain", None),
        (retry_prefix + ":learning_and_validation", "uncertain", None),
        ("finer:ace:unrelated:learning_and_validation", "complete", 999),
    ])
    (tmp_path / "runs" / "provider_diagnostics.jsonl").write_text(json.dumps({
        "purpose": retry_prefix + ":learning_and_validation", "error_class": "ProviderError",
        "detail": "Transport failure (ReadTimeout); reservation retained; no automatic retry"}) + "\n")
    report = analysis.analyze(tmp_path, repeats=20, finer_test_count=2)
    selected_result = next(row for row in report["formal_results"] if row["dataset"] == "finer" and row["method"] == "mce")
    assert selected_result["score_percent"] == 50
    account = next(row for row in report["accounting"] if row["dataset"] == "finer" and row["method"] == "mce")
    assert account["selected_work"]["api_tokens"]["total_tokens"] == 12
    assert account["recovery_overhead"]["api_tokens"]["total_tokens"] == 23
    assert account["all_attempts"]["api_tokens"]["total_tokens"] == 35
    assert account["all_attempts"]["logical_tokens"]["total_tokens"] == 47
    assert account["all_attempts"]["provider_ledger"]["requests"] == 4
    assert account["all_attempts"]["provider_ledger"]["by_status"]["uncertain"] == 2
    assert account["all_attempts"]["provider_ledger"]["requests_with_unknown_tokens"] == 2
    assert account["all_attempts"]["provider_ledger"]["unknown_request_tokens"] is None
    assert account["all_attempts"]["provider_ledger"]["all_request_tokens"] is None
    assert account["all_attempts"]["provider_ledger"]["known_request_token_subtotal"]["total_tokens"] == 35
    assert account["all_attempts"]["diagnostic_count"] == 1
    assert account["recovery_attempts"][0]["attempt_outcome"] == "interrupted"
    assert "Generated training content" not in json.dumps(report)
    assert account["all_attempts"]["actual_monetary_cost"] is None


def test_recovery_refuses_duplicate_or_missing_attempt_paths(tmp_path):
    selected = frozen_run(tmp_path, "finer", "mce", {"0": 0, "1": 1})
    attempt = tmp_path / "runs" / "attempts" / "old"
    attempt.mkdir(parents=True)
    relative = str(attempt.relative_to(tmp_path))
    for entries in ([relative, relative], ["runs/attempts/missing"], [str(tmp_path / "outside")]):
        write_json(selected / "recovery.json", {"attempt_paths": entries})
        with pytest.raises(analysis.AnalysisError):
            analysis.analyze(tmp_path, repeats=10, finer_test_count=2)


def test_recovery_shared_purpose_ledger_is_counted_once_and_not_guessed_per_attempt(tmp_path):
    selected = frozen_run(tmp_path, "finer", "mce", {"0": 0, "1": 1})
    attempt = tmp_path / "runs" / "attempts" / "old"
    prefix = "finer:mce:reused_workspace"
    event_file(selected, prefix, 12, epoch_time=2)
    event_file(attempt, prefix, 12, epoch_time=1)
    write_json(selected / "recovery.json", {"attempt_paths": [str(attempt.relative_to(tmp_path))]})
    fake_provider_ledger(tmp_path, [(prefix + ":learning_and_validation", "complete", 12),
                                  (prefix + ":learning_and_validation", "complete", 12),
                                  (prefix + ":learning_and_validation", "uncertain", None)])
    report = analysis.analyze(tmp_path, repeats=10, finer_test_count=2)
    account = next(row for row in report["accounting"] if row["dataset"] == "finer" and row["method"] == "mce")
    assert account["selected_work"]["api_tokens"]["total_tokens"] == 12
    assert account["recovery_overhead"]["api_tokens"]["total_tokens"] == 12
    assert account["all_attempts"]["api_tokens"]["total_tokens"] == 24
    ledger = account["all_attempts"]["provider_ledger"]
    assert ledger["requests"] == 3
    assert ledger["by_status"] == {"complete": 2, "uncertain": 1}
    assert ledger["known_request_token_subtotal"]["total_tokens"] == 24
    assert ledger["all_request_tokens"] is None
    for scope in ("selected_work", "recovery_overhead"):
        assert account[scope]["provider_ledger"]["status"] == "shared_purpose_unallocated"
        assert account[scope]["provider_ledger"]["requests"] is None
    assert account["recovery_attempts"][0]["provider_ledger"]["requests"] is None


def test_recovery_checkpoint_copies_belong_to_preserved_attempt_without_collapsing_file_multiplicity(tmp_path):
    selected = frozen_run(tmp_path, "finer", "mce", {"0": 0, "1": 1})
    attempt = tmp_path / "runs" / "attempts" / "old"
    prefix = "finer:mce:reused_workspace"
    event_file(attempt, prefix, 12, epoch_time=1)
    historical = (attempt / "completion_events.jsonl").read_text()
    # Two actual records in one file must survive even when their fields match.
    (attempt / "completion_events.jsonl").write_text(historical * 2)
    event_file(selected, prefix, 15, epoch_time=2)
    (selected / "completion_events.jsonl").write_text(historical * 2 + (selected / "completion_events.jsonl").read_text())
    write_json(selected / "recovery.json", {"attempt_paths": [str(attempt.relative_to(tmp_path))]})
    report = analysis.analyze(tmp_path, repeats=10, finer_test_count=2)
    account = next(row for row in report["accounting"] if row["dataset"] == "finer" and row["method"] == "mce")
    assert account["selected_work"]["api_calls"] == 1
    assert account["selected_work"]["api_tokens"]["total_tokens"] == 15
    assert account["recovery_overhead"]["api_calls"] == 2
    assert account["all_attempts"]["api_calls"] == 3
    assert account["all_attempts"]["api_tokens"]["total_tokens"] == 39
    assert account["selected_work"]["copied_historical_events_excluded"] == 2
    assert account["all_attempts"]["copied_historical_events_excluded"] == 2


def test_recovery_revision_cache_reuse_preserves_logical_work_without_second_payment(tmp_path):
    selected = frozen_run(tmp_path, "finer", "mce", {"0": 0, "1": 1})
    attempt = tmp_path / "runs" / "attempts" / "pre_revision2" / "formal_finer_mce"
    prefix = "finer:mce:formal_finer_mce"
    event_file(attempt, prefix, 12, epoch_time=1)
    event_file(selected, prefix, 12, cached=True, epoch_time=2)
    write_json(selected / "recovery.json", {"attempt_paths": [str(attempt.relative_to(tmp_path))], "revision": 2})
    fake_provider_ledger(tmp_path, [(prefix + ":learning_and_validation", "complete", 12)])
    report = analysis.analyze(tmp_path, repeats=10, finer_test_count=2)
    account = next(row for row in report["accounting"] if row["dataset"] == "finer" and row["method"] == "mce")
    assert account["selected_work"]["api_tokens"]["total_tokens"] == 0
    assert account["selected_work"]["logical_tokens"]["total_tokens"] == 12
    assert account["selected_work"]["cache_hit_calls"] == 1
    assert account["recovery_overhead"]["api_tokens"]["total_tokens"] == 12
    assert account["all_attempts"]["logical_tokens"]["total_tokens"] == 24
    assert account["all_attempts"]["api_tokens"]["total_tokens"] == 12
    assert account["all_attempts"]["provider_ledger"]["requests"] == 1


def test_recovery_cannot_attribute_fixed_skill_work_to_regular_mce(tmp_path):
    selected = frozen_run(tmp_path, "finer", "mce", {"0": 0, "1": 1})
    attempt = tmp_path / "runs" / "attempts" / "pre_revision2" / "formal_finer_mce_fixed_skill"
    event_file(attempt, "finer:mce_fixed_skill:formal_finer_mce_fixed_skill", 12)
    write_json(selected / "recovery.json", {"attempt_paths": [str(attempt.relative_to(tmp_path))]})
    with pytest.raises(analysis.AnalysisError, match="does not identify this arm"):
        analysis.analyze(tmp_path, repeats=10, finer_test_count=2)


def test_uncertain_ledger_request_with_no_usage_stays_null():
    record = analysis.ledger_accounting([{"purpose": "finer:mce:old:learning_and_validation", "status": "uncertain", "usage": None}], available=True)
    assert record["requests_with_unknown_tokens"] == 1
    assert record["unknown_request_tokens"] is None
    assert record["all_request_tokens"] is None
    assert record["by_purpose"]["finer:mce:old:learning_and_validation"]["by_status"] == {"uncertain": 1}


def test_raw_ledger_output_flags_include_diagnostics_without_rewriting_historical_violations(tmp_path):
    purposes = ["finer:mce:formal_finer_mce_recovered:learning_and_validation",
                "diagnostic:max_tokens_compatibility", "finer:mce:formal_finer_mce:learning_and_validation"]
    fake_provider_ledger(tmp_path, [(purpose, "complete", 12) for purpose in purposes])
    with sqlite3.connect(tmp_path / "runs" / "relay_usage.sqlite3") as db:
        for index, purpose in enumerate(purposes):
            metadata = {"usage": {"prompt_tokens": 10, "completion_tokens": 100, "total_tokens": 110}, "max_tokens": 64,
                        "reservation_exceeded": index < 2}
            if index == 2:
                metadata.update(requested_output_cap_exceeded=True, output_overage_accepted=True)
            db.execute("UPDATE requests SET response=? WHERE json_extract(metadata,'$.purpose')=?",
                       (json.dumps({"text": "Private generated content must not be read", "metadata": metadata}), purpose))
    report = analysis.analyze(tmp_path, repeats=10, finer_test_count=2)
    guards = report["provider_ledger_all_recorded_requests"]["output_guard_metadata"]
    assert guards["reported_completion_exceeds_requested_cap"] == 3
    assert guards["raw_flags"]["reservation_exceeded"] == {"true": 2, "false": 1, "unrecorded": 0}
    assert guards["raw_flags"]["output_overage_accepted"] == {"true": 1, "false": 0, "unrecorded": 2}
    assert guards["raw_flags"]["historical_reservation_exceeded"]["unrecorded"] == 3
    assert "Private generated content" not in json.dumps(report)


def test_operational_amendment_cannot_change_scientific_protocol(tmp_path):
    write_json(tmp_path / "runs" / "OPERATIONAL_AMENDMENTS.json", {"registered_before_final_test": True, "scientific_protocol_changed": True})
    with pytest.raises(analysis.AnalysisError, match="preserve"):
        analysis.analyze(tmp_path, repeats=10, finer_test_count=2)
