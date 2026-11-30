"""Synthetic mechanism metadata, never benchmark observations."""
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location("audit_learning", Path(__file__).resolve().parents[1] / "scripts" / "audit_learning.py")
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)

SECRET = "PRIVATE_CONTENT_SENTINEL_测试"


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def workspace(root, method, dataset="finer"):
    path = root / "runs" / f"formal_{dataset}_{method}"
    put(path / "experiment.json", {"protocol": {"dataset": dataset, "method": method, "ace_epochs": 2, "mce_iterations": 2}, "train_ids": ["0", "1"]})
    return path


def mce_round(path, iteration, skill, files, val=0.5):
    row = {"iteration": iteration, "prior_best_iteration": iteration - 1, "skill": skill, "files": files,
           "context_digest": hashlib.sha256(audit.serialized(files)).hexdigest(),
           "status": "complete", "train_score": 0.75, "val_score": val}
    directory = path / "learning" / f"iteration_{iteration:03d}"
    put(directory / "record.json", row)
    put(directory / "bundle.json", {"files": files, "skill": skill, "metadata": row})
    put(directory / "base_call_001.json", {"response": SECRET})
    return row


def test_report_whitelists_metadata_and_never_opens_rollouts_or_response_text(tmp_path, monkeypatch):
    path = workspace(tmp_path, "mce")
    # Retriever would raise if executed; it is hashed as text only.
    files = {"private-name-" + SECRET + ".md": SECRET, "retrieve_context.py": "raise RuntimeError('must never execute')"}
    mce_round(path, 1, SECRET, files)
    put(path / "learning/iteration_001/prior_rollout/train.json", {"query": SECRET, "reference_solution": SECRET})
    original = Path.read_text
    reads = []
    def guarded_read(target, *args, **kwargs):
        reads.append(str(target))
        assert not any(token in str(target) for token in ("prior_rollout", "base_call", "generator.json", "episodes"))
        return original(target, *args, **kwargs)
    monkeypatch.setattr(Path, "read_text", guarded_read)
    report = audit.build_audit(tmp_path)
    assert len(report["arms"]) == 10
    assert SECRET not in json.dumps(report, ensure_ascii=False)
    assert SECRET not in audit.render_markdown(report)
    row = next(a for a in report["arms"] if a["dataset"] == "finer" and a["method"] == "mce")
    assert row["iterations"][0]["base_call_files"] == 1
    assert row["iterations"][0]["context"]["file_count"] == 2
    assert row["run_status"] == "PENDING"


@pytest.mark.parametrize("second_skill, changed", [("same", False), ("changed", True)])
def test_evolution_change_uses_skill_bytes_not_scores_or_iteration(tmp_path, second_skill, changed):
    path = workspace(tmp_path, "mce")
    mce_round(path, 1, "same", {"a.md": "old"}, val=0.25)
    mce_round(path, 2, second_skill, {"a.md": "new"}, val=1.0)
    row = audit.audit_arm(tmp_path, "finer", "mce")
    assert row["first_two_skill_changed"] is changed
    assert row["comparison_status"] == "OBSERVED"
    assert row["selected_iteration"] is None
    assert row["selection_accepted"] is False
    assert row["iterations"][1]["parent_iteration"] == 1
    assert row["iterations"][1]["context_digest_matches_record"] is True


def test_fixed_skill_reuse_does_not_mean_context_reuse_and_datasets_stay_separate(tmp_path):
    path = workspace(tmp_path, "mce_fixed_skill")
    mce_round(path, 1, "skill", {"a.md": "old"})
    mce_round(path, 2, "skill", {"a.md": "new"})
    row = audit.audit_arm(tmp_path, "finer", "mce_fixed_skill")
    assert row["fixed_skill_reused"] is True
    assert row["iterations"][0]["context"] != row["iterations"][1]["context"]
    pending = audit.audit_arm(tmp_path, "appworld", "mce_fixed_skill")
    assert pending["run_status"] == "PENDING"
    assert pending["fixed_skill_reused"] is None


def test_ace_counts_successful_records_and_final_selected_epoch_zero_without_reading_generator(tmp_path):
    path = workspace(tmp_path, "ace")
    book = {"bullets": [], "next_id": 1}
    put(path / "learning/epoch_001/item_00000/record.json", {"status": "complete", "playbook": book})
    put(path / "learning/epoch_001/item_00001/record.json", {"status": "failed", "playbook": book})
    put(path / "learning/epoch_001/item_00000/generator.json", {"query": SECRET})
    put(path / "learning/epoch_001/item_00000/reflector_01.json", {"response": SECRET})
    put(path / "learning/epoch_001/item_00000/curator_01.json", {"response": SECRET})
    put(path / "learning/epoch_001/validation.json", {"score": 0.5})
    put(path / "learning/baseline/validation.json", {"score": 0.75})
    put(path / "result.json", {"status": "interrupted", "best_epoch": 0, "score": 0.75,
                              "artifact": {"kind": "ace", "playbook": book}})
    row = audit.audit_arm(tmp_path, "finer", "ace")
    assert row["completed_item_records"] == row["failed_item_records"] == 1
    assert row["selected_epoch"] == 0
    assert row["selected_playbook"]["bullet_count"] == 0
    assert row["epoch_candidates"][1]["validation_score"] == 0.5
    assert row["epoch_candidates"][1]["saved_stage_files"] == {"generator_saved": 1, "reflector_saved": 1, "curator_saved": 1}
    assert row["run_status"] == "INTERRUPTED" and row["selection_accepted"] is False
    assert SECRET not in json.dumps(row)


def test_baseline_never_acquires_a_library_and_method_identity_mismatch_is_invalid(tmp_path):
    base = workspace(tmp_path, "baseline")
    put(base / "result.json", {"status": "complete", "score": 0.5, "artifact": {"kind": "empty"}})
    put(base / "learning/iteration_001/record.json", {"skill": SECRET})
    row = audit.audit_arm(tmp_path, "finer", "baseline")
    assert row["selected_skill"] is None and row["selected_context"] is None and row["selected_playbook"] is None
    wrong = workspace(tmp_path, "mce")
    put(wrong / "result.json", {"status": "complete", "artifact": {"kind": "ace", "playbook": {"bullets": []}}})
    assert audit.audit_arm(tmp_path, "finer", "mce")["run_status"] == "INVALID"


def test_symlink_metadata_cannot_read_external_file(tmp_path):
    path = workspace(tmp_path, "mce")
    external = tmp_path / "do-not-read.json"
    put(external, {"query": SECRET})
    (path / "result.json").symlink_to(external)
    assert audit.audit_arm(tmp_path, "finer", "mce")["run_status"] == "INVALID"


def test_completed_mce_can_select_iteration_zero_without_a_skill_or_context(tmp_path):
    path = workspace(tmp_path, "mce")
    mce_round(path, 1, "candidate", {"guide.md": "candidate context"}, val=0.5)
    put(path / "result.json", {"status": "complete", "score": 0.75, "best_iteration": 0,
                              "artifact": {"kind": "mce", "files": {}, "skill": None}})
    row = audit.audit_arm(tmp_path, "finer", "mce")
    assert row["run_status"] == "COMPLETE" and row["selection_accepted"] is True
    assert row["selected_iteration"] == 0
    assert row["selected_skill_state"] == "NONE_BASELINE"
    assert row["selected_context_empty"] is True
    assert row["selected_context"]["file_count"] == row["selected_context"]["content_bytes"] == 0
    markdown = audit.render_markdown({"generated_utc": "fixture", "arms": [row]})
    assert "选中 skill: 无 skill（iteration 0 基线）" in markdown
    assert "0 文件、0 内容bytes（空上下文）" in markdown
