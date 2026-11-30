"""Behavioral checks for native-role adaptation; no model or AppWorld execution."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from rsi.ace import ACEConfig, ACEError, ACELearner, Bullet, Playbook
from rsi.ace_appworld import (
    ASSETS, CURATOR_FILE, REFLECTOR_FILE, PROFILE, AppWorldAddOnlyLearner,
    REFLECTION_FIELDS, append_native_operations, build_role_messages, parse_reflection,
    prompt_hashes, validate_profile,
)


def view(query="Use the actual current relation and time window."):
    from rsi.appworld_conversation import training_conversation
    raw = {"id": "synthetic_1", "task_id": "synthetic_1", "split": "train",
        "query": query, "reference_solution": "COMPLETE_REFERENCE {{playbook}}",
        "report": "COMPLETE_TRAINING_REPORT", "score": 1.0, "success": True,
        "steps": 1, "context_digest": "a" * 64,
        "solver_initial_messages": [{"role": "user", "content": "Task: " + query}],
        "trajectory": [{"steps": 1, "done": True, "code": "print('candidate')",
            "assistant_text": "I will inspect the result.\n```python\nprint('candidate')\n```",
            "observation": "COMPLETE_OBSERVATION"}]}
    return training_conversation(raw, record_id="b" * 64)


def reflected():
    return {key: "Training-supported finding: " + key for key in REFLECTION_FIELDS}


def added(text="Reusable training rule"):
    return {"reasoning": "Based on the current training episode", "operations": [
        {"type": "ADD", "section": "verification_checklist", "content": text}]}


def config(**kwargs):
    return ACEConfig(epochs=1, max_reflection_attempts=1, max_curator_attempts=1,
        max_consecutive_failures=1, **kwargs)


def test_complete_source_prompts_are_preserved_and_substitutions_are_literal():
    assert set(prompt_hashes()) == {REFLECTOR_FILE, CURATOR_FILE}
    row = view()
    original = deepcopy(row)
    reflection_text = build_role_messages("reflector", row, Playbook())[0]["content"]
    template = (ASSETS / REFLECTOR_FILE).read_text()
    # All original instructions, examples and output specification remain present.
    assert template[template.index("**Examples:**"):] in reflection_text
    assert row["reference_solution"] in reflection_text
    assert row["query"] in reflection_text
    assert "COMPLETE_TRAINING_REPORT" in reflection_text
    assert "COMPLETE_OBSERVATION" in reflection_text
    assert row == original
    curator_text = build_role_messages("curator", row, Playbook(), reflection=reflected())[0]["content"]
    suffix = (ASSETS / CURATOR_FILE).read_text().split("**Examples:**", 1)[1]
    assert suffix.format() in curator_text
    assert row["query"] in curator_text
    assert "FULL CONVERSATION HISTORY" in curator_text
    assert "I will inspect the result." in curator_text
    assert "LOCAL TRAINING EVIDENCE" not in curator_text
    assert build_role_messages("reflector", row, Playbook())[0]["role"] == "user"


@pytest.mark.parametrize("bad", ["val", "dev", "test", "test_normal", None])
def test_nontraining_evidence_is_rejected(bad):
    row = view(); row["split"] = bad
    with pytest.raises(PermissionError):
        build_role_messages("reflector", row, Playbook())


def test_missing_query_or_incomplete_view_does_not_fall_back_to_generic_task():
    for change in ({"query": ""}, {"reference_solution": ""}, {"report": ""},
                   {"_conversation_evidence": {}}, {"trajectory": []}):
        with pytest.raises(ACEError):
            build_role_messages("reflector", {**view(), **change}, Playbook())


@pytest.mark.parametrize("kind", ["UPDATE", "REMOVE", "DELETE", "MERGE", "add"])
def test_mixed_transaction_rejects_nonadd_and_preserves_prior_state(kind):
    before = Playbook((Bullet("b000001", "others", "old", helpful=2),))
    output = added()
    output["operations"].append({"type": kind, "section": "others", "content": "bad"})
    snapshot = before.to_dict()
    with pytest.raises(ACEError):
        append_native_operations(before, output)
    assert before.to_dict() == snapshot


def test_add_preserves_duplicates_ids_order_bodies_and_counters():
    before = Playbook((Bullet("b000001", "verification_checklist", "same", harmful=2),
                       Bullet("b000003", "others", "unrelated")), next_id=1)
    after = append_native_operations(before, added("same"))
    assert after.bullets[:2] == before.bullets
    assert after.bullets[2].id == "b000002"
    assert len(after.bullets) == 3
    assert append_native_operations(before, {"reasoning": "", "operations": []}) == before


def test_native_reflection_schema_is_not_silently_rewritten():
    assert parse_reflection(reflected()) == reflected()
    with pytest.raises(ACEError):
        parse_reflection({"analysis": "", "lessons": [], "bullet_feedback": []})
    with pytest.raises(ACEError):
        append_native_operations(Playbook(), {"reasoning": "", "operations": [
            {"type": "ADD", "section": "invented", "content": "x"}]})


def test_native_failure_does_not_retry_or_commit_at_capacity(tmp_path):
    before = Playbook((Bullet("one", "others", "preserve"),))
    complete = Mock(return_value=json.dumps(added()))
    learner = AppWorldAddOnlyLearner(config(max_playbook_bytes=len(before.render().encode())),
        complete, None, None, tmp_path)
    with pytest.raises(ACEError):
        learner._update(tmp_path, "GENERIC_TASK", view(), reflected(), before)
    assert complete.call_count == 1
    assert not (tmp_path / "update_outcome.json").exists()
    error = json.loads((tmp_path / "curator_error_01.json").read_text())
    assert error["transaction_committed"] is False
    assert "capacity" in error
    assert before.bullets[0].content == "preserve"


def test_native_bad_format_is_saved_and_stops_after_one_response(tmp_path):
    complete = Mock(return_value="not JSON")
    learner = AppWorldAddOnlyLearner(config(), complete,
        lambda example, playbook: view(), lambda playbook: 0.5, tmp_path)
    result = learner.run([{"id": "synthetic_1"}, {"id": "synthetic_2"}], "GENERIC_TASK")
    assert result.stop_reason == "consecutive_failures"
    assert result.llm_calls == result.generator_calls == 1
    assert complete.call_count == 1
    assert (tmp_path / "epoch_001/item_00000/reflector_01.json").exists()
    assert not (tmp_path / "epoch_001/item_00001").exists()


def test_full_learning_chain_uses_native_json_and_strict_best_then_resumes(tmp_path):
    answers = iter([reflected(), added("first"), reflected(), added("second")])
    complete = Mock(side_effect=lambda **kwargs: json.dumps(next(answers)))
    contexts = []
    def generate(example, playbook):
        contexts.append(playbook.render())
        return view(example["query"])
    examples = [{"id": "a", "query": "CURRENT_A"}, {"id": "b", "query": "CURRENT_B"}]
    learner = AppWorldAddOnlyLearner(config(), complete, generate, lambda playbook: 5/6, tmp_path)
    result = learner.run(examples, "GENERIC_TASK")
    assert result.best_epoch == 0 and result.playbook == Playbook()
    candidate = json.loads((tmp_path / "epoch_001/playbook.json").read_text())
    assert len(candidate["playbook"]["bullets"]) == 2
    assert contexts[0] == "" and "first" in contexts[1]
    assert "CURRENT_B" in complete.call_args_list[2].kwargs["messages"][0]["content"]
    assert "GENERIC_TASK" not in complete.call_args_list[2].kwargs["messages"][0]["content"]
    forbidden = Mock(side_effect=AssertionError("No callbacks during resume"))
    resumed = AppWorldAddOnlyLearner(config(), forbidden, forbidden, forbidden, tmp_path).run(
        examples, "GENERIC_TASK", resume=True)
    assert resumed == result
    assert not forbidden.called
    with patch("rsi.ace_appworld.prompt_hashes", return_value={"changed": "hash"}):
        with pytest.raises(ACEError):
            AppWorldAddOnlyLearner(config(), forbidden, forbidden, forbidden, tmp_path).run(
                examples, "GENERIC_TASK", resume=True)


def test_legacy_workspace_cannot_be_modified_by_native_profile(tmp_path):
    (tmp_path / "manifest.json").write_text("{}")
    with pytest.raises(ACEError):
        AppWorldAddOnlyLearner(config(), None, None, None, tmp_path).run([{}], "task")
    assert not (tmp_path / "role_profile.json").exists()


def test_legacy_task_anchor_includes_rejection_replay(tmp_path):
    responses = iter([
        {"analysis": "", "lessons": [], "bullet_feedback": []},
        {"operations": [{"op": "add", "section": "rules", "content": "too long"}]},
        {"operations": [{"op": "add", "section": "rules", "content": "still too long"}]},
    ])
    complete = Mock(side_effect=lambda **kw: json.dumps(next(responses)))
    learner = ACELearner(ACEConfig(epochs=1, max_playbook_bytes=1, capacity_policy="reject_update"),
        complete, lambda *a: {"query": "ACTUAL_QUERY"}, lambda p: 0.5, tmp_path)
    result = learner.run([{"id": "a"}], "GENERIC")
    for call in complete.call_args_list:
        assert json.loads(call.kwargs["messages"][1]["content"])["task"] == "ACTUAL_QUERY"
    forbidden = Mock(side_effect=AssertionError("Do not regenerate"))
    assert ACELearner(learner.config, forbidden, forbidden, forbidden, tmp_path).run(
        [{"id": "a"}], "GENERIC", resume=True) == result


def test_profile_guard_runs_before_any_client_or_dataset_access(tmp_path):
    from rsi.local_runner import run_local_experiment
    bad = {"ace_role_profile": PROFILE, "dataset": "finer", "method": "ace"}
    with patch("rsi.local_runner.make_local_client") as client:
        with pytest.raises(ACEError):
            run_local_experiment(bad, tmp_path / "unused", tmp_path)
        assert not client.called


def test_profile_accepts_only_the_agreed_configuration():
    good = {"ace_role_profile": PROFILE, "dataset": "appworld", "method": "ace",
        "with_training_ground_truth": True, "training_feedback_protocol": "upstream-conversation-v1"}
    validate_profile(good)
    for change in ({"method": "ace_rewrite"}, {"capacity_policy": "reject_update"},
                   {"ace_role_profile": "typo"}, {"with_training_ground_truth": False}):
        with pytest.raises(ACEError):
            validate_profile({**good, **change})


def test_native_user_messages_bypass_generic_role_wrapping():
    from rsi.local_runner import LocalExperiment
    experiment = LocalExperiment.__new__(LocalExperiment)
    experiment.protocol = {"role_contract": "frozen-context-v1",
        "training_feedback_protocol": "upstream-conversation-v1"}
    experiment.dataset = "appworld"
    messages = build_role_messages("reflector", view(), Playbook())
    with patch("rsi.runner.Experiment.completion", return_value="answer") as inherited:
        assert experiment.completion(model="fake", messages=messages) == "answer"
        assert inherited.call_args.kwargs["messages"] == messages


def test_local_runner_routes_profile_to_native_learning_and_records_identity(tmp_path):
    from rsi.local_client import LocalClientConfig
    from rsi.local_runner import LocalExperiment, run_local_experiment
    provider = LocalClientConfig(base_url="http://127.0.0.1:8765/v1", model="fake",
        model_path=str(tmp_path), model_revision="fake-revision",
        ledger_file=str(tmp_path / "isolated.sqlite3"))
    client = SimpleNamespace(config=provider, ledger=Mock())
    client.ledger.summary.return_value = {"backend": "local_openai"}
    protocol = {"backend": "local_qwen3", "stage": "pilot", "dataset": "appworld",
        "ace_role_profile": PROFILE, "method": "ace", "with_training_ground_truth": True,
        "training_feedback_protocol": "upstream-conversation-v1", "context_bytes": 12000,
        "ace_epochs": 1, "patience": 2, "max_learning_calls": 2}
    def initialize(self, protocol, client, workspace):
        self.protocol, self.client, self.workspace = protocol, client, workspace
        self.model, self.dataset, self.context_bytes = "fake", "appworld", 12000
        self.source, self.val = {"synthetic": True}, [{"id": "synthetic_val"}]
    with patch("rsi.local_runner.make_local_client", return_value=client), \
            patch.object(LocalExperiment, "__init__", initialize), \
            patch.object(LocalExperiment, "train_dicts", return_value=[{"id": "synthetic_1"}]), \
            patch.object(LocalExperiment, "generate", return_value=view()), \
            patch.object(LocalExperiment, "evaluate", side_effect=[{"score": 0.5}, {"score": 1.0}]), \
            patch.object(LocalExperiment, "completion", side_effect=[
                json.dumps(reflected()), json.dumps(added())]) as complete:
        result = run_local_experiment(protocol, tmp_path / "unused-provider", tmp_path / "run")
    assert result["status"] == "complete" and result["best_epoch"] == 1
    assert len(result["artifact"]["playbook"]["bullets"]) == 1
    assert complete.call_count == 2
    learning = tmp_path / "run/learning"
    manifest = json.loads((learning / "manifest.json").read_text())
    assert manifest["config"]["max_curator_attempts"] == 1
    assert manifest["config"]["max_reflection_attempts"] == 1
    assert json.loads((learning / "role_profile.json").read_text())["profile"] == PROFILE
    identity = json.loads((tmp_path / "run/experiment.json").read_text())
    assert any(name.endswith(REFLECTOR_FILE) for name in identity["implementation_hashes"])


