"""Verify ordered role visibility against pinned upstream code, without inference."""
import ast
from copy import deepcopy
import copy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from rsi.ace import ACEError, Playbook
from rsi.ace_appworld import AppWorldAddOnlyLearner, build_role_messages
from rsi.appworld_conversation import (
    MAX_OBSERVATION_CHARS, conversation_text, training_conversation,
    trim_upstream_messages,
)
from rsi.local_runner import LocalExperiment
from test_ace_appworld import config, reflected, added


def raw_record():
    return {"id": "synthetic_1", "task_id": "synthetic_1", "split": "train",
        "query": "Current task", "reference_solution": "reference", "report": "report",
        "steps": 2, "score": 1.0, "success": True, "context_digest": "a" * 64,
        "solver_initial_messages": [
            {"role": "user", "content": "Demo task"},
            {"role": "assistant", "content": "Demo answer"},
            {"role": "user", "content": "Task: Current task"}],
        "trajectory": [
            {"steps": 1, "done": False, "code": "print('repeat')",
             "assistant_text": "First reasoning\n```python\nprint('repeat')\n```",
             "observation": "First full output\nLine 2"},
            {"steps": 2, "done": True, "code": "print('repeat')",
             "assistant_text": "Different reasoning\n```python\nprint('repeat')\n```",
             "observation": "Terminal full output"}]}


def test_full_turns_remain_in_order_with_repeated_code_and_terminal_output():
    raw = raw_record()
    before = deepcopy(raw)
    view = training_conversation(raw, record_id="b" * 64)
    text = conversation_text(view)
    assert raw == before
    expected = ["Task: Current task", "First reasoning", "First full output\nLine 2",
                "Different reasoning", "Terminal full output"]
    assert [text.index(s) for s in expected] == sorted(text.index(s) for s in expected)
    assert text.count("print('repeat')") == 2
    for role in ("reflector", "curator"):
        request = build_role_messages(role, view, Playbook(), reflection=reflected())
        assert len(request) == 1 and request[0]["role"] == "user"
        assert request[0]["content"].endswith(text)
        for forbidden in ("code_table", "step_table", "observation_previews", "read_training_evidence"):
            assert forbidden not in request[0]["content"]
    view["conversation_messages"][3]["content"] = "tampered"
    with pytest.raises(ACEError, match="provenance"):
        build_role_messages("reflector", view, Playbook())


@pytest.mark.parametrize("change", [
    {"assistant_text": None}, {"code": "different_code()"}, {"steps": 3},
    {"observation": None},
])
def test_missing_or_misaligned_raw_text_is_not_reconstructed_from_code(change):
    raw = raw_record()
    raw["trajectory"][0].update(change)
    with pytest.raises(ACEError):
        training_conversation(raw, record_id="b" * 64)


def test_observation_limit_counts_characters_and_marks_the_exact_boundary():
    raw = raw_record()
    raw["trajectory"][0]["observation"] = "界" * MAX_OBSERVATION_CHARS + "LAST_SECRET"
    view = training_conversation(raw, record_id="b" * 64)
    text = conversation_text(view)
    assert "界" * MAX_OBSERVATION_CHARS + "\n[REST NOT SHOWN FOR BREVITY]" in text
    assert "LAST_SECRET" not in text
    assert view["_conversation_evidence"]["observation_truncated_steps"] == [1]


def upstream_history_class():
    # Execute only two pure methods extracted from our pinned upstream source.
    # Do not import its model clients, AppWorld, or adaptation loop.
    source = Path(__file__).resolve().parents[1] / "vendor/ace-appworld/experiments/code/ace/adaptation_react.py"
    tree = ast.parse(source.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef))
    methods = [n for n in cls.body if isinstance(n, ast.FunctionDef)
               and n.name in {"messages_to_text", "trimmed_messages"}]
    namespace = {"copy": copy}
    for method in methods:
        exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
                     str(source), "exec"), namespace)
    return type("PinnedHistory", (), {name: namespace[name]
                for name in ("messages_to_text", "trimmed_messages")})


@pytest.mark.parametrize("bound", [400_000, 2200, 400])
def test_history_trimming_matches_actual_pinned_upstream_algorithm(bound):
    messages = [{"role": "user", "content": "Unchanged demo"},
                {"role": "user", "content": "Task: A short current task\n"}]
    for index in range(10):
        messages.extend([
            {"role": "assistant", "content": f"Step {index}\n```python\nprint({index})\n```"},
            {"role": "user", "content": "Output:\n```\n" + str(index) * 300 + "```\n\n"}])
    original = deepcopy(messages)
    upstream = upstream_history_class()()
    upstream.messages = messages
    upstream.num_instruction_messages = 2
    upstream.max_output_length = bound
    actual, metadata = trim_upstream_messages(messages, 2, max_chars=bound)
    assert actual == upstream.trimmed_messages
    assert messages == original
    assert actual[0] == original[0] and "Task: " in actual[1]["content"]
    if bound == 400_000:
        assert metadata == {"observations_hidden": 0, "history_messages_removed": 0}
    else:
        assert metadata["observations_hidden"] > 0


def test_upstream_oversized_task_stops_instead_of_hanging():
    with pytest.raises(ACEError, match="cannot fit"):
        trim_upstream_messages([{"role": "user", "content": "Task: " + "x" * 1000}],
                               1, max_chars=100)


def test_local_runner_captures_actual_initial_messages_and_routes_without_pages(tmp_path):
    raw = raw_record()
    experiment = LocalExperiment.__new__(LocalExperiment)
    experiment.workspace = tmp_path
    experiment.model, experiment.dataset = "fake", "appworld"
    experiment.protocol = {"max_steps": 2, "environment_seed": 123,
        "environment_timeout_seconds": 100, "prompt_variant": "matched",
        "with_training_ground_truth": True,
        "training_feedback_protocol": "upstream-conversation-v1"}
    experiment.train = [{"id": raw["id"], "split": "train"}]
    env = Mock()
    env.reset.return_value = {"instruction": raw["query"]}
    env.messages = deepcopy(raw["solver_initial_messages"])
    env.trimmed_messages = deepcopy(env.messages)
    env.done, env.steps = False, 0
    def step(answer):
        index = env.steps
        assert answer == raw["trajectory"][index]["assistant_text"]
        env.steps += 1
        env.done = env.steps == 2
        return deepcopy(raw["trajectory"][index])
    env.step.side_effect = step
    env.score.return_value = {"task_id": raw["id"], "success": True, "report": "report"}
    env.training_reference.return_value = "reference"
    manager = Mock()
    manager.__enter__ = Mock(return_value=env)
    manager.__exit__ = Mock(return_value=False)
    experiment.completion = Mock(side_effect=[s["assistant_text"] for s in raw["trajectory"]])
    with patch("rsi.appworld_env.AppWorldEnv", return_value=manager):
        view = experiment.generate(experiment.train[0], lambda _: "")
    saved = json.loads(next((tmp_path / "raw_training").glob("*.json")).read_text())
    assert saved["solver_initial_messages"] == raw["solver_initial_messages"]
    assert "Terminal full output" in conversation_text(view)
    assert "_training_evidence" not in view
    experiment.completion = LocalExperiment.completion.__get__(experiment)
    request = build_role_messages("reflector", view, Playbook())
    with patch.object(experiment, "_evidence_completion", side_effect=AssertionError("No page tools")), \
         patch("rsi.runner.Experiment.completion", return_value="answer") as complete:
        assert experiment.completion(model="fake", messages=request) == "answer"
        assert complete.call_args.kwargs["messages"] == request
    saved["id"] = saved["task_id"] = "unregistered"
    with pytest.raises(PermissionError):
        experiment._training_view(saved)
    saved["split"] = "val"
    with pytest.raises(PermissionError):
        experiment._training_view(saved)


def test_curator_receives_the_unmodified_native_reflector_text(tmp_path):
    raw_text = json.dumps(reflected(), indent=3) + "\n"
    complete = Mock(side_effect=[raw_text, json.dumps(added())])
    learner = AppWorldAddOnlyLearner(config(), complete, None, None, tmp_path)
    view = training_conversation(raw_record(), record_id="b" * 64)
    reflection = learner._reflection(tmp_path, "task", view, Playbook())
    learner._update(tmp_path, "task", view, reflection, Playbook())
    assert raw_text in complete.call_args.kwargs["messages"][0]["content"]


def test_offline_preparation_rejects_bad_sources_overflow_and_overwrite(tmp_path):
    import importlib.util
    from rsi.io import atomic_json, digest
    from rsi.training_evidence import TrainingEvidenceStore
    path = Path(__file__).resolve().parents[1] / "scripts/prepare_ace_role_probes.py"
    spec = importlib.util.spec_from_file_location("conversation_preparation", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    source = tmp_path / "source"
    base = source / "runs/local_qwen3_formal_40k_v1/appworld_ace"
    store = TrainingEvidenceStore(base / "training_evidence", allowed_task_ids=module.TRAIN_IDS)
    for index, task_id in enumerate(module.TRAIN_IDS):
        raw = raw_record()
        raw["id"] = raw["task_id"] = task_id
        raw["context_digest"] = digest("")
        initial = raw.pop("solver_initial_messages")
        directory = base / "learning/epoch_001" / f"item_{index:05d}"
        atomic_json(directory / "generator.json", {"rollout": store.register(raw)})
        atomic_json(directory / "reflector_01.json", {"response": json.dumps(reflected())})
        atomic_json(directory / "record.json", {"playbook": Playbook().to_dict()})
    tokenizer = Mock()
    tokenizer.apply_chat_template.return_value = list(range(100))
    output = tmp_path / "prepared"
    with patch.object(module, "reconstruct_initial", return_value=(initial, {})):
        manifest = module.prepare(source, output, tokenizer=tokenizer)
        assert len(manifest["cases"]) == 12 and tokenizer.apply_chat_template.call_count == 12
        assert manifest["actual_model_generations"] == manifest["new_environment_rollouts"] == 0
        with pytest.raises(ValueError, match="fresh directory"):
            module.prepare(source, output, tokenizer=tokenizer)
        tokenizer.apply_chat_template.return_value = list(range(40960))
        with pytest.raises(ValueError, match="40K"):
            module.prepare(source, tmp_path / "overflow", tokenizer=tokenizer)
        assert not (tmp_path / "overflow").exists()
        first = base / "learning/epoch_001/item_00000/generator.json"
        saved = json.loads(first.read_text())
        saved["rollout"]["split"] = "val"
        atomic_json(first, saved)
        with pytest.raises(ValueError, match="training order"):
            module.prepare(source, tmp_path / "nontrain", tokenizer=tokenizer)
        assert not (tmp_path / "nontrain").exists()
