from copy import deepcopy
from pathlib import Path
import json
from types import SimpleNamespace
import tempfile
from unittest.mock import Mock, patch

import pytest

from rsi.client import BudgetExceeded
from rsi.io import canonical, read_json
from rsi.local_runner import LocalExperiment
from rsi.training_evidence import TrainingEvidenceStore, EvidenceError


def sample():
    return {"id": "task_1", "task_id": "task_1", "split": "train",
            "query": "Contact only coworkers in date range",
            "reference_solution": "Use phone contacts to filter coworker emails, inclusive start date.",
            "report": "FAIL coworker_relationship_filter", "score": 0., "success": False,
            "steps": 3, "context_digest": "a" * 64,
            "trajectory": [{"steps": i+1, "done": i==2, "code": "print('same')",
                            "observation": "中文🙂" * 3000} for i in range(3)]}


def finer_sample():
    return {"id": "task_1", "split": "train", "query": "Choose the tag for this entity.",
            "label": "Revenue", "prediction": "Revenues", "score": 0.0,
            "format_error": False}


def test_critical_fields_code_and_all_unicode_evidence_survive(tmp_path):
    row = sample()
    original = deepcopy(row)
    store = TrainingEvidenceStore(tmp_path, allowed_task_ids=["task_1"], page_bytes=64)
    view = store.register(row)
    for key in ("query", "reference_solution", "report", "score", "success"):
        assert view[key] == row[key]
    assert view["code_table"] == ["print('same')"]
    assert len(view["step_table"]) == 3
    record = view["_training_evidence"]["record_id"]
    row["reference_solution"] = "mutated caller"
    offset, pages = 0, []
    for _ in range(1000):
        page = store.read(record, "observation", step=1, offset=offset)
        pages.append(page["text"])
        assert page["next_offset"] - offset <= 64
        offset = page["next_offset"]
        if page["eof"]:
            break
    assert "".join(pages) == original["trajectory"][1]["observation"]
    assert store.read(record, "reference_solution")["text"] == original["reference_solution"][:64]


def test_invalid_or_nontrain_evidence_cannot_be_read(tmp_path):
    store = TrainingEvidenceStore(tmp_path, allowed_task_ids=["task_1"])
    for changes in ({"split": "val"}, {"split": "test"}, {"id": "unregistered"}):
        with pytest.raises(PermissionError):
            store.register({**sample(), **changes})
    row = sample()
    del row["report"]
    with pytest.raises(EvidenceError):
        store.register(row)
    record = store.register(sample())["_training_evidence"]["record_id"]
    for args in (("../key", "query", {}), (record, "../report", {}),
                 (record, "observation", {"step": -1}),
                 (record, "observation", {"step": 0, "offset": 1}),
                 (record, "query", {"length": 10000}),
                 (record, "query", {"offset": True})):
        with pytest.raises((EvidenceError, PermissionError)):
            store.read(args[0], args[1], **args[2])


def test_unknown_and_incomplete_dataset_schemas_fail_closed(tmp_path):
    store = TrainingEvidenceStore(tmp_path, allowed_task_ids=["task_1"])
    for row in (
        {"id": "task_1", "split": "train", "query": "x"},
        {**sample(), "reference_solution": ""},
        {**sample(), "reference_solution": None},
        {**sample(), "report": None},
        {**sample(), "report": ""},
        {**sample(), "score": None},
        {**sample(), "success": None},
        {**sample(), "context_digest": ""},
        {**sample(), "context_digest": "x" * 64},
        {**sample(), "trajectory": []},
        {**sample(), "trajectory": [{"steps": 1, "done": False, "code": ""}]},
    ):
        with pytest.raises(EvidenceError):
            store.register(row)
    for row in (
        {"id": "task_1", "split": "train", "query": "x", "label": "Revenue"},
        {**finer_sample(), "label": ""},
        {**finer_sample(), "prediction": None},
        {**finer_sample(), "prediction": "", "format_error": False},
        {**finer_sample(), "score": True},
        {**finer_sample(), "format_error": 0},
    ):
        with pytest.raises(EvidenceError):
            store.register(row)
    assert store.register(finer_sample())["label"] == "Revenue"


def experiment(tmp_path, read_limit=2):
    exp = LocalExperiment.__new__(LocalExperiment)
    exp.workspace, exp.dataset = tmp_path, "appworld"
    exp.protocol = {"training_feedback_protocol": "exact-core-paged-v1",
                    "max_evidence_reads_per_completion": read_limit}
    exp.train_dicts = lambda: [{"id": "task_1", "split": "train"}]
    exp.client = SimpleNamespace(config=SimpleNamespace(max_output_tokens=4096, context_limit_tokens=32768),
                                 _input_tokens=lambda _: 1000)
    return exp


def test_read_tool_available_to_learning_roles_only_and_audited(tmp_path):
    exp = experiment(tmp_path)
    row = exp._training_view(sample())
    record = row["_training_evidence"]["record_id"]
    action = canonical({"tool": "read_training_evidence", "record_id": record,
                        "field": "observation", "step": 0, "offset": 0, "length": 64})
    for role in ("ACE Reflector", "ACE Curator", "MCE base-agent"):
        messages = [{"role": "system", "content": "You are the " + role},
                    {"role": "user", "content": canonical({"training_rollout": row})}]
        with patch("rsi.runner.Experiment.completion", side_effect=[action, '{"done":true}']) as call:
            assert exp.completion(model="local", messages=messages) == '{"done":true}'
        assert call.call_count == 2
        assert "training_evidence_result" in call.call_args.kwargs["messages"][-1]["content"]
    for role in ("MCE meta-agent", "task solver"):
        with patch("rsi.runner.Experiment.completion", return_value=action) as call:
            assert exp.completion(model="local", messages=[{"role":"system", "content":role}]) == action
        assert call.call_count == 1
        assert "EVIDENCE ACCESS" not in call.call_args.kwargs["messages"][0]["content"]
    assert len((tmp_path / "evidence_access.jsonl").read_text().splitlines()) == 3


def test_read_loop_stops_at_limit_and_context_reserve_blocks_before_inference(tmp_path):
    exp = experiment(tmp_path, read_limit=1)
    row = exp._training_view(sample())
    record = row["_training_evidence"]["record_id"]
    messages = [{"role": "system", "content": "You are the ACE Reflector"},
                {"role": "user", "content": canonical(row)}]
    action = canonical({"tool":"read_training_evidence", "record_id":record,
                        "field":"query"})
    with patch("rsi.runner.Experiment.completion", return_value=action) as call:
        with pytest.raises(BudgetExceeded):
            exp.completion(model="local", messages=messages)
        assert call.call_count == 2
    exp.client._input_tokens = lambda _: 25000
    with patch("rsi.runner.Experiment.completion") as call:
        with pytest.raises(BudgetExceeded):
            exp.completion(model="local", messages=messages)
        call.assert_not_called()


def test_each_evidence_page_keeps_dialogue_reserve(tmp_path):
    exp = experiment(tmp_path, read_limit=1)
    row = exp._training_view(sample())
    record = row["_training_evidence"]["record_id"]
    action = canonical({"tool": "read_training_evidence", "record_id": record,
                        "field": "query"})
    exp.client._input_tokens = Mock(side_effect=[1000, 25000])
    messages = [{"role": "system", "content": "You are the ACE Reflector"},
                {"role": "user", "content": canonical(row)}]
    with patch("rsi.runner.Experiment.completion", return_value=action) as call:
        with pytest.raises(BudgetExceeded, match="dialogue reserve"):
            exp.completion(model="local", messages=messages)
        assert call.call_count == 1


def test_real_v3_raw_critical_fields_and_code_are_exact(tmp_path):
    root = Path(__file__).resolve().parents[1]
    paths = list((root / "runs/local_qwen3_pilot_v3/appworld_ace/raw_training").glob("*.json"))
    if not paths:
        pytest.skip("Pilot evidence absent")
    rows = [read_json(p) for p in paths]
    store = TrainingEvidenceStore(tmp_path, allowed_task_ids=[row["id"] for row in rows])
    for row in rows:
        view = store.register(row)
        for field in ("query", "reference_solution", "report", "score", "success"):
            assert row[field] == view[field]
        for index, step in enumerate(row["trajectory"]):
            assert view["code_table"][view["step_table"][index][2]] == step["code"]
