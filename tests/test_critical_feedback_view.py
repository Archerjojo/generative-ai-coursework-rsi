"""Critical evidence must survive a capacity guard; no model requests."""
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("critical_feedback_candidate", ROOT / "scripts/critical_feedback_view.py")
candidate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(candidate)


def record(**changes):
    return {"id": "one", "task_id": "one", "query": "which coworkers?", "score": 0,
        "success": False, "split": "train", "steps": 1, "context_digest": "empty",
        "reference_solution": "retrieve phone coworker emails; subtract four days",
        "report": "likes transaction_ids mismatch", "trajectory": [{"steps": 1,
            "done": False, "code": "print(transactions)", "observation": "银行" * 300}], **changes}


@pytest.mark.parametrize("split", ["val", "test", "test_normal", "test_challenge", None])
def test_nontrain_is_rejected_before_any_view_is_constructed(split):
    with pytest.raises(PermissionError):
        candidate.protect_training_rollouts([record(split=split)], max_bytes=99999)


def test_critical_facts_and_multibyte_provenance_survive_without_mutating_source():
    raw = record(); before = deepcopy(raw)
    view = candidate.protect_training_rollouts([raw], max_bytes=99999, observation_bytes_per_step=31)[0]
    for name in candidate.CRITICAL:
        assert view[name] == raw[name]
    assert view["trajectory"][0]["code"] == raw["trajectory"][0]["code"]
    loss = view["_training_view"]["omissions"][0]
    source = raw["trajectory"][0]["observation"].encode()
    assert loss["source_sha256"] == hashlib.sha256(source).hexdigest()
    assert loss["original_utf8_bytes"] == loss["kept_head_bytes"] + loss["kept_tail_bytes"] + loss["omitted_utf8_bytes"]
    assert "[OMITTED" in view["trajectory"][0]["observation"]
    assert raw == before


def test_byte_budget_cannot_delete_critical_evidence():
    raw = record()
    with pytest.raises(candidate.CriticalFeedbackOverflow) as error:
        candidate.protect_training_rollouts([raw], max_bytes=10)
    assert error.value.required > error.value.available
    assert error.value.unit == "serialized UTF-8 bytes"


def test_collection_reserves_large_record_before_distributing_observation_budget():
    big = record(id="big", reference_solution="ref " * 2500)
    small = record(id="small")
    result = candidate.protect_training_rollouts([big, small], max_bytes=16000, observation_bytes_per_step=256)
    assert len(result) == 2
    assert candidate.byte_size(result) <= 16000
    assert candidate.byte_size(result[0]) > 16000 // 2
    assert result[0]["reference_solution"] == big["reference_solution"]


def test_missing_reference_is_not_silently_accepted():
    raw = record(); del raw["reference_solution"]
    with pytest.raises(ValueError, match="reference_solution"):
        candidate.protect_training_rollouts([raw], max_bytes=99999)


def test_complete_messages_and_output_and_dialogue_reserve_are_guarded():
    messages = [{"role": "system", "content": "all role and task details"},
                {"role": "user", "content": "all feedback and files"}]
    before = deepcopy(messages)
    def count(got):
        assert got == messages
        got[0]["content"] = "tokenizer mutation does not escape"
        return 25000
    okay = candidate.guard_messages(messages, count, max_output_tokens=4096, reserve_tokens=3000)
    assert okay["remaining_tokens"] == 672
    assert messages == before
    with pytest.raises(candidate.CriticalFeedbackOverflow, match="tokens"):
        candidate.guard_messages(messages, count, max_output_tokens=4096, reserve_tokens=4096)


def test_actual_v3_training_critical_fields_and_all_code_are_unchanged():
    # The isolated revision reads the original immutable training fixture.
    authority_spec = importlib.util.spec_from_file_location("critical_fixture_authority", ROOT / "scripts/context_extension.py")
    authority = importlib.util.module_from_spec(authority_spec)
    authority_spec.loader.exec_module(authority)
    pilot = authority.FIXED_PARENT.parents[1] / "runs/local_qwen3_pilot_v3"
    files = sorted((pilot / "appworld_ace/raw_training").glob("*.json"))
    files += sorted((pilot / "appworld_mce/raw_training").glob("*.json"))
    assert len(files) == 4
    count = 0
    for path in files:
        value = json.loads(path.read_text())
        rows = value if isinstance(value, list) else [value]
        views = candidate.protect_training_rollouts(rows, max_bytes=200000, observation_bytes_per_step=256)
        for raw, view in zip(rows, views):
            count += 1
            for field in candidate.CRITICAL:
                assert view[field] == raw[field]
            assert [s["code"] for s in view["trajectory"]] == [s["code"] for s in raw["trajectory"]]
            assert len(view["trajectory"]) == len(raw["trajectory"])
    assert count == 6
