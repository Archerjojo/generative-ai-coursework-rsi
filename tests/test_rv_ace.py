"""Offline RV-ACE checks: scripted roles, a deterministic fake solver, no network."""
from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "rv_ace"))

from rsi.ace import ACEConfig, ACEError, Bullet, Playbook  # noqa: E402
from rsi.ace_appworld import REFLECTION_FIELDS  # noqa: E402
from rsi.client import ProviderError  # noqa: E402
from rv_ace import (RVACELearner, RVAddOnlyLearner, RVConfig, instance_numbers,  # noqa: E402
                    memorization_violations, summarize_decisions)
from rv_stats import appworld_interval, finer_interval  # noqa: E402


class Crash(BaseException):
    """Simulated process death that the learner must not swallow."""


class ScriptedModel:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.requests = []

    def __call__(self, *, model, messages):
        self.requests.append(copy.deepcopy(messages))
        value = next(self.responses)
        if isinstance(value, BaseException):
            raise value
        return value if isinstance(value, str) else json.dumps(value)


def reflection(tags=None):
    return {"analysis": "training failure", "lessons": ["general rule"], "bullet_feedback": tags or []}


def add(content):
    return {"operations": [{"op": "add", "section": "rules", "content": content}]}


NOOP = {"operations": []}


def solved(example, playbook):
    """Fake deterministic solver: a rule string fixes an item, another breaks it."""
    text = playbook.render()
    if example.get("broken_by") and example["broken_by"] in text:
        return 0.0
    needs = example.get("needs")
    return 1.0 if needs is None or needs in text else 0.0


class World:
    def __init__(self):
        self.replays = []

    def generate(self, example, playbook):
        return {"query": example["query"], "score": solved(example, playbook), "feedback": "train"}

    def replay(self, example, playbook):
        self.replays.append((example["id"], playbook.digest))
        return {"score": solved(example, playbook), "prediction": "p"}


class UnusableWorld(World):
    """Replay raises ProviderError where the real solver caps out or fails to parse."""

    def __init__(self, *, always=False):
        super().__init__()
        self.always, self.calls = always, 0

    def replay(self, example, playbook):
        self.calls += 1
        if self.always or any(bullet.content for bullet in playbook.bullets):
            raise ProviderError("Local response did not finish normally; saved response is not usable")
        return {"score": solved(example, playbook), "prediction": "p"}


def item(identifier, query=None, **kwargs):
    return {"id": identifier, "query": query or f"short query {identifier}", **kwargs}


def finer_learner(tmp_path, model, world, *, rv=None, config=None):
    return RVACELearner(config or ACEConfig(epochs=1), model, world.generate,
                        lambda playbook: float(len(playbook.bullets)), tmp_path,
                        rv_config=rv or RVConfig(verify_retries=0), replay=world.replay)


def decision(tmp_path, index, epoch=1):
    return json.loads((tmp_path / f"epoch_{epoch:03d}" / f"item_{index:05d}" / "rv_decision.json").read_text())


def outcome(tmp_path, index, epoch=1):
    return json.loads((tmp_path / f"epoch_{epoch:03d}" / f"item_{index:05d}" / "update_outcome.json").read_text())


# ---------------------------------------------------------------- gate decisions

def test_update_that_fixes_its_source_item_is_committed(tmp_path):
    world = World()
    model = ScriptedModel([reflection(), add("Apply RULE_A when tagging")])
    result = finer_learner(tmp_path, model, world).run([item("a", needs="RULE_A")], "task")
    assert [b.content for b in result.playbook.bullets] == ["Apply RULE_A when tagging"]
    record = decision(tmp_path, 0)
    assert record["decision"] == "accepted"
    assert record["source_score_before"] == 0.0
    assert record["attempts"][0]["source_score_after"] == 1.0
    assert record["observations"] == {"a": 1.0}
    assert outcome(tmp_path, 0)["outcome"] == "accepted"


def test_update_that_does_not_help_its_source_item_is_rolled_back(tmp_path):
    world = World()
    model = ScriptedModel([reflection(), add("irrelevant guidance")])
    result = finer_learner(tmp_path, model, world).run([item("a", needs="RULE_A")], "task")
    assert result.playbook.bullets == ()
    record = decision(tmp_path, 0)
    assert (record["decision"], record["attempts"][0]["reason"]) == ("rejected_verification", "source_not_improved")
    saved = outcome(tmp_path, 0)
    assert saved["outcome"] == "rejected_verification"
    assert saved["after_digest"] == Playbook().digest != saved["proposal_digest"]
    status = json.loads((tmp_path / "epoch_001" / "item_00000" / "record.json").read_text())["status"]
    assert status == "complete"


def test_solved_source_item_must_stay_solved(tmp_path):
    world = World()
    model = ScriptedModel([reflection(), add("BREAKS_B in all cases")])
    result = finer_learner(tmp_path, model, world).run([item("b", broken_by="BREAKS_B")], "task")
    assert result.playbook.bullets == ()
    assert decision(tmp_path, 0)["attempts"][0]["reason"] == "source_not_improved"


@pytest.mark.parametrize("k, expected", [(8, "rejected_verification"), (0, "accepted")])
def test_regression_on_previously_solved_item_blocks_update(tmp_path, k, expected):
    world = World()
    model = ScriptedModel([reflection(), NOOP, reflection(), add("RULE_A but BREAKS_B")])
    examples = [item("b", broken_by="BREAKS_B"), item("a", needs="RULE_A")]
    finer_learner(tmp_path, model, world, rv=RVConfig(regression_k=k, verify_retries=0)).run(examples, "task")
    record = decision(tmp_path, 1)
    assert record["decision"] == expected
    if k:
        check = record["attempts"][0]
        assert (check["regression_ids"], check["regressed_ids"]) == (["b"], ["b"])
        assert check["regression"] == [{"id": "b", "reference": 1.0, "after": 0.0}]
        # Rejection records the observations made under the unchanged playbook.
        assert record["observations"] == {"a": 0.0, "b": 1.0}


def test_retry_gets_train_only_verification_feedback_and_can_succeed(tmp_path):
    world = World()
    model = ScriptedModel([reflection(), add("irrelevant guidance"), add("Use RULE_A")])
    learner = finer_learner(tmp_path, model, world, rv=RVConfig(verify_retries=1))
    result = learner.run([item("a", needs="RULE_A")], "task")
    assert [b.content for b in result.playbook.bullets] == ["Use RULE_A"]
    retry = model.requests[2]
    assert "ACE Curator" in retry[0]["content"]
    feedback = json.loads(retry[1]["content"])["verification_feedback"]
    assert feedback["candidate_committed"] is False
    assert (feedback["reason"], feedback["source_score_before"], feedback["source_score_after"]) == (
        "source_not_improved", 0.0, 0.0)
    assert feedback["source_prediction_after"] == "p"
    record = decision(tmp_path, 0)
    assert [a["reason"] for a in record["attempts"]] == ["source_not_improved", None]
    summary = summarize_decisions(tmp_path)
    assert (summary["retries_used"], summary["accepted_on_retry"], summary["acceptance_rate"]) == (1, 1, 1.0)
    assert (tmp_path / "epoch_001" / "item_00000" / "rv_curator_01.json").exists()


def test_invalid_retry_output_rejects_the_transaction(tmp_path):
    world = World()
    model = ScriptedModel([reflection(), add("irrelevant"), "not json", "still not json"])
    result = finer_learner(tmp_path, model, world, rv=RVConfig(verify_retries=1)).run(
        [item("a", needs="RULE_A")], "task")
    assert result.playbook.bullets == ()
    record = decision(tmp_path, 0)
    assert (record["decision"], record["retry_outcome"]) == ("rejected_verification", "invalid_output")


def test_memorization_filter_runs_before_any_replay_of_the_candidate(tmp_path):
    query = "The company reported total revenue of 150.0 million dollars for the fiscal year"
    copied = "RULE_A: reported total revenue of 150.0 million dollars for the fiscal year"
    for rv, expected in ((RVConfig(verify_retries=0), "rejected_verification"),
                         (RVConfig(verify_retries=0, anti_memorization_ngram=0, number_filter=False), "accepted")):
        workspace = tmp_path / expected
        world = World()
        model = ScriptedModel([reflection(), add(copied)])
        finer_learner(workspace, model, world, rv=rv).run([item("a", query, needs="RULE_A")], "task")
        record = decision(workspace, 0)
        assert record["decision"] == expected
        if expected.startswith("rejected"):
            kinds = {v["kind"] for v in record["attempts"][0]["memorization_violations"]}
            assert kinds == {"ngram", "number"}
            assert len(world.replays) == 1  # only s under the unchanged playbook


def test_instance_number_and_ngram_rules():
    assert instance_numbers("Item 1 of the 10-K for 2019 shows 4.5% and 1,234.5") == {"2019", "4.5", "1234.5"}
    bullets = [Bullet("b1", "r", "Tag the share count, step 1, in a 10-K."),
               Bullet("b2", "r", "Mentions 2.5 explicitly.")]
    query = "Shares issued were 2.5 million in the 10-K filed in 2019 under the plan"
    found = memorization_violations(bullets, query, ngram=8, numbers=True)
    assert found == [{"bullet_id": "b2", "kind": "number", "value": "2.5"}]
    assert memorization_violations(bullets, query, ngram=8, numbers=False) == []


def test_counter_only_change_is_committed_without_replaying_a_candidate(tmp_path):
    world = World()
    model = ScriptedModel([reflection(), add("RULE_A"),
                           reflection([{"id": "b000001", "label": "helpful"}]), NOOP])
    result = finer_learner(tmp_path, model, world).run([item("a", needs="RULE_A"), item("e")], "task")
    assert (result.playbook.bullets[0].content, result.playbook.bullets[0].helpful) == ("RULE_A", 1)
    assert decision(tmp_path, 1)["decision"] == "no_content_change"
    assert len(world.replays) == 3  # s and s' for item a, s for item e


def test_capacity_rejection_passes_through_and_survives_resume(tmp_path):
    config = ACEConfig(epochs=1, capacity_policy="reject_update", max_playbook_bytes=60)
    world = World()
    model = ScriptedModel([reflection(), add("x" * 200), add("y" * 200)])
    result = finer_learner(tmp_path, model, world, config=config).run([item("a", needs="RULE_A")], "task")
    assert result.playbook.bullets == ()
    assert decision(tmp_path, 0)["decision"] == "rejected_capacity"
    assert summarize_decisions(tmp_path)["decisions"]["rejected_capacity"] == 1
    again = finer_learner(tmp_path, ScriptedModel([]), World(), config=config).run(
        [item("a", needs="RULE_A")], "task", resume=True)
    assert again.playbook == result.playbook


def test_resumed_run_takes_identical_decisions(tmp_path):
    examples = [item("b", broken_by="BREAKS_B"), item("a", needs="RULE_A"), item("d", needs="RULE_D")]
    script = [reflection(), NOOP, reflection(), add("RULE_A"), reflection(), add("RULE_D BREAKS_B")]
    full = finer_learner(tmp_path / "full", ScriptedModel(script), World()).run(examples, "task")
    crashed = script[:-1] + [Crash()]
    with pytest.raises(Crash):
        finer_learner(tmp_path / "resumed", ScriptedModel(crashed), World()).run(examples, "task")
    resumed = finer_learner(tmp_path / "resumed", ScriptedModel(script[-1:]), World()).run(
        examples, "task", resume=True)
    assert resumed.playbook == full.playbook
    for index in range(3):
        assert decision(tmp_path / "resumed", index) == decision(tmp_path / "full", index)
    final = decision(tmp_path / "full", 2)
    assert final["decision"] == "rejected_verification"
    assert final["attempts"][0]["regression_ids"] == ["b", "a"]
    assert summarize_decisions(tmp_path / "resumed") == summarize_decisions(tmp_path / "full")


def test_random_admission_is_seeded_and_never_replays_candidates(tmp_path):
    examples = [item(str(i), needs=f"RULE_{i}") for i in range(6)]
    script = [value for i in range(6) for value in (reflection(), add(f"irrelevant {i}"))]
    runs = []
    for name in ("one", "two"):
        world = World()
        rv = RVConfig(admission="random", admission_rate=0.5)
        finer_learner(tmp_path / name, ScriptedModel(script), world, rv=rv).run(examples, "task")
        runs.append([decision(tmp_path / name, i)["decision"] for i in range(6)])
        assert len(world.replays) == 6
    assert runs[0] == runs[1]
    assert set(runs[0]) == {"accepted", "rejected_random"}
    for rate, expected in ((1.0, "accepted"), (0.0, "rejected_random")):
        workspace = tmp_path / str(rate)
        finer_learner(workspace, ScriptedModel(script), World(),
                      rv=RVConfig(admission="random", admission_rate=rate)).run(examples, "task")
        assert {decision(workspace, i)["decision"] for i in range(6)} == {expected}
        assert outcome(workspace, 0)["outcome"] == expected


def test_config_validation_and_whole_rewrite_guard(tmp_path):
    for bad in ({"admission": "random"}, {"admission_rate": 0.5}, {"verify_retries": 2},
                {"anti_memorization_ngram": 2}, {"regression_mode": "loose"}, {"regression_k": -1}):
        with pytest.raises(ACEError):
            RVConfig(**bad)
    with pytest.raises(ACEError):
        RVACELearner(ACEConfig(whole_rewrite=True), None, None, None, tmp_path,
                     rv_config=RVConfig(), replay=lambda e, p: {"score": 0})


def test_replay_scores_outside_unit_interval_are_rejected(tmp_path):
    world = World()
    learner = RVACELearner(ACEConfig(epochs=1), ScriptedModel([reflection(), add("RULE_A")]), world.generate,
                           lambda p: 0.0, tmp_path, rv_config=RVConfig(verify_retries=0),
                           replay=lambda example, playbook: {"score": 2.0})
    result = learner.run([item("a", needs="RULE_A")], "task")
    assert result.history[0]["item_failures"] == 1
    assert not (tmp_path / "epoch_001" / "item_00000" / "rv_decision.json").exists()


# ---------------------------------------------------------------- unverifiable transactions

def test_unusable_replay_is_not_committed_and_is_cached(tmp_path):
    """A replay with no usable response rejects the transaction instead of failing the item."""
    examples = [item("a", needs="RULE_A")]
    world = UnusableWorld()
    first = finer_learner(tmp_path, ScriptedModel([reflection(), add("RULE_A")]), world).run(examples, "task")
    assert first.playbook.bullets == ()
    record = decision(tmp_path, 0)
    assert (record["decision"], record["unverified_reason"]) == ("rejected_unverified", "replay_unavailable")
    assert record["unverified"] == {"stage": "source_after", "error_class": "ProviderError"}
    assert (record["source_score_before"], record["observations"]) == (0.0, {"a": 0.0})
    assert outcome(tmp_path, 0)["outcome"] == "rejected_unverified"
    saved = json.loads((tmp_path / "epoch_001" / "item_00000" / "record.json").read_text())
    assert (saved["status"], saved["playbook"]["bullets"]) == ("complete", [])
    assert summarize_decisions(tmp_path)["unverified"] == {"replay_unavailable": 1}
    # The repair path re-executes the item; the unusable response is cached, not regenerated.
    calls = world.calls
    (tmp_path / "epoch_001" / "item_00000" / "record.json").unlink()
    again = finer_learner(tmp_path, ScriptedModel([]), world).run(examples, "task", resume=True)
    assert (again.playbook, decision(tmp_path, 0)) == (first.playbook, record)
    assert world.calls == calls


def test_unusable_source_replay_skips_the_curator(tmp_path):
    """Without a measurement of the current playbook there is nothing to verify."""
    world = UnusableWorld(always=True)
    model = ScriptedModel([reflection()])
    result = finer_learner(tmp_path, model, world).run([item("a", needs="RULE_A")], "task")
    assert result.playbook.bullets == ()
    record = decision(tmp_path, 0)
    assert (record["unverified"]["stage"], record["source_score_before"], record["attempts"]) == (
        "source_before", None, [])
    assert record.get("curator_outcome") is None
    assert len(model.requests) == 1  # only the Reflector; the Curator is never asked
    assert summarize_decisions(tmp_path)["items_with_decisions"] == 1


def test_invalid_curator_proposal_is_not_committed(tmp_path):
    """Two proposals over the per-bullet 8,000-byte cap roll back instead of failing the item."""
    world = World()
    huge = add("x" * 9_000)
    config = ACEConfig(epochs=1, max_curator_attempts=2)
    result = finer_learner(tmp_path, ScriptedModel([reflection(), huge, huge]), world, config=config).run(
        [item("a", needs="RULE_A")], "task")
    assert result.playbook.bullets == ()
    record = decision(tmp_path, 0)
    assert (record["decision"], record["unverified_reason"], record["curator_outcome"]) == (
        "rejected_unverified", "curator_output_invalid", "invalid_output")
    assert (record["attempts"], record["observations"]) == ([], {"a": 0.0})
    assert outcome(tmp_path, 0)["outcome"] == "rejected_unverified"
    assert json.loads((tmp_path / "epoch_001" / "item_00000" / "record.json").read_text())["status"] == "complete"


# ---------------------------------------------------------------- AppWorld ADD-only

def view(query):
    from rsi.appworld_conversation import training_conversation
    raw = {"id": "synthetic_1", "task_id": "synthetic_1", "split": "train",
           "query": query, "reference_solution": "COMPLETE_REFERENCE",
           "report": "COMPLETE_TRAINING_REPORT", "score": 0.0, "success": False,
           "steps": 1, "context_digest": "a" * 64,
           "solver_initial_messages": [{"role": "user", "content": "Task: " + query}],
           "trajectory": [{"steps": 1, "done": True, "code": "print('candidate')",
                           "assistant_text": "I will inspect the result.\n```python\nprint('candidate')\n```",
                           "observation": "COMPLETE_OBSERVATION"}]}
    return training_conversation(raw, record_id="b" * 64)


def native_reflection():
    return {key: "Training-supported finding: " + key for key in REFLECTION_FIELDS}


def native_add(text):
    return {"reasoning": "Based on the current training episode",
            "operations": [{"type": "ADD", "section": "verification_checklist", "content": text}]}


def test_appworld_add_only_gate_uses_after_only_regression(tmp_path):
    examples = [{"id": "t1", "split": "train", "broken_by": "BREAKS_T1"},
                {"id": "t2", "split": "train", "needs": "RULE_T2"}]
    model = ScriptedModel([native_reflection(), native_add("Verify outputs before finishing"),
                           native_reflection(), native_add("RULE_T2 then BREAKS_T1")])
    world = World()
    config = ACEConfig(epochs=1, max_reflection_attempts=1, max_curator_attempts=1, max_consecutive_failures=1)
    rv = RVConfig(regression_k=2, regression_mode="after_only", verify_retries=0, number_filter=False)
    learner = RVAddOnlyLearner(config, model, lambda example, playbook: view(f"Do task {example['id']}"),
                               lambda playbook: float(len(playbook.bullets)), tmp_path,
                               rv_config=rv, replay=world.replay)
    result = learner.run(examples, "task")
    assert [b.content for b in result.playbook.bullets] == ["Verify outputs before finishing"]
    assert decision(tmp_path, 0)["decision"] == "accepted"
    second = decision(tmp_path, 1)
    assert second["decision"] == "rejected_verification"
    assert second["attempts"][0]["regression"] == [{"id": "t1", "reference": 1.0, "after": 0.0}]
    # after_only never replays a regression item under the unchanged playbook.
    assert ("t1", result.playbook.digest) not in world.replays[2:]
    assert (tmp_path / "role_profile.json").exists()


def test_appworld_variant_refuses_retries(tmp_path):
    config = ACEConfig(epochs=1, max_reflection_attempts=1, max_curator_attempts=1, max_consecutive_failures=1)
    with pytest.raises(ACEError):
        RVAddOnlyLearner(config, None, None, None, tmp_path, rv_config=RVConfig(verify_retries=1),
                         replay=lambda e, p: {"score": 0})


# ---------------------------------------------------------------- runners and statistics

def test_bootstrap_copies_match_the_original_procedures():
    sys.path.insert(0, str(ROOT / "scripts"))
    import analyze_local_results as original
    base = {str(i): float(i % 3 == 0) for i in range(40)}
    changed = {str(i): float(i % 2 == 0) for i in range(40)}
    ours = finer_interval(base, changed, repeats=400)
    theirs = original.paired_interval(base, changed, "finer", repeats=400)["metrics"]["official_mean_token_match"]
    assert (ours["delta_pp"], ours["ci_low_pp"], ours["ci_high_pp"]) == (
        theirs["delta_pp"], theirs["ci_low_pp"], theirs["ci_high_pp"])
    spec = importlib.util.spec_from_file_location(
        "summarize_results_copy", ROOT / "experiments" / "appworld_formal_retrain" / "summarize_results.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    ids = [f"s{i}_{j}" for i in range(7) for j in (1, 2, 3)]
    a = {t: float((len(t) + int(t[1])) % 2) for t in ids}
    b = {t: float(int(t[1]) % 3 == 0 or t.endswith("_1")) for t in ids}
    ours, theirs = appworld_interval(a, b, ids, n_boot=900), module.scenario_bootstrap_ci(a, b, ids, n_boot=900)
    for key in ("tgc_diff_pp", "tgc_95ci_pp", "sgc_diff_pp", "sgc_95ci_pp"):
        assert ours[key] == theirs[key]


def test_test_ext_excludes_seen_test_duplicate_and_repeated_items():
    from rsi.finer import FinerExample
    from run_finer import derive_test_ext, question_fingerprint
    train = [FinerExample(str(i), f"train question {i}", "x") for i in range(10)]
    train[7] = FinerExample("7", "train question 6", "x")
    val = [FinerExample(str(i), f"val question {i}", "x", "val") for i in range(5)]
    ids, excluded = derive_test_ext(
        train, val, 3, 2, blocked_fingerprints=[question_fingerprint("train question 5")],
        test_fingerprints=[question_fingerprint("val question 3")])
    assert ids == ["train:3", "train:4", "train:6", "train:8", "train:9", "val:2", "val:4"]
    assert excluded == {"train:seen_in_learning_or_pilot": 1, "train:duplicate_within_test_ext": 1,
                        "val:duplicates_test": 1}


def test_appworld_partial_score():
    from run_appworld import partial_score
    assert partial_score({}, True) == 1.0
    assert partial_score({"passes": [1, 2], "failures": [3, 4, 5, 6]}, False) == pytest.approx(1 / 3)
    assert partial_score({"num_tests": 4, "pass_count": 1}, False) == 0.25
    assert partial_score({"passes": [1], "failures": []}, False) == 0.999
    with pytest.raises(ValueError):
        partial_score({"success": False}, False)


def test_new_code_stays_outside_the_registered_implementation_hashes():
    from rsi.runner import implementation_hashes
    assert not any("rv_ace" in path for path in implementation_hashes())


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def test_finer_freeze_barrier_and_analysis_offline(tmp_path):
    import run_finer
    from rsi.io import digest
    plan = {"test_ids": [str(i) for i in range(10)], "test_ext_ids": [f"train:{i}" for i in range(6)],
            "acceptance_band": [0.1, 0.9], "analysis": run_finer.ANALYSIS,
            "old_arms": {name: {"published_test_score": 0.5} for name in run_finer.OLD_ARMS}}
    _write(tmp_path / "plan.json", plan)
    _write(tmp_path / "plan_digest.json", {"digest": digest(plan)})
    protocol = {"stage": "formal", "dataset": "finer"}
    for index, arm in enumerate(run_finer.RV_ARMS):
        ws = tmp_path / "arms" / arm
        _write(ws / "experiment.json", {"plan_digest": digest(plan), "protocol": protocol, "arm": arm})
        _write(ws / "result.json", {"status": "complete", "score": 0.8, "best_epoch": 1, "bullets": index,
                                    "rendered_bytes": 10, "rv_config": {"admission_rate": None},
                                    "artifact": {"kind": "ace", "playbook": {"bullets": [], "next_id": index + 1}},
                                    "rv_summary": {"acceptance_rate": 0.4, "gated_proposals": 5,
                                                   "decisions": {"accepted": 2}, "retries_used": 1,
                                                   "replay_calls": 9}})
    with pytest.raises(SystemExit):
        run_finer.require_barrier(tmp_path, plan)  # no test access before the freeze
    run_finer.cmd_status(tmp_path)
    assert json.loads((tmp_path / "status.json").read_text())["stage1_gate"]["pass"] is True
    run_finer.cmd_freeze(tmp_path)
    run_finer.require_barrier(tmp_path, plan)
    with pytest.raises(SystemExit):
        run_finer.cmd_learn(tmp_path, "rv_ace", None, False)  # learning is closed after the barrier
    for arm in ("rv_ace", "rv_random"):
        ws = tmp_path / "arms" / arm
        artifact = json.loads((ws / "result.json").read_text())["artifact"]
        for split, ids in (("test", plan["test_ids"]), ("test_ext", plan["test_ext_ids"])):
            good = arm == "rv_ace"
            rows = [{"id": key, "score": float(good or i % 2 == 0)} for i, key in enumerate(ids)]
            _write(ws / f"evaluation_{split}.json", {"score": sum(r["score"] for r in rows) / len(rows),
                                                     "count": len(rows), "failures": 0, "per_example_scores": rows,
                                                     "artifact_digest": digest(artifact)})
    run_finer.cmd_analyze(tmp_path)
    analysis = json.loads((tmp_path / "analysis.json").read_text())
    h2 = {row["split"]: row for row in analysis["comparisons"]
          if (row["reference"], row["candidate"]) == ("rv_random", "rv_ace")}
    assert set(h2) == {"test", "test_ext", "combined"}
    assert h2["test"]["delta_pp"] == pytest.approx(50.0)
    assert h2["combined"]["units"] == 16
    assert "rv_random" in (tmp_path / "analysis.md").read_text(encoding="utf-8")


def test_amendment_repair_and_audit_offline(tmp_path):
    import run_finer
    from rsi.io import digest as io_digest
    plan = {"train_ids": [], "val_ids": [], "rv_base_config": {}, "arm_overrides": {},
            "protocol": {"stage": "formal"}, "implementation_hashes": {},
            "rv_hashes": {"rv_ace.py": "0" * 64, "run_finer.py": "1" * 64, "rv_stats.py": "2" * 64}}
    _write(tmp_path / "plan.json", plan)
    _write(tmp_path / "plan_digest.json", {"digest": io_digest(plan)})
    run_finer.cmd_amend(tmp_path, "test reason")
    amendment = json.loads((tmp_path / "amendment.json").read_text())
    assert amendment["changed_files"] == ["run_finer.py", "rv_ace.py"]
    assert run_finer.code_version(plan, amendment) == "amendment-1"
    run_finer.cmd_amend(tmp_path, "test reason")  # idempotent while nothing else changed
    empty, one = Playbook().digest, Playbook((Bullet("b000001", "rules", "RULE_A"),)).digest
    for name in ("rv_ace", "rv_no_filter"):
        _write(tmp_path / "arms" / name / "experiment.json", {
            "plan_digest": io_digest(plan), "protocol": {"stage": "formal"}, "arm": name,
            "rv_ace_sha256": "0" * 64})
    clean = tmp_path / "arms" / "rv_ace" / "learning" / "epoch_001"
    for index in range(2):
        _write(clean / f"item_{index:05d}" / "record.json",
               {"before_digest": empty, "status": "complete", "playbook": {"bullets": [], "next_id": 1}})
        _write(clean / f"item_{index:05d}" / "rv_decision.json",
               {"decision": "rejected_verification", "committed_digest": empty, "observations": {"a": 0.0}})
    learning = tmp_path / "arms" / "rv_no_filter" / "learning" / "epoch_001"
    _write(learning / "item_00000" / "record.json",
           {"before_digest": empty, "status": "failed", "error": "ProviderError",
            "playbook": {"bullets": [], "next_id": 1}})
    _write(learning / "item_00001" / "record.json",
           {"before_digest": empty, "status": "complete", "playbook": {"bullets": [], "next_id": 1}})
    _write(learning / "item_00001" / "rv_decision.json",
           {"decision": "rejected_unverified", "committed_digest": empty,
            "unverified_reason": "replay_unavailable", "unverified": {"stage": "regression:b"},
            "observations": {"b": 1.0}})
    with pytest.raises(SystemExit):
        run_finer.cmd_audit(tmp_path)  # a failed record blocks the audit until it is repaired
    assert not (learning / "item_00000" / "record.superseded_amendment-1.json").exists()
    rows = run_finer.rename_failed_records(learning.parent, "amendment-1")
    assert [row["item"] for row in rows] == ["epoch_001/item_00000"]
    assert (learning / "item_00000" / "record.superseded_amendment-1.json").exists()
    assert not (learning / "item_00000" / "record.json").exists()
    log = json.loads((learning.parent.parent / "retry_failed.json").read_text())  # alongside result.json
    assert log["runs"][0]["records"][0]["error"] == "ProviderError"
    run_finer.cmd_audit(tmp_path)
    audit = json.loads((tmp_path / "audit.json").read_text())
    by_arm = {row["arm"]: row for row in audit["arms"]}
    assert audit["pass"] is True
    assert by_arm["rv_ace"]["same_rule_path_as_pre_registered"] is True
    assert (by_arm["rv_no_filter"]["failed_records"], by_arm["rv_no_filter"]["superseded_records"]) == (0, 1)
    assert by_arm["rv_no_filter"]["decisions"] == {"rejected_unverified": 1}
    assert by_arm["rv_no_filter"]["same_rule_path_as_pre_registered"] is False
    # A failure whose successor expects a different playbook cannot be repaired this way.
    _write(learning / "item_00002" / "record.json",
           {"before_digest": empty, "status": "failed", "playbook": {"bullets": [], "next_id": 1}})
    _write(learning / "item_00003" / "record.json",
           {"before_digest": one, "status": "complete",
            "playbook": {"bullets": [{"id": "b000001", "section": "rules", "content": "RULE_A",
                                      "helpful": 0, "harmful": 0, "neutral": 0}], "next_id": 2}})
    with pytest.raises(SystemExit):
        run_finer.rename_failed_records(learning.parent, "amendment-1")
    assert (learning / "item_00002" / "record.json").exists()


def test_adopt_amendment_touches_only_the_code_hash(tmp_path):
    import run_finer
    from rsi.io import digest as io_digest
    plan = {"rv_hashes": {"rv_ace.py": "0" * 64}}
    amendment = {"id": "amendment-1", "after": {"rv_ace.py": "a" * 64}}
    identity = {"plan_digest": io_digest(plan), "arm": "rv_no_filter", "protocol": {"stage": "formal"},
                "rv_ace_sha256": "0" * 64}
    ws = tmp_path / "arms" / "rv_no_filter"
    _write(ws / "experiment.json", identity)
    stored = run_finer.adopt_amendment(ws, plan, amendment, identity)
    assert stored["rv_ace_sha256"] == "a" * 64
    assert stored["amendments"][0]["rv_ace_sha256_before"] == "0" * 64
    assert json.loads((ws / "experiment.json").read_text()) == stored
    assert run_finer.adopt_amendment(ws, plan, amendment, identity) == stored  # applied once
    with pytest.raises(SystemExit):
        run_finer.adopt_amendment(ws, plan, amendment, dict(identity, protocol={"stage": "pilot"}))
    import csv
    import run_appworld
    repo_plan = json.loads(run_appworld.REPO_PLAN.read_text(encoding="utf-8"))
    _write(tmp_path / "plan.json", {"test_ids": repo_plan["test_ids"]})
    _write(tmp_path / "protocols" / "rv_ace.json", {"max_steps": 40})
    rows = list(csv.DictReader((ROOT / "results" / "appworld" / "paired_test_tasks.csv").open(encoding="utf-8-sig")))
    by_id = {row["task_id"]: row for row in rows}
    for split in run_appworld.SPLITS:
        per_task = [{"id": tid, "score": float(by_id[tid]["ace_score"]), "steps": int(by_id[tid]["ace_steps"])}
                    for tid in repo_plan["test_ids"][split]]
        _write(tmp_path / "runs" / "rv_ace" / f"evaluation_{split}.json", {"per_example_scores": per_task})
    _write(tmp_path / "runs" / "rv_ace" / "result.json", {"score": 0.5})
    run_appworld.cmd_analyze(tmp_path)
    analysis = json.loads((tmp_path / "analysis.json").read_text(encoding="utf-8"))
    published = json.loads((ROOT / "results" / "appworld" / "final_summary.json").read_text(encoding="utf-8"))
    combined = published["stage2_combined_150"]["ace"]
    assert analysis["metrics"]["combined"]["rv_ace"]["TGC"] == pytest.approx(combined["TGC_percent"])
    assert analysis["metrics"]["combined"]["rv_ace"] == analysis["metrics"]["combined"]["ace"]
    same = [row for row in analysis["comparisons"] if row["reference"] == "ace"]
    assert all(row["tgc_diff_pp"] == 0 and row["improved"] == row["regressed"] == 0 for row in same)


# ---------------------------------------------------------------- AppWorld Stage 3 resilience

def test_appworld_role_single_message_trimmer_preserves_header_and_fits_budget():
    import run_appworld
    from types import SimpleNamespace
    from rsi.ace import Playbook
    from rsi.ace_appworld import build_role_messages
    from rsi.appworld_conversation import training_conversation

    traj = [
        {"steps": i + 1, "done": i == 9, "code": f"print({i})",
         "assistant_text": f"Step {i} checking venmo contacts.\n```python\nprint({i})\n```",
         "observation": f"REP_OBS_{i}_" + ("x" * 2400)}
        for i in range(10)
    ]
    raw = {
        "id": "afc0fce_3", "task_id": "afc0fce_3", "split": "train",
        "query": "Find roommate transactions.",
        "reference_solution": "GT_MARKER_CODE = 12345",
        "report": "REPORT_MARKER_FAIL_9",
        "score": 0.0, "success": False, "steps": len(traj), "context_digest": "a" * 64,
        "solver_initial_messages": [
            {"role": "user", "content": "Demo intro"},
            {"role": "user", "content": "Using these APIs, now generate code to solve the actual task:\nTask: Find roommate transactions."},
        ],
        "trajectory": traj,
    }
    rollout = training_conversation(raw, record_id="c" * 64)
    msgs = build_role_messages("reflector", rollout, Playbook())
    assert len(msgs) == 1 and run_appworld.CONVERSATION_HEADER in msgs[0]["content"]

    class FakeClient:
        config = SimpleNamespace(context_limit_tokens=10_000, max_output_tokens=2_000)

        @staticmethod
        def _input_tokens(messages):
            # Deterministic 3-chars-per-token proxy (~10k tokens for ~30k chars)
            return sum(len(m["content"]) for m in messages) // 3

    orig_tokens = FakeClient._input_tokens(msgs)
    assert orig_tokens > 8_000
    fitted, info = run_appworld.fit_role_messages_to_context(FakeClient(), msgs)
    assert info["trimmer"] == "role_single_message"
    assert info["trimmed_tokens"] <= info["max_input_tokens"] == 8_000
    assert info["actions"] and all(a.startswith("elide_role_obs[") for a in info["actions"])
    # Header (prompt template, GT code, test report) is untouched byte-for-byte.
    orig_header = msgs[0]["content"].split(run_appworld.CONVERSATION_HEADER, 1)[0]
    fitted_header = fitted[0]["content"].split(run_appworld.CONVERSATION_HEADER, 1)[0]
    assert fitted_header == orig_header
    assert "GT_MARKER_CODE = 12345" in fitted_header and "REPORT_MARKER_FAIL_9" in fitted_header
    assert "[NOT SHOWN FOR BREVITY]" in fitted[0]["content"]
    # Terminal step observation is kept while earlier ones were elided.
    assert "REP_OBS_9_" in fitted[0]["content"]


def test_appworld_resilient_learner_turns_role_failures_into_rejected_unverified(tmp_path):
    import run_appworld
    from rsi.ace import ACEConfig

    learner_cls = run_appworld.make_appworld_resilient_learner_cls(RVAddOnlyLearner)
    examples = [
        {"id": "t1", "split": "train", "needs": "R1"},
        {"id": "t2", "split": "train", "needs": "R2"},
        {"id": "t3", "split": "train", "needs": "R3"},
    ]

    class FaultyRoleModel:
        def __init__(self):
            self.step = 0

        def __call__(self, *, model, messages):
            self.step += 1
            if self.step == 1:
                # Item 0 Reflector hits ProviderError (e.g. unrecoverable overflow / truncation)
                raise ProviderError("Local response did not finish normally; saved response is not usable")
            if self.step == 2:
                # Item 1 Reflector succeeds...
                return json.dumps(native_reflection())
            if self.step == 3:
                # ...but Item 1 Curator returns malformed JSON (rejected without retry)
                return "{not valid json"
            if self.step == 4:
                # Item 2 Reflector + Curator succeed normally
                return json.dumps(native_reflection())
            return json.dumps(native_add("R3"))

    world = World()
    config = ACEConfig(epochs=1, max_reflection_attempts=1, max_curator_attempts=1, max_consecutive_failures=1)
    rv = RVConfig(regression_k=2, regression_mode="after_only", verify_retries=0, number_filter=False)
    learner = learner_cls(config, FaultyRoleModel(), lambda ex, pb: view(f"Do task {ex['id']}"),
                          lambda pb: float(len(pb.bullets)), tmp_path, rv_config=rv, replay=world.replay)
    result = learner.run(examples, "task")
    assert result.stop_reason == "epoch_limit"
    assert result.history[0]["item_failures"] == 0
    assert [b.content for b in result.playbook.bullets] == ["R3"]
    d0, d1, d2 = decision(tmp_path, 0), decision(tmp_path, 1), decision(tmp_path, 2)
    assert (d0["decision"], d0["unverified_reason"]) == ("rejected_unverified", "reflector_unavailable")
    assert (d1["decision"], d1["unverified_reason"]) == ("rejected_unverified", "curator_output_invalid")
    assert d2["decision"] == "accepted"
    summary = summarize_decisions(tmp_path)
    assert summary["items_with_decisions"] == 3
    assert summary["decisions"]["rejected_unverified"] == 2
    assert summary["unverified"] == {"reflector_unavailable": 1, "curator_output_invalid": 1}
