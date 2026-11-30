"""MCE mechanism tests use deterministic callbacks; no provider or dataset access."""
import json
from pathlib import Path
import tempfile
import unittest

from rsi.mce import (
    ContextArtifact, EvaluationResult, MCEConfig, MCEError, MCELearner, MCEStop,
)


class ScriptedModel:
    def __init__(self, responses, events=None):
        self.responses = iter(responses)
        self.messages = []
        self.events = events if events is not None else []

    def __call__(self, *, model, messages):
        self.messages.append((model, messages))
        self.events.append("meta" if "meta-agent" in messages[0]["content"] else "base")
        value = next(self.responses)
        if isinstance(value, BaseException):
            raise value
        return json.dumps(value)


class TestMCE(unittest.TestCase):
    def test_rendered_budget_counts_headings_and_allows_bounded_repair(self):
        oversized = {"r.md": "x" * 11996}  # 12000 stored, 12003 rendered bytes.
        artifact = ContextArtifact(oversized, 12000)
        with self.assertRaisesRegex(MCEError, "actual=12003, limit=12000, excess=3"):
            artifact.render("probe", max_bytes=12000)
        model = ScriptedModel([{"files": oversized}, {"files": {"r.md": "精简规则"}}])
        with tempfile.TemporaryDirectory() as temp:
            learner = MCELearner(MCEConfig(max_artifact_bytes=12000, max_base_steps=2),
                                 model, None, temp)
            trace = []
            result = learner._engineer(Path(temp), "engineering skill", ContextArtifact({}, 12000),
                                       [], "task", trace)
            self.assertEqual(result.files["r.md"], "精简规则")
            self.assertIn("actual=12003", trace[0]["feedback"]["error"])
            payload = json.loads(model.messages[0][1][1]["content"])
            self.assertEqual(payload["context_constraints"]["remaining_stored_bytes"], 12000)
            self.assertEqual(learner._calls, 2)

    def test_capacity_failure_is_atomic_and_step_bounded(self):
        model = ScriptedModel([{"action": "write", "path": "r.md", "content": "x" * 12000},
                               {"action": "write", "path": "r.md", "content": "x" * 12000}])
        prior = ContextArtifact({"safe.md": "retain"}, 12000)
        with tempfile.TemporaryDirectory() as temp:
            learner = MCELearner(MCEConfig(max_artifact_bytes=12000, max_base_steps=2),
                                 model, None, temp)
            trace = []
            with self.assertRaisesRegex(MCEError, "step budget"):
                learner._engineer(Path(temp), "skill", prior, [], "task", trace)
            self.assertEqual(learner._calls, 2)
            self.assertEqual(dict(prior.files), {"safe.md": "retain"})
            self.assertEqual(trace[0]["feedback"]["context_constraints"]["current_stored_bytes"], 13)
            self.assertIn("actual=12017", trace[0]["feedback"]["error"])

    def test_prior_best_warmstart_history_and_best_skill_pair(self):
        events, evaluated = [], []
        model = ScriptedModel([
            {"skill": "skill-one"}, {"files": {"rules.md": "good"}},
            {"skill": "skill-two"}, {"files": {"rules.md": "bad"}},
            {"skill": "skill-three"}, {"files": {"rules.md": "best"}},
        ], events)

        def evaluate(context, split):
            content = context.files.get("rules.md", "empty")
            evaluated.append((content, split))
            events.append("evaluate:" + content + ":" + split)
            scores = {"empty": .1, "good": .7, "bad": .2, "best": .9}
            return EvaluationResult(scores[content], [{"feedback": "train-example"}])

        with tempfile.TemporaryDirectory() as temp:
            result = MCELearner(MCEConfig(iterations=3), model, evaluate, temp).run("task")
            self.assertEqual((result.score, result.skill, result.best_iteration), (.9, "skill-three", 3))
            self.assertEqual([r["prior_best_iteration"] for r in result.history], [0, 1, 1])
            # The bad candidate never becomes a rollout source or warm-start.
            self.assertEqual(evaluated, [("empty", "val"), ("empty", "train"),
                ("good", "train"), ("good", "val"), ("good", "train"),
                ("bad", "train"), ("bad", "val"), ("good", "train"),
                ("best", "train"), ("best", "val")])
            self.assertLess(events.index("meta"), events.index("evaluate:empty:train"))
            third_meta = json.loads(model.messages[4][1][1]["content"])
            self.assertEqual(len(third_meta["history"]), 2)
            self.assertEqual(third_meta["history"][1]["files"]["rules.md"], "bad")
            third_base = json.loads(model.messages[5][1][1]["content"])
            self.assertEqual(third_base["prior_best_files"], {"rules.md": "good"})
            checkpoint = json.loads((Path(temp) / "best/bundle.json").read_text())
            self.assertEqual(checkpoint["skill"], "skill-three")
            self.assertEqual(checkpoint["files"], {"rules.md": "best"})

    def test_validation_trajectories_never_reach_models_or_disk(self):
        model = ScriptedModel([{"skill": "learn-general-rules"}, {"files": {"r.md": "rule"}}])

        def evaluate(context, split):
            return EvaluationResult(float(bool(context.files)), [{
                "answer": "VALIDATION_SECRET" if split == "val" else "training-answer"}])

        with tempfile.TemporaryDirectory() as temp:
            MCELearner(MCEConfig(iterations=1), model, evaluate, temp).run("task")
            self.assertNotIn("VALIDATION_SECRET", json.dumps(model.messages))
            for path in Path(temp).rglob("*.json"):
                self.assertNotIn("VALIDATION_SECRET", path.read_text())
            self.assertIn("training-answer", json.dumps(model.messages))

    def test_failed_candidate_rolls_back_and_secret_errors_are_redacted(self):
        model = ScriptedModel([
            {"skill": "first"}, {"files": {"r.md": "safe"}},
            {"skill": "second"}, RuntimeError("api-key-secret"),
        ])

        def evaluate(context, split):
            return EvaluationResult(float(bool(context.files)), [])

        with tempfile.TemporaryDirectory() as temp:
            result = MCELearner(MCEConfig(iterations=2), model, evaluate, temp).run("task")
            self.assertEqual(result.best_iteration, 1)
            self.assertEqual(result.skill, "first")
            self.assertEqual(result.history[1]["status"], "failed")
            self.assertEqual(result.history[1]["error"], "RuntimeError")
            self.assertNotIn("api-key-secret", (Path(temp) / "result.json").read_text())

    def test_resume_uses_completed_stages_without_model_or_evaluation_calls(self):
        model = ScriptedModel([{"skill": "first"}, {"files": {"r.md": "safe"}}])
        config = MCEConfig(iterations=1)
        with tempfile.TemporaryDirectory() as temp:
            original = MCELearner(config, model,
                lambda c, s: EvaluationResult(float(bool(c.files))), temp).run("task")

            def forbidden(*args, **kwargs):
                self.fail("Completed work must not be repeated on resume")

            resumed = MCELearner(config, forbidden, forbidden, temp).run("task", resume=True)
            self.assertEqual(resumed.context.digest, original.context.digest)
            self.assertEqual(resumed.llm_calls, 2)
            with self.assertRaises(MCEError):
                MCELearner(config, forbidden, forbidden, temp).run("changed task", resume=True)

    def test_failed_validation_preserves_candidate_bundle(self):
        model = ScriptedModel([{"skill": "candidate-skill"},
                               {"files": {"rules.md": "candidate-rule"}}])

        def evaluate(context, split):
            if split == "val" and context.files:
                raise RuntimeError("private-provider-error")
            return EvaluationResult(.5, [{"feedback": "training-only"}])

        with tempfile.TemporaryDirectory() as temp:
            result = MCELearner(MCEConfig(iterations=1), model, evaluate, temp).run("task")
            self.assertEqual(result.best_iteration, 0)
            self.assertEqual(result.context.files, {})
            candidate = json.loads((Path(temp) / "iteration_001/bundle.json").read_text())
            self.assertEqual(candidate["files"], {"rules.md": "candidate-rule"})
            self.assertEqual(candidate["skill"], "candidate-skill")
            self.assertEqual(candidate["metadata"]["train_score"], .5)
            self.assertEqual(candidate["metadata"]["status"], "failed")
            self.assertEqual(candidate["metadata"]["error"], "RuntimeError")
            self.assertNotIn("val_score", candidate["metadata"])
            self.assertNotIn("private-provider-error", json.dumps(candidate))
            self.assertEqual(result.history[0]["files"], {"rules.md": "candidate-rule"})

    def test_budget_stop_happens_before_another_call_and_preserves_baseline(self):
        model = ScriptedModel([{"skill": "first"}])
        with tempfile.TemporaryDirectory() as temp:
            result = MCELearner(MCEConfig(iterations=3, max_llm_calls=1), model,
                lambda c, s: EvaluationResult(.25), temp).run("task")
            self.assertEqual(result.stop_reason, "budget_or_adapter_stop")
            self.assertEqual(result.llm_calls, 1)
            self.assertEqual(result.best_iteration, 0)
            self.assertIsNone(result.skill)

    def test_interrupted_iteration_reuses_meta_rollout_and_completed_base_steps(self):
        initial_model = ScriptedModel([
            {"skill": "first"}, {"action": "write", "path": "r.md", "content": "rule"},
            KeyboardInterrupt(),
        ])
        evaluations = []

        def evaluate(context, split):
            evaluations.append((bool(context.files), split))
            return EvaluationResult(float(bool(context.files)), [{"feedback": "train"}])

        with tempfile.TemporaryDirectory() as temp:
            config = MCEConfig(iterations=1)
            with self.assertRaises(KeyboardInterrupt):
                MCELearner(config, initial_model, evaluate, temp).run("task")
            resumed_model = ScriptedModel([{"action": "finish"}])
            result = MCELearner(config, resumed_model, evaluate, temp).run("task", resume=True)
            self.assertEqual(result.context.files, {"r.md": "rule"})
            self.assertEqual(len(resumed_model.messages), 1)
            self.assertEqual(evaluations, [(False, "val"), (False, "train"),
                                          (True, "train"), (True, "val")])

    def test_invalid_json_base_response_receives_feedback_and_can_recover(self):
        calls = 0

        def complete(*, model, messages):
            nonlocal calls
            calls += 1
            return [json.dumps({"skill": "skill"}), "not valid JSON",
                    json.dumps({"files": {"r.md": "fixed"}})][calls - 1]

        with tempfile.TemporaryDirectory() as temp:
            result = MCELearner(MCEConfig(iterations=1), complete,
                lambda c, s: EvaluationResult(float(bool(c.files))), temp).run("task")
            self.assertEqual(result.context.files, {"r.md": "fixed"})
            self.assertEqual(result.history[0]["engineering_trace"][0]["action"], "invalid")

    def test_fixed_skill_ablation_uses_one_meta_call(self):
        model = ScriptedModel([
            {"skill": "fixed"}, {"files": {"r.md": "one"}},
            {"files": {"r.md": "two"}},
        ])
        scores = {"": 0, "one": .5, "two": .7}
        with tempfile.TemporaryDirectory() as temp:
            result = MCELearner(MCEConfig(iterations=2, evolve_skills=False), model,
                lambda c, s: EvaluationResult(scores[c.files.get("r.md", "")]), temp).run("task")
            self.assertEqual(result.llm_calls, 3)
            self.assertEqual([r["skill"] for r in result.history], ["fixed", "fixed"])

    def test_agent_file_actions_and_validation_feedback(self):
        model = ScriptedModel([
            {"skill": "make rules"},
            {"action": "write", "path": "../escape.md", "content": "invalid"},
            {"action": "write", "path": "rules.md", "content": "good"},
            {"action": "read", "path": "rules.md"},
            {"action": "finish"},
        ])
        with tempfile.TemporaryDirectory() as temp:
            result = MCELearner(MCEConfig(iterations=1), model,
                lambda c, s: EvaluationResult(float(bool(c.files))), temp).run("task")
            self.assertEqual(result.context.files, {"rules.md": "good"})
            self.assertIn("Invalid context artifact path", json.dumps(model.messages[2]))

    def test_artifact_retrieval_has_no_external_file_or_environment_access(self):
        attacks = [
            'import os\ndef retrieve_context(query, files):\n return os.environ',
            'def retrieve_context(query, files):\n return open("test.json").read()',
            'def retrieve_context(query, files):\n return query.__class__.__name__',
            'def retrieve_context(query, files):\n return eval(query)',
        ]
        for code in attacks:
            with self.subTest(code=code), self.assertRaises(MCEError):
                ContextArtifact({"retrieve_context.py": code})
        artifact = ContextArtifact({"rules.md": "Use training rules", "retrieve_context.py":
            'def retrieve_context(query, files):\n return files.get("rules.md", "") if "rule" in query.lower() else ""'})
        self.assertEqual(artifact.render("RULE question"), "Use training rules")
        self.assertEqual(artifact.render("unrelated"), "")
        with self.assertRaises(TypeError):
            artifact.files["mutated.md"] = "no"

    def test_runaway_retrieval_is_bounded(self):
        artifact = ContextArtifact({"retrieve_context.py":
            'def retrieve_context(query, files):\n for i in range(100000000000000):\n  pass\n return ""'})
        with self.assertRaises(MCEError):
            artifact.render("query")

    def test_substitute_agent_models_disclose_deviation(self):
        config = MCEConfig(meta_model="deepseek/deepseek-chat-v3.1",
                           base_model="deepseek/deepseek-chat-v3.1")
        self.assertIn("Controlled reimplementation", config.model_provenance)


if __name__ == "__main__":
    unittest.main()
