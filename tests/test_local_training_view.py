"""Local-only feedback budgets preserve supervision and held-out boundaries."""
from copy import deepcopy
import hashlib
import json
import re
import unittest

from rsi.local_training_view import (
    compact_finer_rollout, compact_learning_rollouts, compact_local_rollout,
)
from rsi.training_view import serialized_size


class LocalTrainingViewTests(unittest.TestCase):
    def finer(self):
        return {"id": "train-1", "split": "train", "query": "Which financial tag applies?",
                "label": "Revenue", "prediction": "Assets", "score": 0.0,
                "format_error": False, "reasoning": "The text describes revenue.",
                "messages": [{"role": "user", "content": "fixed background " * 1000}],
                "raw": '{"reasoning":"duplicate","final_answer":"Assets"}'}

    def test_finer_keeps_facts_and_removes_duplicate_prompt_output_without_mutation(self):
        source = self.finer()
        original = deepcopy(source)
        view = compact_finer_rollout(source)
        for name in ("id", "query", "label", "prediction", "score", "format_error", "reasoning"):
            self.assertEqual(view[name], source[name])
        self.assertNotIn("messages", view)
        self.assertNotIn("raw", view)
        self.assertEqual(view["_training_view"]["removed_fields"], ["messages", "raw"])
        self.assertEqual(view["_training_view"]["truncated_fields"], [])
        self.assertEqual(source, original)
        self.assertLessEqual(serialized_size(view), 4096)

    def test_long_unicode_reasoning_is_visibly_bounded_and_deterministic(self):
        source = self.finer()
        source["reasoning"] = "HEAD" + '中文🙂\\\n"' * 10000 + "TAIL"
        first = compact_finer_rollout(source, max_bytes=2000)
        second = compact_finer_rollout(source, max_bytes=2000)
        self.assertEqual(first, second)
        self.assertLessEqual(serialized_size(first), 2000)
        self.assertEqual(first["label"], "Revenue")
        self.assertEqual(first["query"], source["query"])
        self.assertTrue(first["reasoning"].startswith("HEAD"))
        self.assertTrue(first["reasoning"].endswith("TAIL"))
        self.assertNotIn("\ufffd", first["reasoning"])
        self.assertIn("[OMITTED ", first["reasoning"])
        omission = first["_training_view"]["truncated_fields"][0]
        self.assertEqual(omission["original_utf8_bytes"], omission["kept_head_bytes"]
                         + omission["kept_tail_bytes"] + omission["omitted_utf8_bytes"])

    def test_finer_batch_has_a_measured_total_bound_and_retains_all_examples(self):
        source = [dict(self.finer(), id=str(index), reasoning="r" * 10000) for index in range(8)]
        view = compact_learning_rollouts(source, dataset="finer", max_bytes=16000)
        self.assertEqual(len(view), 8)
        self.assertEqual([row["id"] for row in view], list(map(str, range(8))))
        self.assertLessEqual(serialized_size(view), 16000)
        self.assertEqual(serialized_size(view), len(json.dumps(
            view, ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf-8")))
        self.assertTrue(all(row["label"] == "Revenue" for row in view))

    def test_appworld_batch_retains_every_step_and_explicit_losses(self):
        source = [{"id": str(index), "split": "train", "query": "Finish task", "score": 0.0,
                   "reference_solution": "api.correct()", "trajectory": [
                       {"code": "api.try_action()", "observation": "HEAD" + "x" * 10000 + "TAIL"}
                       for _ in range(3)]} for index in range(3)]
        view = compact_learning_rollouts(source, dataset="appworld", max_bytes=15000)
        self.assertEqual(len(view), 3)
        self.assertLessEqual(serialized_size(view), 15000)
        for rollout in view:
            self.assertEqual(len(rollout["trajectory"]), 3)
            for step in rollout["trajectory"]:
                self.assertIn("[OMITTED ", step["observation"])
                self.assertEqual(step["code"], "api.try_action()")

    def long_appworld(self):
        return {
            "id": "train-appworld", "task_id": "train-appworld", "split": "train",
            "query": "Finish task", "score": 0.0, "success": False, "steps": 40,
            "context_digest": "context-hash", "reference_solution": "api.correct()",
            "report": {"message": "unmet"}, "tracker": {"internal": "removed"},
            "trajectory": [
                {"steps": index + 1, "code": "api.try_action()",
                 "observation": "HEAD" + "观察🙂\n" * 1000 + "TAIL", "done": index == 39,
                 "messages": [{"role": "assistant", "content": "duplicate"}]}
                for index in range(40)
            ],
        }

    def test_forty_step_appworld_keeps_order_outcomes_and_truthful_unicode_excerpts(self):
        source = self.long_appworld()
        original = deepcopy(source)
        view = compact_local_rollout(source, "appworld", max_bytes=8192)
        self.assertLessEqual(serialized_size(view), 8192)
        self.assertEqual(len(view["trajectory"]), 40)
        self.assertEqual([step["steps"] for step in view["trajectory"]], list(range(1, 41)))
        for key in ("id", "task_id", "split", "score", "success", "steps", "context_digest"):
            self.assertEqual(view[key], source[key])
        for index, step in enumerate(view["trajectory"]):
            self.assertEqual(step["code"], source["trajectory"][index]["code"])
            self.assertEqual(step["done"], index == 39)
            self.assertNotIn("messages", step)
            observation = step["observation"]
            self.assertTrue(observation.startswith("HEAD"))
            self.assertTrue(observation.endswith("TAIL"))
            self.assertNotIn("\ufffd", observation)
            head, omitted, tail = re.fullmatch(
                r"(.*)\n\[OMITTED ([0-9]+) UTF-8 BYTES\]\n(.*)", observation,
                re.DOTALL,
            ).groups()
            self.assertEqual(len(source["trajectory"][index]["observation"].encode("utf-8")),
                             len(head.encode("utf-8")) + int(omitted) + len(tail.encode("utf-8")))
            self.assertIn([f"trajectory/{index}/observation", int(omitted)],
                          view["_training_view"]["omissions"])
        self.assertEqual(source, original)
        view["trajectory"][0]["code"] = "changed in returned view"
        self.assertEqual(source, original)

    def test_appworld_provenance_is_exact_and_deterministic(self):
        source = self.long_appworld()
        view = compact_local_rollout(source, "appworld", max_bytes=8192)
        self.assertEqual(view, compact_local_rollout(source, "appworld", max_bytes=8192))
        source_bytes = json.dumps(source, ensure_ascii=False, sort_keys=True,
                                  allow_nan=False).encode("utf-8")
        provenance = view["_training_view"]
        self.assertEqual(provenance["source_sha256"], hashlib.sha256(source_bytes).hexdigest())
        self.assertEqual(provenance["source_bytes"], len(source_bytes))
        self.assertEqual(provenance["retained_steps"], 40)
        self.assertEqual(provenance["removed_fields"], ["tracker"])
        self.assertEqual(provenance["removed_step_fields"], ["messages"])

    def test_appworld_impossible_budget_fails_without_dropping_steps(self):
        source = self.long_appworld()
        original = deepcopy(source)
        with self.assertRaises(ValueError):
            compact_local_rollout(source, "appworld", max_bytes=6000)
        self.assertEqual(source, original)

    def test_appworld_rejects_nontraining_and_malformed_trajectory(self):
        source = self.long_appworld()
        for split in (None, "val", "dev", "test", "test_normal", "test_challenge"):
            with self.subTest(split=split), self.assertRaises(PermissionError):
                compact_local_rollout(dict(source, split=split), "appworld")
        for trajectory in ({}, [None], [{"code": 42}], [{"observation": []}]):
            with self.subTest(trajectory=trajectory), self.assertRaises(TypeError):
                compact_local_rollout(dict(source, trajectory=trajectory), "appworld")
        with self.assertRaises(PermissionError):
            compact_learning_rollouts([source, dict(source, split="val")],
                                      dataset="appworld", max_bytes=32768)

    def test_feedback_boundaries_and_impossible_budgets_fail(self):
        for split in (None, "val", "dev", "test", "test_normal", "test_challenge"):
            with self.subTest(split=split), self.assertRaises(PermissionError):
                compact_finer_rollout(dict(self.finer(), split=split))
            with self.subTest(split=split), self.assertRaises(PermissionError):
                compact_learning_rollouts([dict(self.finer(), split=split)],
                                         dataset="finer", max_bytes=4000)
        with self.assertRaises(ValueError):
            compact_finer_rollout(self.finer(), max_bytes=100)
        with self.assertRaises(ValueError):
            compact_learning_rollouts([self.finer()] * 4, dataset="finer", max_bytes=100)
        with self.assertRaises(ValueError):
            compact_learning_rollouts([], dataset="finer", max_bytes=1)
        self.assertEqual(compact_learning_rollouts([], dataset="finer", max_bytes=2), [])


if __name__ == "__main__":
    unittest.main()
