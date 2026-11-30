"""Check loss visibility, train-only boundaries, and the actual UTF-8 byte cap."""
from copy import deepcopy
import json
import unittest

from rsi.training_view import compact_training_rollout, serialized_size


class TrainingViewTests(unittest.TestCase):
    def small_rollout(self):
        return {
            "id": "training_1", "task_id": "training_1", "query": "Complete the task.",
            "score": 0.0, "success": False, "steps": 1,
            "reference_solution": "api.correct_action()", "report": "Missing expected update.",
            "tracker": {"private_grader_details": "must stay in evaluator"},
            "trajectory": [{"code": "api.action()", "assistant_text": "reasoning plus duplicate code",
                            "observation": "Action failed.", "done": True, "steps": 1}],
        }

    def test_preserves_feedback_drops_evaluator_data_and_does_not_alias_input(self):
        source = self.small_rollout()
        source["report"] = {"failures": ["expected update missing"], "tracker": {"private": 1}}
        original = deepcopy(source)
        view = compact_training_rollout(source)
        for key in ["id", "task_id", "query", "score", "success", "steps", "reference_solution"]:
            self.assertEqual(view[key], source[key])
        self.assertEqual(view["report"], {"failures": ["expected update missing"]})
        self.assertNotIn("tracker", view)
        self.assertNotIn("assistant_text", view["trajectory"][0])
        self.assertEqual(view["_training_view"]["removed_tracker_fields"], 2)
        self.assertIn("assistant_text", view["_training_view"]["removed_step_fields"])
        self.assertEqual(view["_training_view"]["truncated_fields"], [])
        view["report"]["failures"].append("changed view")
        view["trajectory"][0]["code"] = "changed code"
        self.assertEqual(source, original)

    def test_forty_large_steps_keep_codes_and_observation_heads_tails(self):
        source = self.small_rollout()
        source["trajectory"] = [
            {"steps": i + 1, "done": i == 39, "code": f"api.action({i})",
             "assistant_text": "duplicate reasoning " * 4000,
             "observation": f"HEAD-{i}:" + '中文🙂\\\n"' * 5000 + f":TAIL-{i}"}
            for i in range(40)
        ]
        view = compact_training_rollout(source)
        self.assertLessEqual(serialized_size(view), 64 * 1024)
        self.assertEqual(len(view["trajectory"]), 40)
        for i, step in enumerate(view["trajectory"]):
            self.assertEqual(step["code"], f"api.action({i})")
            self.assertTrue(step["observation"].startswith(f"HEAD-{i}:"))
            self.assertTrue(step["observation"].endswith(f":TAIL-{i}"))
            self.assertIn("[OMITTED ", step["observation"])
            self.assertEqual(step["done"], i == 39)
            step["observation"].encode("utf-8", errors="strict")
        self.assertEqual(view["query"], source["query"])
        self.assertEqual(view["report"], source["report"])
        self.assertEqual(view["reference_solution"], source["reference_solution"])
        omissions = view["_training_view"]["truncated_fields"]
        self.assertEqual(len(omissions), 40)
        for omission in omissions:
            self.assertEqual(omission["original_utf8_bytes"], omission["kept_head_bytes"]
                             + omission["kept_tail_bytes"] + omission["omitted_utf8_bytes"])
        # This is the learners' actual JSON form, including escaped controls.
        self.assertEqual(serialized_size(view), len(json.dumps(
            view, ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf-8")))

    def test_long_code_and_reference_have_visible_head_tail_excerpts(self):
        source = self.small_rollout()
        source["reference_solution"] = "REFERENCE_HEAD" + "参考🙂" * 10000 + "REFERENCE_TAIL"
        source["trajectory"][0]["code"] = "CODE_HEAD" + "call();\n" * 10000 + "CODE_TAIL"
        view = compact_training_rollout(source, max_bytes=8192)
        self.assertLessEqual(serialized_size(view), 8192)
        for value, head, tail in [(view["reference_solution"], "REFERENCE_HEAD", "REFERENCE_TAIL"),
                                  (view["trajectory"][0]["code"], "CODE_HEAD", "CODE_TAIL")]:
            self.assertTrue(value.startswith(head))
            self.assertTrue(value.endswith(tail))
            self.assertIn("[OMITTED ", value)

    def test_large_structured_report_is_marked_as_json_text_excerpt(self):
        source = self.small_rollout()
        source["report"] = {"first_failure": "FAILURE_HEAD", "large": "x" * 50000,
                            "last_failure": "FAILURE_TAIL"}
        view = compact_training_rollout(source)
        self.assertIsInstance(view["report"], str)
        self.assertIn("FAILURE_HEAD", view["report"])
        self.assertIn("FAILURE_TAIL", view["report"])
        omission = next(row for row in view["_training_view"]["truncated_fields"] if row["path"] == "report")
        self.assertEqual(omission["representation"], "json_text_head_tail")

    def test_deterministic_at_small_cap_and_escaped_unicode(self):
        source = self.small_rollout()
        source["trajectory"][0]["observation"] = '头🙂"\\\n' * 40000 + "末尾🙂"
        first = compact_training_rollout(source, max_bytes=4096)
        second = compact_training_rollout(source, max_bytes=4096)
        self.assertEqual(first, second)
        self.assertLessEqual(serialized_size(first), 4096)
        self.assertNotIn("\ufffd", first["trajectory"][0]["observation"])
        self.assertTrue(first["trajectory"][0]["observation"].endswith("末尾🙂"))

    def test_impossible_cap_raises_instead_of_dropping_steps(self):
        source = self.small_rollout()
        source["trajectory"] *= 40
        with self.assertRaisesRegex(ValueError, "all steps"):
            compact_training_rollout(source, max_bytes=300)
        self.assertEqual(len(source["trajectory"]), 40)

    def test_rejects_heldout_feedback_and_invalid_shapes(self):
        for split in ["val", "dev", "test", "test_normal", "test_challenge"]:
            with self.subTest(split=split), self.assertRaises(PermissionError):
                compact_training_rollout({**self.small_rollout(), "split": split})
        for cap in [0, -1, True, 1.5]:
            with self.subTest(cap=cap), self.assertRaises(ValueError):
                compact_training_rollout(self.small_rollout(), max_bytes=cap)
        with self.assertRaises(TypeError):
            compact_training_rollout({"trajectory": "not a trajectory"})
        with self.assertRaises(TypeError):
            compact_training_rollout({"trajectory": [{"code": {"not": "code"}}]})
        with self.assertRaises(ValueError):
            compact_training_rollout({"score": float("nan")})


if __name__ == "__main__":
    unittest.main()
