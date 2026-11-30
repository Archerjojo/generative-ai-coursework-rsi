"""Offline official-score, one-shot, integrity, and split-isolation checks."""

from dataclasses import replace
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from rsi.finer import (
    FinerExample, PINNED_REVISION, evaluate, generate_rollout, load_examples,
    parse_model_output, parse_prediction, score_prediction, solver_messages,
)


def response(answer: str, reasoning: str = "offline analysis") -> str:
    return json.dumps({"reasoning": reasoning, "final_answer": answer})


class ScoringTests(unittest.TestCase):
    def test_comma_token_accuracy_pads_and_truncates(self):
        self.assertEqual(parse_prediction(" DebtA, DEBTB "), ["debta", "debtb"])
        self.assertEqual(score_prediction("DebtA", "debta,debtb"), 0.5)
        self.assertEqual(score_prediction("a,b,extra", "a,b"), 1.0)
        self.assertEqual(score_prediction("wrong,b", "a,b"), 0.5)

    def test_numeric_literals_currency_and_safe_expression_difference(self):
        self.assertEqual(score_prediction("$100", "100.0"), 1.0)
        self.assertEqual(score_prediction("1+1", "2"), 0.0)
        expression = "__import__('os').system('false')"
        with patch("os.system", side_effect=AssertionError("must not execute")):
            self.assertEqual(score_prediction(expression, expression), 1.0)

    def test_json_envelope_and_original_answer_text_are_preserved(self):
        raw = response("A,B")
        self.assertEqual(parse_model_output(raw)["final_answer"], "A,B")
        self.assertEqual(parse_model_output("```json\n" + raw + "\n```"),
                         parse_model_output(raw))
        self.assertEqual(parse_model_output("preamble " + raw + " trailing"),
                         parse_model_output(raw))
        self.assertIsNone(parse_model_output('{"reasoning": 1, "final_answer": "a"}'))
        self.assertIsNone(parse_model_output("a"))
        self.assertEqual(score_prediction("\\boxed{a}", "a"), 0.0)


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.example = FinerExample("0", "query only", "SECRET_LABEL", "train",
                                    "original complete label inventory")

    def test_original_single_user_prompt_has_no_gold(self):
        calls = []
        def context(query):
            calls.append(query)
            return "learned training context"
        messages = solver_messages(self.example, context)
        self.assertEqual(calls, ["query only"])
        self.assertEqual(len(messages), 1)
        self.assertEqual(messages[0]["role"], "user")
        self.assertIn("original complete label inventory", messages[0]["content"])
        self.assertIn("Instructional Context:\nlearned training context", messages[0]["content"])
        self.assertNotIn("SECRET_LABEL", messages[0]["content"])

    def test_one_call_and_format_failure_counts_in_denominator(self):
        complete = Mock(return_value="not valid JSON")
        result = evaluate([self.example], "", complete, "offline", split="train")
        self.assertEqual(complete.call_count, 1)
        self.assertEqual(result["score"], 0.0)
        self.assertEqual(result["format_errors"], 1)
        self.assertEqual(result["rollouts"][0]["raw"], "not valid JSON")
        self.assertEqual(result["rollouts"][0]["label"], "SECRET_LABEL")

    def test_validation_only_aggregate_and_mean_of_example_scores(self):
        examples = [FinerExample("0", "q0", "a,b", "val"),
                    FinerExample("1", "q1", "c", "val")]
        complete = Mock(side_effect=[response("a"), response("wrong")])
        result = evaluate(examples, "", complete, "offline", split="val")
        self.assertEqual(result["score"], 0.25)
        self.assertEqual(result["count"], 2)
        self.assertNotIn("rollouts", result)
        self.assertEqual(set(result), {"split", "count", "correct", "score_sum",
                                       "format_errors", "score"})

    def test_optional_per_example_scores_exclude_queries_labels_and_raw_replies(self):
        for split in ("val", "test"):
            with self.subTest(split=split):
                examples = [FinerExample("example-0", "PRIVATE_QUERY_ZERO", "PRIVATE_LABEL", split),
                            FinerExample("example-1", "PRIVATE_QUERY_ONE", "OTHER_PRIVATE_LABEL", split)]
                complete = Mock(side_effect=[response("PRIVATE_LABEL", "PRIVATE_REASONING"),
                                            "PRIVATE_RAW_MALFORMED_REPLY"])
                result = evaluate(examples, "", complete, "offline", split=split,
                                  allow_test=split == "test", record_scores=True)
                self.assertEqual(result["per_example_scores"],
                                 [{"id": "example-0", "score": 1.0, "format_error": False},
                                  {"id": "example-1", "score": 0.0, "format_error": True}])
                self.assertNotIn("rollouts", result)
                public = json.dumps(result)
                for private in ("PRIVATE_QUERY_ZERO", "PRIVATE_QUERY_ONE", "PRIVATE_LABEL",
                                "OTHER_PRIVATE_LABEL", "PRIVATE_REASONING", "PRIVATE_RAW_MALFORMED_REPLY"):
                    self.assertNotIn(private, public)

    def test_split_mismatch_and_test_gate_precede_model_calls(self):
        complete = Mock()
        with self.assertRaises(ValueError):
            evaluate([replace(self.example, split="val")], "", complete,
                     "offline", split="train")
        with self.assertRaises(PermissionError):
            generate_rollout(replace(self.example, split="val"), "", complete, "offline")
        test_example = replace(self.example, split="test")
        with self.assertRaises(PermissionError):
            evaluate([test_example], "", complete, "offline", split="test")
        complete.assert_not_called()
        complete.return_value = response("SECRET_LABEL")
        result = evaluate([test_example], "", complete, "offline",
                          split="test", allow_test=True)
        self.assertEqual(result["score"], 1.0)
        self.assertNotIn("rollouts", result)


class LoadingTests(unittest.TestCase):
    def make_fixture(self, root: Path):
        files = {}
        for split in ("train", "val", "test"):
            data = (json.dumps({"question": f"{split} question", "target": "debt"})
                    + "\n").encode()
            (root / f"{split}.jsonl").write_bytes(data)
            files[f"{split}.jsonl"] = {"sha256": hashlib.sha256(data).hexdigest(),
                                        "count": 1}
        source = b'FINER_CONTEXT = "full upstream inventory"\nraise RuntimeError("do not execute")\n'
        (root / "upstream_finer_context.py").write_bytes(source)
        files["upstream_finer_context.py"] = {"sha256": hashlib.sha256(source).hexdigest()}
        manifest = {"revision": PINNED_REVISION, "files": files,
                    "train_excluded_ids_for_validation_overlap": [],
                    "effective_train_count": 1}
        (root / "manifest.json").write_text(json.dumps(manifest))

    def test_load_mapping_context_ast_and_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_fixture(root)
            example = load_examples(root, "train")[0]
            self.assertEqual(example.id, "0")
            self.assertEqual(example.query, "train question")
            self.assertEqual(example.label, "debt")
            self.assertEqual(example.context, "full upstream inventory")
            self.assertEqual(load_examples(root, "train", limit=0), [])
            with self.assertRaises(ValueError):
                load_examples(root, "train", limit=-1)

    def test_test_load_gate_and_hash_verification(self):
        with self.assertRaises(PermissionError):
            load_examples("/does/not/exist", "test")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_fixture(root)
            self.assertEqual(load_examples(root, "test", allow_test=True)[0].split, "test")
            (root / "train.jsonl").write_text('{"question":"changed","target":"debt"}\n')
            with self.assertRaisesRegex(ValueError, "integrity mismatch"):
                load_examples(root, "train")

    def test_overlap_exclusion_happens_before_limit_and_retains_source_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_fixture(root)
            source = "\n".join(json.dumps({"question": f"q{i}", "target": "debt"})
                               for i in range(4)).encode()
            (root / "train.jsonl").write_bytes(source)
            manifest = json.loads((root / "manifest.json").read_text())
            manifest["files"]["train.jsonl"] = {
                "sha256": hashlib.sha256(source).hexdigest(), "count": 4}
            manifest["train_excluded_ids_for_validation_overlap"] = ["0", "2"]
            manifest["effective_train_count"] = 2
            (root / "manifest.json").write_text(json.dumps(manifest))
            self.assertEqual([e.id for e in load_examples(root, "train")], ["1", "3"])
            self.assertEqual([e.id for e in load_examples(root, "train", limit=1)], ["1"])
            self.assertEqual((root / "train.jsonl").read_bytes(), source)
            self.assertEqual(len(load_examples(root, "val")), 1)
            del manifest["train_excluded_ids_for_validation_overlap"]
            (root / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "exclusion list"):
                load_examples(root, "train")


class PreparationTests(unittest.TestCase):
    def test_duplicates_reported_and_all_validation_overlap_rows_excluded(self):
        path = Path(__file__).resolve().parents[1] / "scripts" / "prepare_finer.py"
        spec = importlib.util.spec_from_file_location("prepare_finer_for_test", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        assets = {}
        for split, count in module.EXPECTED_COUNTS.items():
            rows = [{"question": f"{split} q{i}", "target": "debt"} for i in range(count)]
            if split == "train":
                rows[1]["question"] = "train q0"
                rows[2]["question"] = "  train   q0  "
            if split == "val":
                rows[0]["question"] = "train q0"
            assets[f"env/finer/data/{split}.jsonl"] = (
                "\n".join(json.dumps(row) for row in rows) + "\n").encode()
        assets["env/finer/finer_context.py"] = b'FINER_CONTEXT = "original"\n'
        assets["env/finer/finer_environment.py"] = b'# original source snapshot\n'
        original_train = assets["env/finer/data/train.jsonl"]
        report = module.inspect_datasets(assets)
        self.assertEqual(report["files"]["train.jsonl"]["count"], 200)
        self.assertEqual(report["duplicate_rows"], {"train": 2, "val": 0, "test": 0})
        self.assertEqual(report["overlap_count"], {"train_val": 1, "train_test": 0,
                                                   "val_test": 0})
        self.assertEqual(report["train_excluded_ids_for_validation_overlap"], ["0", "1", "2"])
        self.assertEqual(report["effective_train_count"], 197)
        self.assertEqual(assets["env/finer/data/train.jsonl"], original_train)


if __name__ == "__main__":
    unittest.main()
