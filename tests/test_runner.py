"""Exercise the real FiNER adapter and both learning loops with synthetic replies.

These checks are workflow verification. Their scores are not benchmark results.
"""
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

from rsi.client import BudgetExceeded, ClientConfig, Ledger
from rsi.io import atomic_json
from rsi.protocol import freeze_run
from rsi.runner import Experiment, evaluate_saved, run_experiment


class FakeClient:
    def __init__(self, root):
        self.config = ClientConfig(base_url="https://example.invalid/v1", model="fake-model",
            credential_file="unused", input_price_per_million=1, output_price_per_million=1,
            budget=10, max_requests=100)
        self.ledger = Ledger(root / "fake-ledger.sqlite3", 10, 100)
        self.fail = False

    def complete(self, model, messages, **kwargs):
        if self.fail: raise BudgetExceeded("synthetic budget stop")
        system = messages[0]["content"]
        if "MCE meta-agent" in system:
            return json.dumps({"skill": "Read training feedback, learn reusable rules, then validate."})
        if "MCE base-agent" in system:
            return json.dumps({"files": {"rules.md": "Check debt-rate language carefully."}})
        if "Reflector" in system or "reflector" in system:
            return json.dumps({"analysis": "Use feedback", "lessons": ["Compare nearby debt terms"], "bullet_feedback": []})
        if "Curator" in system or "curator" in system:
            return json.dumps({"operations": [{"op": "add", "section": "rules", "content": "Compare nearby debt terms."}]})
        return json.dumps({"reasoning": "Synthetic fixed answer", "final_answer": "DebtInstrumentInterestRateStatedPercentage"})


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.client = FakeClient(self.root)
        self.protocol = {"stage": "pilot", "dataset": "finer", "seed": 42,
            "train_limit": 2, "val_limit": 2, "ace_epochs": 1, "mce_iterations": 1,
            "patience": 2, "context_bytes": 24000, "with_training_ground_truth": True,
            "max_learning_calls": 20, "method": "baseline"}

    def tearDown(self): self.temp.cleanup()

    def test_finer_all_three_methods_run_and_resume_without_api(self):
        from rsi.runner import ROOT
        if not (ROOT / "data/finer/manifest.json").exists():
            self.skipTest("Prepare the pinned public FiNER data first")
        for method in ("baseline", "ace", "mce"):
            with self.subTest(method=method):
                protocol = {**self.protocol, "method": method}
                workspace = self.root / method
                with patch("rsi.runner.make_client", return_value=self.client):
                    result = run_experiment(protocol, self.root / "unused.json", workspace)
                    self.assertEqual(result["status"], "complete")
                    self.assertFalse(result["final_test_completed"])
                    self.assertEqual(run_experiment(protocol, self.root / "unused.json", workspace, resume=True), result)
                with self.assertRaises(ValueError): freeze_run(workspace)

    def test_unknown_prices_block_before_model_or_dataset_access(self):
        provider = self.root / "pending.json"
        atomic_json(provider, {"input_price_per_million": None, "output_price_per_million": None})
        with self.assertRaisesRegex(ValueError, "prices are unknown"):
            run_experiment(self.protocol, provider, self.root / "blocked")
        self.assertFalse((self.root / "blocked").exists())

    def test_initial_budget_stop_never_writes_completed_result(self):
        from rsi.runner import ROOT
        if not (ROOT / "data/finer/manifest.json").exists(): self.skipTest("Prepare FiNER data first")
        self.client.fail = True
        workspace = self.root / "stopped"
        with patch("rsi.runner.make_client", return_value=self.client):
            with self.assertRaises(BudgetExceeded):
                run_experiment(self.protocol, self.root / "unused", workspace)
        self.assertFalse((workspace / "result.json").exists())
        self.assertTrue((workspace / "interrupted.json").exists())

    def test_seeded_sampling_is_deterministic_disjoint_and_does_not_change_data(self):
        import hashlib
        import random
        from rsi.finer import load_examples
        from rsi.runner import ROOT
        data = ROOT / "data" / "finer"
        if not (data / "manifest.json").exists():
            self.skipTest("Prepare the pinned public FiNER data first")
        files = [data / name for name in ("manifest.json", "train.jsonl", "val.jsonl", "test.jsonl")]
        before = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
        protocol = {**self.protocol, "sample_order": "seeded_shuffle", "train_limit": 12, "val_limit": 10}
        first = Experiment(protocol, self.client, self.root / "sample-first")
        second = Experiment(protocol, self.client, self.root / "sample-second")
        self.assertEqual(first.train, second.train)
        self.assertEqual(first.val, second.val)
        expected_train = load_examples(data, "train")
        expected_val = load_examples(data, "val")
        random.Random(protocol["seed"]).shuffle(expected_train)
        random.Random(protocol["seed"] + 1).shuffle(expected_val)
        self.assertEqual(first.train, expected_train[:12])
        self.assertEqual(first.val, expected_val[:10])
        self.assertFalse({item.query for item in first.train} & {item.query for item in first.val})
        default_source = Experiment(self.protocol, self.client, self.root / "sample-source")
        self.assertEqual(default_source.train, load_examples(data, "train", 2))
        self.assertEqual(default_source.val, load_examples(data, "val", 2))
        after = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
        self.assertEqual(before, after)


class ParallelFinerEvaluationTests(unittest.TestCase):
    """Use synthetic data/replies to check parallelism without model calls."""

    def experiment(self, split="val", workers=4):
        from rsi.finer import FinerExample
        experiment = object.__new__(Experiment)
        experiment.protocol = {"eval_workers": workers}
        experiment.dataset = "finer"
        experiment.model = "synthetic-model"
        items = [FinerExample("one", "item-one", "A,B", split),
                 FinerExample("two", "item-two", "C", split),
                 FinerExample("three", "item-three", "D", split)]
        experiment.train = items if split == "train" else []
        experiment.val = items if split == "val" else []
        return experiment

    @staticmethod
    def reply(messages):
        prompt = messages[0]["content"]
        if "Question: item-one" in prompt:
            return json.dumps({"reasoning": "synthetic", "final_answer": "A,X"})
        if "Question: item-two" in prompt:
            return "malformed synthetic response"
        return json.dumps({"reasoning": "synthetic", "final_answer": "D"})

    def test_parallel_validation_matches_serial_and_omits_traces(self):
        serial = self.experiment(workers=1)
        serial.completion = lambda *, model, messages: self.reply(messages)
        expected = serial.evaluate(lambda query: "rule", "val")
        parallel = self.experiment(workers=4)
        barrier = threading.Barrier(3)
        worker_ids = set()
        lock = threading.Lock()
        def complete(*, model, messages):
            with lock:
                worker_ids.add(threading.get_ident())
            barrier.wait(timeout=5)
            return self.reply(messages)
        parallel.completion = complete
        actual = parallel.evaluate(lambda query: "rule", "val")
        self.assertEqual(actual, expected)
        self.assertEqual(len(worker_ids), 3)
        self.assertEqual(actual["count"], 3)
        self.assertEqual(actual["correct"], 1)
        self.assertEqual(actual["format_errors"], 1)
        self.assertEqual(actual["score_sum"], 1.5)
        self.assertEqual(actual["score"], 0.5)
        self.assertNotIn("rollouts", actual)

    def test_parallel_training_preserves_input_order_and_labelled_rollouts(self):
        experiment = self.experiment(split="train")
        experiment.completion = lambda *, model, messages: self.reply(messages)
        result = experiment.evaluate(lambda query: "rule", "train")
        self.assertEqual([row["id"] for row in result["rollouts"]],
                         ["one", "two", "three"])
        self.assertEqual([row["label"] for row in result["rollouts"]], ["A,B", "C", "D"])
        self.assertEqual([row["score"] for row in result["rollouts"]], [0.5, 0, 1.0])
        self.assertTrue(all(row["split"] == "train" for row in result["rollouts"]))

    def test_parallel_worker_bounds_and_empty_split(self):
        for workers in (0, 5):
            with self.subTest(workers=workers):
                experiment = self.experiment(workers=workers)
                with self.assertRaisesRegex(ValueError, "At most four"):
                    experiment.evaluate(lambda query: "", "val")
        experiment = self.experiment()
        experiment.val = []
        result = experiment.evaluate(lambda query: "", "val")
        self.assertEqual(result["count"], 0)
        self.assertEqual(result["score"], 0)
        self.assertNotIn("rollouts", result)

    def test_parallel_failure_propagates_without_partial_score(self):
        experiment = self.experiment()
        def complete(*, model, messages):
            if "Question: item-two" in messages[0]["content"]:
                raise BudgetExceeded("synthetic request limit")
            return self.reply(messages)
        experiment.completion = complete
        with self.assertRaisesRegex(BudgetExceeded, "synthetic request limit"):
            experiment.evaluate(lambda query: "", "val")


class EvaluationArtifactTests(unittest.TestCase):
    def test_appworld_test_evaluates_only_predeclared_complete_scenarios(self):
        from rsi.appworld_env import select_scenarios
        task_ids = [f"scenario-{scenario}_{variant}" for scenario in range(5) for variant in range(3)]
        expected = select_scenarios(task_ids, 2, 721)
        for split in ("test_normal", "test_challenge"):
            with self.subTest(split=split), tempfile.TemporaryDirectory() as directory:
                experiment = object.__new__(Experiment)
                experiment.workspace = Path(directory)
                experiment.dataset = "appworld"
                experiment.protocol = {"test_scenarios_per_split": 2, "test_seed": 721}
                experiment.train, experiment.val = [], []
                atomic_json(experiment.workspace / "experiment.json", {"test_ids": {split: expected}})
                def rollout(example, render, requested_split):
                    self.assertEqual(requested_split, split)
                    return {"tracker": {"synthetic": example["id"]}, "success": True,
                            "steps": 3, "context_digest": "synthetic-context-digest"}
                experiment._appworld_rollout = Mock(side_effect=rollout)
                with patch("rsi.runner.verify_test_gate") as gate, \
                        patch("rsi.appworld_env.list_task_ids", return_value=task_ids) as task_list, \
                        patch("rsi.appworld_env.aggregate_scores", return_value={"task_goal_completion": 100}) as aggregate:
                    summary = experiment.evaluate(lambda query: "", split, allow_test=True)
                gate.assert_called_once_with(experiment.workspace)
                self.assertEqual(task_list.call_args.args[1], split)
                visited = [call.args[0]["id"] for call in experiment._appworld_rollout.call_args_list]
                self.assertEqual(visited, expected)
                self.assertEqual(list(aggregate.call_args.args[0]), expected)
                self.assertEqual(summary["count"], 6)
                self.assertEqual(summary["evaluation_scope"], "predeclared_scenario_subset")
                self.assertEqual([item["id"] for item in summary["per_example_scores"]], expected)
                self.assertEqual(len({task_id.rsplit("_", 1)[0] for task_id in visited}), 2)
                self.assertLess(len(visited), len(task_ids))
                self.assertNotIn("rollouts", summary)

    def test_appworld_test_manifest_mismatch_stops_before_any_episode(self):
        with tempfile.TemporaryDirectory() as directory:
            experiment = object.__new__(Experiment)
            experiment.workspace = Path(directory)
            experiment.dataset = "appworld"
            experiment.protocol = {"test_scenarios_per_split": 1, "test_seed": 721}
            experiment.train, experiment.val = [], []
            atomic_json(experiment.workspace / "experiment.json", {"test_ids": {"test_normal": ["different_1"]}})
            experiment._appworld_rollout = Mock()
            with patch("rsi.runner.verify_test_gate"), \
                    patch("rsi.appworld_env.list_task_ids", return_value=["scenario_1", "scenario_2"]):
                with self.assertRaisesRegex(ValueError, "differ from the predeclared manifest"):
                    experiment.evaluate(lambda query: "", "test_normal", allow_test=True)
            experiment._appworld_rollout.assert_not_called()

    def test_metrics_file_excludes_training_rollouts(self):
        from rsi.finer import FinerExample
        with tempfile.TemporaryDirectory() as directory:
            experiment = object.__new__(Experiment)
            experiment.workspace = Path(directory)
            experiment.dataset = "finer"
            experiment.train = [FinerExample("0", "PRIVATE_QUERY", "PRIVATE_LABEL")]
            summary = {"split": "train", "count": 1, "score": 0.5,
                       "per_example_scores": [{"id": "0", "score": 0.5, "format_error": False}],
                       "rollouts": [{"query": "PRIVATE_QUERY", "label": "PRIVATE_LABEL", "raw": "PRIVATE_RAW"}]}
            returned = experiment._save_metrics(lambda query: "context", "train", summary)
            self.assertIs(returned, summary)
            self.assertIn("rollouts", returned)
            files = list((experiment.workspace / "metrics" / "train").glob("*.json"))
            self.assertEqual(len(files), 1)
            serialized = files[0].read_text()
            saved = json.loads(serialized)
            self.assertNotIn("rollouts", saved)
            self.assertEqual(saved["per_example_scores"], summary["per_example_scores"])
            for private in ("PRIVATE_QUERY", "PRIVATE_LABEL", "PRIVATE_RAW"):
                self.assertNotIn(private, serialized)


if __name__ == "__main__": unittest.main()
