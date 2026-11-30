"""Local pilot gates and learning integration without model or network access."""
from dataclasses import asdict, replace
from copy import deepcopy
from pathlib import Path
import json
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from rsi.io import atomic_json, read_json
from rsi.local_client import LocalClientConfig
from rsi.local_runner import LocalExperiment, make_local_client, run_local_experiment
from rsi.protocol import freeze_run
from rsi.training_view import serialized_size


class FakeLocalClient:
    def __init__(self, root):
        self.config = LocalClientConfig(
            base_url="http://127.0.0.1:8765/v1", model="test-local",
            model_path=str(root), model_revision="test-revision",
            ledger_file=str(root / "local.sqlite3"),
        )
        self.ledger = Mock()
        self.ledger.summary.return_value = {"backend": "local_openai", "accounted_cost": 0}

    def complete(self, model, messages, **kwargs):
        system = messages[0]["content"]
        if "MCE meta-agent" in system:
            return json.dumps({"skill": "Use training evidence, then compare aggregate validation scores."})
        if "MCE base-agent" in system:
            return json.dumps({"files": {"rules.md": "Distinguish stated interest rates from related debt terms."}})
        if "Reflector" in system or "reflector" in system:
            return json.dumps({"analysis": "Use supervised training evidence.",
                "lessons": ["Compare related debt terms"], "bullet_feedback": []})
        if "Curator" in system or "curator" in system:
            return json.dumps({"operations": [{"op": "add", "section": "rules",
                "content": "Compare related debt terms before choosing a label."}]})
        return json.dumps({"reasoning": "Synthetic workflow answer.",
            "final_answer": "DebtInstrumentInterestRateStatedPercentage"})


class LocalRunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.client = FakeLocalClient(self.root)
        self.protocol = {"backend": "local_qwen3", "stage": "pilot", "dataset": "finer",
            "seed": 42, "train_limit": 2, "val_limit": 2, "ace_epochs": 1,
            "mce_iterations": 1, "patience": 2, "context_bytes": 12000,
            "with_training_ground_truth": True, "max_learning_calls": 20,
            "method": "baseline", "local_training_view_bytes": 8192,
            "training_feedback_total_bytes": 32768}

    def tearDown(self):
        self.temp.cleanup()

    def test_frozen_contract_reaches_every_engineering_role_without_mutating_messages(self):
        from rsi.ace import _CURATOR, _REFLECTOR, _REWRITE
        from rsi.mce import _BASE_PROMPT, _META_PROMPT

        experiment = LocalExperiment.__new__(LocalExperiment)
        experiment.protocol = {"role_contract": "frozen-context-v1"}
        experiment.dataset = "finer"
        public_context = "Public tags: DebtInstrumentCarryingAmount,DebtInstrumentFaceAmount"
        experiment.train = [SimpleNamespace(context=public_context)]
        # Only the public task context is available here: no query, label,
        # validation examples or final-test examples can be consulted.
        for prompt in (_REFLECTOR, _CURATOR, _REWRITE, _META_PROMPT, _BASE_PROMPT):
            with self.subTest(role=prompt.splitlines()[0]):
                messages = [{"role": "system", "content": prompt, "name": "engineer"},
                            {"role": "user", "content": "Permitted training feedback"}]
                original = deepcopy(messages)
                with patch("rsi.runner.Experiment.completion", return_value="answer") as inherited:
                    self.assertEqual(experiment.completion(model="local", messages=messages), "answer")
                sent = inherited.call_args.kwargs
                self.assertEqual(sent["model"], "local")
                self.assertEqual(messages, original)
                self.assertEqual(sent["messages"][0]["name"], "engineer")
                self.assertEqual(sent["messages"][1:], original[1:])
                system = sent["messages"][0]["content"]
                self.assertTrue(system.startswith(prompt))
                self.assertIn("weights are FROZEN", system)
                self.assertIn("label is the authoritative expected answer", system)
                self.assertIn("Never use validation answers", system)
                self.assertIn("MCE SKILL instead instructs", system)
                self.assertIn("do not copy the engineering skill", system)
                self.assertIn(public_context, system)
                self.assertNotIn("AppWorld ReAct", system)

    def test_appworld_contract_uses_public_api_capabilities_without_dataset_access(self):
        experiment = LocalExperiment.__new__(LocalExperiment)
        experiment.protocol = {"role_contract": "frozen-context-v1"}
        experiment.dataset = "appworld"
        # No train, val or test attribute is installed. AppWorld's capability
        # specification must not load a task or reference solution.
        messages = [{"role": "system", "content": "You are the MCE base-agent."}]
        with patch("rsi.runner.Experiment.completion", return_value="answer") as inherited:
            experiment.completion(model="local", messages=messages)
        system = inherited.call_args.kwargs["messages"][0]["content"]
        self.assertIn("AppWorld ReAct", system)
        self.assertIn("show_app_descriptions()", system)
        self.assertIn("show_api_doc(app_name=...,api_name=...)", system)
        self.assertIn("Do not invent API parameters", system)
        self.assertNotIn("US GAAP", system)

    def test_frozen_contract_does_not_change_common_solver_prompts_or_disabled_protocols(self):
        experiment = LocalExperiment.__new__(LocalExperiment)
        experiment.dataset = "finer"
        # Without a train attribute, accidental public-context reads also fail.
        cases = [
            ({"role_contract": "frozen-context-v1"},
             [{"role": "system", "content": "You are an XBRL task solver."},
              {"role": "user", "content": "The user mentions the ACE Reflector."}]),
            ({"role_contract": "frozen-context-v1"},
             [{"role": "user", "content": "You are the MCE meta-agent."}]),
            ({"role_contract": "frozen-context-v1"}, []),
            ({}, [{"role": "system", "content": "You are the ACE Reflector."}]),
            ({"role_contract": "another-version"},
             [{"role": "system", "content": "You are the MCE base-agent."}]),
        ]
        for protocol, messages in cases:
            with self.subTest(protocol=protocol, messages=messages):
                experiment.protocol = protocol
                original = deepcopy(messages)
                with patch("rsi.runner.Experiment.completion", return_value="answer") as inherited:
                    experiment.completion(model="local", messages=messages)
                self.assertEqual(inherited.call_args.kwargs["messages"], original)
                self.assertEqual(messages, original)

    def test_only_local_pilot_protocols_are_accepted(self):
        for changes in ({"backend": "relay"}, {"stage": "formal"}, {"stage": "test"}):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, "isolated local pilots"):
                LocalExperiment({**self.protocol, **changes}, self.client, self.root / "blocked")

    def test_pilot_final_test_gate_rejects_before_any_evaluator_call(self):
        experiment = LocalExperiment.__new__(LocalExperiment)
        for split, allow_test in (("test", False), ("test_normal", True),
                                  ("test_challenge", False), ("val", True)):
            with self.subTest(split=split, allow_test=allow_test):
                with patch("rsi.runner.Experiment.evaluate") as evaluator:
                    with self.assertRaises(PermissionError):
                        experiment.evaluate(lambda _: "", split, allow_test=allow_test)
                    evaluator.assert_not_called()

    def test_health_identity_is_verified_before_client_or_ledger_creation(self):
        provider = self.root / "provider.json"
        atomic_json(provider, asdict(self.client.config))
        healthy = {"status": "ready", "model": self.client.config.model,
            "model_revision": self.client.config.model_revision,
            "model_path": str(self.root.resolve()), "dtype": "bfloat16",
            "enable_thinking": False, "do_sample": False, "seed": 42,
            "context_limit_tokens": self.client.config.context_limit_tokens,
            "max_output_tokens": self.client.config.max_output_tokens,
            "max_requests": self.client.config.max_requests}
        for key, value in (("model", "wrong"), ("model_revision", "wrong"),
                           ("enable_thinking", True), ("context_limit_tokens", 99999),
                           ("status", "loading"), ("max_requests", 1)):
            with self.subTest(key=key), patch("requests.Session") as session, \
                    patch("rsi.local_runner.LocalChatClient") as client, \
                    patch("rsi.local_runner.LocalUsageLedger") as ledger:
                session.return_value.get.return_value.json.return_value = {**healthy, key: value}
                with self.assertRaisesRegex(ValueError, "identity/settings"):
                    make_local_client(provider, self.protocol)
                client.assert_not_called()
                ledger.assert_not_called()
        with patch("requests.Session") as session, \
                patch("rsi.local_runner.LocalChatClient") as client, \
                patch("rsi.local_runner.LocalUsageLedger"):
            session.return_value.get.return_value.json.return_value = healthy
            make_local_client(provider, self.protocol)
            self.assertFalse(session.return_value.trust_env)
            session.return_value.get.assert_called_once_with(
                "http://127.0.0.1:8765/health", timeout=5, allow_redirects=False)
            cfg = client.call_args.args[0]
            self.assertEqual(cfg.cache_namespace, "local-default:finer:seed-42")

    def test_suppressed_protocol_requires_verified_server_health_before_ledger(self):
        cfg = replace(self.client.config, generation_protocol="suppress_think_tokens_v1")
        provider = self.root / "suppressed-provider.json"
        atomic_json(provider, asdict(cfg))
        healthy = {"status": "ready", "model": cfg.model,
            "model_revision": cfg.model_revision, "model_path": str(self.root.resolve()),
            "dtype": "bfloat16", "enable_thinking": False, "do_sample": False,
            "seed": 42, "context_limit_tokens": cfg.context_limit_tokens,
            "max_output_tokens": cfg.max_output_tokens, "max_requests": cfg.max_requests,
            "generation_protocol": "suppress_think_tokens_v1",
            "suppressed_token_ids": [151667, 151668]}
        for update in ({"generation_protocol": "native_nonthinking_v1"},
                       {"suppressed_token_ids": []}, {"suppressed_token_ids": [0, 1]}):
            with self.subTest(update=update), patch("requests.Session") as session, \
                    patch("rsi.local_runner.LocalUsageLedger") as ledger:
                session.return_value.get.return_value.json.return_value = {**healthy, **update}
                with self.assertRaisesRegex(ValueError, "identity/settings"):
                    make_local_client(provider, self.protocol)
                ledger.assert_not_called()
        with patch("requests.Session") as session, \
                patch("rsi.local_runner.LocalChatClient") as client, \
                patch("rsi.local_runner.LocalUsageLedger"):
            session.return_value.get.return_value.json.return_value = healthy
            make_local_client(provider, self.protocol)
            self.assertEqual(client.call_args.args[0].generation_protocol, "suppress_think_tokens_v1")

    def test_appworld_train_uses_raw_episodes_and_preserves_separate_provenance(self):
        experiment = LocalExperiment.__new__(LocalExperiment)
        experiment.dataset, experiment.workspace = "appworld", self.root
        experiment.protocol = self.protocol
        experiment.train = [{"id": "scenario_1"}, {"id": "scenario_2"}]
        raw = [{"id": row["id"], "success": index == 0, "score": float(index == 0),
                "steps": 3, "context_digest": "ctx", "tracker": {"private": index},
                "trajectory": [{"code": "api.action()", "observation": "x" * 20000}
                               for _ in range(3)]}
               for index, row in enumerate(experiment.train)]
        experiment._appworld_rollout = Mock(side_effect=raw)
        experiment._save_metrics = Mock()
        with patch("rsi.appworld_env.aggregate_scores", return_value={"task_goal_completion": 50}) as aggregate, \
                patch("rsi.runner.Experiment.evaluate") as inherited:
            summary = experiment.evaluate(lambda _: "", "train")
        inherited.assert_not_called()
        aggregate.assert_called_once_with({"scenario_1": {"private": 0}, "scenario_2": {"private": 1}})
        self.assertEqual(summary["score"], 0.5)
        self.assertLessEqual(serialized_size(summary["rollouts"]), 32768)
        self.assertEqual([len(row["trajectory"]) for row in summary["rollouts"]], [3, 3])
        saved = list((self.root / "raw_training").glob("*.json"))
        self.assertEqual(len(saved), 1)
        preserved = read_json(saved[0])
        self.assertEqual(preserved, [{**row, "split": "train"} for row in raw])
        self.assertTrue(all("_training_view" not in row for row in preserved))
        self.assertEqual(summary["rollouts"][0]["_training_view"]["source_bytes"],
            serialized_size(preserved[0]))

    def test_all_three_local_learning_arms_complete_and_resume_with_final_tests_blocked(self):
        from rsi.runner import ROOT
        if not (ROOT / "data/finer/manifest.json").exists():
            self.skipTest("Prepare the pinned public FiNER data first")
        for method in ("baseline", "ace", "mce"):
            with self.subTest(method=method):
                workspace = self.root / method
                protocol = {**self.protocol, "method": method}
                with patch("rsi.local_runner.make_local_client", return_value=self.client):
                    result = run_local_experiment(protocol, self.root / "unused", workspace)
                    self.assertEqual(result["status"], "complete")
                    self.assertFalse(result["final_test_completed"])
                    self.assertFalse(result["original_model_reproduction"])
                    self.assertEqual(result, run_local_experiment(
                        protocol, self.root / "unused", workspace, resume=True))
                with self.assertRaises(ValueError):
                    freeze_run(workspace)
                if method != "baseline":
                    raw_files = list((workspace / "raw_training").glob("*.json"))
                    self.assertTrue(raw_files)
                    self.assertTrue(any("messages" in row for path in raw_files
                        for row in (read_json(path) if isinstance(read_json(path), list)
                                    else [read_json(path)])))


if __name__ == "__main__":
    unittest.main()
