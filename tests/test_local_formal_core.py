"""Offline safety and method wiring for the independent local formal study.

No real dataset, credentials, HTTP server, CUDA context or model is needed.
"""
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import asdict
import hashlib
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

from rsi.io import atomic_json, digest, read_json
from rsi.local_client import LocalClientConfig
from rsi.protocol import freeze_run


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/local_study.py"
SPEC = importlib.util.spec_from_file_location("local_formal_core_under_test", SCRIPT)
study_module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(study_module)


class LocalFormalCoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.study = Path(self.temp.name) / "formal"
        self.study.mkdir()
        (self.study / "model").mkdir()
        common = {"backend": "local_qwen3", "stage": "formal", "seed": 42,
                  "context_bytes": 12000, "ace_epochs": 2, "mce_iterations": 2,
                  "patience": 2, "max_learning_calls": 320,
                  "role_contract": "frozen-context-v1", **study_module.EVIDENCE_PROTOCOL}
        self.registry = {
            "kind": "local-qwen3-formal-v2", "arms": deepcopy(study_module.ARMS),
            "protocols": {name: {**common, "dataset": name} for name in study_module.ARMS},
            "provider": asdict(LocalClientConfig(
                base_url="http://127.0.0.1:8765/v1", model="synthetic-local",
                model_path=str(self.study / "model"), model_revision="pinned-test-revision",
                ledger_file=str(self.study / "usage.sqlite3"), cache_namespace="formal-test",
                context_limit_tokens=32768, max_output_tokens=4096, max_requests=12000,
                generation_protocol="suppress_think_tokens_v1")),
            "implementation_hashes": {"src/rsi/local_runner.py": "synthetic-hash"},
            "server_limits": {"max_requests": 12000},
            "data_sources": {name: {"revision": "synthetic-" + name} for name in study_module.ARMS},
            "task_ids": {
                "finer": {"train": ["train-1"], "val": ["val-1"],
                          "test": {"test": ["test-1", "test-2"]}},
                "appworld": {"train": ["scenario-a_1"], "val": ["scenario-b_1"],
                             "test": {"test_normal": ["scenario-c_1"],
                                      "test_challenge": ["scenario-d_1"]}},
            },
        }
        self.client = SimpleNamespace(config=SimpleNamespace(model="synthetic-local"), ledger=Mock())
        self.client.ledger.summary.return_value = {"backend": "local_openai", "accounted_cost": 0}

    def arm(self, dataset, method):
        return self.study / (dataset + "_" + method)

    def write_selection(self, dataset, method, *, status="complete"):
        target = self.arm(dataset, method)
        atomic_json(target / "experiment.json", study_module.expected_identity(self.registry, dataset, method))
        if method == "baseline":
            artifact = {"kind": "empty"}
        elif method.startswith("ace"):
            artifact = {"kind": "ace", "playbook": {"bullets": [], "next_id": 1}}
        else:
            artifact = {"kind": "mce", "files": {"rules.md": "solver rule"}, "skill": "engineer skill"}
        result = {"status": status, "artifact": artifact, "score": .5,
                  "final_test_completed": False, "original_model_reproduction": False}
        atomic_json(target / "result.json", result)
        return result

    def prepare_all(self):
        for dataset, methods in self.registry["arms"].items():
            for method in methods:
                self.write_selection(dataset, method)
        with patch.object(study_module, "load_registry", return_value=self.registry):
            study_module.freeze_all(self.study)

    def summary(self, dataset="finer", split="test"):
        identity = study_module.expected_identity(self.registry, dataset, "baseline")
        result = read_json(self.arm(dataset, "baseline") / "result.json")
        ids = self.registry["task_ids"][dataset]["test"][split]
        return {"split": split, "count": len(ids), "score": .5,
                "per_example_scores": [{"id": value, "score": .5} for value in ids],
                "identity_digest": digest(identity), "artifact_digest": digest(result["artifact"])}

    def fake_experiment(self, protocol, client, workspace):
        dataset = protocol["dataset"]
        return SimpleNamespace(model="synthetic-local", context_bytes=12000,
            source=self.registry["data_sources"][dataset],
            train_dicts=lambda: [{"id": v} for v in self.registry["task_ids"][dataset]["train"]],
            val=[SimpleNamespace(id=v) if dataset == "finer" else {"id": v}
                 for v in self.registry["task_ids"][dataset]["val"]],
            completion=Mock(), generate=Mock(), evaluate=Mock(return_value={"score": .5}))

    def test_pilot_and_paid_protocols_cannot_construct_formal_experiment(self):
        for changes in ({"stage": "pilot"}, {"backend": "relay"}):
            with self.subTest(changes=changes), patch("rsi.runner.Experiment.__init__") as inherited:
                with self.assertRaises(ValueError):
                    study_module.FormalExperiment({**self.registry["protocols"]["finer"], **changes}, self.client, self.study)
                inherited.assert_not_called()

    def test_formal_protocol_rejects_old_decoding_or_lossy_feedback(self):
        study_module.require_remediation_protocol(self.registry["protocols"], self.registry["provider"])
        with self.assertRaisesRegex(ValueError, "decoding"):
            study_module.require_remediation_protocol(self.registry["protocols"],
                {**self.registry["provider"], "generation_protocol": "native_nonthinking_v1"})
        changed = deepcopy(self.registry["protocols"])
        del changed["appworld"]["training_feedback_protocol"]
        with self.assertRaisesRegex(ValueError, "exact training evidence"):
            study_module.require_remediation_protocol(changed, self.registry["provider"])
        protocol = {**self.registry["protocols"]["finer"], "stage": "formal"}
        client = SimpleNamespace(config=SimpleNamespace(
            generation_protocol="native_nonthinking_v1", answer_parser="strict_nonthinking_v1",
            enable_thinking=False))
        with self.assertRaisesRegex(ValueError, "decoding"):
            study_module.FormalExperiment(protocol, client, self.study)

    def test_registration_loader_rejects_provider_protocol_source_ids_or_approval_changes(self):
        approval = Path(self.temp.name) / "approval.json"
        approval.write_text('{"decision":"pass"}\n')
        self.registry["pilot_approval"] = {
            "path": "approval.json", "sha256": hashlib.sha256(approval.read_bytes()).hexdigest()}
        atomic_json(self.study / "registry.json", self.registry)
        atomic_json(self.study / "registry_digest.json", {"digest": digest(self.registry)})
        atomic_json(self.study / "provider.json", self.registry["provider"])
        for dataset, protocol in self.registry["protocols"].items():
            atomic_json(self.study / (dataset + ".json"), protocol)
        with ExitStack() as stack:
            stack.enter_context(patch.object(study_module, "ROOT", Path(self.temp.name)))
            source = stack.enter_context(patch.object(study_module, "data_sources", return_value=self.registry["data_sources"]))
            member = stack.enter_context(patch.object(study_module, "task_ids",
                side_effect=lambda protocol: self.registry["task_ids"][protocol["dataset"]]))
            code = stack.enter_context(patch.object(study_module, "hashes", return_value=self.registry["implementation_hashes"]))
            self.assertEqual(study_module.load_registry(self.study), self.registry)
            original_provider = self.registry["provider"]
            atomic_json(self.study / "provider.json", {**original_provider, "model_revision": "swapped-revision"})
            with self.assertRaisesRegex(ValueError, "Provider"):
                study_module.load_registry(self.study)
            atomic_json(self.study / "provider.json", original_provider)
            original_protocol = self.registry["protocols"]["finer"]
            atomic_json(self.study / "finer.json", {**original_protocol, "seed": 99})
            with self.assertRaisesRegex(ValueError, "Protocol"):
                study_module.load_registry(self.study)
            atomic_json(self.study / "finer.json", original_protocol)
            code.return_value = {"src/rsi/local_runner.py": "changed"}
            with self.assertRaisesRegex(ValueError, "Implementation"):
                study_module.load_registry(self.study)
            code.return_value = self.registry["implementation_hashes"]
            source.return_value = {"finer": {"revision": "changed"}}
            with self.assertRaisesRegex(ValueError, "provenance"):
                study_module.load_registry(self.study)
            source.return_value = self.registry["data_sources"]
            member.side_effect = lambda protocol: {**self.registry["task_ids"][protocol["dataset"]], "train": ["changed"]}
            with self.assertRaisesRegex(ValueError, "membership"):
                study_module.load_registry(self.study)
            member.side_effect = lambda protocol: self.registry["task_ids"][protocol["dataset"]]
            approval.write_text('{"decision":"changed"}\n')
            with self.assertRaisesRegex(ValueError, "approval"):
                study_module.load_registry(self.study)

    def test_formal_registration_requires_both_automatic_and_semantic_pilot_approval(self):
        approval = Path(self.temp.name) / "approval.json"
        candidate = Path(self.temp.name) / "not-created-formal"
        cases = ((False, "pass", "pilot-digest"),
                 (True, "fail", "pilot-digest"),
                 (True, "pass", "another-pilot"))
        for automatic, decision, approved_digest in cases:
            with self.subTest(automatic=automatic, decision=decision, digest=approved_digest):
                atomic_json(approval, {"decision": decision, "pilot_registry_digest": approved_digest})
                snapshot = Mock(return_value={"automatic_checks_passed": automatic,
                                              "registry_digest": "pilot-digest"})
                with patch.dict(sys.modules, {"report_local_pilot": SimpleNamespace(snapshot=snapshot)}):
                    with self.assertRaisesRegex(ValueError, "automatic and semantic"):
                        study_module.register(candidate, Path(self.temp.name) / "pilot", approval)
                self.assertFalse(candidate.exists())

    def test_finer_memberships_are_enumerated_without_parsing_final_test_rows(self):
        protocol = {**self.registry["protocols"]["finer"], "train_limit": 2, "val_limit": 2}
        examples = {name: [SimpleNamespace(id=name + str(i)) for i in range(6)]
                    for name in ("train", "val")}
        def load(_root, split):
            self.assertIn(split, {"train", "val"})
            return list(examples[split])
        with patch("rsi.finer.load_examples", side_effect=load) as loader, \
                patch.object(study_module, "read_json", return_value={"files": {"test.jsonl": {"count": 100}}}):
            membership = study_module.task_ids(protocol)
        self.assertEqual([call.args[1] for call in loader.call_args_list], ["train", "val"])
        self.assertEqual((len(membership["train"]), len(membership["val"])), (2, 2))
        self.assertEqual(membership["test"]["test"], [str(i) for i in range(100)])

    def test_registration_rejects_changed_code_after_approved_pilot(self):
        approval = Path(self.temp.name) / "approval.json"
        pilot = Path(self.temp.name) / "pilot"
        candidate = Path(self.temp.name) / "not-created-formal"
        atomic_json(approval, {"decision": "pass", "pilot_registry_digest": "pilot-digest"})
        atomic_json(pilot / "registry.json", {"implementation_hashes": {"src/rsi/local_runner.py": "old"}})
        snapshot = Mock(return_value={"automatic_checks_passed": True, "registry_digest": "pilot-digest"})
        with patch.dict(sys.modules, {"report_local_pilot": SimpleNamespace(snapshot=snapshot)}), \
                patch.object(study_module, "implementation_hashes", return_value={"src/rsi/local_runner.py": "new"}), \
                patch.object(study_module, "data_sources") as data, \
                patch.object(study_module, "make_local_client") as client:
            with self.assertRaisesRegex(ValueError, "differs from the approved pilot"):
                study_module.register(candidate, pilot, approval)
            self.assertFalse(candidate.exists())
            data.assert_not_called()
            client.assert_not_called()

    def test_capacity_amendment_binds_only_capacity_files_and_live_evidence(self):
        root = Path(self.temp.name)
        before = {"src/rsi/ace.py": "old-ace", "src/rsi/mce.py": "old-mce", "solver.py": "unchanged"}
        after = {**before, "src/rsi/ace.py": "new-ace", "src/rsi/mce.py": "new-mce"}
        parent = {"pilot_registry_digest": "pilot", "implementation_hashes": before}
        atomic_json(root / 'parent/registry.json', parent)
        atomic_json(root / 'parent/registry_digest.json', {'digest': digest(parent)})
        atomic_json(root / 'live.json', {'all_pass': True, 'implementation_hashes': after,
                                        'final_test_accessed': False})
        review = {'kind': 'capacity-feedback-amendment-v1', 'decision': 'pass',
            'pilot_registry_digest': 'pilot', 'before_implementation_hashes': before,
            'after_implementation_hashes': after, 'parent_study': 'parent',
            'parent_registry_digest': digest(parent), 'offline_checks_passed': True,
            'live_capacity_checks_passed': True, 'live_report': 'live.json',
            'evidence_sha256': {'live.json': hashlib.sha256((root / 'live.json').read_bytes()).hexdigest()}}
        path = root / 'amendment.json'
        atomic_json(path, review)
        with patch.object(study_module, 'ROOT', root):
            self.assertEqual(study_module.validate_amendment(path, 'pilot', before, after)['path'], 'amendment.json')
            for mutation, expected in (
                    ({'after_implementation_hashes': {**after, 'solver.py': 'changed'}}, 'only ACE/MCE'),
                    ({'evidence_sha256': {}}, 'offline and live'),
                    ({'pilot_registry_digest': 'wrong'}, 'bind approved')):
                atomic_json(path, {**review, **mutation})
                candidate_after = mutation.get('after_implementation_hashes', after)
                with self.assertRaisesRegex(ValueError, expected):
                    study_module.validate_amendment(path, 'pilot', before, candidate_after)
            atomic_json(path, review)
            (root / 'live.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'evidence changed'):
                study_module.validate_amendment(path, 'pilot', before, after)
            atomic_json(root / 'parent/all_frozen.json', {})
            with self.assertRaisesRegex(ValueError, 'final-test'):
                study_module.validate_amendment(path, 'pilot', before, after)

    def amendment_chain(self):
        root = Path(self.temp.name)
        sha = lambda value: hashlib.sha256(value.encode()).hexdigest()
        pilot = {'src/rsi/ace.py': sha('pilot-ace'), 'src/rsi/mce.py': sha('pilot-mce'),
                 'src/rsi/local_runner.py': sha('solver')}
        before = {**pilot, 'src/rsi/ace.py': sha('parent-ace'), 'src/rsi/mce.py': sha('parent-mce')}
        full_before = {**before, **{'scripts/' + name: sha('parent-' + name)
                                  for name in study_module.SCRIPT_NAMES}}
        after = {**before, 'src/rsi/ace.py': sha('new-ace')}
        full_after = {**full_before, **after, 'scripts/local_study.py': sha('new-gate')}
        old_parent = {'pilot_registry_digest': 'pilot', 'implementation_hashes': pilot}
        atomic_json(root / 'old-parent/registry.json', old_parent)
        atomic_json(root / 'old-parent/registry_digest.json', {'digest': digest(old_parent)})
        atomic_json(root / 'old-live.json', {'all_pass': True, 'implementation_hashes': before,
                                          'final_test_accessed': False})
        old_review = {'kind': 'capacity-feedback-amendment-v1', 'decision': 'pass',
            'pilot_registry_digest': 'pilot', 'before_implementation_hashes': pilot,
            'after_implementation_hashes': before, 'parent_study': 'old-parent',
            'parent_registry_digest': digest(old_parent), 'offline_checks_passed': True,
            'live_capacity_checks_passed': True, 'live_report': 'old-live.json',
            'evidence_sha256': {'old-live.json': hashlib.sha256((root / 'old-live.json').read_bytes()).hexdigest()}}
        atomic_json(root / 'old-review.json', old_review)
        previous = {'path': 'old-review.json', 'sha256': hashlib.sha256((root / 'old-review.json').read_bytes()).hexdigest()}
        parent = {'pilot_registry_digest': 'pilot', 'implementation_hashes': full_before,
                  'engineering_amendment': previous}
        atomic_json(root / 'parent/registry.json', parent)
        atomic_json(root / 'parent/registry_digest.json', {'digest': digest(parent)})
        for relative in full_before:
            name = relative.split('/')[-1]
            content = ('parent-ace' if relative == 'src/rsi/ace.py' else
                       'parent-mce' if relative == 'src/rsi/mce.py' else
                       'solver' if relative == 'src/rsi/local_runner.py' else 'parent-' + name)
            target = root / 'parent/source_snapshot' / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content)
        live = {'all_pass': True, 'implementation_hashes': after, 'source_hashes': full_after,
                'parent_registry_digest': digest(parent), 'capacity_policy': 'reject_update',
                'included_in_study_scores': False, 'final_test_accessed': False}
        atomic_json(root / 'live.json', live)
        review = {'kind': study_module.CAPACITY_REJECTION_AMENDMENT, 'decision': 'pass',
            'pilot_registry_digest': 'pilot', 'before_implementation_hashes': before,
            'after_implementation_hashes': after, 'before_source_hashes': full_before,
            'after_source_hashes': full_after, 'parent_study': 'parent',
            'parent_registry_digest': digest(parent), 'previous_amendment': previous,
            'capacity_policy': 'reject_update', 'protocol_revision': study_module.CAPACITY_REJECTION_REVISION,
            'final_test_accessed': False, 'scores_reused': False, 'offline_checks_passed': True,
            'live_capacity_checks_passed': True, 'live_report': 'live.json',
            'evidence_sha256': {'live.json': hashlib.sha256((root / 'live.json').read_bytes()).hexdigest()}}
        atomic_json(root / 'review.json', review)
        return root, pilot, before, after, full_after, review

    def test_capacity_rejection_amendment_accepts_immediate_parent_and_immutable_v1_chain(self):
        root, pilot, before, after, full_after, _ = self.amendment_chain()
        old_bytes = (root / 'old-review.json').read_bytes()
        with patch.object(study_module, 'ROOT', root):
            result = study_module.validate_amendment(root / 'review.json', 'pilot', before, after,
                                                    pilot_hashes=pilot, source_after=full_after)
        self.assertEqual(result['path'], 'review.json')
        self.assertEqual((root / 'old-review.json').read_bytes(), old_bytes)
        # Supplying the pilot as the immediate before-state must fail: that would
        # skip the failed v2 revision and conceal the predecessor policy.
        with patch.object(study_module, 'ROOT', root), self.assertRaisesRegex(ValueError, 'bind approved'):
            study_module.validate_amendment(root / 'review.json', 'pilot', pilot, after,
                                           pilot_hashes=pilot, source_after=full_after)

    def test_capacity_rejection_amendment_rejects_chain_source_or_live_provenance_tampering(self):
        root, pilot, before, after, full_after, review = self.amendment_chain()
        with patch.object(study_module, 'ROOT', root):
            for mutation, expected in (({'previous_amendment': {}}, 'predecessor'),
                                       ({'before_source_hashes': {}}, 'complete parent'),
                                       ({'capacity_policy': 'strict'}, 'isolated policy')):
                with self.subTest(mutation=mutation):
                    atomic_json(root / 'review.json', {**review, **mutation})
                    with self.assertRaisesRegex(ValueError, expected):
                        study_module.validate_amendment(root / 'review.json', 'pilot', before, after,
                                                        pilot_hashes=pilot, source_after=full_after)
            atomic_json(root / 'review.json', review)
            live = read_json(root / 'live.json')
            live['parent_registry_digest'] = 'wrong-parent'
            atomic_json(root / 'live.json', live)
            rebound = {**review, 'evidence_sha256': {'live.json': hashlib.sha256((root / 'live.json').read_bytes()).hexdigest()}}
            atomic_json(root / 'review.json', rebound)
            with self.assertRaisesRegex(ValueError, 'parent and rejection policy'):
                study_module.validate_amendment(root / 'review.json', 'pilot', before, after,
                                                pilot_hashes=pilot, source_after=full_after)
            atomic_json(root / 'review.json', review)
            (root / 'old-review.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'predecessor evidence'):
                study_module.validate_amendment(root / 'review.json', 'pilot', before, after,
                                                pilot_hashes=pilot, source_after=full_after)

    def test_capacity_rejection_amendment_checks_full_gate_allowlist_snapshot_and_test_markers(self):
        root, pilot, before, after, full_after, review = self.amendment_chain()
        with patch.object(study_module, 'ROOT', root):
            changed = {**full_after, 'scripts/run_local_study.py': 'unreviewed'}
            atomic_json(root / 'review.json', {**review, 'after_source_hashes': changed})
            with self.assertRaisesRegex(ValueError, 'unapproved sources'):
                study_module.validate_amendment(root / 'review.json', 'pilot', before, after,
                                                pilot_hashes=pilot, source_after=changed)
            atomic_json(root / 'review.json', review)
            target = root / 'parent/source_snapshot/scripts/local_study.py'
            original = target.read_text()
            target.write_text('changed snapshot')
            with self.assertRaisesRegex(ValueError, 'source snapshot'):
                study_module.validate_amendment(root / 'review.json', 'pilot', before, after,
                                                pilot_hashes=pilot, source_after=full_after)
            target.write_text(original)
            atomic_json(root / 'parent/finer_baseline/started_test.json', {})
            with self.assertRaisesRegex(ValueError, 'final-test'):
                study_module.validate_amendment(root / 'review.json', 'pilot', before, after,
                                                pilot_hashes=pilot, source_after=full_after)

    def write_capacity_selection(self, method='ace'):
        from rsi.ace import ACEConfig, ACELearner
        protocol = self.registry['protocols']['finer']
        protocol.update(capacity_policy='reject_update', protocol_revision=study_module.CAPACITY_REJECTION_REVISION,
                        ace_epochs=1, context_bytes=200)
        self.registry['task_ids']['finer']['train'] = ['train-1', 'train-2']
        inputs = [{'id': value} for value in self.registry['task_ids']['finer']['train']]
        train_reader = patch.object(study_module, '_ace_train_examples', return_value=inputs)
        train_reader.start()
        self.addCleanup(train_reader.stop)
        target = self.arm('finer', method)
        atomic_json(target / 'experiment.json', study_module.expected_identity(self.registry, 'finer', method))
        reflection = {'analysis': '', 'lessons': [], 'bullet_feedback': []}
        first = {'operations': [{'op': 'add', 'section': 'rule', 'content': 'A' * 60}]}
        over = {'operations': [{'op': 'add', 'section': 'rule', 'content': 'B' * 120}]}
        answers = iter([reflection, first, reflection, over, over])
        import json
        learner = ACELearner(ACEConfig(model=self.registry['provider']['model'], epochs=1,
            max_playbook_bytes=200, max_llm_calls=320, capacity_policy='reject_update'),
            lambda **_: json.dumps(next(answers)),
            lambda example, _: {'id': example['id'], 'split': 'train', 'bullet_feedback': []},
            Mock(side_effect=[.25, .75]), target / 'learning')
        learned = learner.run([{'id': value} for value in self.registry['task_ids']['finer']['train']],
                              task_spec='finer: offline context learning. Only training feedback is available.')
        result = {'status': 'complete', 'artifact': {'kind': 'ace', 'playbook': learned.playbook.to_dict()},
            'score': learned.score, 'best_epoch': learned.best_epoch, 'stop_reason': learned.stop_reason,
            'history': list(learned.history), 'capacity_policy': 'reject_update', 'item_capacity_rejections': 1,
            'final_test_completed': False, 'original_model_reproduction': False}
        atomic_json(target / 'result.json', result)
        return target, result

    def test_capacity_rejection_selection_replays_all_transactions_without_model_calls(self):
        _, result = self.write_capacity_selection()
        with patch.object(study_module, 'make_local_client') as local, patch('rsi.runner.make_client') as paid:
            self.assertEqual(study_module.validate_selection(self.study, self.registry, 'finer', 'ace'), result)
            local.assert_not_called()
            paid.assert_not_called()

    def test_capacity_rejection_gate_rejects_tampered_response_counts_or_best_artifact(self):
        target, result = self.write_capacity_selection()
        item = target / 'learning/epoch_001/item_00001'
        cases = [(target / 'learning/epoch_001/item_00000/update_outcome.json', lambda row: row.update(outcome='rejected_capacity')),
                 (item / 'generator.json', lambda row: row.update(request_hash='wrong-training-input')),
                 (target / 'learning/manifest.json', lambda row: row.update(training_hash='wrong-training-input')),
                 (target / 'learning/manifest.json', lambda row: row['config'].update(max_operations=21)),
                 (target / 'learning/manifest.json', lambda row: row['config'].update(max_reflection_attempts=3)),
                 (item / 'update_outcome.json', lambda row: row['attempts'][0].update(actual_rendered_bytes=201)),
                 (item / 'curator_02.json', lambda row: row.update(response='{"operations":[]}')),
                 (item / 'record.json', lambda row: row['playbook']['bullets'][0].update(helpful=1)),
                 (target / 'result.json', lambda row: row.update(item_capacity_rejections=0)),
                 (target / 'result.json', lambda row: row.update(best_epoch=0)),
                 (target / 'result.json', lambda row: row['history'][0].update(item_capacity_rejections=0))]
        for path, mutate in cases:
            with self.subTest(path=path, mutate=mutate):
                original = read_json(path)
                changed = deepcopy(original)
                mutate(changed)
                atomic_json(path, changed)
                with self.assertRaises(ValueError):
                    study_module.validate_selection(self.study, self.registry, 'finer', 'ace')
                atomic_json(path, original)
        self.assertEqual(study_module.validate_selection(self.study, self.registry, 'finer', 'ace'), result)

    def test_capacity_rejection_gate_requires_explicit_profile_and_full_training_membership(self):
        target, _ = self.write_capacity_selection()
        protocol = self.registry['protocols']['finer']
        protocol.pop('capacity_policy')
        protocol.pop('protocol_revision')
        atomic_json(target / 'experiment.json', study_module.expected_identity(self.registry, 'finer', 'ace'))
        with self.assertRaisesRegex(ValueError, 'strict policy'):
            study_module.validate_selection(self.study, self.registry, 'finer', 'ace')
        protocol.update(capacity_policy='reject_update', protocol_revision=study_module.CAPACITY_REJECTION_REVISION)
        atomic_json(target / 'experiment.json', study_module.expected_identity(self.registry, 'finer', 'ace'))
        record = target / 'learning/epoch_001/item_00001/record.json'
        original = read_json(record)
        atomic_json(record, {**original, 'status': 'failed'})
        with self.assertRaisesRegex(ValueError, 'real item failures'):
            study_module.validate_selection(self.study, self.registry, 'finer', 'ace')
        atomic_json(record, original)
        record.unlink()
        with self.assertRaises(FileNotFoundError):
            study_module.validate_selection(self.study, self.registry, 'finer', 'ace')

    def test_new_rejection_registration_preserves_parent_and_creates_independent_identity(self):
        root = Path(self.temp.name)
        pilot = root / 'pilot'
        approval = root / 'approval.json'
        semantic = root / 'semantic.md'
        semantic.write_text('Synthetic completed semantic review.')
        atomic_json(approval, {'decision': 'pass', 'pilot_registry_digest': 'pilot-digest',
            'semantic_report': 'semantic.md', 'semantic_report_sha256': hashlib.sha256(semantic.read_bytes()).hexdigest()})
        atomic_json(pilot / 'registry.json', {'implementation_hashes': {'src/rsi/ace.py': 'pilot'},
            'protocols': self.registry['protocols'], 'provider': self.registry['provider']})
        source = {'src/rsi/ace.py': 'parent ACE', 'src/rsi/mce.py': 'MCE',
                  **{'scripts/' + name: 'parent ' + name for name in study_module.SCRIPT_NAMES}}
        for relative, content in source.items():
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
        full = {name: hashlib.sha256(content.encode()).hexdigest() for name, content in source.items()}
        core = study_module._core_hashes(full)
        snapshot = Mock(return_value={'automatic_checks_passed': True, 'registry_digest': 'pilot-digest'})
        old_amendment = root / 'old-amendment.json'
        atomic_json(old_amendment, {'kind': 'capacity-feedback-amendment-v1', 'parent_study': 'initial-parent'})
        atomic_json(root / 'initial-parent/registry.json', {'task_ids': self.registry['task_ids']})
        parent = root / 'parent'
        new_study = root / 'new-formal'
        with ExitStack() as stack:
            stack.enter_context(patch.object(study_module, 'ROOT', root))
            stack.enter_context(patch.dict(sys.modules, {'report_local_pilot': SimpleNamespace(snapshot=snapshot)}))
            stack.enter_context(patch.object(study_module, 'data_sources', return_value=self.registry['data_sources']))
            stack.enter_context(patch.object(study_module, 'task_ids',
                side_effect=lambda protocol: self.registry['task_ids'][protocol['dataset']]))
            full_mock = stack.enter_context(patch.object(study_module, 'hashes', return_value=full))
            core_mock = stack.enter_context(patch.object(study_module, 'implementation_hashes', return_value=core))
            validate = stack.enter_context(patch.object(study_module, 'validate_amendment',
                side_effect=lambda path, *_a, **_k: {'path': str(Path(path).relative_to(root)),
                    'sha256': hashlib.sha256(Path(path).read_bytes()).hexdigest()}))
            study_module.register(parent, pilot, approval, old_amendment)
            preserved = (parent / 'registry.json').read_bytes()
            new_ace = root / 'src/rsi/ace.py'
            new_ace.write_text('new ACE rejection transaction')
            revised_core = {**core, 'src/rsi/ace.py': hashlib.sha256(new_ace.read_bytes()).hexdigest()}
            revised_full = {**full, **revised_core}
            core_mock.return_value, full_mock.return_value = revised_core, revised_full
            amendment = root / 'amendment.json'
            atomic_json(amendment, {'kind': study_module.CAPACITY_REJECTION_AMENDMENT,
                'before_implementation_hashes': core, 'parent_study': 'parent',
                'pilot_study': 'pilot', 'new_study': 'new-formal'})
            study_module.register(new_study, pilot, approval, amendment)
            self.assertEqual(validate.call_args.args[2], core)
            self.assertEqual(validate.call_args.kwargs['pilot_hashes'], {'src/rsi/ace.py': 'pilot'})
            registered = read_json(new_study / 'registry.json')
            parent_reg = read_json(parent / 'registry.json')
            self.assertNotEqual(registered['provider']['ledger_file'], parent_reg['provider']['ledger_file'])
            self.assertNotEqual(registered['provider']['cache_namespace'], parent_reg['provider']['cache_namespace'])
            self.assertTrue(all(p['capacity_policy'] == 'reject_update' and
                p['protocol_revision'] == study_module.CAPACITY_REJECTION_REVISION
                for p in registered['protocols'].values()))
            self.assertEqual(registered['task_ids'], parent_reg['task_ids'])
            self.assertEqual((parent / 'registry.json').read_bytes(), preserved)
            self.assertEqual((new_study / 'source_snapshot/src/rsi/ace.py').read_text(), new_ace.read_text())
            self.assertEqual((parent / 'source_snapshot/src/rsi/ace.py').read_text(), 'parent ACE')
            self.assertFalse(list(new_study.glob('*_ace/result.json')))
            with self.assertRaisesRegex(ValueError, 'Refuse to replace'):
                study_module.register(new_study, pilot, approval, amendment)

    def test_capacity_audit_reconstructs_only_train_examples_and_preserves_membership(self):
        from rsi.finer import FinerExample
        protocol = self.registry['protocols']['finer']
        protocol.update(sample_order='source', train_limit=1)
        example = FinerExample('train-1', 'synthetic training query', 'synthetic label')
        def load(_root, split):
            self.assertEqual(split, 'train')
            return [example]
        with patch('rsi.finer.load_examples', side_effect=load) as reader:
            self.assertEqual(study_module._ace_train_examples(self.registry, 'finer'), [asdict(example)])
            self.assertEqual([call.args[1] for call in reader.call_args_list], ['train'])
        self.assertEqual(study_module._ace_train_examples(self.registry, 'appworld'),
                         [{'id': 'scenario-a_1', 'split': 'train'}])

    def test_capacity_rejection_profile_cannot_be_enabled_without_new_revision(self):
        protocols = deepcopy(self.registry['protocols'])
        protocols['finer']['capacity_policy'] = 'reject_update'
        with self.assertRaisesRegex(ValueError, 'explicit registered protocol'):
            study_module.require_remediation_protocol(protocols, self.registry['provider'])
        protocols['finer']['protocol_revision'] = study_module.CAPACITY_REJECTION_REVISION
        study_module.require_remediation_protocol(protocols, self.registry['provider'])

    def test_final_dispatch_needs_explicit_gate_and_train_keeps_local_feedback_view(self):
        experiment = study_module.FormalExperiment.__new__(study_module.FormalExperiment)
        with patch("rsi.runner.Experiment.evaluate", return_value={"score": .5}) as evaluator:
            with self.assertRaises(PermissionError):
                experiment.evaluate(lambda _: "", "test")
            evaluator.assert_not_called()
            experiment.evaluate(lambda _: "", "test", allow_test=True)
            self.assertTrue(evaluator.call_args.kwargs["allow_test"])
        with patch("rsi.local_runner.LocalExperiment.evaluate", return_value={"score": .5}) as local:
            experiment.evaluate(lambda _: "", "train")
            self.assertEqual(local.call_args.args[-1], "train")

    def test_incomplete_tenth_arm_prevents_writing_even_the_first_freeze(self):
        for dataset, methods in self.registry["arms"].items():
            for method in methods:
                self.write_selection(dataset, method,
                    status="interrupted" if (dataset, method) == ("appworld", "mce_fixed_skill") else "complete")
        with patch.object(study_module, "load_registry", return_value=self.registry), \
                patch.object(study_module, "freeze_run", wraps=freeze_run) as freeze:
            with self.assertRaisesRegex(ValueError, "incomplete"):
                study_module.freeze_all(self.study)
            freeze.assert_not_called()
        self.assertFalse(list(self.study.rglob("frozen.json")))
        self.assertFalse((self.study / "all_frozen.json").exists())

    def test_frozen_barrier_detects_modified_result_identity_or_artifact_in_any_arm(self):
        self.prepare_all()
        study_module.all_frozen(self.study, self.registry)
        root = self.arm("appworld", "mce_fixed_skill")
        for filename, mutate in (
            ("result.json", lambda row: row.update(score=.75)),
            ("result.json", lambda row: row["artifact"]["files"].update({"rules.md": "changed"})),
            ("experiment.json", lambda row: row["protocol"].update(seed=99)),
        ):
            with self.subTest(filename=filename, mutate=mutate):
                original = read_json(root / filename)
                changed = deepcopy(original)
                mutate(changed)
                atomic_json(root / filename, changed)
                with self.assertRaises(ValueError):
                    study_module.all_frozen(self.study, self.registry)
                atomic_json(root / filename, original)

    def test_completed_selection_reuse_never_constructs_a_model_client(self):
        result = self.write_selection("finer", "baseline")
        with patch.object(study_module, "load_registry", return_value=self.registry), \
                patch.object(study_module, "make_local_client") as local, \
                patch("rsi.runner.make_client") as paid:
            self.assertEqual(study_module.select(self.study, "finer", "baseline"), result)
            local.assert_not_called()
            paid.assert_not_called()

    def test_nonfinite_out_of_range_or_boolean_scores_and_wrong_artifact_block_selection(self):
        result = self.write_selection("finer", "ace")
        target = self.arm("finer", "ace") / "result.json"
        for score in (-.1, 1.1, True, "0.5", None):
            with self.subTest(score=score):
                atomic_json(target, {**result, "score": score})
                with self.assertRaisesRegex(ValueError, "finite"):
                    study_module.validate_selection(self.study, self.registry, "finer", "ace")
        atomic_json(target, {**result, "artifact": {"kind": "empty"}})
        with self.assertRaisesRegex(ValueError, "artifact type"):
            study_module.validate_selection(self.study, self.registry, "finer", "ace")

    def test_corrupted_final_metric_cannot_be_reused_even_with_valid_identity_and_ids(self):
        self.prepare_all()
        summary = self.summary()
        for score in (-.1, 1.1, True, "0.5", None, float("inf"), float("nan")):
            with self.subTest(score=score):
                with self.assertRaisesRegex(ValueError, "finite"):
                    study_module.evaluation_valid(self.study, self.registry, "finer", "baseline", "test",
                                                  {**summary, "score": score})

    def test_abandoned_selection_cannot_be_automatically_replayed(self):
        self.arm("finer", "ace").mkdir()
        with patch.object(study_module, "load_registry", return_value=self.registry), \
                patch.object(study_module, "make_local_client") as local:
            with self.assertRaisesRegex(ValueError, "incomplete"):
                study_module.select(self.study, "finer", "ace")
            local.assert_not_called()

    def test_any_unfrozen_arm_blocks_final_evaluation_before_client_construction(self):
        self.prepare_all()
        (self.arm("appworld", "mce") / "frozen.json").unlink()
        with patch.object(study_module, "load_registry", return_value=self.registry), \
                patch.object(study_module, "make_local_client") as local, \
                patch("rsi.runner.make_client") as paid:
            with self.assertRaises(FileNotFoundError):
                study_module.evaluate_saved(self.study, "finer", "baseline", "test")
            local.assert_not_called()
            paid.assert_not_called()

    def test_completed_final_evaluation_reuse_verifies_ids_and_avoids_generation(self):
        self.prepare_all()
        summary = self.summary()
        target = self.arm("finer", "baseline") / "evaluation_test.json"
        atomic_json(target, summary)
        with patch.object(study_module, "load_registry", return_value=self.registry), \
                patch.object(study_module, "make_local_client") as local, \
                patch("rsi.runner.make_client") as paid:
            self.assertEqual(study_module.evaluate_saved(self.study, "finer", "baseline", "test"), summary)
            local.assert_not_called()
            paid.assert_not_called()
            changed = deepcopy(summary)
            changed["per_example_scores"].reverse()
            atomic_json(target, changed)
            with self.assertRaisesRegex(ValueError, "membership"):
                study_module.evaluate_saved(self.study, "finer", "baseline", "test")
            local.assert_not_called()

    def test_interrupted_final_evaluation_is_marked_and_never_automatically_replayed(self):
        self.prepare_all()
        failed = self.fake_experiment(self.registry["protocols"]["finer"], self.client, self.study)
        failed.evaluate.side_effect = RuntimeError("synthetic local generation failure")
        with patch.object(study_module, "load_registry", return_value=self.registry), \
                patch.object(study_module, "make_local_client", return_value=self.client) as client, \
                patch.object(study_module, "FormalExperiment", return_value=failed):
            with self.assertRaisesRegex(RuntimeError, "synthetic"):
                study_module.evaluate_saved(self.study, "finer", "baseline", "test")
            self.assertTrue((self.arm("finer", "baseline") / "started_test.json").exists())
            with self.assertRaisesRegex(ValueError, "automatic replay forbidden"):
                study_module.evaluate_saved(self.study, "finer", "baseline", "test")
            self.assertEqual(client.call_count, 1)

    def test_mce_final_solver_receives_context_files_and_not_engineering_skill(self):
        self.prepare_all()
        target = self.arm("finer", "mce")
        result = read_json(target / "result.json")
        result["artifact"] = {"kind": "mce", "files": {"rules.md": "final solver rule"},
                              "skill": "ENGINEER_SKILL_SECRET"}
        atomic_json(target / "result.json", result)
        # Establish a fresh frozen fixture: changing after freeze would correctly
        # fail the barrier, so this fixture is frozen only after its final edit.
        (target / "frozen.json").unlink()
        (self.study / "all_frozen.json").unlink()
        with patch.object(study_module, "load_registry", return_value=self.registry):
            study_module.freeze_all(self.study)
        final = self.fake_experiment(self.registry["protocols"]["finer"], self.client, self.study)
        def evaluate(render, split, *, allow_test):
            self.assertEqual(render("public test query"), "# rules.md\nfinal solver rule")
            self.assertNotIn("ENGINEER_SKILL_SECRET", render("public test query"))
            self.assertEqual((split, allow_test), ("test", True))
            return {"split": "test", "count": 2, "score": .5,
                    "per_example_scores": [{"id": value, "score": .5} for value in ["test-1", "test-2"]]}
        final.evaluate.side_effect = evaluate
        with patch.object(study_module, "load_registry", return_value=self.registry), \
                patch.object(study_module, "make_local_client", return_value=self.client) as local, \
                patch.object(study_module, "FormalExperiment", return_value=final), \
                patch("rsi.runner.make_client") as paid:
            saved = study_module.evaluate_saved(self.study, "finer", "mce", "test")
            self.assertEqual(saved["score"], .5)
            local.assert_called_once()
            paid.assert_not_called()

    def test_all_ablations_reach_the_real_learner_configuration(self):
        from rsi.ace import Playbook
        from rsi.mce import ContextArtifact
        cases = (("ace", False, False), ("ace_no_reflection", True, False),
                 ("ace_rewrite", False, True), ("mce", True, None), ("mce_fixed_skill", False, None))
        for method, flag, rewrite in cases:
            with self.subTest(method=method), ExitStack() as stack:
                stack.enter_context(patch.object(study_module, "load_registry", return_value=self.registry))
                stack.enter_context(patch.object(study_module, "make_local_client", return_value=self.client))
                stack.enter_context(patch.object(study_module, "FormalExperiment", side_effect=self.fake_experiment))
                if method.startswith("ace"):
                    learner = stack.enter_context(patch("rsi.ace.ACELearner"))
                    learner.return_value.run.return_value = SimpleNamespace(
                        stop_reason="epoch_limit", history=[{"status": "complete", "item_failures": 0}],
                        playbook=Playbook(), score=.5, best_epoch=0)
                else:
                    learner = stack.enter_context(patch("rsi.mce.MCELearner"))
                    learner.return_value.run.return_value = SimpleNamespace(
                        stop_reason="iteration_limit", history=[{"status": "complete"}],
                        context=ContextArtifact({}), skill="retained engineer skill", score=.5, best_iteration=0)
                result = study_module.select(self.study, "finer", method)
                config = learner.call_args.args[0]
                self.assertEqual(config.max_llm_calls, 320)
                if method.startswith("ace"):
                    self.assertEqual((config.without_reflection, config.whole_rewrite), (flag, rewrite))
                else:
                    self.assertEqual(config.evolve_skills, flag)
                self.assertEqual(result["status"], "complete")
                self.assertFalse(result["final_test_completed"])


if __name__ == "__main__":
    unittest.main()
