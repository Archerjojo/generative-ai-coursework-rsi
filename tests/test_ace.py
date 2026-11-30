"""Offline ACE checks with scripted completions and train-only saved failure replay."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from rsi.ace import ACEConfig, ACEError, ACECapacityError, ACELearner, Bullet, Playbook


class ScriptedModel:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.requests = []

    def __call__(self, *, model, messages):
        self.requests.append((model, copy.deepcopy(messages)))
        value = next(self.responses)
        if isinstance(value, BaseException):
            raise value
        return value if isinstance(value, str) else json.dumps(value)


def reflection(tags=None):
    return {"analysis": "Explain observed training failure", "lessons": ["general rule"],
            "bullet_feedback": tags or []}


def add(content):
    return {"operations": [{"op": "add", "section": "rules", "content": content}]}


class TestPlaybook(unittest.TestCase):
    def test_local_update_preserves_untouched_bullet_and_counters(self):
        before = Playbook((Bullet("one", "rules", "old", helpful=2),
                           Bullet("two", "rules", "untouched", harmful=1)))
        after = before.apply_delta([{"op": "update", "id": "one", "content": "new"}])
        self.assertEqual(after.bullets[0], Bullet("one", "rules", "new", helpful=2))
        self.assertIs(after.bullets[1], before.bullets[1])
        self.assertEqual(before.bullets[0].content, "old")
        after = after.apply_delta([{"op": "remove", "id": "one"}])
        self.assertEqual([b.id for b in after.bullets], ["two"])

    def test_delta_is_atomic_and_unknown_ids_do_not_partial_apply(self):
        before = Playbook((Bullet("one", "rules", "old"),))
        with self.assertRaises(ACEError):
            before.apply_delta([{"op": "add", "section": "rules", "content": "new"},
                                {"op": "remove", "id": "absent"}])
        self.assertEqual(len(before.bullets), 1)

    def test_deduplication_aggregates_metadata_and_ids_are_not_recycled(self):
        before = Playbook((Bullet("one", "Rules", " SAME rule ", helpful=1),
                           Bullet("two", "rules", "same   RULE", harmful=2)), next_id=5)
        after = before.deduplicate()
        self.assertEqual(len(after.bullets), 1)
        self.assertEqual(after.bullets[0].id, "one")
        self.assertEqual((after.bullets[0].helpful, after.bullets[0].harmful), (1, 2))
        after = after.apply_delta([{"op": "remove", "id": "one"},
                                  {"op": "add", "section": "rules", "content": "fresh"}])
        self.assertEqual(after.bullets[0].id, "b000005")

    def test_feedback_counts_one_label_per_episode_and_rejects_unknown_ids(self):
        before = Playbook((Bullet("one", "rules", "rule"),))
        after = before.apply_feedback([{"id": "one", "label": "helpful"},
                                       {"id": "one", "label": "helpful"}])
        self.assertEqual(after.bullets[0].helpful, 1)
        with self.assertRaises(ACEError):
            before.apply_feedback([{"id": "absent", "label": "harmful"}])


class TestACELearner(unittest.TestCase):
    def test_three_roles_immediate_updates_and_epoch_validation(self):
        model = ScriptedModel([reflection(), add("first"),
            reflection([{"id": "b000001", "label": "harmful"}]),
            {"operations": [{"op": "update", "id": "b000001", "content": "corrected"}]}])
        observed = []

        def generate(example, playbook):
            observed.append(playbook.render())
            return {"example": example, "feedback": "training feedback",
                    "bullet_feedback": [{"id": "b000001", "label": "helpful"}] if playbook.bullets else []}

        validated = []

        def validate(playbook):
            validated.append(playbook.render())
            return float(bool(playbook.bullets))

        with tempfile.TemporaryDirectory() as temp:
            result = ACELearner(ACEConfig(model="fake-model", epochs=1), model,
                generate, validate, temp).run([{"q": "a"}, {"q": "b"}], "task")
            self.assertEqual(observed[0], "")
            self.assertIn("first", observed[1])
            self.assertEqual((result.llm_calls, result.generator_calls), (4, 2))
            self.assertEqual(len(validated), 2)  # Initial baseline, then one epoch.
            bullet = result.playbook.bullets[0]
            self.assertEqual((bullet.content, bullet.helpful, bullet.harmful), ("corrected", 0, 1))
            self.assertEqual({request[0] for request in model.requests}, {"fake-model"})

    def test_best_epoch_returned_instead_of_latest_degraded_playbook(self):
        model = ScriptedModel([reflection(), add("good"), reflection(),
            {"operations": [{"op": "update", "id": "b000001", "content": "bad"}]}])

        def validate(playbook):
            return .1 if not playbook.bullets else {"good": .9, "bad": .2}[playbook.bullets[0].content]

        with tempfile.TemporaryDirectory() as temp:
            result = ACELearner(ACEConfig(epochs=2), model,
                lambda example, playbook: {"feedback": "train"}, validate, temp).run([{"q": "a"}], "task")
            self.assertEqual((result.best_epoch, result.score), (1, .9))
            self.assertEqual(result.playbook.bullets[0].content, "good")
            checkpoint = json.loads((Path(temp) / "best/playbook.json").read_text())
            self.assertEqual(checkpoint["metadata"]["best_epoch"], 1)
            self.assertEqual(checkpoint["playbook"]["bullets"][0]["content"], "good")

    def test_without_reflection_skips_reflector_and_retains_raw_feedback(self):
        model = ScriptedModel([add("rule")])
        with tempfile.TemporaryDirectory() as temp:
            result = ACELearner(ACEConfig(epochs=1, without_reflection=True), model,
                lambda example, playbook: {"feedback": "RAW_TRAIN_FEEDBACK"},
                lambda playbook: float(bool(playbook.bullets)), temp).run([{"q": "a"}], "task")
            self.assertEqual(result.llm_calls, 1)
            self.assertIn("RAW_TRAIN_FEEDBACK", json.dumps(model.requests[0]))

    def test_whole_rewrite_ablation_can_drop_omitted_prior_bullets(self):
        model = ScriptedModel([
            {"bullets": [{"section": "rules", "content": "first"}, {"section": "rules", "content": "old"}]},
            {"bullets": [{"section": "rules", "content": "replacement"}]},
        ])
        with tempfile.TemporaryDirectory() as temp:
            result = ACELearner(ACEConfig(epochs=1, without_reflection=True, whole_rewrite=True), model,
                lambda e, p: {"feedback": "train"}, lambda p: float(bool(p.bullets)), temp
            ).run([{"q": "a"}, {"q": "b"}], "task")
            self.assertEqual([b.content for b in result.playbook.bullets], ["replacement"])

    def test_invalid_curator_output_retries_are_bounded_and_keep_prior_context(self):
        model = ScriptedModel([add("safe"), "invalid JSON", {"operations": [{"op": "remove", "id": "absent"}]}])
        with tempfile.TemporaryDirectory() as temp:
            result = ACELearner(ACEConfig(epochs=1, without_reflection=True), model,
                lambda e, p: {"feedback": "train"}, lambda p: float(bool(p.bullets)), temp
            ).run([{"q": "a"}, {"q": "b"}], "task")
            self.assertEqual(result.playbook.bullets[0].content, "safe")
            self.assertEqual(result.llm_calls, 3)
            failed = json.loads((Path(temp) / "epoch_001/item_00001/record.json").read_text())
            self.assertEqual(failed["status"], "failed")

    def test_curator_receives_exact_utf8_budget_and_can_repair_oversized_delta(self):
        before = Playbook((Bullet("one", "rules", "可复用规则" * 6, helpful=9),
                           Bullet("two", "rules", "preserve this unrelated rule")), next_id=3)
        tagged = before.apply_feedback([{"id": "one", "label": "helpful"}])
        limit = len(tagged.render().encode("utf-8")) + 1
        oversize = {"operations": [{"op": "add", "section": "rules", "content": "extra"}]}
        repaired = {"operations": [{"op": "update", "id": "one", "content": "精简规则"},
                                    {"op": "add", "section": "rules", "content": "extra"}]}
        rejected = tagged.apply_delta(oversize["operations"])
        model = ScriptedModel([oversize, repaired])
        with tempfile.TemporaryDirectory() as temp:
            learner = ACELearner(ACEConfig(max_playbook_bytes=limit), model, None, None, temp)
            result = learner._update(Path(temp), "task", {},
                reflection([{"id": "one", "label": "helpful"}]), before)
            constraints = json.loads(model.requests[0][1][1]["content"])["playbook_constraints"]
            self.assertEqual(constraints["current_rendered_bytes"], len(tagged.render().encode("utf-8")))
            self.assertEqual(constraints["remaining_rendered_bytes"], 1)
            self.assertEqual(constraints["max_rendered_bytes"], limit)
            self.assertEqual(constraints["bullet_line_bytes"]["one"],
                             len(Playbook((tagged.bullets[0],)).render().encode("utf-8")))
            correction = json.loads(model.requests[1][1][-1]["content"])
            self.assertIn(f"actual={len(rejected.render().encode('utf-8'))}", correction["error"])
            self.assertIn(f"limit={limit}", correction["error"])
            self.assertIn("original supplied playbook", correction["instruction"])
            self.assertLessEqual(len(result.render().encode("utf-8")), limit)
            self.assertEqual(result.bullets[1], before.bullets[1])
            self.assertEqual(result.bullets[0].helpful, 10)
            self.assertEqual(before.bullets[0].helpful, 9)
            self.assertEqual(learner._calls, 2)
            saved = json.loads((Path(temp) / "curator_error_01.json").read_text())
            self.assertEqual(saved["detail"], correction["error"])

    def test_repeated_capacity_violations_remain_bounded_and_never_trim_or_accept(self):
        before = Playbook((Bullet("one", "rules", "retain every character of this rule"),))
        limit = len(before.render().encode("utf-8"))
        model = ScriptedModel([add("too large"), add("still too large")])
        with tempfile.TemporaryDirectory() as temp:
            learner = ACELearner(ACEConfig(max_playbook_bytes=limit), model, None, None, temp)
            with self.assertRaises(ACEError):
                learner._update(Path(temp), "task", {}, reflection(), before)
            self.assertEqual(learner._calls, 2)
            self.assertEqual(before.bullets[0].content, "retain every character of this rule")
            self.assertEqual(len(before.bullets), 1)

    def test_capacity_policy_is_strict_by_default_and_rejection_requires_two_attempts(self):
        self.assertEqual(ACEConfig().capacity_policy, "strict")
        for kwargs in ({"capacity_policy": "ignore"},
                       {"capacity_policy": "reject_update", "max_curator_attempts": 1},
                       {"capacity_policy": "reject_update", "max_curator_attempts": 3}):
            with self.assertRaises(ACEError):
                ACEConfig(**kwargs)

    def test_byte_capacity_error_is_typed_and_excludes_other_size_checks(self):
        book = Playbook((Bullet("one", "rules", "valid content"),))
        with tempfile.TemporaryDirectory() as temp:
            learner = ACELearner(ACEConfig(max_playbook_bytes=1), None, None, None, temp)
            with self.assertRaises(ACECapacityError) as raised:
                learner._check_playbook(book)
            self.assertEqual(raised.exception.evidence["candidate_digest"], book.digest)
            self.assertEqual(raised.exception.evidence["actual_rendered_bytes"], len(book.render().encode()))
            with self.assertRaises(ACEError) as raised:
                Bullet("one", "rules", "x" * 8001)
            self.assertNotIsInstance(raised.exception, ACECapacityError)
            learner = ACELearner(ACEConfig(max_bullets=1), None, None, None, temp)
            with self.assertRaises(ACEError) as raised:
                learner._check_playbook(Playbook((Bullet("one", "rules", "a"), Bullet("two", "rules", "b"))))
            self.assertNotIsInstance(raised.exception, ACECapacityError)

    def test_explicit_capacity_rejection_rolls_back_counter_growth_atomically(self):
        before = Playbook((Bullet("one", "rules", "retain all text", helpful=9),))
        cap = len(before.render().encode())
        model = ScriptedModel([{"operations": []}, {"operations": []}])
        with tempfile.TemporaryDirectory() as temp:
            learner = ACELearner(ACEConfig(capacity_policy="reject_update", max_playbook_bytes=cap),
                                 model, None, None, temp)
            result = learner._update(Path(temp), "task", {},
                                     reflection([{"id": "one", "label": "helpful"}]), before)
            self.assertEqual(result, before)
            self.assertEqual(result.bullets[0].helpful, 9)
            self.assertEqual(learner._calls, 2)
            audit = json.loads((Path(temp) / "update_outcome.json").read_text())
            self.assertEqual(audit["outcome"], "rejected_capacity")
            self.assertEqual(audit["before_digest"], audit["after_digest"])
            self.assertEqual(audit["before_playbook"], before.to_dict())
            self.assertEqual(audit["tagged_playbook"]["bullets"][0]["helpful"], 10)
            self.assertEqual([a["actual_rendered_bytes"] for a in audit["attempts"]], [cap + 1] * 2)
            self.assertEqual([a["excess_rendered_bytes"] for a in audit["attempts"]], [1, 1])
            for attempt in audit["attempts"]:
                error = json.loads((Path(temp) / attempt["error_file"]).read_text())
                self.assertEqual(error["error_class"], "ACECapacityError")
                self.assertEqual(error["candidate_digest"], attempt["candidate_digest"])

    def test_mixed_or_transport_or_per_bullet_errors_are_never_capacity_rejections(self):
        before = Playbook((Bullet("one", "rules", "retain"),))
        oversize = add("more")
        invalid = [{"operations": [{"op": "remove", "id": "absent"}]}, "invalid JSON",
                   add("x" * 8001)]
        for bad in invalid:
            for responses in ([bad, oversize], [oversize, bad]):
                with self.subTest(responses=responses), tempfile.TemporaryDirectory() as temp:
                    learner = ACELearner(ACEConfig(capacity_policy="reject_update",
                        max_playbook_bytes=len(before.render().encode())),
                        ScriptedModel(responses), None, None, temp)
                    with self.assertRaises(ACEError):
                        learner._update(Path(temp), "task", {}, reflection(), before)
                    self.assertFalse((Path(temp) / "update_outcome.json").exists())
                    self.assertEqual(learner._calls, 2)
        with tempfile.TemporaryDirectory() as temp:
            learner = ACELearner(ACEConfig(capacity_policy="reject_update",
                max_playbook_bytes=len(before.render().encode())),
                ScriptedModel([oversize, RuntimeError("transport")]), None, None, temp)
            with self.assertRaises(RuntimeError):
                learner._update(Path(temp), "task", {}, reflection(), before)
            self.assertFalse((Path(temp) / "update_outcome.json").exists())

    def test_repaired_second_candidate_is_accepted_with_reject_policy(self):
        before = Playbook((Bullet("one", "rules", "retain", helpful=9),))
        model = ScriptedModel([add("too large"), {"operations": [{"op": "update", "id": "one", "content": "ok"}]}])
        with tempfile.TemporaryDirectory() as temp:
            learner = ACELearner(ACEConfig(capacity_policy="reject_update",
                max_playbook_bytes=len(before.render().encode())), model, None, None, temp)
            result = learner._update(Path(temp), "task", {}, reflection([{"id": "one", "label": "helpful"}]), before)
            self.assertEqual(result.bullets[0].helpful, 10)
            self.assertEqual(result.bullets[0].content, "ok")
            self.assertEqual(learner._calls, 2)
            self.assertEqual(json.loads((Path(temp) / "update_outcome.json").read_text())["outcome"], "accepted")

    def test_whole_rewrite_has_the_same_explicit_atomic_capacity_policy(self):
        before = Playbook((Bullet("one", "rules", "retain", helpful=9),))
        candidate = {"bullets": [{"id": "one", "section": "rules", "content": "much longer content"}]}
        with tempfile.TemporaryDirectory() as temp:
            learner = ACELearner(ACEConfig(capacity_policy="reject_update", whole_rewrite=True,
                max_playbook_bytes=len(before.render().encode())),
                ScriptedModel([candidate, candidate]), None, None, temp)
            self.assertEqual(learner._update(Path(temp), "task", {}, reflection(), before), before)
            audit = json.loads((Path(temp) / "update_outcome.json").read_text())
            self.assertTrue(audit["whole_rewrite"])
            self.assertEqual(audit["outcome"], "rejected_capacity")

    def test_rejected_items_have_distinct_status_counts_and_replay_without_calls(self):
        cap = len(Playbook((Bullet("b000001", "rules", "safe"),)).render().encode())
        config = ACEConfig(epochs=1, without_reflection=True, capacity_policy="reject_update",
                           max_playbook_bytes=cap)
        model = ScriptedModel([add("safe"), add("too large"), add("too large"), {"operations": []}])
        examples = [{"q": "first"}, {"q": "rejected"}, {"q": "after rejection"}]
        generated = []
        def generate(example, playbook):
            generated.append(playbook)
            return {"feedback": "training only"}
        with tempfile.TemporaryDirectory() as temp:
            result = ACELearner(config, model, generate, lambda p: float(bool(p.bullets)), temp).run(examples, "task")
            self.assertEqual(result.history[0]["item_failures"], 0)
            self.assertEqual(result.history[0]["item_capacity_rejections"], 1)
            self.assertEqual(result.llm_calls, 4)
            self.assertEqual(generated[1], generated[2])
            item = Path(temp) / "epoch_001/item_00001"
            record = json.loads((item / "record.json").read_text())
            self.assertEqual(record["status"], "rejected_capacity")
            self.assertEqual(record["before_digest"], record["after_digest"])
            empty_model = ScriptedModel([])
            replay = ACELearner(config, empty_model, lambda *a: self.fail("cached generator"),
                lambda *a: self.fail("cached validation"), temp).run(examples, "task", resume=True)
            self.assertEqual(result, replay)
            self.assertEqual(empty_model.requests, [])
            audit = json.loads((item / "update_outcome.json").read_text())
            audit["attempts"][0]["actual_rendered_bytes"] += 1
            (item / "update_outcome.json").write_text(json.dumps(audit))
            with self.assertRaises(ACEError):
                ACELearner(config, ScriptedModel([]), None, None, temp).run(examples, "task", resume=True)

    def test_rejection_replay_rebuilds_feedback_and_reflector_without_model_calls(self):
        cap = len(Playbook((Bullet("b000001", "rules", "safe"),)).render().encode())
        config = ACEConfig(epochs=1, capacity_policy="reject_update", max_playbook_bytes=cap)
        responses = [reflection(), add("safe"), "invalid JSON",
                     reflection([{"id": "b000001", "label": "helpful"}]),
                     add("too large"), add("too large")]
        examples = [{"q": "first"}, {"q": "rejected"}]
        with tempfile.TemporaryDirectory() as temp:
            result = ACELearner(config, ScriptedModel(responses), lambda *a: {},
                                lambda p: float(bool(p.bullets)), temp).run(examples, "task")
            self.assertEqual(result.history[0]["item_capacity_rejections"], 1)
            empty_model = ScriptedModel([])
            self.assertEqual(result, ACELearner(config, empty_model, None, None, temp).run(examples, "task", resume=True))
            self.assertEqual(empty_model.requests, [])
            item = Path(temp) / "epoch_001/item_00001"
            audit_path = item / "update_outcome.json"
            saved_audit = audit_path.read_text()
            audit = json.loads(saved_audit)
            audit["tagged_playbook"]["bullets"][0]["helpful"] += 1
            audit_path.write_text(json.dumps(audit))
            with self.assertRaisesRegex(ACEError, "feedback differs"):
                ACELearner(config, empty_model, None, None, temp).run(examples, "task", resume=True)
            audit_path.write_text(saved_audit)
            reflector = item / "reflector_02.json"
            reflector.unlink()
            with self.assertRaisesRegex(ACEError, "Missing cached response"):
                ACELearner(config, empty_model, None, None, temp).run(examples, "task", resume=True)
            self.assertEqual(empty_model.requests, [])

    def test_old_failed_record_is_not_reclassified_and_missing_rejection_evidence_is_rejected(self):
        config = ACEConfig(epochs=1, without_reflection=True, capacity_policy="reject_update")
        with tempfile.TemporaryDirectory() as temp:
            learner = ACELearner(config, ScriptedModel(["bad", "bad"]), lambda *a: {}, lambda *a: 0, temp)
            result = learner.run([{"q": "train"}], "task")
            path = Path(temp) / "epoch_001/item_00000/record.json"
            record = json.loads(path.read_text())
            self.assertEqual(record["status"], "failed")
            self.assertEqual(result.history[0]["item_capacity_rejections"], 0)
            replay = ACELearner(config, ScriptedModel([]), None, None, temp).run([{"q": "train"}], "task", resume=True)
            self.assertEqual(replay.history[0]["item_failures"], 1)
            record.update(status="rejected_capacity", capacity_policy="reject_update",
                          after_digest=record["before_digest"], update_outcome="update_outcome.json")
            path.write_text(json.dumps(record))
            with self.assertRaises((ACEError, FileNotFoundError)):
                ACELearner(config, ScriptedModel([]), None, None, temp).run([{"q": "train"}], "task", resume=True)

    def test_saved_formal_v2_train_capacity_payloads_replay_without_a_model(self):
        root = Path(__file__).resolve().parents[1] / "runs/local_qwen3_formal_v2/finer_ace/learning/epoch_002"
        if not root.is_dir():
            self.skipTest("Saved train-only formal v2 failure evidence is unavailable")
        for item, expected in (("item_00005", 12132), ("item_00011", 12005)):
            source = root / item
            record = json.loads((source / "record.json").read_text())
            before = Playbook.from_dict(record["playbook"])
            rollout = json.loads((source / "generator.json").read_text())["rollout"]
            reflected = json.loads(json.loads((source / "reflector_01.json").read_text())["response"])
            responses = [json.loads((source / f"curator_{i:02d}.json").read_text())["response"] for i in (1, 2)]
            self.assertEqual(responses[0], responses[1])
            with self.subTest(item=item), tempfile.TemporaryDirectory() as temp:
                learner = ACELearner(ACEConfig(capacity_policy="reject_update", max_playbook_bytes=12000),
                    ScriptedModel(responses), None, None, temp)
                self.assertEqual(learner._update(Path(temp), "train-only capacity replay", rollout, reflected, before), before)
                audit = json.loads((Path(temp) / "update_outcome.json").read_text())
                self.assertEqual([a["actual_rendered_bytes"] for a in audit["attempts"]], [expected] * 2)
                self.assertEqual([a["limit_rendered_bytes"] for a in audit["attempts"]], [12000] * 2)
                self.assertEqual(audit["outcome"], "rejected_capacity")

    def test_whole_rewrite_obeys_same_rendered_budget_and_reports_specific_failure(self):
        before = Playbook((Bullet("one", "rules", "old rule"),))
        limit = len(before.render().encode("utf-8"))
        model = ScriptedModel([{"bullets": [{"id": "one", "section": "rules", "content": "x" * limit}]},
                               {"bullets": [{"id": "one", "section": "rules", "content": "short"}]}])
        with tempfile.TemporaryDirectory() as temp:
            learner = ACELearner(ACEConfig(whole_rewrite=True, max_playbook_bytes=limit),
                                 model, None, None, temp)
            result = learner._update(Path(temp), "task", {}, reflection(), before)
            self.assertEqual(result.bullets[0].id, "one")
            self.assertEqual(result.bullets[0].content, "short")
            self.assertEqual(json.loads(model.requests[0][1][1]["content"])
                             ["playbook_constraints"]["max_rendered_bytes"], limit)
            self.assertIn("excess=", json.loads(model.requests[1][1][-1]["content"])["error"])

    def test_budget_stop_preserves_initial_validated_baseline(self):
        model = ScriptedModel([reflection()])
        with tempfile.TemporaryDirectory() as temp:
            result = ACELearner(ACEConfig(epochs=3, max_llm_calls=1), model,
                lambda e, p: {"feedback": "train"}, lambda p: .3, temp).run([{"q": "a"}], "task")
            self.assertEqual(result.stop_reason, "budget_or_adapter_stop")
            self.assertEqual(result.best_epoch, 0)
            self.assertEqual(result.playbook.bullets, ())
            self.assertEqual(result.llm_calls, 1)

    def test_resume_does_not_repeat_completed_callbacks(self):
        config = ACEConfig(epochs=1, without_reflection=True)
        with tempfile.TemporaryDirectory() as temp:
            initial = ACELearner(config, ScriptedModel([add("rule")]),
                lambda e, p: {"feedback": "train"}, lambda p: float(bool(p.bullets)), temp
            ).run([{"q": "a"}], "task")

            def forbidden(*args, **kwargs):
                self.fail("Resume repeated a completed callback")

            result = ACELearner(config, forbidden, forbidden, forbidden, temp).run(
                [{"q": "a"}], "task", resume=True)
            self.assertEqual(result.playbook, initial.playbook)
            self.assertEqual((result.llm_calls, result.generator_calls), (1, 1))
            with self.assertRaises(ACEError):
                ACELearner(config, forbidden, forbidden, forbidden, temp).run([{"q": "different"}], "task", resume=True)

    def test_resume_interrupted_epoch_replays_finished_examples_and_stages(self):
        model = ScriptedModel([add("one"), KeyboardInterrupt()])
        generated = []

        def generate(example, playbook):
            generated.append(example["q"])
            return {"feedback": "train"}

        config = ACEConfig(epochs=1, without_reflection=True)
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(KeyboardInterrupt):
                ACELearner(config, model, generate, lambda p: float(bool(p.bullets)), temp).run(
                    [{"q": "a"}, {"q": "b"}], "task")
            result = ACELearner(config, ScriptedModel([add("two")]), generate,
                lambda p: float(bool(p.bullets)), temp).run([{"q": "a"}, {"q": "b"}], "task", resume=True)
            self.assertEqual(generated, ["a", "b"])
            self.assertEqual([b.content for b in result.playbook.bullets], ["one", "two"])

    def test_validation_must_be_scalar_and_no_validation_answer_enters_prompts(self):
        model = ScriptedModel([add("rule")])
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(ACEError):
                ACELearner(ACEConfig(epochs=1), model, lambda e, p: {},
                    lambda p: {"score": 1, "answer": "VAL_SECRET"}, temp).run([{"q": "a"}], "task")
            self.assertEqual(model.requests, [])
            self.assertFalse((Path(temp) / "baseline/validation.json").exists())

    def test_no_improvement_stops_by_patience_and_retains_baseline(self):
        model = ScriptedModel([{"operations": []}, {"operations": []}])
        with tempfile.TemporaryDirectory() as temp:
            result = ACELearner(ACEConfig(epochs=5, patience=2, without_reflection=True), model,
                lambda e, p: {"feedback": "train"}, lambda p: .5, temp).run([{"q": "a"}], "task")
            self.assertEqual(result.stop_reason, "validation_patience")
            self.assertEqual(len(result.history), 2)
            self.assertEqual(result.best_epoch, 0)


if __name__ == "__main__":
    unittest.main()
