import tempfile
import threading
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import requests
from rsi.client import BudgetExceeded, ChatClient, ClientConfig, Ledger, ProviderError, UsageLedger, load_credential


class Response:
    def __init__(self, status=200, reason="stop"):
        self.status_code, self.reason = status, reason

    def json(self):
        return {"model": "test-model", "choices": [{"message": {"content": "OK"}, "finish_reason": self.reason}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2}}


class Session:
    def __init__(self, response=None, error=None):
        self.response, self.error, self.calls = response or Response(), error, []

    def post(self, url, **kwargs):
        self.calls.append((url, kwargs))
        if self.error:
            raise self.error
        return self.response


class ClientTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.key = self.root / "external-secret"
        self.key.write_text("heading\nother-provider-secret\ntest-secret-for-third-line\n")
        self.cfg = ClientConfig(base_url="https://example.test/v1", model="test-model",
             credential_file=str(self.key), input_price_per_million=2,
             output_price_per_million=8, budget=1, credential_line=3)
        self.ledger = Ledger(self.root / "budget.sqlite3", 1, 20)

    def tearDown(self):
        self.tmp.cleanup()

    def test_key_line_cache_usage_and_payload(self):
        session = Session()
        client = ChatClient(self.cfg, self.ledger, session=session)
        messages = [{"role": "user", "content": "hi"}]
        self.assertEqual(client.complete("test-model", messages), "OK")
        self.assertEqual(client.complete("test-model", messages), "OK")
        self.assertEqual(len(session.calls), 1)
        url, args = session.calls[0]
        self.assertEqual(args["headers"]["Authorization"], "Bearer test-secret-for-third-line")
        self.assertFalse(args["allow_redirects"])
        self.assertNotIn("temperature", args["json"])
        self.assertIn("max_completion_tokens", args["json"])
        self.assertAlmostEqual(self.ledger.summary()["accounted_cost"], 0.000036)
        self.assertNotIn(b"test-secret-for-third-line", (self.root / "budget.sqlite3").read_bytes())

    def test_atomic_budget_across_connections(self):
        path = self.root / "shared.sqlite3"
        ledger = Ledger(path, 0.10, 100)
        accepted = []
        def reserve():
            try:
                Ledger(path, 0.10, 100).reserve("key", 0.06, {})
                accepted.append(True)
            except BudgetExceeded:
                accepted.append(False)
        threads = [threading.Thread(target=reserve) for _ in range(2)]
        for thread in threads: thread.start()
        for thread in threads: thread.join()
        self.assertEqual(sorted(accepted), [False, True])
        self.assertAlmostEqual(ledger.summary()["accounted_cost"], 0.06)

    def test_transport_uncertainty_does_not_retry_or_refund(self):
        session = Session(error=requests.Timeout("do not expose this exception body"))
        client = ChatClient(self.cfg, self.ledger, session=session)
        with self.assertRaisesRegex(ProviderError, "Transport failure"):
            client.complete("test-model", [{"role": "user", "content": "hi"}])
        summary = self.ledger.summary()
        self.assertEqual(len(session.calls), 1)
        self.assertGreater(summary["accounted_cost"], 0)
        self.assertEqual(summary["by_status"]["uncertain"]["requests"], 1)

    def test_budget_cannot_be_raised_by_reopening(self):
        self.ledger.reserve("x", 0.9, {})
        reopened = Ledger(self.ledger.path, 10, 500)
        with self.assertRaises(BudgetExceeded):
            reopened.reserve("y", 0.2, {})
        with self.assertRaises(ValueError):
            Ledger(self.ledger.path, 10, 500, "USD")

    def test_unpriced_probe_reserves_the_ceiling(self):
        request = self.ledger.reserve("probe", 1, {})
        self.ledger.finish_unpriced(request, {"answer": "OK"})
        with self.assertRaises(BudgetExceeded):
            self.ledger.reserve("bulk", 0.01, {})
        self.assertEqual(self.ledger.summary()["by_status"]["unpriced"]["requests"], 1)

    def test_truncation_never_becomes_a_valid_cache_hit(self):
        session = Session(Response(reason="length"))
        client = ChatClient(self.cfg, self.ledger, session=session)
        for _ in range(2):
            with self.assertRaises(ProviderError):
                client.complete("test-model", [{"role": "user", "content": "hi"}])
        self.assertEqual(len(session.calls), 1)

    def test_unconfigured_model_is_not_sent(self):
        session = Session()
        client = ChatClient(self.cfg, self.ledger, session=session)
        with self.assertRaisesRegex(ValueError, "Unconfigured model"):
            client.complete("different-model", [])
        self.assertEqual(len(session.calls), 0)

    def test_bad_key_line_is_rejected_locally(self):
        self.key.write_text('heading\nother\n"quoted-secret"\n')
        with self.assertRaises(ValueError):
            load_credential(self.key, 3)

    def test_usage_overrun_halts_paid_requests_and_is_not_a_cache_hit(self):
        class Overrun(Response):
            def json(self):
                result = super().json()
                result["usage"]["prompt_tokens"] = 100_000
                return result
        session = Session(Overrun())
        client = ChatClient(self.cfg, self.ledger, session=session)
        for _ in range(2):
            with self.assertRaises(ProviderError):
                client.complete("test-model", [{"role": "user", "content": "hi"}])
        with self.assertRaises(BudgetExceeded):
            client.complete("test-model", [{"role": "user", "content": "different"}])
        self.assertEqual(len(session.calls), 1)
        self.assertTrue(self.ledger.summary()["halt_reason"])

    def test_tightening_limits_persists_and_affects_old_instances(self):
        self.ledger.tighten(0.01, 1)
        reopened = Ledger(self.ledger.path, 10, 500)
        with self.assertRaises(BudgetExceeded): self.ledger.reserve("x", 0.02, {})
        with self.assertRaises(BudgetExceeded): reopened.reserve("x", 0.02, {})
        self.assertEqual(reopened.summary()["budget"], 0.01)

    def test_client_enforces_its_own_limits_on_a_wider_ledger(self):
        ChatClient(replace(self.cfg, budget=0.01, max_requests=1), self.ledger, session=Session())
        self.assertEqual(self.ledger.summary()["budget"], 0.01)
        self.assertEqual(self.ledger.summary()["max_requests"], 1)

    def test_unpriced_mode_is_explicit_and_uses_a_separate_ledger(self):
        with self.assertRaisesRegex(ValueError, "Known prices/budget required"):
            replace(self.cfg, input_price_per_million=None, output_price_per_million=None)
        with self.assertRaisesRegex(ValueError, "leave prices and monetary budget null"):
            replace(self.cfg, allow_unpriced_calls=True)
        config = replace(self.cfg, allow_unpriced_calls=True, budget=None,
                         input_price_per_million=None, output_price_per_million=None)
        usage_ledger = UsageLedger(self.root / "usage.sqlite3", 20)
        with self.assertRaisesRegex(ValueError, "separate explicitly marked usage ledger"):
            ChatClient(config, self.ledger, session=Session())
        with self.assertRaisesRegex(ValueError, "separate explicitly marked usage ledger"):
            ChatClient(self.cfg, usage_ledger, session=Session())

    def test_unpriced_usage_and_cache_never_report_zero_money(self):
        class UsageResponse(Response):
            def json(self):
                result = super().json()
                result["usage"] = {"prompt_tokens": 10, "completion_tokens": 2,
                                   "total_tokens": 12, "cost": 0.123}
                return result
        config = replace(self.cfg, allow_unpriced_calls=True, budget=None,
                         input_price_per_million=None, output_price_per_million=None,
                         max_requests=1)
        usage_ledger = UsageLedger(self.root / "usage.sqlite3", 20)
        session = Session(UsageResponse())
        client = ChatClient(config, usage_ledger, session=session)
        messages = [{"role": "user", "content": "hi"}]
        self.assertEqual(client.complete("test-model", messages), "OK")
        self.assertEqual(client.complete("test-model", messages), "OK")
        self.assertTrue(client.last_metadata["cache_hit"])
        self.assertIsNone(client.last_metadata["nominal_cost"])
        self.assertIsNone(client.last_metadata["accounted_cost"])
        summary = usage_ledger.summary()
        self.assertEqual(summary["pricing_status"], "unknown")
        self.assertIsNone(summary["budget"])
        self.assertIsNone(summary["accounted_cost"])
        self.assertIsNone(summary["by_status"]["complete"]["accounted_cost"])
        self.assertEqual(summary["token_usage"], {"prompt_tokens": 10,
                         "completion_tokens": 2, "total_tokens": 12})
        self.assertEqual(summary["requests"], 1)
        with self.assertRaises(BudgetExceeded):
            client.complete("test-model", [{"role": "user", "content": "different"}])
        self.assertEqual(len(session.calls), 1)
        reopened = UsageLedger(usage_ledger.path, 100)
        self.assertEqual(reopened.summary()["max_requests"], 1)

    def test_unpriced_missing_usage_is_unknown_and_not_silently_summed_as_zero(self):
        cfg = replace(self.cfg, allow_unpriced_calls=True, budget=None,
                      input_price_per_million=None, output_price_per_million=None)
        ledger = UsageLedger(self.root / "missing-usage.sqlite3", 20)
        session = Session()  # This synthetic provider omits total_tokens.
        client = ChatClient(cfg, ledger, session=session)
        client.complete(cfg.model, [{"role": "user", "content": "first"}])
        summary = ledger.summary()
        self.assertEqual(summary["token_usage"], {"prompt_tokens": 10,
                         "completion_tokens": 2, "total_tokens": None})
        self.assertEqual(summary["missing_usage_requests"], 1)
        self.assertIn("completed_responses_only", summary["token_usage_scope"])
        class CompleteUsage(Response):
            def json(self):
                result = super().json()
                result["usage"]["total_tokens"] = 12
                return result
        session.response = CompleteUsage()
        client.complete(cfg.model, [{"role": "user", "content": "second"}])
        summary = ledger.summary()
        self.assertEqual(summary["token_usage"], {"prompt_tokens": 20,
                         "completion_tokens": 4, "total_tokens": None})
        self.assertEqual(summary["missing_usage_requests"], 1)
        self.assertEqual(summary["requests"], 2)

    def test_unpriced_uncertain_request_keeps_request_cap(self):
        config = replace(self.cfg, allow_unpriced_calls=True, budget=None,
                         input_price_per_million=None, output_price_per_million=None,
                         max_requests=1)
        usage_ledger = UsageLedger(self.root / "usage.sqlite3", 1)
        session = Session(error=requests.Timeout("synthetic timeout"))
        client = ChatClient(config, usage_ledger, session=session)
        with self.assertRaises(ProviderError):
            client.complete("test-model", [{"role": "user", "content": "hi"}])
        with self.assertRaises(BudgetExceeded):
            client.complete("test-model", [{"role": "user", "content": "different"}])
        summary = usage_ledger.summary()
        self.assertEqual(summary["by_status"]["uncertain"]["requests"], 1)
        self.assertIsNone(summary["by_status"]["uncertain"]["accounted_cost"])
        self.assertEqual(summary["token_usage"]["total_tokens"], 0)
        self.assertEqual(len(session.calls), 1)

    def test_measured_output_overage_requires_usage_only_opt_in(self):
        with self.assertRaisesRegex(ValueError, "usage-only"):
            replace(self.cfg, accept_unpriced_output_overage=True)
        class LongOutput(Response):
            def json(self):
                result = super().json()
                result["usage"]["completion_tokens"] = 3000
                return result
        cfg = replace(self.cfg, allow_unpriced_calls=True, budget=None,
                      input_price_per_million=None, output_price_per_million=None,
                      accept_unpriced_output_overage=True, connect_timeout_seconds=60)
        ledger = UsageLedger(self.root / "usage.sqlite3", 20)
        session = Session(LongOutput())
        client = ChatClient(cfg, ledger, session=session)
        messages = [{"role": "user", "content": "hi"}]
        self.assertEqual(client.complete(cfg.model, messages), "OK")
        self.assertTrue(client.last_metadata["requested_output_cap_exceeded"])
        self.assertTrue(client.last_metadata["output_overage_accepted"])
        self.assertEqual(client.complete(cfg.model, messages), "OK")
        self.assertEqual(len(session.calls), 1)
        self.assertEqual(session.calls[0][1]["timeout"], (60, 90))
        self.assertIsNone(ledger.summary()["halt_reason"])
        self.assertIsNone(ledger.summary()["accounted_cost"])
        self.assertEqual(ledger.summary()["token_usage"]["completion_tokens"], 3000)

    def test_output_acceptance_does_not_allow_input_or_local_limit_overruns(self):
        for usage, answer in [({"prompt_tokens": 100_000, "completion_tokens": 3000}, "OK"),
                              ({"prompt_tokens": 10, "completion_tokens": 20_000}, "OK"),
                              ({"prompt_tokens": 10, "completion_tokens": 3000}, "A" * 120)]:
            with self.subTest(usage=usage, length=len(answer)):
                class Overrun(Response):
                    def json(self):
                        result = super().json()
                        result["usage"] = usage
                        result["choices"][0]["message"]["content"] = answer
                        return result
                cfg = replace(self.cfg, allow_unpriced_calls=True, budget=None,
                              input_price_per_million=None, output_price_per_million=None,
                              accept_unpriced_output_overage=True, max_response_bytes=100)
                ledger = UsageLedger(self.root / (str(usage["prompt_tokens"]) + str(len(answer)) + '.sqlite3'), 20)
                client = ChatClient(cfg, ledger, session=Session(Overrun()))
                with self.assertRaisesRegex(ProviderError, "exceeded configured bound"):
                    client.complete(cfg.model, [{"role": "user", "content": "hi"}])
                self.assertTrue(ledger.summary()["halt_reason"])

    def test_legacy_output_violation_keeps_evidence_when_explicitly_reassessed(self):
        class Overrun(Response):
            def json(self):
                result = super().json()
                result["usage"]["completion_tokens"] = 3000
                return result
        cfg = replace(self.cfg, allow_unpriced_calls=True, budget=None,
                      input_price_per_million=None, output_price_per_million=None)
        ledger = UsageLedger(self.root / "legacy.sqlite3", 20)
        session = Session(Overrun())
        messages = [{"role": "user", "content": "hi"}]
        with self.assertRaises(ProviderError):
            ChatClient(cfg, ledger, session=session).complete(cfg.model, messages)
        with ledger.connect() as db:
            before = db.execute("SELECT response FROM requests").fetchone()[0]
        client = ChatClient(replace(cfg, accept_unpriced_output_overage=True), ledger, session=session)
        self.assertEqual(client.complete(cfg.model, messages), "OK")
        self.assertTrue(client.last_metadata["historical_reservation_exceeded"])
        with ledger.connect() as db:
            self.assertEqual(db.execute("SELECT response FROM requests").fetchone()[0], before)
        # Reading a reviewed cache never silently releases the old global hold.
        self.assertTrue(ledger.summary()["halt_reason"])
        self.assertEqual(len(session.calls), 1)

    def test_accepted_output_cache_obeys_current_policy_without_rewriting_evidence(self):
        class Overrun(Response):
            def json(self):
                result = super().json()
                result["usage"]["completion_tokens"] = 3000
                return result
        cfg = replace(self.cfg, allow_unpriced_calls=True, budget=None,
                      input_price_per_million=None, output_price_per_million=None,
                      accept_unpriced_output_overage=True)
        ledger = UsageLedger(self.root / "accepted-output.sqlite3", 20)
        session = Session(Overrun())
        messages = [{"role": "user", "content": "hi"}]
        client = ChatClient(cfg, ledger, session=session)
        self.assertEqual(client.complete(cfg.model, messages), "OK")
        self.assertFalse(client.last_metadata["reservation_exceeded"])
        with ledger.connect() as database:
            original_evidence = database.execute("SELECT response FROM requests").fetchone()[0]
        for tightened in (replace(cfg, accept_unpriced_output_overage=False),
                          replace(cfg, max_accepted_output_tokens=2500),
                          replace(cfg, max_response_bytes=1)):
            with self.subTest(config=tightened):
                with self.assertRaises(ProviderError):
                    ChatClient(tightened, ledger, session=session).complete(cfg.model, messages)
        with ledger.connect() as database:
            self.assertEqual(database.execute("SELECT response FROM requests").fetchone()[0], original_evidence)
        self.assertEqual(len(session.calls), 1)
        self.assertEqual(ledger.summary()["requests"], 1)
        self.assertIsNone(ledger.summary()["halt_reason"])

    def test_local_output_limit_applies_even_below_requested_token_cap(self):
        class LargeOutput(Response):
            def json(self):
                result = super().json()
                result["usage"]["completion_tokens"] = 18_000
                return result
        cfg = replace(self.cfg, allow_unpriced_calls=True, budget=None,
                      input_price_per_million=None, output_price_per_million=None,
                      accept_unpriced_output_overage=True, max_output_tokens=20_000)
        ledger = UsageLedger(self.root / "absolute-output.sqlite3", 20)
        session = Session(LargeOutput())
        client = ChatClient(cfg, ledger, session=session)
        messages = [{"role": "user", "content": "hi"}]
        with self.assertRaisesRegex(ProviderError, "exceeded configured bound"):
            client.complete(cfg.model, messages)
        self.assertFalse(client.last_metadata["requested_output_cap_exceeded"])
        self.assertTrue(client.last_metadata["local_output_token_limit_exceeded"])
        with self.assertRaises(ProviderError):
            client.complete(cfg.model, messages)
        self.assertEqual(ledger.summary()["token_usage"]["completion_tokens"], 18_000)
        self.assertTrue(ledger.summary()["halt_reason"])
        self.assertEqual(len(session.calls), 1)

    def test_output_acceptance_policy_rejects_noninteger_limits_and_nonboolean_opt_in(self):
        for field in ("max_accepted_output_tokens", "max_response_bytes"):
            for value in (0, -1, True, 1.5, float("inf"), float("nan")):
                with self.subTest(field=field, value=value):
                    with self.assertRaisesRegex(ValueError, "positive integers"):
                        replace(self.cfg, **{field: value})
        for value in ("false", 1, None):
            with self.subTest(opt_in=value):
                with self.assertRaisesRegex(ValueError, "explicit boolean"):
                    replace(self.cfg, accept_unpriced_output_overage=value)

    def test_parallel_workers_use_distinct_http_sessions(self):
        barrier = threading.Barrier(3)
        sessions, errors = [], []
        class WorkerSession(Session):
            def post(self, url, **kwargs):
                barrier.wait(timeout=5)
                return super().post(url, **kwargs)
        def create_session():
            session = WorkerSession()
            sessions.append(session)
            return session
        with patch("rsi.client.requests.Session", side_effect=create_session):
            client = ChatClient(self.cfg, self.ledger)
            def complete(index):
                try:
                    client.complete("test-model", [{"role": "user", "content": str(index)}])
                except Exception as exc:
                    errors.append(exc)
            threads = [threading.Thread(target=complete, args=(index,)) for index in range(3)]
            for thread in threads: thread.start()
            for thread in threads: thread.join(timeout=10)
        self.assertFalse(any(thread.is_alive() for thread in threads))
        self.assertEqual(errors, [])
        used_sessions = [session for session in sessions if session.calls]
        self.assertEqual(len(used_sessions), 3)
        self.assertTrue(all(len(session.calls) == 1 for session in used_sessions))
        self.assertTrue(all(session.trust_env is False for session in sessions))
        self.assertEqual(self.ledger.summary()["requests"], 3)

    def test_elapsed_seconds_survive_simulated_clock_jump(self):
        with patch("time.monotonic", return_value=9e15) as simulated_monotonic:
            class ClockJumpSession(Session):
                def post(self, url, **kwargs):
                    simulated_monotonic.return_value = -9e15
                    return super().post(url, **kwargs)
            client = ChatClient(self.cfg, self.ledger, session=ClockJumpSession())
            self.assertEqual(client.complete("test-model", [{"role": "user", "content": "hi"}]), "OK")
        self.assertGreaterEqual(client.last_metadata["seconds"], 0)
        self.assertLess(client.last_metadata["seconds"], 5)

    def test_parallel_completion_metadata_and_cache_hits_are_thread_local(self):
        barrier = threading.Barrier(3)
        results, errors = {}, []
        class TaggedResponse(Response):
            def __init__(self, index):
                super().__init__()
                self.index = index
            def json(self):
                body = super().json()
                body["model"] = f"route-{self.index}"
                body["usage"] = {"prompt_tokens": self.index + 10,
                                 "completion_tokens": 2, "total_tokens": self.index + 12}
                return body
        class TaggedSession(Session):
            def post(self, url, **kwargs):
                return TaggedResponse(int(kwargs["json"]["messages"][0]["content"]))
        client = ChatClient(self.cfg, self.ledger, session=TaggedSession())
        def complete(index):
            try:
                messages = [{"role": "user", "content": str(index)}]
                client.complete("test-model", messages)
                barrier.wait(timeout=5)
                fresh = dict(client.last_metadata)
                client.complete("test-model", messages)
                barrier.wait(timeout=5)
                results[index] = (fresh, dict(client.last_metadata))
            except Exception as exc:
                errors.append(exc)
        threads = [threading.Thread(target=complete, args=(index,)) for index in range(3)]
        for thread in threads: thread.start()
        for thread in threads: thread.join(timeout=10)
        self.assertFalse(any(thread.is_alive() for thread in threads))
        self.assertEqual(errors, [])
        self.assertEqual(len(results), 3)
        for index, (fresh, cached) in results.items():
            self.assertEqual(fresh["actual_model"], f"route-{index}")
            self.assertEqual(cached["actual_model"], f"route-{index}")
            self.assertEqual(fresh["usage"]["prompt_tokens"], index + 10)
            self.assertEqual(cached["usage"]["prompt_tokens"], index + 10)
            self.assertFalse(fresh["cache_hit"])
            self.assertTrue(cached["cache_hit"])
        self.assertEqual(client.last_metadata, {})
        self.assertEqual(self.ledger.summary()["requests"], 3)


if __name__ == "__main__":
    unittest.main()
