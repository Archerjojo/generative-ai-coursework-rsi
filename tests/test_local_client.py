"""Local adapter checks use synthetic server replies; no GPU or final test data."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import requests

from rsi.client import BudgetExceeded, ProviderError, UsageLedger
from rsi.local_client import LocalChatClient, LocalClientConfig, LocalUsageLedger


class Response:
    def __init__(self, body, status=200):
        self.body, self.status_code = body, status

    def json(self):
        return self.body


class Session:
    def __init__(self, *, reason="stop", prompt_tokens=10, model="qwen-local", error=None, answer="OK"):
        self.reason, self.prompt_tokens, self.model = reason, prompt_tokens, model
        self.error, self.calls = error, []
        self.answer = answer

    def post(self, url, **kwargs):
        self.calls.append((url, kwargs))
        if url.endswith("/tokenize"):
            return Response({"count": 10})
        if self.error:
            raise self.error
        return Response({"model": self.model, "id": "synthetic-local-request", "choices": [{
            "message": {"content": self.answer}, "finish_reason": self.reason}],
            "usage": {"prompt_tokens": self.prompt_tokens, "completion_tokens": 2,
                      "total_tokens": self.prompt_tokens + 2}})


class LocalClientTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.cfg = LocalClientConfig(base_url="http://127.0.0.1:8013/v1", model="qwen-local",
            model_path=str(self.root), model_revision="pinned-test-revision",
            ledger_file=str(self.root / "local.sqlite3"), context_limit_tokens=100,
            max_output_tokens=20, max_requests=3)
        self.ledger = LocalUsageLedger(self.cfg.ledger_file, self.cfg.max_requests)
        self.messages = [{"role": "user", "content": "hi"}]

    def tearDown(self):
        self.tmp.cleanup()

    def test_no_credentials_proxy_or_redirect_and_cache_avoids_server(self):
        session = Session()
        client = LocalChatClient(self.cfg, self.ledger, session=session)
        for _ in range(2):
            self.assertEqual(client.complete("qwen-local", self.messages), "OK")
        self.assertTrue(client.last_metadata["cache_hit"])
        self.assertEqual(len(session.calls), 2)
        self.assertFalse(session.trust_env)
        self.assertEqual(session.calls[0][0], "http://127.0.0.1:8013/tokenize")
        self.assertEqual(session.calls[1][0], "http://127.0.0.1:8013/v1/chat/completions")
        for _, kwargs in session.calls:
            self.assertNotIn("headers", kwargs)
            self.assertFalse(kwargs["allow_redirects"])
        payload = session.calls[1][1]["json"]
        self.assertEqual(payload["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(payload["temperature"], 0)
        summary = self.ledger.summary()
        self.assertEqual(summary["accounted_cost"], 0)
        self.assertEqual(summary["token_usage"]["total_tokens"], 12)
        self.assertEqual(summary["requests"], 1)

    def test_remote_endpoints_and_ambiguous_names_are_rejected(self):
        for url in ("https://example.com/v1", "http://localhost:8013/v1",
                    "http://192.168.0.1:8013/v1", "http://127.0.0.1/v1",
                    "http://user:pass@127.0.0.1:8013/v1",
                    "http://127.0.0.1:8013/v1?api_key=x"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                replace(self.cfg, base_url=url)
        self.assertEqual(replace(self.cfg, base_url="http://[::1]:8013/v1").model, "qwen-local")

    def test_qwen_final_suffix_keeps_raw_usage_and_parses_cache_identically(self):
        raw = "discarded code</think>\nfinal code\n"
        cfg = replace(self.cfg, answer_parser="qwen_final_suffix_v1")
        session = Session(answer=raw)
        client = LocalChatClient(cfg, self.ledger, session=session)
        self.assertEqual(client.complete(cfg.model, self.messages), "final code")
        self.assertEqual(client.last_metadata["think_close_count"], 1)
        self.assertEqual(client.complete(cfg.model, self.messages), "final code")
        self.assertTrue(client.last_metadata["cache_hit"])
        self.assertEqual(len(session.calls), 2)
        self.assertEqual(self.ledger.summary()["token_usage"]["completion_tokens"], 2)
        with self.ledger.connect() as db:
            saved = db.execute('SELECT response FROM requests').fetchone()[0]
        import json
        self.assertEqual(json.loads(saved)["text"], raw)

    def test_suffix_policy_uses_last_boundary_and_rejects_incomplete_output(self):
        client = LocalChatClient(replace(self.cfg, answer_parser="qwen_final_suffix_v1"), self.ledger)
        for raw, expected in (("plain", "plain"), ("<think>reason</think>answer", "answer"),
                              ("first</think>middle</think>last", "last")):
            self.assertEqual(client._answer(raw), expected)
        for raw in ("<think>unfinished", "reason</think>  ", "reason</think><think>unfinished"):
            with self.assertRaises(ProviderError): client._answer(raw)
        with self.assertRaises(ValueError): replace(self.cfg, answer_parser="unknown")

    def test_malformed_eos_response_is_accounted_and_not_generated_again(self):
        import json
        cfg = replace(self.cfg, answer_parser="qwen_final_suffix_v1")
        raw = "```python\nprint('do not salvage pre-boundary code')\n```\n</think>\n"
        session = Session(answer=raw)
        client = LocalChatClient(cfg, self.ledger, session=session)
        with self.assertRaisesRegex(ProviderError, "raw response and usage saved"):
            client.complete(cfg.model, self.messages)
        self.assertFalse(client.last_metadata["output_usable"])
        self.assertEqual(client.last_metadata["usage"]["total_tokens"], 12)
        with self.assertRaisesRegex(ProviderError, "Missing usable final answer"):
            client.complete(cfg.model, self.messages)
        self.assertTrue(client.last_metadata["cache_hit"])
        self.assertEqual(len(session.calls), 2)
        summary = self.ledger.summary()
        self.assertEqual(summary["by_status"]["complete"]["requests"], 1)
        self.assertNotIn("uncertain", summary["by_status"])
        self.assertEqual(summary["token_usage"]["total_tokens"], 12)
        with self.ledger.connect() as db:
            saved = json.loads(db.execute("SELECT response FROM requests").fetchone()[0])
        self.assertEqual(saved["text"], raw)
        self.assertFalse(saved["metadata"]["output_usable"])

    def test_suppression_protocol_is_explicit_and_changes_cache_identity(self):
        session = Session()
        for protocol in ("native_nonthinking_v1", "suppress_think_tokens_v1"):
            cfg = replace(self.cfg, generation_protocol=protocol)
            client = LocalChatClient(cfg, self.ledger, session=session)
            self.assertEqual(client.complete(cfg.model, self.messages), "OK")
            self.assertFalse(client.last_metadata["cache_hit"])
        self.assertEqual(len(session.calls), 4)
        self.assertNotIn("generation_protocol", session.calls[1][1]["json"])
        self.assertEqual(session.calls[3][1]["json"]["generation_protocol"], "suppress_think_tokens_v1")
        for changes in ({"generation_protocol": "unknown"},
                        {"generation_protocol": "suppress_think_tokens_v1", "enable_thinking": True},
                        {"generation_protocol": "suppress_think_tokens_v1", "answer_parser": "qwen_final_suffix_v1"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(self.cfg, **changes)

    def test_empty_eos_text_retains_complete_usage_and_blocks_repeated_generation(self):
        session = Session(answer=" \n")
        client = LocalChatClient(self.cfg, self.ledger, session=session)
        for _ in range(2):
            with self.assertRaises(ProviderError):
                client.complete(self.cfg.model, self.messages)
        self.assertEqual(len(session.calls), 2)
        self.assertEqual(self.ledger.summary()["token_usage"]["total_tokens"], 12)
        self.assertFalse(client.last_metadata["output_usable"])

    def test_parser_policy_changes_cache_identity_and_strict_rejects_tags(self):
        session = Session()
        for policy in ("strict_nonthinking_v1", "qwen_final_suffix_v1"):
            client = LocalChatClient(replace(self.cfg, answer_parser=policy), self.ledger, session=session)
            self.assertEqual(client.complete(self.cfg.model, self.messages), "OK")
            self.assertFalse(client.last_metadata["cache_hit"])
        self.assertEqual(len(session.calls), 4)
        with self.assertRaises(ProviderError):
            LocalChatClient(self.cfg,self.ledger)._answer("text</think>answer")

    def test_context_overflow_does_not_reserve_or_generate(self):
        session = Session()
        client = LocalChatClient(replace(self.cfg, context_limit_tokens=25),
                                 self.ledger, session=session)
        with self.assertRaisesRegex(ProviderError, "context overflow"):
            client.complete("qwen-local", self.messages)
        self.assertEqual(len(session.calls), 1)
        self.assertEqual(self.ledger.summary()["requests"], 0)

    def test_truncated_output_is_saved_but_never_usable_as_a_cache_hit(self):
        session = Session(reason="length")
        client = LocalChatClient(self.cfg, self.ledger, session=session)
        for _ in range(2):
            with self.assertRaisesRegex(ProviderError, "finish normally"):
                client.complete("qwen-local", self.messages)
        self.assertEqual(len(session.calls), 2)
        self.assertEqual(self.ledger.summary()["by_status"]["complete"]["requests"], 1)

    def test_unknown_model_and_changed_server_usage_are_rejected(self):
        session = Session(prompt_tokens=11)
        client = LocalChatClient(self.cfg, self.ledger, session=session)
        with self.assertRaises(ValueError):
            client.complete("different-local-model", self.messages)
        self.assertEqual(session.calls, [])
        with self.assertRaisesRegex(ProviderError, "generation failed"):
            client.complete("qwen-local", self.messages)
        self.assertEqual(self.ledger.summary()["by_status"]["uncertain"]["requests"], 1)
        self.assertIsNone(self.ledger.cached("invalid"))

    def test_uncertain_failure_has_no_retry_and_request_ceiling_is_durable(self):
        config = replace(self.cfg, max_requests=1)
        session = Session(error=requests.Timeout("synthetic timeout"))
        client = LocalChatClient(config, self.ledger, session=session)
        with self.assertRaisesRegex(ProviderError, "no automatic retry"):
            client.complete("qwen-local", self.messages)
        with self.assertRaises(BudgetExceeded):
            client.complete("qwen-local", self.messages)
        self.assertEqual(len([url for url, _ in session.calls if url.endswith("/chat/completions")]), 1)

    def test_local_ledger_is_distinct_from_paid_or_unknown_price_ledger(self):
        path = self.root / "relay.sqlite3"
        old = UsageLedger(path, 10)
        before = path.read_bytes()
        with self.assertRaisesRegex(ValueError, "own LocalUsageLedger"):
            LocalChatClient(self.cfg, old)
        with self.assertRaisesRegex(ValueError, "not a marked local"):
            LocalUsageLedger(path, 1)
        self.assertEqual(path.read_bytes(), before)

    def test_model_revision_is_part_of_cache_identity(self):
        session = Session()
        for revision in ("revision-one", "revision-two"):
            client = LocalChatClient(replace(self.cfg, model_revision=revision), self.ledger, session=session)
            self.assertEqual(client.complete("qwen-local", self.messages), "OK")
            self.assertFalse(client.last_metadata["cache_hit"])
        self.assertEqual(len(session.calls), 4)

    def test_invalid_usage_shape_and_server_model_do_not_persist_usable_answers(self):
        session = Session(model="different-model")
        client = LocalChatClient(self.cfg, self.ledger, session=session)
        with self.assertRaisesRegex(ProviderError, "generation failed"):
            client.complete("qwen-local", self.messages)
        self.assertEqual(self.ledger.summary()["by_status"]["uncertain"]["requests"], 1)

    def test_local_tokenizer_can_preflight_without_tokenize_endpoint(self):
        class Tokenizer:
            def apply_chat_template(inner_self, messages, **kwargs):
                self.assertFalse(kwargs["enable_thinking"])
                self.assertTrue(kwargs["tokenize"])
                self.assertTrue(kwargs["add_generation_prompt"])
                return list(range(10))
        session = Session()
        client = LocalChatClient(self.cfg, self.ledger, tokenizer=Tokenizer(), session=session)
        self.assertEqual(client.complete("qwen-local", self.messages), "OK")
        self.assertEqual(len(session.calls), 1)


if __name__ == "__main__":
    unittest.main()
