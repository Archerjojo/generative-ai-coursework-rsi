"""Credential-free client for a separately launched local model server.

The paid-provider client is deliberately unchanged. A local experiment uses its
own cache/ledger, verifies the chat-template token count before inference, and
never follows a redirect or retries an uncertain generation automatically.
"""
from __future__ import annotations

from dataclasses import dataclass
from contextlib import closing
import hashlib
import ipaddress
import math
from pathlib import Path
import sqlite3
import threading
from typing import Any
from urllib.parse import urlparse

import requests

from .client import ProviderError, UsageLedger
from .clock import monotonic
from .io import digest


@dataclass(frozen=True)
class LocalClientConfig:
    base_url: str
    model: str
    model_path: str
    model_revision: str
    ledger_file: str
    backend: str = "local_openai"
    context_limit_tokens: int = 16_384
    max_output_tokens: int = 2_048
    max_requests: int = 10_000
    timeout_seconds: float = 180.0
    connect_timeout_seconds: float = 5.0
    cache_namespace: str = "local-default"
    enable_thinking: bool = False
    temperature: float = 0.0
    top_p: float = 1.0
    seed: int = 42
    max_response_bytes: int = 131_072
    answer_parser: str = "strict_nonthinking_v1"
    generation_protocol: str = "native_nonthinking_v1"

    def __post_init__(self) -> None:
        parsed = urlparse(self.base_url)
        try:
            address = ipaddress.ip_address(parsed.hostname or "")
            port = parsed.port
        except ValueError:
            raise ValueError("Local API must use an explicit loopback IP address") from None
        if (self.backend != "local_openai" or parsed.scheme != "http"
                or not address.is_loopback or not port or parsed.username
                or parsed.password or parsed.query or parsed.fragment
                or parsed.path.rstrip("/") != "/v1"):
            raise ValueError("Local API must be an explicit HTTP loopback /v1 endpoint")
        if not all(isinstance(value, str) and value.strip() for value in (
                self.model, self.model_path, self.model_revision, self.ledger_file,
                self.cache_namespace)):
            raise ValueError("Local model, revision, ledger and namespace must be explicit")
        if not Path(self.model_path).is_dir():
            raise ValueError("Local model directory does not exist")
        if not Path(self.ledger_file).is_absolute():
            raise ValueError("Local ledger path must be absolute")
        if any(type(value) is not int or value <= 0 for value in (
                self.context_limit_tokens, self.max_output_tokens, self.max_requests,
                self.max_response_bytes)):
            raise ValueError("Local context, output, request and byte limits must be positive integers")
        if self.max_output_tokens >= self.context_limit_tokens:
            raise ValueError("Output cap must leave room for input tokens")
        if any(not math.isfinite(value) or value <= 0 for value in (
                self.timeout_seconds, self.connect_timeout_seconds)):
            raise ValueError("Local timeouts must be positive and finite")
        if type(self.enable_thinking) is not bool or type(self.seed) is not int:
            raise ValueError("Local thinking switch and seed must be explicit")
        if (not math.isfinite(self.temperature) or self.temperature < 0
                or not math.isfinite(self.top_p) or not 0 < self.top_p <= 1):
            raise ValueError("Invalid local sampling settings")
        if self.answer_parser not in {"strict_nonthinking_v1", "qwen_final_suffix_v1"}:
            raise ValueError("Unsupported local answer parser")
        if self.generation_protocol not in {"native_nonthinking_v1", "suppress_think_tokens_v1"}:
            raise ValueError("Unsupported local generation protocol")
        if self.generation_protocol == "suppress_think_tokens_v1" and (
                self.enable_thinking or self.answer_parser != "strict_nonthinking_v1"):
            raise ValueError("Suppressed thinking tokens require non-thinking mode and strict parsing")


class LocalUsageLedger(UsageLedger):
    """Separate local inference accounting, including cached token measurements."""

    def __init__(self, path: str | Path, max_requests: int):
        path = Path(path).resolve()
        if path.exists() and path.stat().st_size:
            # Check before Ledger can tighten limits or create tables in a
            # historical paid-provider database.
            with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
                tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                if "local_backend" not in tables:
                    raise ValueError("Existing database is not a marked local inference ledger")
                row = db.execute("SELECT backend FROM local_backend WHERE id=1").fetchone()
                if row != ("local_openai",):
                    raise ValueError("Existing database belongs to a different backend")
        super().__init__(path, max_requests, "CNY")
        with self.connect() as db:
            db.execute("CREATE TABLE IF NOT EXISTS local_backend (id INTEGER PRIMARY KEY CHECK(id=1), backend TEXT NOT NULL)")
            db.execute("INSERT OR IGNORE INTO local_backend VALUES (1,'local_openai')")

    def summary(self) -> dict[str, Any]:
        summary = super().summary()
        summary.update({"backend": "local_openai", "pricing_status": "local_no_api_charge",
                        "accounted_cost": 0.0, "currency": "CNY"})
        for status in summary["by_status"].values():
            status["accounted_cost"] = 0.0
        summary["cost_scope"] = "API charges only; electricity and hardware cost not estimated"
        return summary


class LocalChatClient:
    def _answer(self, raw: str) -> str:
        if not raw.strip():
            raise ProviderError("Missing usable final answer")
        if self.config.answer_parser == "qwen_final_suffix_v1":
            answer = raw.rsplit("</think>", 1)[-1] if "</think>" in raw else raw
            if not answer.strip() or "<think>" in answer:
                raise ProviderError("Missing usable final answer after thinking boundary")
            return answer.strip() if "</think>" in raw else answer
        if not self.config.enable_thinking and ("<think>" in raw or "</think>" in raw):
            raise ProviderError("Unexpected thinking tags in non-thinking mode")
        return raw

    def __init__(self, config: LocalClientConfig, ledger: LocalUsageLedger, *,
                 tokenizer=None, session=None):
        if not isinstance(ledger, LocalUsageLedger):
            raise ValueError("Local inference requires its own LocalUsageLedger")
        if Path(ledger.path).resolve() != Path(config.ledger_file).resolve():
            raise ValueError("Configured local ledger does not match client ledger")
        self.config, self.ledger, self.tokenizer = config, ledger, tokenizer
        self.ledger.tighten(1e90, config.max_requests)
        self.session = session or requests.Session()
        self.session.trust_env = False
        self._injected_session = session is not None
        self._sessions = threading.local()
        self._sessions.session = self.session

    @property
    def last_metadata(self) -> dict[str, Any]:
        return getattr(self._sessions, "metadata", {})

    @last_metadata.setter
    def last_metadata(self, value: dict[str, Any]) -> None:
        self._sessions.metadata = value

    def _session(self):
        if self._injected_session:
            return self.session
        if not hasattr(self._sessions, "session"):
            self._sessions.session = requests.Session()
            self._sessions.session.trust_env = False
        return self._sessions.session

    def _post(self, route: str, body: dict[str, Any]) -> dict[str, Any]:
        # vLLM's /tokenize is rooted outside /v1.
        url = (self.config.base_url.rstrip("/") + route if route != "/tokenize"
               else self.config.base_url.rstrip("/")[:-3] + route)
        response = self._session().post(
            url, json=body, timeout=(self.config.connect_timeout_seconds,
                                     self.config.timeout_seconds), allow_redirects=False)
        if response.status_code != 200:
            raise ProviderError(f"Local server HTTP {response.status_code}; response body omitted")
        result = response.json()
        if not isinstance(result, dict):
            raise ValueError("Expected a JSON object")
        return result

    def _input_tokens(self, messages: list[dict[str, str]]) -> int:
        if self.tokenizer is not None:
            ids = self.tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True,
                enable_thinking=self.config.enable_thinking)
            count = len(ids)
        else:
            result = self._post("/tokenize", {
                "model": self.config.model, "messages": messages,
                "add_generation_prompt": True,
                "chat_template_kwargs": {"enable_thinking": self.config.enable_thinking},
            })
            count = result.get("count")
        if type(count) is not int or count <= 0:
            raise ValueError("Server/tokenizer did not provide a positive token count")
        return count

    def complete(self, model: str, messages: list[dict[str, str]], *,
                 purpose: str = "unspecified", max_tokens: int | None = None) -> str:
        cfg = self.config
        if model != cfg.model:
            raise ValueError("Unconfigured local model")
        if (not isinstance(messages, list) or not messages
                or any(not isinstance(message, dict)
                       or message.get("role") not in {"system", "user", "assistant"}
                       or not isinstance(message.get("content"), str) for message in messages)):
            raise ValueError("Local chat messages must contain supported roles and string content")
        if max_tokens is not None and (type(max_tokens) is not int or max_tokens <= 0):
            raise ValueError("Local output cap must be a positive integer")
        cap = cfg.max_output_tokens if max_tokens is None else min(max_tokens, cfg.max_output_tokens)
        payload = {"model": model, "messages": messages, "max_tokens": cap,
                   "stream": False, "temperature": cfg.temperature, "top_p": cfg.top_p,
                   "seed": cfg.seed, "chat_template_kwargs": {"enable_thinking": cfg.enable_thinking}}
        if cfg.generation_protocol != "native_nonthinking_v1":
            payload["generation_protocol"] = cfg.generation_protocol
        key = digest({"backend": cfg.backend, "model_path": str(Path(cfg.model_path).resolve()),
                      "model_revision": cfg.model_revision, "payload": payload,
                      "namespace": cfg.cache_namespace, "context_limit_tokens": cfg.context_limit_tokens,
                      "answer_parser": cfg.answer_parser})
        if cached := self.ledger.cached(key):
            metadata = cached["metadata"]
            self.last_metadata = {**metadata, "cache_hit": True}
            if metadata.get("finish_reason") != "stop":
                raise ProviderError("Cached local response did not finish normally")
            if len(cached["text"].encode("utf-8")) > cfg.max_response_bytes:
                raise ProviderError("Cached local response exceeded byte limit")
            return self._answer(cached["text"])
        try:
            prompt_tokens = self._input_tokens(messages)
        except (requests.RequestException, ValueError, TypeError, KeyError) as exc:
            raise ProviderError(f"Local tokenization failed ({type(exc).__name__}); inference not sent") from None
        if prompt_tokens + cap > cfg.context_limit_tokens:
            raise ProviderError(f"Local context overflow: {prompt_tokens} input + {cap} output > {cfg.context_limit_tokens}")
        metadata = {"purpose": purpose, "requested_model": model, "backend": cfg.backend,
                    "model_path": cfg.model_path, "model_revision": cfg.model_revision,
                    "max_tokens": cap, "prompt_tokens_checked": prompt_tokens,
                    "context_limit_tokens": cfg.context_limit_tokens,
                    "enable_thinking": cfg.enable_thinking,
                    "generation_protocol": cfg.generation_protocol}
        request_id = self.ledger.reserve(key, 0.0, metadata)
        started = monotonic()
        try:
            body = self._post("/chat/completions", payload)
            choice = body["choices"][0]
            answer = choice["message"]["content"]
            usage = body["usage"]
            if not isinstance(answer, str):
                raise ValueError("Response content must be text")
            if not isinstance(usage, dict):
                raise ValueError("Token usage must be an object")
            if body.get("model") != cfg.model:
                raise ValueError("Local server returned an unexpected model")
            if any(type(usage.get(name)) is not int or usage[name] < 0
                   for name in ("prompt_tokens", "completion_tokens", "total_tokens")):
                raise ValueError("Invalid token usage")
            if (usage["prompt_tokens"] != prompt_tokens or usage["completion_tokens"] > cap
                    or usage["total_tokens"] != usage["prompt_tokens"] + usage["completion_tokens"]):
                raise ValueError("Local server token accounting differs from the checked request")
            if len(answer.encode("utf-8")) > cfg.max_response_bytes:
                raise ValueError("Local response exceeded byte cap")
            metadata.update({"actual_model": body["model"], "usage": usage,
                             "provider_request_id": body.get("id"),
                             "finish_reason": choice.get("finish_reason"),
                             "seconds": monotonic() - started, "accounted_cost": 0.0,
                             "pricing_status": "local_no_api_charge", "answer_parser": cfg.answer_parser,
                             "raw_output_sha256": hashlib.sha256(answer.encode("utf-8")).hexdigest(),
                             "think_open_count": answer.count("<think>"),
                             "think_close_count": answer.count("</think>")})
            # A complete, accounted server response is not an uncertain network
            # request merely because its answer violates the parser contract.
            # Keep it in the deterministic cache, so a caller cannot regenerate
            # the same malformed output in the next learner iteration.
            try:
                parsed_answer = self._answer(answer)
                parser_error = None
            except ProviderError as exc:
                parsed_answer = None
                parser_error = str(exc)
            metadata["output_usable"] = choice.get("finish_reason") == "stop" and parser_error is None
            metadata["parser_error"] = parser_error
            result = {"text": answer, "metadata": metadata}
        except (requests.RequestException, ProviderError, KeyError, TypeError, ValueError, IndexError) as exc:
            self.ledger.fail(request_id)
            raise ProviderError(f"Local generation failed ({type(exc).__name__}); evidence retained; no automatic retry") from None
        self.ledger.finish(request_id, result, 0.0)
        self.last_metadata = {**metadata, "cache_hit": False}
        if metadata["finish_reason"] != "stop":
            raise ProviderError("Local response did not finish normally; saved response is not usable")
        if parser_error is not None:
            raise ProviderError("Local response violated answer parser; raw response and usage saved; no automatic retry")
        return parsed_answer

    def __call__(self, model: str, messages: list[dict[str, str]]) -> str:
        return self.complete(model, messages)
