"""Explicit-endpoint chat client with durable reservations and response caching.

No model/network discovery uses a credential. A timed-out paid request keeps its
reservation: the provider may have charged it even if no response reached us.
"""
from __future__ import annotations

import contextlib
import json
import math
import sqlite3
import time
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests

from .io import canonical, digest
from .clock import epoch_time, monotonic


class BudgetExceeded(RuntimeError):
    pass


class ProviderError(RuntimeError):
    pass


@dataclass(frozen=True)
class ClientConfig:
    base_url: str
    model: str
    credential_file: str
    input_price_per_million: float | None
    output_price_per_million: float | None
    budget: float | None = 10.0
    currency: str = "CNY"
    credential_line: int = 3
    max_requests: int = 200
    max_output_tokens: int = 2048
    timeout_seconds: float = 90.0
    connect_timeout_seconds: float = 15.0
    max_attempts: int = 2
    temperature: float | None = None
    seed: int | None = None
    output_token_parameter: str = "max_completion_tokens"
    upstream_prompt_overhead_tokens: int = 0
    cache_namespace: str = "default"
    provider_cost_currency: str | None = None
    allow_unpriced_calls: bool = False
    # These are provider-specific, and must be verified for the selected endpoint.
    extra_body: dict[str, Any] = field(default_factory=dict)
    trust_env_proxy: bool = False
    # Explicitly calibrated relay mode after the monetary ceiling was waived.
    # This is an acceptance limit, never a guarantee about provider billing.
    accept_unpriced_output_overage: bool = False
    max_accepted_output_tokens: int = 16_384
    # UTF-8 bytes in assistant content, not HTTP response/download bytes.
    max_response_bytes: int = 131_072

    def __post_init__(self) -> None:
        if not isinstance(self.accept_unpriced_output_overage, bool):
            raise ValueError("Output overage acceptance must be an explicit boolean")
        if any(type(value) is not int or value <= 0
               for value in (self.max_accepted_output_tokens, self.max_response_bytes)):
            raise ValueError("Local output token and content byte limits must be positive integers")
        parsed = urlparse(self.base_url)
        if parsed.scheme != "https" or not parsed.hostname or parsed.username:
            raise ValueError("An explicitly confirmed HTTPS API base_url is required")
        if parsed.query or parsed.fragment:
            raise ValueError("API base_url must not contain query strings or fragments")
        if self.allow_unpriced_calls:
            if self.budget is not None or self.input_price_per_million is not None or self.output_price_per_million is not None:
                raise ValueError("Usage-only mode must leave prices and monetary budget null")
        else:
            if self.budget is None or self.input_price_per_million is None or self.output_price_per_million is None:
                raise ValueError("Known prices/budget required unless usage-only mode is explicitly authorized")
            if min(self.input_price_per_million, self.output_price_per_million) < 0:
                raise ValueError("Prices cannot be negative")
            if not all(math.isfinite(x) for x in (self.input_price_per_million,self.output_price_per_million,self.budget)) or self.budget <= 0:
                raise ValueError("Prices and budget must be finite, with a positive budget")
        if min(self.max_requests, self.max_output_tokens, self.timeout_seconds,
               self.connect_timeout_seconds, self.max_accepted_output_tokens, self.max_response_bytes) <= 0 or not all(
                   math.isfinite(v) for v in (self.timeout_seconds, self.connect_timeout_seconds)):
            raise ValueError("Budget, request limit, output cap and timeout must be positive")
        if self.accept_unpriced_output_overage and not self.allow_unpriced_calls:
            raise ValueError("Output overage acceptance requires explicitly unpriced usage-only accounting")
        if not 1 <= self.max_attempts <= 3:
            raise ValueError("At most three attempts are supported")
        if self.credential_line < 1:
            raise ValueError("Credential line must be positive")
        if self.upstream_prompt_overhead_tokens < 0:
            raise ValueError("Upstream prompt overhead cannot be negative")
        if self.output_token_parameter not in {"max_tokens", "max_completion_tokens"}:
            raise ValueError("Unsupported output token parameter")
        if self.currency not in {"CNY", "USD"}:
            raise ValueError("Configure CNY or USD explicitly")
        forbidden = {"model", "messages", "max_tokens", "max_completion_tokens", "temperature", "stream"}
        if forbidden.intersection(self.extra_body):
            raise ValueError("extra_body cannot override accounting or sampling fields")


class Ledger:
    """SQLite makes reservations atomic across independent CLI processes."""

    def __init__(self, path: str | Path, budget: float, max_requests: int, currency: str = "CNY"):
        if not math.isfinite(budget) or budget <= 0 or max_requests <= 0:
            raise ValueError("Ledger limits must be finite and positive")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.budget, self.max_requests, self.currency = budget, max_requests, currency
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS limits (
                    id INTEGER PRIMARY KEY CHECK (id=1), budget REAL NOT NULL,
                    currency TEXT NOT NULL, max_requests INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS requests (
                    id TEXT PRIMARY KEY, cache_key TEXT NOT NULL,
                    created REAL NOT NULL, status TEXT NOT NULL,
                    charged REAL NOT NULL, reserved REAL NOT NULL,
                    metadata TEXT NOT NULL, response TEXT
                );
                CREATE INDEX IF NOT EXISTS request_cache ON requests(cache_key,status);
                CREATE TABLE IF NOT EXISTS holds (id INTEGER PRIMARY KEY CHECK(id=1), reason TEXT NOT NULL);
            """)

            db.execute("BEGIN IMMEDIATE")
            existing = db.execute("SELECT budget,currency,max_requests FROM limits WHERE id=1").fetchone()
            if existing:
                if currency != existing[1]:
                    raise ValueError("Cannot mix currencies in a budget ledger")
                self.budget = min(budget, existing[0])
                self.max_requests = min(max_requests, existing[2])
                db.execute("UPDATE limits SET budget=?,max_requests=? WHERE id=1", (self.budget,self.max_requests))
            else:
                db.execute("INSERT INTO limits VALUES (1,?,?,?)", (budget,currency,max_requests))

    @contextlib.contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=20)
        try:
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def cached(self, key: str) -> dict[str, Any] | None:
        with self.connect() as db:
            row = db.execute("SELECT response FROM requests WHERE cache_key=? AND status='complete' ORDER BY created DESC LIMIT 1", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def reserve(self, key: str, upper_cost: float, metadata: dict[str, Any]) -> str:
        if not math.isfinite(upper_cost) or upper_cost < 0:
            raise ValueError("Reservation must be finite and nonnegative")
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            hold = db.execute("SELECT reason FROM holds WHERE id=1").fetchone()
            if hold:
                raise BudgetExceeded("Ledger halted: " + hold[0])
            self.budget, self.max_requests = db.execute("SELECT budget,max_requests FROM limits WHERE id=1").fetchone()
            spent, count = db.execute("SELECT COALESCE(SUM(charged),0), COUNT(*) FROM requests").fetchone()
            if spent + upper_cost > self.budget + 1e-12 or count >= self.max_requests:
                raise BudgetExceeded(f"Hard limit reached: accounted {self.currency} {spent:.6f}, {count} requests; next reservation {self.currency} {upper_cost:.6f}")
            request_id = uuid.uuid4().hex
            db.execute("INSERT INTO requests VALUES (?,?,?,?,?,?,?,NULL)",
                       (request_id, key, epoch_time(), "reserved", upper_cost, upper_cost, canonical(metadata)))
        return request_id

    def halt(self, reason: str) -> None:
        with self.connect() as db:
            db.execute("INSERT OR REPLACE INTO holds VALUES (1,?)", (reason,))

    def tighten(self, budget: float, max_requests: int) -> None:
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("UPDATE limits SET budget=MIN(budget,?),max_requests=MIN(max_requests,?) WHERE id=1", (budget,max_requests))
            self.budget, self.max_requests = db.execute("SELECT budget,max_requests FROM limits WHERE id=1").fetchone()

    def finish(self, request_id: str, response: dict[str, Any], cost: float) -> None:
        with self.connect() as db:
            db.execute("UPDATE requests SET status='complete', charged=?, response=? WHERE id=?", (cost, canonical(response), request_id))
            if response.get("metadata", {}).get("reservation_exceeded"):
                db.execute("INSERT OR REPLACE INTO holds VALUES (1,?)", ("Provider usage exceeded configured bound; reconcile before resuming",))

    def finish_unpriced(self, request_id: str, response: dict[str, Any]) -> None:
        """Keep the full reservation until a relay's billing unit is established."""
        with self.connect() as db:
            db.execute("UPDATE requests SET status='unpriced', response=? WHERE id=?", (canonical(response), request_id))

    def fail(self, request_id: str, *, definitely_uncharged: bool = False) -> None:
        with self.connect() as db:
            if definitely_uncharged:
                db.execute("UPDATE requests SET status='rejected', charged=0 WHERE id=?", (request_id,))
            else:
                db.execute("UPDATE requests SET status='uncertain' WHERE id=?", (request_id,))

    def summary(self) -> dict[str, Any]:
        with self.connect() as db:
            rows = db.execute("SELECT status, COUNT(*), SUM(charged) FROM requests GROUP BY status").fetchall()
            hold = db.execute("SELECT reason FROM holds WHERE id=1").fetchone()
            self.budget, self.max_requests = db.execute("SELECT budget,max_requests FROM limits WHERE id=1").fetchone()
        return {"currency": self.currency, "budget": self.budget, "max_requests": self.max_requests,
                "halt_reason": hold[0] if hold else None,
                "accounted_cost": sum(r[2] for r in rows), "requests": sum(r[1] for r in rows),
                "by_status": {r[0]: {"requests": r[1], "accounted_cost": r[2]} for r in rows}}


class UsageLedger(Ledger):
    """Request-limited accounting after the user waived the monetary ceiling.

Zero in the internal reservation column is bookkeeping only. Public summaries
always report unknown money as null, and retain actual token usage per response.
"""
    def __init__(self, path: str | Path, max_requests: int, currency: str = "CNY"):
        super().__init__(path, 1e90, max_requests, currency)

    def summary(self) -> dict[str, Any]:
        summary = super().summary()
        summary.update({"budget": None, "accounted_cost": None, "pricing_status": "unknown"})
        for status in summary["by_status"].values():
            status["accounted_cost"] = None
        with self.connect() as db:
            records = db.execute("SELECT response FROM requests WHERE status='complete'").fetchall()
        usage = [json.loads(row[0]).get("metadata",{}).get("usage",{}) for row in records]
        keys = ("prompt_tokens", "completion_tokens", "total_tokens")
        def measured(item, key):
            return isinstance(item, dict) and type(item.get(key)) is int and item[key] >= 0
        summary["token_usage"] = {
            key: sum(item[key] for item in usage) if all(measured(item, key) for item in usage) else None
            for key in keys}
        summary["missing_usage_requests"] = sum(not all(measured(item, key) for key in keys) for item in usage)
        summary["token_usage_scope"] = "completed_responses_only; pending/rejected/uncertain requests excluded"
        return summary


def load_credential(path: str | Path, line: int = 3) -> str:
    if line < 1:
        raise ValueError("Credential line must be positive")
    with Path(path).open() as stream:
        for _ in range(line - 1):
            next(stream, None)
        secret = next(stream, "").strip()
    if not secret or any(c.isspace() for c in secret) or secret[0] in "\"'":
        raise ValueError(f"Credential file line {line} must contain only the raw API credential")
    return secret


class ChatClient:
    def __init__(self, config: ClientConfig, ledger: Ledger, *, session=None):
        self.config, self.ledger = config, ledger
        if config.currency != ledger.currency:
            raise ValueError("Client and ledger currency must agree")
        if config.allow_unpriced_calls != isinstance(ledger, UsageLedger):
            raise ValueError("Unpriced mode requires a separate explicitly marked usage ledger")
        ledger.tighten(config.budget if config.budget is not None else 1e90, config.max_requests)
        self.session = session or requests.Session()
        self.session.trust_env = config.trust_env_proxy
        self._injected_session = session is not None
        self._sessions = threading.local()
        self._sessions.session = self.session
        self.last_metadata: dict[str, Any] = {}

    @property
    def last_metadata(self) -> dict[str, Any]:
        """Metadata from this thread's last completion, including cache hits."""
        return getattr(self._sessions, "metadata", {})

    @last_metadata.setter
    def last_metadata(self, value: dict[str, Any]) -> None:
        self._sessions.metadata = value

    def _accept_output_overage(self, metadata: dict[str, Any], answer: str) -> bool:
        """Reassess measured output-only overages without rewriting old evidence."""
        usage = metadata.get("usage", {})
        return bool(self.config.accept_unpriced_output_overage
                    and self.config.allow_unpriced_calls
                    and metadata.get("nominal_cost") is None
                    and type(usage.get("completion_tokens")) is int
                    and type(usage.get("prompt_tokens")) is int
                    and metadata.get("max_tokens", 0) < usage["completion_tokens"] <= self.config.max_accepted_output_tokens
                    and 0 <= usage["prompt_tokens"] <= metadata.get("prompt_token_bound", -1)
                    and len(answer.encode("utf-8")) <= self.config.max_response_bytes)

    def complete(self, model: str, messages: list[dict[str, str]], *, purpose: str = "unspecified", max_tokens: int | None = None) -> str:
        cfg = self.config
        if model != cfg.model:
            raise ValueError("Unconfigured model: explicit endpoint and pricing required for each model")
        token_cap = cfg.max_output_tokens if max_tokens is None else min(max_tokens, cfg.max_output_tokens)
        if token_cap <= 0:
            raise ValueError("Output cap must be positive")
        payload = {"model": model, "messages": messages,
                   cfg.output_token_parameter: token_cap, "stream": False, **cfg.extra_body}
        if cfg.temperature is not None:
            payload["temperature"] = cfg.temperature
        if cfg.seed is not None:
            payload["seed"] = cfg.seed
        key = digest({"base_url": cfg.base_url.rstrip("/"), "payload": payload, "namespace": cfg.cache_namespace})
        if cached := self.ledger.cached(key):
            cached_metadata = cached["metadata"]
            self.last_metadata = {**cached_metadata, "cache_hit": True}
            if cached_metadata.get("finish_reason") == "length":
                raise ProviderError("Cached response reached output cap; increase the cap to make a new request")
            reported_tokens = cached_metadata.get("usage", {}).get("completion_tokens")
            if cfg.accept_unpriced_output_overage and type(reported_tokens) is int \
                    and reported_tokens > cfg.max_accepted_output_tokens:
                raise ProviderError("Cached response exceeded current local output token limit")
            # Reassess output policy on every read. An earlier opt-in must not
            # authorize a cache hit after that policy is disabled or tightened.
            needs_review = (cached_metadata.get("reservation_exceeded")
                            or cached_metadata.get("requested_output_cap_exceeded")
                            or cached_metadata.get("output_overage_accepted")
                            or (type(reported_tokens) is int and reported_tokens > token_cap))
            if needs_review:
                if not self._accept_output_overage(cached_metadata, cached["text"]):
                    raise ProviderError("Cached response exceeds the current usage policy; saved evidence retained")
                self.last_metadata["output_overage_accepted"] = True
                if cached_metadata.get("reservation_exceeded"):
                    self.last_metadata["historical_reservation_exceeded"] = True
            if len(cached["text"].encode("utf-8")) > cfg.max_response_bytes:
                raise ProviderError("Cached response exceeded local response byte limit")
            return cached["text"]
        # UTF-8 byte count is a deliberately conservative token upper estimate;
        # include framing overhead. Billing prices must be worst-case route rates.
        prompt_bound = (len(canonical(messages).encode("utf-8")) + 64 * len(messages)
                        + 256 + cfg.upstream_prompt_overhead_tokens)
        upper_cost = 0.0 if cfg.allow_unpriced_calls else (prompt_bound * cfg.input_price_per_million + token_cap * cfg.output_price_per_million) / 1_000_000
        secret = load_credential(cfg.credential_file, cfg.credential_line)
        metadata = {"purpose": purpose, "requested_model": model, "base_url": cfg.base_url,
                    "max_tokens": token_cap, "prompt_token_bound": prompt_bound, "currency": cfg.currency}
        for attempt in range(cfg.max_attempts):
            request_id = self.ledger.reserve(key, upper_cost, metadata)
            started = monotonic()
            try:
                if self._injected_session:
                    session = self.session
                else:
                    if not hasattr(self._sessions, "session"):
                        self._sessions.session = requests.Session()
                        self._sessions.session.trust_env = cfg.trust_env_proxy
                    session = self._sessions.session
                response = session.post(cfg.base_url.rstrip("/") + "/chat/completions",
                    headers={"Authorization": "Bearer " + secret, "Content-Type": "application/json"},
                    json=payload, timeout=(cfg.connect_timeout_seconds, cfg.timeout_seconds), allow_redirects=False)
            except requests.RequestException as exc:
                self.ledger.fail(request_id)
                # The exception can contain request details. Emit only its class.
                raise ProviderError(f"Transport failure ({type(exc).__name__}); reservation retained; no automatic retry") from None
            if response.status_code != 200:
                # Never write the response body: providers can echo credentials.
                rejected = response.status_code in {400, 401, 402, 403, 404, 422, 429}
                self.ledger.fail(request_id, definitely_uncharged=rejected)
                if response.status_code in {429, 500, 502, 503, 504} and attempt + 1 < cfg.max_attempts:
                    time.sleep(min(2 ** attempt, 4))
                    continue
                raise ProviderError(f"HTTP {response.status_code}; provider body omitted; request {request_id}")
            try:
                body = response.json()
                choice = body["choices"][0]
                answer = choice["message"]["content"]
                if not isinstance(answer, str) or not answer.strip():
                    raise ValueError("Empty content")
                if secret in answer:
                    raise ValueError("Credential echoed")
                usage = body.get("usage", {})
                prompt_tokens = int(usage.get("prompt_tokens", prompt_bound))
                completion_tokens = int(usage.get("completion_tokens", token_cap))
                if min(prompt_tokens, completion_tokens) < 0:
                    raise ValueError("Negative token usage")
                nominal_cost = None if cfg.allow_unpriced_calls else (prompt_tokens * cfg.input_price_per_million + completion_tokens * cfg.output_price_per_million) / 1_000_000
                provider_cost = usage.get("cost")
                # Some relays report USD even when their balance is in CNY.
                # Never compare unlike units or silently assume a currency.
                if not cfg.allow_unpriced_calls and provider_cost is not None and cfg.provider_cost_currency != cfg.currency:
                    raise ValueError("Unverified provider cost currency")
                cost = 0.0 if cfg.allow_unpriced_calls else (max(nominal_cost, float(provider_cost)) if provider_cost is not None else nominal_cost)
                if cost < 0 or not math.isfinite(cost):
                    raise ValueError("Invalid usage cost")
                metadata_done = {**metadata, "actual_model": body.get("model"), "provider": body.get("provider"),
                                 "provider_request_id": body.get("id"), "usage": usage,
                                 "nominal_cost": nominal_cost, "accounted_cost": None if cfg.allow_unpriced_calls else cost,
                                 "pricing_status": "unknown" if cfg.allow_unpriced_calls else "configured",
                                 "seconds": monotonic() - started,
                                 "reservation_exceeded": (cost > upper_cost + 1e-12 or prompt_tokens > prompt_bound
                                                          or completion_tokens > token_cap),
                                 "finish_reason": choice.get("finish_reason")}
                metadata_done["requested_output_cap_exceeded"] = completion_tokens > token_cap
                metadata_done["output_overage_accepted"] = self._accept_output_overage(metadata_done, answer)
                metadata_done["local_output_token_limit_exceeded"] = bool(
                    cfg.accept_unpriced_output_overage and completion_tokens > cfg.max_accepted_output_tokens)
                metadata_done["response_byte_limit_exceeded"] = len(answer.encode("utf-8")) > cfg.max_response_bytes
                metadata_done["reservation_exceeded"] = bool(
                    cost > upper_cost + 1e-12 or prompt_tokens > prompt_bound
                    or metadata_done["local_output_token_limit_exceeded"]
                    or metadata_done["response_byte_limit_exceeded"]
                    or (completion_tokens > token_cap and not metadata_done["output_overage_accepted"]))
                result = {"text": answer, "metadata": metadata_done}
                # No credential can be persisted through unusual usage/provider fields.
                if secret in canonical(result):
                    raise ValueError("Credential echoed in response metadata")
            except (KeyError, TypeError, ValueError, OverflowError):
                self.ledger.fail(request_id)
                raise ProviderError("Invalid response structure/usage; reservation retained") from None
            self.ledger.finish(request_id, result, cost)
            self.last_metadata = {**metadata_done, "cache_hit": False}
            if metadata_done["reservation_exceeded"]:
                raise ProviderError("Provider-reported usage exceeded configured bound; accounting saved; recalibrate before continuing")
            if choice.get("finish_reason") == "length":
                raise ProviderError("Output reached token cap; saved response is truncated")
            return answer
        raise AssertionError("Unreachable")

    def __call__(self, model: str, messages: list[dict[str, str]]) -> str:
        return self.complete(model, messages)
