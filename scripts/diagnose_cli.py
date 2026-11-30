#!/usr/bin/env python3
"""Log controlled client exceptions while preserving the exact API payloads.

Operational recovery wrapper: no locked implementation edits, credentials,
provider bodies or prompts are logged. A transport failure is recorded before
at most one same-payload replay; other errors propagate immediately.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

from rsi.client import ChatClient, ProviderError
from rsi.clock import epoch_time
from rsi.cli import main


original_complete = ChatClient.complete
DIAGNOSTICS_PATH = Path(__file__).resolve().parents[1] / "runs" / "provider_diagnostics.jsonl"


def diagnostic_complete(self, *args, **kwargs):
    replay_limit = min(1, max(0, self.config.max_attempts - 1))
    for transport_attempt in range(replay_limit + 1):
        try:
            return original_complete(self, *args, **kwargs)
        except ProviderError as exc:
            # ProviderError messages are authored by our client and omit remote
            # response bodies; retain only recognized fixed diagnostic prefixes.
            message = str(exc)
            allowed = ("Transport failure (", "HTTP ", "Invalid response structure/usage;",
                       "Provider-reported usage exceeded", "Output reached token cap;",
                       "Cached response reached", "Cached response exceeded", "Cached response exceeds")
            detail = message if message.startswith(allowed) else "Unclassified controlled client error"
            retry = message.startswith("Transport failure (") and transport_attempt < replay_limit
            record = {"epoch_time": epoch_time(), "error_class": type(exc).__name__, "detail": detail,
                      "purpose": kwargs.get("purpose", "unspecified"),
                      "operational_policy": "one_transport_replay_v1", "transport_attempt": transport_attempt + 1,
                      "same_payload_replay_follows": retry}
            with DIAGNOSTICS_PATH.open("a") as stream:
                stream.write(json.dumps(record) + "\n")
            print(json.dumps({"provider_diagnostic": record}), file=sys.stderr, flush=True)
            if not retry:
                raise
    raise AssertionError("Unreachable bounded transport replay")


if __name__ == "__main__":
    ChatClient.complete = diagnostic_complete
    main()
