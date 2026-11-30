#!/usr/bin/env python3
"""One audited compatibility probe; retain the shared ledger and all old records."""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3

from rsi.client import ChatClient, ClientConfig, ProviderError, UsageLedger
from rsi.io import atomic_json

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "runs" / "diagnostics" / "max_tokens_probe.json"


def main():
    if OUTPUT.exists():
        raise SystemExit("Saved probe exists; no repeat request sent")
    ledger = UsageLedger(ROOT / "runs" / "relay_usage.sqlite3", 2500, "CNY")
    # The only known violation has a complete, measured response. Reconcile that
    # exact hold once for one diagnostic, without altering any request/cache row.
    with ledger.connect() as db:
        db.execute("BEGIN IMMEDIATE")
        hold = db.execute("SELECT reason FROM holds WHERE id=1").fetchone()
        violations = []
        for request_id, status, response in db.execute("SELECT id,status,response FROM requests WHERE response IS NOT NULL"):
            metadata = json.loads(response).get("metadata", {})
            if metadata.get("reservation_exceeded"):
                violations.append((request_id, status, metadata))
        expected = "Provider usage exceeded configured bound; reconcile before resuming"
        if hold != (expected,) or len(violations) != 1 or violations[0][0] != "f94e6293e0ff4ba8bf5c8edc5abbe39d" or violations[0][1] != "complete":
            raise RuntimeError("Incident differs from reviewed evidence; no hold released")
        if db.execute("SELECT COUNT(*) FROM requests WHERE status='reserved'").fetchone()[0]:
            raise RuntimeError("An experiment is still in flight")
        atomic_json(OUTPUT.with_name("hold_reconciliation.json"), {
            "utc": datetime.now(timezone.utc).isoformat(), "old_hold": hold[0],
            "request_id": violations[0][0], "recorded_usage": violations[0][2]["usage"],
            "reason": "Known complete usage retained after monetary ceiling was waived; release only for one max_tokens compatibility probe",
            "request_rows_modified": False, "unknown_cost_remains_null": True,
            "next_violation_action": "stop; do not automatically release a new hold"})
        db.execute("DELETE FROM holds WHERE id=1 AND reason=?", (expected,))
    raw = json.loads((ROOT / "configs" / "relay.usage.json").read_text())
    cfg = replace(ClientConfig(**raw), output_token_parameter="max_tokens", max_output_tokens=64,
                  timeout_seconds=90, max_attempts=1, cache_namespace="relay-cap-diagnostic-v1")
    client = ChatClient(cfg, ledger)
    error = None
    try:
        client.complete(cfg.model, [{"role": "user", "content": "Print the integers from 1 to 200 separated by spaces. No explanation."}],
                        purpose="diagnostic:max_tokens_compatibility")
    except ProviderError as exc:
        error = str(exc)  # Controlled client message, never provider body.
    with ledger.connect() as db:
        row = db.execute("SELECT id,status,response FROM requests WHERE json_extract(metadata,'$.purpose')=? ORDER BY created DESC LIMIT 1",
                         ("diagnostic:max_tokens_compatibility",)).fetchone()
    response = json.loads(row[2]) if row and row[2] else {}
    metadata = response.get("metadata", {})
    record = {"utc": datetime.now(timezone.utc).isoformat(), "request_id": row[0], "status": row[1],
              "output_parameter": "max_tokens", "requested_cap": 64, "metadata": metadata,
              "text_utf8_bytes": len(response.get("text", "").encode()), "controlled_error": error,
              "hold_after": ledger.summary()["halt_reason"]}
    atomic_json(OUTPUT, record)
    print(json.dumps(record, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
