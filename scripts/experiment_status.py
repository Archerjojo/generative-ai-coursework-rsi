#!/usr/bin/env python3
"""Read-only progress snapshot; never reads credentials or sends API requests."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sqlite3


ROOT = Path(__file__).resolve().parents[1]
TOKEN_KEYS = ("prompt_tokens", "completion_tokens", "total_tokens")


def ledger_groups(records: list[tuple]) -> dict:
    groups = {}
    for status, purpose, usage_text in records:
        group = groups.setdefault(purpose or "unspecified", {
            "requests": 0, "by_status": {}, "requests_with_unknown_tokens": 0,
            "known_request_token_subtotal": dict.fromkeys(TOKEN_KEYS, 0)})
        group["requests"] += 1
        group["by_status"][status] = group["by_status"].get(status, 0) + 1
        usage = json.loads(usage_text) if usage_text is not None else None
        if usage is not None and not isinstance(usage, dict):
            raise ValueError("Invalid usage object in provider ledger")
        if usage is None or not all(key in usage for key in TOKEN_KEYS):
            group["requests_with_unknown_tokens"] += 1
        for key in TOKEN_KEYS:
            if usage is not None and key in usage:
                value = usage[key]
                if type(value) is not int or value < 0:
                    raise ValueError("Invalid token count in provider ledger")
                group["known_request_token_subtotal"][key] += value
    for group in groups.values():
        missing = group["requests_with_unknown_tokens"]
        group["unknown_request_tokens"] = None if missing else 0
        group["all_request_tokens"] = None if missing else dict(group["known_request_token_subtotal"])
        for key in TOKEN_KEYS:
            group[key] = None if missing else group["known_request_token_subtotal"][key]
    return groups


def snapshot(root: Path) -> dict:
    runs = []
    for manifest in sorted((root / "runs").glob("*/experiment.json")):
        workspace = manifest.parent
        identity = json.loads(manifest.read_text())
        protocol = identity["protocol"]
        row = {"run": workspace.name, "dataset": protocol["dataset"],
               "method": protocol["method"], "stage": protocol["stage"]}
        result_path = workspace / "result.json"
        if result_path.exists():
            result = json.loads(result_path.read_text())
            row.update({key: result[key] for key in
                        ("status", "score", "best_epoch", "best_iteration", "stop_reason", "learning_seconds")
                        if key in result})
        elif (workspace / "interrupted.json").exists():
            row.update(status="interrupted", **json.loads((workspace / "interrupted.json").read_text()))
            row.pop("ledger", None)
        else:
            row["status"] = "in_progress_or_unfinished"
        row["ace_items_saved"] = len(list(workspace.glob("learning/epoch_*/item_*/record.json")))
        row["mce_iterations_saved"] = len(list(workspace.glob("learning/iteration_*/record.json")))
        row["frozen"] = (workspace / "frozen.json").exists()
        row["evaluations"] = {path.stem.removeprefix("evaluation_"):
                              {key: value for key, value in json.loads(path.read_text()).items()
                               if key in {"count", "score", "correct", "format_errors", "metrics"}}
                              for path in sorted(workspace.glob("evaluation_*.json"))}
        runs.append(row)
    ledger = root / "runs" / "relay_usage.sqlite3"
    accounting = {"pricing_status": "unknown", "actual_monetary_cost": None}
    if ledger.exists():
        with sqlite3.connect(f"file:{ledger}?mode=ro", uri=True) as db:
            # Load only accounting fields, never assistant response content.
            records = db.execute("""SELECT status, json_extract(metadata, '$.purpose'),
                json_extract(response, '$.metadata.usage') FROM requests""").fetchall()
            accounting["request_limit"] = db.execute("SELECT max_requests FROM limits WHERE id=1").fetchone()[0]
            accounting["halt_reason"] = next(iter(db.execute("SELECT reason FROM holds WHERE id=1")), [None])[0]
        accounting["by_purpose"] = ledger_groups(records)
        accounting["requests"] = len(records)
    return {"runs": runs, "accounting": accounting}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    print(json.dumps(snapshot(args.root), ensure_ascii=False, indent=2))
