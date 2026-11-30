#!/usr/bin/env python3
"""Analyze saved formal scores without loading tasks, labels, artifacts, or APIs.

Only experiment/frozen metadata, evaluation summaries, completion-event usage,
and whitelisted provider accounting metadata are read. Missing evaluations remain PENDING; malformed or mismatched
completed evaluations fail closed. Bootstrap intervals describe uncertainty
conditional on one learned artifact, not variation across learning seeds.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import sqlite3
import statistics
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parents[1]
METHODS = {
    "finer": ("baseline", "ace", "mce", "ace_no_reflection", "ace_rewrite", "mce_fixed_skill"),
    "appworld": ("baseline", "ace", "mce", "mce_fixed_skill"),
}
SPLITS = {"finer": ("test",), "appworld": ("test_normal", "test_challenge")}
LABELS = {
    "baseline": "Baseline", "ace": "+ ACE", "mce": "+ MCE",
    "ace_no_reflection": "ACE w/o reflection", "ace_rewrite": "ACE whole rewrite",
    "mce_fixed_skill": "MCE fixed skill",
}
TOKEN_KEYS = ("prompt_tokens", "completion_tokens", "total_tokens")
OUTPUT_FLAG_KEYS = ("requested_output_cap_exceeded", "output_overage_accepted", "reservation_exceeded",
                    "historical_reservation_exceeded", "local_output_token_limit_exceeded", "response_byte_limit_exceeded")


class AnalysisError(ValueError):
    """Saved evidence is inconsistent with a paired formal comparison."""


def canonical_digest(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise AnalysisError(f"Expected an object: {path}")
    return value


def number(value: Any, *, name: str, lower: float = 0, upper: float = 1) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AnalysisError(f"{name} must be numeric")
    if not math.isfinite(value) or not lower <= value <= upper:
        raise AnalysisError(f"{name} is outside [{lower}, {upper}]")
    return float(value)


def aligned_scores(reference: Mapping[str, float], candidate: Mapping[str, float]) -> tuple[list[str], list[float], list[float]]:
    if not reference or set(reference) != set(candidate):
        missing = sorted(set(reference) - set(candidate))
        extra = sorted(set(candidate) - set(reference))
        raise AnalysisError(f"Paired task IDs differ or are empty (missing={missing}, extra={extra})")
    ids = sorted(reference)
    return ids, [reference[key] for key in ids], [candidate[key] for key in ids]


def scenario_groups(scores: Mapping[str, float]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for task_id, score in scores.items():
        if not isinstance(task_id, str) or "_" not in task_id:
            raise AnalysisError(f"Invalid AppWorld task ID: {task_id!r}")
        scenario, variant = task_id.rsplit("_", 1)
        if not scenario or variant not in {"1", "2", "3"} or score not in {0, 1}:
            raise AnalysisError(f"Invalid AppWorld task score/variant: {task_id!r}")
        groups.setdefault(scenario, []).append(task_id)
    if not groups:
        raise AnalysisError("Empty AppWorld scenario set")
    for scenario, ids in groups.items():
        if len(ids) != 3 or {key.rsplit("_", 1)[1] for key in ids} != {"1", "2", "3"}:
            raise AnalysisError(f"Incomplete scenario {scenario}: all three tasks are required")
    return {key: sorted(groups[key]) for key in sorted(groups)}


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    index = (len(ordered) - 1) * q
    low, high = math.floor(index), math.ceil(index)
    return ordered[low] + (ordered[high] - ordered[low]) * (index - low)


def paired_bootstrap(reference: Mapping[str, float], candidate: Mapping[str, float], *,
                     dataset: str, repeats: int = 10_000, seed: int = 20261123) -> dict[str, Any]:
    """Paired percentile intervals in percentage points; clusters stay intact."""
    if repeats < 1:
        raise AnalysisError("Bootstrap repeats must be positive")
    ids, base, changed = aligned_scores(reference, candidate)
    if dataset == "finer":
        for value in (*base, *changed):
            number(value, name="FiNER paired score")
        metrics = {"accuracy": [b - a for a, b in zip(base, changed)]}
        unit, task_count = "example", len(ids)
    elif dataset == "appworld":
        groups = scenario_groups(reference)
        scenario_groups(candidate)
        metrics = {
            "TGC": [statistics.fmean(candidate[key] - reference[key] for key in group) for group in groups.values()],
            "SGC": [math.prod(candidate[key] for key in group) - math.prod(reference[key] for key in group)
                    for group in groups.values()],
        }
        unit, task_count = "complete_three_task_scenario", len(ids)
    else:
        raise AnalysisError(f"Unknown dataset: {dataset}")
    units = len(next(iter(metrics.values())))
    rng = random.Random(seed)
    samples: dict[str, list[float]] = {key: [] for key in metrics}
    for _ in range(repeats):
        selected = [rng.randrange(units) for _ in range(units)]
        for metric, differences in metrics.items():
            samples[metric].append(100 * statistics.fmean(differences[index] for index in selected))
    return {
        "resampling_unit": unit, "resampling_units": units, "task_count": task_count,
        "repeats": repeats, "seed": seed, "confidence_level": 0.95,
        "interval_method": "paired percentile bootstrap with linear percentile interpolation",
        "metrics": {metric: {"delta_pp": 100 * statistics.fmean(values),
                             "ci_low_pp": percentile(samples[metric], 0.025),
                             "ci_high_pp": percentile(samples[metric], 0.975)}
                    for metric, values in metrics.items()},
        "interpretation": "Conditional on one selected artifact; no learning-seed variance or multiplicity correction",
    }


def load_evaluation(path: Path, *, dataset: str, split: str,
                    expected_ids: set[str] | None = None) -> tuple[dict[str, Any], dict[str, float]]:
    raw = read_json(path)
    if raw.get("split") != split:
        raise AnalysisError(f"Evaluation split differs from filename: {path}")
    rows = raw.get("per_example_scores")
    if not isinstance(rows, list) or not rows:
        raise AnalysisError(f"Missing per-example scores: {path}")
    scores: dict[str, float] = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"]:
            raise AnalysisError(f"Missing task ID: {path}")
        key = row["id"]
        if key in scores:
            raise AnalysisError(f"Duplicate task ID {key}: {path}")
        scores[key] = number(row.get("score"), name=f"score for {key}")
    if isinstance(raw.get("count"), bool) or not isinstance(raw.get("count"), int) or raw.get("count") != len(scores):
        raise AnalysisError(f"Count differs from per-example scores: {path}")
    if expected_ids is not None and set(scores) != expected_ids:
        raise AnalysisError(f"Evaluation IDs differ from declared full coverage: {path}")
    computed = statistics.fmean(scores.values())
    if not math.isclose(number(raw.get("score"), name="aggregate score"), computed, abs_tol=1e-10):
        raise AnalysisError(f"Aggregate score does not match task outcomes: {path}")
    summary: dict[str, Any] = {"count": len(scores), "score": computed, "score_percent": 100 * computed}
    if dataset == "appworld":
        groups = scenario_groups(scores)
        sgc = 100 * statistics.fmean(math.prod(scores[key] for key in group) for group in groups.values())
        metrics = raw.get("metrics", {})
        for name, expected in (("task_goal_completion", computed * 100), ("scenario_goal_completion", sgc)):
            observed = number(metrics.get(name), name=name, upper=100)
            if not math.isclose(observed, expected, abs_tol=1e-8):
                raise AnalysisError(f"Official {name} differs from recomputed complete scenarios: {path}")
        summary.update(scenarios=len(groups), metrics={"TGC": computed * 100, "SGC": sgc})
    else:
        flags = [row.get("format_error") for row in rows]
        if not all(isinstance(flag, bool) for flag in flags):
            raise AnalysisError(f"Missing/invalid FiNER format-error flags: {path}")
        summary["format_errors"] = sum(flags)
        summary["fully_correct"] = sum(score == 1 for score in scores.values())
    return summary, scores


def completion_accounting(path: Path, *, events: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Count local successful logical calls; no global ledger snapshot is used."""
    output: dict[str, Any] = {
        "status": "complete" if path.exists() else "PENDING",
        "scope": "all recorded successful completions in workspace, also grouped by recorded phase",
        "actual_monetary_cost": None, "pricing_status": "unknown",
        "caveat": "Event tokens cover successful calls only; provider_ledger separately records failed/uncertain requests and missing usage; not an invoice",
    }
    if not path.exists():
        output.update(logical_calls=None, api_calls=None, cache_hit_calls=None,
                      logical_tokens=None, api_tokens=None, cache_hit_tokens=None)
        return output
    groups: dict[str, list[dict[str, Any]]] = {"logical": [], "api": [], "cache_hit": []}
    phase_events: dict[str, list[dict[str, Any]]] = {}
    if events is None:
        events = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    for line_number, event in enumerate(events, 1):
        if not isinstance(event.get("cache_hit"), bool) or not isinstance(event.get("usage"), dict):
            raise AnalysisError(f"Malformed completion event at {path}:{line_number}")
        usage = event["usage"]
        for key in TOKEN_KEYS:
            if key in usage and (isinstance(usage[key], bool) or not isinstance(usage[key], int) or usage[key] < 0):
                raise AnalysisError(f"Invalid token usage at {path}:{line_number}")
        phase = event.get("phase", "unspecified")
        if not isinstance(phase, str) or not phase:
            raise AnalysisError(f"Invalid phase at {path}:{line_number}")
        if "elapsed_seconds" in event:
            number(event["elapsed_seconds"], name="elapsed_seconds", upper=1e12)
        phase_events.setdefault(phase, []).append(event)
        groups["logical"].append(event)
        groups["cache_hit" if event["cache_hit"] else "api"].append(event)
    for name, events in groups.items():
        output[name + "_calls"] = len(events)
        output[name + "_tokens"] = {
            key: sum(event["usage"][key] for event in events) if all(key in event["usage"] for event in events) else None
            for key in TOKEN_KEYS
        }
        output[name + "_summed_call_elapsed_seconds"] = (sum(event["elapsed_seconds"] for event in events)
                                                          if all("elapsed_seconds" in event for event in events) else None)
    output["by_phase"] = {}
    for phase, events in sorted(phase_events.items()):
        record: dict[str, Any] = {"actual_monetary_cost": None, "pricing_status": "unknown"}
        for name in ("logical", "api", "cache_hit"):
            selected = [event for event in events if name == "logical" or (event["cache_hit"] == (name == "cache_hit"))]
            record[name + "_calls"] = len(selected)
            record[name + "_tokens"] = {
                key: sum(event["usage"][key] for event in selected) if all(key in event["usage"] for event in selected) else None
                for key in TOKEN_KEYS
            }
            record[name + "_summed_call_elapsed_seconds"] = (sum(event["elapsed_seconds"] for event in selected)
                                                               if all("elapsed_seconds" in event for event in selected) else None)
        output["by_phase"][phase] = record
    output["timing_note"] = "Summed actual call durations may overlap under concurrency; cached source-response seconds are ignored"
    return output


def provider_evidence(root: Path) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]], bool, list[dict[str, Any]]]:
    """Read whitelisted accounting fields; SQL never returns response text."""
    ledger = root / "runs" / "relay_usage.sqlite3"
    by_prefix: dict[str, list[dict[str, Any]]] = {}
    all_records: list[dict[str, Any]] = []
    if ledger.exists():
        with sqlite3.connect(ledger.resolve().as_uri() + "?mode=ro", uri=True) as db:
            columns = ["json_extract(metadata, '$.purpose')", "status",
                       "json_extract(response, '$.metadata.usage')",
                       "json_extract(response, '$.metadata.max_tokens')"]
            columns += [f"json_extract(response, '$.metadata.{key}')" for key in OUTPUT_FLAG_KEYS]
            rows = db.execute("SELECT " + ", ".join(columns) + " FROM requests").fetchall()
        for purpose, status, usage_text, requested_cap, *flags in rows:
            usage = json.loads(usage_text) if usage_text else None
            if usage is not None and not isinstance(usage, dict):
                raise AnalysisError("Malformed usage object in provider ledger")
            raw_flags = dict(zip(OUTPUT_FLAG_KEYS, flags))
            if any(value is not None and value not in (0, 1) for value in raw_flags.values()):
                raise AnalysisError("Malformed output flag in provider ledger")
            record = {"purpose": purpose if isinstance(purpose, str) else "<unrecorded>",
                      "status": status, "usage": usage, "requested_output_cap": requested_cap,
                      "raw_output_flags": raw_flags}
            all_records.append(record)
            if isinstance(purpose, str) and len(purpose.split(":")) >= 3:
                prefix = ":".join(purpose.split(":")[:3])
                by_prefix.setdefault(prefix, []).append(record)
    diagnostics = []
    path = root / "runs" / "provider_diagnostics.jsonl"
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                # Deliberately whitelist authored diagnostics; no remote body is loaded.
                diagnostics.append({key: row[key] for key in ("purpose", "error_class", "detail", "epoch_time") if key in row})
    return by_prefix, diagnostics, ledger.exists(), all_records


def accounting_prefixes(workspace: Path, *, dataset: str, method: str) -> set[str]:
    """Event purposes survive workspace renames and identify the original payer."""
    prefixes: set[str] = set()
    events = workspace / "completion_events.jsonl"
    if events.exists():
        for line in events.read_text().splitlines():
            if not line.strip():
                continue
            purpose = json.loads(line).get("purpose")
            if purpose is None:
                continue
            parts = purpose.split(":") if isinstance(purpose, str) else []
            if len(parts) < 3 or parts[:2] != [dataset, method]:
                raise AnalysisError(f"Completion purpose does not identify this arm: {workspace}")
            prefixes.add(":".join(parts[:3]))
    if not prefixes:
        prefixes.add(f"{dataset}:{method}:{workspace.name}")
    return prefixes


def ledger_accounting(records: list[dict[str, Any]], *, available: bool, _include_purposes: bool = True) -> dict[str, Any]:
    if not available:
        return {"status": "unavailable", "requests": None, "by_status": {},
                "requests_with_unknown_tokens": None, "unknown_request_tokens": None,
                "all_request_tokens": None, "known_request_token_subtotal": None,
                "output_guard_metadata": None, "by_purpose": {}}
    statuses: dict[str, int] = {}
    known = {key: 0 for key in TOKEN_KEYS}
    missing = 0
    for record in records:
        status, usage = record["status"], record["usage"]
        statuses[status] = statuses.get(status, 0) + 1
        complete_usage = isinstance(usage, dict) and all(key in usage for key in TOKEN_KEYS)
        if usage is not None:
            for key in TOKEN_KEYS:
                if key in usage:
                    value = usage[key]
                    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                        raise AnalysisError("Invalid token count in provider ledger")
                    known[key] += value
        if not complete_usage:
            missing += 1
    result = {"status": "complete", "requests": len(records), "by_status": statuses,
            "requests_with_unknown_tokens": missing,
            "unknown_request_tokens": None if missing else 0,
            "all_request_tokens": None if missing else dict(known),
            "known_request_token_subtotal": known,
            "note": "Known ledger usage is independent evidence; do not add it to event usage (that would double count)"}
    assessable = [row for row in records
                  if type(row.get("requested_output_cap")) is int
                  and type((row.get("usage") or {}).get("completion_tokens")) is int]
    result["output_guard_metadata"] = {
        "requests_with_usage_and_requested_cap": len(assessable),
        "reported_completion_exceeds_requested_cap": sum(row["usage"]["completion_tokens"] > row["requested_output_cap"]
                                                        for row in assessable),
        "raw_flags": {key: {"true": sum(row.get("raw_output_flags", {}).get(key) == 1 for row in records),
                            "false": sum(row.get("raw_output_flags", {}).get(key) == 0 for row in records),
                            "unrecorded": sum(row.get("raw_output_flags", {}).get(key) is None for row in records)}
                      for key in OUTPUT_FLAG_KEYS},
        "scope": "Original stored ledger metadata only; later in-memory cache reassessments do not rewrite historical flags",
    }
    if _include_purposes:
        purposes = sorted({row["purpose"] for row in records})
        result["by_purpose"] = {purpose: ledger_accounting([row for row in records if row["purpose"] == purpose],
                                                         available=True, _include_purposes=False) for purpose in purposes}
    return result


def merge_work_accounting(records: list[dict[str, Any]], *, ledger_available: bool) -> dict[str, Any]:
    """Sum disjoint workspaces; preserve unknown totals instead of coercing to 0."""
    result: dict[str, Any] = {"actual_monetary_cost": None, "pricing_status": "unknown", "workspace_count": len(records),
                              "status": "complete" if all(row["status"] == "complete" for row in records) else "PENDING"}
    for group in ("logical", "api", "cache_hit"):
        for suffix in ("calls", "summed_call_elapsed_seconds"):
            values = [row.get(group + "_" + suffix) for row in records]
            result[group + "_" + suffix] = sum(values) if all(value is not None for value in values) else None
        result[group + "_tokens"] = {
            token: sum(row[group + "_tokens"][token] for row in records)
            if all((row.get(group + "_tokens") or {}).get(token) is not None for row in records) else None
            for token in TOKEN_KEYS
        }
    ledger_rows = [row["provider_ledger"] for row in records]
    if ledger_available:
        statuses: dict[str, int] = {}
        for row in ledger_rows:
            for status, count in row["by_status"].items():
                statuses[status] = statuses.get(status, 0) + count
        missing = sum(row["requests_with_unknown_tokens"] for row in ledger_rows)
        known = {token: sum(row["known_request_token_subtotal"][token] for row in ledger_rows) for token in TOKEN_KEYS}
        result["provider_ledger"] = {"status": "complete", "requests": sum(row["requests"] for row in ledger_rows),
                                      "by_status": statuses, "requests_with_unknown_tokens": missing,
                                      "unknown_request_tokens": None if missing else 0,
                                      "all_request_tokens": None if missing else dict(known),
                                      "known_request_token_subtotal": known,
                                      "by_purpose": {purpose: values for row in ledger_rows
                                                     for purpose, values in row.get("by_purpose", {}).items()}}
    else:
        result["provider_ledger"] = ledger_accounting([], available=False)
    result["diagnostic_count"] = sum(len(row.get("provider_diagnostics", [])) for row in records)
    result["by_phase"] = {}
    phases = sorted({phase for row in records for phase in row.get("by_phase", {})})
    for phase in phases:
        phase_rows = []
        for row in records:
            if phase in row.get("by_phase", {}):
                phase_rows.append({"status": "complete", "provider_ledger": ledger_accounting([], available=ledger_available),
                                   **row["by_phase"][phase]})
        # Phase successful-call events are disjoint; the request-state ledger is
        # kept at workspace level to avoid inventing phase attribution.
        phase_result = merge_work_accounting(phase_rows, ledger_available=ledger_available)
        phase_result.pop("provider_ledger", None)
        phase_result.pop("by_phase", None)
        result["by_phase"][phase] = phase_result
    result["token_note"] = "API event tokens count successful uncached completions only; unknown failed-request tokens are separately null"
    return result


def recovery_accounting(root: Path, workspace: Path, *, dataset: str, method: str,
                        ledger_by_prefix: dict[str, list[dict[str, Any]]], diagnostics: list[dict[str, Any]],
                        ledger_available: bool) -> dict[str, Any]:
    recovery_path = workspace / "recovery.json"
    recovery = read_json(recovery_path) if recovery_path.exists() else None
    paths = [workspace]
    if recovery is not None:
        declared = recovery.get("attempt_paths")
        if not isinstance(declared, list) or not all(isinstance(path, str) and path for path in declared):
            raise AnalysisError(f"Missing recovery attempt_paths: {workspace}")
        for entry in declared:
            candidate = Path(entry)
            path = candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()
            if not path.is_relative_to((root / "runs").resolve()) or path == workspace.resolve() or path in paths:
                raise AnalysisError(f"Duplicate/out-of-scope recovery attempt: {entry}")
            if not path.is_dir():
                raise AnalysisError(f"Declared recovery attempt is missing: {entry}")
            paths.append(path)
    # Checkpoint copies can retain historical events. Attribute identical saved
    # events to the preserved earlier attempt before counting the selected work.
    events_by_index = [[json.loads(line) for line in (path / "completion_events.jsonl").read_text().splitlines() if line.strip()]
                       if (path / "completion_events.jsonl").exists() else [] for path in paths]
    unique_events: dict[int, list[dict[str, Any]]] = {}
    # Keep multiplicity within a file: repeated saved records may represent
    # distinct completions. Only overlapping occurrences across files are copies.
    seen_events: dict[str, int] = {}
    duplicates: dict[int, int] = {}
    for index in [*range(1, len(paths)), 0]:
        unique_events[index] = []
        duplicates[index] = 0
        local_occurrences: dict[str, int] = {}
        for event in events_by_index[index]:
            event_id = canonical_digest(event)
            local_occurrences[event_id] = local_occurrences.get(event_id, 0) + 1
            if local_occurrences[event_id] <= seen_events.get(event_id, 0):
                duplicates[index] += 1
            else:
                unique_events[index].append(event)
        for event_id, count in local_occurrences.items():
            seen_events[event_id] = max(count, seen_events.get(event_id, 0))
    prefix_sets = [accounting_prefixes(path, dataset=dataset, method=method) for path in paths]
    shared_prefixes = {prefix for prefixes in prefix_sets for prefix in prefixes
                       if sum(prefix in other for other in prefix_sets) > 1}
    all_records = []
    for index, path in enumerate(paths):
        prefixes = prefix_sets[index]
        ledger_records = [row for prefix in prefixes - shared_prefixes for row in ledger_by_prefix.get(prefix, [])]
        ledger_summary = ledger_accounting(ledger_records, available=ledger_available)
        if prefixes & shared_prefixes:
            ledger_summary = ledger_accounting([], available=False)
            ledger_summary.update(status="shared_purpose_unallocated", shared_prefixes=sorted(prefixes & shared_prefixes),
                                  note="Directory name was reused; request statuses can be counted exactly only for all_attempts")
        record = completion_accounting(path / "completion_events.jsonl", events=unique_events[index])
        record.update(workspace=str(path.relative_to(root)), work_scope="selected_work" if index == 0 else "recovery_overhead",
                      attempt_outcome=("interrupted" if (path / "interrupted.json").exists() else
                                       "frozen_complete" if (path / "frozen.json").exists() else
                                       "not_selected_recovery_attempt" if index else "not_yet_frozen"),
                      copied_historical_events_excluded=duplicates[index],
                      purpose_prefixes=sorted(prefixes), provider_ledger=ledger_summary,
                      provider_diagnostics=[row for row in diagnostics if isinstance(row.get("purpose"), str)
                                            and ":".join(row["purpose"].split(":")[:3]) in prefixes - shared_prefixes])
        all_records.append(record)
    selected = all_records[0]
    # Union purpose identities before combining ledger evidence. The successful
    # event totals above remain independently attributed to disjoint work.
    union_prefixes = set().union(*prefix_sets)
    union_records = [row for prefix in union_prefixes for row in ledger_by_prefix.get(prefix, [])]
    combined = merge_work_accounting(all_records, ledger_available=False)
    combined["provider_ledger"] = ledger_accounting(union_records, available=ledger_available)
    matching_diagnostics = [row for row in diagnostics if isinstance(row.get("purpose"), str)
                            and ":".join(row["purpose"].split(":")[:3]) in union_prefixes]
    combined["provider_diagnostics"] = list({canonical_digest(row): row for row in matching_diagnostics}.values())
    combined["diagnostic_count"] = len(combined["provider_diagnostics"])
    combined["copied_historical_events_excluded"] = sum(duplicates.values())
    overhead = merge_work_accounting(all_records[1:], ledger_available=False)
    overhead_prefixes = set().union(*prefix_sets[1:]) if len(prefix_sets) > 1 else set()
    if not (overhead_prefixes & shared_prefixes):
        overhead["provider_ledger"] = ledger_accounting([row for prefix in overhead_prefixes for row in ledger_by_prefix.get(prefix, [])], available=ledger_available)
    elif ledger_available:
        overhead["provider_ledger"].update(status="shared_purpose_unallocated", shared_prefixes=sorted(overhead_prefixes & shared_prefixes))
    return {"dataset": dataset, "method": method, **selected,
            "selected_work": dict(selected),
            "recovery_declared": recovery is not None,
            "recovery_metadata_sha256": hashlib.sha256(recovery_path.read_bytes()).hexdigest() if recovery is not None else None,
            "recovery_attempts": all_records[1:],
            "recovery_overhead": overhead,
            "all_attempts": combined}


def validate_manifest(workspace: Path, *, dataset: str, method: str) -> dict[str, Any]:
    manifest = read_json(workspace / "experiment.json")
    protocol = manifest.get("protocol", {})
    if any(protocol.get(key) != value for key, value in
           (("stage", "formal"), ("dataset", dataset), ("method", method))):
        raise AnalysisError(f"Formal manifest identity mismatch: {workspace}")
    frozen = read_json(workspace / "frozen.json")
    if frozen.get("identity_digest") != canonical_digest(manifest) or frozen.get("test_used_for_selection") is not False:
        raise AnalysisError(f"Frozen experiment identity mismatch: {workspace}")
    return manifest


def analyze(root: Path, *, repeats: int = 10_000, seed: int = 20261123,
            finer_test_count: int = 100) -> dict[str, Any]:
    root = root.resolve()
    if finer_test_count < 1:
        raise AnalysisError("FiNER test coverage must be positive")
    registry_path = root / "runs" / "FORMAL_REGISTRY.json"
    registry = read_json(registry_path) if registry_path.exists() else None
    amendments_path = root / "runs" / "OPERATIONAL_AMENDMENTS.json"
    amendments = read_json(amendments_path) if amendments_path.exists() else None
    if amendments is not None and (amendments.get("scientific_protocol_changed") is not False
                                   or amendments.get("registered_before_final_test") is not True):
        raise AnalysisError("Operational amendments must preserve the predeclared scientific/test protocol")
    if registry is not None:
        if registry.get("registered_before_any_final_test") is not True:
            raise AnalysisError("Study registry was not declared before final test")
        if repeats != registry.get("bootstrap_draws") or seed != registry.get("analysis_seed"):
            raise AnalysisError("Bootstrap settings differ from the registered analysis")
    rows: list[dict[str, Any]] = []
    scores_by_key: dict[tuple[str, str, str], dict[str, float]] = {}
    accounting: list[dict[str, Any]] = []
    ledger_by_prefix, diagnostics, ledger_available, all_ledger_records = provider_evidence(root)
    for dataset, methods in METHODS.items():
        if registry is not None and list(methods) != registry.get("arms", {}).get(dataset):
            raise AnalysisError(f"Analysis arms differ from registered arms: {dataset}")
        for method in methods:
            workspace = root / "runs" / f"formal_{dataset}_{method}"
            accounting.append(recovery_accounting(root, workspace, dataset=dataset, method=method,
                                                 ledger_by_prefix=ledger_by_prefix, diagnostics=diagnostics,
                                                 ledger_available=ledger_available))
            manifest = None
            for split in SPLITS[dataset]:
                path = workspace / f"evaluation_{split}.json"
                row = {"dataset": dataset, "split": split, "method": method,
                       "status": "PENDING", "actual_monetary_cost": None}
                if path.exists():
                    if manifest is None:
                        manifest = validate_manifest(workspace, dataset=dataset, method=method)
                        if registry is not None:
                            if manifest.get("implementation_hashes") != registry.get("implementation_hashes"):
                                raise AnalysisError(f"Implementation differs from study registry: {workspace}")
                            original = {**manifest["protocol"], "method": "baseline"}
                            if canonical_digest(original) != registry.get("protocol_digests", {}).get(dataset):
                                raise AnalysisError(f"Protocol differs from study registry: {workspace}")
                    if dataset == "finer":
                        expected_ids = {str(index) for index in range(finer_test_count)}
                    else:
                        declared = manifest.get("test_ids", {}).get(split)
                        if not isinstance(declared, list) or len(set(declared)) != len(declared):
                            raise AnalysisError(f"Missing/duplicate locked test IDs for {workspace}:{split}")
                        expected_ids = set(declared)
                    if registry is not None and expected_ids != set(registry.get("selected_ids", {}).get(dataset, {}).get(split, [])):
                        raise AnalysisError(f"Evaluation coverage differs from study registry: {workspace}:{split}")
                    summary, scores = load_evaluation(path, dataset=dataset, split=split, expected_ids=expected_ids)
                    row.update(status="complete", **summary,
                               evaluation_path=str(path.relative_to(root)),
                               evaluation_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                               frozen_identity_digest=canonical_digest(manifest))
                    scores_by_key[(dataset, split, method)] = scores
                rows.append(row)
    comparisons = []
    for dataset, methods in METHODS.items():
        pairs = [(method, "baseline") for method in methods if method != "baseline"]
        pairs += [(full, ablation) for full, ablation in
                  (("ace", "ace_no_reflection"), ("ace", "ace_rewrite"), ("mce", "mce_fixed_skill"))
                  if ablation in methods]
        for split in SPLITS[dataset]:
            # Every completed method must cover precisely the same held-out IDs.
            existing = [scores_by_key[(dataset, split, method)] for method in methods
                        if (dataset, split, method) in scores_by_key]
            for other in existing[1:]:
                aligned_scores(existing[0], other)
            for method, reference in pairs:
                row = {"dataset": dataset, "split": split, "method": method, "reference": reference, "status": "PENDING"}
                left, right = scores_by_key.get((dataset, split, reference)), scores_by_key.get((dataset, split, method))
                if left is not None and right is not None:
                    row.update(status="complete", **paired_bootstrap(left, right, dataset=dataset, repeats=repeats, seed=seed))
                comparisons.append(row)
    return {
        "schema_version": 1, "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "bootstrap_repeats": repeats, "bootstrap_seed": seed,
        "study_registry_digest": canonical_digest(registry) if registry is not None else None,
        "operational_amendments": amendments,
        "provider_ledger_all_recorded_requests": {
            **ledger_accounting(all_ledger_records, available=ledger_available),
            "scope": "All stored requests including pilots and diagnostics; not an extra cost to add to per-arm totals",
        },
        "monetary_cost": None, "pricing_status": "unknown", "formal_results": rows,
        "paired_comparisons": comparisons, "accounting": accounting,
        "limitations": [
            "Intervals condition on one learned artifact and do not measure learning-seed variability.",
            "AppWorld resamples whole three-task scenarios; three scenarios give weak uncertainty resolution.",
            "Percentile intervals are descriptive; no multiplicity-corrected significance claim is made.",
            "Frozen identity metadata is checked; artifacts and task/reference contents are not read by this script.",
            "Completion events count successful logical calls; failed/uncertain request states are reported separately from the read-only provider ledger.",
            "Recorded logical calls exclude whole-episode reuse that skips the completion interface; they are not the complete algorithmic workload.",
            "During active experiments, event files and the read-only ledger are successive snapshots; regenerate after execution stops for final accounting.",
            "A perfect empty-context validation score creates a selection ceiling; retaining epoch zero on ties is not evidence that learning failed to execute.",
            "An identical selected empty context does not isolate the effect of a learned playbook; assess completed learning history separately.",
            "This adapted, single-run study does not strictly reproduce original-paper settings or headline scores.",
        ],
    }


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def make_figures(report: dict[str, Any], output: Path) -> dict[str, Any]:
    completed = [row for row in report["formal_results"] if row["status"] == "complete"]
    if not completed:
        return {"status": "PENDING", "reason": "No completed formal evaluations; no result figure was generated", "paths": []}
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return {"status": "PENDING", "reason": "Install matplotlib to render saved real results", "paths": []}
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight"})
    panels = sorted({(row["dataset"], row["split"]) for row in completed})
    fig, axes = plt.subplots(1, len(panels), figsize=(max(5.2, len(panels) * 4.5), 4), squeeze=False)
    for axis, (dataset, split) in zip(axes[0], panels):
        data = [row for row in completed if (row["dataset"], row["split"]) == (dataset, split)]
        if dataset == "appworld":
            axis.bar([index - 0.2 for index in range(len(data))], [row["score_percent"] for row in data], width=0.38, color="#28668a", label="TGC")
            axis.bar([index + 0.2 for index in range(len(data))], [row["metrics"]["SGC"] for row in data], width=0.38, color="#b8732e", label="SGC")
            axis.legend(frameon=False)
        else:
            axis.bar(range(len(data)), [row["score_percent"] for row in data], color="#28668a")
        axis.set_xticks(range(len(data)), [LABELS[row["method"]] for row in data], rotation=35, ha="right")
        axis.set_ylim(0, 105)
        axis.set_ylabel("FiNER accuracy (%)" if dataset == "finer" else "Goal completion (%)")
        axis.set_title(f"{dataset}: {split}\n{data[0]['count']} held-out tasks")
        for index, row in enumerate(data):
            offset = -0.2 if dataset == "appworld" else 0
            axis.text(index + offset, row["score_percent"] + 1.2, f"{row['score_percent']:.1f}", ha="center", fontsize=7)
            if dataset == "appworld":
                axis.text(index + 0.2, row["metrics"]["SGC"] + 1.2, f"{row['metrics']['SGC']:.1f}", ha="center", fontsize=7)
    fig.tight_layout()
    paths = []
    for extension in ("pdf", "png"):
        path = output / f"formal_scores.{extension}"
        fig.savefig(path, dpi=300)
        paths.append(str(path))
    plt.close(fig)
    deltas = []
    for row in report["paired_comparisons"]:
        if row["status"] == "complete":
            for metric, values in row["metrics"].items():
                deltas.append((f"{row['dataset']} {row['split']} {metric}: {LABELS[row['method']]} vs {LABELS[row['reference']]}", values))
    if deltas:
        fig, axis = plt.subplots(figsize=(9, max(3.5, len(deltas) * 0.32)))
        for index, (_, values) in enumerate(deltas):
            axis.plot([values["ci_low_pp"], values["ci_high_pp"]], [index, index], color="#28668a", linewidth=1.5)
            axis.plot(values["delta_pp"], index, "o", color="#28668a", markersize=4)
        axis.axvline(0, color="#555555", linestyle="--", linewidth=0.8)
        axis.set_yticks(range(len(deltas)), [label for label, _ in deltas])
        axis.invert_yaxis()
        axis.set_xlabel("Paired difference (percentage points), 95% bootstrap interval")
        fig.tight_layout()
        for extension in ("pdf", "png"):
            path = output / f"paired_differences.{extension}"
            fig.savefig(path, dpi=300)
            paths.append(str(path))
        plt.close(fig)
    return {"status": "complete", "paths": paths, "note": "Only completed saved formal evaluations are plotted"}


def write_tex(path: Path, report: dict[str, Any]) -> None:
    completed = [row for row in report["formal_results"] if row["status"] == "complete"]
    lines = ["% Generated by scripts/analyze_results.py; do not edit numerical values by hand."]
    if completed:
        lines += [r"\begin{table}[htbp]", r"\centering\small", r"\begin{tabular}{lllrrr}", r"\toprule",
                  r"Dataset & Split & Method & Tasks & Main (\%) & SGC (\%) \\", r"\midrule"]
        for row in completed:
            split = row["split"].replace("_", r"\_")
            sgc = f"{row['metrics']['SGC']:.2f}" if row["dataset"] == "appworld" else "---"
            lines.append(f"{row['dataset']} & {split} & {LABELS[row['method']]} & {row['count']} & {row['score_percent']:.2f} & {sgc} " + r"\\")
        lines += [r"\bottomrule", r"\end{tabular}",
                  r"\caption{Completed frozen formal evaluations. Main score is FiNER mean token-match accuracy or AppWorld TGC. Monetary cost is unknown.}",
                  r"\label{tab:generated-formal-results}", r"\end{table}"]
    else:
        lines.append("% No completed formal evaluations exist; no numerical result table is generated.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def write_markdown(path: Path, report: dict[str, Any]) -> None:
    """Render the saved evidence into a project report without loading traces."""
    completed = sum(row["status"] == "complete" for row in report["formal_results"])
    pending = len(report["formal_results"]) - completed

    def display(value: Any) -> str:
        return "未知" if value is None else str(value)

    lines = ["# 实验结果与资源核算", "",
             "本文件由 `scripts/analyze_results.py` 根据已保存的评估和计费证据生成。",
             "重新运行分析即可刷新；进行中的调用可能使本快照随后过时。", "",
             f"生成时间（UTC）：`{report.get('generated_at_utc', '未知')}`。",
             "运行中事件文件与ledger为先后读取的快照；最终交付前应在实验结束后重新生成。", "",
             f"正式评估：{completed} 项完成，{pending} 项待完成。",
             "待完成的实验不记为零分，验证集预实验也不替代最终测试。",
             "当前结果不能证明复现了原论文分数；模型、数据范围和实现差异必须共同考虑。", "",
             "运行可靠性修订另见 `runs/OPERATIONAL_AMENDMENTS.json` 与 `docs/RECOVERY_AUDIT.md`。",
             "后续启动的包装器对已记账的传输失败最多补试一次相同请求；旧尝试保持原状，",
             "各尝试的实际恢复开销和未知用量均保留，不能称为完全相同的基础设施运行历史。", "",
             f"研究登记摘要：`{report.get('study_registry_digest') or '未登记'}`。",
             f"配对 bootstrap：{report['bootstrap_repeats']} 次，随机种子 {report['bootstrap_seed']}。", "",
             "## 验证选择与最终效果", "",
             "正式选择状态、验证标量和选中版本另见[学习机制审计](learning_audit.md)；",
             "选择完成数与下方最终测试完成数是不同进度，API调用记录完整也不代表选择完成。",
             "AppWorld 若空上下文已经达到验证满分，后续候选在同一指标上没有提升空间；",
             "严格提升、平分保留原版本的规则可正确选中 epoch 0 的空 ACE playbook。",
             "这说明选择流程未采用新playbook，不说明学习流程没有执行或学习机制普遍无效。",
             "若最终选中空库，不能把该臂结果解释成非空 learned playbook 的贡献。",
             "本次已观察证据和解释边界见[解释审查记录](INTERPRETATION_REVIEW.md)。", "",
             "## 正式结果", "",
             "| 数据集 | 划分 | 方法 | 状态 | 测试任务数 | 主指标（%） | SGC（%） |",
             "| --- | --- | --- | --- | ---: | ---: | ---: |"]
    for row in report["formal_results"]:
        ready = row["status"] == "complete"
        metric = f"{row['score_percent']:.2f}" if ready else "待完成"
        sgc = (f"{row['metrics']['SGC']:.2f}" if ready else "待完成") if row["dataset"] == "appworld" else "—"
        lines.append(f"| {row['dataset']} | {row['split']} | {LABELS[row['method']]} | "
                     f"{'完成' if ready else '待完成'} | {row.get('count', '待完成')} | {metric} | {sgc} |")
    lines += ["", "FiNER 主指标为上游评估器的平均逐例 token-match accuracy；AppWorld 主指标为 TGC，",
              "SGC 要求同一场景的三个任务全部成功。AppWorld 每个测试划分仅含三个登记场景。", "",
              "## 调用与恢复开销", "",
              "`selected_work` 是当前标准目录中的工作；`recovery_overhead` 是声明保留的旧尝试；",
              "`all_attempts` 是二者并集。统计记录完整不等于学习或最终评估已经完成。", "",
              "| 数据集 | 方法 | 范围 | 逻辑调用 | 新 API 调用 | 缓存命中 | 已知成功 API token | 用量未知请求 |",
              "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for arm in report["accounting"]:
        for scope in ("selected_work", "recovery_overhead", "all_attempts"):
            row = arm[scope]
            tokens = (row.get("api_tokens") or {}).get("total_tokens")
            unknown = row["provider_ledger"].get("requests_with_unknown_tokens")
            lines.append(f"| {arm['dataset']} | {LABELS[arm['method']]} | {scope} | "
                         f"{display(row.get('logical_calls'))} | {display(row.get('api_calls'))} | "
                         f"{display(row.get('cache_hit_calls'))} | {display(tokens)} | {display(unknown)} |")
    lines += ["", "API token 仅为成功、未命中缓存响应的已知小计，不能当作包含未知失败请求的总用量。",
              "同一 purpose 前缀被重用时，只能在 `all_attempts` 中准确合并请求状态；",
              "各尝试的 ledger 归属显示为未知。历史事件复制会去重，原尝试的记录保留。",
              "ledger 与完成事件是同一调用的两种证据，不能相加。货币成本始终为未知。", "",
              "缓存命中代表曾有相同请求的响应可复用；某臂新 API 调用为零不意味着该算法无需计算或免费。",
              "逻辑调用与 token 只覆盖已记录的完成调用，包含通过完成接口复用的缓存响应。",
              "整条 AppWorld episode 直接复用可跳过完成接口而不产生新event，因此这些数值不是完整算法工作量。",
              "分阶段明细见 `accounting.csv`；候选/任务处理进度另见学习审计。",
              "重试和人工恢复的新HTTP尝试不能因purpose相同而去重；用量未知请求包括uncertain或尚未结算的reserved，",
              "既不能当成零token，也不能据此断言均已收费或均未收费。",
              "调用耗时相加可能存在并行重叠，不能当作流程总时长。", "",
              "## 中转站输出上限证据", ""]
    global_ledger = report.get("provider_ledger_all_recorded_requests", {})
    guards = global_ledger.get("output_guard_metadata")
    if guards is None:
        lines += ["请求账本不可用，输出上限及原始flag计数未知。", ""]
    else:
        flags = guards["raw_flags"]
        lines += [f"以下为整个账本（含预实验和诊断）的原始元数据，不能再加到各方法用量之上。",
                  f"可同时核对实际输出usage和请求上限的记录有 {guards['requests_with_usage_and_requested_cap']} 条，",
                  f"其中 {guards['reported_completion_exceeds_requested_cap']} 条实际输出超过请求值。", "",
                  "| 原始元数据flag | true | false | 未记录 |", "| --- | ---: | ---: | ---: |"]
        for key in OUTPUT_FLAG_KEYS:
            value = flags[key]
            lines.append(f"| {key} | {value['true']} | {value['false']} | {value['unrecorded']} |")
        lines += ["", "这些flag来自原始ledger元数据，完成事件不保存这些flag。",
                  "历史响应后来在内存中按新策略重新接受，不会改写旧ledger的reservation标记；",
                  "原始accepted计数不能代表所有缓存重新接受的次数，未记录也不能解释为false。", ""]
    lines += [
              "## 协议与解释范围", "",
              "测试前修订的证据和接受条件见 `docs/PRETEST_REVISION_2.md`，",
              "机制差异见项目方法文档。修订后的所有正式臂须使用新的登记身份重新完成选择，",
              "旧尝试只保留为开发与恢复证据，不能提升为最终分数。", "",
              "模型名由中转站报告，其实际底层模型与原论文模型的等价性未经验证。",
              "请求的输出 token 数不是已验证的计费上限；按实际返回 usage 记账，价格未知时不推算金额。",
              "修订规定 AppWorld 给学习器的训练轨迹采用有记录的确定性裁剪，完整原轨迹保留；",
              "该差异可能影响学习，不能声称逐项严格复现原论文。", "",
              "本项目还采用过滤/抽样后的FiNER数据、AppWorld匹配提示、文本归一化ACE去重和受限MCE工程工具。",
              "因此它检验的是明确记录的受控实现，不能用与原论文分数相同或不同来单独判定复现正确与否。", "",
              "FiNER 按例配对重采样，AppWorld 按完整三任务场景重采样；",
              "区间仅描述当前选中学习产物的测试样本不确定性。一次学习运行不能估计训练随机性，",
              "固定数据抽样种子不保证中转站模型输出确定。每个AppWorld测试划分仅三个场景，SGC每个场景改变33.3个百分点；",
              "bootstrap区间可能退化，零宽区间不证明真实不确定性为零，包含零也不证明方法等效。",
              "多个比较不作多重检验校正后的显著性声明。", ""]
    path.write_text("\n".join(lines))


def write_reports(report: dict[str, Any], output: Path, *, tex_output: Path | None = None, figures: bool = True) -> None:
    output.mkdir(parents=True, exist_ok=True)
    report["figures"] = make_figures(report, output / "figures") if figures else {"status": "disabled", "paths": []}
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    result_rows = [{**row, "SGC": row.get("metrics", {}).get("SGC")} for row in report["formal_results"]]
    write_csv(output / "results.csv", result_rows,
              ["dataset", "split", "method", "status", "count", "score_percent", "SGC", "format_errors", "actual_monetary_cost", "evaluation_sha256"])
    comparisons = []
    for row in report["paired_comparisons"]:
        if row["status"] == "complete":
            comparisons += [{**row, "metric": metric, **values} for metric, values in row["metrics"].items()]
        else:
            comparisons.append(row)
    write_csv(output / "paired_comparisons.csv", comparisons,
              ["dataset", "split", "method", "reference", "status", "metric", "delta_pp", "ci_low_pp", "ci_high_pp", "resampling_unit", "resampling_units", "repeats", "seed"])
    accounts = []
    for row in report["accounting"]:
        for work_scope in ("selected_work", "recovery_overhead", "all_attempts"):
            scope_row = row[work_scope]
            records = [{**scope_row, "phase": "ALL"}] + [{**phase_row, "phase": phase}
                                                           for phase, phase_row in scope_row.get("by_phase", {}).items()]
            for flat in records:
                flat.update(dataset=row["dataset"], method=row["method"], work_scope=work_scope)
                for group in ("logical", "api", "cache_hit"):
                    for token in TOKEN_KEYS:
                        flat[f"{group}_{token}"] = (flat.get(group + "_tokens") or {}).get(token)
                ledger = flat.get("provider_ledger", {})
                flat["provider_ledger_status"] = ledger.get("status")
                flat["provider_requests"] = ledger.get("requests")
                flat["requests_with_unknown_tokens"] = ledger.get("requests_with_unknown_tokens")
                flat["unknown_request_tokens"] = ledger.get("unknown_request_tokens")
                flat["uncertain_requests"] = ledger.get("by_status", {}).get("uncertain", 0) if ledger.get("status") == "complete" else None
                flat["reserved_requests"] = ledger.get("by_status", {}).get("reserved", 0) if ledger.get("status") == "complete" else None
                for token in TOKEN_KEYS:
                    flat["ledger_known_" + token] = (ledger.get("known_request_token_subtotal") or {}).get(token)
                guards = ledger.get("output_guard_metadata") or {}
                flat["ledger_cap_assessable_requests"] = guards.get("requests_with_usage_and_requested_cap")
                flat["ledger_completion_exceeds_requested_cap"] = guards.get("reported_completion_exceeds_requested_cap")
                for key in OUTPUT_FLAG_KEYS:
                    flat["ledger_raw_" + key] = guards.get("raw_flags", {}).get(key, {}).get("true")
                    flat["ledger_unrecorded_" + key] = guards.get("raw_flags", {}).get(key, {}).get("unrecorded")
                accounts.append(flat)
    write_csv(output / "accounting.csv", accounts,
              ["dataset", "method", "work_scope", "phase", "status", "logical_calls", "api_calls", "cache_hit_calls"] +
              [f"{group}_{token}" for group in ("logical", "api", "cache_hit") for token in TOKEN_KEYS] +
              [f"{group}_summed_call_elapsed_seconds" for group in ("logical", "api", "cache_hit")] +
              ["provider_ledger_status", "provider_requests", "uncertain_requests", "reserved_requests", "requests_with_unknown_tokens", "unknown_request_tokens"] +
              ["ledger_known_" + token for token in TOKEN_KEYS] +
              ["ledger_cap_assessable_requests", "ledger_completion_exceeds_requested_cap"] +
              ["ledger_raw_" + key for key in OUTPUT_FLAG_KEYS] +
              ["ledger_unrecorded_" + key for key in OUTPUT_FLAG_KEYS] +
              ["actual_monetary_cost", "pricing_status", "scope", "caveat"])
    write_markdown(output / "EXPERIMENT_REPORT.md", report)
    if tex_output is not None:
        write_tex(tex_output, report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--tex-output", type=Path, help="optional explicit LaTeX export; disabled by default")
    parser.add_argument("--repeats", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20261123)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    try:
        report = analyze(root, repeats=args.repeats, seed=args.seed)
        output = args.output or root / "reports"
        write_reports(report, output, tex_output=args.tex_output, figures=not args.no_figures)
    except (AnalysisError, OSError, json.JSONDecodeError, sqlite3.Error) as exc:
        parser.exit(2, f"Analysis refused inconsistent/incomplete evidence: {exc}\n")
    complete = sum(row["status"] == "complete" for row in report["formal_results"])
    print(json.dumps({"completed_formal_evaluations": complete, "pending_formal_evaluations": len(report["formal_results"]) - complete,
                      "output": str(output), "figures": report["figures"], "actual_monetary_cost": None}, indent=2))


if __name__ == "__main__":
    main()
