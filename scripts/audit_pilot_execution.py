#!/usr/bin/env python3
"""Offline metadata/train-only cross-check; never runs a model or edits a run."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_digest(value):
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True,
                     separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def audit(run):
    from rsi.training_evidence import TrainingEvidenceStore, CORE, SCHEMA
    reg = read(run / "registry.json")
    checks, failures = {}, []
    checks["registry_digest"] = canonical_digest(reg) == read(run / "registry_digest.json")["digest"]
    mismatches = [name for group in ("implementation_hashes", "orchestration_hashes")
                  for name, expected in reg[group].items() if sha(ROOT / name) != expected]
    checks["registered_sources"] = not mismatches
    checks["semantic_protocol"] = sha(ROOT / "docs/LOCAL_PILOT_SEMANTIC_AUDIT.md") == reg["semantic_review_protocol_sha256"]
    # Only accounting metadata is used from requests. Do not inspect solver prompts,
    # predictions, development task files, or any final/test files.
    generations = [json.loads(line) for line in (run / "server/generations.jsonl").read_text().splitlines()]
    identity = read(run / "server/server_identity.json")
    checks["server_identity"] = all(identity.get(key) == reg["provider"].get(key) for key in
        ("model", "model_path", "model_revision", "context_limit_tokens", "max_output_tokens",
         "enable_thinking", "seed", "generation_protocol")) and identity.get("dtype") == "bfloat16"
    checks["generation_payloads"] = all(
        row["payload"].get("model") == reg["provider"]["model"] and
        row["payload"].get("max_tokens") == reg["provider"]["max_output_tokens"] and
        row["payload"].get("generation_protocol") == reg["provider"]["generation_protocol"] and
        row["payload"].get("temperature") == 0 and row["payload"].get("top_p") == 1 and
        row["payload"].get("seed") == reg["provider"]["seed"] and
        row["payload"].get("chat_template_kwargs") == {"enable_thinking": False}
        for row in generations)
    server = {row["request_id"]: {"status": row["status"],
        "usage": row.get("response", {}).get("usage"),
        "finish": row.get("response", {}).get("choices", [{}])[0].get("finish_reason"),
        "eos": row.get("ended_with_eos"),
        "seconds": row.get("generation_seconds")}
        for row in generations}
    checks["unique_server_request_ids"] = len(server) == len(generations)
    with sqlite3.connect((run / "usage.sqlite3").as_uri() + "?mode=ro", uri=True) as db:
        records = db.execute("SELECT status,metadata,response FROM requests").fetchall()
        holds = db.execute("SELECT reason FROM holds WHERE id=1").fetchall()
    statuses, purposes, tokens = Counter(), Counter(), Counter()
    client_ids, response_failures = set(), []
    max_prompt, max_total, think_tokens, incomplete = 0, 0, 0, []
    for status, metadata_text, response_text in records:
        meta = json.loads(metadata_text)
        statuses[status] += 1
        purposes[meta.get("purpose")] += 1
        if status != "complete" or not response_text:
            incomplete.append(status)
            continue
        out = json.loads(response_text)["metadata"]
        rid = out.get("provider_request_id")
        client_ids.add(rid)
        srv = server.get(rid)
        if not srv or out.get("usage") != srv["usage"] or srv["finish"] != "stop" or not srv["eos"]:
            response_failures.append(rid)
        usage = out.get("usage", {})
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            tokens[key] += usage.get(key, 0)
        max_prompt = max(max_prompt, usage.get("prompt_tokens", 0))
        max_total = max(max_total, usage.get("prompt_tokens", 0) + reg["provider"]["max_output_tokens"])
        think_tokens += out.get("think_open_count", 0) + out.get("think_close_count", 0)
        if out.get("parser_error") or out.get("output_usable") is not True:
            response_failures.append(rid)
        if meta.get("prompt_tokens_checked") != usage.get("prompt_tokens"):
            response_failures.append(rid)
    checks["request_budget"] = len(records) <= reg["budgets"]["actual_generations_all_arms"]
    checks["complete_ledger"] = not incomplete and not holds and bool(records)
    checks["server_client_bijection"] = len(client_ids) == len(server) == len(records) and client_ids == set(server)
    checks["response_usage_eos_parser"] = not response_failures and not think_tokens
    checks["token_capacity"] = max_total <= reg["provider"]["context_limit_tokens"]
    # Inspect learner inputs only. Solver text is not used in semantic audits.
    training_records = {}
    for dataset, methods in reg["arms"].items():
        for method in methods:
            for path in (run / f"{dataset}_{method}" / "training_evidence").glob("*.json"):
                training_records[path.stem] = read(path)
    roles, role_rows, role_errors = Counter(), [], []
    for generation in generations:
        messages = generation["payload"]["messages"]
        system = messages[0].get("content", "") if messages and messages[0]["role"] == "system" else ""
        role = next((name for name in ("ACE Reflector", "ACE Curator", "MCE meta-agent", "MCE base-agent")
                     if name in system), None)
        if role is None:
            continue
        roles[role] += 1
        markers = []
        expected_keys = {"ACE Reflector": {"task", "training_rollout", "playbook"},
            "ACE Curator": {"task", "training_rollout", "reflection", "playbook"},
            "MCE meta-agent": {"task", "history", "prior_best_files"},
            "MCE base-agent": {"task", "skill", "prior_best_files", "training_rollouts"}}
        initial = json.loads(messages[1]["content"])
        if set(initial) != expected_keys[role]:
            role_errors.append(generation["request_id"])
        def inspect(value):
            if isinstance(value, dict):
                if "_training_evidence" in value:
                    rid = value["_training_evidence"].get("record_id")
                    markers.append(rid)
                    original = training_records.get(rid)
                    if original is None or {key: value[key] for key in CORE if key in value} != {
                            key: original[key] for key in CORE if key in original}:
                        role_errors.append(generation["request_id"])
                    elif original.get("trajectory"):
                        try:
                            assert len(value["step_table"]) == len(original["trajectory"])
                            for index, step in enumerate(original["trajectory"]):
                                saved = value["step_table"][index]
                                assert saved[:2] == [step["steps"], step["done"]]
                                assert value["code_table"][saved[2]] == step["code"]
                                assert value["observation_previews"][saved[3]] == step["observation"].encode()[:128].decode(errors="ignore")
                        except (AssertionError, KeyError, IndexError, TypeError):
                            role_errors.append(generation["request_id"])
                    if original is not None and original.get("split") != "train":
                        role_errors.append(generation["request_id"])
                for child in value.values():
                    inspect(child)
            elif isinstance(value, list):
                for child in value:
                    inspect(child)
        for message in messages:
            if message["role"] == "user":
                try:
                    inspect(json.loads(message["content"]))
                except ValueError:
                    pass
        input_tokens = generation.get("response", {}).get("usage", {}).get("prompt_tokens", 0)
        evidence_role = role != "MCE meta-agent"
        if evidence_role and not markers:
            role_errors.append(generation["request_id"])
        role_rows.append({"request_id": generation["request_id"], "role": role,
            "evidence_records": markers, "prompt_tokens": input_tokens,
            "with_output_and_dialogue_reserves": input_tokens + 4096 + (4096 if evidence_role else 0),
            "has_frozen_contract": "All model weights are FROZEN" in system,
            "has_evidence_contract": "TRAINING EVIDENCE ACCESS" in system})
    checks["learner_input_core_exact"] = not role_errors
    checks["learner_contract_and_capacity"] = all(row["has_frozen_contract"] and
        row["with_output_and_dialogue_reserves"] <= reg["provider"]["context_limit_tokens"] and
        (row["has_evidence_contract"] or row["role"] == "MCE meta-agent") for row in role_rows)
    arm_rows = []
    for dataset, methods in reg["arms"].items():
        for method in methods:
            work = run / f"{dataset}_{method}"
            counts, errors, reads = Counter(), [], []
            store = TrainingEvidenceStore(work / "training_evidence", allowed_task_ids=reg["task_ids"][dataset]["train"],
                                          page_bytes=reg["protocols"][dataset]["evidence_page_bytes"])
            for path in sorted((work / "training_evidence").glob("*.json")):
                raw = read(path)
                try:
                    store._load(path.stem)
                except Exception as exc:
                    errors.append({"file": str(path.relative_to(ROOT)), "error": type(exc).__name__})
                counts["records"] += 1
                counts["steps"] += len(raw.get("trajectory", []))
            views = []
            for path in sorted((work / "learning").glob("epoch_*/item_*/generator.json")):
                views.append((path, read(path)["rollout"]))
            for path in sorted((work / "learning").glob("iteration_*/*/train.json")):
                for view in read(path).get("rollouts", []):
                    views.append((path, view))
            for path, view in views:
                try:
                    marker = view["_training_evidence"]
                    raw = store._load(marker["record_id"])
                    expected_core = {k: raw[k] for k in CORE if k in raw}
                    assert {k: view[k] for k in CORE if k in view} == expected_core
                    assert marker["raw_sha256"] == canonical_digest(raw)
                    for index, step in enumerate(raw.get("trajectory", [])):
                        saved = view["step_table"][index]
                        assert saved[:2] == [step["steps"], step["done"]]
                        assert view["code_table"][saved[2]] == step["code"]
                        obs = step["observation"]
                        assert view["observation_previews"][saved[3]] == obs.encode()[:128].decode(errors="ignore")
                    counts["views_verified"] += 1
                except Exception as exc:
                    errors.append({"file": str(path.relative_to(ROOT)), "error": type(exc).__name__})
            access = work / "evidence_access.jsonl"
            if access.exists():
                for line in access.read_text().splitlines():
                    row = json.loads(line)
                    reads.append(row)
                    if "error" in row["result"]:
                        counts["denied_reads"] += 1
                        continue
                    try:
                        args = {k: v for k, v in row["request"].items() if k != "tool"}
                        assert store.read(**args) == row["result"]
                        counts["pages_verified"] += 1
                    except Exception as exc:
                        errors.append({"file": str(access.relative_to(ROOT)), "error": type(exc).__name__})
            calls_path = work / "learning/calls.json"
            calls = read(calls_path) if calls_path.exists() else {}
            logical = calls.get("llm_calls", calls.get("attempted_calls", 0))
            result_path = work / "result.json"
            result = read(result_path) if result_path.exists() else {}
            events_path = work / "completion_events.jsonl"
            events = [json.loads(s) for s in events_path.read_text().splitlines()] if events_path.exists() else []
            row = {"arm": work.name, "status": result.get("status", "unfinished"), "evidence": dict(counts),
                "evidence_reads": len(reads), "logical_learner_calls": logical, "calls": calls,
                "events": len(events), "cache_hits": sum(e.get("cache_hit") is True for e in events),
                "uncached_events": sum(e.get("cache_hit") is False for e in events),
                "errors": errors, "elapsed_seconds": result.get("learning_seconds"),
                "budgets_ok": logical <= 50 and len(reads) <= 60 and
                    result.get("learning_seconds", 0) <= reg["protocols"][dataset]["max_run_seconds"] + 120}
            arm_rows.append(row)
    checks["all_arms_complete"] = all(a["status"] == "complete" for a in arm_rows)
    checks["train_evidence_verified"] = not any(a["errors"] for a in arm_rows)
    checks["arm_budgets"] = all(a["budgets_ok"] for a in arm_rows)
    checks["events_match_ledger"] = sum(a["uncached_events"] for a in arm_rows) == len(records)
    return {"as_of_utc": datetime.now(timezone.utc).isoformat(), "registry_digest": canonical_digest(reg),
        "checks": checks, "passed": all(checks.values()), "code_mismatches": mismatches,
        "server_generations": len(server), "ledger_requests": len(records), "ledger_statuses": dict(statuses),
        "purposes": dict(purposes), "tokens": dict(tokens), "max_prompt_tokens": max_prompt,
        "max_prompt_plus_output_reserve": max_total, "think_boundary_count": think_tokens,
        "response_failures": response_failures, "arms": arm_rows,
        "learner_roles": dict(roles), "learner_request_checks": role_rows, "learner_input_errors": role_errors,
        "scope": "Metadata accounting and train evidence only. No semantic use of development predictions or test/final contents.",
        "limitation": "Offline records and frozen source audit cannot prove absence of every possible filesystem read."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.run.resolve())
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("as_of_utc", "checks", "server_generations", "ledger_requests", "tokens")}, ensure_ascii=False))
