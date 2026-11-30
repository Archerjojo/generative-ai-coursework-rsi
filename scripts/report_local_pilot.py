#!/usr/bin/env python3
"""Summarize one registered local pilot without models, credentials, or writes to runs.

The automatic checks cover completion, identity and saved mechanism structure.
They cannot establish that generated lessons/skills are useful or scientifically
appropriate; a separate semantic review is always required before formal study.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3


TOKEN_KEYS = ("prompt_tokens", "completion_tokens", "total_tokens")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(value) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def token_accounting(records: list[tuple]) -> dict:
    """Retain known subtotals without treating incomplete usage as zero."""
    groups = {}
    for status, purpose, usage_text in records:
        group = groups.setdefault(purpose or "unspecified", {
            "requests": 0, "by_status": {}, "missing_usage_requests": 0,
            "known_token_subtotal": dict.fromkeys(TOKEN_KEYS, 0)})
        group["requests"] += 1
        group["by_status"][status] = group["by_status"].get(status, 0) + 1
        usage = json.loads(usage_text) if usage_text is not None else None
        if usage is not None and not isinstance(usage, dict):
            raise ValueError("Invalid local token usage")
        if usage is None or any(key not in usage for key in TOKEN_KEYS):
            group["missing_usage_requests"] += 1
        for key in TOKEN_KEYS:
            if usage is not None and key in usage:
                value = usage[key]
                if type(value) is not int or value < 0:
                    raise ValueError("Invalid local token count")
                group["known_token_subtotal"][key] += value
    for group in groups.values():
        group["all_request_tokens"] = (None if group["missing_usage_requests"]
                                       else dict(group["known_token_subtotal"]))
    return groups


def read_ledger(run_dir: Path, registry: dict) -> dict:
    ledger = Path(registry["provider"]["ledger_file"]).resolve()
    # Do not fall back to a paid-provider ledger or another revision's database.
    if ledger.parent != run_dir.resolve():
        raise ValueError("Pilot ledger must belong to the selected run directory")
    if not ledger.exists():
        return {"status": "missing", "requests": 0, "by_status": {},
                "by_purpose": {}, "all_complete": False}
    with sqlite3.connect(ledger.as_uri() + "?mode=ro", uri=True) as db:
        if db.execute("SELECT backend FROM local_backend WHERE id=1").fetchone() != ("local_openai",):
            raise ValueError("Not a local inference ledger")
        records = db.execute("""SELECT status, json_extract(metadata, '$.purpose'),
            json_extract(response, '$.metadata.usage') FROM requests""").fetchall()
        hold = db.execute("SELECT reason FROM holds WHERE id=1").fetchone()
        limit = db.execute("SELECT max_requests FROM limits WHERE id=1").fetchone()
    statuses = dict(Counter(row[0] for row in records))
    groups = token_accounting(records)
    return {"status": "read_only_snapshot", "requests": len(records), "by_status": statuses,
            "by_purpose": groups, "max_requests": limit[0] if limit else None,
            "halt_reason": hold[0] if hold else None,
            "all_complete": bool(records) and set(statuses) == {"complete"} and not hold
                and not any(row["missing_usage_requests"] for row in groups.values()),
            "api_charge_cny": 0, "electricity_and_hardware_cost": None,
            "accounting_scope": "actual uncached requests; cached responses are not new requests"}


def mechanism_structure(workspace: Path, method: str, protocol: dict, manifest: dict | None) -> dict:
    if method == "baseline":
        return {"kind": "baseline", "structure_complete": True}
    if method == "ace":
        items = sorted((workspace / "learning").glob("epoch_*/item_*/record.json"))
        expected = len((manifest or {}).get("train_ids", [])) * protocol["ace_epochs"]
        statuses = Counter(read_json(path).get("status", "unknown") for path in items)
        missing = []
        for path in items:
            parent = path.parent
            for name, pattern in (("generator", "generator.json"),
                                  ("reflector", "reflector_*.json"),
                                  ("curator", "curator_*.json")):
                if not any(parent.glob(pattern)):
                    missing.append(str(parent.relative_to(workspace)) + ":" + name)
        return {"kind": "ace", "expected_train_items": expected, "saved_train_items": len(items),
                "by_status": dict(statuses), "missing_role_artifacts": missing,
                "structure_complete": bool(expected) and len(items) == expected
                    and set(statuses) == {"complete"} and not missing}
    if method == "mce":
        records = sorted((workspace / "learning").glob("iteration_*/record.json"))
        rows = []
        for path in records:
            record = read_json(path)
            parent = path.parent
            trace = record.get("engineering_trace", [])
            rows.append({"iteration": record.get("iteration"), "status": record.get("status"),
                "has_meta_call": (parent / "meta_call.json").exists(),
                "base_calls": len(list(parent.glob("base_call_*.json"))),
                "has_skill": bool(record.get("skill", "").strip()),
                "context_files": sorted(record.get("files", {})),
                "engineering_actions": [step.get("action") for step in trace],
                "train_score": record.get("train_score"), "val_score": record.get("val_score")})
        complete = bool(rows) and len(rows) == protocol["mce_iterations"] and all(
            row["status"] == "complete" and row["has_meta_call"] and row["base_calls"]
            and row["has_skill"] and row["context_files"]
            and any(action in {"finish", "finish_bundle"} for action in row["engineering_actions"])
            for row in rows)
        return {"kind": "mce", "expected_iterations": protocol["mce_iterations"],
                "iterations": rows, "structure_complete": complete}
    return {"kind": method, "structure_complete": False}


def summarize_arm(run_dir: Path, dataset: str, method: str, registry: dict) -> dict:
    workspace = run_dir / (dataset + "_" + method)
    protocol = {**registry["protocols"][dataset], "method": method}
    manifest_path = workspace / "experiment.json"
    manifest = read_json(manifest_path) if manifest_path.exists() else None
    result_path = workspace / "result.json"
    result = read_json(result_path) if result_path.exists() else None
    provider = dict(registry["provider"])
    provider["cache_namespace"] += f":{dataset}:seed-{protocol['seed']}"
    # Manifests expand dataclass defaults; require every explicitly registered
    # setting rather than assuming omission means a compatible value.
    identity_ok = bool(manifest) and manifest.get("protocol") == protocol and (
        manifest.get("implementation_hashes") == registry["implementation_hashes"]) and all(
        manifest.get("provider", {}).get(key) == value for key, value in provider.items())
    row = {"arm": workspace.name, "dataset": dataset, "method": method,
           "status": (result or {}).get("status", "unfinished" if workspace.exists() else "not_started"),
           "score_is_completed_method_result": (result or {}).get("status") == "complete",
           "identity_matches_registry": identity_ok,
           "selected_validation_score": (result or {}).get("score"),
           "learning_seconds": (result or {}).get("learning_seconds"),
           "stop_reason": (result or {}).get("stop_reason"),
           "best_epoch": (result or {}).get("best_epoch"),
           "best_iteration": (result or {}).get("best_iteration"),
           "final_test_completed": (result or {}).get("final_test_completed"),
           "train_count": len((manifest or {}).get("train_ids", [])),
           "validation_count": len((manifest or {}).get("val_ids", []))}
    row["mechanism"] = mechanism_structure(workspace, method, protocol, manifest)
    # All cached validation contexts are listed separately; their counts must
    # not be added and mistaken for independent examples or repetitions.
    row["validation_evaluations"] = []
    for path in sorted((workspace / "metrics" / "val").glob("*.json")):
        metric = read_json(path)
        row["validation_evaluations"].append({"artifact": str(path.relative_to(run_dir)),
            **{key: metric[key] for key in ("count", "correct", "score", "format_errors", "metrics")
               if key in metric}})
    events_path = workspace / "completion_events.jsonl"
    events = []
    if events_path.exists():
        # The runner appends each event once. Ignore only an incomplete final
        # line during an active run; never hide malformed completed lines.
        lines = events_path.read_text().splitlines(keepends=True)
        for index, line in enumerate(lines):
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                if index != len(lines)-1 or line.endswith("\n"):
                    raise
    row["completion_events"] = {"count": len(events),
        "cache_hits": sum(event.get("cache_hit") is True for event in events),
        "uncached": sum(event.get("cache_hit") is False for event in events)}
    row["unexpected_test_artifacts"] = [str(path.relative_to(workspace)) for pattern in
        ("evaluation_test*.json", "metrics/test*/*.json", "frozen.json") for path in workspace.glob(pattern)]
    return row


def snapshot(run_dir: Path) -> dict:
    run_dir = run_dir.resolve()
    registry = read_json(run_dir / "registry.json")
    if registry.get("final_test_allowed") is not False:
        raise ValueError("This report accepts only isolated pilots with tests forbidden")
    calculated_digest = digest(registry)
    digest_path = run_dir / "registry_digest.json"
    recorded_digest = read_json(digest_path).get("digest") if digest_path.exists() else None
    rows = [summarize_arm(run_dir, dataset, method, registry)
            for dataset, methods in registry["arms"].items() for method in methods]
    ledger = read_ledger(run_dir, registry)
    checks = {"registry_digest_matches": recorded_digest == calculated_digest,
        "all_registered_arms_complete": bool(rows) and all(row["status"] == "complete" for row in rows),
        "all_arm_identities_match": bool(rows) and all(row["identity_matches_registry"] for row in rows),
        "mechanism_artifacts_complete": bool(rows) and all(row["mechanism"]["structure_complete"] for row in rows),
        "no_final_test_or_freeze": all(row["final_test_completed"] in {None, False}
            and not row["unexpected_test_artifacts"] for row in rows),
        "local_request_accounting_clean": ledger["all_complete"]}
    return {"generated_utc": datetime.now(timezone.utc).isoformat(), "run_directory": str(run_dir),
        "registry_kind": registry.get("kind"), "registry_digest": calculated_digest,
        "model": {key: registry["provider"].get(key) for key in ("model", "model_revision", "model_path",
            "context_limit_tokens", "max_output_tokens", "enable_thinking", "temperature", "top_p", "seed", "answer_parser")},
        "arms": rows, "ledger": ledger, "automatic_checks": checks,
        "automatic_checks_passed": all(checks.values()),
        "semantic_review_required": True, "formal_study_registered": False,
        "scope": "fixed train/development pilot only; no final-test evidence; not original-model reproduction",
        "caveats": ["自动检查只确认结构与账目；必须另行审查经验、skill和solver上下文的内容及角色分离。",
            "小样本开发集成绩用于验证可运行性，不支持显著性或方法优劣结论。",
            "同一数据集方法间共享确定性响应缓存；不能视为独立重复或等调用预算实验。",
            "API费用为0；电费、设备与时间成本未估算。",
            "不要求ACE/MCE产生正提升；正式研究需另行登记、冻结，并遵守最终测试屏障。"]}


def markdown(report: dict) -> str:
    lines = ["# 本地 Qwen3 预实验自动汇总", "", f"生成时间：{report['generated_utc']}", "",
        f"登记：`{report['registry_kind']}`，摘要 `{report['registry_digest']}`。", "",
        "以下是训练/开发集预实验，不是最终测试；尚需内容审查和独立正式登记。", "",
        "| 数据集 | 方法 | 状态 | 所选开发集成绩 | 验证样本数 | 耗时（秒） | 缓存命中/调用事件 |", 
        "| --- | --- | --- | ---: | ---: | ---: | ---: |"]
    for row in report["arms"]:
        score = row["selected_validation_score"]
        seconds = row["learning_seconds"]
        events = row["completion_events"]
        score_label = score if row["score_is_completed_method_result"] else (
            f"未完成（保留值 {score}）" if score is not None else "待完成")
        lines.append(f"| {row['dataset']} | {row['method']} | {row['status']} | "
            f"{score_label} | {row['validation_count']} | "
            f"{round(seconds, 2) if seconds is not None else '—'} | {events['cache_hits']}/{events['count']} |")
    lines += ["", "自动检查：", ""]
    for name, passed in report["automatic_checks"].items():
        lines.append(f"- `{name}`：{'通过' if passed else '未通过/待完成'}")
    ledger = report["ledger"]
    lines += ["", f"本轮本地账本共 {ledger['requests']} 条实际请求，状态 {json.dumps(ledger['by_status'], ensure_ascii=False)}。",
        "逐方法用量应以JSON中ledger.by_purpose为准；result中的ledger_snapshot是共享账本累计值，不能直接当作该方法成本。", ""]
    lines += ["- " + value for value in report["caveats"]]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("--json-output", type=Path)
    parser.add_argument("--markdown-output", type=Path)
    args = parser.parse_args()
    report = snapshot(args.run_directory)
    payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(payload)
    if args.markdown_output:
        args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_output.write_text(markdown(report))
    if not args.json_output:
        print(payload, end="")


if __name__ == "__main__":
    main()
