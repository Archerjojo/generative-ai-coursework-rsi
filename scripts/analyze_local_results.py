#!/usr/bin/env python3
"""Score-only local formal analysis. Draft mode never opens final evaluations.

Use --final only after the independent completed verifier and the coordinator's
real completion marker both pass. This tool never starts inference or reads task
source files, rollout text, reference answers, or ledger response text.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone, timedelta
import hashlib
import importlib
import json
import math
from pathlib import Path
import random
import re
import sqlite3
import statistics
import subprocess
import sys
from typing import Any

import context_extension_reporting as extension_reporting

ROOT = Path(__file__).resolve().parents[1]
ARMS = {"finer": ["baseline", "ace", "mce", "ace_no_reflection", "ace_rewrite", "mce_fixed_skill"],
        "appworld": ["baseline", "ace", "mce", "mce_fixed_skill"]}
TOKENS = ("prompt_tokens", "completion_tokens", "total_tokens")


class AnalysisError(ValueError):
    """The available evidence does not support the requested report."""


def canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def statistics_digest(analysis: dict) -> str:
    """Bind plots to reviewed statistics while ignoring only the render timestamp."""
    return digest({key: value for key, value in analysis.items() if key != "generated_beijing"})


def read_json(path: Path) -> dict:
    if path.is_symlink():
        raise AnalysisError(f"Refuse symlink: {path.name}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise AnalysisError(f"Expected JSON object: {path.name}")
    return value


def optional(path: Path) -> dict:
    return read_json(path) if path.exists() else {}


def numeric(value: Any, *, maximum: float = 1e15) -> float:
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or not 0 <= value <= maximum:
        raise AnalysisError("Invalid numeric evidence")
    return float(value)


def registry(study: Path) -> dict:
    reg = read_json(study / "registry.json")
    if reg.get("kind") != "local-qwen3-formal-v2" or reg.get("arms") != ARMS:
        raise AnalysisError("Only the registered 10-arm local formal protocol is accepted")
    if read_json(study / "registry_digest.json") != {"digest": digest(reg)}:
        raise AnalysisError("Registry digest mismatch")
    if Path(reg["provider"]["ledger_file"]).resolve().parent != study:
        raise AnalysisError("Ledger is not isolated inside this study")
    try:
        extension_reporting.extension(study, reg)
    except (ValueError, KeyError, OSError) as exc:
        raise AnalysisError("Context-extension manifest or inherited identity is invalid") from exc
    expected_splits = {"finer": {"test"}, "appworld": {"test_normal", "test_challenge"}}
    for dataset in ARMS:
        if set(reg["task_ids"][dataset]["test"]) != expected_splits[dataset]:
            raise AnalysisError("Final split registration differs")
    return reg


def _verify_completed(study: Path) -> dict:
    # The import is lazy: offline drafts do not need AppWorld or model libraries.
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        return importlib.import_module("local_study").verify(study, completed=True)
    except ModuleNotFoundError:
        # Plotting and AppWorld dependencies can live in independent envs.
        # Delegate the SAME official verification to its existing interpreter;
        # never install into or change a running experiment environment.
        interpreter = ROOT / ".venv-appworld/bin/python"
        if not interpreter.is_file():
            raise AnalysisError("Completed verification requires the existing AppWorld interpreter") from None
        completed = subprocess.run([str(interpreter), str(ROOT / "scripts/local_study.py"), "verify", "--study", str(study), "--completed"],
                                   cwd=ROOT, capture_output=True, text=True, timeout=600, check=False)
        if completed.returncode:
            raise AnalysisError("Official completed verification failed in the AppWorld environment; no final report or figures created")
        try:
            return json.loads(completed.stdout)
        except (ValueError, TypeError):
            raise AnalysisError("Official completed verifier did not return valid JSON") from None


def require_completed(study: Path, reg: dict) -> dict:
    marker = optional(study / "STUDY_COMPLETED.json")
    if (marker.get("complete") is not True or marker.get("registry_digest") != digest(reg)
            or type(marker.get("selections")) is not int or marker["selections"] != 10
            or type(marker.get("final_evaluations")) is not int or marker["final_evaluations"] != 14):
        raise AnalysisError("Final report/package requires the real matching STUDY_COMPLETED marker (10/14)")
    numeric(marker.get("finished_epoch"))
    # Marker existence alone is insufficient. This checks all identities, frozen
    # selections, source/data hashes and every predeclared final evaluation.
    verification = _verify_completed(study)
    if verification != {"valid": True, "registry_digest": digest(reg), "completed": True}:
        raise AnalysisError("Independent local_study.verify(completed=True) did not pass")
    return verification


def _totals(rows: list[dict]) -> dict:
    result = {"calls": len(rows)}
    result["tokens"] = {key: sum(row["usage"][key] for row in rows)
                        if all(key in row.get("usage", {}) for row in rows) else None for key in TOKENS}
    result["summed_call_elapsed_seconds"] = sum(row["elapsed_seconds"] for row in rows) if all(
        "elapsed_seconds" in row for row in rows) else None
    return result


def completion_accounting(path: Path) -> dict:
    if not path.exists():
        return {"status": "unavailable", "successful_completions": None, "by_phase": {}}
    if path.is_symlink():
        raise AnalysisError("Completion events cannot be symlinked")
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        event = json.loads(line)
        if type(event.get("cache_hit")) is not bool or not isinstance(event.get("usage"), dict):
            raise AnalysisError("Malformed completion event")
        usage = event["usage"]
        for key, value in usage.items():
            if key in TOKENS and (type(value) is not int or value < 0):
                raise AnalysisError("Invalid event token count")
        phase = event.get("phase")
        if not isinstance(phase, str) or not phase:
            raise AnalysisError("Missing event phase")
        row = {"usage": {key: usage[key] for key in TOKENS if key in usage}, "cache_hit": event["cache_hit"], "phase": phase}
        if "elapsed_seconds" in event:
            row["elapsed_seconds"] = numeric(event["elapsed_seconds"])
        rows.append(row)
    def summarize(selected):
        return {"successful_completions": _totals(selected),
                "uncached_successful": _totals([row for row in selected if not row["cache_hit"]]),
                "cache_hits": _totals([row for row in selected if row["cache_hit"]])}
    return {"status": "recorded", **summarize(rows),
            "by_phase": {phase: summarize([row for row in rows if row["phase"] == phase]) for phase in sorted({row["phase"] for row in rows})},
            "scope": "successful completion events; evidence-tool subrequests included; not learner role-invocation counts or all attempts",
            "phase_limitation": "learning_and_validation is recorded jointly; separate learning/validation and per-role token/time attribution is unavailable",
            "timing_note": "Actual elapsed_seconds only; cached source-response seconds are excluded; summed call time is not wall time"}


def ledger_accounting(study: Path, reg: dict) -> dict:
    path = Path(reg["provider"]["ledger_file"])
    if not path.exists():
        return {"status": "unavailable", "actual_generations": None}
    if path.is_symlink():
        raise AnalysisError("Ledger cannot be symlinked")
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        if db.execute("SELECT backend FROM local_backend WHERE id=1").fetchone() != ("local_openai",):
            raise AnalysisError("Ledger does not belong to the local backend")
        # SQL returns scalar accounting fields only, never response.text.
        rows = db.execute("""SELECT status, json_extract(metadata,'$.purpose'),
            json_extract(response,'$.metadata.usage.prompt_tokens'),
            json_extract(response,'$.metadata.usage.completion_tokens'),
            json_extract(response,'$.metadata.usage.total_tokens'),
            json_extract(response,'$.metadata.seconds'),
            json_extract(response,'$.metadata.finish_reason'),
            json_extract(response,'$.metadata.output_usable') FROM requests""").fetchall()
    output = {"status": "recorded", "reserved_or_sent_requests": len(rows),
              "by_status": dict(Counter(row[0] for row in rows)), "by_purpose": {},
              "actual_generations": sum(row[0] == "complete" for row in rows),
              "actual_generation_count_note": "Complete accounted generations; failed/uncertain requests may also have generated tokens",
              "finish_reasons": dict(Counter(row[6] or "unrecorded" for row in rows if row[0] == "complete")),
              "unusable_completed_outputs": sum(row[0] == "complete" and row[7] == 0 for row in rows),
              "api_cost_cny": 0, "cost_scope": "local API charges only; electricity and hardware not estimated"}
    def summarize(selected):
        completed = [row for row in selected if row[0] == "complete"]
        tokens = {}
        for index, key in enumerate(TOKENS, 2):
            values = [row[index] for row in completed]
            for value in values:
                if value is not None and (type(value) is not int or value < 0):
                    raise AnalysisError("Invalid ledger token count")
            tokens[key] = sum(values) if all(value is not None for value in values) else None
        seconds = [row[5] for row in completed]
        return {"by_status": dict(Counter(row[0] for row in selected)), "complete_generation_tokens": tokens,
                "missing_usage_completed": sum(any(row[index] is None for index in range(2, 5)) for row in completed),
                "summed_completed_request_roundtrip_seconds": sum(numeric(value) for value in seconds) if all(value is not None for value in seconds) else None}
    output.update(summarize(rows))
    for purpose in sorted({row[1] or "unrecorded" for row in rows}):
        output["by_purpose"][purpose] = summarize([row for row in rows if (row[1] or "unrecorded") == purpose])
    return output


def _capacity_record(detail: Any) -> dict | None:
    if not isinstance(detail, str) or not any(word in detail.lower() for word in ("byte limit", "byte budget", "context overflow", "capacity")):
        return None
    values = {key: int(value) for key, value in re.findall(r"(actual|limit|excess)=(\d+)", detail)}
    return values  # Deliberately discard free-form text, which could contain inputs.


def learning_metadata(workspace: Path, method: str) -> dict:
    learning = workspace / "learning"
    counts, errors, capacity = Counter(), Counter(), []
    update_outcomes = Counter()
    growth = []
    patterns = ["epoch_*/item_*/record.json"] if method.startswith("ace") else ["iteration_*/record.json"] if method.startswith("mce") else []
    for pattern in patterns:
        for path in sorted(learning.glob(pattern)):
            row = read_json(path)
            counts[str(row.get("status", "unrecorded"))] += 1
            if row.get("error"):
                errors[str(row["error"])] += 1
            point = {"step": path.parent.relative_to(learning).as_posix(), "status": row.get("status")}
            if method.startswith("ace"):
                context = path.parent / "playbook.md"
                point["rendered_context_bytes"] = context.stat().st_size if context.is_file() and not context.is_symlink() else None
            else:
                files = row.get("files")
                point["stored_context_bytes"] = (sum(len(name.encode()) + len(content.encode()) for name, content in files.items())
                                                  if isinstance(files, dict) and all(isinstance(k, str) and isinstance(v, str) for k, v in files.items()) else None)
                skill = path.parent / "SKILL.md"
                point["skill_bytes"] = skill.stat().st_size if skill.is_file() and not skill.is_symlink() else None
                for trace in row.get("engineering_trace", []):
                    found = _capacity_record(trace.get("feedback", {}).get("error"))
                    if found is not None:
                        capacity.append({"step": point["step"], **found})
            outcome = optional(path.parent / "update_outcome.json")
            if outcome:
                update_outcomes[str(outcome.get("outcome", "unrecorded"))] += 1
            growth.append(point)
    for path in sorted(learning.glob("epoch_*/item_*/*_error_*.json")):
        error = read_json(path)
        found = _capacity_record(error.get("detail"))
        if found is not None:
            capacity.append({"step": path.parent.relative_to(learning).as_posix(), "attempt": error.get("attempt"), **found})
    learner = optional(learning / "result.json")
    return {"record_statuses": dict(counts), "record_error_classes": dict(errors), "update_outcomes": dict(update_outcomes),
            "capacity_candidate_error_attempts": len(capacity), "capacity_candidate_error_cases": len({row["step"] for row in capacity}),
            "whole_update_capacity_rejections": counts.get("rejected_capacity", 0),
            "outcome_capacity_rejections": update_outcomes.get("rejected_capacity", 0),
            "capacity_counts_consistent": counts.get("rejected_capacity", 0) == update_outcomes.get("rejected_capacity", 0),
            "capacity_rejections": capacity, "context_growth": growth,
            "learner_llm_calls": learner.get("llm_calls"), "learner_generator_calls": learner.get("generator_calls"),
            "context_note": "ACE: saved rendered UTF-8 bytes; MCE: filenames plus saved UTF-8 file bytes; retrieval code is never executed; rendered MCE size unavailable"}


def scenario_groups(scores: dict[str, float]) -> list[list[str]]:
    groups = {}
    for task, score in scores.items():
        parts = task.rsplit("_", 1)
        if len(parts) != 2 or not parts[0] or parts[1] not in {"1", "2", "3"} or score not in {0, 1}:
            raise AnalysisError("Invalid AppWorld scenario score")
        groups.setdefault(parts[0], []).append(task)
    if not groups or any(len(group) != 3 for group in groups.values()):
        raise AnalysisError("AppWorld interval requires complete three-task scenarios")
    return [sorted(groups[key]) for key in sorted(groups)]


def paired_interval(base: dict[str, float], changed: dict[str, float], dataset: str, *, repeats: int = 10000, seed: int = 20261123) -> dict:
    if not base or set(base) != set(changed) or type(repeats) is not int or repeats < 1:
        raise AnalysisError("Paired IDs differ/are empty, or bootstrap repeats invalid")
    for value in (*base.values(), *changed.values()):
        numeric(value, maximum=1)
    if dataset == "finer":
        metrics = {"official_mean_token_match": [changed[key] - base[key] for key in sorted(base)]}
        unit = "example"
    elif dataset == "appworld":
        groups = scenario_groups(base)
        scenario_groups(changed)
        metrics = {"TGC": [statistics.fmean(changed[key] - base[key] for key in group) for group in groups],
                   "SGC": [math.prod(changed[key] for key in group) - math.prod(base[key] for key in group) for group in groups]}
        unit = "complete_three_task_scenario"
    else:
        raise AnalysisError("Unknown dataset")
    size, rng = len(next(iter(metrics.values()))), random.Random(seed)
    samples = {key: [] for key in metrics}
    for _ in range(repeats):
        indices = [rng.randrange(size) for _ in range(size)]
        for metric, differences in metrics.items():
            samples[metric].append(statistics.fmean(differences[index] for index in indices) * 100)
    def quantile(values, q):
        values = sorted(values)
        index = (len(values) - 1) * q
        lo, hi = math.floor(index), math.ceil(index)
        return values[lo] + (values[hi] - values[lo]) * (index - lo)
    return {"units": size, "task_count": len(base), "resampling_unit": unit, "repeats": repeats, "seed": seed,
            "method": "paired percentile bootstrap, 95%, linear percentile interpolation",
            "metrics": {key: {"delta_pp": statistics.fmean(values) * 100,
                              "ci_low_pp": quantile(samples[key], .025), "ci_high_pp": quantile(samples[key], .975)} for key, values in metrics.items()},
            "scope": "conditional on a single selected artifact; no learning-seed variance or multiplicity correction; few scenarios give coarse, unstable intervals"}


def load_scores(path: Path, dataset: str, split: str, ids: list[str]) -> tuple[dict, dict[str, float]]:
    raw = read_json(path)
    rows = raw.get("per_example_scores")
    if not isinstance(rows, list) or not rows:
        raise AnalysisError("Missing per-example score metadata")
    scores = {}
    format_errors = 0
    for row in rows:
        key = row.get("id")
        if not isinstance(key, str) or not key or key in scores:
            raise AnalysisError("Invalid/duplicate score ID")
        scores[key] = numeric(row.get("score"), maximum=1)
        if dataset == "finer":
            if type(row.get("format_error")) is not bool:
                raise AnalysisError("Missing FiNER format-error metadata")
            format_errors += row["format_error"]
    if (list(scores) != ids or type(raw.get("count")) is not int or raw["count"] != len(scores)
            or raw.get("split") != split or not math.isclose(numeric(raw.get("score"), maximum=1), statistics.fmean(scores.values()), abs_tol=1e-10)):
        raise AnalysisError("Final score membership/count/split/aggregate differs")
    summary = {"count": len(scores), "score": statistics.fmean(scores.values())}
    if dataset == "appworld":
        groups = scenario_groups(scores)
        metrics = {"TGC": summary["score"] * 100,
                   "SGC": statistics.fmean(math.prod(scores[key] for key in group) for group in groups) * 100}
        for name, value in (("task_goal_completion", metrics["TGC"]), ("scenario_goal_completion", metrics["SGC"])):
            if not math.isclose(numeric(raw.get("metrics", {}).get(name), maximum=100), value, abs_tol=1e-8):
                raise AnalysisError("Official AppWorld metric disagrees with saved scores")
        summary.update(metrics=metrics, scenarios=len(groups))
    else:
        summary.update(score_metric="official_mean_token_match",
                       score_definition="Official mean per-example target-token match; fractional scores are retained",
                       format_errors=format_errors, fully_correct=sum(value == 1 for value in scores.values()))
    return summary, scores


def build_analysis(study: Path, *, final: bool = False, repeats: int = 10000) -> dict:
    study = Path(study).resolve()
    reg = registry(study)
    verification = require_completed(study, reg) if final else None
    extension = extension_reporting.extension(study, reg)
    arms, score_maps = [], {}
    for dataset, methods in ARMS.items():
        for method in methods:
            workspace = study / f"{dataset}_{method}"
            raw = optional(workspace / "result.json")
            history = [{key: row[key] for key in ("epoch", "iteration", "status", "item_failures", "item_capacity_rejections", "capacity_policy", "policy", "val_score", "train_score") if key in row} for row in raw.get("history", [])]
            policy = raw.get("capacity_policy", reg["protocols"][dataset].get("capacity_policy", "strict"))
            if method.startswith("ace"):
                history = [{"capacity_policy": policy, **row} for row in history]
            arm = {"dataset": dataset, "method": method, "status": raw.get("status", "pending"),
                   "validation_score": raw.get("score"), "stop_reason": raw.get("stop_reason"), "history": history,
                   "capacity_policy": policy if method.startswith("ace") else None,
                   "declared_item_capacity_rejections": raw.get("item_capacity_rejections"),
                   "learning_seconds": raw.get("learning_seconds", raw.get("elapsed_seconds")),
                   "completion_events": completion_accounting(workspace / "completion_events.jsonl"),
                   "learning": learning_metadata(workspace, method), "evaluations": {}}
            if extension:
                inherited = f"{dataset}_{method}" in extension["inherited_arms"]
                arm["selection_origin"] = {"kind": "inherited_parent_selection" if inherited else "new_40k_selection",
                    "context_limit_tokens": 32768 if inherited else reg["provider"]["context_limit_tokens"],
                    "parent_registry_digest": extension["parent_registry_digest"] if inherited else None,
                    "final_evaluation_origin": "new_40k_study"}
            for split, ids in reg["task_ids"][dataset]["test"].items():
                path = workspace / f"evaluation_{split}.json"
                if final:
                    summary, scores = load_scores(path, dataset, split, ids)
                    arm["evaluations"][split] = summary
                    score_maps[(dataset, method, split)] = scores
                else:
                    arm["evaluations"][split] = {"status": "withheld_until_completed_verification" if path.exists() else "pending"}
            arms.append(arm)
    completed = sum(arm["status"] == "complete" for arm in arms)
    if final and completed != 10:
        raise AnalysisError("All 10 selections must be complete")
    comparisons = []
    if final:
        for dataset, methods in ARMS.items():
            pairs = [("baseline", method) for method in methods if method != "baseline"]
            pairs += [("ace_no_reflection", "ace"), ("ace_rewrite", "ace")] if dataset == "finer" else []
            pairs += [("mce_fixed_skill", "mce"), ("ace", "mce")]
            for split in reg["task_ids"][dataset]["test"]:
                for base, changed in pairs:
                    comparisons.append({"dataset": dataset, "split": split, "reference": base, "candidate": changed,
                                        **paired_interval(score_maps[(dataset, base, split)], score_maps[(dataset, changed, split)], dataset, repeats=repeats)})
    return {"schema": "local-formal-score-analysis-v1", "study": study.name, "registry_digest": digest(reg),
            "generated_beijing": datetime.now(timezone(timedelta(hours=8))).isoformat(),
            "status": "complete_verified" if final else "incomplete_draft", "identity_verification": verification,
            "selection_complete": completed, "selection_total": 10,
            "final_evaluations_verified": 14 if final else 0, "final_evaluation_total": 14,
            "final_scores_read": final, "all_frozen_present": (study / "all_frozen.json").exists(),
            "draft_note": None if final else "Only registry digest checked; no final evaluation parsed; source/selection/freeze integrity requires local_study verification",
            "provider": {key: reg["provider"].get(key) for key in ("model", "model_revision", "backend", "context_limit_tokens", "max_output_tokens", "temperature", "top_p", "seed", "generation_protocol")},
            "protocols": reg["protocols"], "task_counts": {d: {"train": len(reg["task_ids"][d]["train"]), "val": len(reg["task_ids"][d]["val"]), "test": {s: len(ids) for s, ids in reg["task_ids"][d]["test"].items()}} for d in ARMS},
            "arms": arms, "ledger": ledger_accounting(study, reg), "paired_comparisons": comparisons,
            **({"context_extension": {"manifest": reg["context_extension"],
                                      "parent_registry_digest": extension["parent_registry_digest"],
                                      "scientific_change": extension.get("scientific_change"),
                                      "inherited_arms": sorted(extension["inherited_arms"])},
                "cumulative_accounting": extension_reporting.cumulative_accounting(study, reg, manifest=extension)} if extension else {}),
            "limitations": ["受控重实现/机制对照，不等于ACE/MCE论文原表复现；没有正向提升也如实报告。",
                            "单seed、单个选中产物；FiNER小验证集、AppWorld少场景，验证选择偏差及天花板影响仍在。",
                            "配对区间仅重采样测试题/完整场景，不涵盖学习随机性；三场景区间分辨率低，不能证明总体优势。",
                            "确定性同输入缓存复用不是独立重复；成功completion调用（含证据后续请求）、学习器角色计数与真实生成分别报告。",
                            "共享缓存的非缓存计算成本分摊受方法执行顺序影响；这些耗时不能直接解释为方法固有效率。",
                            "自动分析不代替学习产物语义/来源审计；未自动判断知识是否正确。",
                            "容量拒绝、学习记录失败和模型请求失败分别计数；没有记录不等于确认从未失败。"]}


def render_report(analysis: dict, *, figure_names: list[str] | None = None) -> str:
    a = analysis
    lines = ["# 本地 Qwen3 实验分析" + ("（已完成核验）" if a["status"] == "complete_verified" else "（未完成草稿）"), "",
             f"研究：`{a['study']}`；registry SHA256：`{a['registry_digest']}`。", "",
             f"选择有效完成 {a['selection_complete']}/10；最终评估核验 {a['final_evaluations_verified']}/14；统一冻结文件存在：{a['all_frozen_present']}。"]
    if a["draft_note"]:
        lines += ["", "当前仅有部分证据，不能宣称正式研究完成；本草稿不读取最终分数。源代码/冻结身份尚需正式验证器核验。"]
    if a.get("context_extension"):
        lines += ["", "本轮将请求准入窗口由32K提高到40K；FiNER baseline和ACE继承父轮完整选择，保留原32K provider、缓存和来源身份。其余选择与全部最终评估在本轮执行。继承选择不冒充40K重跑；修订范围和继承依据见manifest及来源审计。",
                  "登记的科学变更声明：" + str(a["context_extension"].get("scientific_change") or "尚未提供；本草稿不判定修订等价性。")]
    lines += ["", "共同求解器：AppWorld 使用 ReAct，FiNER 使用单次 JSON 分类。ACE 演化 Playbook；MCE 演化构建上下文的 skill 与 context；二者不更新模型权重。", "",
              "| 数据集 | 方法 | 选择状态 | 验证分数（非最终成绩） | 选择阶段墙钟/秒（含训练+验证） | 失败训练记录 | 候选容量错误次数/案例 | 整批拒绝rejected_capacity | 容量策略 |", "|---|---|---|---:|---:|---:|---:|---:|---|"]
    for arm in a["arms"]:
        learning = arm["learning"]
        failed = sum(value for status, value in learning["record_statuses"].items() if status not in {"complete", "rejected_capacity"})
        lines.append(f"| {arm['dataset']} | {arm['method']} | {arm['status']} | {arm['validation_score']} | {arm['learning_seconds']} | {failed} | {learning['capacity_candidate_error_attempts']}/{learning['capacity_candidate_error_cases']} | {learning['whole_update_capacity_rejections']} | {arm['capacity_policy'] or '—'} |")
    lines += ["", "选择阶段墙钟字段来自原始result.learning_seconds/elapsed_seconds，覆盖训练与验证；不代表纯训练时间，也不等于逐调用耗时之和。",
              "候选容量错误包括第一次失败而第二次成功的情况；整批拒绝只统计逐条记录明确标为rejected_capacity的事务，表示保留原库，不能与候选错误次数或失败记录相加混称。逐轮item_capacity_rejections和策略保存在JSON history中。"]
    if a["final_scores_read"]:
        lines += ["", "FiNER主指标为官方逐题target-token匹配分数的均值（official_mean_token_match），保留部分匹配的分数；fully_correct仅是分数恰为1的题数诊断。AppWorld按官方TGC和SGC报告。",
                  "", "| 数据集/切分 | 方法 | 最终官方均分 | TGC% | SGC% |", "|---|---|---:|---:|---:|"]
        for arm in a["arms"]:
            for split, score in arm["evaluations"].items():
                metrics = score.get("metrics", {})
                lines.append(f"| {arm['dataset']}/{split} | {arm['method']} | {score['score']:.4f} | {metrics.get('TGC', '—')} | {metrics.get('SGC', '—')} |")
        lines += ["", "| 数据集/切分 | 候选−参照 | 指标 | 差值/百分点 | 配对95%区间 | 重采样单位数 |", "|---|---|---|---:|---|---:|"]
        for comparison in a["paired_comparisons"]:
            for metric, value in comparison["metrics"].items():
                lines.append(f"| {comparison['dataset']}/{comparison['split']} | {comparison['candidate']}−{comparison['reference']} | {metric} | {value['delta_pp']:.2f} | [{value['ci_low_pp']:.2f}, {value['ci_high_pp']:.2f}] | {comparison['units']} |")
        lines += ["", "相同测试成员上的效果观察（所有差值均为候选减参照）："]
        for comparison in a["paired_comparisons"]:
            if comparison["reference"] != "baseline":
                continue
            for metric, value in comparison["metrics"].items():
                direction = "提高" if value["delta_pp"] > 0 else "下降" if value["delta_pp"] < 0 else "没有变化"
                overlap = "区间包含0，样本尚不能区分零差异" if value["ci_low_pp"] <= 0 <= value["ci_high_pp"] else "区间未包含0，但仍只针对当前产物与这些成员"
                lines.append(f"- {comparison['dataset']}/{comparison['split']} 的 {comparison['candidate']}，{metric}{direction} {abs(value['delta_pp']):.2f} 个百分点；{overlap}。")
    lines += ["", "| 数据集/方法 | 成功completion调用 | 非缓存成功调用 | 缓存命中 | completion总token | 非缓存总token | completion耗时合计/秒 | 学习器LLM尝试调用 | 生成器调用 |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in a["arms"]:
        calls = arm["completion_events"]
        if calls["status"] == "recorded":
            completions, uncached, cached = (calls[key] for key in ("successful_completions", "uncached_successful", "cache_hits"))
            lines.append(f"| {arm['dataset']}/{arm['method']} | {completions['calls']} | {uncached['calls']} | {cached['calls']} | {completions['tokens']['total_tokens']} | {uncached['tokens']['total_tokens']} | {completions['summed_call_elapsed_seconds']} | {arm['learning']['learner_llm_calls']} | {arm['learning']['learner_generator_calls']} |")
        else:
            lines.append(f"| {arm['dataset']}/{arm['method']} | 未记录 | — | — | — | — | — | — | — |")
    lines += ["", "分阶段调用成本（沿用原始by_phase；learning_and_validation合计训练+验证，最终test各切分单列）：", "",
              "| 数据集/方法 | 阶段 | 成功completion | 非缓存调用 | 缓存命中 | 非缓存token | 缓存测量token | 非缓存耗时合计/秒 | 缓存本次耗时合计/秒 |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in a["arms"]:
        phases = arm["completion_events"].get("by_phase", {})
        for phase, counts in phases.items():
            completions, uncached, cached = (counts[key] for key in ("successful_completions", "uncached_successful", "cache_hits"))
            lines.append(f"| {arm['dataset']}/{arm['method']} | {phase} | {completions['calls']} | {uncached['calls']} | {cached['calls']} | {uncached['tokens']['total_tokens']} | {cached['tokens']['total_tokens']} | {uncached['summed_call_elapsed_seconds']} | {cached['summed_call_elapsed_seconds']} |")
        if not phases:
            lines.append(f"| {arm['dataset']}/{arm['method']} | 未记录 | — | — | — | — | — | — | — |")
    ledger = a["ledger"]
    lines += ["", f"独立本地账本状态：`{json.dumps(ledger.get('by_status', {}), ensure_ascii=False)}`；已记账完成生成：{ledger.get('actual_generations')}。",
              "成功completion调用包含证据工具后续请求，不能当作一次学习角色调用；学习器LLM尝试调用及生成器调用是单独计数。learning_and_validation目前无法单独拆分训练/验证或各角色token/耗时；学习器调用数与证据后续调用分别保留。缓存的原响应耗时不计入本次调用耗时；各调用耗时之和不等于墙钟时间。",
              "共享缓存的非缓存计算成本分摊受方法执行顺序影响，不能直接用非缓存耗时推断方法固有效率；缓存命中不是独立生成或独立实验重复。",
              f"已记账完成生成token：`{json.dumps(ledger.get('complete_generation_tokens'), ensure_ascii=False)}`；已记账完成请求往返耗时合计：{ledger.get('summed_completed_request_roundtrip_seconds')}秒（HTTP roundtrip，非服务器纯生成耗时）。本地API收费为0，电费和硬件成本未估计。", "",
              "上下文增长（完整逐步数值在 JSON 中；ACE渲染字节与MCE存储字节不可直接等同）："]
    if a.get("cumulative_accounting"):
        costs = a["cumulative_accounting"]
        lines += ["", "修订前后实际生成成本（继承是父轮子集，不能再次相加）：", "",
                  "| 来源 | 实际完成生成次数 | prompt tokens | completion tokens | total tokens |",
                  "|---|---:|---:|---:|---:|"]
        labels = {"parent_total": "父轮全部支出", "inherited_selections": "其中：继承两组选择", "discarded_parent_attempt": "其中：废弃的中断尝试", "engineering_probe": "工程40K probe", "new_study": "本轮新生成", "cumulative": "累计支出（父轮+probe+本轮）"}
        for key, label in labels.items():
            row = costs[key]
            values = row.get("complete_generation_tokens", {})
            lines.append(f"| {label} | {row['actual_generations']} | {values.get('prompt_tokens')} | {values.get('completion_tokens')} | {values.get('total_tokens')} |")
        lines += ["", f"父轮来源：`{costs['parent_study']}`；registry：`{costs['parent_registry_digest']}`。累计保留父轮中断MCE的实际开销；成功completion缓存命中不计作新生成。工程probe独立于基准分数。"]
    for arm in a["arms"]:
        points = arm["learning"]["context_growth"]
        key = "rendered_context_bytes" if arm["method"].startswith("ace") else "stored_context_bytes"
        values = [point[key] for point in points if point.get(key) is not None]
        if values:
            lines.append(f"- {arm['dataset']}/{arm['method']}：首个已记录 {values[0]}，末个 {values[-1]}，峰值 {max(values)} UTF-8字节；缺测 {len(points) - len(values)} 条。")
    outcomes = {arm["dataset"] + "/" + arm["method"]: arm["learning"]["update_outcomes"] for arm in a["arms"] if arm["learning"]["update_outcomes"]}
    if outcomes:
        lines += ["", "更新策略结果（容量拒绝保留旧库不等于学习记录失败；是否有效完成仍由正式门禁核验）：`" + json.dumps(outcomes, ensure_ascii=False) + "`。"]
    lines += ["", *["- " + text for text in a["limitations"]], ""]
    if figure_names:
        lines += ["", "图表来自同一分析快照，精确绘图数值与SHA见figures/chart_data.json及manifest.json。SVG/PDF可用于导出；PNG用于预览。"]
        for name in figure_names:
            lines += ["", f"![{name}](figures/{name}.png)"]
    return "\n".join(lines)

def chart_data(analysis: dict) -> dict:
    """Expose the exact numeric plotting inputs, without task/answer text.

    The CLI and package obtain analysis from build_analysis. A draft never
    forwards final-score or paired-comparison fields to the plotting layer.
    """
    a = analysis
    verified = (a.get("status") == "complete_verified" and a.get("final_scores_read") is True
                and a.get("identity_verification") == {"valid": True, "registry_digest": a["registry_digest"], "completed": True}
                and a.get("selection_complete") == 10 and a.get("final_evaluations_verified") == 14)
    if a.get("final_scores_read") and not verified:
        raise AnalysisError("Final score figures require completed verification evidence")
    selections, resources, contexts, capacity = [], [], [], []
    for arm in a["arms"]:
        name = arm["dataset"] + "/" + arm["method"]
        score = arm.get("validation_score")
        selections.append({"arm": name, "dataset": arm["dataset"], "method": arm["method"], "status": arm["status"],
                           **({"selection_origin": arm["selection_origin"]} if "selection_origin" in arm else {}),
                           "validation_score_percent": numeric(score, maximum=1) * 100 if score is not None else None})
        calls = arm["completion_events"]
        known = calls["status"] == "recorded"
        resources.append({"arm": name, "dataset": arm["dataset"], "method": arm["method"], "available": known,
                          **({"selection_origin": arm["selection_origin"]} if "selection_origin" in arm else {}),
                          "uncached_tokens": calls["uncached_successful"]["tokens"]["total_tokens"] if known else None,
                          "cache_hit_tokens": calls["cache_hits"]["tokens"]["total_tokens"] if known else None,
                          "uncached_seconds": calls["uncached_successful"]["summed_call_elapsed_seconds"] if known else None,
                          "cache_hit_seconds": calls["cache_hits"]["summed_call_elapsed_seconds"] if known else None,
                          "successful_completion_calls": calls["successful_completions"]["calls"] if known else None})
        learning = arm["learning"]
        key = "rendered_context_bytes" if arm["method"].startswith("ace") else "stored_context_bytes"
        if arm["method"] != "baseline":
            contexts.append({"arm": name, "dataset": arm["dataset"], "method": arm["method"],
                             "measurement": key, "points": [{"index": index, "step": point["step"],
                                 "bytes": point.get(key), "status": point.get("status")} for index, point in enumerate(learning["context_growth"], 1)]})
            capacity.append({"arm": name, "dataset": arm["dataset"], "method": arm["method"],
                             "available": bool(learning["record_statuses"] or learning["capacity_candidate_error_attempts"]),
                             "candidate_capacity_errors": learning["capacity_candidate_error_attempts"],
                             "whole_update_rejections": learning["whole_update_capacity_rejections"],
                             "failed_or_stopped_records": sum(value for status, value in learning["record_statuses"].items() if status not in {"complete", "rejected_capacity"})})
    data = {"schema": "local-formal-figure-data-v1", "study": a["study"], "registry_digest": a["registry_digest"],
            "generated_beijing": a["generated_beijing"], "source_statistics_sha256": statistics_digest(a),
            "status": a["status"], "final_score_figures": verified,
            "selections": selections, "resources": resources, "contexts": contexts, "capacity": capacity,
            "context_limits": {dataset: protocol.get("context_bytes") for dataset, protocol in a["protocols"].items()},
            "ledger_statuses": a["ledger"].get("by_status", {}),
            "notes": ["Missing observations are unavailable, not zero; incomplete draft scores are validation only.",
                      "Successful completion events include evidence follow-ups; uncached success excludes failed/uncertain ledger requests.",
                      "Cache-hit tokens are reused measurements, not new generations; elapsed_seconds excludes cached source-response time.",
                      "Allocation of uncached compute depends on shared-cache method order; observed time is not intrinsic method efficiency.",
                      "ACE rendered bytes and MCE stored bytes use separate axes; query-dependent MCE rendering was not measured.",
                      "Candidate capacity errors, atomic whole-update rejections and failed/stopped records are separate counts."]}
    if verified:
        data["final_scores"] = [{"dataset": arm["dataset"], "method": arm["method"], "split": split, **summary}
                                for arm in a["arms"] for split, summary in arm["evaluations"].items()]
        data["paired_comparisons"] = a["paired_comparisons"]
    if a.get("context_extension"):
        data["context_extension"] = a["context_extension"]
        data["cumulative_accounting"] = a["cumulative_accounting"]
        data["notes"].append("FiNER baseline/ACE selection costs retain inherited 32K provenance; new final evaluations use the registered 40K study. Discarded parent MCE and all engineering probe costs remain in cumulative_accounting, outside per-arm completion-event bars.")
    return data


def figure_artifacts(analysis: dict, *, formats=("svg", "png", "pdf")) -> dict[str, bytes]:
    """Render standalone scientific figures from already gated numeric evidence."""
    import io
    try:
        import matplotlib
        matplotlib.use("Agg", force=True)
        from matplotlib import pyplot as plt
        from matplotlib.ticker import FuncFormatter, MaxNLocator
    except ImportError:
        raise AnalysisError("Plots require the report dependencies in an analysis environment; install .[report] without changing running experiment environments") from None
    if not formats or len(set(formats)) != len(formats) or any(fmt not in {"svg", "png", "pdf"} for fmt in formats):
        raise AnalysisError("Figure formats must be distinct SVG/PNG/PDF choices")
    data = chart_data(analysis)
    names = {"baseline": "Baseline", "ace": "ACE", "mce": "MCE", "ace_no_reflection": "ACE no reflection",
             "ace_rewrite": "ACE whole rewrite", "mce_fixed_skill": "MCE fixed skill"}
    colors = {"baseline": "#64748b", "ace": "#087f8c", "mce": "#2563eb", "ace_no_reflection": "#8c6bb1",
              "ace_rewrite": "#b45309", "mce_fixed_skill": "#479b82"}
    dataset_name = {"finer": "FiNER", "appworld": "AppWorld"}
    label = lambda row: dataset_name[row["dataset"]] + " / " + names[row["method"]]
    state = "VERIFIED FINAL" if data["final_score_figures"] else "INCOMPLETE DRAFT"
    artifacts, captions, layout_checks = {}, {}, {}
    style = {"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12, "axes.labelsize": 10,
             "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#cbd5e1",
             "axes.labelcolor": "#334155", "text.color": "#0f172a", "xtick.color": "#475569", "ytick.color": "#475569",
             "figure.facecolor": "white", "axes.facecolor": "#f8fafc", "grid.color": "#e2e8f0", "grid.linewidth": .7,
             "svg.fonttype": "none", "svg.hashsalt": data["registry_digest"], "pdf.fonttype": 42}
    def header(fig, title, note):
        fig.suptitle(title + " | " + state, fontsize=15, fontweight="bold", x=.02, ha="left", y=.985)
        fig.text(.02, .935, data["study"] + "  |  " + data["generated_beijing"], fontsize=8.5, color="#64748b")
        fig.text(.02, .02, note, fontsize=8, color="#475569", va="bottom")
    def save(fig, key, caption):
        captions[key] = caption
        try:
            # Check all visible text against the physical canvas. This is a
            # reproducible layout check, not a substitute for visual review.
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            outside = []
            undrawn_tick_text = set()
            for ax in fig.axes:
                for axis in (ax.xaxis, ax.yaxis):
                    low, high = sorted(axis.get_view_interval())
                    for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                        tolerance = max(abs(low), abs(high), high - low) * 1e-12
                        if not low - tolerance <= tick.get_loc() <= high + tolerance:
                            undrawn_tick_text.update((tick.label1, tick.label2))
            for text in fig.findobj(match=matplotlib.text.Text):
                if text in undrawn_tick_text or not text.get_visible() or not text.get_text():
                    continue
                box = text.get_window_extent(renderer)
                if box.width > 0 and box.height > 0 and (box.x0 < -1 or box.y0 < -1 or box.x1 > fig.bbox.width + 1 or box.y1 > fig.bbox.height + 1):
                    outside.append(text.get_text())
            layout_checks[key] = {"visible_text_within_canvas": not outside,
                                  "outside_text": outside,
                                  "review_scope": "Canvas text bounds only; no claim of human visual inspection"}
            if outside:
                raise AnalysisError(f"Figure text exceeds canvas ({key}): {outside!r}")
            for fmt in formats:
                stream = io.BytesIO()
                metadata = {"Creator": "rsi local analysis", "Date": None} if fmt == "svg" else ({"Creator": "rsi local analysis", "CreationDate": None, "ModDate": None} if fmt == "pdf" else {"Software": "rsi local analysis"})
                fig.savefig(stream, format=fmt, dpi=180, facecolor="white", metadata=metadata)
                artifacts[key + "." + fmt] = stream.getvalue()
        finally:
            plt.close(fig)
    def axis_grid(ax):
        ax.set_axisbelow(True)
        ax.grid(axis="x")
    def compact(value, _position=None):
        return f"{value / 1e6:g}M" if abs(value) >= 1e6 else f"{value / 1000:g}k" if abs(value) >= 1000 else f"{value:g}"
    with plt.rc_context(style):
        rows = data["selections"]
        fig, ax = plt.subplots(figsize=(11.8, 6.8))
        for index, row in enumerate(rows):
            value = row["validation_score_percent"]
            if value is not None:
                ax.barh(index, value, height=.62, color=colors[row["method"]], alpha=1 if row["status"] == "complete" else .45)
                ax.text(1.02, index, f"{value:g}%  ({row['status']})", transform=ax.get_yaxis_transform(), va="center", fontsize=9)
            else:
                ax.text(1, index, "No finalized selection result", va="center", fontsize=9, color="#94a3b8")
        ax.set(yticks=range(len(rows)), yticklabels=[label(row) for row in rows], xlim=(0, 100), xticks=range(0, 101, 20), xlabel="Validation score (%) — never the final test score")
        ax.invert_yaxis()
        ax.set_ylim(len(rows) - .1, -.9)
        axis_grid(ax)
        header(fig, "Selection / validation evidence", "Only saved selection results are shown. Partial/interrupted selections remain labelled; unavailable results are not zero.")
        fig.subplots_adjust(left=.25, right=.79, top=.87, bottom=.13)
        save(fig, "selection_validation", "验证分数与选择状态：验证分数不能当最终成绩，部分结果和缺测明确标记。")

        rows = data["resources"]
        fig, axes = plt.subplots(1, 2, figsize=(14, 7), sharey=True)
        for index, row in enumerate(rows):
            if row["available"] and row["uncached_tokens"] is not None and row["cache_hit_tokens"] is not None:
                axes[0].barh(index - .17, row["uncached_tokens"], height=.3, color="#087f8c", label="Uncached successful completions" if index == 0 else None)
                axes[0].barh(index + .17, row["cache_hit_tokens"], height=.3, color="#cbd5e1", hatch="///", edgecolor="#94a3b8", label="Cache-hit measurements (no generation)" if index == 0 else None)
            else:
                axes[0].text(.02, index, "unavailable", transform=axes[0].get_yaxis_transform(), va="center", color="#94a3b8", fontsize=9)
            if row["available"] and row["uncached_seconds"] is not None and row["cache_hit_seconds"] is not None:
                axes[1].barh(index, row["uncached_seconds"], height=.6, color="#2563eb", label="Uncached elapsed time" if index == 0 else None)
                axes[1].barh(index, row["cache_hit_seconds"], left=row["uncached_seconds"], height=.6, color="#94a3b8", label="Cache-hit elapsed time" if index == 0 else None)
            else:
                axes[1].text(.02, index, "unavailable", transform=axes[1].get_yaxis_transform(), va="center", color="#94a3b8", fontsize=9)
        axes[0].set(yticks=range(len(rows)), yticklabels=[label(row) for row in rows], xlabel="Measured total tokens", title="Tokens: new computation and cache reuse")
        axes[1].set(xlabel="Summed actual completion elapsed time (seconds)", title="Time: source-response seconds are excluded")
        axes[0].invert_yaxis()
        for ax in axes:
            axis_grid(ax)
            ax.xaxis.set_major_formatter(FuncFormatter(compact))
            if ax.get_legend_handles_labels()[0]:
                ax.legend(loc="lower left", bbox_to_anchor=(0, -.22), fontsize=8, frameon=False)
        header(fig, "Recorded completion costs", "Successful events only; evidence follow-ups included. Learning and validation are recorded jointly. Sum of call durations is not wall time.\nShared-cache allocation depends on method order; this is not intrinsic method efficiency. Failed/uncertain requests are audited separately.\nLocal API charge is zero; electricity/hardware cost is not estimated.")
        fig.subplots_adjust(left=.22, right=.98, wspace=.18, top=.83, bottom=.23)
        save(fig, "completion_costs", "调用成本：非缓存成功completion与缓存复用token分开；耗时使用本次elapsed_seconds。共享缓存分摊受方法顺序影响，不能推断方法固有效率。")

        fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8))
        for ax, prefix, key, title in ((axes[0], "ace", "rendered_context_bytes", "ACE: rendered context bytes"),
                                      (axes[1], "mce", "stored_context_bytes", "MCE: stored filenames + file bytes")):
            observed = False
            for series in data["contexts"]:
                if not series["method"].startswith(prefix) or not any(point["bytes"] is not None for point in series["points"]):
                    continue
                ax.plot([point["index"] for point in series["points"]], [point["bytes"] if point["bytes"] is not None else float("nan") for point in series["points"]],
                        color=colors[series["method"]], linestyle="-" if series["dataset"] == "finer" else "--", marker="." if prefix == "ace" else "o",
                        drawstyle="steps-post" if prefix == "ace" else "default", linewidth=1.6, markersize=3, label=label(series))
                observed = True
            limits = {value for value in data["context_limits"].values() if value is not None}
            if observed:
                for limit in sorted(limits):
                    ax.axhline(limit, color="#b45309", linestyle=":", linewidth=1, label=f"Registered limit: {limit:g} bytes")
                ax.legend(loc="best", fontsize=8, framealpha=.9)
            else:
                ax.text(.5, .5, "No recorded context measurements", transform=ax.transAxes, ha="center", color="#94a3b8")
            ax.set(title=title, xlabel="Recorded training item" if prefix == "ace" else "Recorded engineering iteration", ylabel="UTF-8 bytes", ylim=(0, None))
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.set_axisbelow(True)
            ax.grid()
        header(fig, "Context growth", "ACE rendered and MCE stored measurements use separate axes and meanings. No query-dependent MCE retrieval code is executed.\nMissing measurements break the line; iteration/item counts do not imply equal compute budgets.")
        fig.subplots_adjust(left=.08, right=.98, top=.83, bottom=.19, wspace=.23)
        save(fig, "context_growth", "上下文增长：ACE渲染UTF-8字节与MCE存储字节分轴；缺测断线，未执行检索代码估算MCE渲染。")

        rows = data["capacity"]
        fig, ax = plt.subplots(figsize=(12, 6.2))
        for offset, field, color, legend in ((-.22, "candidate_capacity_errors", "#d97706", "Candidate capacity-error attempts"),
                                             (0, "whole_update_rejections", "#087f8c", "Atomic whole-update rejections"),
                                             (.22, "failed_or_stopped_records", "#b91c1c", "Failed / stopped records")):
            indices = [index for index, row in enumerate(rows) if row["available"]]
            ax.barh([index + offset for index in indices], [rows[index][field] for index in indices], height=.2, color=color, label=legend)
        for index, row in enumerate(rows):
            if not row["available"]:
                ax.text(.03, index, "No learning records", transform=ax.get_yaxis_transform(), va="center", color="#94a3b8", fontsize=9)
            else:
                summary = f"{row['candidate_capacity_errors']} / {row['whole_update_rejections']} / {row['failed_or_stopped_records']}"
                ax.text(max(row[key] for key in ("candidate_capacity_errors", "whole_update_rejections", "failed_or_stopped_records")) + .1, index, summary, va="center", fontsize=9)
        ax.set(yticks=range(len(rows)), yticklabels=[label(row) for row in rows], xlabel="Recorded count (candidate errors / atomic rejections / failed records)")
        ax.invert_yaxis()
        ax.set_xlim(0, max([max(row[key] for key in ("candidate_capacity_errors", "whole_update_rejections", "failed_or_stopped_records")) for row in rows] + [1]) * 1.25 + .8)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_ylim(len(rows) - .1, -.9)
        axis_grid(ax)
        handles, labels = ax.get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower left", bbox_to_anchor=(.25, .075), fontsize=8, ncol=2, frameon=False)
        header(fig, "Capacity and execution outcomes", "These are distinct counts, not additive categories: a first rejected candidate may be corrected on the second attempt.\nAtomic rejected_capacity keeps the original context; it is not an accepted update or an execution failure.")
        fig.subplots_adjust(left=.25, right=.97, top=.83, bottom=.24)
        save(fig, "capacity_outcomes", "容量与执行：候选容量错误、整批原子拒绝和训练失败分列；第一次候选超限后重试成功也会计入候选错误。")

        if data["final_score_figures"]:
            panels = (("finer", "test", "FiNER / test"), ("appworld", "test_normal", "AppWorld / normal"), ("appworld", "test_challenge", "AppWorld / challenge"))
            fig, axes = plt.subplots(1, 3, figsize=(14.5, 6))
            for ax, (dataset, split, title) in zip(axes, panels):
                rows = [row for row in data["final_scores"] if row["dataset"] == dataset and row["split"] == split]
                if dataset == "finer":
                    ax.bar(range(len(rows)), [row["score"] * 100 for row in rows], color=[colors[row["method"]] for row in rows], width=.65)
                    ax.set_ylabel("Mean per-example token match (%)")
                else:
                    ax.bar([index - .18 for index in range(len(rows))], [row["metrics"]["TGC"] for row in rows], width=.34, color="#087f8c", label="TGC")
                    ax.bar([index + .18 for index in range(len(rows))], [row["metrics"]["SGC"] for row in rows], width=.34, color="#2563eb", label="SGC")
                    ax.legend(frameon=False)
                    ax.set_ylabel("Completion (%)")
                ax.set(xticks=range(len(rows)), xticklabels=[names[row["method"]] for row in rows], ylim=(0, 105), title=title + f" (n={rows[0]['count']})")
                ax.tick_params(axis="x", labelrotation=35, labelsize=8)
                for tick in ax.get_xticklabels():
                    tick.set_ha("right")
                ax.set_axisbelow(True)
                ax.grid(axis="y")
            header(fig, "Frozen final-test outcomes", "Only saved score metadata after completed verification. FiNER uses official mean per-example target-token match; AppWorld reports TGC and complete-scenario SGC.")
            fig.subplots_adjust(left=.055, right=.985, top=.83, bottom=.3, wspace=.25)
            save(fig, "final_scores", "冻结后最终成绩：FiNER官方逐题target-token匹配均分（保留部分匹配）；AppWorld分别显示TGC和完整场景SGC。")

            fig, axes = plt.subplots(1, 3, figsize=(16, 7.6))
            for ax, (dataset, split, title) in zip(axes, panels):
                plotted = []
                for row in data["paired_comparisons"]:
                    if row["dataset"] == dataset and row["split"] == split:
                        for metric, values in row["metrics"].items():
                            metric_label = "token match" if metric == "official_mean_token_match" else metric
                            plotted.append((names[row["candidate"]] + " - " + names[row["reference"]] + " / " + metric_label, values, row["units"]))
                for index, (_name, values, _units) in enumerate(plotted):
                    ax.hlines(index, values["ci_low_pp"], values["ci_high_pp"], color="#087f8c", linewidth=2)
                    ax.plot(values["delta_pp"], index, "o", color="#0f172a", markersize=4)
                ax.axvline(0, color="#94a3b8", linestyle="--", linewidth=1)
                ax.set(yticks=range(len(plotted)), yticklabels=[row[0] for row in plotted], xlabel="Candidate - reference (percentage points)", title=title + f"\n{plotted[0][2]} resampling units")
                ax.tick_params(axis="y", labelsize=7.5)
                ax.invert_yaxis()
                axis_grid(ax)
                extent = max([abs(values[key]) for _name, values, _units in plotted
                              for key in ("ci_low_pp", "delta_pp", "ci_high_pp")] + [1.0])
                ax.set_xlim(-extent * 1.15, extent * 1.15)
                ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
            header(fig, "Paired differences and 95% bootstrap intervals", "Intervals condition on one selected artifact: FiNER resamples examples; AppWorld resamples whole three-task scenarios.\nFew scenarios give coarse intervals. Learning-seed variance and multiplicity are not covered; a zero interval does not prove general equivalence.")
            fig.subplots_adjust(left=.15, right=.985, top=.83, bottom=.16, wspace=1.15)
            save(fig, "paired_differences", "配对差异与95% bootstrap区间：FiNER按题，AppWorld按完整场景；不覆盖学习seed方差及多重比较。")
    artifacts["chart_data.json"] = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False).encode() + b"\n"
    manifest = {"schema": "local-formal-figures-v1", "study": data["study"], "registry_digest": data["registry_digest"],
                "source_statistics_sha256": data["source_statistics_sha256"],
                "status": data["status"], "final_score_figures": data["final_score_figures"], "matplotlib_version": matplotlib.__version__,
                "formats": list(formats), "captions": captions, "layout_checks": layout_checks,
                "figures": [{"name": name, "caption": caption, "source_statistics_sha256": data["source_statistics_sha256"],
                             "files": {fmt: {"path": name + "." + fmt, "sha256": hashlib.sha256(artifacts[name + "." + fmt]).hexdigest()}
                                       for fmt in formats}} for name, caption in captions.items()],
                "members_sha256": {name: hashlib.sha256(content).hexdigest() for name, content in artifacts.items()}}
    artifacts["manifest.json"] = json.dumps(manifest, ensure_ascii=False, indent=2).encode() + b"\n"
    return artifacts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--final", action="store_true", help="Require completed verifier and real marker; allow saved final score metadata")
    parser.add_argument("--output-dir", type=Path, help="Write analysis.json and Chinese analysis.md; otherwise print JSON")
    parser.add_argument("--bootstrap-repeats", type=int, default=10000)
    parser.add_argument("--plots", action="store_true", help="Generate standard scientific figures; requires --output-dir and report dependencies")
    parser.add_argument("--plot-formats", nargs="+", choices=("svg", "png", "pdf"), default=["svg", "png", "pdf"])
    args = parser.parse_args()
    if args.plots and not args.output_dir:
        parser.error("--plots requires --output-dir")
    analysis = build_analysis(args.study, final=args.final, repeats=args.bootstrap_repeats)
    plots = figure_artifacts(analysis, formats=args.plot_formats) if args.plots else {}
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "analysis.json").write_text(json.dumps(analysis, ensure_ascii=False, indent=2) + "\n")
        figure_names = list(json.loads(plots["manifest.json"])["captions"]) if plots else []
        (args.output_dir / "analysis.md").write_text(render_report(analysis, figure_names=figure_names if "png" in args.plot_formats else None))
        if plots:
            (args.output_dir / "figures").mkdir(exist_ok=True)
            for name, content in plots.items():
                (args.output_dir / "figures" / name).write_bytes(content)
        print(json.dumps({"status": analysis["status"], "output_dir": str(args.output_dir.resolve()), "figures": figure_names}, ensure_ascii=False))
    else:
        print(json.dumps(analysis, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
