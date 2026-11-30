#!/usr/bin/env python3
"""Read saved learning evidence; emit metadata only, without executing artifacts.

No task/episode/generator-response files, API clients or credentials are read.
Skill/playbook/context text found inside canonical learning records is reduced
immediately to sizes and SHA-256 values and never copied to either report.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
ARMS = {
    "finer": ("baseline", "ace", "mce", "ace_no_reflection", "ace_rewrite", "mce_fixed_skill"),
    "appworld": ("baseline", "ace", "mce", "mce_fixed_skill"),
}
STATUSES = {"complete", "failed", "stopped", "pending_evaluation"}


class AuditError(ValueError):
    pass


def serialized(value: Any) -> bytes:
    # Same JSON representation used for ACE/MCE artifact digests, no trailing newline.
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf-8")


def fingerprint(data: bytes) -> dict[str, Any]:
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def integer(value: Any) -> int | None:
    return value if type(value) is int and value >= 0 else None


def scalar(value: Any) -> float | None:
    return float(value) if type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1 else None


def skill_metadata(value: Any) -> dict[str, Any] | None:
    return fingerprint(value.encode("utf-8")) if isinstance(value, str) and value.strip() else None


def context_metadata(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in value.items()):
        return None
    return {"file_count": len(value), "content_bytes": sum(len(v.encode("utf-8")) for v in value.values()),
            "serialized": fingerprint(serialized(value))}


def playbook_metadata(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, dict) or not isinstance(value.get("bullets"), list):
        return None
    return {"bullet_count": len(value["bullets"]), "serialized": fingerprint(serialized(value))}


class Reader:
    """Read fixed relative metadata paths, never paths supplied by model artifacts."""
    def __init__(self, workspace: Path):
        self.workspace = workspace.resolve()

    def path(self, relative: str) -> Path:
        path = self.workspace / relative
        if not path.resolve().is_relative_to(self.workspace):
            raise AuditError("Metadata path leaves its workspace")
        return path

    def json(self, relative: str) -> dict[str, Any] | None:
        path = self.path(relative)
        if not path.exists():
            return None
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, ValueError):
            raise AuditError("Unreadable saved metadata") from None
        if not isinstance(value, dict):
            raise AuditError("Saved metadata must be an object")
        return value

    def numbered(self, parent: str, prefix: str, digits: int) -> list[int]:
        directory = self.path(parent)
        if not directory.is_dir():
            return []
        return sorted(int(p.name[len(prefix):]) for p in directory.iterdir()
                      if p.is_dir() and p.name.startswith(prefix) and len(p.name) == len(prefix) + digits
                      and p.name[len(prefix):].isascii() and p.name[len(prefix):].isdigit())

    def stage_count(self, relative: str, stage: str, digits: int = 2) -> int:
        directory = self.path(relative)
        return sum(1 for p in directory.glob(stage + "_" + "?" * digits + ".json")
                   if p.stem.removeprefix(stage + "_").isascii()
                   and p.stem.removeprefix(stage + "_").isdigit() and p.is_file())


def counts_metadata(value: dict[str, Any] | None) -> dict[str, int | None]:
    return {key: integer(value[key]) for key in ("generator_calls", "llm_calls", "attempted_calls")
            if value and key in value}


def audit_ace(reader: Reader, formal: dict[str, Any], protocol: dict[str, Any], train_count: int | None) -> dict[str, Any]:
    learned = reader.json("learning/result.json") or {}
    calls = counts_metadata(reader.json("learning/calls.json"))
    actual_epochs = reader.numbered("learning", "epoch_", 3)
    expected_epochs = integer(protocol.get("ace_epochs"))
    epochs = sorted(set(actual_epochs) | set(range(1, (expected_epochs or 0) + 1)))
    candidates, totals = [], Counter()
    for epoch in [0, *epochs]:
        relative = "learning/baseline" if epoch == 0 else f"learning/epoch_{epoch:03d}"
        validation = reader.json(relative + "/validation.json") or {}
        checkpoint = reader.json(relative + "/playbook.json") or {}
        current_playbook = None
        statuses, stages = Counter(), Counter()
        for item in reader.numbered(relative, "item_", 5):
            item_path = f"{relative}/item_{item:05d}"
            record = reader.json(item_path + "/record.json")
            if record is not None:
                status = record.get("status")
                statuses[status if status in STATUSES else "unknown"] += 1
                if status == "complete":
                    current_playbook = playbook_metadata(record.get("playbook"))
            stages["generator_saved"] += int(reader.path(item_path + "/generator.json").is_file())
            stages["reflector_saved"] += reader.stage_count(item_path, "reflector")
            stages["curator_saved"] += reader.stage_count(item_path, "curator")
        totals.update(statuses)
        candidates.append({"epoch": epoch, "validation_score": scalar(validation.get("score")),
                           "validation_status": "RECORDED" if scalar(validation.get("score")) is not None else "PENDING",
                           "completed_items": statuses["complete"], "failed_items": statuses["failed"],
                           "stopped_items": statuses["stopped"], "recorded_items": sum(statuses.values()),
                           "expected_items": 0 if epoch == 0 else train_count,
                           "saved_stage_files": dict(stages),
                           "playbook": playbook_metadata(checkpoint.get("playbook")) or current_playbook,
                           "playbook_source": "epoch_checkpoint" if checkpoint else "latest_completed_item" if current_playbook else "PENDING"})
    selected_epoch = integer(formal.get("best_epoch"))
    selected = playbook_metadata(formal.get("artifact", {}).get("playbook")) if selected_epoch is not None else None
    rendered = reader.path("learning/best/playbook.md")
    if selected is not None and rendered.is_file():
        selected["saved_rendered_markdown"] = fingerprint(rendered.read_bytes())
    return {"mechanism": "ACE", "without_reflector": protocol.get("method") == "ace_no_reflection",
            "whole_rewrite": protocol.get("method") == "ace_rewrite", "calls": calls,
            "completed_item_records": totals["complete"], "failed_item_records": totals["failed"],
            "stopped_item_records": totals["stopped"], "epoch_candidates": candidates,
            "selected_epoch": selected_epoch, "candidate_best_epoch": integer(learned.get("best_epoch")),
            "selected_playbook": selected, "skill": None,
            "selected_context_empty": selected["bullet_count"] == 0 if selected is not None else None,
            "library_semantics": "Playbook is task context; ACE does not have an MCE engineering skill."}


def audit_mce(reader: Reader, formal: dict[str, Any], protocol: dict[str, Any]) -> dict[str, Any]:
    learned = reader.json("learning/result.json") or {}
    expected = integer(protocol.get("mce_iterations"))
    actual = reader.numbered("learning", "iteration_", 3)
    iterations = sorted(set(actual) | set(range(1, (expected or 0) + 1)))
    candidates = []
    for iteration in iterations:
        relative = f"learning/iteration_{iteration:03d}"
        record = reader.json(relative + "/record.json") or {}
        bundle = reader.json(relative + "/bundle.json") or {}
        metadata = bundle.get("metadata", {})
        if not isinstance(metadata, dict):
            raise AuditError("Invalid bundle metadata")
        skill = skill_metadata(record.get("skill", bundle.get("skill")))
        context = context_metadata(record.get("files", bundle.get("files")))
        train_score = scalar(record.get("train_score", metadata.get("train_score")))
        val_score = scalar(record.get("val_score", metadata.get("val_score")))
        status = record.get("status", metadata.get("status"))
        parent = integer(record.get("prior_best_iteration", metadata.get("prior_best_iteration")))
        candidates.append({"iteration": iteration, "status": status if status in STATUSES else "PENDING",
                           "parent_iteration": parent, "skill": skill, "context": context,
                           "train_score": train_score, "val_score": val_score,
                           "meta_call_saved": reader.path(relative + "/meta_call.json").is_file(),
                           "base_call_files": reader.stage_count(relative, "base_call", 3),
                           "context_digest_matches_record": (context["serialized"]["sha256"] == record["context_digest"]
                                                             if context is not None and "context_digest" in record else None),
                           "skill_bundle_matches_record": (skill_metadata(bundle.get("skill")) == skill
                                                           if bundle and record.get("skill") is not None else None),
                           "context_bundle_matches_record": (context_metadata(bundle.get("files")) == context
                                                             if bundle and "files" in record else None)})
    # Changes concern the first two iteration skills, never score changes or round count.
    first_two = [next((r for r in candidates if r["iteration"] == n), None) for n in (1, 2)]
    compared = all(r is not None and r["skill"] is not None for r in first_two)
    changed = first_two[0]["skill"]["sha256"] != first_two[1]["skill"]["sha256"] if compared else None
    fixed = protocol.get("method") == "mce_fixed_skill"
    artifact = formal.get("artifact", {})
    selected_iteration = integer(formal.get("best_iteration"))
    selected_skill = skill_metadata(artifact.get("skill")) if selected_iteration is not None else None
    selected_context = context_metadata(artifact.get("files")) if selected_iteration is not None else None
    skill_state = ("PENDING" if selected_iteration is None else
                   "NONE_BASELINE" if selected_iteration == 0 and artifact.get("skill") is None else
                   "RECORDED" if selected_skill is not None else "MISSING")
    baseline = reader.json("learning/baseline/val.json") or {}
    return {"mechanism": "MCE", "evolve_skills": not fixed,
            "calls": counts_metadata(reader.json("learning/calls.json")),
            "baseline_validation_score": scalar(baseline.get("score")), "iterations": candidates,
            "skill_comparison_iterations": [1, 2], "first_two_skill_changed": changed,
            "fixed_skill_reused": (not changed if compared else None) if fixed else None,
            "comparison_status": "OBSERVED" if compared else "PENDING",
            "selected_iteration": selected_iteration,
            "candidate_best_iteration": integer(learned.get("best_iteration")),
            "selected_skill": selected_skill, "selected_skill_state": skill_state,
            "selected_context": selected_context,
            "selected_context_empty": selected_context["file_count"] == 0 if selected_context is not None else None,
            "library_semantics": "Skill guides context engineering; context files are the separate solver artifact. Equal skill hashes can accompany different context hashes."}


def audit_arm(root: Path, dataset: str, method: str) -> dict[str, Any]:
    workspace = root / "runs" / f"formal_{dataset}_{method}"
    output: dict[str, Any] = {"dataset": dataset, "method": method, "workspace": str(workspace.relative_to(root)),
                              "run_status": "PENDING", "selection_accepted": False}
    try:
        reader = Reader(workspace)
        identity = reader.json("experiment.json") or {}
        protocol = identity.get("protocol", {})
        if not isinstance(protocol, dict) or (identity and (protocol.get("dataset") != dataset or protocol.get("method") != method)):
            raise AuditError("Workspace method/dataset identity differs")
        protocol = {**protocol, "method": method}
        formal = reader.json("result.json") or {}
        expected_kind = "empty" if method == "baseline" else "ace" if method.startswith("ace") else "mce"
        artifact = formal.get("artifact", {})
        if formal and (not isinstance(artifact, dict) or artifact.get("kind") != expected_kind):
            raise AuditError("Artifact kind differs from method")
        status = formal.get("status")
        output.update(run_status=status.upper() if status in {"complete", "interrupted"} else "PENDING",
                      selection_accepted=status == "complete", validation_score=scalar(formal.get("score")))
        train_ids = identity.get("train_ids")
        train_count = len(train_ids) if isinstance(train_ids, list) else None
        if method == "baseline":
            output.update(mechanism="NONE", selected_playbook=None, selected_skill=None, selected_context=None,
                          selected_skill_state="NONE_BASELINE", selected_context_empty=True,
                          library_semantics="Baseline uses empty context; no learned playbook, skill or context library.")
        elif method.startswith("ace"):
            output.update(audit_ace(reader, formal, protocol, train_count))
        else:
            output.update(audit_mce(reader, formal, protocol))
    except (AuditError, OSError, ValueError, TypeError, AttributeError, KeyError):
        # Never print exception bodies: JSON errors can include original model text.
        output.update(run_status="INVALID", selection_accepted=False, audit_error="Inconsistent or unreadable metadata; inspect saved files locally.")
    return output


def build_audit(root: Path) -> dict[str, Any]:
    return {"generated_utc": datetime.now(timezone.utc).isoformat(), "metadata_only": True,
            "scope": "Ten canonical formal workspaces; development learning evidence only, no final-test data.",
            "hash_definition": "SHA-256 over exact UTF-8 skill/rendered text; playbook/context JSON uses ensure_ascii=False, sort_keys=True, allow_nan=False, default separators, no trailing newline. Context content_bytes excludes filenames and JSON framing.",
            "interpretation": "Saved role files/counts show persisted stages, not independent HTTP requests or semantic quality. Hash differences establish byte changes only, not improvement. PENDING is not failure or successful completion; selection_accepted requires formal result status complete.",
            "arms": [audit_arm(root, dataset, method) for dataset, methods in ARMS.items() for method in methods]}


def display(value: Any) -> str:
    return "PENDING" if value is None else str(value)


def digest_short(value: dict[str, Any] | None, nested: bool = False) -> str:
    if value is None:
        return "PENDING"
    item = value["serialized"] if nested else value
    return f"{item['bytes']} B / {item['sha256'][:16]}"


def render_markdown(report: dict[str, Any]) -> str:
    lines = ["# 学习机制审计", "", "生成时间（UTC）: " + report["generated_utc"], "",
             "只报告机制元数据，不包含任务、答案、参考解或任何 skill/context 原文；不执行检索代码。", "",
             "PENDING 表示未有完整证据。stage 文件数不是实际 API 请求数；哈希变化只证明字节发生变化，不能证明语义改进。完整 SHA-256 和哈希定义见 learning_audit.json。", "",
             "| 数据集 | 方法 | 正式选择状态 | 验证标量 | 选中版本 |", "| --- | --- | --- | ---: | --- |"]
    for arm in report["arms"]:
        version = arm.get("selected_epoch", arm.get("selected_iteration"))
        if arm["method"] == "baseline":
            version = "无库"
        lines.append(f"| {arm['dataset']} | {arm['method']} | {arm['run_status']} | {display(arm.get('validation_score'))} | {display(version)} |")
    for arm in report["arms"]:
        lines.extend(["", f"## {arm['dataset']} / {arm['method']}", ""])
        if arm["run_status"] == "INVALID":
            lines.append(arm["audit_error"])
            continue
        if arm["method"] == "baseline":
            lines.append("基线使用空上下文，没有学习库、playbook 或 MCE skill。")
        elif arm["mechanism"] == "ACE":
            lines.extend([f"完成处理 {arm['completed_item_records']} 项；失败 {arm['failed_item_records']} 项；停止 {arm['stopped_item_records']} 项。记录调用计数: `{json.dumps(arm['calls'], sort_keys=True)}`。", "",
                          "| epoch | 验证分数 | 完成/预期处理 | Generator / Reflector / Curator 已保存文件 | playbook 条数 | JSON bytes / SHA-256前16位 |",
                          "| ---: | ---: | --- | --- | ---: | --- |"])
            for row in arm["epoch_candidates"]:
                stages = row["saved_stage_files"]
                stage_text = " / ".join(str(stages.get(k, 0)) for k in ("generator_saved", "reflector_saved", "curator_saved"))
                book = row["playbook"]
                lines.append(f"| {row['epoch']} | {display(row['validation_score'])} | {row['completed_items']}/{display(row['expected_items'])} | {stage_text} | {display(book['bullet_count'] if book else None)} | {digest_short(book, True)} |")
            selected = arm["selected_playbook"]
            rendered = selected.get("saved_rendered_markdown") if selected is not None else None
            rendered_text = f"；实际保存的渲染上下文: {digest_short(rendered)}" if rendered is not None else ""
            lines.extend(["", f"选中 epoch: {display(arm['selected_epoch'])}；选中 playbook 条数: {display(selected['bullet_count'] if selected else None)}；JSON: {digest_short(selected, True)}。",
                          f"选中上下文是否为空: {display(arm['selected_context_empty'])}{rendered_text}。",
                          "ACE playbook 是任务上下文，不是 MCE 的工程 skill。epoch 0 是空库候选；只按验证分数选择，未完成正式选择不视为已验收。"])
        else:
            lines.extend(["MCE skill 指导上下文工程；context 文件是独立的求解器产物。两者分别计算哈希，skill 复用不意味着 context 不变。", "",
                          "| iteration | 状态 | parent iteration | train / val | skill bytes / SHA-256前16位 | context 文件数 / 内容bytes / JSON SHA-256前16位 | meta / base 已保存文件 |",
                          "| ---: | --- | ---: | --- | --- | --- | --- |"])
            for row in arm["iterations"]:
                context = row["context"]
                context_text = f"{context['file_count']} / {context['content_bytes']} / {context['serialized']['sha256'][:16]}" if context else "PENDING"
                lines.append(f"| {row['iteration']} | {row['status']} | {display(row['parent_iteration'])} | {display(row['train_score'])} / {display(row['val_score'])} | {digest_short(row['skill'])} | {context_text} | {int(row['meta_call_saved'])} / {row['base_call_files']} |")
            changed = arm["first_two_skill_changed"]
            observed = "PENDING" if changed is None else "是（字节哈希不同）" if changed else "否（字节哈希相同）"
            selected_skill_text = ("无 skill（iteration 0 基线）" if arm["selected_skill_state"] == "NONE_BASELINE"
                                   else digest_short(arm["selected_skill"]))
            empty_context_text = ("0 文件、0 内容bytes（空上下文）" if arm["selected_context_empty"] is True
                                  else "PENDING" if arm["selected_context_empty"] is None else "非空文件集")
            lines.extend(["", f"第1至第2轮 skill 是否变化: {observed}；固定 skill 是否复用: {display(arm['fixed_skill_reused']) if not arm['evolve_skills'] else '不适用'}。",
                          f"选中 iteration: {display(arm['selected_iteration'])}；选中 skill: {selected_skill_text}；选中 context: {empty_context_text}；JSON: {digest_short(arm['selected_context'], True)}。",
                          f"工程调用计数: `{json.dumps(arm['calls'], sort_keys=True)}`。记录是机制证据，效果结论仍需冻结测试。"])
    return "\n".join(lines) + "\n"


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        stream.write(text)
        temporary = stream.name
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    root = args.root.resolve()
    report = build_audit(root)
    output = args.output_dir or root / "reports"
    atomic_write(output / "learning_audit.json", json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    atomic_write(output / "learning_audit.md", render_markdown(report))
    print(f"Learning audit written for {len(report['arms'])} canonical arms; metadata only.")


if __name__ == "__main__":
    main()
