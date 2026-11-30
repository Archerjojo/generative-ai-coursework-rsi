#!/usr/bin/env python3
"""Package a completed LOCAL study only after a SHA-bound final delivery review.

Only registered source snapshots, fixed configuration, source/version metadata,
score-only final outcomes and full training audit evidence are included. Final
task/answer text, raw ledger responses, credentials, weights, venvs and paper are excluded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import sqlite3
import tempfile
import zipfile

import analyze_local_results as analysis
import local_delivery_readiness as review_gate
import context_extension_reporting as extension_reporting

ROOT = Path(__file__).resolve().parents[1]
SECRET = re.compile(rb"(?:-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{20,}|Bearer [A-Za-z0-9._~-]{32,})")
EXCLUDED = {".git", ".venv", ".venv-appworld", "__pycache__", ".cache", "node_modules", "paper", "models"}
DOCS = ("ACE.md", "MCE.md", "APPWORLD.md", "DATA.md", "ARCHITECTURE.md", "LOCAL_FORMAL_PLAN.md",
        "PROJECT_ACCEPTANCE_LOCAL.md", "LOCAL_SEMANTIC_REVIEW.md")
TOOLS = ("scripts/analyze_local_results.py", "scripts/package_local_delivery.py", "scripts/local_delivery_readiness.py",
         "scripts/audit_local_execution.py", "tests/test_audit_local_execution.py",
         "tests/test_local_delivery.py", "tests/test_local_delivery_readiness.py",
         "scripts/context_extension.py", "scripts/context_extension_reporting.py", "scripts/probe_context_40k.py",
         "scripts/local_study_progress.py", "scripts/local_study_progress.html",
         "tests/test_context_extension.py", "tests/test_context_extension_reporting.py")
ENGINEERING_FILES = ("scripts/check_capacity_rejection.py", "tests/test_capacity_rejection_probe.py",
                     "tests/test_ace.py", "tests/test_local_formal_core.py",
                     "reports/local_capacity_rejection_design_20261125.md")


class DeliveryError(ValueError):
    """A complete, isolated and credential-free package cannot be made."""


def ledger_without_text(path: Path, *, arms: set[str] | None = None) -> list[dict]:
    """Export an explicit scalar metadata allowlist, never raw responses."""
    if path.is_symlink():
        raise DeliveryError("Ledger source cannot be symlinked")
    rows = []
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        fields = ["id", "cache_key", "created", "status", "charged", "reserved"]
        metadata_keys = ("purpose", "requested_model", "backend", "model_revision", "max_tokens", "prompt_tokens_checked", "context_limit_tokens", "enable_thinking", "generation_protocol")
        response_keys = ("usage", "actual_model", "provider_request_id", "finish_reason", "seconds", "output_usable", "raw_output_sha256", "think_open_count", "think_close_count", "pricing_status", "accounted_cost")
        columns = fields + ["json_extract(metadata,'$." + key + "')" for key in metadata_keys]
        columns += ["json_extract(response,'$.metadata." + key + "')" for key in response_keys]
        for row in db.execute("SELECT " + ",".join(columns) + " FROM requests ORDER BY created,id"):
            entry = dict(zip(fields, row[:len(fields)]))
            start = len(fields)
            entry["request_metadata"] = dict(zip(metadata_keys, row[start:start + len(metadata_keys)]))
            if arms is not None and extension_reporting.arm_for_purpose(entry["request_metadata"]["purpose"]) not in arms:
                continue
            start += len(metadata_keys)
            response = dict(zip(response_keys, row[start:]))
            if response["usage"] is not None:
                response["usage"] = json.loads(response["usage"])
            entry["response_metadata"] = response
            rows.append(entry)
    return rows


def safe_relative(name: str) -> PurePosixPath:
    path = PurePosixPath(name)
    if (not name or path.is_absolute() or ".." in path.parts or "\\" in name
            or any(part in EXCLUDED for part in path.parts)
            or any(part.startswith(".env") for part in path.parts)
            or path.suffix.lower() in {".key", ".pem", ".p12", ".pyc", ".safetensors", ".pt", ".bin", ".zip"}):
        raise DeliveryError("Unsafe or excluded archive path")
    return path


def checked_file(path: Path, base: Path) -> bytes:
    if not path.resolve().is_relative_to(base.resolve()):
        raise DeliveryError("Selected file escapes its allowed root")
    current = path
    while current != base:
        if current.is_symlink():
            raise DeliveryError("Selected source/evidence cannot be symlinked")
        current = current.parent
    if not path.is_file():
        raise DeliveryError("Required selected file is missing")
    return path.read_bytes()


def provenance_references(reg: dict, root: Path) -> dict:
    """Verify chain references but copy no historical benchmark scores/logs."""
    references, seen = {}, set()
    def reference(relative, *, expected=None, role):
        relative = str(safe_relative(relative))
        content = checked_file(root / relative, root)
        observed = hashlib.sha256(content).hexdigest()
        if expected is not None and observed != expected:
            raise DeliveryError("Bound provenance SHA256 differs")
        entry = references.setdefault(relative, {"path": relative, "sha256": observed, "roles": []})
        if role not in entry["roles"]:
            entry["roles"].append(role)
        return content
    def amendment(bound, depth=0):
        relative = bound["path"]
        if relative in seen or depth >= 16:
            raise DeliveryError("Provenance amendment chain is cyclic or too deep")
        seen.add(relative)
        review = json.loads(reference(relative, expected=bound["sha256"], role="engineering_amendment"))
        for name, sha in review.get("evidence_sha256", {}).items():
            reference(name, expected=sha, role="engineering_evidence_only_not_benchmark_results")
        if review.get("parent_study"):
            parent = str(safe_relative(review["parent_study"]))
            parent_registry = json.loads(reference(parent + "/registry.json", role="parent_registry_identity"))
            if analysis.digest(parent_registry) != review.get("parent_registry_digest"):
                raise DeliveryError("Provenance parent registry digest differs")
            reference(parent + "/registry_digest.json", role="parent_registry_digest")
            for name, sha in review.get("before_source_hashes", {}).items():
                reference(parent + "/source_snapshot/" + str(safe_relative(name)), expected=sha, role="parent_registered_source")
        if review.get("previous_amendment"):
            amendment(review["previous_amendment"], depth + 1)
    approval = reg.get("pilot_approval")
    if approval:
        review = json.loads(reference(approval["path"], expected=approval["sha256"], role="pilot_approval_identity"))
        if review.get("semantic_report"):
            reference(review["semantic_report"], expected=review.get("semantic_report_sha256"), role="pilot_semantic_review")
    if reg.get("pilot_study"):
        reference(str(safe_relative(reg["pilot_study"])) + "/registry.json", role="pilot_registry_identity")
    if reg.get("engineering_amendment"):
        amendment(reg["engineering_amendment"])
    return {"scope": "SHA256 references only; historical pilot/parent benchmark scores are not archive results",
            "references": [references[key] for key in sorted(references)]}


def reproduction_text(study_name: str, registry_digest: str) -> str:
    return f"""# 本地实验复现与归档说明

本包只对应 `{study_name}`，registry SHA256 为 `{registry_digest}`。
打包前检查真实 STUDY_COMPLETED 标记和 `local_study.verify(completed=True)`，并要求独立的最终交付审阅。
最终审阅绑定本轮registry、全部10组选中产物、完整语义/来源审计、中文分析及实际图表SHA。
`MANIFEST.json` 分别记录 execution_complete_verified 与 delivery_ready；前者仅表示实验执行完成。
源码来自登记时的 source_snapshot 并逐文件核验SHA；分析/打包工具另行标记，未修改登记源码。
容量probe、相关机制/门禁测试和设计说明作为工程支持材料保留；工程amendment前驱、
pilot审批、parent身份与证据文件在 `provenance/engineering_chain_references.json` 记录原路径/SHA，
不将历史benchmark成绩并入当前结果。
本包不含论文、密钥、模型权重、虚拟环境、最终测试题目/参考答案/预测文本、原始SQLite或其它历史结果。
训练题目、训练参考答案、轨迹和学习角色响应作为审计证据完整保留在 `evidence/` 的学习目录中，
只用于复核已发生的学习，不得将验证/最终测试反馈用于优化器或检索。
`results/final_scores.json` 只有预登记ID和分数/格式错误，不含题目、标签答案或预测文本。
若registry含context_extension，FiNER baseline/ACE选择继承父轮32K计算，保留原身份、
inheritance manifest及父provider；全部最终测试在本轮40K执行。累计成本保留父轮408次，
其中305次属于继承选择、103次属于废弃MCE；工程probe和本轮新生成另外累计，继承不重复相加。
`logs/inherited_ledger_requests_without_text.json` 仅导出两组继承来源的非文本请求元数据；
父server原始payload及其它外部依赖仅记原路径/SHA，不能把解压包当作全部外部证据。
40K修订的最终交付额外要求绑定并重新核验通过的execution_audit；不以预算修订绕过10/14或语义审阅。
`logs/` 含本轮逐请求非文本账本导出、调用事件和训练元数据汇总；不包含原始账本response文本。
`evidence/<数据集_方法>/` 保留学习记录、generator/reflector/curator、拒绝与回退证据、
checkpoint、训练证据分页和原始训练视图；文件按字节归档并记录SHA，不重写训练过程。

## 环境、模型与数据

使用 Python 3.11 创建任务环境，参考 `pyproject.toml` 与 `configs/requirements-appworld.lock`、
`configs/requirements-research.lock`；二者保留原configs路径。
本机推理环境的核心库版本写入 `configs/requirements-local-inference-core.lock`，根据本轮真实
server_ready健康记录生成，含CUDA版本后缀；按匹配CUDA的官方PyTorch wheel源安装。
该文件仅锁定torch/transformers两个直接依赖，不能冒充完整推理环境的传递依赖freeze；
其它依赖需按相应版本安装并记录。`versions/model_runtime.json` 保留本轮引擎与设备设置。
AppWorld 使用记录的 ACE fork commit、官方 data-0.1.0.bundle 和安装版本；FiNER 按
`provenance/data_sources.json` 中上游commit、文件SHA和清洗说明获取数据；核对 `docs/DATA.md`、
`docs/APPWORLD.md`。最终成员以 `evidence/registry.json` 为准，不重新抽取替代同规模成员。
Qwen3-14B BF16 的revision、解码、窗口和模型服务库版本均在固定配置和 `versions/`。
模型权重需独立下载并核验；不要将本包的 API 接口形式误解为付费外部服务。

## 分析现有完整运行

绘图使用独立分析环境，不改变运行中的AppWorld或推理环境：

```bash
python3.11 -m venv .venv-analysis
.venv-analysis/bin/python -m pip install -e '.[report]'
```

当前机器已有 `.venv` 研究环境包含matplotlib3.11.2，可作为只读绘图环境；无需给运行环境换库。
分析环境缺AppWorld时，final校验由原`.venv-appworld`只读子进程执行相同官方completed验证。
图表只从核验后的数字元数据绘制，不会启动模型或加载任务原文。若官方核验失败，不会出最终图。

在原项目、原完整study目录执行：

```bash
.venv-appworld/bin/python scripts/local_study.py verify --study runs/{study_name} --completed
.venv-analysis/bin/python scripts/analyze_local_results.py --study runs/{study_name} --final --plots --output-dir reports/local_final_analysis
.venv-analysis/bin/python scripts/local_delivery_readiness.py draft --study runs/{study_name} --output reports/local_final_review.json
# 按 docs/LOCAL_SEMANTIC_REVIEW.md 完成全部最终产物审阅，填写证据与真实SHA后验证；draft不能打包。
.venv-analysis/bin/python scripts/local_delivery_readiness.py validate --study runs/{study_name} --review reports/local_final_review.json
.venv-analysis/bin/python scripts/package_local_delivery.py --study runs/{study_name} --review reports/local_final_review.json --output delivery/local_project.zip
```

只需查看本包的汇总结果时，阅读 `analysis/analysis.md` 和 `analysis/analysis.json`；配对统计所需
分数保存在 `results/final_scores.json`，随机seed、重采样次数和单位保存在analysis JSON中。
`analysis/figures/` 保留独立SVG/PNG/PDF、精确绘图数据和SHA清单；数据缺失不会画成0。
Token/耗时图仅覆盖成功completion事件，失败/uncertain请求另见账本。
研究完成核验仅是实验门禁；本包另核验独立最终审阅的结构、覆盖、身份与SHA。
`analysis/` 使用审阅时的原始统计、中文叙述和图表字节，不在打包时重新生成；`review/` 按项目相对路径保留核心最终审计报告、统计、中文叙述、图表及审阅记录原件。
补充来源附件 `evidence_files` 只保留经核验的原路径/SHA引用，不复制其payload，不将历史成绩混入本轮结果。
语义/来源完整性是署名审阅者附证据的声明，结构核验不能自动证明知识正确；已发现的错误/缺乏支持的知识必须披露。
FiNER按题配对，AppWorld按完整三任务场景配对，不能把三任务当独立场景。

## 独立重新实验

原registry/provider包含绝对路径，按原样保存以保留身份，不能改写它们冒充原运行。
重跑须在具备模型/数据/环境的项目中，按当前注册器的
pilot、语义审查和工程修订证据要求新登记一个独立study，使用新的账本、缓存命名空间与源码快照。
注册入口：`scripts/local_study.py register --help`；后台监督入口：
`scripts/supervise_local_study.py --help`。满足新登记的前置证据后才运行监督入口。
本包不携带先前pilot/其它失败轮次来替代这些前置证据；缺失时必须重新形成并审查。
因此，即使训练与容量拒绝可从本包独立复核，完整官方 verify 仍需要外部数据、原绝对路径，
以及registry所绑定的pilot审批/修订/parent身份等历史来源证据；不能声称解压包即可通过所有门禁。
可将 `evidence/` 按原study布局放回原绝对路径后补齐这些来源前置项；不要对原目录做覆盖写入。
本包未提供可盲目续跑的状态，不得以重新实验覆盖已经发生的学习或测试。
不得对历史正式目录盲目续跑，不将部分结果、验证分数、单元测试或参考解环境成绩当最终测试。
完整研究必须10组选完、统一freeze、14项最终评估全部完成并通过completed核验。

独立工具 `scripts/audit_local_execution.py` 核对原研究目录的生成元数据、账本、缓存事件和训练角色来源。
原始server生成日志不在ZIP中，该全量源审计需要保留的原目录，不声称解压即可重做。
它不重建MCE完整history/选择链，也不替代最终逐claim语义/来源审查。

自动报告不能替代学习产物语义/来源审计，不能据单seed/少场景区间宣称论文级泛化优势。
"""


def collect_members(study: Path, *, root: Path = ROOT, repeats: int = 10000,
                    review_path: Path | None = None) -> dict[str, bytes]:
    study, root = Path(study).resolve(), Path(root).resolve()
    reg = analysis.registry(study)
    # This gate runs BEFORE reading any final scores or creating an output file.
    report = analysis.build_analysis(study, final=True, repeats=repeats)
    if report["status"] != "complete_verified" or report["selection_complete"] != 10 or report["final_evaluations_verified"] != 14:
        raise DeliveryError("Only a verified 10/14 completed local study can be packaged")
    if review_path is None:
        raise DeliveryError("A final semantic/source delivery review is required (--review); execution completion alone is insufficient")
    readiness = review_gate.validate_delivery_readiness(study, review_path, root=root, execution_report=report)
    reviewed_members = review_gate.delivery_members(readiness, root=root)
    # All subsequent summaries use the exact reviewed snapshot. A fresh report
    # was compared above, excluding only its generated_beijing timestamp.
    report = readiness["reviewed_statistics"]
    members = {}
    evidence_hashes = {}
    def add(name: str, content: bytes):
        safe_relative(name)
        if name in members:
            raise DeliveryError("Duplicate archive member")
        if SECRET.search(content):
            raise DeliveryError("Credential-like material detected; archive creation refused")
        members[name] = content
    def add_json(name: str, value):
        add(name, json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False).encode() + b"\n")
    for relative, expected_sha in reg["implementation_hashes"].items():
        path = safe_relative(relative)
        if path.parts[0] not in {"src", "scripts", "vendor"} or path.suffix not in {".py", ".txt"}:
            raise DeliveryError("Unexpected registered source path")
        content = checked_file(study / "source_snapshot" / str(path), study / "source_snapshot")
        if hashlib.sha256(content).hexdigest() != expected_sha:
            raise DeliveryError("Registered source snapshot SHA256 differs")
        add(str(path), content)
    for name in TOOLS:
        if name not in members:
            add(name, checked_file(root / name, root))
    required_engineering = any(protocol.get("capacity_policy") == "reject_update" for protocol in reg["protocols"].values())
    included_engineering = []
    for name in ENGINEERING_FILES:
        if required_engineering or (root / name).exists():
            add(name, checked_file(root / name, root))
            included_engineering.append(name)
    for name in ("pyproject.toml",):
        add(name, checked_file(root / name, root))
    for name in DOCS:
        path = root / "docs" / name
        if path.is_file():
            add("docs/" + name, checked_file(path, root))
    for name in ("requirements-appworld.lock", "requirements-research.lock"):
        path = root / "configs" / name
        add("configs/" + name, checked_file(path, root))
    path = root / ".appworld" / "installed-requirements.txt"
    if path.is_file():
        add("versions/appworld-installed-requirements.txt", checked_file(path, root))
    server = analysis.optional(study / "server_ready.json")
    health = server.get("health", {})
    add_json("versions/model_runtime.json", {key: health[key] for key in (
        "model", "model_revision", "torch", "transformers", "dtype", "attention", "gpu_name",
        "generation_protocol", "suppressed_token_ids", "seed", "do_sample", "context_limit_tokens", "max_output_tokens") if key in health})
    versions = {}
    for name in ("torch", "transformers"):
        value = health.get(name)
        if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9.+_-]+", value):
            raise DeliveryError("Actual local inference runtime versions are missing or malformed")
        versions[name] = value
    add("configs/requirements-local-inference-core.lock", (
        "# Actual server_ready versions; direct inference dependencies only.\n"
        "# Not a complete transitive environment freeze; use matching CUDA wheels.\n"
        + "".join(name + "==" + value + "\n" for name, value in versions.items())).encode())
    add_json("provenance/data_sources.json", reg["data_sources"])
    add_json("provenance/engineering_chain_references.json", provenance_references(reg, root))
    for name in ("registry.json", "registry_digest.json", "STUDY_COMPLETED.json", "all_frozen.json", "provider.json", "finer.json", "appworld.json"):
        content = checked_file(study / name, study)
        add("evidence/" + name, content)
        evidence_hashes[name] = hashlib.sha256(content).hexdigest()
    # Export scalar per-request evidence for exact accounting without copying
    # response text or the mutable SQLite database.
    ledger_path = Path(reg["provider"]["ledger_file"])
    ledger_rows = ledger_without_text(ledger_path) if ledger_path.exists() else []
    add_json("logs/ledger_requests_without_text.json", ledger_rows)
    extension = extension_reporting.extension(study, reg)
    if extension:
        for relative, expected in extension.get("extension_source_hashes", {}).items():
            path = safe_relative(relative)
            if path.parts[0] not in {"scripts", "tests"} or path.suffix != ".py":
                raise DeliveryError("Unexpected context-extension source path")
            content = checked_file(study / "source_snapshot" / str(path), study / "source_snapshot")
            if hashlib.sha256(content).hexdigest() != expected:
                raise DeliveryError("Context-extension source snapshot SHA256 differs")
            if str(path) in members:
                if members[str(path)] != content:
                    raise DeliveryError("Archived reporting tool differs from its registered context-extension source")
            else:
                add(str(path), content)
        add("evidence/context_extension.json", checked_file(study / reg["context_extension"]["path"], study))
        parent = Path(extension["parent_study"])
        # Parent identities and scalar metadata only; raw generation log and
        # ledger response text remain external SHA references.
        for name in ("registry.json", "registry_digest.json", "provider.json", "server/server_identity.json"):
            add("provenance/inherited_parent/" + name, checked_file(parent / name, parent))
        add_json("provenance/context_extension_external_references.json", {
            "parent_study": str(parent), "parent_registry_digest": extension["parent_registry_digest"],
            "parent_evidence_sha256": extension["parent_evidence_sha256"],
            "model_files_sha256": extension["model_files_sha256"], "candidate_evidence": extension.get("evidence", {}),
            "scope": "External dependencies by original path/SHA; no parent server payloads or discarded-arm task/answer text copied"})
        for reference in extension.get("evidence", {}).values():
            name = str(safe_relative(reference["path"]))
            content = checked_file(root / name, root)
            if hashlib.sha256(content).hexdigest() != reference["sha256"]:
                raise DeliveryError("Context-extension approval/probe evidence differs")
            add("provenance/context_extension_inputs/" + name, content)
        add_json("logs/inherited_ledger_requests_without_text.json", ledger_without_text(parent / "usage.sqlite3", arms=set(extension["inherited_arms"])))
        add_json("logs/cumulative_generation_accounting.json", report["cumulative_accounting"])
    outcomes = []
    selection_metadata = []
    for arm in report["arms"]:
        dataset, method = arm["dataset"], arm["method"]
        workspace = study / f"{dataset}_{method}"
        identity_names = ("experiment.json", "frozen.json") + (("inheritance.json", "inherited_parent_identity.json") if extension and workspace.name in extension["inherited_arms"] else ())
        for name in identity_names:
            content = checked_file(workspace / name, study)
            add(f"evidence/{dataset}_{method}/{name}", content)
            evidence_hashes[f"{dataset}_{method}/{name}"] = hashlib.sha256(content).hexdigest()
        result_path = workspace / "result.json"
        add(f"evidence/{dataset}_{method}/result.json", checked_file(result_path, study))
        # Keep full TRAINING evidence as bytes. No data task files, raw server
        # payloads, or final-test episodes are selected by this allowlist.
        for tree_name in ("learning", "training_evidence", "raw_training", "episodes/train", "metrics/train", "metrics/val"):
            tree = workspace / tree_name
            if tree.is_symlink():
                raise DeliveryError("Training evidence directory cannot be symlinked")
            if tree.is_dir():
                for directory, directories, filenames in os.walk(tree, followlinks=False):
                    base = Path(directory)
                    for name in directories:
                        if (base / name).is_symlink():
                            raise DeliveryError("Training evidence contains a symlink")
                    directories[:] = sorted(name for name in directories if name not in EXCLUDED)
                    for name in sorted(filenames):
                        path = base / name
                        if path.suffix.lower() not in {".json", ".jsonl", ".md", ".txt", ".py", ".csv"}:
                            raise DeliveryError("Unexpected training evidence type; explicit review required")
                        relative = path.relative_to(workspace).as_posix()
                        content = checked_file(path, study)
                        add(f"evidence/{dataset}_{method}/{relative}", content)
                        evidence_hashes[f"{dataset}_{method}/{relative}"] = hashlib.sha256(content).hexdigest()
        for name in ("completion_events.jsonl", "evidence_access.jsonl"):
            path = workspace / name
            if path.exists():
                content = checked_file(path, study)
                add(f"evidence/{dataset}_{method}/{name}", content)
                evidence_hashes[f"{dataset}_{method}/{name}"] = hashlib.sha256(content).hexdigest()
        evidence_hashes[f"{dataset}_{method}/result.json"] = hashlib.sha256(checked_file(result_path, study)).hexdigest()
        selection_metadata.append({key: arm[key] for key in ("dataset", "method", "status", "validation_score", "stop_reason", "learning_seconds", "history", "capacity_policy", "declared_item_capacity_rejections", "selection_origin") if key in arm})
        for split, ids in reg["task_ids"][dataset]["test"].items():
            path = workspace / f"evaluation_{split}.json"
            raw = analysis.read_json(path)
            # Explicit allowlist prevents extra task/answer/rollout fields from
            # escaping even if a future evaluator starts writing them.
            rows = [{key: row[key] for key in ("id", "score", "format_error") if key in row} for row in raw["per_example_scores"]]
            outcomes.append({"dataset": dataset, "method": method, "split": split, **arm["evaluations"][split], "per_example_scores": rows})
            evidence_hashes[f"{dataset}_{method}/evaluation_{split}.json"] = hashlib.sha256(checked_file(path, study)).hexdigest()
    add_json("results/final_scores.json", outcomes)
    add_json("results/selection_metadata.json", selection_metadata)
    add_json("logs/local_ledger_summary.json", report["ledger"])
    add_json("logs/completion_summaries.json", [{"dataset": arm["dataset"], "method": arm["method"], **arm["completion_events"]} for arm in report["arms"]])
    add_json("logs/learning_summaries.json", [{"dataset": arm["dataset"], "method": arm["method"], **arm["learning"]} for arm in report["arms"]])
    events = []
    path = study / "coordinator_events.jsonl"
    if path.exists():
        for line in checked_file(path, study).decode().splitlines():
            raw = json.loads(line)
            events.append({key: raw[key] for key in ("action", "dataset", "method", "split", "exit_code", "elapsed_seconds", "reused") if key in raw})
    add_json("logs/coordinator_summary.json", events)
    for name, content in reviewed_members.items():
        add(name, content)
    def reviewed_bytes(ref):
        return reviewed_members["review/" + ref["path"]]
    add("analysis/analysis.json", reviewed_bytes(readiness["statistics"]))
    add("analysis/analysis.md", reviewed_bytes(readiness["narrative"]))
    add("analysis/semantic_source_audit.md", reviewed_bytes(readiness["semantic_source_audit"]))
    figure_ref = readiness["figure_manifest"]
    figure_manifest = json.loads(reviewed_bytes(figure_ref))
    figure_directory = PurePosixPath(figure_ref["path"]).parent
    for name in list(figure_manifest["members_sha256"]) + [PurePosixPath(figure_ref["path"]).name]:
        original = "review/" + str(figure_directory / name)
        add("analysis/figures/" + name, reviewed_members[original])
    add_json("analysis/delivery_readiness.json", {key: value for key, value in readiness.items() if key != "reviewed_statistics"})
    add("REPRODUCE.md", reproduction_text(study.name, analysis.digest(reg)).encode())
    manifest = {"schema": "local-formal-delivery-v2", "study": study.name, "status": "delivery_ready",
                "execution_status": "execution_complete_verified", "delivery_status": "delivery_ready",
                "final_delivery_review": readiness["review"], "review_members_root": "review/",
                "reviewed_statistics_sha256": readiness["statistics"]["sha256"],
                "source_statistics_sha256": readiness["source_statistics_sha256"],
                "review_validation_limit": readiness["validation_limit"],
                "registry_digest": analysis.digest(reg), "official_completed_verification": report["identity_verification"],
                "source": "registered source_snapshot; separately identified unbound reporting tools",
                "reporting_tools": list(TOOLS), "engineering_support_files": included_engineering, "omissions": ["paper", "credentials", "venvs", "weights", "final task/reference/prediction text", "raw ledger database/response text", "other historical results"],
                "context_extension": report.get("context_extension"),
                "cumulative_accounting": report.get("cumulative_accounting"),
                "original_evidence_sha256": evidence_hashes,
                "members_sha256": {name: hashlib.sha256(content).hexdigest() for name, content in sorted(members.items())}}
    add_json("MANIFEST.json", manifest)
    return members


def package(study: Path, output: Path, *, root: Path = ROOT, repeats: int = 10000,
            review_path: Path | None = None) -> dict:
    study, output = Path(study).resolve(), Path(output).absolute()
    if output.suffix.lower() != ".zip" or output.exists() or output.is_symlink():
        raise DeliveryError("Output must be a new .zip path")
    if output.resolve().is_relative_to(study):
        raise DeliveryError("Delivery output must be outside the immutable study directory")
    members = collect_members(study, root=root, repeats=repeats, review_path=review_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=output.parent, prefix=".local-delivery-", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name, content in sorted(members.items()):
                archive.writestr(name, content)
        with zipfile.ZipFile(temporary) as archive:
            if archive.testzip() is not None:
                raise DeliveryError("Archive integrity check failed")
        # Atomic creation, with no replacement if another writer won the name.
        os.link(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return {"status": "delivery_ready", "execution_status": "execution_complete_verified",
            "delivery_status": "delivery_ready", "output": str(output.resolve()), "members": len(members),
            "sha256": hashlib.sha256(output.read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--review", required=True, type=Path, help="Final SHA-bound semantic/source and delivery review JSON")
    args = parser.parse_args()
    print(json.dumps(package(args.study, args.output, review_path=args.review), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
