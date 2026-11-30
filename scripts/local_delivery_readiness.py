#!/usr/bin/env python3
"""Bind a reviewer-declared final delivery to the exact reviewed evidence.

Execution completion alone is insufficient. A final review uses schema
``local-formal-delivery-review-v1``, status ``final_complete``, the study name,
registry_digest, and selected_artifact_digests keyed by ``dataset/method``.
``semantic_source_audit`` has status final_complete, scope
final_selected_artifacts_all_10, reviewer, reviewed_at, reviewer_declaration,
train_only_sources=True, no_dev_test_text_used=True, report={path,sha256}, and
coverage for exactly those ten arms. Every coverage entry records artifact_digest,
semantic_status/source_status (complete, or not_applicable_empty_artifact),
source_scope=train_only, claim_unit, claim_count, semantic_reviewed_count,
source_reviewed_count, incorrect_claim_count, unsupported_claim_count, findings,
and evidence_locator (a literal heading/locator in the audit report). Empty
artifacts also need a reason. Incorrect/unsupported claims are allowed; this is
an audit-completeness declaration, not a guarantee that the knowledge is true.
Optional audit.evidence_files are SHA-only provenance references: validate and
rehash them, but never copy their payloads as current results or review members.

``final_analysis`` has status final_complete, language=zh-CN, statistics/report/
figure_manifest references {path,sha256}, and sections mapping REQUIRED_SECTIONS
to distinct literal headings in the Chinese narrative. Reports/figures must live
under reports/ or docs/ inside this project. The figures manifest is emitted by
analyze_local_results --final --plots. Statistics-file SHA binds exact JSON bytes;
source_statistics_sha256 binds statistics_digest (only generated_beijing omitted).

Example: python scripts/local_delivery_readiness.py draft --study runs/NAME
--output reports/NAME_review.json. This creates ONLY an invalid draft template;
a reviewer must perform and declare the actual full review before validation.
Then use ``validate --study runs/NAME --review reports/NAME_review.json``.

Package integration: call validate_delivery_readiness(study, review, root=ROOT,
execution_report=fresh_final_report), then add delivery_members(result,root=ROOT).
Use result['reviewed_statistics'] for machine analysis, and archive the referenced
original report/figures bytes. Do not regenerate figures after review. Fresh and
reviewed statistics must agree except their top-level generated_beijing field.
See docs/LOCAL_SEMANTIC_REVIEW.md for the review procedure and AI-assistance
disclosure, and docs/PROJECT_ACCEPTANCE_LOCAL.md for project acceptance.
No model requests or dev/test task/answer text are used by this module.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import struct
from typing import Any
import xml.etree.ElementTree as ET

import analyze_local_results as analysis

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "local-formal-delivery-review-v1"
REQUIRED_SECTIONS = (
    "methods_protocol", "final_effects", "ace_mce_comparison", "ablations",
    "cost", "context_growth", "capacity_failures", "semantic_findings",
    "limitations_deviations",
)
REQUIRED_FIGURES = {
    "selection_validation", "final_scores", "paired_differences",
    "completion_costs", "context_growth", "capacity_outcomes",
}
SHA_RE = re.compile(r"[0-9a-f]{64}\Z")


class ReadinessError(analysis.AnalysisError):
    """The evidence does not support final delivery readiness."""


def _need(condition: bool, message: str) -> None:
    if not condition:
        raise ReadinessError(message)


def _text(value: Any, field: str) -> str:
    _need(isinstance(value, str) and bool(value.strip()), f"Missing {field}")
    return value


def _object(value: Any, field: str) -> dict:
    _need(isinstance(value, dict), f"Expected object: {field}")
    return value


def _json(raw: bytes, field: str) -> dict:
    try:
        value = json.loads(raw.decode("utf-8"), parse_constant=lambda _: (_ for _ in ()).throw(ValueError("Nonfinite JSON")))
    except (ValueError, UnicodeError) as exc:
        raise ReadinessError(f"Invalid JSON: {field}") from exc
    return _object(value, field)


def _relative(value: Any) -> str:
    _need(isinstance(value, str) and bool(value) and "\\" not in value and "\x00" not in value,
          "Reference must be a canonical project-relative path")
    path = PurePosixPath(value)
    _need(bool(path.parts) and value != "." and not path.is_absolute() and value == path.as_posix()
          and all(part not in {".", ".."} for part in path.parts),
          "Reference must be a canonical project-relative path; traversal is forbidden")
    return value


def _path(root: Path, relative: str) -> Path:
    relative = _relative(relative)
    current = root
    for part in PurePosixPath(relative).parts:
        current = current / part
        _need(not current.is_symlink(), f"Refuse symlink: {relative}")
    _need(current.resolve().is_relative_to(root), f"Path escapes project: {relative}")
    return current


def _report_path(root: Path, relative: str) -> Path:
    relative = _relative(relative)
    _need(PurePosixPath(relative).parts[0] in {"reports", "docs"},
          "Reviewed references must be under reports/ or docs/; run/data files are forbidden")
    return _path(root, relative)


def _digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _stable_statistics(value: dict) -> dict:
    return {key: item for key, item in value.items() if key != "generated_beijing"}


def _statistics_digest(value: dict) -> str:
    return analysis.digest(_stable_statistics(value))


def _selected(study: Path, *, complete: bool) -> dict[str, dict | None]:
    selected = {}
    for dataset, methods in analysis.ARMS.items():
        for method in methods:
            path = study / f"{dataset}_{method}" / "result.json"
            _need(not path.parent.is_symlink() and not path.is_symlink(), "Selected artifact cannot be symlinked")
            row = analysis.read_json(path) if path.is_file() else {}
            artifact = row.get("artifact")
            if complete:
                _need(row.get("status") == "complete" and isinstance(artifact, dict),
                      f"Missing final selected artifact: {dataset}/{method}")
            selected[f"{dataset}/{method}"] = artifact if isinstance(artifact, dict) else None
    return selected


def _empty(artifact: dict) -> bool:
    if artifact == {"kind": "empty"}:
        return True
    if artifact.get("kind") == "ace":
        playbook = artifact.get("playbook")
        return isinstance(playbook, dict) and playbook.get("bullets") == []
    if artifact.get("kind") == "mce":
        skill = artifact.get("skill")
        return artifact.get("files") == {} and (skill is None or (isinstance(skill, str) and not skill.strip()))
    return False


def _final_statistics(value: dict, registry_digest: str, study_name: str) -> None:
    _need(value.get("schema") == "local-formal-score-analysis-v1"
          and value.get("status") == "complete_verified"
          and value.get("study") == study_name and value.get("registry_digest") == registry_digest
          and value.get("identity_verification") == {"valid": True, "registry_digest": registry_digest, "completed": True}
          and value.get("selection_complete") == 10 and value.get("selection_total") == 10
          and value.get("final_evaluations_verified") == 14 and value.get("final_evaluation_total") == 14
          and value.get("final_scores_read") is True and value.get("all_frozen_present") is True,
          "Reviewed statistics must be a verified final 10/14 analysis")


def _graphic(name: str, raw: bytes) -> None:
    suffix = PurePosixPath(name).suffix.lower()
    valid = False
    if suffix == ".png":
        valid = (len(raw) > 32 and raw.startswith(b"\x89PNG\r\n\x1a\n") and raw[12:16] == b"IHDR"
                 and all(struct.unpack(">II", raw[16:24])) and b"IEND" in raw[-20:])
    elif suffix == ".pdf":
        valid = raw.startswith(b"%PDF-") and b"%%EOF" in raw[-1024:] and b"/Type /Page" in raw
    elif suffix == ".svg":
        try:
            node = ET.fromstring(raw)
            valid = node.tag.rsplit("}", 1)[-1] == "svg" and any(
                item.tag.rsplit("}", 1)[-1] in {"path", "rect", "circle", "line", "polyline", "polygon", "text", "image"}
                for item in node.iter())
        except ET.ParseError:
            pass
    _need(valid, f"Not a recognizable graphic asset: {name}")


def validate_delivery_readiness(study: Path, review_path: Path, *, root: Path = ROOT,
                                execution_report: dict | None = None) -> dict:
    """Validate execution, reviewer declarations, current identities and all bytes.

    Semantic completeness is the named reviewer's evidence-backed declaration.
    Structural validation cannot establish the truth or exhaustiveness of that
    judgment. It never requires positive benchmark gain or zero knowledge errors.
    """
    root = Path(root).resolve()
    study = Path(study).absolute()
    _need(study.is_relative_to(root), "Study must be inside this project")
    study = _path(root, study.relative_to(root).as_posix())
    reg = analysis.registry(study)
    registry_digest = analysis.digest(reg)
    # An optional precomputed report never bypasses the real marker and verifier.
    if execution_report is None:
        # build_analysis itself requires the real marker and independent verifier.
        fresh = analysis.build_analysis(study, final=True)
    else:
        analysis.require_completed(study, reg)
        fresh = execution_report
    _final_statistics(_object(fresh, "execution_report"), registry_digest, study.name)

    candidate = Path(review_path)
    if not candidate.is_absolute():
        candidate = root / candidate
    _need(candidate.is_relative_to(root), "Review must be inside this project")
    review_relative = candidate.relative_to(root).as_posix()
    source = _report_path(root, review_relative)
    _need(source.is_file(), "Final delivery review is missing")
    review_raw = source.read_bytes()
    review = _json(review_raw, "review")
    _need(review.get("schema") == SCHEMA and review.get("status") == "final_complete",
          "Final delivery review must have status final_complete; draft is not ready")
    _need(review.get("study") == study.name and review.get("registry_digest") == registry_digest,
          "Delivery review study/registry mismatch")
    selected = _selected(study, complete=True)
    digests = {arm: analysis.digest(artifact) for arm, artifact in selected.items()}
    _need(review.get("selected_artifact_digests") == digests, "Selected artifact digest coverage/mismatch")
    files = {review_relative: _digest(review_raw)}
    external_evidence = {}

    def reference(ref: Any, field: str, *, archive: bool = True) -> tuple[dict, bytes]:
        ref = _object(ref, field)
        path = _report_path(root, ref.get("path"))
        sha = ref.get("sha256")
        _need(isinstance(sha, str) and SHA_RE.fullmatch(sha) is not None, f"Invalid SHA256: {field}")
        _need(path.is_file(), f"Missing reviewed file: {field}")
        raw = path.read_bytes()
        _need(bool(raw) and _digest(raw) == sha, f"Reviewed file SHA256 mismatch/empty: {field}")
        relative = ref["path"]
        _need(relative not in files or files[relative] == sha, "Conflicting reference SHA256")
        if archive:
            files[relative] = sha
        else:
            external_evidence[relative] = sha
        return {"path": relative, "sha256": sha}, raw

    execution_audit_ref = None
    if reg.get("context_extension"):
        execution_audit_ref, execution_raw = reference(review.get("execution_audit"), "execution_audit")
        saved_execution = _json(execution_raw, "execution_audit")
        # The inherited 32K evidence and new 40K evidence must both pass the
        # actual final execution auditor. A declared JSON or marker cannot
        # stand in for fresh source/ledger/cache verification.
        import audit_local_execution
        fresh_execution = audit_local_execution.audit(study, final=True, root=root)
        for row in (saved_execution, fresh_execution):
            _need(row.get("schema") == "local-formal-execution-audit-v1"
                  and row.get("study") == study.name and row.get("registry_digest") == registry_digest
                  and row.get("mode") == "final" and row.get("status") == "final_verified"
                  and row.get("passed") is True and row.get("observed_consistent") is True
                  and row.get("failures") == [] and row.get("pending") == [],
                  "Context-extension delivery requires a passed final execution audit")
        transient = {"generated_utc", "ledger_snapshot_utc"}
        _need({k: v for k, v in saved_execution.items() if k not in transient}
              == {k: v for k, v in fresh_execution.items() if k not in transient},
              "Reviewed execution audit differs from current inherited/new source evidence")

    audit = _object(review.get("semantic_source_audit"), "semantic_source_audit")
    _need(audit.get("status") == "final_complete" and audit.get("scope") == "final_selected_artifacts_all_10",
          "Final semantic/source audit is incomplete")
    for key in ("reviewer", "reviewed_at", "reviewer_declaration"):
        _text(audit.get(key), "audit." + key)
    _need(audit.get("train_only_sources") is True and audit.get("no_dev_test_text_used") is True,
          "Audit must declare train-only source review without dev/test text")
    audit_ref, audit_raw = reference(audit.get("report"), "audit.report")
    _need(PurePosixPath(audit_ref["path"]).suffix.lower() == ".md", "Audit report must be Markdown")
    audit_text = audit_raw.decode("utf-8")
    _need(re.search(r"[\u4e00-\u9fff]", audit_text) is not None, "Audit report must contain Chinese analysis")
    evidence_files = audit.get("evidence_files", [])
    _need(isinstance(evidence_files, list), "Audit evidence_files must be a list")
    for index, ref in enumerate(evidence_files):
        reference(ref, f"audit.evidence_files[{index}]", archive=False)
    coverage = _object(audit.get("coverage"), "audit.coverage")
    _need(set(coverage) == set(digests), "Audit must cover all 10 selected arms exactly")
    for arm, artifact in selected.items():
        item = _object(coverage[arm], f"audit.coverage.{arm}")
        _need(item.get("artifact_digest") == digests[arm], f"Audit artifact digest mismatch: {arm}")
        _need(item.get("source_scope") == "train_only", f"Audit source scope is not train-only: {arm}")
        for key in ("claim_unit", "findings", "evidence_locator"):
            _text(item.get(key), f"{arm}.{key}")
        _need(item["evidence_locator"] in audit_text, f"Audit evidence locator absent from report: {arm}")
        counts = [item.get(key) for key in ("claim_count", "semantic_reviewed_count", "source_reviewed_count",
                                           "incorrect_claim_count", "unsupported_claim_count")]
        _need(all(type(value) is int and value >= 0 for value in counts), f"Invalid audit counts: {arm}")
        total, semantic, sources, incorrect, unsupported = counts
        _need(semantic == sources == total and incorrect <= total and unsupported <= total,
              f"Incomplete semantic/source claim coverage: {arm}")
        expected = "not_applicable_empty_artifact" if _empty(artifact) else "complete"
        _need(item.get("semantic_status") == item.get("source_status") == expected,
              f"Audit status does not match selected artifact: {arm}")
        if expected == "not_applicable_empty_artifact":
            _need(total == 0, f"Empty artifact must have zero claims: {arm}")
            _text(item.get("reason"), f"{arm}.empty reason")
        else:
            _need(total > 0, f"Nonempty artifact needs reviewed claim units: {arm}")

    final = _object(review.get("final_analysis"), "final_analysis")
    _need(final.get("status") == "final_complete" and final.get("language") == "zh-CN",
          "Final Chinese analysis is incomplete")
    stats_ref, stats_raw = reference(final.get("statistics"), "final_analysis.statistics")
    _need(PurePosixPath(stats_ref["path"]).suffix.lower() == ".json", "Statistics must be JSON")
    stats = _json(stats_raw, "reviewed statistics")
    _final_statistics(stats, registry_digest, study.name)
    _need(_stable_statistics(stats) == _stable_statistics(fresh),
          "Reviewed statistics differ from current verified execution evidence")
    stats_digest = _statistics_digest(stats)
    narrative_ref, narrative_raw = reference(final.get("report"), "final_analysis.report")
    _need(PurePosixPath(narrative_ref["path"]).suffix.lower() == ".md", "Final analysis report must be Markdown")
    narrative = narrative_raw.decode("utf-8")
    _need(re.search(r"[\u4e00-\u9fff]", narrative) is not None, "Final analysis must contain Chinese narrative")
    sections = _object(final.get("sections"), "final_analysis.sections")
    _need(set(sections) == set(REQUIRED_SECTIONS), "Final analysis required topics are incomplete")
    headings = [_text(sections[key], key) for key in REQUIRED_SECTIONS]
    _need(len(set(headings)) == len(headings) and all(heading in narrative for heading in headings),
          "Final analysis topic headings must be distinct and present in the reviewed report")

    figure_ref, manifest_raw = reference(final.get("figure_manifest"), "final_analysis.figure_manifest")
    manifest = _json(manifest_raw, "figure manifest")
    _need(manifest.get("schema") == "local-formal-figures-v1"
          and manifest.get("status") == "complete_verified" and manifest.get("final_score_figures") is True
          and manifest.get("study") == study.name and manifest.get("registry_digest") == registry_digest
          and manifest.get("source_statistics_sha256") == stats_digest,
          "Figure manifest is not bound to the final reviewed statistics")
    figure_list = manifest.get("figures")
    _need(isinstance(figure_list, list) and len(figure_list) >= len(REQUIRED_FIGURES), "Final figures are incomplete")
    members = _object(manifest.get("members_sha256"), "figure members_sha256")
    expected_members, names = {"chart_data.json"}, set()
    for item in figure_list:
        item = _object(item, "figure")
        name = _text(item.get("name"), "figure.name")
        _need(name not in names, "Duplicate figure name")
        names.add(name)
        _need(item.get("source_statistics_sha256") == stats_digest, "Figure source statistics mismatch")
        _text(item.get("caption"), "figure.caption")
        formats = _object(item.get("files"), "figure.files")
        _need(bool(formats) and set(formats) <= {"svg", "png", "pdf"}, "Figure must include real supported graphics")
        for fmt, ref in formats.items():
            ref = _object(ref, "figure.file")
            name = _relative(ref.get("path"))
            _need(name == PurePosixPath(name).name and PurePosixPath(name).suffix == "." + fmt,
                  "Figure filenames must be local canonical graphic basenames")
            _need(name not in expected_members and ref.get("sha256") == members.get(name), "Figure member SHA/filename mismatch")
            expected_members.add(name)
    _need(REQUIRED_FIGURES <= names, "Required final figure topics are missing")
    _need(set(members) == expected_members, "Figure manifest member coverage mismatch")
    figure_dir = PurePosixPath(figure_ref["path"]).parent
    for name, sha in members.items():
        name = _relative(name)
        _need(name == PurePosixPath(name).name, "Figure member traversal is forbidden")
        ref, raw = reference({"path": str(figure_dir / name), "sha256": sha}, "figure " + name)
        if name == "chart_data.json":
            _need(_json(raw, "chart data") == analysis.chart_data(stats),
                  "Chart data does not match the reviewed statistics")
        else:
            _graphic(name, raw)
    return {"schema": "local-formal-delivery-readiness-v1", "status": "delivery_ready",
            **({"execution_audit": execution_audit_ref} if execution_audit_ref else {}),
            "study": study.name, "registry_digest": registry_digest,
            "selected_artifact_digests": digests, "review": {"path": review_relative, "sha256": _digest(review_raw)},
            "semantic_source_audit": audit_ref, "statistics": stats_ref, "narrative": narrative_ref,
            "figure_manifest": figure_ref, "source_statistics_sha256": stats_digest,
            "reviewed_statistics": stats, "files": [{"path": path, "sha256": sha} for path, sha in sorted(files.items())],
            "external_evidence_references": [{"path": path, "sha256": sha} for path, sha in sorted(external_evidence.items())],
            "validation_limit": "Semantic/source completeness is a reviewer declaration with evidence; validation does not establish knowledge correctness."}


def delivery_members(readiness: dict, *, root: Path = ROOT) -> dict[str, bytes]:
    """Rehash and archive the exact reviewed files, refusing post-review changes."""
    _need(readiness.get("schema") == "local-formal-delivery-readiness-v1"
          and readiness.get("status") == "delivery_ready", "Validated readiness metadata is required")
    root = Path(root).resolve()
    members = {}
    # Supplementary source attachments may contain historical benchmark material.
    # Keep only their verified identity; they are not current delivery payloads.
    for ref in readiness.get("external_evidence_references", []):
        path = _report_path(root, ref["path"])
        _need(path.is_file() and _digest(path.read_bytes()) == ref["sha256"],
              "Referenced evidence changed before packaging")
    for ref in readiness["files"]:
        path = _report_path(root, ref["path"])
        _need(path.is_file(), "Reviewed file disappeared before packaging")
        raw = path.read_bytes()
        _need(_digest(raw) == ref["sha256"], "Reviewed file changed before packaging")
        members["review/" + ref["path"]] = raw
    return members


def make_draft_template(study: Path, *, root: Path = ROOT) -> dict:
    """Create a visibly nonpassing template, without final data or fake reviews."""
    root = Path(root).resolve()
    study = Path(study).absolute()
    _need(study.is_relative_to(root), "Study must be inside this project")
    study = _path(root, study.relative_to(root).as_posix())
    reg = analysis.registry(study)
    selected = _selected(study, complete=False)
    digests = {arm: analysis.digest(value) if value is not None else None for arm, value in selected.items()}
    blank_ref = lambda: {"path": "", "sha256": ""}
    return {"schema": SCHEMA, "status": "draft", "study": study.name, "registry_digest": analysis.digest(reg),
            **({"execution_audit": blank_ref()} if reg.get("context_extension") else {}),
            "selected_artifact_digests": digests,
            "warning": "模板不代表审阅已完成；仅在10/14完成独立核验后审阅全部最终选中产物并填写证据。错误知识必须披露，无需修改历史产物。",
            "semantic_source_audit": {"status": "draft", "scope": "final_selected_artifacts_all_10", "reviewer": "", "reviewed_at": "",
                "reviewer_declaration": "", "train_only_sources": False, "no_dev_test_text_used": False,
                "report": blank_ref(), "evidence_files": [],
                "coverage": {arm: {"artifact_digest": sha, "semantic_status": "pending", "source_status": "pending",
                    "source_scope": "train_only", "claim_unit": "", "claim_count": None, "semantic_reviewed_count": None,
                    "source_reviewed_count": None, "incorrect_claim_count": None, "unsupported_claim_count": None,
                    "findings": "", "evidence_locator": "", "reason": ""} for arm, sha in digests.items()}},
            "final_analysis": {"status": "draft", "language": "zh-CN", "statistics": blank_ref(), "report": blank_ref(),
                "figure_manifest": blank_ref(), "sections": {key: "" for key in REQUIRED_SECTIONS}}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    draft = sub.add_parser("draft")
    draft.add_argument("--study", type=Path, required=True)
    draft.add_argument("--output", type=Path, required=True)
    validate = sub.add_parser("validate")
    validate.add_argument("--study", type=Path, required=True)
    validate.add_argument("--review", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "draft":
        template = make_draft_template(args.study)
        output = args.output if args.output.is_absolute() else ROOT / args.output
        _need(output.is_relative_to(ROOT), "Output must be inside the project")
        output = _report_path(ROOT, output.relative_to(ROOT).as_posix())
        _need(not output.exists(), "Refuse to overwrite an existing review")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(template, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps({"status": "draft", "path": str(output)}, ensure_ascii=False))
    else:
        result = validate_delivery_readiness(args.study, args.review)
        print(json.dumps({key: value for key, value in result.items() if key != "reviewed_statistics"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
