"""Synthetic declarations and graphics only; no benchmark/model requests."""
import hashlib
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_local_results as analysis
import local_delivery_readiness as readiness
from test_local_delivery import complete_fixture, write


def ref(root, path):
    return {"path": path.relative_to(root).as_posix(), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def complete_review(root, monkeypatch, *, study_fixture=None, repeats=20):
    study, reg, calls = study_fixture if study_fixture is not None else complete_fixture(root, monkeypatch)
    for method, artifact in (
        ("ace", {"kind": "ace", "playbook": {"bullets": [{"id": "b1", "content": "synthetic incorrect claim"}], "next_id": 2}}),
        ("mce", {"kind": "mce", "files": {}, "skill": "# synthetic retrieval skill with a reviewed claim"}),
    ):
        path = study / f"finer_{method}/result.json"
        value = json.loads(path.read_text())
        value["artifact"] = artifact
        write(path, value)
    # Actual MCE no-candidate result: both the context and optional skill are absent.
    path = study / "appworld_mce/result.json"
    value = json.loads(path.read_text())
    value["artifact"] = {"kind": "mce", "files": {}, "skill": None}
    write(path, value)
    stats = analysis.build_analysis(study, final=True, repeats=repeats)
    folder = root / "reports/final_synthetic_review"
    stats_path = folder / "analysis.json"
    write(stats_path, stats)
    audit_path = folder / "semantic_audit.md"
    audit_path.write_text("# 最终语义与来源审计\n" + "\n".join("## " + arm for arm in readiness._selected(study, complete=True)))
    report_path = folder / "analysis.md"
    sections = {key: "## 中文分析 " + key for key in readiness.REQUIRED_SECTIONS}
    report_path.write_text("# 中文完整实验分析\n本报告解释为何排除 draft 材料。\n" + "\n".join(sections.values()))
    figure_dir = folder / "figures"
    figure_dir.mkdir()
    # A genuine tiny standalone SVG; values are synthetic and not research data.
    svg = b'<svg xmlns="http://www.w3.org/2000/svg" width="32" height="32"><path d="M0 0 L10 20 L30 10"/></svg>'
    stable_sha = readiness._statistics_digest(stats)
    figures, member_shas = [], {}
    for name in sorted(readiness.REQUIRED_FIGURES):
        path = figure_dir / (name + ".svg")
        path.write_bytes(svg)
        file_ref = {"path": path.name, "sha256": ref(root, path)["sha256"]}
        member_shas[path.name] = file_ref["sha256"]
        figures.append({"name": name, "caption": "合成图形测试", "source_statistics_sha256": stable_sha, "files": {"svg": file_ref}})
    data_path = figure_dir / "chart_data.json"
    write(data_path, analysis.chart_data(stats))
    member_shas[data_path.name] = ref(root, data_path)["sha256"]
    manifest_path = figure_dir / "manifest.json"
    manifest = {"schema": "local-formal-figures-v1", "study": study.name, "registry_digest": analysis.digest(reg),
                "status": "complete_verified", "final_score_figures": True, "source_statistics_sha256": stable_sha,
                "figures": figures, "members_sha256": member_shas}
    write(manifest_path, manifest)
    review = readiness.make_draft_template(study, root=root)
    review["status"] = "final_complete"
    audit = review["semantic_source_audit"]
    audit.update(status="final_complete", reviewer="Synthetic reviewer", reviewed_at="2026-11-25T12:00:00+08:00",
                 reviewer_declaration="已逐项检查全部最终产物及train来源；此声明不保证知识无错。",
                 train_only_sources=True, no_dev_test_text_used=True, report=ref(root, audit_path))
    selected = readiness._selected(study, complete=True)
    for arm, item in audit["coverage"].items():
        empty = readiness._empty(selected[arm])
        status = "not_applicable_empty_artifact" if empty else "complete"
        count = 0 if empty else 1
        item.update(semantic_status=status, source_status=status, claim_unit="逐条知识/代码行为",
                    claim_count=count, semantic_reviewed_count=count, source_reviewed_count=count,
                    incorrect_claim_count=count, unsupported_claim_count=count,
                    findings="已披露错误及来源不足，不把审计完成解释为知识全部正确。",
                    evidence_locator="## " + arm, reason="该选中产物为空，无可审阅知识。" if empty else "")
    review["final_analysis"].update(status="final_complete", statistics=ref(root, stats_path), report=ref(root, report_path),
                                   figure_manifest=ref(root, manifest_path), sections=sections)
    review_path = folder / "review.json"
    write(review_path, review)
    return study, reg, review_path, review, stats, manifest_path, calls


def validate(root, fixture):
    study, _, path, _, stats, _, _ = fixture
    return readiness.validate_delivery_readiness(study, path, root=root, execution_report=stats)


def test_valid_review_allows_disclosed_errors_and_archives_reviewed_bytes(tmp_path, monkeypatch):
    fixture = complete_review(tmp_path, monkeypatch)
    fixture[4]["generated_beijing"] = "new execution report time"
    result = validate(tmp_path, fixture)
    assert result["status"] == "delivery_ready"
    assert len(result["selected_artifact_digests"]) == 10
    assert result["reviewed_statistics"]["generated_beijing"] != "new execution report time"
    members = readiness.delivery_members(result, root=tmp_path)
    assert members["review/" + result["statistics"]["path"]] == (tmp_path / result["statistics"]["path"]).read_bytes()
    assert any(name.endswith("paired_differences.svg") for name in members)
    assert "reviewer declaration" in result["validation_limit"]


def test_incomplete_rejects_before_reading_review_or_verifier(tmp_path, monkeypatch):
    fixture = complete_review(tmp_path, monkeypatch)
    (fixture[0] / "STUDY_COMPLETED.json").unlink()
    fixture[2].write_text("do not parse this review")
    monkeypatch.setattr(analysis, "_verify_completed", lambda _: pytest.fail("Marker must be checked first"))
    with pytest.raises(analysis.AnalysisError, match="STUDY_COMPLETED"):
        validate(tmp_path, fixture)


def test_supplied_execution_report_never_bypasses_independent_verifier(tmp_path, monkeypatch):
    fixture = complete_review(tmp_path, monkeypatch)
    monkeypatch.setattr(analysis, "_verify_completed", lambda _: {"valid": False})
    with pytest.raises(analysis.AnalysisError, match="Independent"):
        validate(tmp_path, fixture)


@pytest.mark.parametrize("mutation,match", [
    (lambda v: v.update(status="draft"), "draft"),
    (lambda v: v.update(registry_digest="0" * 64), "registry mismatch"),
    (lambda v: v["selected_artifact_digests"].pop("appworld/mce"), "artifact digest coverage"),
    (lambda v: v["selected_artifact_digests"].update({"finer/ace": "0" * 64}), "artifact digest coverage"),
    (lambda v: v["semantic_source_audit"]["coverage"].pop("finer/mce"), "all 10"),
    (lambda v: v["semantic_source_audit"].update(status="draft"), "audit is incomplete"),
    (lambda v: v["semantic_source_audit"]["coverage"]["finer/ace"].update(source_reviewed_count=0), "claim coverage"),
    (lambda v: v["semantic_source_audit"]["coverage"]["finer/mce"].update(source_status="not_applicable_empty_artifact"), "status does not match"),
    (lambda v: v["final_analysis"].update(status="draft"), "Chinese analysis is incomplete"),
    (lambda v: v["final_analysis"]["sections"].pop("cost"), "required topics"),
])
def test_invalid_review_declarations(tmp_path, monkeypatch, mutation, match):
    fixture = complete_review(tmp_path, monkeypatch)
    mutation(fixture[3])
    write(fixture[2], fixture[3])
    with pytest.raises(readiness.ReadinessError, match=match):
        validate(tmp_path, fixture)


@pytest.mark.parametrize("bad_path", [".", "../escape.md", "/tmp/escape.md", "reports/../escape.md", "reports\\escape.md", "reports//escape.md", "runs/study/evaluation_test.json"])
def test_references_reject_traversal_and_run_data(tmp_path, monkeypatch, bad_path):
    fixture = complete_review(tmp_path, monkeypatch)
    fixture[3]["semantic_source_audit"]["report"]["path"] = bad_path
    write(fixture[2], fixture[3])
    with pytest.raises(readiness.ReadinessError, match="project-relative|traversal|run/data"):
        validate(tmp_path, fixture)


def test_wrong_reference_sha_and_later_tampering(tmp_path, monkeypatch):
    fixture = complete_review(tmp_path, monkeypatch)
    result = validate(tmp_path, fixture)
    target = tmp_path / result["narrative"]["path"]
    target.write_text(target.read_text() + "\n审阅后修改。")
    with pytest.raises(readiness.ReadinessError, match="changed before packaging"):
        readiness.delivery_members(result, root=tmp_path)
    with pytest.raises(readiness.ReadinessError, match="SHA256 mismatch"):
        validate(tmp_path, fixture)


def test_statistics_must_match_fresh_verified_evidence(tmp_path, monkeypatch):
    fixture = complete_review(tmp_path, monkeypatch)
    fixture[4]["ledger"]["unreviewed_change"] = 99
    with pytest.raises(readiness.ReadinessError, match="differ from current"):
        validate(tmp_path, fixture)


def test_figure_requires_statistics_binding_real_graphics_and_exact_data(tmp_path, monkeypatch):
    fixture = complete_review(tmp_path, monkeypatch)
    manifest = json.loads(fixture[5].read_text())
    manifest["source_statistics_sha256"] = "0" * 64
    write(fixture[5], manifest)
    fixture[3]["final_analysis"]["figure_manifest"] = ref(tmp_path, fixture[5])
    write(fixture[2], fixture[3])
    with pytest.raises(readiness.ReadinessError, match="not bound"):
        validate(tmp_path, fixture)


@pytest.mark.parametrize("target,raw,match", [
    ("final_scores.svg", b'{"fake": "graphic"}', "graphic asset"),
    ("chart_data.json", b'{"tampered": true}', "Chart data"),
])
def test_hash_consistent_forged_figure_or_chart_data_is_rejected(tmp_path, monkeypatch, target, raw, match):
    fixture = complete_review(tmp_path, monkeypatch)
    path = fixture[5].parent / target
    path.write_bytes(raw)
    sha = ref(tmp_path, path)["sha256"]
    manifest = json.loads(fixture[5].read_text())
    manifest["members_sha256"][target] = sha
    for figure in manifest["figures"]:
        for value in figure["files"].values():
            if value["path"] == target:
                value["sha256"] = sha
    write(fixture[5], manifest)
    fixture[3]["final_analysis"]["figure_manifest"] = ref(tmp_path, fixture[5])
    write(fixture[2], fixture[3])
    with pytest.raises(readiness.ReadinessError, match=match):
        validate(tmp_path, fixture)


def test_symlink_reference_rejected_even_inside_project(tmp_path, monkeypatch):
    fixture = complete_review(tmp_path, monkeypatch)
    ref_path = tmp_path / fixture[3]["final_analysis"]["report"]["path"]
    moved = ref_path.with_name("actual.md")
    ref_path.rename(moved)
    ref_path.symlink_to(moved)
    with pytest.raises(readiness.ReadinessError, match="symlink"):
        validate(tmp_path, fixture)


def test_draft_template_does_not_claim_or_verify_completion(tmp_path, monkeypatch):
    fixture = complete_review(tmp_path, monkeypatch)
    (fixture[0] / "STUDY_COMPLETED.json").unlink()
    monkeypatch.setattr(analysis, "_verify_completed", lambda _: pytest.fail("Draft must not verify or read final data"))
    value = readiness.make_draft_template(fixture[0], root=tmp_path)
    assert value["status"] == value["semantic_source_audit"]["status"] == value["final_analysis"]["status"] == "draft"
    assert all(item["claim_count"] is None and item["semantic_status"] == "pending"
               for item in value["semantic_source_audit"]["coverage"].values())


def test_real_mce_none_skill_is_empty_but_skill_or_files_require_audit(tmp_path, monkeypatch):
    fixture = complete_review(tmp_path, monkeypatch)
    result = validate(tmp_path, fixture)
    coverage = fixture[3]["semantic_source_audit"]["coverage"]
    assert coverage["appworld/mce"]["semantic_status"] == "not_applicable_empty_artifact"
    assert coverage["appworld/mce"]["claim_count"] == 0
    assert coverage["finer/mce"]["semantic_status"] == "complete"
    assert coverage["finer/mce"]["claim_count"] == 1
    assert readiness._empty({"kind": "mce", "files": {}, "skill": None})
    assert readiness._empty({"kind": "mce", "files": {}, "skill": ""})
    assert not readiness._empty({"kind": "mce", "files": {}, "skill": "retrieval code"})
    assert not readiness._empty({"kind": "mce", "files": {"a.md": " "}, "skill": None})
    assert result["status"] == "delivery_ready"


def test_supplementary_evidence_is_rehashed_but_not_an_archive_member(tmp_path, monkeypatch):
    fixture = complete_review(tmp_path, monkeypatch)
    old = tmp_path / "reports/old_source_attachment.json"
    write(old, {"historical_score": "not a current result"})
    source_ref = ref(tmp_path, old)
    fixture[3]["semantic_source_audit"]["evidence_files"] = [source_ref]
    write(fixture[2], fixture[3])
    result = validate(tmp_path, fixture)
    assert result["external_evidence_references"] == [source_ref]
    assert source_ref not in result["files"]
    assert "review/" + source_ref["path"] not in readiness.delivery_members(result, root=tmp_path)
    old.write_text("changed after review")
    with pytest.raises(readiness.ReadinessError, match="Referenced evidence changed"):
        readiness.delivery_members(result, root=tmp_path)
