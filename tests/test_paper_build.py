"""Verify PDF provenance fingerprints for generated tables and figure updates."""
import importlib.util
from pathlib import Path


SPEC = importlib.util.spec_from_file_location("paper_build", Path(__file__).resolve().parents[1] / "paper" / "build.py")
build = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(build)


def test_recursive_inputs_and_generated_figures_are_hashed_relative_to_paper(tmp_path):
    paper = tmp_path / "paper"
    (paper / "sections").mkdir(parents=True)
    figures = tmp_path / "reports" / "figures"
    figures.mkdir(parents=True)
    (paper / "main.tex").write_text(r"\graphicspath{{../reports/figures/}}" + "\n" + r"\input{results.generated}" + "\n% \\input{ignored}\n")
    (paper / "results.generated.tex").write_text("\\input sections/details.tex\n")
    (paper / "sections" / "details.tex").write_text(r"\includegraphics[width=\linewidth]{formal_scores}")
    (paper / "references.bib").write_text("a verified reference")
    (figures / "formal_scores.pdf").write_bytes(b"synthetic figure bytes, not a PDF result")
    (figures / "formal_scores.png").write_bytes(b"synthetic preview bytes")
    hashes = build.dependency_hashes(paper)
    assert set(hashes["inputs_sha256"]) == {"results.generated.tex", "sections/details.tex"}
    assert set(hashes["graphics_sha256"]) == {"../reports/figures/formal_scores.pdf"}
    assert set(hashes["generated_figures_sha256"]) == {"../reports/figures/formal_scores.pdf", "../reports/figures/formal_scores.png"}
    assert hashes["inputs_sha256"]["results.generated.tex"] == build.sha256(paper / "results.generated.tex")
    (paper / "results.generated.tex").write_text("\\input sections/details.tex\nnew measured result\n")
    assert build.dependency_hashes(paper)["inputs_sha256"] != hashes["inputs_sha256"]
    (figures / "formal_scores.pdf").write_bytes(b"a changed synthetic figure")
    assert build.dependency_hashes(paper)["graphics_sha256"] != hashes["graphics_sha256"]
