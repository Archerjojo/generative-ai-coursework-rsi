"""Synthetic delivery evidence only; no real API, key file, or study claims."""
import importlib.util
import json
from pathlib import Path
import shutil
import sqlite3
import tempfile
import unittest
import zipfile


SPEC = importlib.util.spec_from_file_location("package_delivery", Path(__file__).resolve().parents[1] / "scripts/package_delivery.py")
delivery = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(delivery)


class DeliveryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.base = Path(self.temporary.name)
        self.root = self.base / "project"
        self.root.mkdir()
        self.credentials = self.base / "external-test-credentials"
        self.secrets = ("synthetic-second-private-secret", "synthetic-third-private-secret")
        self.credentials.write_text("unused heading\n" + "\n".join(self.secrets) + "\n")

    def tearDown(self):
        self.temporary.cleanup()

    def write(self, name, value):
        target = self.root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(value, bytes):
            target.write_bytes(value)
        elif isinstance(value, str):
            target.write_text(value)
        else:
            target.write_text(json.dumps(value))

    def complete_fixture(self):
        """Produce small synthetic metadata for every required evaluation."""
        self.write("src/rsi/runner.py", "# synthetic source fixture\n")
        prompt = "vendor/ace-appworld/experiments/prompts/react.txt"
        self.write(prompt, "Synthetic public prompt fixture\n")
        implementation = {name: delivery.sha256((self.root / name).read_bytes())
                          for name in ("src/rsi/runner.py", prompt)}
        protocols = {dataset: {"stage": "formal", "dataset": dataset, "method": "baseline"}
                     for dataset in delivery.ARMS}
        selected = {"finer": {"test": [str(index) for index in range(100)]},
                    "appworld": {split: [f"scenario_{index}" for index in (1, 2, 3)]
                                 for split in delivery.SPLITS["appworld"]}}
        registry = {"arms": {name: list(arms) for name, arms in delivery.ARMS.items()},
                    "revision": 1,
                    "registered_before_any_final_test": True,
                    "implementation_hashes": implementation,
                    "protocol_digests": {name: delivery.digest(protocol) for name, protocol in protocols.items()},
                    "selected_ids": selected}
        self.write("runs/FORMAL_REGISTRY.json", registry)
        self.write("runs/registries/formal_registry_v1.json", registry)
        snapshot = "runs/implementation_snapshots/synthetic_v1/"
        self.write(snapshot + "runs/FORMAL_REGISTRY.json", registry)
        for name in implementation:
            self.write(snapshot + name, (self.root / name).read_bytes())
        expected, rows, learning_rows = [], [], []
        for dataset, methods in delivery.ARMS.items():
            for method in methods:
                base = f"runs/formal_{dataset}_{method}/"
                identity = {"protocol": {**protocols[dataset], "method": method}, "implementation_hashes": implementation}
                if dataset == "appworld":
                    identity["test_ids"] = selected[dataset]
                mechanism = "NONE" if method == "baseline" else "ACE" if method.startswith("ace") else "MCE"
                artifact = ({"kind": "empty"} if mechanism == "NONE" else
                            {"kind": "ace", "playbook": {"bullets": [], "next_id": 1}} if mechanism == "ACE" else
                            {"kind": "mce", "skill": "Synthetic skill", "files": {"context.md": "Synthetic context"}})
                result = {"status": "complete", "score": 1.0, "artifact": artifact}
                learning = {"dataset": dataset, "method": method, "workspace": base.rstrip("/"),
                            "mechanism": mechanism, "run_status": "COMPLETE", "selection_accepted": True,
                            "validation_score": result["score"]}
                if mechanism == "ACE":
                    result["best_epoch"] = 0
                    learning.update(selected_epoch=0, selected_playbook={"serialized": delivery._artifact_metadata(artifact["playbook"])})
                elif mechanism == "MCE":
                    result["best_iteration"] = 0
                    learning.update(selected_iteration=0, selected_skill=delivery._artifact_metadata(artifact["skill"]),
                                    selected_context={"serialized": delivery._artifact_metadata(artifact["files"])})
                learning_rows.append(learning)
                frozen = {"identity_digest": delivery.digest(identity), "artifact_digest": delivery.digest(result["artifact"]),
                          "result_digest": delivery.digest(result), "test_used_for_selection": False}
                self.write(base + "experiment.json", identity)
                self.write(base + "result.json", result)
                self.write(base + "frozen.json", frozen)
                for split in delivery.SPLITS[dataset]:
                    expected.append((dataset, method, split))
                    ids = selected[dataset][split]
                    evaluation = {"split": split, "count": len(ids), "score": 1,
                                  "per_example_scores": [{"id": key, "score": 1} for key in ids],
                                  "identity_digest": delivery.digest(identity), "artifact_digest": delivery.digest(result["artifact"])}
                    name = base + f"evaluation_{split}.json"
                    self.write(name, evaluation)
                    rows.append({"dataset": dataset, "method": method, "split": split,
                                 "status": "complete", "actual_monetary_cost": None,
                                 "evaluation_sha256": delivery.sha256((self.root / name).read_bytes())})
        self.write("runs/STUDY_COMPLETED.json", {"complete": True, "registry_digest": delivery.digest(registry), "evaluations": expected})
        self.write("reports/summary.json", {"formal_results": rows, "study_registry_digest": delivery.digest(registry),
                                            "monetary_cost": None, "pricing_status": "unknown",
                                            "provider_ledger_all_recorded_requests": {"status": "complete", "requests": 1,
                                                                                    "by_status": {"complete": 1}}})
        self.write("reports/learning_audit.json", {"metadata_only": True, "arms": learning_rows})
        with sqlite3.connect(self.root / "runs/relay_usage.sqlite3") as ledger:
            ledger.execute("CREATE TABLE requests (status TEXT)")
            ledger.execute("INSERT INTO requests VALUES ('complete')")
        self.write("paper/main.tex", "\\documentclass{article}\n\\author{Student Name: \\pending{}}\n"
                   "\\newcommand{\\pending}{PENDING}\n\\input{results.generated}\n"
                   "\\textbf{Personal contribution statement: \\pending{}.}\n")
        self.write("paper/results.generated.tex", "Synthetic validation fixture, not a benchmark observation.\n")
        self.write("paper/references.bib", "@misc{synthetic,title={Synthetic fixture}}\n")
        self.write("paper/main.pdf", b"%PDF-synthetic-unit-test-fixture\n")
        self.refresh_build()

    def refresh_build(self):
        self.write("paper/build.json", {
            "source_sha256": delivery.sha256((self.root / "paper/main.tex").read_bytes()),
            "bibliography_sha256": delivery.sha256((self.root / "paper/references.bib").read_bytes()),
            "pdf_sha256": delivery.sha256((self.root / "paper/main.pdf").read_bytes()),
            "inputs_sha256": {"results.generated.tex": delivery.sha256((self.root / "paper/results.generated.tex").read_bytes())},
            "main_text_pages_including_title_and_abstract": 8,
            "page_requirement_passes": True, "layout_warnings": []})

    def test_draft_is_anonymous_audited_and_excludes_dependencies_and_keys(self):
        self.write("README.md", "Draft fixture")
        self.write("src/rsi/example.py", "# source fixture")
        self.write("runs/formal_finer_mce_retry1/learning/record.json", {"status": "interrupted"})
        self.write("runs/provider_diagnostics.jsonl", '{"status":"synthetic"}\n')
        self.write("runs/limit_transition_20261123.json", {"actual_cost": None})
        self.write("data/finer/train.jsonl", '{"question":"public fixture","target":"a"}\n')
        for excluded in ("vendor/dependency.py", ".venv/env.py", ".appworld/data.bin", "paper/.cache/cache.txt",
                         "paper/.tools/tectonic", "src/rsi/__pycache__/example.pyc", "configs/.env", "configs/private.key"):
            self.write(excluded, "must remain out")
        result = delivery.package(self.root, self.base / "output", self.credentials)
        self.assertFalse(result["ready"])
        self.assertIsNone(result["actual_monetary_cost"])
        self.assertEqual(Path(result["archive"]).name, "DRAFT_生成式人工智能_项目与实验.zip")
        manifest = delivery.verify_archive(Path(result["archive"]))
        self.assertIn("src/rsi/example.py", manifest["files"])
        self.assertIn("runs/formal_finer_mce_retry1/learning/record.json", manifest["files"])
        self.assertIn("runs/provider_diagnostics.jsonl", manifest["files"])
        self.assertIn("runs/limit_transition_20261123.json", manifest["files"])
        self.assertIn("data/finer/train.jsonl", manifest["files"])
        with zipfile.ZipFile(result["archive"]) as archive:
            self.assertFalse(any(b"must remain out" in archive.read(name) for name in manifest["files"]))

    def test_complete_evidence_requires_actual_identity_for_final_archive_name(self):
        self.complete_fixture()
        payloads, _ = delivery.collect_payloads(self.root, include_paper=True)
        self.assertFalse(delivery.assess_readiness(payloads, None, None, mode="coursework")["ready"])
        result = delivery.package(self.root, self.base / "output", self.credentials,
                                  leader_name="Synthetic Student", student_id="TEST123", require_ready=True, mode="coursework")
        self.assertTrue(result["ready"])
        self.assertEqual(Path(result["archive"]).name, "Synthetic Student_TEST123_生成式人工智能大作业.zip")
        self.assertEqual(result["checks"]["study"]["evaluations"], 14)
        self.assertTrue(result["zip_integrity_verified"])

    def test_default_project_package_requires_no_paper_or_identity(self):
        self.complete_fixture()
        self.write("tests/test_paper_build.py", "# manuscript-only test excluded with manuscript")
        # A stale scientific paper is outside the user's project-only scope.
        self.write("paper/main.tex", "PENDING manuscript that is not a project deliverable")
        result = delivery.package(self.root, self.base / "output", self.credentials, require_ready=True)
        self.assertTrue(result["ready"])
        self.assertEqual(result["mode"], "project")
        self.assertFalse(result["identity_supplied"])
        self.assertEqual(Path(result["archive"]).name, "生成式人工智能_项目与实验.zip")
        self.assertNotIn("paper", result["checks"])
        with zipfile.ZipFile(result["archive"]) as archive:
            self.assertFalse(any(name.startswith("paper/") for name in archive.namelist()))
            self.assertNotIn("tests/test_paper_build.py", archive.namelist())
        shutil.rmtree(self.root / "paper")
        payloads, _ = delivery.collect_payloads(self.root)
        self.assertTrue(delivery.assess_readiness(payloads)["ready"])
        self.assertFalse(any("figures/" in name or name.endswith(".tex") for name in payloads))

    def test_missing_evaluation_prevents_final_package(self):
        self.complete_fixture()
        (self.root / "runs/formal_finer_ace/evaluation_test.json").unlink()
        with self.assertRaisesRegex(delivery.DeliveryError, "Final delivery is not ready"):
            delivery.package(self.root, self.base / "output", self.credentials,
                             leader_name="Synthetic", student_id="TEST", require_ready=True)
        self.assertFalse((self.base / "output").exists())

    def test_scientific_pending_and_stale_generated_input_prevent_readiness(self):
        self.complete_fixture()
        self.write("paper/results.generated.tex", "PENDING final result\n")
        self.refresh_build()
        payloads, _ = delivery.collect_payloads(self.root, include_paper=True)
        readiness = delivery.assess_readiness(payloads, "Synthetic", "TEST", mode="coursework")
        self.assertFalse(readiness["ready"])
        self.assertTrue(any("PENDING" in reason for reason in readiness["reasons"]))
        self.write("paper/results.generated.tex", "Changed source without rebuilding\n")
        payloads, _ = delivery.collect_payloads(self.root, include_paper=True)
        self.assertTrue(any("not verified" in reason for reason in delivery.assess_readiness(payloads, "Synthetic", "TEST", mode="coursework")["reasons"]))

    def test_recursive_inputs_and_report_figures_must_match_build_hashes(self):
        self.complete_fixture()
        main = self.root / "paper/main.tex"
        main.write_text(main.read_text() + "\\graphicspath{{../reports/figures/}}\n")
        self.write("paper/results.generated.tex", "\\input sections/details.tex\n")
        self.write("paper/sections/details.tex", "\\includegraphics{formal_scores}\n")
        self.write("reports/figures/formal_scores.pdf", b"synthetic figure fixture")
        self.refresh_build()
        build = json.loads((self.root / "paper/build.json").read_text())
        build["inputs_sha256"]["sections/details.tex"] = delivery.sha256((self.root / "paper/sections/details.tex").read_bytes())
        build["graphics_sha256"] = {"../reports/figures/formal_scores.pdf": delivery.sha256((self.root / "reports/figures/formal_scores.pdf").read_bytes())}
        self.write("paper/build.json", build)
        payloads, _ = delivery.collect_payloads(self.root, include_paper=True)
        self.assertTrue(delivery.assess_readiness(payloads, "Synthetic", "TEST", mode="coursework")["ready"])
        self.write("reports/figures/formal_scores.pdf", b"changed figure without rebuilding")
        payloads, _ = delivery.collect_payloads(self.root, include_paper=True)
        self.assertFalse(delivery.assess_readiness(payloads, "Synthetic", "TEST", mode="coursework")["ready"])

    def test_external_key_literal_aborts_without_exposing_its_value(self):
        self.write("docs/leak.md", "unintended " + self.secrets[1])
        with self.assertRaises(delivery.DeliveryError) as caught:
            delivery.package(self.root, self.base / "output", self.credentials)
        self.assertIn("docs/leak.md", str(caught.exception))
        self.assertNotIn(self.secrets[1], str(caught.exception))
        self.assertFalse((self.base / "output").exists())

    def test_suspect_literal_is_rejected_even_if_it_is_not_current_credential(self):
        suspect = "sk-" + "a" * 40
        self.write("docs/old-literal.txt", "unintended " + suspect)
        with self.assertRaises(delivery.DeliveryError) as caught:
            delivery.package(self.root, self.base / "output", self.credentials)
        self.assertIn("docs/old-literal.txt", str(caught.exception))
        self.assertNotIn(suspect, str(caught.exception))

    def test_sqlite_backup_includes_committed_wal_and_is_packaged_read_only(self):
        database = self.root / "runs/usage.sqlite3"
        database.parent.mkdir(parents=True)
        with sqlite3.connect(database) as writer:
            writer.execute("PRAGMA journal_mode=WAL")
            writer.execute("CREATE TABLE evidence (value TEXT)")
            writer.execute("INSERT INTO evidence VALUES ('committed WAL evidence')")
            writer.commit()
            self.assertTrue(Path(str(database) + "-wal").exists())
            result = delivery.package(self.root, self.base / "output", self.credentials)
        with zipfile.ZipFile(result["archive"]) as archive:
            self.assertIn("runs/usage.sqlite3", result["sqlite_snapshots"])
            self.assertNotIn("runs/usage.sqlite3-wal", archive.namelist())
            info = archive.getinfo("runs/usage.sqlite3")
            self.assertEqual((info.external_attr >> 16) & 0o777, 0o444)
            extracted = self.base / "snapshot.sqlite3"
            extracted.write_bytes(archive.read("runs/usage.sqlite3"))
        with sqlite3.connect(extracted) as snapshot:
            self.assertEqual(snapshot.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            self.assertEqual(snapshot.execute("SELECT value FROM evidence").fetchone()[0], "committed WAL evidence")

    def test_selected_symlink_does_not_read_external_target(self):
        target = self.root / "docs/symlink.md"
        target.parent.mkdir()
        target.symlink_to(self.credentials)
        with self.assertRaisesRegex(delivery.DeliveryError, "Selected symlink"):
            delivery.package(self.root, self.base / "output", self.credentials)

    def test_historical_prompt_whitelist_preserves_only_registered_prompt_names(self):
        prompt = "runs/implementation_snapshots/v1/vendor/ace-appworld/experiments/prompts/react.txt"
        self.write(prompt, "public historical prompt")
        for excluded in ("vendor/ace-appworld/experiments/prompts/react.txt",
                         "runs/implementation_snapshots/v1/vendor/ace-appworld/client.py",
                         "runs/implementation_snapshots/v1/vendor/ace-appworld/experiments/prompts/private.txt"):
            self.write(excluded, "excluded dependency")
        payloads, _ = delivery.collect_payloads(self.root)
        self.assertIn(prompt, payloads)
        self.assertEqual(len(payloads), 1)
        historical = self.root / prompt
        historical.unlink()
        historical.symlink_to(self.credentials)
        with self.assertRaisesRegex(delivery.DeliveryError, "Selected symlink"):
            delivery.collect_payloads(self.root)

    def test_snapshot_prompt_or_registry_ancestry_gaps_prevent_readiness(self):
        self.complete_fixture()
        payloads, _ = delivery.collect_payloads(self.root)
        prompt = "runs/implementation_snapshots/synthetic_v1/vendor/ace-appworld/experiments/prompts/react.txt"
        original = payloads.pop(prompt)
        self.assertTrue(any("implementation snapshot" in reason for reason in delivery.assess_readiness(payloads)["reasons"]))
        payloads[prompt] = original + b"tampered"
        self.assertFalse(delivery.assess_readiness(payloads)["ready"])
        payloads[prompt] = original
        payloads.pop("runs/registries/formal_registry_v1.json")
        self.assertTrue(any("formal_registry_v1.json" in reason for reason in delivery.assess_readiness(payloads)["reasons"]))

    def test_missing_or_stale_mechanism_audit_prevents_readiness(self):
        self.complete_fixture()
        payloads, _ = delivery.collect_payloads(self.root)
        original = payloads.pop("reports/learning_audit.json")
        self.assertTrue(any("learning_audit" in reason for reason in delivery.assess_readiness(payloads)["reasons"]))
        audit = json.loads(original)
        for row in audit["arms"]:
            if row["method"] == "mce":
                row["selected_skill"]["sha256"] = "0" * 64
                break
        payloads["reports/learning_audit.json"] = json.dumps(audit).encode()
        self.assertTrue(any("skill/context differs" in reason for reason in delivery.assess_readiness(payloads)["reasons"]))
        audit = json.loads(original)
        audit["arms"][0]["run_status"] = "PENDING"
        payloads["reports/learning_audit.json"] = json.dumps(audit).encode()
        self.assertFalse(delivery.assess_readiness(payloads)["ready"])

    def test_completed_mce_can_select_baseline_without_a_skill(self):
        self.complete_fixture()
        payloads, _ = delivery.collect_payloads(self.root)
        base = "runs/formal_appworld_mce/"
        result = json.loads(payloads[base + "result.json"])
        result["artifact"] = {"kind": "mce", "skill": None, "files": {}}
        payloads[base + "result.json"] = json.dumps(result).encode()
        audit = json.loads(payloads["reports/learning_audit.json"])
        row = next(row for row in audit["arms"] if (row["dataset"], row["method"]) == ("appworld", "mce"))
        row.update(selected_skill=None, selected_context={"serialized": delivery._artifact_metadata({})})
        payloads["reports/learning_audit.json"] = json.dumps(audit).encode()
        self.assertEqual(delivery.check_learning_audit(payloads), {"completed_arms": 10})

    def test_stale_or_missing_accounting_snapshot_prevents_readiness(self):
        self.complete_fixture()
        with sqlite3.connect(self.root / "runs/relay_usage.sqlite3") as ledger:
            ledger.execute("INSERT INTO requests VALUES ('uncertain')")
        payloads, _ = delivery.collect_payloads(self.root)
        self.assertTrue(any("accounting differs" in reason for reason in delivery.assess_readiness(payloads)["reasons"]))
        payloads.pop("runs/relay_usage.sqlite3")
        self.assertTrue(any("SQLite snapshot" in reason for reason in delivery.assess_readiness(payloads)["reasons"]))

    def test_revision_and_recovery_references_must_close_on_correct_arm(self):
        self.complete_fixture()
        registry_path = self.root / "runs/FORMAL_REGISTRY.json"
        registry = json.loads(registry_path.read_text())
        registry.update(revision=2, prior_registry_digest=delivery.digest(registry),
                        superseded_attempt_paths={"formal_finer_mce": "runs/attempts/pre_revision2/formal_finer_mce"})
        self.write("runs/FORMAL_REGISTRY.json", registry)
        self.write("runs/registries/formal_registry_v2.json", registry)
        shutil.copytree(self.root / "runs/implementation_snapshots/synthetic_v1",
                        self.root / "runs/implementation_snapshots/synthetic_v2")
        self.write("runs/implementation_snapshots/synthetic_v2/runs/FORMAL_REGISTRY.json", registry)
        for name, field in (("runs/STUDY_COMPLETED.json", "registry_digest"),
                            ("reports/summary.json", "study_registry_digest")):
            item = json.loads((self.root / name).read_text())
            item[field] = delivery.digest(registry)
            self.write(name, item)
        attempt = "runs/attempts/pre_revision2/formal_finer_mce"
        identity = json.loads((self.root / "runs/formal_finer_mce/experiment.json").read_text())
        self.write(attempt + "/experiment.json", identity)
        self.write(attempt + "/result.json", {"status": "interrupted"})
        self.write("runs/formal_finer_mce/recovery.json", {"attempt_paths": [attempt]})
        payloads, _ = delivery.collect_payloads(self.root)
        self.assertTrue(delivery.assess_readiness(payloads)["ready"])
        payloads.pop(attempt + "/result.json")
        self.assertTrue(any("outcome is missing" in reason for reason in delivery.assess_readiness(payloads)["reasons"]))
        payloads[attempt + "/result.json"] = b'{"status":"interrupted"}'
        identity["protocol"]["method"] = "mce_fixed_skill"
        payloads[attempt + "/experiment.json"] = json.dumps(identity).encode()
        self.assertTrue(any("identity differs" in reason for reason in delivery.assess_readiness(payloads)["reasons"]))


if __name__ == "__main__":
    unittest.main()
