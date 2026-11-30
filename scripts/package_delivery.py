#!/usr/bin/env python3
"""Create an audited project/experiment ZIP; incomplete work is labelled DRAFT.

Only project deliverables and the explicitly supplied external credential file
are read. Credentials are used solely for an in-memory leak scan and never
become archive members, arguments, manifests, or diagnostic values.
"""
from __future__ import annotations

import argparse
import contextlib
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import posixpath
import re
import sqlite3
import tempfile
import time
from typing import Any, Mapping
from urllib.parse import quote
import zipfile


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CREDENTIAL_FILE = Path(os.environ.get("RSI_CREDENTIAL_FILE", "~/.config/rsi/api.key")).expanduser()
ARMS = {"finer": ("baseline", "ace", "mce", "ace_no_reflection", "ace_rewrite", "mce_fixed_skill"),
        "appworld": ("baseline", "ace", "mce", "mce_fixed_skill")}
SPLITS = {"finer": ("test",), "appworld": ("test_normal", "test_challenge")}
TREE_ROOTS = ("src", "tests", "scripts", "configs", "docs", "reports", "runs")
TOP_FILES = ("PLAN.md", "DECISIONS.md", "STATUS.md", "RESUME.md", "README.md", "pyproject.toml", ".gitignore")
EXCLUDED_PARTS = {"__pycache__", ".git", ".venv", ".venv-appworld", "vendor", ".appworld",
                  ".cache", ".tools", ".pytest_cache", "node_modules", "_source"}
RUN_SUFFIXES = {".json", ".jsonl", ".log", ".md", ".txt", ".py", ".sqlite3", ".csv"}
ACE_PROMPTS = ("execute.txt", "react.txt", "function_calling.txt", "plan.txt", "api_predictor.txt",
               "appworld_react_generator_prompt.txt", "appworld_react_curator_prompt.txt",
               "appworld_react_reflector_with_gt_prompt.txt", "appworld_react_reflector_no_gt_prompt.txt")
SUSPECT_KEY = re.compile(rb"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{20,}")


class DeliveryError(ValueError):
    """A package cannot be safely created from the selected project files."""


def canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _safe_member(name: str) -> None:
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or "\\" in name:
        raise DeliveryError("Invalid archive member path")


def selected_paths(root: Path, *, include_paper: bool = False) -> list[Path]:
    """Use a project-local allowlist; never follow selected symlinks."""
    selected: list[Path] = []
    for name in TOP_FILES:
        path = root / name
        if path.is_symlink():
            raise DeliveryError("Selected symlink: " + name)
        if path.is_file():
            selected.append(path)
    trees = (*TREE_ROOTS, "data/finer", *(("paper",) if include_paper else ()))
    for name in trees:
        tree = root / name
        if tree.is_symlink():
            raise DeliveryError("Selected symlink: " + name)
        if not tree.is_dir():
            continue
        for directory, directories, filenames in os.walk(tree, followlinks=False):
            base = Path(directory)
            for child in directories:
                if child not in EXCLUDED_PARTS and (base / child).is_symlink():
                    raise DeliveryError("Selected symlink: " + (base / child).relative_to(root).as_posix())
            directories[:] = sorted(child for child in directories if child not in EXCLUDED_PARTS)
            for filename in sorted(filenames):
                path = base / filename
                relative = path.relative_to(root)
                if not include_paper and relative.as_posix() == "tests/test_paper_build.py":
                    continue
                if path.is_symlink():
                    raise DeliveryError("Selected symlink: " + relative.as_posix())
                if (filename.startswith(".env") or filename in {"id_rsa", "id_ed25519"}
                        or path.suffix.lower() in {".key", ".pem", ".p12", ".pyc", ".zip"}
                        or filename.endswith((".sqlite3-wal", ".sqlite3-shm", ".tmp", "~"))):
                    continue
                if relative.parts[0] == "runs" and path.suffix not in RUN_SUFFIXES:
                    continue
                if relative.parts[0] == "paper" and path.suffix not in {".tex", ".bib", ".pdf", ".json", ".md", ".py", ".log", ".png", ".jpg", ".jpeg", ".svg", ".eps"}:
                    continue
                selected.append(path)
    # Historical prompt bytes are registered implementation evidence. Keep the
    # live vendor checkout excluded: setup_appworld.sh must bootstrap it whole.
    snapshots = root / "runs/implementation_snapshots"
    if snapshots.is_dir():
        for snapshot in sorted(snapshots.iterdir()):
            if not snapshot.is_dir():
                continue
            parent = snapshot
            for child in ("vendor", "ace-appworld", "experiments", "prompts"):
                parent = parent / child
                if parent.is_symlink():
                    raise DeliveryError("Selected symlink: " + parent.relative_to(root).as_posix())
            for filename in ACE_PROMPTS:
                path = parent / filename
                if path.is_symlink():
                    raise DeliveryError("Selected symlink: " + path.relative_to(root).as_posix())
                if path.is_file():
                    selected.append(path)
    return sorted(set(selected), key=lambda path: path.relative_to(root).as_posix())


def sqlite_snapshot(source: Path, target: Path) -> None:
    """SQLite's online backup includes committed WAL state without copying it."""
    uri = "file:" + quote(str(source.resolve()), safe="/") + "?mode=ro"
    deadline = time.monotonic() + 30
    def progress(status: int, remaining: int, total: int) -> None:
        if time.monotonic() > deadline:
            raise DeliveryError("SQLite snapshot exceeded its time limit: " + source.name)
    try:
        with contextlib.closing(sqlite3.connect(uri, uri=True, timeout=20)) as incoming, \
                contextlib.closing(sqlite3.connect(target)) as outgoing:
            incoming.backup(outgoing, pages=256, progress=progress, sleep=0.05)
            if outgoing.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise DeliveryError("SQLite snapshot failed integrity verification")
            outgoing.execute("PRAGMA journal_mode=DELETE")
    except sqlite3.Error:
        raise DeliveryError("Could not create SQLite snapshot: " + source.name) from None
    target.chmod(0o444)


def collect_payloads(root: Path, *, include_paper: bool = False) -> tuple[dict[str, bytes], set[str]]:
    payloads: dict[str, bytes] = {}
    snapshots: set[str] = set()
    with tempfile.TemporaryDirectory(prefix="rsi-delivery-snapshots-") as temporary:
        for path in selected_paths(root, include_paper=include_paper):
            name = path.relative_to(root).as_posix()
            _safe_member(name)
            if path.suffix == ".sqlite3":
                snapshot = Path(temporary) / (sha256(name.encode()) + ".sqlite3")
                sqlite_snapshot(path, snapshot)
                payloads[name] = snapshot.read_bytes()
                snapshots.add(name)
            else:
                payloads[name] = path.read_bytes()
    return payloads, snapshots


def scan_payloads(payloads: Mapping[str, bytes], credential_file: Path, root: Path) -> None:
    """Only matching relative paths leave this function; key values never do."""
    if credential_file.resolve().is_relative_to(root.resolve()):
        raise DeliveryError("Credential scan file must remain outside the project")
    try:
        with credential_file.open("rb") as stream:
            next(stream, b"")
            secrets = [next(stream, b"").strip(), next(stream, b"").strip()]
    except OSError:
        raise DeliveryError("The external credential scan file is unavailable") from None
    if not all(secrets):
        raise DeliveryError("The external credential scan requires nonempty lines 2 and 3")
    matches = []
    for name, content in payloads.items():
        encoded_name = name.encode("utf-8")
        if any(secret in content or secret in encoded_name for secret in secrets) \
                or SUSPECT_KEY.search(content) or SUSPECT_KEY.search(encoded_name):
            # Even an accidentally credential-bearing filename must not echo it.
            for secret in secrets:
                encoded_name = encoded_name.replace(secret, b"[REDACTED]")
            matches.append(SUSPECT_KEY.sub(b"[REDACTED]", encoded_name).decode("utf-8", errors="replace"))
    matches.sort()
    if matches:
        raise DeliveryError("Credential-like literal in selected files: " + ", ".join(matches))


def read_object(payloads: Mapping[str, bytes], name: str) -> dict[str, Any]:
    try:
        value = json.loads(payloads[name])
        if not isinstance(value, dict):
            raise ValueError
    except (KeyError, UnicodeDecodeError, ValueError):
        raise DeliveryError("Missing or invalid JSON: " + name) from None
    return value


def _require(condition: bool, reason: str) -> None:
    if not condition:
        raise DeliveryError(reason)


def check_provenance(payloads: Mapping[str, bytes], registry: dict[str, Any]) -> dict[str, int]:
    """Close explicit registry/snapshot/recovery references without model text."""
    current_digest = digest(registry)
    registries = {current_digest: registry}
    for name in payloads:
        if re.fullmatch(r"runs/registries/formal_registry_v[0-9]+\.json", name):
            item = read_object(payloads, name)
            registries[digest(item)] = item
    chain, seen = [], set()
    item = registry
    while True:
        item_digest = digest(item)
        _require(item_digest not in seen, "Cyclic registry ancestry")
        seen.add(item_digest)
        chain.append(item)
        revision = item.get("revision", 1)
        _require(type(revision) is int and revision >= 1, "Invalid registry revision")
        if "revision" in item:
            archived = read_object(payloads, f"runs/registries/formal_registry_v{revision}.json")
            _require(digest(archived) == item_digest, "Archived registry differs from active ancestry")
        previous = item.get("prior_registry_digest")
        _require(revision == 1 or previous is not None, "Missing prior registry digest")
        if previous is None:
            break
        _require(previous in registries, "Referenced prior registry is missing")
        parent = registries[previous]
        _require(parent.get("revision", 1) == revision - 1, "Registry revision chain differs")
        item = parent
    snapshots: dict[str, list[str]] = {}
    for name in payloads:
        if re.fullmatch(r"runs/implementation_snapshots/[^/]+/runs/FORMAL_REGISTRY\.json", name):
            recorded = read_object(payloads, name)
            snapshots.setdefault(digest(recorded), []).append(name.removesuffix("runs/FORMAL_REGISTRY.json"))
    for item in chain:
        recorded_hashes = item.get("implementation_hashes", {})
        _require(isinstance(recorded_hashes, dict) and bool(recorded_hashes), "Missing registered implementation hashes")
        for name, expected_hash in recorded_hashes.items():
            _safe_member(name)
            _require(re.fullmatch(r"[a-f0-9]{64}", expected_hash) is not None, "Invalid implementation hash")
        matches = snapshots.get(digest(item), [])
        _require(bool(matches) and any(all(prefix + name in payloads and sha256(payloads[prefix + name]) == value
                                         for name, value in recorded_hashes.items()) for prefix in matches),
                 "Missing or incomplete registered implementation snapshot")
        amendment = item.get("pretest_amendment")
        if amendment is not None:
            _safe_member(amendment)
            _require(amendment.startswith("docs/") and amendment in payloads, "Missing pre-test amendment")

    attempts: dict[str, tuple[str, str]] = {}
    def inspect_attempt(path: str, dataset: str, method: str) -> None:
        _require(isinstance(path, str), "Malformed recovery attempt path")
        _safe_member(path)
        _require(path.startswith("runs/attempts/") and not path.endswith("/"), "Recovery attempt must use archived workspace")
        if path in attempts:
            _require(attempts[path] == (dataset, method), "Recovery attempt belongs to another arm")
            return
        attempts[path] = (dataset, method)
        identity = read_object(payloads, path + "/experiment.json")
        protocol = identity.get("protocol", {})
        _require(protocol.get("dataset") == dataset and protocol.get("method") == method,
                 "Recovery attempt identity differs: " + path)
        _require(any(identity.get("implementation_hashes") == parent.get("implementation_hashes") for parent in chain),
                 "Recovery attempt implementation has no registered snapshot: " + path)
        _require(any(path + "/" + name in payloads for name in ("result.json", "interrupted.json")),
                 "Recovery attempt outcome is missing: " + path)
        recovery_name = path + "/recovery.json"
        if recovery_name in payloads:
            recovery = read_object(payloads, recovery_name)
            linked = recovery.get("attempt_paths", [])
            _require(isinstance(linked, list), "Malformed recovery attempt references")
            for prior in linked:
                inspect_attempt(prior, dataset, method)

    superseded = registry.get("superseded_attempt_paths", {})
    _require(isinstance(superseded, dict), "Malformed superseded attempts")
    for arm, path in superseded.items():
        _require(isinstance(path, str) and PurePosixPath(path).name == arm, "Superseded attempt path differs")
        matches = [(dataset, method) for dataset, methods in ARMS.items() for method in methods
                   if re.fullmatch(re.escape(f"formal_{dataset}_{method}") + r"(?:_(?:recovered|retry[0-9]+|attempt[0-9]+))?", arm)]
        _require(len(matches) == 1, "Unknown superseded study arm")
        dataset, method = matches[0]
        inspect_attempt(path, dataset, method)
    for dataset, methods in ARMS.items():
        for method in methods:
            stem = f"formal_{dataset}_{method}"
            name = f"runs/{stem}/recovery.json"
            if name not in payloads:
                _require(stem not in superseded, "Missing canonical recovery record: " + stem)
                continue
            recovery = read_object(payloads, name)
            linked = recovery.get("attempt_paths", [])
            _require(isinstance(linked, list), "Malformed recovery attempt references")
            _require(stem not in superseded or superseded[stem] in linked, "Recovery omits superseded canonical attempt")
            for prior in linked:
                inspect_attempt(prior, dataset, method)
    return {"registry_versions": len(chain), "registered_snapshots": len(chain), "archived_attempts": len(attempts)}


def _artifact_metadata(value: Any) -> dict[str, Any]:
    content = (value.encode("utf-8") if isinstance(value, str) else
               json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf-8"))
    return {"bytes": len(content), "sha256": sha256(content)}


def check_learning_audit(payloads: Mapping[str, bytes]) -> dict[str, int]:
    audit = read_object(payloads, "reports/learning_audit.json")
    _require(audit.get("metadata_only") is True, "Learning audit must contain metadata only")
    rows = audit.get("arms", [])
    expected = {(dataset, method) for dataset, methods in ARMS.items() for method in methods}
    _require(isinstance(rows, list) and len(rows) == len(expected), "Learning audit must contain all ten study arms")
    by_arm = {(row.get("dataset"), row.get("method")): row for row in rows}
    _require(set(by_arm) == expected, "Learning audit arms differ")
    for (dataset, method), row in by_arm.items():
        workspace = f"runs/formal_{dataset}_{method}"
        result = read_object(payloads, workspace + "/result.json")
        mechanism = "NONE" if method == "baseline" else "ACE" if method.startswith("ace") else "MCE"
        _require(row.get("workspace") == workspace and row.get("mechanism") == mechanism
                 and row.get("run_status") == "COMPLETE" and row.get("selection_accepted") is True
                 and row.get("validation_score") == result.get("score"), "Learning audit is stale or incomplete: " + workspace)
        artifact = result.get("artifact", {})
        if mechanism == "ACE":
            selected = row.get("selected_playbook") or {}
            _require(row.get("selected_epoch") == result.get("best_epoch")
                     and selected.get("serialized") == _artifact_metadata(artifact.get("playbook")),
                     "Learning audit selected playbook differs: " + workspace)
        elif mechanism == "MCE":
            files = artifact.get("files", {})
            selected = row.get("selected_context") or {}
            _require(row.get("selected_iteration") == result.get("best_iteration")
                     and row.get("selected_skill") == (_artifact_metadata(artifact["skill"])
                                                       if artifact.get("skill") is not None else None)
                     and selected.get("serialized") == _artifact_metadata(files),
                     "Learning audit selected skill/context differs: " + workspace)
    return {"completed_arms": len(rows)}


def check_accounting(payloads: Mapping[str, bytes], report: dict[str, Any]) -> dict[str, int]:
    name = "runs/relay_usage.sqlite3"
    _require(name in payloads, "Missing provider accounting SQLite snapshot")
    with tempfile.TemporaryDirectory(prefix="rsi-delivery-accounting-") as temporary:
        database = Path(temporary) / "ledger.sqlite3"
        database.write_bytes(payloads[name])
        try:
            with contextlib.closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as ledger:
                _require(ledger.execute("PRAGMA integrity_check").fetchone()[0] == "ok", "Invalid packaged accounting SQLite snapshot")
                statuses = dict(ledger.execute("SELECT status, COUNT(*) FROM requests GROUP BY status").fetchall())
        except sqlite3.Error:
            raise DeliveryError("Invalid packaged accounting SQLite snapshot") from None
    recorded = report.get("provider_ledger_all_recorded_requests", {})
    _require(recorded.get("status") == "complete" and recorded.get("requests") == sum(statuses.values())
             and recorded.get("by_status") == statuses, "Analysis accounting differs from packaged ledger")
    return {"recorded_requests": sum(statuses.values())}


def check_study(payloads: Mapping[str, bytes]) -> dict[str, Any]:
    if "runs/OPERATIONAL_POLICY.json" in payloads:
        policy = read_object(payloads, "runs/OPERATIONAL_POLICY.json")
        _require(policy.get("policy") == "one_transport_replay_v1"
                 and policy.get("max_same_payload_transport_replays") == 1
                 and policy.get("locked_science_modified") is False
                 and policy.get("failed_requests_retained") is True, "Unexpected operational retry policy")
        _require("scripts/diagnose_cli.py" in payloads
                 and sha256(payloads["scripts/diagnose_cli.py"]) == policy.get("driver_sha256"),
                 "Operational driver differs from recorded policy")
        previous = policy.get("previous_driver")
        _require(isinstance(previous, str), "Missing historical operational driver")
        _safe_member(previous)
        _require(previous in payloads, "Missing historical operational driver")
    registry = read_object(payloads, "runs/FORMAL_REGISTRY.json")
    completed = read_object(payloads, "runs/STUDY_COMPLETED.json")
    _require(registry.get("arms") == {key: list(value) for key, value in ARMS.items()}, "Registered study arms differ")
    _require(registry.get("registered_before_any_final_test") is True, "Study was not declared before final test")
    _require(completed.get("complete") is True and completed.get("registry_digest") == digest(registry),
             "Study completion does not match registry")
    expected = [(dataset, method, split) for dataset, methods in ARMS.items() for method in methods for split in SPLITS[dataset]]
    _require(sorted(map(tuple, completed.get("evaluations", []))) == sorted(expected), "Study completion must list all 14 evaluations")
    report = read_object(payloads, "reports/summary.json")
    _require(report.get("monetary_cost") is None and report.get("pricing_status") == "unknown",
             "Unknown monetary cost must remain null")
    _require(report.get("study_registry_digest") == digest(registry), "Analysis does not match study registry")
    rows = report.get("formal_results", [])
    _require(isinstance(rows, list) and len(rows) == 14, "Analysis must contain all 14 evaluations")
    report_rows = {(row.get("dataset"), row.get("method"), row.get("split")): row for row in rows}
    _require(set(report_rows) == set(expected), "Analysis evaluation rows differ from registered arms")
    for dataset, method, split in expected:
        base = f"runs/formal_{dataset}_{method}/"
        identity = read_object(payloads, base + "experiment.json")
        result = read_object(payloads, base + "result.json")
        frozen = read_object(payloads, base + "frozen.json")
        protocol = identity.get("protocol", {})
        _require(protocol.get("stage") == "formal" and protocol.get("dataset") == dataset and protocol.get("method") == method,
                 "Nonformal or mismatched experiment: " + base)
        _require(identity.get("implementation_hashes") == registry.get("implementation_hashes"), "Implementation differs from registry: " + base)
        for member, expected_hash in registry.get("implementation_hashes", {}).items():
            if member.startswith("src/"):
                _require(member in payloads and sha256(payloads[member]) == expected_hash,
                         "Packaged source differs from registered implementation: " + member)
        registered_protocol = {**protocol, "method": "baseline"}
        _require(digest(registered_protocol) == registry.get("protocol_digests", {}).get(dataset),
                 "Protocol differs from registry: " + base)
        _require(result.get("status") == "complete", "Incomplete selection: " + base)
        _require(frozen.get("identity_digest") == digest(identity)
                 and frozen.get("artifact_digest") == digest(result.get("artifact"))
                 and frozen.get("result_digest") == digest(result)
                 and frozen.get("test_used_for_selection") is False, "Frozen evidence differs: " + base)
        name = base + f"evaluation_{split}.json"
        evaluation = read_object(payloads, name)
        _require(evaluation.get("split") == split and evaluation.get("identity_digest") == digest(identity)
                 and evaluation.get("artifact_digest") == digest(result.get("artifact")), "Evaluation provenance differs: " + name)
        declared = registry.get("selected_ids", {}).get(dataset, {}).get(split, [])
        if dataset == "finer":
            _require(set(declared) == {str(index) for index in range(100)}, "FiNER final coverage must include all 100 examples")
        else:
            _require(identity.get("test_ids", {}).get(split) == declared, "AppWorld test IDs differ from registry: " + base)
            groups: dict[str, set[str]] = {}
            for task_id in declared:
                scenario, separator, variant = task_id.rpartition("_")
                _require(bool(scenario and separator), "Malformed AppWorld scenario ID: " + name)
                groups.setdefault(scenario, set()).add(variant)
            _require(bool(groups) and all(variants == {"1", "2", "3"} for variants in groups.values())
                     and len(declared) == 3 * len(groups), "Incomplete AppWorld scenario coverage: " + name)
        observations = evaluation.get("per_example_scores", [])
        _require(isinstance(observations, list) and bool(observations), "Missing per-example scores: " + name)
        ids = [item.get("id") for item in observations]
        _require(len(ids) == len(set(ids)) and set(ids) == set(declared) and evaluation.get("count") == len(ids), "Evaluation coverage differs: " + name)
        scores = [item.get("score") for item in observations]
        _require(all(isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and 0 <= value <= 1 for value in scores), "Invalid task score: " + name)
        _require(math.isclose(evaluation.get("score", -1), sum(scores) / len(scores), abs_tol=1e-10), "Aggregate score differs: " + name)
        row = report_rows[(dataset, method, split)]
        _require(row.get("status") == "complete" and row.get("evaluation_sha256") == sha256(payloads[name]), "Analysis evaluation hash differs: " + name)
        _require(row.get("actual_monetary_cost") is None, "Unknown evaluation cost must remain null: " + name)
    provenance = check_provenance(payloads, registry)
    learning = check_learning_audit(payloads)
    accounting = check_accounting(payloads, report)
    return {"evaluations": len(expected), "registry_digest": digest(registry),
            "provenance": provenance, "learning_audit": learning, "accounting": accounting}


def _without_author_command(source: str) -> str:
    match = re.search(r"\\author\s*\{", source)
    if not match:
        return source
    depth = 1
    position = match.end()
    while position < len(source) and depth:
        if source[position] in "{}" and (position == 0 or source[position - 1] != "\\"):
            depth += 1 if source[position] == "{" else -1
        position += 1
    return source[:match.start()] + source[position:]


def check_paper(payloads: Mapping[str, bytes]) -> dict[str, Any]:
    build = read_object(payloads, "paper/build.json")
    for name, field in (("main.tex", "source_sha256"), ("references.bib", "bibliography_sha256"), ("main.pdf", "pdf_sha256")):
        member = "paper/" + name
        _require(member in payloads and sha256(payloads[member]) == build.get(field), "Paper build hash differs: " + member)
    pages = build.get("main_text_pages_including_title_and_abstract")
    _require(isinstance(pages, int) and not isinstance(pages, bool) and pages >= 8
             and build.get("page_requirement_passes") is True, "Paper requires at least eight main-text pages")
    _require(not build.get("layout_warnings"), "Paper has unresolved layout warnings")
    def paper_member(relative: str) -> str:
        _require(not PurePosixPath(relative).is_absolute(), "Paper dependency must use a relative path")
        member = posixpath.normpath("paper/" + relative)
        _safe_member(member)
        return member
    metadata: dict[str, dict[str, str]] = {}
    for field in ("inputs_sha256", "graphics_sha256", "generated_figures_sha256"):
        entries = build.get(field, {})
        _require(isinstance(entries, dict), "Invalid paper dependency hash mapping")
        metadata[field] = {}
        for relative, expected_hash in entries.items():
            member = paper_member(relative)
            _require(member in payloads and sha256(payloads[member]) == expected_hash,
                     "Paper dependency was not verified by its build: " + member)
            metadata[field][member] = expected_hash
    sources: dict[str, str] = {}
    queue = ["paper/main.tex"]
    while queue:
        member = queue.pop()
        if member in sources:
            continue
        source = re.sub(r"(?<!\\)%[^\n]*", "", payloads[member].decode("utf-8"))
        sources[member] = source
        for braced, bare in re.findall(r"\\(?:input|include)(?![A-Za-z@])\s*(?:\{([^{}]+)\}|([^\s{}%]+))", source):
            relative = (braced or bare).strip()
            choices = [paper_member(relative), paper_member(relative + ".tex")]
            target = next((choice for choice in choices if choice in payloads), None)
            _require(target in metadata["inputs_sha256"], "Paper input was not verified by its build")
            queue.append(target)
    search = [""]
    for source in sources.values():
        for block in re.findall(r"\\graphicspath\s*\{((?:\{[^{}]*\}\s*)+)\}", source):
            search.extend(re.findall(r"\{([^{}]*)\}", block))
    for source in sources.values():
        for relative in re.findall(r"\\includegraphics\*?\s*(?:\[[^\]]*\]\s*)?\{([^{}]+)\}", source):
            choices = [paper_member(posixpath.join(directory, relative.strip()) + extension)
                       for directory in search for extension in ("", ".pdf", ".png", ".jpg", ".jpeg", ".eps")]
            target = next((choice for choice in choices if choice in payloads), None)
            _require(target in metadata["graphics_sha256"], "Paper figure was not verified by its build")
    checked = _without_author_command(sources["paper/main.tex"])
    checked = "\n".join(line for line in checked.splitlines()
                         if not line.lstrip().startswith("\\newcommand{\\pending}")
                         and "Personal contribution statement:" not in line)
    checked += "\n" + "\n".join(source for member, source in sources.items() if member != "paper/main.tex")
    _require(re.search(r"\bpending\b", checked, re.IGNORECASE) is None, "Manuscript still has unresolved scientific PENDING fields")
    return {"main_text_pages_including_title_and_abstract": pages,
            "identity_and_personal_contribution_placeholders_exempted_from_scientific_check": True}


def assess_readiness(payloads: Mapping[str, bytes], leader_name: str | None = None, student_id: str | None = None,
                     *, mode: str = "project") -> dict[str, Any]:
    _require(mode in {"project", "coursework"}, "Unknown delivery mode")
    reasons: list[str] = []
    checks: dict[str, Any] = {}
    if mode == "coursework" and (not leader_name or not student_id):
        reasons.append("Leader name and student ID have not both been supplied")
    required_checks = [("study", check_study)]
    if mode == "coursework":
        required_checks.append(("paper", check_paper))
    for name, check in required_checks:
        try:
            checks[name] = check(payloads)
        except DeliveryError as error:
            reasons.append(str(error))
        except (KeyError, TypeError, ValueError, AttributeError):
            reasons.append("Malformed " + name + " readiness evidence")
    return {"ready": not reasons, "mode": mode, "reasons": reasons, "checks": checks,
            "actual_monetary_cost": None, "pricing_status": "unknown",
            "identity_supplied": bool(leader_name and student_id),
            "submission_email_sent": False}


def verify_archive(path: Path) -> dict[str, Any]:
    with zipfile.ZipFile(path) as archive:
        _require(archive.testzip() is None, "ZIP CRC verification failed")
        manifest = json.loads(archive.read("MANIFEST.sha256.json"))
        expected = set(manifest["files"]) | {"MANIFEST.sha256.json"}
        _require(len(archive.namelist()) == len(expected) and set(archive.namelist()) == expected,
                 "ZIP members differ from file manifest")
        for name, metadata in manifest["files"].items():
            _safe_member(name)
            content = archive.read(name)
            _require(len(content) == metadata["bytes"] and sha256(content) == metadata["sha256"],
                     "ZIP content hash differs: " + name)
    return manifest


def _identity_component(value: str) -> str:
    value = value.strip()
    if not value or value in {".", ".."} or re.search(r"[\\/\x00-\x1f]", value):
        raise DeliveryError("Name/student ID cannot contain path separators or control characters")
    return value


def package(root: Path, output_dir: Path, credential_file: Path, *, leader_name: str | None = None,
            student_id: str | None = None, require_ready: bool = False, overwrite: bool = False,
            mode: str = "project") -> dict[str, Any]:
    root = root.resolve()
    _require(mode in {"project", "coursework"}, "Unknown delivery mode")
    leader_name = _identity_component(leader_name) if leader_name else None
    student_id = _identity_component(student_id) if student_id else None
    payloads, snapshots = collect_payloads(root, include_paper=mode == "coursework")
    scan_payloads(payloads, credential_file, root)
    readiness = assess_readiness(payloads, leader_name, student_id, mode=mode)
    if require_ready and not readiness["ready"]:
        raise DeliveryError("Final delivery is not ready: " + "; ".join(readiness["reasons"]))
    if mode == "project":
        name = "生成式人工智能_项目与实验.zip" if readiness["ready"] else "DRAFT_生成式人工智能_项目与实验.zip"
    else:
        name = f"{leader_name}_{student_id}_生成式人工智能大作业.zip" if readiness["ready"] else "DRAFT_生成式人工智能大作业.zip"
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / name
    if target.exists() and not overwrite:
        raise DeliveryError("Output already exists; use --overwrite to replace it")
    payloads["DELIVERY.json"] = json.dumps({**readiness, "archive_name": name,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "sqlite_snapshots": sorted(snapshots),
        "note": ("Project and experiment deliverable; excludes the manuscript. DRAFT means experiment evidence is incomplete."
                 if mode == "project" else "DRAFT is not a submission. Verify named authors and truthful personal contributions before submission.")},
        ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8") + b"\n"
    # Generated files are scanned too. The manifest hashes every other member;
    # its own digest is recorded in the local completion report after ZIP write.
    scan_payloads(payloads, credential_file, root)
    manifest = {"schema_version": 1, "hash_algorithm": "SHA-256",
        "manifest_self_hash": "excluded to avoid a recursive self-hash; ZIP CRC covers the manifest",
        "files": {name: {"sha256": sha256(content), "bytes": len(content),
                         "sqlite_online_backup": name in snapshots}
                  for name, content in sorted(payloads.items())}}
    payloads["MANIFEST.sha256.json"] = json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8") + b"\n"
    with tempfile.NamedTemporaryFile(prefix=".rsi-delivery-", suffix=".zip.tmp", dir=output_dir, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for member, content in sorted(payloads.items()):
                info = zipfile.ZipInfo(member, date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = (0o100444 if member in snapshots else 0o100644) << 16
                archive.writestr(info, content)
        verify_archive(temporary)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    result = {**readiness, "archive": str(target.resolve()), "archive_sha256": sha256(target.read_bytes()),
              "manifest_sha256": sha256(payloads["MANIFEST.sha256.json"]), "files": len(payloads),
              "sqlite_snapshots": sorted(snapshots), "zip_integrity_verified": True}
    target.with_suffix(".status.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--mode", choices=("project", "coursework"), default="project",
                        help="Default project mode excludes paper and needs no personal identity")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--credential-file", type=Path, default=DEFAULT_CREDENTIAL_FILE,
                        help="External key file; only lines 2/3 are read privately for leak scanning")
    parser.add_argument("--leader-name")
    parser.add_argument("--student-id")
    parser.add_argument("--require-ready", action="store_true", help="Refuse any incomplete/draft package")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    try:
        result = package(args.root, args.output_dir or args.root / "delivery", args.credential_file,
                         leader_name=args.leader_name, student_id=args.student_id,
                         require_ready=args.require_ready, overwrite=args.overwrite, mode=args.mode)
    except DeliveryError as error:
        print(json.dumps({"error": str(error), "ready": False}, ensure_ascii=False))
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
