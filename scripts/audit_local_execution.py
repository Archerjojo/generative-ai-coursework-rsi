#!/usr/bin/env python3
"""Read-only formal execution audit; no inference, task loading or semantic review.

Server JSON is scanned for metadata without decoding solver messages/answers.
Only recognized train-learning requests are decoded to bind saved role responses
to their actual generation, shared cache, completion event and train evidence.
Drafts use a SQLite read transaction and stable append-log prefixes. In-flight
or newer evidence is explicitly pending, never a completed audit. --final first
requires the real 10/14 completion marker and official completed verifier.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
import sys
import time
from typing import Any

import analyze_local_results as analysis
import context_extension_reporting as extension_reporting

ROOT = Path(__file__).resolve().parents[1]
CAPABILITY = "\nLOCAL STUDY CAPABILITY AND EVIDENCE CONTRACT:"
ROLES = ("ACE Reflector", "ACE Curator", "MCE meta-agent", "MCE base-agent")
TOKENS = ("prompt_tokens", "completion_tokens", "total_tokens")
SHA = re.compile(r"[0-9a-f]{64}\Z")
ROLE_PATTERNS = ("epoch_*/item_*/reflector_[0-9][0-9].json",
                 "epoch_*/item_*/curator_[0-9][0-9].json",
                 "iteration_*/meta_call.json", "iteration_*/base_call_[0-9][0-9][0-9].json")


class AuditError(ValueError):
    pass


def canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def load(raw: bytes) -> Any:
    return json.loads(raw, parse_constant=lambda _: (_ for _ in ()).throw(AuditError("Nonfinite JSON")))


def learner_digest(value: Any) -> str:
    # ACE/MCE deliberately use spaced JSON, unlike the client/event cache.
    return sha(json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode())


def _end(raw: bytes, start: int) -> int:
    """Skip a JSON value without decoding any contained strings."""
    if start >= len(raw):
        raise AuditError("Incomplete JSON value")
    if raw[start] == 34:
        index = start + 1
        while index < len(raw):
            if raw[index] == 92:
                index += 2
            elif raw[index] == 34:
                return index + 1
            else:
                index += 1
        raise AuditError("Unterminated JSON string")
    if raw[start] in (91, 123):
        stack, index = [raw[start]], start + 1
        while stack and index < len(raw):
            char = raw[index]
            if char == 34:
                index = _end(raw, index)
                continue
            if char in (91, 123):
                stack.append(char)
            elif char in (93, 125):
                if stack.pop() != (91 if char == 93 else 123):
                    raise AuditError("Invalid JSON delimiters")
            index += 1
        if stack:
            raise AuditError("Incomplete JSON container")
        return index
    index = start
    while index < len(raw) and raw[index] not in b",]} \t\r\n":
        index += 1
    if index == start:
        raise AuditError("Invalid JSON value")
    return index


def _space(raw: bytes, index: int) -> int:
    while index < len(raw) and raw[index] in b" \t\r\n":
        index += 1
    return index


def fields(raw: bytes) -> dict[str, bytes]:
    """Extract raw immediate member spans; opaque nested text stays undecoded."""
    index = _space(raw, 0)
    if index >= len(raw) or raw[index] != 123:
        raise AuditError("Expected JSON object")
    index += 1
    result = {}
    while True:
        index = _space(raw, index)
        if index >= len(raw):
            raise AuditError("Incomplete object")
        if raw[index] == 125:
            if _space(raw, index + 1) != len(raw):
                raise AuditError("Trailing JSON bytes")
            return result
        if raw[index] != 34:
            raise AuditError("Invalid object key")
        end = _end(raw, index)
        key = load(raw[index:end])
        if key in result:
            raise AuditError("Duplicate JSON key")
        index = _space(raw, end)
        if index >= len(raw) or raw[index] != 58:
            raise AuditError("Missing JSON colon")
        start = _space(raw, index + 1)
        end = _end(raw, start)
        result[key] = raw[start:end]
        index = _space(raw, end)
        if index < len(raw) and raw[index] == 44:
            index += 1
            if raw[_space(raw, index):].startswith(b"}"):
                raise AuditError("Trailing object comma")
        elif index >= len(raw) or raw[index] != 125:
            raise AuditError("Invalid object separator")


def elements(raw: bytes) -> list[bytes]:
    index = _space(raw, 0)
    if index >= len(raw) or raw[index] != 91:
        raise AuditError("Expected JSON array")
    index += 1
    result = []
    while True:
        index = _space(raw, index)
        if index >= len(raw):
            raise AuditError("Incomplete array")
        if raw[index] == 93:
            if _space(raw, index + 1) != len(raw):
                raise AuditError("Trailing JSON bytes")
            return result
        end = _end(raw, index)
        result.append(raw[index:end])
        index = _space(raw, end)
        if index < len(raw) and raw[index] == 44:
            index += 1
            if raw[_space(raw, index):].startswith(b"]"):
                raise AuditError("Trailing array comma")
        elif index >= len(raw) or raw[index] != 93:
            raise AuditError("Invalid array separator")


def scalar(meta: dict, key: str, default=None):
    return load(meta[key]) if key in meta else default


def opaque_object(parts: dict[str, bytes]) -> bytes:
    return b"{" + b",".join(canonical(key) + b":" + value for key, value in sorted(parts.items())) + b"}"


def usage_ok(value: Any) -> bool:
    return (isinstance(value, dict) and all(type(value.get(key)) is int and value[key] >= 0 for key in TOKENS)
            and value["prompt_tokens"] > 0 and value["completion_tokens"] > 0
            and value["total_tokens"] == value["prompt_tokens"] + value["completion_tokens"])


class Snapshot:
    def __init__(self, study: Path, cutoff_ns: int, final: bool):
        self.study, self.cutoff_ns, self.final = study, cutoff_ns, final
        self.files, self.pending, self.errors = {}, [], []

    def relative(self, path: Path) -> str:
        return path.relative_to(self.study).as_posix()

    def safe(self, path: Path) -> None:
        if not path.is_relative_to(self.study):
            raise AuditError("Evidence escapes study")
        current = path
        while current != self.study:
            if current.is_symlink():
                raise AuditError("Symlink evidence refused")
            current = current.parent

    def issue(self, code: str, path: Path | str, **meta) -> None:
        self.errors.append({"code": code, "path": self.relative(path) if isinstance(path, Path) else path, **meta})

    def defer(self, code: str, path: Path | str, **meta) -> None:
        self.pending.append({"code": code, "path": self.relative(path) if isinstance(path, Path) else path, **meta})

    def read(self, path: Path, *, before_cutoff: bool = True) -> bytes | None:
        self.safe(path)
        if not path.exists():
            return None
        before = path.stat()
        raw = path.read_bytes()
        after = path.stat()
        if before.st_mtime_ns != after.st_mtime_ns or before.st_size != after.st_size:
            self.defer("file_changed_during_read", path)
            return None
        if before_cutoff and not self.final and after.st_mtime_ns > self.cutoff_ns:
            self.defer("file_newer_than_ledger_snapshot", path)
            return None
        self.files[self.relative(path)] = {"sha256": sha(raw), "bytes": len(raw), "kind": "whole_file"}
        return raw

    def lines(self, path: Path) -> list[bytes]:
        self.safe(path)
        if not path.exists():
            return []
        with path.open("rb") as stream:
            raw = stream.read()
        last = raw.rfind(b"\n") + 1
        prefix = raw[:last]
        with path.open("rb") as stream:
            if stream.read(last) != prefix:
                self.issue("append_prefix_changed", path)
                return []
        if last != len(raw):
            self.defer("partial_append_tail", path, bytes=len(raw) - last)
        self.files[self.relative(path)] = {"sha256": sha(prefix), "bytes": last, "kind": "complete_line_prefix"}
        return [line for line in prefix.splitlines() if line.strip()]


def _ledger(study: Path, reg: dict) -> tuple[int, list[dict], dict]:
    path = Path(reg["provider"]["ledger_file"])
    if path != study / "usage.sqlite3" or path.is_symlink():
        raise AuditError("Ledger must be this study's unsymlinked usage.sqlite3")
    # Only metadata extraction: response.text is never selected or decoded.
    with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as db:
        db.execute("BEGIN")
        db.execute("SELECT COUNT(*) FROM requests").fetchone()  # Establish snapshot.
        cutoff = time.time_ns()
        backend = db.execute("SELECT backend FROM local_backend WHERE id=1").fetchone()
        limits = db.execute("SELECT budget,currency,max_requests FROM limits WHERE id=1").fetchone()
        holds = db.execute("SELECT COUNT(*) FROM holds").fetchone()[0]
        rows = [{"id": row[0], "cache_key": row[1], "created": row[2], "status": row[3],
                 "charged": row[4], "reserved": row[5], "request": load(row[6]),
                 "response": load(row[7]) if row[7] is not None else None}
                for row in db.execute("SELECT id,cache_key,created,status,charged,reserved,metadata,"
                                      "json_extract(response,'$.metadata') FROM requests ORDER BY created,id")]
    return cutoff, rows, {"backend": list(backend or []), "limits": list(limits or []), "holds": holds,
                          "snapshot_rows_sha256": analysis.digest(rows)}


def _server_row(raw: bytes) -> dict:
    top = fields(raw)
    payload = fields(top["payload"])
    response = fields(top["response"])
    choice = fields(elements(response["choices"])[0])
    messages_raw = payload["messages"]
    request_digest = sha(opaque_object({"model": payload["model"], "messages": messages_raw}))
    metadata = {key: scalar(payload, key) for key in ("model", "max_tokens", "temperature", "top_p", "seed",
                                                     "stream", "generation_protocol", "chat_template_kwargs")}
    row = {"request_id": scalar(top, "request_id"), "status": scalar(top, "status"),
           "created_at": scalar(top, "created_at"), "path": scalar(top, "path"),
           "ended_with_eos": scalar(top, "ended_with_eos"), "generation_seconds": scalar(top, "generation_seconds"),
           "usage": scalar(response, "usage"), "actual_model": scalar(response, "model"),
           "response_id": scalar(response, "id"), "finish_reason": scalar(choice, "finish_reason"),
           "payload_metadata": metadata, "request_digest": request_digest, "line_sha256": sha(raw),
           "payload_raw": top["payload"], "role": None}
    # Examine only an encoded constant prefix to recognize a training role.
    # Other messages and choice.message remain opaque and are never decoded.
    first = fields(elements(messages_raw)[0])
    if scalar(first, "role") == "system":
        content = first.get("content", b"")
        role = next((name for name in ROLES if content.startswith(canonical("You are the " + name)[:-1])), None)
        if role:
            messages = load(messages_raw)
            contract_present = CAPABILITY in messages[0]["content"]
            evidence_contract_present = "\nTRAINING EVIDENCE ACCESS (exact-core-paged-v1):" in messages[0]["content"]
            messages[0] = {**messages[0], "content": messages[0]["content"].split(CAPABILITY, 1)[0]}
            clean, evidence = [], []
            index = 0
            while index < len(messages):
                message = messages[index]
                if message.get("role") == "assistant" and index + 1 < len(messages):
                    try:
                        action, answer = json.loads(message["content"]), json.loads(messages[index + 1]["content"])
                    except (ValueError, TypeError, KeyError):
                        action = answer = None
                    if (isinstance(action, dict) and action.get("tool") == "read_training_evidence"
                            and messages[index + 1].get("role") == "user" and isinstance(answer, dict)
                            and set(answer) == {"training_evidence_result"}):
                        evidence.append({"request": action, "result": answer["training_evidence_result"]})
                        index += 2
                        continue
                clean.append(message)
                index += 1
            text = scalar(fields(choice["message"]), "content")
            if not isinstance(text, str):
                raise AuditError("Training role response must be text")
            row.update(role=role, learner_request_hash=learner_digest({"model": metadata["model"], "messages": clean}),
                       response_sha256=sha(text.encode()), train_messages=clean, evidence_dialogue=evidence,
                       contract_present=contract_present, evidence_contract_present=evidence_contract_present)
            try:
                action = json.loads(text)
            except ValueError:
                action = None
            row["response_is_evidence_request"] = isinstance(action, dict) and action.get("tool") == "read_training_evidence"
    return row


def _cache_key(server: dict, provider: dict, dataset: str, protocol: dict) -> str:
    parts = {key: canonical(value) for key, value in {
        "backend": provider["backend"], "model_path": str(Path(provider["model_path"]).resolve()),
        "model_revision": provider["model_revision"], "namespace": f"{provider['cache_namespace']}:{dataset}:seed-{protocol['seed']}",
        "context_limit_tokens": provider["context_limit_tokens"], "answer_parser": provider["answer_parser"]}.items()}
    parts["payload"] = server["payload_raw"]
    return sha(opaque_object(parts))


def _purpose(value: Any, reg: dict) -> tuple[str, str, str] | None:
    if not isinstance(value, str):
        return None
    parts = value.split(":")
    if (len(parts) != 4 or parts[0] not in reg["arms"] or parts[1] not in reg["arms"][parts[0]]
            or parts[2] != parts[0] + "_" + parts[1]
            or parts[3] not in {"learning_and_validation", "test", "test_normal", "test_challenge"}):
        return None
    return parts[0], parts[1], parts[3]


def _training_views(value: Any):
    if isinstance(value, dict):
        if "_training_evidence" in value:
            yield value
        for child in value.values():
            yield from _training_views(child)
    elif isinstance(value, list):
        for child in value:
            yield from _training_views(child)


def _verify_train_inputs(origin: dict, workspace: Path, reg: dict, dataset: str, snap: Snapshot) -> None:
    from rsi.training_evidence import CORE, SCHEMA, TrainingEvidenceStore
    protocol = reg["protocols"][dataset]
    if (not origin["contract_present"] or (origin["role"] != "MCE meta-agent" and not origin["evidence_contract_present"])
            or origin["usage"]["prompt_tokens"] + reg["provider"]["max_output_tokens"]
            + (protocol["learning_dialogue_reserve_tokens"] if origin["role"] != "MCE meta-agent" else 0)
            > reg["provider"]["context_limit_tokens"]):
        raise AuditError("Training role contract/reserve mismatch")
    views = []
    for message in origin["train_messages"]:
        if message.get("role") == "user":
            try:
                value = json.loads(message["content"])
            except (ValueError, TypeError, KeyError):
                continue
            views.extend(_training_views(value))
    if origin["role"] != "MCE meta-agent" and not views:
        raise AuditError("Training role has no registered train view")
    allowed = set(str(item) for item in reg["task_ids"][dataset]["train"])
    for view in views:
        marker = view["_training_evidence"]
        rid = marker.get("record_id")
        if not isinstance(rid, str) or not SHA.fullmatch(rid):
            raise AuditError("Invalid train evidence identity")
        path = workspace / "training_evidence" / (rid + ".json")
        raw = snap.read(path)
        if raw is None:
            raise AuditError("Stable train source missing")
        source = load(raw)
        if (source.get("split") != "train" or str(source.get("id")) not in allowed
                or analysis.digest({"schema": SCHEMA, "raw": source}) != rid
                or marker.get("schema") != SCHEMA or marker.get("raw_sha256") != analysis.digest(source)
                or {key: view[key] for key in CORE if key in view} != {key: source[key] for key in CORE if key in source}):
            raise AuditError("Train view/source mismatch")
        # Verify the lossless code/step table and exact preview representation.
        codes, observations, steps = [], [], []
        for index, step in enumerate(source.get("trajectory", [])):
            code, observation = step.get("code", ""), step.get("observation", "")
            if code not in codes:
                codes.append(code)
            if observation not in observations:
                observations.append(observation)
            steps.append([step.get("steps", index + 1), step.get("done", False), codes.index(code), observations.index(observation)])
        if steps and (view.get("step_table") != steps or view.get("code_table") != codes
                      or view.get("observation_previews") != [text.encode()[:128].decode(errors="ignore") for text in observations]):
            raise AuditError("Train trajectory view mismatch")
    if len(origin["evidence_dialogue"]) > reg["protocols"][dataset]["max_evidence_reads_per_completion"]:
        raise AuditError("Evidence dialogue budget exceeded")
    store = TrainingEvidenceStore(workspace / "training_evidence", allowed_task_ids=allowed,
                                  page_bytes=reg["protocols"][dataset]["evidence_page_bytes"])
    permitted_ids = {view["_training_evidence"]["record_id"] for view in views}
    for entry in origin["evidence_dialogue"]:
        action, result = entry["request"], entry["result"]
        if action.get("record_id") not in permitted_ids:
            raise AuditError("Evidence outside this train role")
        if "error" not in result:
            if store.read(**{key: value for key, value in action.items() if key != "tool"}) != result:
                raise AuditError("Evidence page/source mismatch")


def audit(study: Path, *, final: bool = False, root: Path = ROOT) -> dict:
    study, root = Path(study).absolute(), Path(root).resolve()
    if not study.is_relative_to(root):
        raise AuditError("Study must be inside project")
    current = study
    while current != root:
        if current.is_symlink():
            raise AuditError("Symlink study refused")
        current = current.parent
    reg = analysis.registry(study)
    verification = analysis.require_completed(study, reg) if final else None
    cutoff_ns, ledger, db_meta = _ledger(study, reg)
    current_ledger = list(ledger)
    snap = Snapshot(study, cutoff_ns, final)
    provider = reg["provider"]
    manifest = extension_reporting.extension(study, reg)
    inheritance = extension_reporting.inherited_specs(study, manifest)
    parent_snap = None
    sources = [("current", study, reg, ledger, db_meta, snap, None)]
    parent_event_lines = {}
    if manifest:
        parent = Path(manifest["parent_study"])
        parent_reg = analysis.registry(parent)
        if analysis.digest(parent_reg) != manifest["parent_registry_digest"]:
            raise AuditError("Context-extension parent registry differs")
        # Verify external source bytes without decoding any server payloads.
        for name, expected in manifest.get("parent_evidence_sha256", {}).items():
            path = Path(name)
            if not path.is_absolute() or not path.is_relative_to(parent.parents[1]) or path.is_symlink():
                raise AuditError("Invalid external parent evidence reference")
            raw = path.read_bytes()
            if sha(raw) != expected:
                raise AuditError("External parent evidence SHA256 differs")
            snap.files["external_parent:" + str(path)] = {"sha256": expected, "bytes": len(raw), "kind": "external_whole_file"}
        _, parent_ledger, parent_db_meta = _ledger(parent, parent_reg)
        selected = [row for row in parent_ledger if extension_reporting.arm_for_purpose(row["request"].get("purpose")) in inheritance]
        selected_ids = {row["response"].get("provider_request_id") for row in selected if isinstance(row["response"], dict)}
        parent_snap = Snapshot(parent, cutoff_ns, True)
        sources.append(("inherited_parent", parent, parent_reg, selected, parent_db_meta, parent_snap, selected_ids))
        for arm, spec in inheritance.items():
            for name, bound in spec["inherited_files_sha256"].items():
                path = study / arm / name
                raw = snap.read(path, before_cutoff=False)
                prefix = raw[:bound["bytes"]] if raw is not None else b""
                if sha(prefix) != bound["sha256"] or len(prefix) != bound["bytes"]:
                    snap.issue("inherited_file_source_mismatch", path)
                if name == "completion_events.jsonl":
                    if prefix and not prefix.endswith(b"\n"):
                        raise AuditError("Inherited completion event prefix is not whole lines")
                    parent_event_lines[arm] = len([line for line in prefix.splitlines() if line.strip()])
                elif raw is None or len(raw) != bound["bytes"]:
                    snap.issue("inherited_immutable_file_changed", path)
    checks = {}
    reg_raw = snap.read(study / "registry.json", before_cutoff=False)
    snap.read(study / "registry_digest.json", before_cutoff=False)
    checks["registry_digest"] = bool(reg_raw) and analysis.digest(reg) == load(snap.read(study / "registry_digest.json", before_cutoff=False))["digest"]
    for name, expected in reg["implementation_hashes"].items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or relative.parts[0] not in {"src", "scripts", "vendor"}:
            raise AuditError("Invalid registered source path")
        path = study / "source_snapshot" / relative
        raw = snap.read(path, before_cutoff=False)
        if raw is None or sha(raw) != expected:
            snap.issue("registered_source_snapshot_mismatch", path)
    servers, origins, digest_sources = {}, defaultdict(list), defaultdict(list)
    ledger = []
    for source_name, source_study, source_reg, source_rows, source_db, source_snap, selected_ids in sources:
        source_provider = source_reg["provider"]
        prefix = "" if source_name == "current" else "inherited_parent_"
        identity_raw = source_snap.read(source_study / "server/server_identity.json", before_cutoff=False)
        identity = load(identity_raw) if identity_raw else {}
        checks[prefix + "server_identity"] = (all(identity.get(key) == source_provider.get(key) for key in (
            "model", "model_path", "model_revision", "context_limit_tokens", "max_output_tokens", "enable_thinking", "seed", "generation_protocol"))
            and identity.get("dtype") == "bfloat16" and identity.get("do_sample") is False
            and identity.get("max_requests") == source_reg["server_limits"]["max_requests"]
            and identity.get("max_generation_seconds") == source_reg["server_limits"]["generation_seconds"])
        checks[prefix + "ledger_limits"] = (source_db["backend"] == ["local_openai"] and len(source_db["limits"]) == 3
            and source_db["limits"][1] == "CNY" and source_db["limits"][2] == source_provider["max_requests"]
            and len(source_rows) <= source_provider["max_requests"] and source_db["holds"] == 0)
        for row in source_rows:
            row.update(_source=source_name, _provider=source_provider, _registry=source_reg)
        ledger.extend(source_rows)
        log_label = "server/generations.jsonl" if source_name == "current" else "external_parent:server/generations.jsonl"
        for number, raw in enumerate(source_snap.lines(source_study / "server/generations.jsonl"), 1):
            try:
                # Filter the immutable parent log by scalar request ID BEFORE
                # recognizing/decoding learning roles. Interrupted MCE is opaque.
                if selected_ids is not None and scalar(fields(raw), "request_id") not in selected_ids:
                    continue
                row = _server_row(raw)
                rid = row["request_id"]
                if not isinstance(rid, str) or not rid or rid in servers:
                    raise AuditError("Duplicate/missing generation request ID")
                row.update(_source=source_name, _provider=source_provider, _registry=source_reg)
                servers[rid] = row
                meta, usage = row["payload_metadata"], row["usage"]
                if (row["status"] != "complete" or row["path"] != "/v1/chat/completions" or row["response_id"] != rid
                        or row["actual_model"] != source_provider["model"] or row["finish_reason"] != "stop" or row["ended_with_eos"] is not True
                        or not usage_ok(usage) or meta["model"] != source_provider["model"]
                        or meta["max_tokens"] != source_provider["max_output_tokens"]
                        or usage["completion_tokens"] > meta["max_tokens"] or usage["prompt_tokens"] + meta["max_tokens"] > source_provider["context_limit_tokens"]
                        or meta["temperature"] != source_provider["temperature"] or meta["top_p"] != source_provider["top_p"]
                        or meta["seed"] != source_provider["seed"] or meta["stream"] is not False
                        or meta["chat_template_kwargs"] != {"enable_thinking": source_provider["enable_thinking"]}
                        or meta["generation_protocol"] != source_provider["generation_protocol"]
                        or type(row["generation_seconds"]) not in (int, float) or not math.isfinite(row["generation_seconds"])
                        or row["generation_seconds"] < 0):
                    raise AuditError("Generation metadata/usage/EOS mismatch")
                digest_sources[row["request_digest"]].append(row)
                if row["role"]:
                    origins[row["learner_request_hash"]].append(row)
            except (ValueError, KeyError, TypeError, IndexError):
                snap.issue("invalid_generation_record", log_label, line=number)
        for number, raw in enumerate(source_snap.lines(source_study / "server/errors.jsonl"), 1):
            try:
                row = fields(raw)
                if selected_ids is not None and scalar(row, "request_id") not in selected_ids:
                    continue
                snap.issue("server_error_record", log_label.replace("generations", "errors"), line=number, error_class=scalar(row, "error_class"))
            except (ValueError, KeyError, TypeError):
                snap.issue("invalid_server_error_record", log_label.replace("generations", "errors"), line=number)
    completed, by_key, by_rid = {}, defaultdict(list), {}
    tokens, statuses = Counter(), Counter()
    for row in ledger:
        statuses[row["status"]] += 1
        meta, out = row["request"], row["response"]
        provider, source_reg = row["_provider"], row["_registry"]
        purpose = _purpose(meta.get("purpose"), source_reg)
        if (purpose is None or any(meta.get(key) != provider.get(key) for key in (
                "backend", "model_path", "model_revision", "context_limit_tokens", "enable_thinking", "generation_protocol"))
                or meta.get("requested_model") != provider["model"] or meta.get("max_tokens") != provider["max_output_tokens"]
                or row["charged"] != 0 or row["reserved"] != 0):
            snap.issue("ledger_request_identity_or_cost", "usage.sqlite3", request_id=row["id"])
        by_key[row["cache_key"]].append(row)
        if row["status"] != "complete":
            if row["status"] == "reserved" and not final:
                snap.defer("reserved_request", "usage.sqlite3", request_id=row["id"])
            else:
                snap.issue("noncomplete_ledger_request", "usage.sqlite3", request_id=row["id"], status=row["status"])
            continue
        if not isinstance(out, dict):
            snap.issue("missing_ledger_response_metadata", "usage.sqlite3", request_id=row["id"])
            continue
        rid = out.get("provider_request_id")
        server = servers.get(rid)
        if rid in by_rid:
            snap.issue("duplicate_provider_request_id", "usage.sqlite3", request_id=row["id"])
        by_rid[rid] = row
        if (not server or not usage_ok(out.get("usage")) or out.get("usage") != server["usage"]
                or out.get("finish_reason") != "stop" or out.get("output_usable") is not True
                or out.get("parser_error") is not None or out.get("think_open_count") != 0 or out.get("think_close_count") != 0
                or out.get("actual_model") != provider["model"] or out.get("answer_parser") != provider["answer_parser"]
                or out.get("pricing_status") != "local_no_api_charge" or out.get("accounted_cost") != 0
                or not isinstance(out.get("raw_output_sha256"), str) or not SHA.fullmatch(out["raw_output_sha256"])
                or meta.get("prompt_tokens_checked") != out.get("usage", {}).get("prompt_tokens")
                or any(out.get(key) != value for key, value in meta.items())):
            snap.issue("ledger_generation_metadata_mismatch", "usage.sqlite3", request_id=row["id"], provider_request_id=rid)
            continue
        if server and server["_source"] != row["_source"]:
            snap.issue("ledger_generation_source_scope_mismatch", "usage.sqlite3", request_id=row["id"])
        if purpose and server and row["cache_key"] != _cache_key(server, provider, purpose[0], source_reg["protocols"][purpose[0]]):
            snap.issue("ledger_generation_cache_key_mismatch", "usage.sqlite3", request_id=row["id"])
        if server["role"] and out["raw_output_sha256"] != server["response_sha256"]:
            snap.issue("role_server_ledger_output_hash_mismatch", "usage.sqlite3", request_id=row["id"])
        completed[row["id"]] = row
        for key in TOKENS:
            tokens[key] += out["usage"][key]
    for rid, server in servers.items():
        if rid in by_rid:
            continue
        source_reg = server["_registry"]
        keys = {_cache_key(server, server["_provider"], dataset, source_reg["protocols"][dataset]) for dataset in source_reg["arms"]}
        try:
            created_ns = int(datetime.fromisoformat(server["created_at"]).timestamp() * 1e9)
        except (ValueError, TypeError):
            created_ns = 0
        if not final and (any(by_key[key] for key in keys) or created_ns >= cutoff_ns):
            snap.defer("generation_not_yet_completed_in_ledger_snapshot", "server/generations.jsonl", provider_request_id=rid)
        else:
            snap.issue("generation_without_ledger_origin", "server/generations.jsonl", provider_request_id=rid)
    provider = reg["provider"]
    arm_rows, uncached_consumers = [], Counter()
    valid_role_sources, bound_role_generations = defaultdict(list), set()
    for dataset, methods in reg["arms"].items():
        protocol = reg["protocols"][dataset]
        for method in methods:
            workspace = study / f"{dataset}_{method}"
            arm = {"dataset": dataset, "method": method, "events": 0, "cache_hits": 0, "uncached_events": 0,
                   "saved_role_responses": [], "logical_learner_calls": None, "generator_calls": None,
                   "evidence_reads": 0, "stable_training_records": Counter()}
            event_sources, event_identities = set(), set()
            event_path = workspace / "completion_events.jsonl"
            for number, raw in enumerate(snap.lines(event_path), 1):
                try:
                    event = load(raw)
                    if type(event.get("epoch_time")) not in (int, float) or not math.isfinite(event["epoch_time"]):
                        raise AuditError("Invalid completion time")
                    if not final and int(event["epoch_time"] * 1e9) > cutoff_ns:
                        snap.defer("event_newer_than_ledger_snapshot", event_path, line=number)
                        continue
                    expected_source = "inherited_parent" if number <= parent_event_lines.get(workspace.name, 0) else "current"
                    if workspace.name in inheritance and expected_source == "current" and (
                            not (study / "all_frozen.json").exists() or event.get("phase") not in reg["task_ids"][dataset]["test"]):
                        raise AuditError("Inherited selection may append only new final evaluations after global freeze")
                    parsed = _purpose(event.get("purpose"), reg)
                    if (parsed is None or parsed[:2] != (dataset, method) or parsed[2] != event.get("phase")
                            or type(event.get("cache_hit")) is not bool or not usage_ok(event.get("usage"))
                            or event.get("actual_model") != provider["model"]
                            or type(event.get("elapsed_seconds")) not in (int, float)
                            or not math.isfinite(event["elapsed_seconds"]) or event["elapsed_seconds"] < 0):
                        raise AuditError("Invalid completion metadata")
                    # Repeated inputs are legitimate cache reuse. Repeating the
                    # same arm/purpose/input/cache state at the SAME float event
                    # time is a duplicate event, not another logical invocation.
                    event_identity = (event["epoch_time"], event["purpose"], event.get("request_digest"), event["cache_hit"])
                    if event_identity in event_identities:
                        snap.issue("duplicate_completion_event", event_path, line=number)
                    event_identities.add(event_identity)
                    sources = []
                    for server in digest_sources.get(event.get("request_digest"), []):
                        source = by_rid.get(server["request_id"])
                        if (source and source["_source"] == expected_source and source["id"] in completed
                                and source["cache_key"] == _cache_key(server, server["_provider"], dataset, server["_registry"]["protocols"][dataset])
                                and event["usage"] == server["usage"] and source["created"] <= event["epoch_time"]
                                and (event["cache_hit"] or source["request"].get("purpose") == event["purpose"])):
                            sources.append(source)
                            event_sources.add((server["request_id"], event["request_digest"]))
                    if len(sources) != 1:
                        raise AuditError("No unique completion ledger/generation origin")
                    source = sources[0]
                    if not event["cache_hit"]:
                        uncached_consumers[source["id"]] += 1
                    arm["events"] += 1
                    arm["cache_hits" if event["cache_hit"] else "uncached_events"] += 1
                except (ValueError, KeyError, TypeError, IndexError):
                    snap.issue("completion_event_source_mismatch", event_path, line=number)
            access_path = workspace / "evidence_access.jsonl"
            access_hashes = set()
            for number, raw in enumerate(snap.lines(access_path), 1):
                try:
                    access = load(raw)
                    if not isinstance(access.get("request"), dict) or not isinstance(access.get("result"), dict):
                        raise AuditError("Invalid train evidence read")
                    access_hashes.add(analysis.digest(access))
                    arm["evidence_reads"] += 1
                except (ValueError, KeyError, TypeError):
                    snap.issue("invalid_evidence_access_record", access_path, line=number)
            if arm["evidence_reads"] > protocol["max_evidence_reads_total"]:
                snap.issue("evidence_read_budget_exceeded", access_path)
            result_path = workspace / "result.json"
            result_raw = snap.read(result_path)
            result_meta = fields(result_raw) if result_raw is not None else {}
            arm["selection_status"] = scalar(result_meta, "status", "unfinished")
            for pattern in ("epoch_*/item_*/record.json", "iteration_*/record.json"):
                for path in sorted((workspace / "learning").glob(pattern)):
                    raw = snap.read(path)
                    if raw is not None:
                        status = scalar(fields(raw), "status", "unknown")
                        arm["stable_training_records"][status] += 1
            role_paths = sorted({path for pattern in ROLE_PATTERNS for path in (workspace / "learning").glob(pattern)})
            for path in role_paths:
                raw = snap.read(path)
                if raw is None:
                    continue
                try:
                    saved = load(raw)
                    response = saved.get("response")
                    if not isinstance(response, str) or not isinstance(saved.get("request_hash"), str):
                        raise AuditError("Invalid saved learning response")
                    response_hash = sha(response.encode())
                    matches = [origin for origin in origins.get(saved["request_hash"], [])
                               if origin["response_sha256"] == response_hash
                               and (origin["request_id"], origin["request_digest"]) in event_sources]
                    if not matches:
                        raise AuditError("Saved role has no consumed generation origin")
                    expected_role = ("ACE Reflector" if path.name.startswith("reflector") else "ACE Curator" if path.name.startswith("curator")
                                     else "MCE meta-agent" if path.name == "meta_call.json" else "MCE base-agent")
                    for origin in matches:
                        if origin["role"] != expected_role:
                            raise AuditError("Saved role kind mismatch")
                        _verify_train_inputs(origin, workspace, origin["_registry"], dataset, snap)
                        if any(analysis.digest(entry) not in access_hashes for entry in origin["evidence_dialogue"]):
                            raise AuditError("Evidence dialogue has no saved access record")
                    item = {"path": snap.relative(path), "sha256": sha(raw), "request_hash": saved["request_hash"],
                            "response_sha256": response_hash, "role": expected_role,
                            "provider_request_ids": sorted({origin["request_id"] for origin in matches}),
                            "evidence_followup_count": max(len(origin["evidence_dialogue"]) for origin in matches)}
                    arm["saved_role_responses"].append(item)
                    valid_role_sources[expected_role].append(item)
                    bound_role_generations.update(item["provider_request_ids"])
                except (ValueError, KeyError, TypeError, IndexError):
                    snap.issue("saved_role_origin_or_train_source_mismatch", path)
            completed_learner = method != "baseline" and arm["selection_status"] == "complete"
            if completed_learner and not role_paths:
                # A completed formal ACE/MCE learner makes at least one role
                # call even when the selected artifact remains the empty baseline.
                snap.issue("completed_learner_role_evidence_missing", str(workspace.name))
            calls_path = workspace / "learning/calls.json"
            calls_raw = snap.read(calls_path)
            if calls_raw is not None:
                calls = load(calls_raw)
                logical = calls.get("llm_calls", calls.get("attempted_calls"))
                arm["logical_learner_calls"], arm["generator_calls"] = logical, calls.get("generator_calls")
                if type(logical) is not int or not 0 <= logical <= protocol["max_learning_calls"] or len(role_paths) > logical:
                    snap.issue("learner_call_budget_or_saved_count_mismatch", calls_path)
                elif logical > len(role_paths):
                    if final or arm["selection_status"] == "complete":
                        snap.issue("unmaterialized_learner_attempts", calls_path, attempts=logical - len(role_paths))
                    else:
                        snap.defer("unmaterialized_learner_attempts", calls_path, attempts=logical - len(role_paths))
                if method.startswith("ace") and (type(calls.get("generator_calls")) is not int
                        or not 0 <= calls["generator_calls"] <= protocol["ace_epochs"] * len(reg["task_ids"][dataset]["train"])):
                    snap.issue("ace_generator_call_budget_mismatch", calls_path)
            elif completed_learner:
                snap.issue("completed_learner_counts_missing", calls_path)
            elif role_paths:
                snap.defer("learner_counts_unavailable_at_snapshot", calls_path)
            if method == "baseline" and role_paths:
                snap.issue("baseline_has_learning_role_responses", str(workspace.name))
            arm["stable_training_records"] = dict(arm["stable_training_records"])
            arm_rows.append(arm)
    for rid, server in servers.items():
        if server["role"] and not server["response_is_evidence_request"] and rid not in bound_role_generations:
            if final:
                snap.issue("learner_generation_has_no_saved_role_response", "server/generations.jsonl", provider_request_id=rid)
            else:
                snap.defer("learner_generation_not_yet_bound_to_saved_response", "server/generations.jsonl", provider_request_id=rid)
    for request_id, row in completed.items():
        count = uncached_consumers[request_id]
        if count != 1:
            if count == 0 and not final:
                snap.defer("completed_request_event_not_in_snapshot", "usage.sqlite3", request_id=request_id)
            else:
                snap.issue("uncached_completion_event_bijection", "usage.sqlite3", request_id=request_id, count=count)
    for key, value in checks.items():
        if not value:
            snap.issue(key + "_failed", "registry/server/ledger")
    if sum(server["_source"] == "current" for server in servers.values()) > reg["server_limits"]["max_requests"]:
        snap.issue("server_request_budget_exceeded", "server/generations.jsonl")
    if parent_snap is not None:
        for name, entry in parent_snap.files.items():
            snap.files["external_parent:" + str(parent_snap.study / name)] = entry
        snap.errors.extend({**issue, "path": "external_parent:" + issue["path"]} for issue in parent_snap.errors)
        snap.pending.extend({**issue, "path": "external_parent:" + issue["path"]} for issue in parent_snap.pending)
    if final and snap.pending:
        snap.issue("final_audit_has_pending_evidence", "snapshot", pending_count=len(snap.pending))
    return {"schema": "local-formal-execution-audit-v1", "study": study.name,
            "registry_digest": analysis.digest(reg), "generated_utc": datetime.now(timezone.utc).isoformat(),
            "mode": "final" if final else "draft", "status": "final_verified" if final and not snap.errors else "final_rejected" if final else "inconsistent_draft" if snap.errors else "in_progress_draft",
            "passed": final and not snap.errors and not snap.pending, "observed_consistent": not snap.errors,
            "identity_verification": verification, "ledger_snapshot_utc": datetime.fromtimestamp(cutoff_ns / 1e9, timezone.utc).isoformat(),
            "checks": checks, "failures": snap.errors, "pending": snap.pending,
            "ledger": {**db_meta, "requests": len(ledger), "statuses": dict(statuses), "completed_usage": dict(tokens),
                       "current_study_requests": len(current_ledger), "inherited_source_requests": len(ledger) - len(current_ledger),
                       "scope": "Current ledger plus only the two inherited selections; discarded parent MCE is accounted separately" if manifest else "Current study ledger"},
            **({"cumulative_accounting": extension_reporting.cumulative_accounting(study, reg, manifest=manifest)} if manifest else {}),
            **({"context_extension": {"manifest": reg["context_extension"],
                                       "scientific_change": manifest.get("scientific_change"),
                                       "parent_registry_digest": manifest["parent_registry_digest"],
                                       "inherited_arms": sorted(inheritance)}} if manifest else {}),
            "server": {"complete_records": len(servers), "learner_generation_records": sum(row["role"] is not None for row in servers.values())},
            "saved_roles": {role: len(values) for role, values in valid_role_sources.items()}, "arms": arm_rows,
            "evidence_sha256": snap.files, "auditor_sha256": sha(Path(__file__).read_bytes()),
            "scope": "Read-only accounting, generation metadata and saved train-learning response/source consistency. Solver prompts/answers and val/test text are not decoded or used; no inference or retriever execution.",
            "limitations": ["This structural execution audit is not a semantic/source-completeness review or an MCE history/selection replay.",
                            "EOS and token usage are cross-checked recorded metadata, not independently reconstructed tokenizer/GPU observations.",
                            "Solver output SHA equality is not recomputed because solver answer text remains opaque; exact response hashes are checked for train-learning roles only.",
                            "Drafts defer in-flight/newer snapshots and are never final passes. Completion events count successful requests, not learner invocations; cache reuse is not a new generation.",
                            "No audit of saved files can prove that every possible filesystem read was absent."]}


def markdown(report: dict) -> str:
    lines = ["# 本地正式实验执行一致性审计", "", f"研究：`{report['study']}`；模式：`{report['mode']}`；状态：`{report['status']}`。",
             f"registry SHA256：`{report['registry_digest']}`。", "", "仅核对生成元数据、账本、训练学习角色响应与来源；不等同语义审查或MCE选择链重放。",
             f"账本请求 {report['ledger']['requests']}；状态 {report['ledger']['statuses']}；生成记录 {report['server']['complete_records']}。",
             f"失败项 {len(report['failures'])}；待稳定/在途项 {len(report['pending'])}；最终通过 {report['passed']}。", "",
             "| 数据集/方法 | 选择状态 | completion事件 | 缓存命中 | 实际请求事件 | 保存角色响应 | 学习器调用 | train记录状态 |", "|---|---|---:|---:|---:|---:|---:|---|"]
    for arm in report["arms"]:
        lines.append(f"| {arm['dataset']}/{arm['method']} | {arm['selection_status']} | {arm['events']} | {arm['cache_hits']} | {arm['uncached_events']} | {len(arm['saved_role_responses'])} | {arm['logical_learner_calls']} | {arm['stable_training_records']} |")
    if report.get("cumulative_accounting"):
        costs = report["cumulative_accounting"]
        lines += ["", f"来源审计范围：本轮账本{report['ledger']['current_study_requests']}行＋继承两组来源{report['ledger']['inherited_source_requests']}行；父轮中断MCE不导入本轮角色/事件审计。",
                  f"累计支出：父轮{costs['parent_total']['actual_generations']}次（继承{costs['inherited_selections']['actual_generations']}；废弃尝试{costs['discarded_parent_attempt']['actual_generations']}）＋工程probe{costs['engineering_probe']['actual_generations']}＋本轮{costs['new_study']['actual_generations']}＝{costs['cumulative']['actual_generations']}次。继承是父轮子集，不重复累计；失败/不可用probe仍计实际消耗。",
                  "登记的科学变更声明：" + str(report["context_extension"].get("scientific_change"))]
    lines += ["", "失败与待稳定项、逐响应来源、完整文件/日志前缀SHA见同名JSON。", "", *["- " + item for item in report["limitations"]], ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--output", required=True, type=Path, help="New report JSON; adjacent Markdown is also written")
    args = parser.parse_args()
    output = args.output.absolute()
    narrative = output.with_suffix(".md")
    if output.suffix != ".json" or output.exists() or narrative.exists() or output.resolve().is_relative_to(args.study.resolve()):
        raise AuditError("Use a new JSON report outside the immutable study")
    report = audit(args.study, final=args.final)
    output.parent.mkdir(parents=True, exist_ok=True)
    for path, raw in ((output, json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False).encode() + b"\n"), (narrative, markdown(report).encode())):
        with path.open("xb") as stream:
            stream.write(raw)
    print(json.dumps({key: report[key] for key in ("study", "mode", "status", "passed", "observed_consistent")}, ensure_ascii=False))
    print(json.dumps({"failures": len(report["failures"]), "pending": len(report["pending"]), "report": str(output)}, ensure_ascii=False))
    if report["failures"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
