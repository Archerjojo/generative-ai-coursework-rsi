"""Compact exact supervision plus bounded access to immutable training evidence.

Repeated code is represented by table indices, not summarized. Observation
previews are explicitly incomplete; only a paged read returns the full source.
The store has no dataset loader, arbitrary path, shell, or network interface.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

from .io import atomic_json, digest, read_json

SCHEMA = "training-evidence-v1"
CORE = ("id", "task_id", "split", "query", "reference_solution", "report",
        "score", "success", "steps", "context_digest", "label", "prediction",
        "format_error", "reasoning", "bullet_feedback")
READ_FIELDS = frozenset(CORE) | {"code", "observation"}


class EvidenceError(ValueError):
    pass


class TrainingEvidenceStore:
    def __init__(self, directory: Path, *, allowed_task_ids, page_bytes=4096,
                 preview_bytes=128):
        if type(page_bytes) is not int or not 4 <= page_bytes <= 8192:
            raise EvidenceError("Page size must be between 4 and 8192 bytes")
        if type(preview_bytes) is not int or not 0 <= preview_bytes <= 512:
            raise EvidenceError("Invalid preview size")
        self.directory = Path(directory)
        self.allowed_task_ids = frozenset(str(v) for v in allowed_task_ids)
        self.page_bytes, self.preview_bytes = page_bytes, preview_bytes

    def _validate(self, row):
        if not isinstance(row, dict) or row.get("split") != "train":
            raise PermissionError("Only explicit train evidence is permitted")
        if not isinstance(row.get("id"), str) or not row["id"]:
            raise EvidenceError("A nonempty training record ID is required")
        if row["id"] not in self.allowed_task_ids:
            raise PermissionError("Unregistered training task")
        if "trajectory" in row and "label" not in row:
            required = ("task_id", "query", "reference_solution", "report", "score",
                        "success", "steps", "context_digest", "trajectory")
            if any(key not in row for key in required):
                raise EvidenceError("AppWorld critical supervision missing")
            if any(not isinstance(row[key], str) or not row[key]
                   for key in ("task_id", "query", "reference_solution", "context_digest")):
                raise EvidenceError("AppWorld task, query, reference and context digest must be nonempty text")
            if not isinstance(row["report"], str) or not row["report"]:
                raise EvidenceError("AppWorld report must be nonempty complete text")
            if type(row["success"]) is not bool:
                raise EvidenceError("AppWorld success must be boolean")
            if (type(row["score"]) not in (int, float)
                    or not math.isfinite(row["score"]) or not 0 <= row["score"] <= 1):
                raise EvidenceError("AppWorld score must be a finite value between zero and one")
            if type(row["steps"]) is not int or row["steps"] < 0:
                raise EvidenceError("AppWorld step count must be a nonnegative integer")
            if (len(row["context_digest"]) != 64
                    or any(char not in "0123456789abcdef" for char in row["context_digest"])):
                raise EvidenceError("AppWorld context digest must be a lowercase SHA-256")
            trajectory = row["trajectory"]
            if (not isinstance(trajectory, list) or len(trajectory) != row["steps"]
                    or any(not isinstance(step, dict) for step in trajectory)):
                raise EvidenceError("AppWorld trajectory must contain every recorded step")
            for step in trajectory:
                if (type(step.get("steps")) is not int or type(step.get("done")) is not bool
                        or not isinstance(step.get("code"), str)
                        or not isinstance(step.get("observation"), str)):
                    raise EvidenceError("Every AppWorld step needs complete code and observation text")
        elif "label" in row and "trajectory" not in row:
            required = ("query", "label", "prediction", "score", "format_error")
            if any(key not in row for key in required):
                raise EvidenceError("FiNER critical supervision missing")
            if any(not isinstance(row[key], str) or not row[key]
                   for key in ("query", "label")):
                raise EvidenceError("FiNER query and label must be nonempty text")
            if not isinstance(row["prediction"], str) or type(row["format_error"]) is not bool:
                raise EvidenceError("FiNER prediction and format status have invalid types")
            if not row["prediction"] and not row["format_error"]:
                raise EvidenceError("A valid FiNER response cannot have an empty prediction")
            if (type(row["score"]) not in (int, float)
                    or not math.isfinite(row["score"]) or not 0 <= row["score"] <= 1):
                raise EvidenceError("FiNER score must be a finite value between zero and one")
        else:
            raise EvidenceError("Unsupported training evidence schema")

    def register(self, rollout: Mapping[str, Any]) -> dict:
        row = json.loads(json.dumps(dict(rollout), ensure_ascii=False, allow_nan=False))
        self._validate(row)
        record_id = digest({"schema": SCHEMA, "raw": row})
        path = self.directory / (record_id + ".json")
        if path.exists():
            if read_json(path) != row:
                raise EvidenceError("Immutable evidence mismatch")
        else:
            atomic_json(path, row)
        view = {k: copy.deepcopy(row[k]) for k in CORE if k in row}
        codes, observations, steps = [], [], []
        for index, step in enumerate(row.get("trajectory", [])):
            code, obs = step.get("code", ""), step.get("observation", "")
            if not isinstance(code, str) or not isinstance(obs, str):
                raise EvidenceError("Code and observation must be strings")
            if code not in codes:
                codes.append(code)
            if obs not in observations:
                observations.append(obs)
            steps.append([step.get("steps", index + 1), step.get("done", False),
                          codes.index(code), observations.index(obs)])
        if steps:
            view["code_table"] = codes
            view["step_table"] = steps
            view["observation_previews"] = [
                text.encode("utf-8")[:self.preview_bytes].decode("utf-8", errors="ignore")
                for text in observations]
        view["_training_evidence"] = {
            "schema": SCHEMA, "record_id": record_id,
            "raw_sha256": digest(row), "step_columns": ["step", "done", "code_index", "observation_index"],
            "critical_fields_complete": True, "all_step_code_complete": True,
            "observation_previews_complete": all(len(t.encode()) <= self.preview_bytes for t in observations),
            "observation_bytes": [len(t.encode()) for t in observations],
            "read": "Use field=observation or code with zero-based trajectory step; offsets count UTF-8 bytes.",
            "page_bytes": self.page_bytes,
        }
        return view

    def _load(self, record_id: str):
        if not isinstance(record_id, str) or len(record_id) != 64 or any(c not in "0123456789abcdef" for c in record_id):
            raise PermissionError("Unknown evidence ID")
        path = self.directory / (record_id + ".json")
        if not path.is_file() or path.is_symlink():
            raise PermissionError("Unknown evidence ID")
        row = read_json(path)
        self._validate(row)
        if digest({"schema": SCHEMA, "raw": row}) != record_id:
            raise EvidenceError("Evidence digest mismatch")
        return row

    def read(self, record_id, field, *, step=None, offset=0, length=None):
        if not isinstance(field, str) or field not in READ_FIELDS:
            raise PermissionError("Unsupported evidence field")
        if type(offset) is not int or offset < 0:
            raise EvidenceError("Offset must be a nonnegative byte offset")
        length = self.page_bytes if length is None else length
        if type(length) is not int or not 4 <= length <= self.page_bytes:
            raise EvidenceError("Read length exceeds page budget")
        row = self._load(record_id)
        if field in {"code", "observation"}:
            if type(step) is not int or not 0 <= step < len(row.get("trajectory", [])):
                raise EvidenceError("Invalid zero-based trajectory step")
            value = row["trajectory"][step].get(field, "")
        else:
            if step is not None or field not in row:
                raise EvidenceError("Missing evidence field or unexpected step")
            value = row[field]
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
        raw = text.encode("utf-8")
        if offset > len(raw):
            raise EvidenceError("Offset beyond evidence")
        try:
            raw[:offset].decode("utf-8")
        except UnicodeDecodeError:
            raise EvidenceError("Offset splits a UTF-8 character") from None
        page = raw[offset:offset+length].decode("utf-8", errors="ignore")
        end = offset + len(page.encode("utf-8"))
        return {"record_id": record_id, "field": field, "step": step,
                "sha256": hashlib.sha256(raw).hexdigest(), "total_bytes": len(raw),
                "offset": offset, "next_offset": end, "eof": end == len(raw), "text": page}


def evidence_ids(messages):
    """Only markers in caller payloads grant access, never model-emitted IDs."""
    found = set()
    def walk(value):
        if isinstance(value, dict):
            marker = value.get("_training_evidence", {})
            if isinstance(marker, dict) and marker.get("schema") == SCHEMA:
                found.add(marker.get("record_id"))
            for child in value.values():
                walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)
    for message in messages:
        if message.get("role") != "user":
            continue
        try:
            walk(json.loads(message["content"]))
        except (ValueError, TypeError, KeyError):
            continue
    return found
