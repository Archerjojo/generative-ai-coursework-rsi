"""Deterministic, bounded training feedback; raw evaluator episodes stay separate.

The limit counts UTF-8 bytes of the JSON form used by the ACE/MCE learners
(`ensure_ascii=False`, sorted keys, ordinary JSON separators). Every retained
trajectory step has code and observation head/tail excerpts. Losses are marked
both in the text and in metadata; evaluator trackers and duplicate assistant
text do not enter the learning view. This module performs no I/O or model calls.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
from typing import Any


DEFAULT_MAX_BYTES = 64 * 1024
_TOP_FIELDS = frozenset({
    "id", "task_id", "query", "score", "success", "steps", "context_digest",
    "reference_solution", "report", "split",
})
_STEP_FIELDS = frozenset({"code", "observation", "done", "steps"})
_TOP_TEXT_CAPS = {"query": 8192, "reference_solution": 12288, "report": 8192}
_STEP_TEXT_CAPS = {"code": 2048, "observation": 1536}


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False,
                      default=lambda item: dict(item) if isinstance(item, Mapping)
                      else _unsupported(item))


def _unsupported(value: Any) -> Any:
    raise TypeError("Training feedback must contain JSON values: " + type(value).__name__)


def serialized_size(value: Any) -> int:
    """Count the actual JSON UTF-8 bytes, including escaping and separators."""
    return len(_json(value).encode("utf-8"))


def _remove_trackers(value: Any) -> tuple[Any, int]:
    if isinstance(value, dict):
        output, count = {}, 0
        for key, item in value.items():
            if key == "tracker":
                count += 1
                continue
            output[key], nested = _remove_trackers(item)
            count += nested
        return output, count
    if isinstance(value, list):
        output, count = [], 0
        for item in value:
            clean, nested = _remove_trackers(item)
            output.append(clean)
            count += nested
        return output, count
    return value, 0


@dataclass(frozen=True)
class _Field:
    path: tuple[str | int, ...]
    value: Any
    text: str
    raw: bytes
    original_json_bytes: int
    cap: int


def _field(path: tuple[str | int, ...], value: Any, cap: int) -> _Field:
    text = value if isinstance(value, str) else _json(value)
    return _Field(path, value, text, text.encode("utf-8"), serialized_size(value), cap)


def _excerpt(field: _Field, budget: int) -> tuple[Any, dict[str, Any] | None]:
    # Keeping small values intact avoids replacing a tiny fact with larger
    # omission bookkeeping. The final whole-object check remains authoritative.
    if field.original_json_bytes <= budget or len(field.raw) <= 96:
        return field.value, None

    def build(keep: int) -> tuple[str, int, int, int]:
        head_limit, tail_limit = keep // 2, keep - keep // 2
        head = field.raw[:head_limit].decode("utf-8", errors="ignore")
        tail = field.raw[-tail_limit:].decode("utf-8", errors="ignore") if tail_limit else ""
        head_bytes, tail_bytes = len(head.encode("utf-8")), len(tail.encode("utf-8"))
        omitted = len(field.raw) - head_bytes - tail_bytes
        marker = f"\n[OMITTED {omitted} UTF-8 BYTES]\n"
        return head + marker + tail, head_bytes, tail_bytes, omitted

    # The zero-content marker is the minimum representation even if a tiny
    # advisory field budget cannot fit it. The caller verifies the total cap.
    selected = build(0)
    low, high = 0, min(len(field.raw) - 1, max(0, budget))
    while low <= high:
        middle = (low + high) // 2
        candidate = build(middle)
        if serialized_size(candidate[0]) <= budget:
            selected, low = candidate, middle + 1
        else:
            high = middle - 1
    text, head_bytes, tail_bytes, omitted = selected
    return text, {
        "path": "/".join(map(str, field.path)),
        "original_utf8_bytes": len(field.raw), "kept_head_bytes": head_bytes,
        "kept_tail_bytes": tail_bytes, "omitted_utf8_bytes": omitted,
        "representation": "text_head_tail" if isinstance(field.value, str) else "json_text_head_tail",
    }


def compact_training_rollout(rollout: Mapping[str, Any], *,
                             max_bytes: int = DEFAULT_MAX_BYTES) -> dict[str, Any]:
    """Return a lossy JSON feedback view bounded by ``max_bytes``.

    Scores/identifiers and every trajectory step are retained; long query,
    reference, report, code and observation values get explicit head/tail
    excerpts. Small structured reports retain their JSON type; a large one
    becomes a marked JSON-text excerpt. Unknown top-level/step fields are
    recorded as removed. The input is never mutated or aliased by the result.

    Raises ValueError rather than silently dropping steps or identifiers when
    an exceptionally small cap cannot hold the required structure/metadata.
    Call only after the evaluator has enforced the training-split boundary.
    """
    if not isinstance(rollout, Mapping):
        raise TypeError("Training rollout must be a mapping")
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0:
        raise ValueError("max_bytes must be a positive integer")
    if rollout.get("split") in {"val", "dev", "test", "test_normal", "test_challenge"}:
        raise PermissionError("Only training feedback may be compacted for learning")

    original = _json(rollout).encode("utf-8")
    source, tracker_count = _remove_trackers(json.loads(original))
    trajectory = source.get("trajectory", [])
    if not isinstance(trajectory, list) or any(not isinstance(step, dict) for step in trajectory):
        raise TypeError("Trajectory must be a list of step mappings")

    base = {key: value for key, value in source.items() if key in _TOP_FIELDS}
    steps, removed_step_fields, fields = [], set(), []
    for key, cap in _TOP_TEXT_CAPS.items():
        if key in base:
            fields.append(_field((key,), base[key], cap))
    for index, step in enumerate(trajectory):
        if any(not isinstance(step.get(key, ""), str) for key in _STEP_TEXT_CAPS):
            raise TypeError("Trajectory code and observation must be strings")
        clean = {key: value for key, value in step.items() if key in _STEP_FIELDS}
        clean.setdefault("steps", index + 1)
        clean.setdefault("code", "")
        clean.setdefault("observation", "")
        steps.append(clean)
        removed_step_fields.update(set(step) - _STEP_FIELDS)
        for key, cap in _STEP_TEXT_CAPS.items():
            fields.append(_field(("trajectory", index, key), clean[key], cap))
    if "trajectory" in source:
        base["trajectory"] = steps

    metadata = {
        "schema_version": 1, "max_bytes": max_bytes, "source_json_utf8_bytes": len(original),
        "source_sha256": hashlib.sha256(original).hexdigest(),
        "removed_fields": sorted(set(rollout) - _TOP_FIELDS - {"trajectory"}),
        "removed_step_fields": sorted(removed_step_fields),
        "removed_tracker_fields": tracker_count, "trajectory_steps_retained": len(steps),
    }

    def render(scale: int) -> dict[str, Any]:
        # Clone containers so intermediate candidates and the final view never
        # mutate the source, a previous candidate or a nested feedback object.
        view = json.loads(_json(base))
        omissions = []
        for field in fields:
            value, omission = _excerpt(field, field.cap * scale // 1000)
            target = view
            for key in field.path[:-1]:
                target = target[key]
            target[field.path[-1]] = json.loads(_json(value))
            if omission is not None:
                omissions.append(omission)
        view["_training_view"] = {**metadata, "truncated_fields": omissions}
        return view

    largest = render(1000)
    if serialized_size(largest) <= max_bytes:
        return largest
    best = render(0)
    if serialized_size(best) > max_bytes:
        raise ValueError("max_bytes cannot hold rollout identifiers, all steps and explicit omission metadata")
    low, high = 1, 999
    while low <= high:
        middle = (low + high) // 2
        candidate = render(middle)
        if serialized_size(candidate) <= max_bytes:
            best, low = candidate, middle + 1
        else:
            high = middle - 1
    # Omission metadata can change at field thresholds; only measured fitting
    # candidates are retained, so the guarantee does not depend on monotonicity.
    if serialized_size(best) > max_bytes:
        raise AssertionError("Internal training-view byte bound failed")
    return best
