"""Explicit, bounded train-only feedback views for the local-model study.

FiNER solver messages repeat the fixed task background and the response repeats
the parsed prediction. Neither copy is useful to the context engineer. The raw
evaluator output remains the evidence; this module produces a separate, marked
view and never changes evaluator records or the paid-provider study.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import json
from typing import Any

from .training_view import compact_training_rollout, serialized_size


_FINER_FIELDS = frozenset({
    "id", "query", "label", "split", "reasoning", "prediction", "format_error",
    "score", "bullet_feedback",
})


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _train(rollout: Mapping[str, Any]) -> None:
    if not isinstance(rollout, Mapping):
        raise TypeError("Training rollout must be a mapping")
    if rollout.get("split") != "train":
        raise PermissionError("Local learning feedback requires an explicit train split")


def _bound(value: int, name: str) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(name + " must be a positive integer")


def _excerpt(text: str, budget: int) -> tuple[str, dict[str, int] | None]:
    """Keep intact strings or UTF-8 head/tail excerpts with visible loss."""
    raw = text.encode("utf-8")
    if serialized_size(text) <= budget:
        return text, None

    def build(keep: int):
        head = raw[:keep // 2].decode("utf-8", errors="ignore")
        tail_limit = keep - keep // 2
        tail = raw[-tail_limit:].decode("utf-8", errors="ignore") if tail_limit else ""
        head_bytes, tail_bytes = len(head.encode("utf-8")), len(tail.encode("utf-8"))
        omitted = len(raw) - head_bytes - tail_bytes
        return head + f"\n[OMITTED {omitted} UTF-8 BYTES]\n" + tail, {
            "original_utf8_bytes": len(raw), "kept_head_bytes": head_bytes,
            "kept_tail_bytes": tail_bytes, "omitted_utf8_bytes": omitted,
        }

    best = build(0)
    low, high = 0, len(raw) - 1
    while low <= high:
        middle = (low + high) // 2
        candidate = build(middle)
        if serialized_size(candidate[0]) <= budget:
            best, low = candidate, middle + 1
        else:
            high = middle - 1
    return best


def compact_finer_rollout(rollout: Mapping[str, Any], *, max_bytes: int = 4096) -> dict[str, Any]:
    """Keep supervised facts, remove duplicate prompts/output, mark text losses.

    Labels, predictions, scores, format errors and IDs are never shortened.
    Only long query/reasoning text may become explicit head/tail excerpts.
    The serialized JSON byte bound includes all omission/provenance metadata.
    An impossible bound raises instead of dropping a training example or label.
    """
    _train(rollout)
    _bound(max_bytes, "max_bytes")
    source = _json(dict(rollout)).encode("utf-8")
    clean = json.loads(source)
    for name in ("query", "reasoning"):
        if name in clean and not isinstance(clean[name], str):
            raise TypeError("FiNER " + name + " must be a string")
    base = {name: value for name, value in clean.items() if name in _FINER_FIELDS}
    metadata = {
        "schema_version": 1, "kind": "local_finer_feedback",
        "max_bytes": max_bytes, "source_json_utf8_bytes": len(source),
        "source_sha256": hashlib.sha256(source).hexdigest(),
        "removed_fields": sorted(set(clean) - _FINER_FIELDS),
    }

    def render(budget: int) -> dict[str, Any]:
        view = json.loads(_json(base))
        omissions = []
        for name in ("query", "reasoning"):
            if name not in view:
                continue
            # Queries get first claim on detail; reasoning is often verbose.
            cap = min(budget * 2, 4096) if name == "query" else budget
            view[name], omission = _excerpt(base[name], cap)
            if omission is not None:
                omissions.append({"path": name, **omission})
        view["_training_view"] = {**metadata, "truncated_fields": omissions}
        return view

    complete = render(max_bytes)
    if serialized_size(complete) <= max_bytes:
        return complete
    best = render(0)
    if serialized_size(best) > max_bytes:
        raise ValueError("max_bytes cannot hold FiNER facts and explicit omission metadata")
    low, high = 1, max_bytes
    while low <= high:
        middle = (low + high) // 2
        candidate = render(middle)
        if serialized_size(candidate) <= max_bytes:
            best, low = candidate, middle + 1
        else:
            high = middle - 1
    return best


def compact_learning_rollouts(rollouts: Sequence[Mapping[str, Any]], *, dataset: str,
                              max_bytes: int, per_rollout_bytes: int | None = None) -> list[dict[str, Any]]:
    """Bound the whole MCE feedback list while retaining every training example.

    Each record gets the same deterministic byte allowance (bounded by the
    optional per-record cap). The JSON list overhead is included. This is a
    feedback budget only: the local client still checks the complete prompt's
    exact tokenizer count before inference.
    """
    _bound(max_bytes, "max_bytes")
    if per_rollout_bytes is not None:
        _bound(per_rollout_bytes, "per_rollout_bytes")
    if dataset not in {"finer", "appworld"}:
        raise ValueError("Unsupported local feedback dataset")
    if not isinstance(rollouts, Sequence) or isinstance(rollouts, (str, bytes)):
        raise TypeError("Training rollouts must be a sequence")
    for rollout in rollouts:
        _train(rollout)
    if not rollouts:
        if max_bytes < 2:
            raise ValueError("max_bytes cannot hold an empty feedback list")
        return []
    allowance = (max_bytes - 2 - 2 * (len(rollouts) - 1)) // len(rollouts)
    if per_rollout_bytes is not None:
        allowance = min(allowance, per_rollout_bytes)
    if allowance <= 0:
        raise ValueError("max_bytes cannot hold all training rollouts")
    result = [compact_local_rollout(rollout, dataset, max_bytes=allowance) for rollout in rollouts]
    if serialized_size(result) > max_bytes:
        raise AssertionError("Local feedback collection exceeded byte bound")
    return result


def compact_local_rollout(rollout: Mapping[str, Any], dataset: str,
                          max_bytes: int = 8192) -> dict[str, Any]:
    """Versioned optimizer view; raw evidence remains in separate run artifacts.

    AppWorld keeps every step and marks every shortened text field, using
    compact omission counts so forty-step traces can fit an 8 KiB view.
    """
    _train(rollout)
    _bound(max_bytes, "max_bytes")
    if dataset == "finer":
        return compact_finer_rollout(rollout, max_bytes=max_bytes)
    if dataset != "appworld":
        raise ValueError("Unsupported local feedback dataset")
    source = _json(dict(rollout)).encode()
    clean = json.loads(source)
    keep = {"id", "task_id", "query", "score", "success", "steps", "split",
            "context_digest", "reference_solution", "report"}
    base = {k: v for k, v in clean.items() if k in keep}
    fields = []
    for k in ("query", "reference_solution", "report"):
        if k in base:
            if not isinstance(base[k], str):
                base[k] = _json(base[k])
            fields.append((k, base[k], 2048 if k != "reference_solution" else 3072))
    steps = clean.get("trajectory", [])
    if not isinstance(steps, list):
        raise TypeError("Trajectory must be a list")
    base["trajectory"] = []
    removed_step_fields = set()
    for i, step in enumerate(steps):
        if not isinstance(step, dict):
            raise TypeError("Trajectory step must be an object")
        if any(not isinstance(step.get(k, ""), str) for k in ("code", "observation")):
            raise TypeError("Code/observation must be strings")
        kept = {k: step[k] for k in ("steps", "done", "code", "observation") if k in step}
        kept.setdefault("steps", i + 1)
        kept.setdefault("code", "")
        kept.setdefault("observation", "")
        base["trajectory"].append(kept)
        removed_step_fields.update(set(step) - set(kept))
        for k in ("code", "observation"):
            fields.append((f"trajectory/{i}/{k}", kept[k], 512 if k == "code" else 384))
    metadata = {"version": "local-train-view-v1", "max_bytes": max_bytes,
        "source_bytes": len(source), "source_sha256": hashlib.sha256(source).hexdigest(),
        "removed_fields": sorted(set(clean) - keep - {"trajectory"}),
        "removed_step_fields": sorted(removed_step_fields), "retained_steps": len(steps),
        "omissions_format": "[field_path,omitted_utf8_bytes]"}

    def render(scale):
        result = json.loads(_json(base))
        omissions = []
        for path, text, cap in fields:
            excerpt, omitted = _excerpt(text, cap * scale // 1000)
            parts = path.split("/")
            if len(parts) == 1:
                result[path] = excerpt
            else:
                result["trajectory"][int(parts[1])][parts[2]] = excerpt
            if omitted:
                omissions.append([path, omitted["omitted_utf8_bytes"]])
        result["_training_view"] = {**metadata, "omissions": omissions}
        return result

    best = render(0)
    if serialized_size(best) > max_bytes:
        raise ValueError("Training view cannot hold all steps and omission metadata")
    low, high = 0, 1000
    while low <= high:
        middle = (low + high) // 2
        candidate = render(middle)
        if serialized_size(candidate) <= max_bytes:
            best, low = candidate, middle + 1
        else:
            high = middle - 1
    return best
