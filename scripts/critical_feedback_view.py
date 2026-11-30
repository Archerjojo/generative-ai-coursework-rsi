"""Offline candidate; deliberately not connected to any experiment runner.

Protect reference/report/code before allocating bytes to observations. The
remaining observation excerpts are lossy, so this is not a claim of lossless
trajectory feedback or sufficient semantic evidence.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import hashlib
import json


CRITICAL = ("id", "task_id", "query", "reference_solution", "report", "score",
            "success", "split", "steps", "context_digest")


def serialize(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def byte_size(value):
    return len(serialize(value).encode("utf-8"))


class CriticalFeedbackOverflow(ValueError):
    def __init__(self, required, available, unit):
        self.required, self.available, self.unit = required, available, unit
        super().__init__(f"critical_feedback_overflow: {required} required > {available} available {unit}")


def _integer(value, name, *, zero=False):
    if type(value) is not int or value < (0 if zero else 1):
        raise ValueError(name + " must be an integer within bounds")


def protect_training_rollouts(rollouts: Sequence[Mapping], *, max_bytes: int,
                              observation_bytes_per_step: int = 512):
    """Preserve all critical fields and complete code, or reject before inference.

    All records reserve their critical evidence first. An equal *per-step*
    observation allowance is then reduced if needed, without imposing an equal
    per-record allowance or deleting examples. Input records are never changed.
    """
    _integer(max_bytes, "max_bytes")
    _integer(observation_bytes_per_step, "observation_bytes_per_step", zero=True)
    if not isinstance(rollouts, Sequence) or isinstance(rollouts, (str, bytes)):
        raise TypeError("Expected a sequence of training records")
    records, sources = [], []
    for row in rollouts:
        if not isinstance(row, Mapping) or row.get("split") != "train":
            raise PermissionError("Only explicit training records are allowed")
        missing = set(CRITICAL) - set(row)
        if missing:
            raise ValueError("Missing critical fields: " + ", ".join(sorted(missing)))
        clean = json.loads(serialize(dict(row)))
        for name in ("query", "reference_solution", "report"):
            if not isinstance(clean[name], str):
                raise TypeError("Critical text must be a string: " + name)
        if not isinstance(clean.get("trajectory"), list):
            raise TypeError("Trajectory must be a list")
        for step in clean["trajectory"]:
            if not isinstance(step, dict) or not isinstance(step.get("code"), str):
                raise TypeError("Every trajectory step must have complete code")
            if not isinstance(step.get("observation", ""), str):
                raise TypeError("Observation must be a string")
        records.append(clean)
        sources.append(hashlib.sha256(serialize(clean).encode()).hexdigest())

    def render(cap):
        result = []
        for row, sha in zip(records, sources):
            view = {key: row[key] for key in CRITICAL}
            view["trajectory"], omissions = [], []
            for index, step in enumerate(row["trajectory"]):
                kept = {key: step[key] for key in ("steps", "done", "code") if key in step}
                observation = step.get("observation", "")
                raw = observation.encode("utf-8")
                if len(raw) <= cap:
                    kept["observation"] = observation
                else:
                    head = raw[:cap // 2].decode("utf-8", errors="ignore")
                    tail_size = cap - cap // 2
                    tail = raw[-tail_size:].decode("utf-8", errors="ignore") if tail_size else ""
                    head_bytes, tail_bytes = len(head.encode()), len(tail.encode())
                    lost = len(raw) - head_bytes - tail_bytes
                    kept["observation"] = head + f"\n[OMITTED {lost} UTF-8 BYTES]\n" + tail
                    omissions.append({"path": f"trajectory/{index}/observation",
                        "source_sha256": hashlib.sha256(raw).hexdigest(),
                        "original_utf8_bytes": len(raw), "kept_head_bytes": head_bytes,
                        "kept_tail_bytes": tail_bytes, "omitted_utf8_bytes": lost})
                view["trajectory"].append(kept)
            view["_training_view"] = {"version": "critical-feedback-candidate-v1",
                "source_sha256": sha, "critical_fields": list(CRITICAL) + ["trajectory/*/code"],
                "removed_fields": sorted(set(row) - set(CRITICAL) - {"trajectory"}),
                "observation_excerpt_cap_utf8_bytes": cap, "omissions": omissions,
                "semantic_sufficiency_verified": False}
            result.append(view)
        return result

    complete = render(observation_bytes_per_step)
    if byte_size(complete) <= max_bytes:
        return complete
    minimum = render(0)
    required = byte_size(minimum)
    if required > max_bytes:
        raise CriticalFeedbackOverflow(required, max_bytes, "serialized UTF-8 bytes")
    best, low, high = minimum, 1, observation_bytes_per_step - 1
    while low <= high:
        middle = (low + high) // 2
        candidate = render(middle)
        if byte_size(candidate) <= max_bytes:
            best, low = candidate, middle + 1
        else:
            high = middle - 1
    # Return a detached copy even if nested critical JSON fields are introduced.
    return json.loads(serialize(best))


def guard_messages(messages, count_tokens: Callable, *, context_limit_tokens=32768,
                   max_output_tokens=4096, reserve_tokens=4096):
    """Count the entire templated request, including fixed and tool messages.

    Caller supplies the pinned model tokenizer with its actual chat template.
    The guard performs no generation, HTTP request or fallback truncation.
    """
    for value, name in ((context_limit_tokens, "context_limit_tokens"),
                        (max_output_tokens, "max_output_tokens")):
        _integer(value, name)
    _integer(reserve_tokens, "reserve_tokens", zero=True)
    detached = json.loads(serialize(messages))
    count = count_tokens(detached)
    _integer(count, "prompt_tokens", zero=True)
    required = count + max_output_tokens + reserve_tokens
    if required > context_limit_tokens:
        raise CriticalFeedbackOverflow(required, context_limit_tokens, "tokens")
    return {"prompt_tokens": count, "max_output_tokens": max_output_tokens,
            "reserve_tokens": reserve_tokens, "context_limit_tokens": context_limit_tokens,
            "remaining_tokens": context_limit_tokens - required}
