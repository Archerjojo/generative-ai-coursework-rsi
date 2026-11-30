"""Read-only identity and scalar-cost helpers for a registered context extension.

No ledger response text, server messages or benchmark examples are decoded.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sqlite3

TOKENS = ("prompt_tokens", "completion_tokens", "total_tokens")


def _json(path: Path) -> dict:
    current = path
    while current != current.parent:
        if current.is_symlink():
            raise ValueError("Context-extension evidence cannot be symlinked")
        current = current.parent
    value = json.loads(path.read_bytes())
    if not isinstance(value, dict):
        raise ValueError("Context-extension evidence must be an object")
    return value


def _bound(study: Path, reference: dict) -> tuple[Path, dict]:
    relative = Path(reference["path"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Context-extension reference escapes study")
    path = study / relative
    value = _json(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != reference["sha256"]:
        raise ValueError("Context-extension reference SHA256 differs")
    return path, value


def extension(study: Path, reg: dict) -> dict | None:
    """Check the small SHA-bound manifests; full external evidence is audited separately."""
    reference = reg.get("context_extension")
    if reference is None:
        return None
    _, value = _bound(study, reference)
    if value.get("schema") != "admission-40k-v1":
        raise ValueError("Unknown context-extension schema")
    inherited = value.get("inherited_arms")
    if not isinstance(inherited, dict) or set(inherited) != {"finer_baseline", "finer_ace"}:
        raise ValueError("Context extension must identify exactly the two inherited selections")
    for arm, bound in inherited.items():
        _, spec = _bound(study, bound)
        if (spec.get("schema") != "inherited-selection-v1" or spec.get("arm") != arm
                or spec.get("parent_study") != value.get("parent_study")
                or spec.get("parent_registry_digest") != value.get("parent_registry_digest")):
            raise ValueError("Inherited selection identity differs")
    return value


def inherited_specs(study: Path, manifest: dict | None) -> dict[str, dict]:
    return {arm: _bound(study, reference)[1] for arm, reference in manifest["inherited_arms"].items()} if manifest else {}


def scalar_requests(path: Path) -> list[dict]:
    """Extract only accounting metadata; never SELECT or decode response.text."""
    if not path.is_file():
        return []
    _json_path = path
    while _json_path != _json_path.parent:
        if _json_path.is_symlink():
            raise ValueError("Accounting ledger cannot be symlinked")
        _json_path = _json_path.parent
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        rows = db.execute("""SELECT id,status,json_extract(metadata,'$.purpose'),
            json_extract(response,'$.metadata.usage.prompt_tokens'),
            json_extract(response,'$.metadata.usage.completion_tokens'),
            json_extract(response,'$.metadata.usage.total_tokens') FROM requests""").fetchall()
    return [{"id": row[0], "status": row[1], "purpose": row[2],
             "usage": dict(zip(TOKENS, row[3:]))} for row in rows]


def summarize(rows: list[dict]) -> dict:
    complete = [row for row in rows if row["status"] == "complete"]
    tokens = {}
    for key in TOKENS:
        values = [row["usage"].get(key) for row in complete]
        if any(value is not None and (type(value) is not int or value < 0) for value in values):
            raise ValueError("Invalid scalar accounting token count")
        tokens[key] = sum(values) if all(value is not None for value in values) else None
    return {"reserved_or_sent_requests": len(rows), "actual_generations": len(complete),
            "complete_generation_tokens": tokens}


def arm_for_purpose(purpose: str | None) -> str | None:
    parts = purpose.split(":") if isinstance(purpose, str) else []
    if len(parts) != 4 or parts[2] != parts[0] + "_" + parts[1]:
        return None
    return parts[2]


def cumulative_accounting(study: Path, reg: dict, *, manifest: dict | None = None) -> dict | None:
    manifest = extension(study, reg) if manifest is None else manifest
    if manifest is None:
        return None
    parent = Path(manifest["parent_study"])
    inherited = set(manifest["inherited_arms"])
    parent_rows = scalar_requests(parent / "usage.sqlite3")
    inherited_rows = [row for row in parent_rows if arm_for_purpose(row["purpose"]) in inherited]
    discarded_rows = [row for row in parent_rows if arm_for_purpose(row["purpose"]) not in inherited]
    new_rows = scalar_requests(Path(reg["provider"]["ledger_file"]))
    # The immutable registration records engineering probes separately from all
    # benchmark ledgers. Their exact scalar schema is retained for inspection.
    accounting = manifest.get("accounting", {})
    probe_calls = accounting.get("probe_actual_generations", 0)
    probe_tokens = accounting.get("probe_token_usage", {})
    if type(probe_calls) is not int or probe_calls < 0 or not isinstance(probe_tokens, dict):
        raise ValueError("Invalid registered probe generation count")
    for key, value in probe_tokens.items():
        if key in TOKENS and (type(value) is not int or value < 0):
            raise ValueError("Invalid registered probe token count")
    groups = {"parent_total": summarize(parent_rows), "inherited_selections": summarize(inherited_rows),
              "discarded_parent_attempt": summarize(discarded_rows), "new_study": summarize(new_rows)}
    cumulative_tokens = {}
    for key in TOKENS:
        values = [groups["parent_total"]["complete_generation_tokens"][key],
                  groups["new_study"]["complete_generation_tokens"][key], probe_tokens.get(key, 0 if probe_calls == 0 else None)]
        cumulative_tokens[key] = sum(values) if all(type(value) is int and value >= 0 for value in values) else None
    return {"schema": "context-extension-cost-v1", "parent_study": str(parent),
            "parent_registry_digest": manifest["parent_registry_digest"],
            "inherited_arms": sorted(inherited), **groups,
            "engineering_probe": {"actual_generations": probe_calls, "complete_generation_tokens": probe_tokens,
                                  "registered_breakdown": {key: value for key, value in accounting.items() if key.startswith(("prior_failed_probe_", "failed_format_probe_", "current_probe_"))},
                                  "scope": "All recorded engineering generation calls, including failed/unusable outputs; excluded from benchmark scores"},
            "cumulative": {"actual_generations": groups["parent_total"]["actual_generations"] + probe_calls + groups["new_study"]["actual_generations"],
                           "complete_generation_tokens": cumulative_tokens},
            "registered_accounting": accounting,
            "counting_note": "Cumulative = all parent generations + engineering probes + new generations. Inherited selections are a subset of parent_total, never added again. Cached completion events are not new generations.",
            "source_check": "Scalar read-only ledger extraction; parent/probe source hashes are checked by registration and execution audit, not this live progress summary."}
