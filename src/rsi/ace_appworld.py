"""Pinned AppWorld role prompts with a strict, append-only local adapter.

Learning roles receive ordered solver messages in the upstream text format.
Solver demonstrations, training retries and initial rules remain local choices.
No model, dataset loader or execution environment is constructed here.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Any, Mapping

from .ace import ACEConfig, ACEError, ACELearner, Bullet, Playbook, _json, _load, _save
from .appworld_conversation import FEEDBACK_PROTOCOL, conversation_text

PROFILE = "appworld-upstream-conversation-add-only-v2"
ASSETS = Path(__file__).parent / "prompts" / "appworld_ace"
REFLECTOR_FILE = "appworld_react_reflector_with_gt_prompt.txt"
CURATOR_FILE = "appworld_react_curator_prompt.txt"
REFLECTION_FIELDS = frozenset({
    "reasoning", "error_identification", "root_cause_analysis",
    "correct_approach", "key_insight",
})
SECTIONS = frozenset({
    "strategies_and_hard_rules", "apis_to_use_for_specific_information",
    "useful_code_snippets_and_templates", "common_mistakes_and_correct_strategies",
    "problem_solving_heuristics_and_workflows", "verification_checklist",
    "troubleshooting_and_pitfalls", "others",
})


def prompt_hashes() -> dict[str, str]:
    source = _load(ASSETS / "sources.json")
    result = {}
    for name in (REFLECTOR_FILE, CURATOR_FILE):
        sha = hashlib.sha256((ASSETS / name).read_bytes()).hexdigest()
        if sha != source["verbatim_assets"][name]["sha256"]:
            raise ACEError("Pinned AppWorld prompt asset differs")
        result[name] = sha
    return result


def validate_profile(protocol: Mapping[str, Any]) -> None:
    profile = protocol.get("ace_role_profile")
    if profile is None:
        return
    if profile != PROFILE:
        raise ACEError("Unknown ACE role profile")
    if (protocol.get("dataset") != "appworld" or protocol.get("method") != "ace"
            or protocol.get("training_feedback_protocol") != FEEDBACK_PROTOCOL
            or protocol.get("with_training_ground_truth") is not True
            or protocol.get("max_evidence_reads_per_completion", 0) != 0
            or protocol.get("max_evidence_reads_total", 0) != 0
            or protocol.get("capacity_policy", "strict") != "strict"):
        raise ACEError("AppWorld ADD-only requires ACE, ordered training conversation, GT, no pages and strict capacity")


def _training_task(rollout: Mapping[str, Any]) -> str:
    if rollout.get("split") != "train":
        raise PermissionError("Only explicit training evidence is accepted")
    for key in ("query", "reference_solution", "report"):
        if not isinstance(rollout.get(key), str) or not rollout[key].strip():
            raise ACEError("Complete training query, reference and report are required")
    if any(key in rollout for key in ("code_table", "step_table", "observation_previews", "trajectory")):
        raise ACEError("Learning roles require ordered messages, not legacy table views")
    conversation_text(rollout)
    return rollout["query"]


def build_role_messages(role: str, rollout: Mapping[str, Any], playbook: Playbook,
                        *, reflection: Mapping[str, Any] | str | None = None,
                        constraints: Mapping[str, Any] | None = None) -> list[dict[str, str]]:
    """Fill the pinned templates and append the upstream conversation renderer."""
    task = _training_task(rollout)
    prompt_hashes()
    if role == "reflector":
        values = {
            "ground_truth_code": rollout["reference_solution"],
            "generated_code": "See full conversation history below",
            "execution_error": "See full conversation history below",
            "test_report": rollout["report"],
            "generated_rationale": "See full conversation history below",
            "spec_or_api_docs": "See full conversation history below",
            "playbook": playbook.render() or "N/A",
            "previous_reflection": "N/A",
        }
        template = (ASSETS / REFLECTOR_FILE).read_text(encoding="utf-8")
        # Substitute once: source text containing template-like strings stays literal.
        prompt = re.sub(r"\{\{([a-z_]+)\}\}", lambda m: values[m[1]], template)
    elif role == "curator":
        if not isinstance(reflection, (Mapping, str)):
            raise ACEError("Curator requires a saved or newly generated training reflection")
        prompt = (ASSETS / CURATOR_FILE).read_text(encoding="utf-8").format(
            question_context=task, current_playbook=playbook.render(),
            initial_generated_code="See full conversation history below",
            final_generated_code="See full conversation history below",
            guidebook=reflection if isinstance(reflection, str) else _json(reflection),
            gt=rollout["reference_solution"],
        )
    else:
        raise ACEError("Unknown AppWorld learning role")
    prompt += conversation_text(rollout)
    # Upstream AppWorld calls both roles with one user message.
    return [{"role": "user", "content": prompt}]


def parse_reflection(value: Any) -> dict[str, str]:
    if (not isinstance(value, dict) or set(value) != REFLECTION_FIELDS
            or any(not isinstance(value[key], str) for key in REFLECTION_FIELDS)):
        raise ACEError("Expected the native AppWorld Reflector schema")
    return dict(value)


def append_native_operations(playbook: Playbook, value: Any, *,
                             max_operations: int = 20) -> Playbook:
    """Validate the whole response before constructing an append-only candidate."""
    if (not isinstance(value, dict) or set(value) != {"reasoning", "operations"}
            or not isinstance(value["reasoning"], str)
            or not isinstance(value["operations"], list)
            or len(value["operations"]) > max_operations):
        raise ACEError("Expected the native bounded AppWorld Curator schema")
    additions = []
    for operation in value["operations"]:
        if (not isinstance(operation, dict)
                or set(operation) != {"type", "section", "content"}
                or operation["type"] != "ADD"
                or not isinstance(operation["section"], str)):
            raise ACEError("Only native ADD operations are supported; transaction rejected")
        section = operation["section"].strip().lower().replace(" ", "_").replace("&", "and").rstrip(":")
        if section not in SECTIONS:
            raise ACEError("Unknown AppWorld section; transaction rejected")
        # Validate every addition before assigning IDs or committing a candidate.
        additions.append(Bullet("pending", section, operation["content"]))
    bullets, next_id = list(playbook.bullets), playbook.next_id
    used = {b.id for b in bullets}
    for addition in additions:
        while f"b{next_id:06d}" in used:
            next_id += 1
        bullet = Bullet(f"b{next_id:06d}", addition.section, addition.content)
        bullets.append(bullet)
        used.add(bullet.id)
        next_id += 1
    # Deliberately bypass legacy apply_delta(), which automatically deduplicates.
    # Preserve all prior IDs, bodies, order and counters, including duplicate text.
    return Playbook(tuple(bullets), next_id)


class AppWorldAddOnlyLearner(ACELearner):
    def __init__(self, config: ACEConfig, *args, **kwargs):
        if (config.without_reflection or config.whole_rewrite
                or config.capacity_policy != "strict"
                or config.max_reflection_attempts != 1 or config.max_curator_attempts != 1
                or config.max_consecutive_failures != 1):
            raise ACEError("ADD-only profile requires reflection, strict capacity and no retries")
        super().__init__(config, *args, **kwargs)

    def _manifest_provenance(self) -> str:
        return ("Pinned AppWorld native role prompts and ordered conversation renderer/trimming; "
                "actual local solver messages including terminal observation; "
                "ADD-only, no deduplication/counter updates; matched local solver, not full paper reproduction.")

    def run(self, train_examples, task_spec, resume=False):
        identity = {"profile": PROFILE, "prompt_hashes": prompt_hashes(),
                    "module_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    "core_sha256": hashlib.sha256(Path(__file__).with_name("ace.py").read_bytes()).hexdigest(),
                    "conversation_sha256": hashlib.sha256(Path(__file__).with_name("appworld_conversation.py").read_bytes()).hexdigest()}
        path = self.workspace / "role_profile.json"
        if path.exists():
            if not resume or _load(path) != identity:
                raise ACEError("Role profile differs; use a fresh workspace")
        elif self.workspace.exists() and any(self.workspace.iterdir()):
            raise ACEError("ADD-only profile cannot reuse a legacy/nonempty workspace")
        else:
            _save(path, identity)
        return super().run(train_examples, task_spec, resume=resume)

    def _native(self, directory, stage, messages, parser, *, cache_only=False):
        response = self._call(directory / f"{stage}_01.json", messages, cache_only=cache_only)
        try:
            return parser(json.loads(response))
        except (ValueError, KeyError, TypeError) as exc:
            if not cache_only:
                details = {"error_class": type(exc).__name__, "attempt": 1,
                           "profile": PROFILE, "transaction_committed": False}
                if hasattr(exc, "evidence"):
                    details["capacity"] = exc.evidence
                _save(directory / f"{stage}_error_01.json", details)
            raise ACEError("Native role response rejected without retry") from exc

    def _reflection(self, directory, task, rollout, playbook, *, cache_only=False):
        return self._native(directory, "reflector",
            build_role_messages("reflector", rollout, playbook), parse_reflection,
            cache_only=cache_only)

    def _update(self, directory, task, rollout, reflection, playbook):
        self._check_playbook(playbook)
        # As upstream, pass the Reflector's original text into the Curator.
        # Replay checks the saved text against the parsed reflection first.
        reflection_text = reflection
        saved = directory / "reflector_01.json"
        if saved.exists():
            reflection_text = _load(saved)["response"]
            if parse_reflection(json.loads(reflection_text)) != reflection:
                raise ACEError("Saved reflection differs from the current training reflection")
        messages = build_role_messages("curator", rollout, playbook,
            reflection=reflection_text)
        def parse(value):
            return self._check_playbook(append_native_operations(
                playbook, value, max_operations=self.config.max_operations))
        result = self._native(directory, "curator", messages, parse)
        _save(directory / "update_outcome.json", {
            "format_version": 1, "profile": PROFILE, "policy": "strict",
            "outcome": "accepted", "before_digest": playbook.digest,
            "after_digest": result.digest,
        })
        return result
