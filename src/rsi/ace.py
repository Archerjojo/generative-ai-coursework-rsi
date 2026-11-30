"""Bounded offline ACE: external Generator, Reflector, and delta Curator.

Provider credentials, task execution, validation examples, and test data are kept
outside this module. This is a controlled implementation, not the upstream SDK.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Callable, Mapping, Protocol, Sequence
import unicodedata
import uuid


class ACEError(ValueError):
    pass


class ACECapacityError(ACEError):
    """A structurally valid candidate exceeds only the rendered byte budget."""

    def __init__(self, playbook: Playbook, limit: int):
        actual = len(playbook.render().encode("utf-8"))
        self.evidence = {"candidate_digest": playbook.digest,
                         "actual_rendered_bytes": actual,
                         "limit_rendered_bytes": limit,
                         "excess_rendered_bytes": actual - limit}
        super().__init__(f"Playbook rendered UTF-8 byte limit exceeded: actual={actual}, "
                         f"limit={limit}, excess={actual - limit}. "
                         "Shorten or consolidate existing rules using explicit update/remove "
                         "operations, or omit unnecessary additions; preserve unrelated useful rules.")


class ACEStop(RuntimeError):
    """Adapters raise this on shared token/money/time exhaustion."""


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _digest(value: Any) -> str:
    return hashlib.sha256(_json(value).encode()).hexdigest()


def _save(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    temporary.write_text(_json(value) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


@dataclass(frozen=True)
class Bullet:
    id: str
    section: str
    content: str
    helpful: int = 0
    harmful: int = 0
    neutral: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", self.id):
            raise ACEError("Bullet ID must be a short stable identifier")
        for name, maximum in (("section", 200), ("content", 8_000)):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip() or len(value.encode()) > maximum:
                raise ACEError("Invalid bullet " + name)
        if any(type(getattr(self, counter)) is not int or getattr(self, counter) < 0
               for counter in ("helpful", "harmful", "neutral")):
            raise ACEError("Bullet counters must be nonnegative integers")


@dataclass(frozen=True)
class Playbook:
    bullets: tuple[Bullet, ...] = ()
    next_id: int = 1

    def __post_init__(self) -> None:
        object.__setattr__(self, "bullets", tuple(self.bullets))
        if len({bullet.id for bullet in self.bullets}) != len(self.bullets):
            raise ACEError("Duplicate bullet identifiers")
        if type(self.next_id) is not int or self.next_id < 1:
            raise ACEError("Invalid next bullet identifier")

    def to_dict(self) -> dict[str, Any]:
        return {"bullets": [asdict(b) for b in self.bullets], "next_id": self.next_id}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> Playbook:
        return cls(tuple(Bullet(**bullet) for bullet in value["bullets"]), value["next_id"])

    @property
    def digest(self) -> str:
        return _digest(self.to_dict())

    def render(self) -> str:
        return "\n".join(f"[{b.id}] ({b.section}; helpful={b.helpful}, harmful={b.harmful}, "
                         f"neutral={b.neutral}) {b.content}" for b in self.bullets)

    def apply_feedback(self, feedback: Sequence[Mapping[str, Any]]) -> Playbook:
        by_id = {b.id: b for b in self.bullets}
        labels: dict[str, str] = {}
        for entry in feedback:
            if not isinstance(entry, Mapping):
                raise ACEError("Feedback must contain objects")
            identifier, label = entry.get("id"), entry.get("label")
            if identifier not in by_id or label not in {"helpful", "harmful", "neutral"}:
                raise ACEError("Feedback references an unknown bullet or label")
            labels[identifier] = label  # Count each bullet once per training episode.
        updated = []
        for bullet in self.bullets:
            value = asdict(bullet)
            if bullet.id in labels:
                value[labels[bullet.id]] += 1
            updated.append(Bullet(**value))
        return Playbook(tuple(updated), self.next_id)

    def deduplicate(self) -> Playbook:
        by_content: dict[tuple[str, str], Bullet] = {}
        for bullet in self.bullets:
            key = (_normalize(bullet.section), _normalize(bullet.content))
            prior = by_content.get(key)
            if prior is None:
                by_content[key] = bullet
            else:
                by_content[key] = Bullet(prior.id, prior.section, prior.content,
                    prior.helpful + bullet.helpful, prior.harmful + bullet.harmful,
                    prior.neutral + bullet.neutral)
        return Playbook(tuple(by_content.values()), self.next_id)

    def apply_delta(self, operations: Sequence[Mapping[str, Any]], *, max_operations: int = 20) -> Playbook:
        if not isinstance(operations, list) or len(operations) > max_operations:
            raise ACEError("Curator operations must be a bounded list")
        bullets = list(self.bullets)
        next_id = self.next_id
        for operation in operations:
            if not isinstance(operation, Mapping):
                raise ACEError("Each curator operation must be an object")
            op = operation.get("op")
            if op == "add":
                while any(b.id == f"b{next_id:06d}" for b in bullets):
                    next_id += 1
                bullets.append(Bullet(f"b{next_id:06d}", operation["section"], operation["content"]))
                next_id += 1
            elif op in {"update", "remove"}:
                index = next((i for i, b in enumerate(bullets) if b.id == operation.get("id")), None)
                if index is None:
                    raise ACEError("Curator references an unknown bullet")
                if op == "remove":
                    bullets.pop(index)
                else:
                    value = asdict(bullets[index])
                    for key in ("section", "content"):
                        if key in operation:
                            value[key] = operation[key]
                    if "content" not in operation and "section" not in operation:
                        raise ACEError("Update must change section or content")
                    bullets[index] = Bullet(**value)
            else:
                raise ACEError("Unknown curator operation")
        return Playbook(tuple(bullets), next_id).deduplicate()

    def rewrite(self, candidates: Sequence[Mapping[str, Any]]) -> Playbook:
        if not isinstance(candidates, list):
            raise ACEError("Whole rewrite must contain a bullet list")
        prior = {bullet.id: bullet for bullet in self.bullets}
        bullets = []
        next_id = self.next_id
        for entry in candidates:
            if not isinstance(entry, Mapping):
                raise ACEError("Whole-rewrite bullets must be objects")
            if entry.get("id") in prior:
                value = asdict(prior[entry["id"]])
                value.update(section=entry["section"], content=entry["content"])
                bullets.append(Bullet(**value))
            else:
                while f"b{next_id:06d}" in prior:
                    next_id += 1
                bullets.append(Bullet(f"b{next_id:06d}", entry["section"], entry["content"]))
                next_id += 1
        return Playbook(tuple(bullets), next_id).deduplicate()


class Completion(Protocol):
    def __call__(self, *, model: str, messages: list[dict[str, str]]) -> str: ...


@dataclass(frozen=True)
class ACEConfig:
    model: str = "deepseek/deepseek-chat-v3.1"
    epochs: int = 5
    patience: int = 2
    max_llm_calls: int = 2_000
    max_generator_calls: int = 10_000
    max_reflection_attempts: int = 2
    max_curator_attempts: int = 2
    max_consecutive_failures: int = 2
    max_operations: int = 20
    max_bullets: int = 500
    max_playbook_bytes: int = 160_000
    max_prompt_bytes: int = 2_000_000
    min_improvement: float = 0.0
    without_reflection: bool = False
    whole_rewrite: bool = False
    capacity_policy: str = "strict"

    def __post_init__(self) -> None:
        positive = (self.epochs, self.patience, self.max_llm_calls, self.max_generator_calls,
                    self.max_reflection_attempts, self.max_curator_attempts,
                    self.max_consecutive_failures, self.max_operations, self.max_bullets,
                    self.max_playbook_bytes, self.max_prompt_bytes)
        if min(positive) < 1:
            raise ACEError("All iteration/call/size limits must be positive")
        if max(self.max_reflection_attempts, self.max_curator_attempts) > 3:
            raise ACEError("At most three attempts per engineering stage")
        if self.capacity_policy not in {"strict", "reject_update"}:
            raise ACEError("Unknown capacity policy")
        if self.capacity_policy == "reject_update" and self.max_curator_attempts != 2:
            raise ACEError("reject_update requires exactly two Curator attempts")
        if self.min_improvement < 0 or not math.isfinite(self.min_improvement):
            raise ACEError("Minimum improvement must be finite and nonnegative")


@dataclass(frozen=True)
class ACEResult:
    playbook: Playbook
    score: float
    best_epoch: int
    history: tuple[Mapping[str, Any], ...]
    stop_reason: str
    llm_calls: int
    generator_calls: int


_REFLECTOR = """You are the ACE Reflector. Analyze this training Generator rollout
and permitted training feedback. Identify causes of failure and effective strategies,
then generalize lessons for future tasks. Mark existing bullets helpful, harmful or
neutral only when supported by this episode. Never request test or validation answers.
Return JSON: {"analysis":"...", "lessons":["reusable lesson"],
"bullet_feedback":[{"id":"existing-id","label":"helpful|harmful|neutral"}]}.
No code fences. A bullet may be labeled at most once; unrelated bullets need no label.
"""
_CURATOR = """You are the ACE Curator. Use this training rollout and reflection to
produce compact LOCAL updates to the structured playbook. Preserve unrelated useful
knowledge. Generalize training errors; do not memorize task-specific answer strings.
Merge redundant ideas, fix misleading guidance, retain useful detailed domain rules.
Respect playbook_constraints: the limit measures the complete rendered solver
playbook in UTF-8 bytes, including identifiers, counters and line separators.
When space is limited, shorten or merge overlapping rules with explicit update/remove
operations before adding. Preserve unrelated useful rules; do not simply append at
capacity. Leave some headroom. If no useful change is needed, return empty operations.
Return JSON {"operations":[{"op":"add","section":"...","content":"..."},
{"op":"update","id":"existing-id","content":"..."},
{"op":"remove","id":"existing-id"}]}.
Use only needed operations (an empty list is allowed). Do not alter counters or IDs.
Never request test data, validation answers, external files or credentials. No code fences.
"""
_REWRITE = """You are the ACE Curator in the WHOLE-REWRITE ABLATION. Rewrite the
complete playbook from this training rollout, reflection and existing playbook.
Respect playbook_constraints for the complete rendered solver playbook in UTF-8
bytes, including identifiers, counters and line separators. Consolidate overlapping
rules and leave headroom while retaining unrelated useful detail.
Return JSON {"bullets":[{"id":"optional-existing-id","section":"...","content":"..."}]}.
Every old bullet omitted from this response is removed. Preserve useful detail and
generalize lessons rather than copying training answers. Do not emit counters or
request validation/test data, external files or credentials. No code fences.
"""


class ACELearner:
    def __init__(self, config: ACEConfig, complete: Completion,
                 generate: Callable[[Mapping[str, Any], Playbook], Mapping[str, Any]],
                 validate: Callable[[Playbook], float], workspace: str | Path):
        self.config, self.complete = config, complete
        self.generate, self.validate = generate, validate
        self.workspace = Path(workspace)
        self._calls = self._generator_calls = 0

    def _manifest_provenance(self) -> str:
        return "Controlled ACE implementation; exact normalized-text deduplication rather than upstream embedding-based semantic deduplication."

    def _counts(self) -> None:
        _save(self.workspace / "calls.json", {"llm_calls": self._calls,
                                             "generator_calls": self._generator_calls})

    def _check_playbook(self, playbook: Playbook) -> Playbook:
        if len(playbook.bullets) > self.config.max_bullets:
            raise ACEError(f"Playbook bullet limit exceeded: actual={len(playbook.bullets)}, "
                           f"limit={self.config.max_bullets}")
        rendered_bytes = len(playbook.render().encode("utf-8"))
        if rendered_bytes > self.config.max_playbook_bytes:
            raise ACECapacityError(playbook, self.config.max_playbook_bytes)
        return playbook

    def _playbook_constraints(self, playbook: Playbook) -> dict[str, Any]:
        rendered = playbook.render()
        rendered_bytes = len(rendered.encode("utf-8"))
        return {"measurement": "complete Playbook.render() encoded as UTF-8, not JSON bytes",
                "line_format": "[id] (section; helpful=H, harmful=A, neutral=N) content",
                "line_separator": "single newline between bullets; no trailing newline",
                "max_rendered_bytes": self.config.max_playbook_bytes,
                "current_rendered_bytes": rendered_bytes,
                "remaining_rendered_bytes": self.config.max_playbook_bytes - rendered_bytes,
                "max_bullets": self.config.max_bullets,
                "current_bullets": len(playbook.bullets),
                "max_operations": self.config.max_operations,
                "bullet_line_bytes": {bullet.id: len(Playbook((bullet,)).render().encode("utf-8"))
                                      for bullet in playbook.bullets}}

    def _call(self, path: Path, messages: list[dict[str, str]], *, cache_only: bool = False) -> str:
        request_hash = _digest({"model": self.config.model, "messages": messages})
        if path.exists():
            cache = _load(path)
            if cache["request_hash"] != request_hash:
                raise ACEError("Cached request differs; use a new run workspace")
            return cache["response"]
        if cache_only:
            raise ACEError("Missing cached response during rejection audit")
        if self._calls >= self.config.max_llm_calls:
            raise ACEStop("Engineering call budget reached")
        if len(_json(messages).encode()) > self.config.max_prompt_bytes:
            raise ACEStop("Engineering prompt byte budget reached")
        self._calls += 1
        self._counts()
        response = self.complete(model=self.config.model, messages=messages)
        if not isinstance(response, str):
            raise ACEError("Completion must return plain text")
        _save(path, {"request_hash": request_hash, "response": response})
        return response

    def _structured(self, directory: Path, stage: str, prompt: str, payload: Mapping[str, Any],
                    attempts: int, parser: Callable[[Any], Any],
                    capacity_fallback: Callable[[Sequence[Mapping[str, Any]]], Any] | None = None,
                    *, cache_only: bool = False) -> Any:
        errors: list[dict[str, Any]] = []
        messages = [{"role": "system", "content": prompt},
                    {"role": "user", "content": _json(payload)}]
        for attempt in range(1, attempts + 1):
            response = self._call(directory / f"{stage}_{attempt:02d}.json", messages, cache_only=cache_only)
            try:
                value = json.loads(response)
                if not isinstance(value, dict):
                    raise ACEError("Expected a JSON object")
                return parser(value)
            except (ValueError, KeyError, TypeError) as exc:
                # Only our parser's deliberately safe errors may be shown verbatim.
                # JSON/parser/provider exception details can contain arbitrary input.
                detail = (str(exc) if isinstance(exc, ACEError)
                          else "Invalid JSON object or required schema field/type")
                error = {"attempt": attempt, "error_class": type(exc).__name__, "detail": detail}
                if isinstance(exc, ACECapacityError):
                    error.update(exc.evidence)
                errors.append(error)
                error_path = directory / f"{stage}_error_{attempt:02d}.json"
                if cache_only:
                    if _load(error_path) != error:
                        raise ACEError("Cached parser error differs during rejection audit")
                else:
                    _save(error_path, error)
                messages.extend([{"role": "assistant", "content": response},
                                 {"role": "user", "content": _json({"error": detail,
                                     "instruction": "Return corrected JSON using the required schema and "
                                     "supplied constraints. The previous candidate was rejected atomically; "
                                     "start from the original supplied playbook, not that candidate."})}])
        if (capacity_fallback is not None and attempts == 2 and len(errors) == 2
                and all(error["error_class"] == "ACECapacityError" for error in errors)):
            return capacity_fallback(errors)
        raise ACEError("Invalid model output exhausted bounded stage attempts")

    def _rollout(self, directory: Path, example: Mapping[str, Any], playbook: Playbook) -> Mapping[str, Any]:
        path = directory / "generator.json"
        request_hash = _digest({"example": example, "playbook": playbook.to_dict()})
        if path.exists():
            cache = _load(path)
            if cache["request_hash"] != request_hash:
                raise ACEError("Cached generator input differs")
            return cache["rollout"]
        if self._generator_calls >= self.config.max_generator_calls:
            raise ACEStop("Generator call budget reached")
        self._generator_calls += 1
        self._counts()
        rollout = self.generate(example, playbook)
        if not isinstance(rollout, Mapping):
            raise ACEError("Generator must return a training-rollout object")
        rollout = dict(rollout)
        _save(path, {"request_hash": request_hash, "rollout": rollout})
        return rollout

    def _validation(self, directory: Path, playbook: Playbook) -> float:
        path = directory / "validation.json"
        if path.exists():
            cache = _load(path)
            if cache["playbook_digest"] != playbook.digest:
                raise ACEError("Cached validation playbook differs")
            score = cache["score"]
        else:
            score = self.validate(playbook)
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
            raise ACEError("Validation must return only a finite aggregate scalar")
        _save(path, {"playbook_digest": playbook.digest, "score": float(score)})
        return float(score)

    def _reflection(self, directory: Path, task: str, rollout: Mapping[str, Any], playbook: Playbook,
                    *, cache_only: bool = False) -> dict[str, Any]:
        if self.config.without_reflection:
            return {"analysis": "Reflector ablated; Curator consumes raw training feedback.",
                    "lessons": [], "bullet_feedback": []}

        def parse(value):
            if (not isinstance(value.get("lessons"), list)
                    or not all(isinstance(lesson, str) for lesson in value["lessons"])
                    or not isinstance(value.get("analysis", ""), str)):
                raise ACEError("Invalid reflection schema")
            tags = value.get("bullet_feedback", [])
            if not isinstance(tags, list):
                raise ACEError("Invalid feedback schema")
            playbook.apply_feedback(tags)  # Validate IDs and labels before accepting.
            return {"analysis": value.get("analysis", ""),
                    "lessons": value["lessons"], "bullet_feedback": tags}

        return self._structured(directory, "reflector", _REFLECTOR,
            {"task": rollout.get("query") or task, "training_rollout": rollout, "playbook": playbook.to_dict()},
            self.config.max_reflection_attempts, parse, cache_only=cache_only)

    def _tagged_playbook(self, playbook: Playbook, rollout: Mapping[str, Any],
                         reflection: Mapping[str, Any]) -> Playbook:
        # Reflector tags take precedence over Generator tags; count each ID once.
        tags = rollout.get("bullet_feedback", [])
        if not isinstance(tags, list):
            tags = []
        valid_ids = {bullet.id for bullet in playbook.bullets}
        labels = {tag["id"]: tag for tag in tags if isinstance(tag, Mapping)
                  and tag.get("id") in valid_ids and tag.get("label") in {"helpful", "harmful", "neutral"}}
        labels.update({tag["id"]: tag for tag in reflection["bullet_feedback"]})
        return playbook.apply_feedback(list(labels.values()))

    def _update(self, directory: Path, task: str, rollout: Mapping[str, Any],
                reflection: Mapping[str, Any], playbook: Playbook) -> Playbook:
        self._check_playbook(playbook)
        tagged = self._tagged_playbook(playbook, rollout, reflection)

        def parse(value):
            candidate = (tagged.rewrite(value["bullets"]) if self.config.whole_rewrite
                         else tagged.apply_delta(value["operations"], max_operations=self.config.max_operations))
            return self._check_playbook(candidate)

        rejected = False

        def reject_update(errors):
            nonlocal rejected
            rejected = True
            attempts = []
            for error in errors:
                number = error["attempt"]
                response_file = f"curator_{number:02d}.json"
                response = _load(directory / response_file)
                attempts.append({**error, "response_file": response_file,
                    "error_file": f"curator_error_{number:02d}.json",
                    "request_hash": response["request_hash"],
                    "response_sha256": hashlib.sha256(response["response"].encode("utf-8")).hexdigest()})
            _save(directory / "update_outcome.json", {
                "format_version": 1, "policy": self.config.capacity_policy,
                "outcome": "rejected_capacity", "whole_rewrite": self.config.whole_rewrite,
                "before_playbook": playbook.to_dict(), "tagged_playbook": tagged.to_dict(),
                "before_digest": playbook.digest, "after_digest": playbook.digest,
                "before_rendered_bytes": len(playbook.render().encode("utf-8")),
                "after_rendered_bytes": len(playbook.render().encode("utf-8")),
                "max_rendered_bytes": self.config.max_playbook_bytes, "attempts": attempts})
            return playbook  # Roll back the entire transaction, including feedback counters.

        result = self._structured(directory, "curator", _REWRITE if self.config.whole_rewrite else _CURATOR,
            {"task": rollout.get("query") or task, "training_rollout": rollout, "reflection": reflection,
             "playbook": tagged.to_dict(), "playbook_constraints": self._playbook_constraints(tagged)},
            self.config.max_curator_attempts, parse,
            reject_update if self.config.capacity_policy == "reject_update" else None)
        if not rejected:
            _save(directory / "update_outcome.json", {"format_version": 1,
                "policy": self.config.capacity_policy, "outcome": "accepted",
                "before_digest": playbook.digest, "after_digest": result.digest})
        return result

    def _validate_capacity_rejection(self, directory: Path, before: Playbook,
                                     record: Mapping[str, Any], task: str,
                                     example: Mapping[str, Any]) -> None:
        """Recheck cached rejection evidence rather than relabeling any failed item."""
        if (self.config.capacity_policy != "reject_update"
                or record.get("capacity_policy") != "reject_update"
                or record.get("update_outcome") != "update_outcome.json"
                or record.get("after_digest") != before.digest
                or record.get("playbook") != before.to_dict()):
            raise ACEError("Invalid capacity rejection record")
        outcome = _load(directory / "update_outcome.json")
        if (outcome.get("format_version") != 1 or outcome.get("policy") != "reject_update"
                or outcome.get("outcome") != "rejected_capacity"
                or outcome.get("before_playbook") != before.to_dict()
                or outcome.get("before_digest") != before.digest
                or outcome.get("after_digest") != before.digest
                or outcome.get("whole_rewrite") != self.config.whole_rewrite
                or outcome.get("max_rendered_bytes") != self.config.max_playbook_bytes
                or outcome.get("before_rendered_bytes") != len(before.render().encode("utf-8"))
                or outcome.get("after_rendered_bytes") != len(before.render().encode("utf-8"))
                or not isinstance(outcome.get("attempts"), list)
                or len(outcome["attempts"]) != 2):
            raise ACEError("Invalid capacity rejection audit")
        generator = _load(directory / "generator.json")
        if generator.get("request_hash") != _digest({"example": example, "playbook": before.to_dict()}):
            raise ACEError("Capacity rejection generator input differs")
        rollout = generator["rollout"]
        reflection = self._reflection(directory, task, rollout, before, cache_only=True)
        tagged = self._tagged_playbook(before, rollout, reflection)
        if tagged.to_dict() != outcome.get("tagged_playbook"):
            raise ACEError("Capacity rejection feedback differs")
        messages = [{"role": "system", "content": _REWRITE if self.config.whole_rewrite else _CURATOR},
                    {"role": "user", "content": _json({"task": rollout.get("query") or task, "training_rollout": rollout,
                     "reflection": reflection, "playbook": tagged.to_dict(),
                     "playbook_constraints": self._playbook_constraints(tagged)})}]
        for number, attempt in enumerate(outcome["attempts"], 1):
            response_file = f"curator_{number:02d}.json"
            error_file = f"curator_error_{number:02d}.json"
            if (attempt.get("attempt") != number or attempt.get("response_file") != response_file
                    or attempt.get("error_file") != error_file):
                raise ACEError("Invalid capacity rejection attempt")
            response = _load(directory / response_file)
            error = _load(directory / error_file)
            if (attempt.get("error_class") != "ACECapacityError"
                    or error.get("error_class") != "ACECapacityError"
                    or attempt.get("request_hash") != response["request_hash"]
                    or response["request_hash"] != _digest({"model": self.config.model, "messages": messages})
                    or attempt.get("response_sha256") != hashlib.sha256(
                        response["response"].encode("utf-8")).hexdigest()):
                raise ACEError("Capacity rejection evidence differs")
            value = json.loads(response["response"])
            candidate = (tagged.rewrite(value["bullets"]) if self.config.whole_rewrite
                         else tagged.apply_delta(value["operations"], max_operations=self.config.max_operations))
            try:
                self._check_playbook(candidate)
            except ACECapacityError as exc:
                expected_error = {"attempt": number, "error_class": "ACECapacityError",
                                  "detail": str(exc), **exc.evidence}
                if (error != expected_error
                        or any(attempt.get(key) != item for key, item in expected_error.items())):
                    raise ACEError("Capacity rejection candidate differs")
            else:
                raise ACEError("Capacity rejection candidate is within budget")
            messages.extend([{"role": "assistant", "content": response["response"]},
                             {"role": "user", "content": _json({"error": error["detail"],
                                 "instruction": "Return corrected JSON using the required schema and "
                                 "supplied constraints. The previous candidate was rejected atomically; "
                                 "start from the original supplied playbook, not that candidate."})}])
        self._check_playbook(before)

    def _checkpoint(self, directory: Path, playbook: Playbook, metadata: Mapping[str, Any]) -> None:
        _save(directory / "playbook.json", {"playbook": playbook.to_dict(),
              "playbook_digest": playbook.digest, "metadata": dict(metadata)})
        (directory / "playbook.md").write_text(playbook.render(), encoding="utf-8")

    def run(self, train_examples: Sequence[Mapping[str, Any]], task_spec: str,
            resume: bool = False) -> ACEResult:
        examples = list(train_examples)
        if not examples or not all(isinstance(example, Mapping) for example in examples):
            raise ACEError("Provide nonempty training examples as mappings")
        self.workspace.mkdir(parents=True, exist_ok=True)
        manifest = {"format_version": 1, "config": asdict(self.config),
                    "task_spec_hash": _digest(task_spec), "training_hash": _digest(examples),
                    "generator_model_contract": self.config.model,
                    "provenance": self._manifest_provenance()}
        manifest_path = self.workspace / "manifest.json"
        if manifest_path.exists():
            if not resume or _load(manifest_path) != manifest:
                raise ACEError("Existing workspace requires resume with identical task/data/config")
        else:
            _save(manifest_path, manifest)
        calls_path = self.workspace / "calls.json"
        if calls_path.exists():
            counts = _load(calls_path)
            self._calls, self._generator_calls = counts["llm_calls"], counts["generator_calls"]
        else:
            self._calls = self._generator_calls = 0
        current = best = Playbook()
        best_score = self._validation(self.workspace / "baseline", best)
        self._checkpoint(self.workspace / "baseline", best, {"score": best_score})
        best_epoch, stale, failures = 0, 0, 0
        history: list[dict[str, Any]] = []
        stop_reason = "epoch_limit"
        stopped = False
        for epoch in range(1, self.config.epochs + 1):
            directory = self.workspace / f"epoch_{epoch:03d}"
            directory.mkdir(exist_ok=True)
            item_failures = 0
            item_capacity_rejections = 0
            for index, example in enumerate(examples):
                item_dir = directory / f"item_{index:05d}"
                item_dir.mkdir(exist_ok=True)
                record_path = item_dir / "record.json"
                if record_path.exists():
                    record = _load(record_path)
                    if record["before_digest"] != current.digest:
                        raise ACEError("Checkpoint playbook chain differs")
                else:
                    record = {"epoch": epoch, "index": index, "before_digest": current.digest,
                              "status": "failed", "playbook": current.to_dict()}
                    try:
                        rollout = self._rollout(item_dir, example, current)
                        reflection = self._reflection(item_dir, task_spec, rollout, current)
                        updated = self._update(item_dir, task_spec, rollout, reflection, current)
                        outcome = _load(item_dir / "update_outcome.json")
                        record.update(status="complete", playbook=updated.to_dict(), after_digest=updated.digest)
                        if outcome["outcome"] == "rejected_capacity":
                            record.update(status="rejected_capacity", capacity_policy=self.config.capacity_policy,
                                          update_outcome="update_outcome.json")
                    except ACEStop as exc:
                        record.update(status="stopped", error=type(exc).__name__)
                    except Exception as exc:
                        # Never serialize provider/evaluator exception messages or tracebacks.
                        record["error"] = type(exc).__name__
                    _save(record_path, record)
                if record["status"] == "complete":
                    current = self._check_playbook(Playbook.from_dict(record["playbook"]))
                    failures = 0
                    self._checkpoint(item_dir, current, {"epoch": epoch, "index": index})
                elif record["status"] == "rejected_capacity":
                    self._validate_capacity_rejection(item_dir, current, record, task_spec, example)
                    item_capacity_rejections += 1
                    failures = 0
                    self._checkpoint(item_dir, current, {"epoch": epoch, "index": index,
                                                        "status": "rejected_capacity"})
                elif record["status"] == "stopped":
                    stop_reason, stopped = "budget_or_adapter_stop", True
                    break
                else:
                    failures += 1
                    item_failures += 1
                    if failures >= self.config.max_consecutive_failures:
                        stop_reason, stopped = "consecutive_failures", True
                        break
            if stopped:
                history.append({"epoch": epoch, "status": "stopped", "item_failures": item_failures,
                                "item_capacity_rejections": item_capacity_rejections})
                break
            try:
                score = self._validation(directory, current)
            except ACEStop:
                stop_reason = "budget_or_adapter_stop"
                history.append({"epoch": epoch, "status": "validation_stopped",
                                "item_failures": item_failures,
                                "item_capacity_rejections": item_capacity_rejections})
                break
            except Exception as exc:
                stop_reason = "validation_failed"
                history.append({"epoch": epoch, "status": "validation_failed", "error": type(exc).__name__,
                                "item_failures": item_failures,
                                "item_capacity_rejections": item_capacity_rejections})
                break
            record = {"epoch": epoch, "status": "complete", "val_score": score,
                      "playbook_digest": current.digest, "item_failures": item_failures,
                      "item_capacity_rejections": item_capacity_rejections}
            history.append(record)
            self._checkpoint(directory, current, record)
            if score > best_score + self.config.min_improvement:
                best, best_score, best_epoch, stale = current, score, epoch, 0
            else:
                stale += 1
            _save(self.workspace / "state.json", {"best_epoch": best_epoch, "best_score": best_score,
                  "stale": stale, "history": history, "current_playbook": current.to_dict(),
                  "best_playbook": best.to_dict()})
            if stale >= self.config.patience:
                stop_reason = "validation_patience"
                break
        self._checkpoint(self.workspace / "best", best, {"best_epoch": best_epoch, "score": best_score})
        _save(self.workspace / "result.json", {"best_epoch": best_epoch, "score": best_score,
              "history": history, "stop_reason": stop_reason,
              "llm_calls": self._calls, "generator_calls": self._generator_calls})
        return ACEResult(best, best_score, best_epoch, tuple(history), stop_reason,
                         self._calls, self._generator_calls)
