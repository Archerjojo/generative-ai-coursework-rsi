"""Offline MCE with injectable models/evaluators and bounded file engineering.

No provider SDK, credentials, dataset paths, or test-set access live in this module.
Model callbacks must enforce request timeouts and the shared monetary/token budget.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import uuid
from dataclasses import asdict, dataclass, field
from types import MappingProxyType
from typing import Any, Literal, Mapping, Protocol, Sequence


class MCEError(ValueError):
    """Invalid artifact, model response, or checkpoint."""


class MCEStop(RuntimeError):
    """An adapter can raise this to stop on budget exhaustion without more calls."""


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False,
                      default=lambda item: dict(item) if isinstance(item, Mapping) else _unsupported(item))


def _unsupported(value: Any) -> Any:
    raise TypeError("Unsupported JSON value: " + type(value).__name__)


def _digest(value: Any) -> str:
    return hashlib.sha256(_json(value).encode()).hexdigest()


def _save(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    temporary.write_text(_json(value) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


_SAFE_CALLS = frozenset({"len", "str", "list", "tuple", "dict", "set", "sorted",
                         "enumerate", "range", "min", "max", "sum", "any", "all"})
_SAFE_METHODS = frozenset({"lower", "casefold", "split", "strip", "startswith",
                           "endswith", "join", "replace", "find", "count", "get",
                           "items", "keys", "values", "append", "extend"})
_SAFE_NODES = (
    ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Return, ast.Assign,
    ast.AugAssign, ast.Expr, ast.For, ast.If, ast.Break, ast.Continue, ast.Pass,
    ast.Name, ast.Load, ast.Store, ast.Constant, ast.List, ast.Tuple, ast.Dict,
    ast.Set, ast.Subscript, ast.Slice, ast.Call, ast.keyword, ast.Attribute,
    ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp, ast.ListComp,
    ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.comprehension,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.USub, ast.Not,
    ast.And, ast.Or, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE,
    ast.In, ast.NotIn, ast.Is, ast.IsNot,
)


def validate_retrieval(code: str) -> None:
    """Accept a small pure-Python subset; imports, I/O and introspection are absent."""
    if len(code.encode()) > 32_000:
        raise MCEError("Retrieval code exceeds 32 KB")
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise MCEError("Retrieval code is not valid Python") from exc
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise MCEError("Only one retrieve_context(query, files) function is allowed")
    function = tree.body[0]
    args = function.args
    if (function.name != "retrieve_context" or function.decorator_list
            or function.returns is not None
            or [arg.arg for arg in args.args] != ["query", "files"]
            or args.posonlyargs or args.kwonlyargs or args.vararg or args.kwarg
            or args.defaults or any(arg.annotation is not None for arg in args.args)):
        raise MCEError("Expected unannotated retrieve_context(query, files)")
    for node in ast.walk(tree):
        if not isinstance(node, _SAFE_NODES):
            raise MCEError("Unsupported retrieval syntax: " + type(node).__name__)
        if isinstance(node, ast.FunctionDef) and node is not function:
            raise MCEError("Nested functions are not allowed")
        if isinstance(node, ast.Name) and node.id.startswith("_"):
            raise MCEError("Private names are not allowed")
        if isinstance(node, ast.Attribute) and node.attr not in _SAFE_METHODS:
            raise MCEError("Unsupported retrieval attribute")
        if isinstance(node, ast.Call):
            safe = ((isinstance(node.func, ast.Name) and node.func.id in _SAFE_CALLS)
                    or (isinstance(node.func, ast.Attribute)
                        and node.func.attr in _SAFE_METHODS))
            if not safe or any(keyword.arg is None for keyword in node.keywords):
                raise MCEError("Unsupported retrieval call")


# The child gets only code, query and artifact strings, never dataset paths or env.
# Static validation runs before this bootstrap; resource limits contain runaway loops.
_RETRIEVAL_BOOTSTRAP = r'''
import builtins, json, resource, sys
resource.setrlimit(resource.RLIMIT_CPU, (1, 1))
resource.setrlimit(resource.RLIMIT_AS, (256 * 1024 * 1024, 256 * 1024 * 1024))
resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
resource.setrlimit(resource.RLIMIT_NOFILE, (8, 8))
payload = json.load(sys.stdin)
allowed = ("len", "str", "list", "tuple", "dict", "set", "sorted", "enumerate",
           "range", "min", "max", "sum", "any", "all")
scope = {"__builtins__": {k: getattr(builtins, k) for k in allowed}}
exec(compile(payload["code"], "<retrieval>", "exec"), scope)
answer = scope["retrieve_context"](payload["query"], payload["files"])
if not isinstance(answer, str) or len(answer.encode()) > payload["max_bytes"]:
    raise ValueError("retrieval must return a bounded string")
json.dump(answer, sys.stdout)
'''


@dataclass(frozen=True)
class ContextArtifact:
    """A complete candidate: markdown/text resources plus optional pure retriever."""

    files: Mapping[str, str] = field(default_factory=dict)
    max_bytes: int = 160_000

    def __post_init__(self) -> None:
        snapshot = dict(self.files)
        if len(snapshot) > 64:
            raise MCEError("Too many context files")
        for name, content in snapshot.items():
            if not isinstance(name, str) or not isinstance(content, str):
                raise MCEError("Artifact filenames and contents must be strings")
            path = PurePosixPath(name)
            if (not name or path.is_absolute() or ".." in path.parts or "\\" in name
                    or any(part.startswith(".") for part in path.parts)
                    or str(path) != name
                    or not (name.endswith((".md", ".txt", ".json"))
                            or name == "retrieve_context.py")):
                raise MCEError("Invalid context artifact path")
        stored_bytes = sum(len(name.encode()) + len(text.encode()) for name, text in snapshot.items())
        if stored_bytes > self.max_bytes:
            raise MCEError(f"Context artifact UTF-8 byte budget exceeded: actual={stored_bytes}, "
                           f"limit={self.max_bytes}, excess={stored_bytes - self.max_bytes}. "
                           "Shorten or merge redundant resources before adding content.")
        if "retrieve_context.py" in snapshot:
            validate_retrieval(snapshot["retrieve_context.py"])
        object.__setattr__(self, "files", MappingProxyType(snapshot))

    @property
    def digest(self) -> str:
        return _digest(self.files)

    def render(self, query: str, *, max_bytes: int = 120_000) -> str:
        resources = {name: text for name, text in self.files.items()
                     if name != "retrieve_context.py"}
        code = self.files.get("retrieve_context.py")
        if not code:
            answer = "\n\n".join(f"# {name}\n{text}" for name, text in sorted(resources.items()))
            rendered_bytes = len(answer.encode())
            if rendered_bytes > max_bytes:
                raise MCEError(f"Rendered context UTF-8 byte budget exceeded: actual={rendered_bytes}, "
                               f"limit={max_bytes}, excess={rendered_bytes - max_bytes}. "
                               "Shorten or merge resources; include headings and separators in the budget.")
            return answer
        validate_retrieval(code)
        payload = _json({"code": code, "query": query, "files": resources, "max_bytes": max_bytes})
        try:
            result = subprocess.run(
                [sys.executable, "-I", "-S", "-c", _RETRIEVAL_BOOTSTRAP],
                input=payload, text=True, capture_output=True, timeout=3,
                cwd="/", env={"LANG": "C.UTF-8"}, check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise MCEError("Retrieval exceeded runtime limit") from exc
        if result.returncode != 0:
            raise MCEError("Retrieval execution failed")
        answer = json.loads(result.stdout)
        if not isinstance(answer, str):
            raise MCEError("Retrieval did not return a string")
        return answer


@dataclass(frozen=True)
class EvaluationResult:
    score: float
    rollouts: Sequence[Mapping[str, Any]] = ()

    def __post_init__(self) -> None:
        if not math.isfinite(self.score):
            raise MCEError("Evaluation score must be finite")


class TaskEvaluator(Protocol):
    def __call__(self, context: ContextArtifact, split: Literal["train", "val"]) -> EvaluationResult:
        """Only train may return model-visible task feedback; never expose test data."""
        ...


class Completion(Protocol):
    def __call__(self, *, model: str, messages: list[dict[str, str]]) -> str:
        """Return plain text; enforce provider timeout, token/cost limits externally."""
        ...


@dataclass(frozen=True)
class MCEConfig:
    meta_model: str = "minimax/minimax-m2.1"
    base_model: str = "minimax/minimax-m2.1"
    iterations: int = 5
    patience: int = 2
    max_base_steps: int = 8
    max_llm_calls: int = 50
    max_artifact_bytes: int = 160_000
    max_prompt_bytes: int = 2_000_000
    min_improvement: float = 0.0
    evolve_skills: bool = True

    def __post_init__(self) -> None:
        if min(self.iterations, self.patience, self.max_base_steps, self.max_llm_calls,
               self.max_artifact_bytes, self.max_prompt_bytes) < 1:
            raise MCEError("Iteration, patience, call and byte limits must be positive")
        if self.min_improvement < 0 or not math.isfinite(self.min_improvement):
            raise MCEError("Minimum improvement must be finite and nonnegative")

    @property
    def model_provenance(self) -> str:
        if self.meta_model == self.base_model == "minimax/minimax-m2.1":
            return "Original MCE agent model IDs; provider route/version still require external verification."
        return ("Controlled reimplementation: agent model(s) differ from original MCE MiniMax M2.1; "
                "do not label results as an exact original-model reproduction.")


@dataclass(frozen=True)
class MCEResult:
    context: ContextArtifact
    skill: str | None
    score: float
    best_iteration: int
    history: tuple[Mapping[str, Any], ...]
    stop_reason: str
    llm_calls: int


_META_PROMPT = """You are the MCE meta-agent. Evolve the context-ENGINEERING skill,
not an answer to an individual task. Analyze the complete candidate history,
including unsuccessful candidates, skills, context artifacts and train/validation
aggregate scores. Propose a complete reusable learning procedure: error analysis,
representation, retrieval, update/pruning and generalization checks. Base-agent
will warm-start from the previous best context. Only training feedback is available;
never request validation answers, test data, external files or credentials.
Return one JSON object {"skill": "# Skill Overview\\n..."} without code fences.
"""
_BASE_PROMPT = """You are the MCE base-agent: engineer context artifacts from TRAINING
rollouts using the supplied skill. You are not the task solver. Warm-start from
the supplied previous-best artifact and preserve useful knowledge. Generalize
errors into reusable guidance; prune misleading or duplicated context.
Use only this bounded in-memory workspace; no external file, network or shell access.
Return exactly one JSON action per turn:
{"action":"list"}; {"action":"read","path":"rules.md"};
{"action":"write","path":"rules.md","content":"..."};
{"action":"delete","path":"rules.md"}; {"action":"finish"}.
Alternatively finish atomically with {"files":{"rules.md":"..."}} (complete bundle).
Allowed resources: .md/.txt/.json. Optional retrieve_context.py must contain only
def retrieve_context(query, files): returning a string. It receives a dictionary
of resource texts; no imports, I/O, globals, private attributes or annotations.
Pure operations: len,str,list,tuple,dict,set,sorted,enumerate,range,min,max,sum,any,all;
string lower,casefold,split,strip,startswith,endswith,join,replace,find,count;
dict get/items/keys/values; list append/extend. No arbitrary execution tools.
Never request validation labels, test data or credentials.
Respect context_constraints for both stored files and rendered solver context.
Rendered markdown includes '# filename' headings and blank-line separators.
Shorten or consolidate redundant resources when space is limited; leave headroom.
Only the supplied skill guides your engineering procedure; do not copy it into solver context.
"""


class MCELearner:
    def __init__(self, config: MCEConfig, complete: Completion,
                 evaluator: TaskEvaluator, workspace: str | Path):
        self.config = config
        self.complete = complete
        self.evaluator = evaluator
        self.workspace = Path(workspace)
        self._calls = 0

    def _constraints(self, files: Mapping[str, str]) -> dict[str, Any]:
        stored = sum(len(name.encode()) + len(text.encode()) for name, text in files.items())
        resources = {name: text for name, text in files.items() if name != "retrieve_context.py"}
        rendered = len("\n\n".join(f"# {name}\n{text}" for name, text in sorted(resources.items())).encode())
        return {"measurement": "UTF-8 bytes; stored includes filenames; rendered includes headings/separators",
                "max_stored_bytes": self.config.max_artifact_bytes,
                "max_rendered_bytes": self.config.max_artifact_bytes,
                "current_stored_bytes": stored,
                "remaining_stored_bytes": self.config.max_artifact_bytes - stored,
                "default_rendered_bytes": rendered,
                "default_render_remaining_bytes": self.config.max_artifact_bytes - rendered,
                "retriever_present": "retrieve_context.py" in files,
                "max_base_steps": self.config.max_base_steps}

    def _call(self, path: Path, model: str, messages: list[dict[str, str]]) -> str:
        request_hash = _digest({"model": model, "messages": messages})
        if path.exists():
            cached = _load(path)
            if cached["request_hash"] != request_hash:
                raise MCEError("Cached model request differs; use a new workspace")
            return cached["response"]
        if len(_json(messages).encode()) > self.config.max_prompt_bytes:
            raise MCEStop("Prompt budget reached")
        if self._calls >= self.config.max_llm_calls:
            raise MCEStop("Model call budget reached")
        self._calls += 1
        _save(self.workspace / "calls.json", {"attempted_calls": self._calls})
        response = self.complete(model=model, messages=messages)
        if not isinstance(response, str):
            raise MCEError("Completion callback must return a string")
        _save(path, {"request_hash": request_hash, "model": model, "response": response})
        return response

    def _evaluate(self, directory: Path, context: ContextArtifact,
                  split: Literal["train", "val"]) -> EvaluationResult:
        path = directory / (split + ".json")
        if path.exists():
            cached = _load(path)
            if cached["context_digest"] != context.digest:
                raise MCEError("Cached evaluation context differs")
            return EvaluationResult(cached["score"], cached.get("rollouts", ()))
        result = self.evaluator(context, split)
        if not isinstance(result, EvaluationResult):
            raise MCEError("Evaluator must return EvaluationResult")
        # Validation answers and trajectories are discarded, even if callback supplies them.
        value: dict[str, Any] = {"context_digest": context.digest, "score": result.score}
        if split == "train":
            value["rollouts"] = list(result.rollouts)
        _save(path, value)
        return EvaluationResult(result.score, result.rollouts if split == "train" else ())

    def _engineer(self, directory: Path, skill: str, prior: ContextArtifact,
                  rollouts: Sequence[Mapping[str, Any]], task: str,
                  trace: list[dict[str, Any]]) -> ContextArtifact:
        files = dict(prior.files)
        messages = [{"role": "system", "content": _BASE_PROMPT},
                    {"role": "user", "content": _json({"task": task, "skill": skill,
                        "prior_best_files": files, "training_rollouts": list(rollouts),
                        "context_constraints": self._constraints(files)})}]
        for step in range(1, self.config.max_base_steps + 1):
            text = self._call(directory / f"base_call_{step:03d}.json", self.config.base_model, messages)
            messages.append({"role": "assistant", "content": text})
            action: Any = None
            try:
                action = json.loads(text)
                if not isinstance(action, dict):
                    raise MCEError("Expected a JSON action object")
                if "files" in action:
                    candidate = ContextArtifact(action["files"], self.config.max_artifact_bytes)
                    candidate.render("artifact validation probe", max_bytes=self.config.max_artifact_bytes)
                    trace.append({"step": step, "action": "finish_bundle", "files": sorted(candidate.files)})
                    return candidate
                operation = action.get("action")
                if operation == "finish":
                    candidate = ContextArtifact(files, self.config.max_artifact_bytes)
                    candidate.render("artifact validation probe", max_bytes=self.config.max_artifact_bytes)
                    trace.append({"step": step, "action": "finish", "files": sorted(candidate.files)})
                    return candidate
                if operation == "list":
                    feedback: Any = {"files": sorted(files)}
                elif operation == "read":
                    feedback = {"content": files[action["path"]]}
                elif operation == "write":
                    proposed = dict(files)
                    proposed[action["path"]] = action["content"]
                    files = dict(ContextArtifact(proposed, self.config.max_artifact_bytes).files)
                    feedback = {"written": action["path"]}
                elif operation == "delete":
                    del files[action["path"]]
                    feedback = {"deleted": action["path"]}
                else:
                    raise MCEError("Unknown workspace action")
            except (ValueError, KeyError, TypeError) as exc:
                feedback = {"error": str(exc) if isinstance(exc, MCEError) else "Invalid JSON/action/path"}
            feedback["context_constraints"] = self._constraints(files)
            trace.append({"step": step,
                          "action": action.get("action", "invalid") if isinstance(action, dict) else "invalid",
                          "feedback": feedback if "content" not in feedback else {"read_chars": len(feedback["content"])}})
            messages.append({"role": "user", "content": _json(feedback)})
        raise MCEError("Base-agent failed to finish within step budget")

    def _bundle(self, directory: Path, context: ContextArtifact, skill: str | None,
                metadata: Mapping[str, Any]) -> None:
        # bundle.json is canonical; materialized files are for inspection only.
        _save(directory / "bundle.json", {"files": context.files, "skill": skill,
              "context_digest": context.digest, "metadata": dict(metadata)})
        for name, content in context.files.items():
            path = directory / "context" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
        if skill is not None:
            (directory / "SKILL.md").write_text(skill, encoding="utf-8")

    def run(self, task_spec: str, *, resume: bool = False) -> MCEResult:
        """Run offline evolution, saving stages and best paired context/skill.

        The evaluator is trusted to isolate datasets and enforce task/rollout limits.
        Validation exposes only an aggregate score. There is deliberately no test API.
        """
        self.workspace.mkdir(parents=True, exist_ok=True)
        manifest_path = self.workspace / "manifest.json"
        manifest = {"format_version": 1, "task_spec_hash": _digest(task_spec),
                    "config": asdict(self.config), "provenance": self.config.model_provenance}
        if manifest_path.exists():
            if not resume:
                raise MCEError("Workspace already exists; use resume or choose a new workspace")
            if _load(manifest_path) != manifest:
                raise MCEError("Resume task/config differs from saved run")
        else:
            _save(manifest_path, manifest)
        calls_path = self.workspace / "calls.json"
        self._calls = _load(calls_path)["attempted_calls"] if calls_path.exists() else 0
        baseline = ContextArtifact({}, self.config.max_artifact_bytes)
        baseline_score = self._evaluate(self.workspace / "baseline", baseline, "val").score
        self._bundle(self.workspace / "baseline", baseline, None, {"val_score": baseline_score})
        best, best_skill, best_score, best_iteration = baseline, None, baseline_score, 0
        history: list[dict[str, Any]] = []
        stale = 0
        stop_reason = "iteration_limit"
        fixed_skill: str | None = None
        for iteration in range(1, self.config.iterations + 1):
            directory = self.workspace / f"iteration_{iteration:03d}"
            directory.mkdir(exist_ok=True)
            record_path = directory / "record.json"
            if record_path.exists():
                record = _load(record_path)
            else:
                record = {"iteration": iteration, "prior_best_iteration": best_iteration,
                          "prior_context_digest": best.digest, "skill": None, "status": "failed",
                          "engineering_trace": []}
                candidate: ContextArtifact | None = None
                try:
                    if self.config.evolve_skills or fixed_skill is None:
                        messages = [{"role": "system", "content": _META_PROMPT},
                                    {"role": "user", "content": _json({"task": task_spec,
                                        "history": history, "prior_best_files": best.files,
                                        "context_constraints": self._constraints(best.files)})}]
                        answer = json.loads(self._call(directory / "meta_call.json", self.config.meta_model, messages))
                        skill = answer["skill"]
                        if not isinstance(skill, str) or not skill.strip() or len(skill.encode()) > 64_000:
                            raise MCEError("Meta-agent must produce a bounded nonempty skill")
                    else:
                        skill = fixed_skill
                    record["skill"] = skill
                    # Rollout is deliberately after skill creation, on PRIOR BEST.
                    rollout = self._evaluate(directory / "prior_rollout", best, "train")
                    candidate = self._engineer(directory, skill, best, rollout.rollouts,
                                               task_spec, record["engineering_trace"])
                    record.update(status="pending_evaluation", files=candidate.files,
                                  context_digest=candidate.digest)
                    self._bundle(directory, candidate, skill, record)
                    train = self._evaluate(directory / "candidate", candidate, "train")
                    record["train_score"] = train.score
                    validation = self._evaluate(directory / "candidate", candidate, "val")
                    record.update(status="complete", val_score=validation.score)
                except MCEStop as exc:
                    record.update(status="stopped", error=type(exc).__name__)
                    if candidate is not None:
                        self._bundle(directory, candidate, record["skill"], record)
                    _save(record_path, record)
                    history.append(record)
                    stop_reason = "budget_or_adapter_stop"
                    break
                except Exception as exc:
                    # Provider/evaluator exceptions can include secrets: keep only type.
                    record.update(status="failed", error=type(exc).__name__)
                if candidate is not None:
                    self._bundle(directory, candidate, record["skill"], record)
                _save(record_path, record)
            if (record["iteration"] != iteration
                    or record["prior_context_digest"] != best.digest):
                raise MCEError("Checkpoint iteration/prior-context chain differs")
            if record["status"] == "complete":
                restored = ContextArtifact(record["files"], self.config.max_artifact_bytes)
                if restored.digest != record["context_digest"]:
                    raise MCEError("Checkpoint context digest differs")
                EvaluationResult(record["train_score"])
                EvaluationResult(record["val_score"])
            if record.get("skill") is not None and fixed_skill is None:
                fixed_skill = record["skill"]
            history.append(record)
            if record["status"] == "stopped":
                stop_reason = "budget_or_adapter_stop"
                break
            if (record["status"] == "complete"
                    and record["val_score"] > best_score + self.config.min_improvement):
                best = ContextArtifact(record["files"], self.config.max_artifact_bytes)
                best_skill, best_score, best_iteration = record["skill"], record["val_score"], iteration
                stale = 0
                self._bundle(self.workspace / "best", best, best_skill, record)
            else:
                stale += 1
            _save(self.workspace / "state.json", {"best_iteration": best_iteration,
                  "best_score": best_score, "history": history, "stale": stale})
            if stale >= self.config.patience:
                stop_reason = "validation_patience"
                break
        self._bundle(self.workspace / "best", best, best_skill,
                     {"best_iteration": best_iteration, "val_score": best_score})
        _save(self.workspace / "result.json", {"best_iteration": best_iteration,
              "score": best_score, "stop_reason": stop_reason, "llm_calls": self._calls,
              "context_digest": best.digest, "history": history})
        return MCEResult(best, best_skill, best_score, best_iteration,
                         tuple(history), stop_reason, self._calls)
