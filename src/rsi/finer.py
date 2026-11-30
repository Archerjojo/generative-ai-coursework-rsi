"""Pinned MCE FiNER adapter: one-shot solving, official scoring, split gates."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Callable, Iterable


PINNED_REVISION = "c63300daef93404e22e2569b3d08e72843e7123b"
SPLITS = frozenset({"train", "val", "test"})
Complete = Callable[..., str]
Context = str | Callable[[str], str]
SOLVER_TEMPLATE = '''You are an expert domain problem solver.

Task Context:
{task_context}

Instructional Context:
{playbook_context}

Question: {question}

You MUST respond with a valid JSON object containing exactly two fields:
1. "reasoning": Your step-by-step analysis
2. "final_answer": Your concise final answer
'''


@dataclass(frozen=True)
class FinerExample:
    id: str
    query: str
    label: str
    split: str = "train"
    context: str = ""


def _check_split(split: str, allow_test: bool = False) -> None:
    if split not in SPLITS:
        raise ValueError(f"Unknown FiNER split: {split!r}")
    if split == "test" and not allow_test:
        raise PermissionError("Test split is frozen; set allow_test=True explicitly")


def _verify_file(root: Path, name: str, manifest: dict) -> bytes:
    metadata = manifest.get("files", {}).get(name)
    if not isinstance(metadata, dict) or not isinstance(metadata.get("sha256"), str):
        raise ValueError(f"Manifest lacks a SHA-256 for {name}")
    content = (root / name).read_bytes()
    if hashlib.sha256(content).hexdigest() != metadata["sha256"]:
        raise ValueError(f"FiNER integrity mismatch for {name}")
    return content


def _literal_assignment(source: str, variable: str) -> str:
    """Read an upstream constant without importing or executing its module."""
    for node in ast.parse(source).body:
        value = None
        if isinstance(node, ast.Assign):
            names = [target.id for target in node.targets if isinstance(target, ast.Name)]
            if variable in names:
                value = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id == variable:
                value = node.value
        if value is not None:
            result = ast.literal_eval(value)
            if not isinstance(result, str):
                raise ValueError(f"{variable} must be an upstream string literal")
            return result
    raise ValueError(f"Upstream context source does not define {variable}")


def load_examples(data_root: str | Path, split: str, limit: int | None = None,
                  allow_test: bool = False) -> list[FinerExample]:
    """Load official rows; train excludes manifest-marked val overlaps first."""
    _check_split(split, allow_test)
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 0):
        raise ValueError("limit must be a nonnegative integer or None")
    root = Path(data_root)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("revision") != PINNED_REVISION:
        raise ValueError("FiNER manifest revision does not match the pinned source")
    content = _verify_file(root, f"{split}.jsonl", manifest)
    context_source = _verify_file(root, "upstream_finer_context.py", manifest)
    context = _literal_assignment(context_source.decode("utf-8"), "FINER_CONTEXT")
    lines = [line for line in content.decode("utf-8").splitlines() if line.strip()]
    if manifest["files"][f"{split}.jsonl"].get("count") != len(lines):
        raise ValueError(f"FiNER row count mismatch for {split}")
    excluded_ids: set[str] = set()
    if split == "train":
        exclusions = manifest.get("train_excluded_ids_for_validation_overlap")
        if (not isinstance(exclusions, list)
                or any(not isinstance(value, str) for value in exclusions)
                or len(set(exclusions)) != len(exclusions)):
            raise ValueError("Manifest lacks a valid validation-overlap exclusion list")
        excluded_ids = set(exclusions)
        if not excluded_ids <= {str(index) for index in range(len(lines))}:
            raise ValueError("Manifest contains out-of-range excluded training IDs")
        if manifest.get("effective_train_count") != len(lines) - len(excluded_ids):
            raise ValueError("Manifest effective training count is inconsistent")
    examples = []
    for ordinal, line in enumerate(lines):
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"{split} row {ordinal}: expected an object")
        query, label = row.get("question"), row.get("target")
        if not isinstance(query, str) or not query.strip():
            raise ValueError(f"{split} row {ordinal}: question must be nonempty text")
        if not isinstance(label, str) or not label.strip():
            raise ValueError(f"{split} row {ordinal}: target must be nonempty text")
        if str(ordinal) not in excluded_ids:
            examples.append(FinerExample(str(ordinal), query, label, split, context))
    return examples if limit is None else examples[:limit]


def solver_messages(example: FinerExample, context: Context = "") -> list[dict[str, str]]:
    """Original MCE one-shot prompt; a context function receives only the query."""
    instructional = context(example.query) if callable(context) else context
    if not isinstance(instructional, str):
        raise TypeError("Context must be a string or query -> string callable")
    prompt = SOLVER_TEMPLATE.format(task_context=example.context,
                                    playbook_context=instructional, question=example.query)
    return [{"role": "user", "content": prompt}]


def parse_model_output(text: str) -> dict[str, str] | None:
    """Parse the official reasoning/final_answer JSON envelope without retries."""
    if not isinstance(text, str):
        raise TypeError("Model responses must be strings")
    candidates = re.findall(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL)
    candidates.append(text)
    candidates.extend(re.findall(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", text))
    for candidate in candidates:
        try:
            payload = json.loads(candidate)
        except (ValueError, TypeError):
            continue
        if (isinstance(payload, dict) and isinstance(payload.get("reasoning"), str)
                and isinstance(payload.get("final_answer"), str)):
            return {"reasoning": payload["reasoning"],
                    "final_answer": payload["final_answer"]}
    return None


def parse_prediction(text: str) -> list[str]:
    """Full-answer comma splitting, lowercasing, and stripping, as upstream."""
    if not isinstance(text, str):
        raise TypeError("FiNER predictions must be strings")
    return [token.lower().strip() for token in text.split(",")]


def score_prediction(text: str, label: str) -> float:
    """Upstream token accuracy; safe literal_eval replaces unsafe eval calls."""
    predictions = parse_prediction(text)
    labels = parse_prediction(label)
    predictions = predictions[:len(labels)]
    predictions += [""] * (len(labels) - len(predictions))
    correct = 0
    for prediction, target in zip(predictions, labels):
        try:
            target = ast.literal_eval(target)
            prediction = ast.literal_eval(prediction.replace(",", "").replace("$", ""))
        except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
            pass
        correct += prediction == target
    return correct / len(labels)


def _solve(example: FinerExample, context: Context, complete: Complete, model: str) -> dict:
    messages = solver_messages(example, context)
    raw = complete(model=model, messages=messages)
    parsed = parse_model_output(raw)
    return {"raw": raw, "messages": messages,
            "reasoning": parsed["reasoning"] if parsed is not None else "",
            "prediction": parsed["final_answer"] if parsed is not None else "",
            "format_error": parsed is None,
            "score": score_prediction(parsed["final_answer"], example.label)
                     if parsed is not None else 0.0}


def generate_rollout(example: FinerExample, context: Context, complete: Complete,
                     model: str) -> dict:
    """One solver call for one labelled training rollout; no parsing retries."""
    if example.split != "train":
        raise PermissionError("Labelled rollouts are permitted only for the training split")
    return {"id": example.id, "query": example.query, "label": example.label,
            "split": "train", **_solve(example, context, complete, model)}


def evaluate(examples: Iterable[FinerExample], context: Context, complete: Complete,
             model: str, *, split: str, allow_test: bool = False, record_scores: bool = False) -> dict:
    """Mean per-example token accuracy; only train returns labelled rollouts."""
    _check_split(split, allow_test)
    items = list(examples)
    if any(example.split != split for example in items):
        raise ValueError("Every example must belong to the requested evaluation split")
    scores: list[float] = []
    rollouts: list[dict] = []
    per_example_scores: list[dict] = []
    format_errors = 0
    for example in items:
        if split == "train":
            result = generate_rollout(example, context, complete, model)
            rollouts.append(result)
        else:
            result = _solve(example, context, complete, model)
        scores.append(result["score"])
        format_errors += result["format_error"]
        if record_scores:
            per_example_scores.append({"id": example.id, "score": result["score"],
                                       "format_error": result["format_error"]})
    summary = {"split": split, "count": len(scores),
               "correct": sum(score == 1.0 for score in scores),
               "score_sum": sum(scores), "format_errors": format_errors,
               "score": sum(scores) / len(scores) if scores else 0.0}
    if split == "train":
        summary["rollouts"] = rollouts
    if record_scores:
        summary["per_example_scores"] = per_example_scores
    return summary
