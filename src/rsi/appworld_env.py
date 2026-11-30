"""AppWorld's real REPL and official evaluator, without an upstream LLM client.

The ReAct prompt, message delimiters, and first-Python-block convention follow
ACE's pinned AppWorld implementation. The model/provider and learning loops are
owned by the caller. No reference solution or grading report enters reset/step.
AppWorld changes process-global clocks and database caches: use one active
environment per process, and separate worker processes for parallel tasks.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
from typing import Any, Mapping, Sequence


APPWORLD_COMMIT = "9f3e92155345a9159f3a8b25abc334eeca05b545"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = PROJECT_ROOT / ".appworld"
VENDOR_ROOT = PROJECT_ROOT / "vendor" / "ace-appworld"
OFFICIAL_SPLITS = frozenset({"train", "dev", "test_normal", "test_challenge"})


def _configure(root: str | Path) -> None:
    root = Path(root).resolve()
    os.environ["APPWORLD_ROOT"] = str(root)
    # AppWorld's path-store module otherwise auto-loads .env at import time.
    # This adapter never needs provider credentials or project .env files.
    os.environ["PYTHON_DOTENV_DISABLED"] = "1"
    try:
        from appworld.common.path_store import path_store
    except ImportError as exc:
        raise RuntimeError(
            "AppWorld is unavailable. Run scripts/setup_appworld.sh and use "
            "the resulting Python 3.11 environment."
        ) from exc
    path_store.update_root(str(root))


def list_task_ids(root: str | Path = DEFAULT_ROOT, split: str = "train") -> list[str]:
    """Read official split membership only; do not inspect reference answers."""
    if split not in OFFICIAL_SPLITS:
        raise ValueError(f"Unsupported AppWorld split: {split!r}")
    _configure(root)
    from appworld import load_task_ids
    return list(load_task_ids(dataset_name=split))


def select_scenarios(task_ids: Sequence[str], count: int, seed: int = 42) -> list[str]:
    """Select complete scenario groups; SGC on partial scenarios is misleading."""
    import random
    if count <= 0:
        raise ValueError("Scenario count must be positive")
    groups: dict[str, list[str]] = {}
    for task_id in task_ids:
        groups.setdefault(task_id.rsplit("_", 1)[0], []).append(task_id)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    return [task_id for key in keys[:count] for task_id in sorted(groups[key])]


def extract_react_code(text: str) -> tuple[str, str]:
    """Match the pinned official ignore_multiple_calls=True parsing behavior."""
    full = re.search(r"```python\n(.*?)```", text, flags=re.DOTALL)
    if full:
        return full.group(1).strip(), text[:full.end()]
    partial = re.match(r".*```python\n(.*)", text, flags=re.DOTALL)
    if partial:
        fixed = text + ("" if text.endswith("\n") else "\n") + "```"
        return partial.group(1).strip(), fixed
    return "", text


def _text_to_messages(text: str) -> list[dict[str, str]]:
    markers = list(re.finditer(r"^(USER|ASSISTANT|SYSTEM):\n", text, re.MULTILINE))
    if not markers or text[:markers[0].start()].strip():
        raise ValueError("Official prompt must start with a role delimiter")
    result = []
    for index, marker in enumerate(markers):
        end = markers[index + 1].start() if index + 1 < len(markers) else len(text)
        result.append({"role": marker.group(1).lower(), "content": text[marker.end():end]})
    return result


class AppWorldEnv:
    def __init__(
        self,
        root: str | Path = DEFAULT_ROOT,
        experiment_name: str = "rsi",
        split: str = "train",
        max_steps: int = 40,
        timeout_seconds: int = 100,
        seed: int = 123,
        prompt_variant: str = "matched",
        max_history_chars: int = 50000,
    ) -> None:
        if max_steps <= 0 or timeout_seconds <= 0:
            raise ValueError("Step and timeout bounds must be positive")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", experiment_name):
            raise ValueError("experiment_name must be a simple directory name")
        if prompt_variant not in {"matched", "upstream"}:
            raise ValueError("prompt_variant must be matched or upstream")
        self.root = Path(root).resolve()
        self.experiment_name = experiment_name
        self.split = split
        self.max_steps = max_steps
        self.timeout_seconds = timeout_seconds
        self.seed = seed
        self.prompt_variant = prompt_variant
        self.max_history_chars = max_history_chars
        self.world: Any = None
        self.task_id: str | None = None
        self.steps = 0
        self.done = False
        self.messages: list[dict[str, str]] = []
        self._instruction_message_count = 0
        self._allowed_ids: set[str] | None = None

    def reset(self, task_id: str, playbook: str = "") -> dict[str, Any]:
        self.close()
        _configure(self.root)
        if self._allowed_ids is None:
            self._allowed_ids = set(list_task_ids(self.root, self.split))
        if task_id not in self._allowed_ids:
            raise ValueError(f"Task {task_id!r} does not belong to split {self.split!r}")
        from appworld import AppWorld
        from jinja2 import StrictUndefined, Template
        self.world = AppWorld(
            task_id=task_id,
            experiment_name=self.experiment_name,
            random_seed=self.seed,
            timeout_seconds=self.timeout_seconds,
            max_interactions=self.max_steps,
            load_ground_truth=True,
            ground_truth_mode="minimal",
            raise_on_unsafe_syntax=True,
            null_patch_unsafe_execution=True,
        )
        self.task_id = task_id
        self.steps, self.done = 0, False
        prompts = VENDOR_ROOT / "experiments" / "prompts"
        # matched: the same original ReAct demonstrations in every arm, with
        # only the learned context appended; upstream: ACE's longer demos.
        template_name = (
            "appworld_react_generator_prompt.txt"
            if self.prompt_variant == "upstream" and playbook else "react.txt"
        )
        template = Template((prompts / template_name).read_text(), undefined=StrictUndefined)
        rendered = template.render(
            input_str=self.world.task.instruction,
            main_user=self.world.task.supervisor,
            app_descriptions=json.dumps(
                [{"name": key, "description": val}
                 for key, val in self.world.task.app_descriptions.items()], indent=1,
            ),
            playbook=playbook,
        ).lstrip()
        self.messages = _text_to_messages(rendered)
        if playbook and self.prompt_variant == "matched":
            self.messages[-1]["content"] += (
                "\n\nReusable context from training tasks:\n"
                "### PLAYBOOK BEGIN\n" + playbook + "\n### PLAYBOOK END\n"
            )
        self._instruction_message_count = len(self.messages)
        return {"task_id": task_id, "instruction": self.world.task.instruction,
                "messages": [dict(message) for message in self.messages]}

    @property
    def trimmed_messages(self) -> list[dict[str, str]]:
        """Official ReAct history policy: trim old observations before actions.

        The task prompt and last five history messages are retained. Prompt
        length is bounded separately by the caller's context/token budget.
        """
        import copy
        messages = copy.deepcopy(self.messages)
        prompt = messages[:self._instruction_message_count]
        history = messages[self._instruction_message_count:]
        for message in history[:-5]:
            if sum(len(item["content"]) for item in history) <= self.max_history_chars:
                break
            if message["role"] == "user" and message["content"].startswith("Output:"):
                message["content"] = "Output:\n```\n[NOT SHOWN FOR BREVITY]```\n\n"
        while len(history) > 5 and sum(len(item["content"]) for item in history) > self.max_history_chars:
            history = history[2:]
        return prompt + history

    def step(self, assistant_text: str) -> dict[str, Any]:
        if self.world is None or self.done:
            raise RuntimeError("Call reset before stepping an active task")
        code, fixed_text = extract_react_code(assistant_text)
        self.messages.append({"role": "assistant", "content": fixed_text + "\n\n"})
        observation = self.world.execute(code)
        self.steps += 1
        self.done = bool(self.world.task_completed()) or self.steps >= self.max_steps
        self.messages.append({"role": "user", "content": "Output:\n```\n" + observation + "```\n\n"})
        return {"code": code, "assistant_text": fixed_text, "observation": observation,
                "done": self.done, "steps": self.steps}

    def score(self, include_feedback: bool = False) -> dict[str, Any]:
        """Official final scoring; detailed learning feedback is training-only.

        tracker is evaluator data for aggregate_scores, never solver input.
        Caller must not send validation/test tracker details to an optimizer.
        """
        if self.world is None:
            raise RuntimeError("No task is active")
        if include_feedback and self.split != "train":
            raise PermissionError("Detailed feedback is restricted to the training split")
        result = self.world.evaluate(suppress_errors=True)
        tracker, report = result if isinstance(result, tuple) else (result, "")
        output = {"task_id": self.task_id, "success": bool(tracker.success),
                  "tracker": tracker.to_dict(stats_only=False)}
        if include_feedback:
            output["report"] = report
        return output

    def training_reference(self) -> str:
        """Optional training-only supervision for ACE's with-GT setting."""
        if self.split != "train":
            raise PermissionError("Reference solutions are restricted to training")
        if self.world is None:
            raise RuntimeError("No task is active")
        from appworld.ground_truth import GroundTruth
        return GroundTruth.load(self.task_id, mode="full").compiled_solution_code

    def close(self) -> None:
        if self.world is not None:
            self.world.close()
            self.world = None

    def __enter__(self) -> "AppWorldEnv":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


def aggregate_scores(task_id_to_tracker: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Compute official TGC and SGC percentages; never average per-task SGC."""
    if not task_id_to_tracker:
        raise ValueError("Cannot score an empty task set")
    from appworld.evaluator import Metric, TestTracker
    trackers = {task_id: TestTracker.from_dict(dict(data))
                for task_id, data in task_id_to_tracker.items()}
    # Upstream's include_details=False branch pops nonexistent top-level keys.
    return Metric.compute_metrics(trackers, include_details=True)["aggregate"]


def smoke_check(root: str | Path = DEFAULT_ROOT) -> dict[str, Any]:
    """Exercise real training REPL/reset/scoring without an LLM or API key."""
    ids = list_task_ids(root, "train")
    if not ids:
        raise RuntimeError("No official training tasks are installed")
    task_id = ids[0]
    with AppWorldEnv(root, "adapter-smoke", "train", max_steps=4) as env:
        view = env.reset(task_id)
        assert view["messages"] and view["instruction"]
        assert all("GROUND_TRUTH_CODE_START" not in x["content"] for x in view["messages"])
        first = env.step("```python\nx = 6 * 7\nprint(x)\n```\n")
        assert "42" in first["observation"]
        second = env.step("```python\nprint(x + 1)\n```\n")
        assert "43" in second["observation"]
        score = env.score(include_feedback=True)
        metrics = aggregate_scores({task_id: score["tracker"]})
        env.reset(task_id)
        reset_check = env.step("```python\nprint('x' in globals())\n```\n")
        assert "False" in reset_check["observation"], "REPL state survived task reset"
        env.reset(task_id)
        canonical = env.training_reference() + "\nsolution(apis, requester)"
        finished = env.step("```python\n" + canonical + "\n```\n")
        reference_score = env.score()
        assert finished["done"] and reference_score["success"], "Canonical training solution did not pass"
        reference_metrics = aggregate_scores({task_id: reference_score["tracker"]})
    return {"task_id": task_id, "repl_persistence": True, "reset_isolation": True,
            "unattempted_task_metrics": metrics, "canonical_training_reference_metrics": reference_metrics,
            "note": "Environment verification using a training reference; not model performance.",
            "llm_calls": 0}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.smoke:
        parser.error("Use --smoke for the no-API integration check")
    results = smoke_check(args.root)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
