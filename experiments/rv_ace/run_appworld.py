"""AppWorld runner for RV-ACE (stage 3 in experiments/rv_ace/README.md).

Reuses the dual-GPU orchestrator of the formal AppWorld study (the original
``run_experiment.py`` in the ``base_dir`` recorded in
experiments/appworld_formal_retrain/plan.json) for provider files, model
services, sharded test evaluation and merging. Only the training arm is new.
Run on the Linux host with the AppWorld Python recorded in that plan.

  init       write <base>/plan.json (arms=["rv_ace"]) and protocols/rv_ace.json (0 model calls)
  offline    source/ID/prompt checks + tracker field check on saved episodes (0 model calls)
  selfcheck  determinism: two train tasks twice with fresh caches and episode dirs
  stage1     train rv_ace on one GPU, then freeze (writes all_frozen.json)
  stage2     evaluate the frozen rv_ace on test_normal + test_challenge across both GPUs
  analyze    paired scenario bootstrap against results/appworld/paired_test_tasks.csv
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPO_PLAN = ROOT / "experiments" / "appworld_formal_retrain" / "plan.json"
ARM = "rv_ace"
SPLITS = ("test_normal", "test_challenge")
# 预先登记的 AppWorld 门控参数：k=2、只在 P′ 下做回归、不重试（保持上游提示词逐字不变）
RV_APPWORLD = {"regression_k": 2, "regression_mode": "after_only", "verify_retries": 0,
               "admission": "replay", "admission_rate": None, "anti_memorization_ngram": 8,
               "number_filter": False, "max_replay_calls": 100, "seed": 20261201}
TASK_SPEC = "appworld: offline context learning. Only training feedback is available."


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def default_orchestrator() -> Path:
    return Path(read_json(REPO_PLAN)["base_dir"]) / "run_experiment.py"


def partial_score(tracker: dict[str, Any], success: bool) -> float:
    """Unit-test pass fraction of a TRAIN episode; 1.0 exactly when the task succeeded."""
    if success:
        return 1.0
    passes, failures = tracker.get("passes"), tracker.get("failures")
    if isinstance(passes, list) and isinstance(failures, list) and passes + failures:
        fraction = len(passes) / (len(passes) + len(failures))
    elif isinstance(tracker.get("num_tests"), int) and tracker["num_tests"] > 0 \
            and isinstance(tracker.get("pass_count"), int):
        fraction = tracker["pass_count"] / tracker["num_tests"]
    else:
        raise ValueError("AppWorld tracker has no unit-test pass/fail information")
    # 未成功的任务不能得满分，保证“得分为 1”与“任务成功”等价
    return min(fraction, 0.999)


def load_orchestrator(orchestrator: Path, base: Path):
    """Import the original orchestrator and point its globals at the RV study."""
    spec = importlib.util.spec_from_file_location("rv_appworld_orchestrator", orchestrator)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ORIGINAL_BASE = module.BASE
    module.BASE = base
    module.RUNS_DIR = base / "runs"
    module.STATUS_DIR = base / "status"
    module.PLAN = read_json(base / "plan.json")
    if Path(module.PLAN["project_dir"]) != module.PROJECT:
        raise SystemExit("RV plan points at a different isolated project snapshot")
    sys.path.insert(0, str(module.PROJECT / "src"))
    sys.path.insert(1, str(HERE))
    return module


@contextmanager
def services(orch, launch: bool):
    """Optionally start/stop the original dual-GPU model services."""
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1"}
    original = orch.ORIGINAL_BASE
    if launch:
        subprocess.run([orch.RUNTIME["model_python"], str(original / "launch_services.py")],
                       cwd=original, env=env, check=True)
    try:
        yield
    finally:
        if launch:
            subprocess.run([orch.RUNTIME["model_python"], str(original / "stop_services.py")],
                           cwd=original, env=env, check=False)


def require_runtime(orch) -> None:
    if sys.executable != orch.RUNTIME["appworld_python"]:
        raise SystemExit(f"Run with {orch.RUNTIME['appworld_python']}, got {sys.executable}")


# ---------------------------------------------------------------- init / offline

def cmd_init(base: Path, orchestrator: Path) -> None:
    original = orchestrator.parent
    if (base / "plan.json").exists():
        raise SystemExit("plan.json already exists; a pre-registration is never replaced")
    parent = read_json(original / "plan.json")
    protocol = read_json(original / "protocols" / "ace.json")
    plan = {**parent,
            "experiment_id": "rv_ace_appworld_v1",
            "created_utc": now(),
            "base_dir": str(base),
            "arms": [ARM],
            "selection_policy": parent["selection_policy"] + "; RV-ACE arm trained and frozen before its test evaluation",
            "parent_experiment": {"experiment_id": parent["experiment_id"],
                                  "plan_sha256": sha(original / "plan.json"),
                                  "ace_protocol_sha256": sha(original / "protocols" / "ace.json")},
            "rv_config": RV_APPWORLD,
            "rv_hashes": {path.name: sha(path) for path in sorted(HERE.glob("*.py"))}}
    rv_protocol = {**protocol, "rv_ace_variant": "rv-ace-appworld-v1", "rv_ace": RV_APPWORLD}
    write_json(base / "protocols" / f"{ARM}.json", rv_protocol)
    write_json(base / "plan.json", plan)
    print(json.dumps({"plan": str(base / "plan.json"), "plan_sha256": sha(base / "plan.json"),
                      "train": len(plan["train_ids"]), "val": len(plan["val_ids"]),
                      "test": {s: len(plan["test_ids"][s]) for s in SPLITS}}, indent=2))


def cmd_offline(base: Path, orchestrator: Path) -> dict[str, Any]:
    orch = load_orchestrator(orchestrator, base)
    plan, project, original = orch.PLAN, orch.PROJECT, orch.ORIGINAL_BASE
    for rel, expected in read_json(original / "project_source_hashes.json").items():
        if sha(project / rel) != expected:
            raise SystemExit(f"Isolated project source changed: {rel}")
    # rv_ace.py 继承的类必须与本仓库测试过的版本逐字相同
    for rel in ("src/rsi/ace.py", "src/rsi/ace_appworld.py", "src/rsi/appworld_conversation.py"):
        if sha(project / rel) != sha(ROOT / rel):
            raise SystemExit(f"{rel} in the AppWorld snapshot differs from this repository")
    from rsi.ace_appworld import prompt_hashes, validate_profile
    from rsi.appworld_env import list_task_ids, select_scenarios
    import rv_ace
    if not Path(rv_ace.__file__).resolve().is_relative_to(HERE) or \
            not Path(sys.modules["rsi.ace"].__file__).resolve().is_relative_to(project.resolve()):
        raise SystemExit("Imports resolved outside the expected project snapshot")
    root = project / ".appworld"
    assert select_scenarios(list_task_ids(root, "train"), 4, 42) == plan["train_ids"]
    for split in SPLITS:
        assert select_scenarios(list_task_ids(root, split), 25, 20261123) == plan["test_ids"][split]
        shards = plan["test_shards"][split]
        assert shards["gpu0"] + shards["gpu1"] == plan["test_ids"][split]
    assert prompt_hashes() == plan["ace_prompt_hashes"]
    protocol = read_json(base / "protocols" / f"{ARM}.json")
    validate_profile(protocol)
    rv_ace.RVConfig(**plan["rv_config"])
    # 用原 ACE 臂已保存的训练 episode 检查 tracker 字段，确认部分得分可计算
    episodes = sorted((original / "runs" / "ace" / "episodes" / "train").glob("*.json"))
    trackers = []
    for path in episodes:
        raw = read_json(path)
        trackers.append({"task_id": raw.get("id"), "success": bool(raw["success"]),
                         "partial_score": partial_score(raw["tracker"], bool(raw["success"]))})
    if not trackers:
        raise SystemExit("No saved ACE training episodes found to check tracker fields")
    report = {"status": "OFFLINE_VALIDATED", "checked_utc": now(), "model_calls": 0,
              "plan_sha256": sha(base / "plan.json"), "tracker_check": trackers}
    write_json(base / "offline_checks.json", report)
    print(json.dumps(report, indent=2))
    return report


# ---------------------------------------------------------------- selfcheck

def cmd_selfcheck(base: Path, orchestrator: Path, gpu: str, tasks: int, launch: bool) -> None:
    orch = load_orchestrator(orchestrator, base)
    require_runtime(orch)
    from rsi.io import digest
    from rsi.local_runner import LocalExperiment, make_local_client
    protocol = read_json(base / "protocols" / f"{ARM}.json")
    root = base / "selfcheck" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    runs = []
    with services(orch, launch):
        for rep in (1, 2):
            ws = root / f"rep{rep}"
            ws.mkdir(parents=True)
            provider = orch.make_provider_file(ws / f"provider_{gpu}.json", gpu, ws / "usage.sqlite3")
            client = make_local_client(provider, protocol)
            exp = LocalExperiment(protocol, client, ws)
            rows = []
            for tid in orch.PLAN["train_ids"][:tasks]:
                raw = exp._appworld_rollout({"id": tid, "split": "train"}, lambda _: "", "train")
                rows.append({"id": tid, "success": bool(raw["success"]), "steps": raw["steps"],
                             "partial_score": partial_score(raw["tracker"], bool(raw["success"])),
                             "tracker_digest": digest(raw["tracker"]),
                             "code_digest": digest([step.get("code") for step in raw["trajectory"]])})
            runs.append(rows)
    same = [a == b for a, b in zip(*runs)]
    report = {"utc": now(), "gpu": gpu, "tasks": tasks, "identical": sum(same), "pass": all(same), "runs": runs}
    write_json(base / "selfcheck_appworld.json", report)
    print(json.dumps(report, indent=2))
    if not report["pass"]:
        raise SystemExit("Determinism self-check FAILED on AppWorld")


# ---------------------------------------------------------------- stage 1

CONVERSATION_HEADER = "\n\n=== FULL CONVERSATION HISTORY ===\n"
_CONVERSATION_ENTRY = re.compile(r"\[(\d+)\] (SYSTEM|USER|ASSISTANT): ")
_ELIDED_OUTPUT = "Output:\n```\n[NOT SHOWN FOR BREVITY]```\n\n"


def _split_conversation_blocks(history_text: str) -> list[tuple[int, str, str]]:
    """Parse ``conversation_text()`` back into ordered ``(index, role, content)`` entries."""
    matches = list(_CONVERSATION_ENTRY.finditer(history_text))
    if not matches or matches[0].start() != 0:
        return []
    blocks: list[tuple[int, str, str]] = []
    for pos, match in enumerate(matches):
        start = match.end()
        end = matches[pos + 1].start() if pos + 1 < len(matches) else len(history_text)
        body = history_text[start:end]
        if body.endswith("\n\n"):
            body = body[:-2]
        blocks.append((int(match.group(1)), match.group(2), body))
    return blocks


def _render_conversation_blocks(blocks: list[tuple[int, str, str]], *, trimmed_prefix: bool = False) -> str:
    prefix = "[TRIMMED HISTORY]\n\n" if trimmed_prefix else ""
    return CONVERSATION_HEADER + prefix + "".join(
        f"[{idx}] {role}: {content}\n\n" for idx, role, content in blocks
    )


def fit_role_messages_to_context(
    client: Any,
    messages: list[dict[str, str]],
    *,
    obs_char_cap: int = 20_000,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Overflow-only deterministic trimmer for single-message AppWorld Reflector/Curator calls.

    Strictly preserves the verbatim upstream prompt template, task query, ground-truth code,
    test report, playbook and reflection above ``=== FULL CONVERSATION HISTORY ===``, and trims
    only the appended solver conversation history using the same elision/truncation conventions
    as upstream AppWorld/ACE until ``client._input_tokens(fitted) <= max_input_tokens``.
    """
    max_input = client.config.context_limit_tokens - client.config.max_output_tokens
    orig_chars = sum(len(m["content"]) for m in messages)
    actions: list[str] = []
    if len(messages) != 1 or CONVERSATION_HEADER not in messages[0].get("content", ""):
        cur_tokens = client._input_tokens(messages)
        return [dict(m) for m in messages], {
            "trimmer": "role_single_message",
            "original_chars": orig_chars,
            "trimmed_chars": orig_chars,
            "trimmed_tokens": cur_tokens,
            "max_input_tokens": max_input,
            "actions": actions,
        }

    role_name = messages[0]["role"]
    content = messages[0]["content"]
    split_at = content.index(CONVERSATION_HEADER)
    header = content[:split_at]
    blocks = _split_conversation_blocks(content[split_at + len(CONVERSATION_HEADER):])
    if not blocks:
        cur_tokens = client._input_tokens(messages)
        return [dict(m) for m in messages], {
            "trimmer": "role_single_message",
            "original_chars": orig_chars,
            "trimmed_chars": orig_chars,
            "trimmed_tokens": cur_tokens,
            "max_input_tokens": max_input,
            "actions": actions,
        }

    # Find the live task history boundary (after the initial instruction + few-shot demos).
    marker = "Using these APIs, now generate code to solve the actual task:"
    prompt_end = 1
    for i, (_, block_role, body) in enumerate(blocks):
        if block_role == "USER" and marker in body:
            prompt_end = i + 1
    prompt_blocks = list(blocks[:prompt_end])
    history_blocks = list(blocks[prompt_end:])
    trimmed_prefix = False

    def is_output(block: tuple[int, str, str]) -> bool:
        return block[1] == "USER" and block[2].startswith("Output:")

    def build_messages() -> list[dict[str, str]]:
        return [{"role": role_name, "content": header + _render_conversation_blocks(
            prompt_blocks + history_blocks, trimmed_prefix=trimmed_prefix)}]

    def shrink_output_body(body: str, limit: int) -> str:
        inner = body
        if inner.startswith("Output:\n```\n"):
            inner = inner[len("Output:\n```\n"):]
        elif inner.startswith("Output:\n"):
            inner = inner[len("Output:\n"):]
        if inner.endswith("```\n\n"):
            inner = inner[:-len("```\n\n")]
        elif inner.endswith("```"):
            inner = inner[:-3]
        return "Output:\n```\n" + inner[:max(0, limit)] + "\n[REST NOT SHOWN FOR BREVITY]```\n\n"

    # Pre-cap any gigantic single observation before tokenizing.
    for pos, block in enumerate(history_blocks):
        if is_output(block) and len(block[2]) > 120_000:
            history_blocks[pos] = (block[0], block[1], shrink_output_body(block[2], obs_char_cap))
            actions.append(f"precap_role_obs[{block[0]}]->{obs_char_cap}c")

    cur_tokens = client._input_tokens(build_messages())

    # Stage 1: Elide older Output: observations in live history (oldest first), keeping the terminal one.
    if cur_tokens > max_input:
        for pos in range(len(history_blocks) - 1):
            block = history_blocks[pos]
            if is_output(block) and block[2] != _ELIDED_OUTPUT:
                history_blocks[pos] = (block[0], block[1], _ELIDED_OUTPUT)
                actions.append(f"elide_role_obs[{block[0]}]")
                cur_tokens = client._input_tokens(build_messages())
                if cur_tokens <= max_input:
                    break

    # Stage 2: Also elide few-shot demo observations if live Output: elision was not enough.
    if cur_tokens > max_input:
        for pos in range(len(prompt_blocks)):
            block = prompt_blocks[pos]
            if is_output(block) and block[2] != _ELIDED_OUTPUT:
                prompt_blocks[pos] = (block[0], block[1], _ELIDED_OUTPUT)
                actions.append(f"elide_demo_obs[{block[0]}]")
                cur_tokens = client._input_tokens(build_messages())
                if cur_tokens <= max_input:
                    break

    # Stage 3: Drop oldest live history turns (assistant+user pairs), keeping at least the final turn.
    while cur_tokens > max_input and len(history_blocks) > 2:
        dropped = history_blocks[:2]
        history_blocks = history_blocks[2:]
        trimmed_prefix = True
        actions.append(f"drop_role_turn[{dropped[0][0]}..{dropped[-1][0]}]")
        cur_tokens = client._input_tokens(build_messages())

    # Stage 4: Drop few-shot demo turns in the conversation transcript (never touching header/GT/report).
    while cur_tokens > max_input and len(prompt_blocks) > 1:
        dropped_block = prompt_blocks.pop(1)
        trimmed_prefix = True
        actions.append(f"drop_demo_block[{dropped_block[0]}]")
        cur_tokens = client._input_tokens(build_messages())

    # Stage 5: Binary-search truncate remaining conversation history tail as a last resort.
    fitted = build_messages()
    if cur_tokens > max_input:
        tail = fitted[0]["content"][len(header):]
        lo, hi = 0, len(tail)
        best_content = header + CONVERSATION_HEADER + "[TRIMMED HISTORY]\n\n"
        best_tokens = client._input_tokens([{"role": role_name, "content": best_content}])
        if best_tokens <= max_input:
            while hi - lo > 256:
                mid = (lo + hi) // 2
                cand = header + CONVERSATION_HEADER + "[TRIMMED HISTORY]\n\n" + tail[-mid:] if mid else best_content
                toks = client._input_tokens([{"role": role_name, "content": cand}])
                if toks <= max_input:
                    best_content, best_tokens = cand, toks
                    lo = mid
                else:
                    hi = mid - 1
            fitted = [{"role": role_name, "content": best_content}]
            cur_tokens = best_tokens
            actions.append(f"bsearch_role_tail->{lo}c")

    info = {
        "trimmer": "role_single_message",
        "original_chars": orig_chars,
        "trimmed_chars": sum(len(m["content"]) for m in fitted),
        "trimmed_tokens": cur_tokens,
        "max_input_tokens": max_input,
        "actions": actions,
    }
    return fitted, info


def fit_stage1_messages_to_context(orch, client: Any, messages: list[dict[str, str]]) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Dispatch overflow-only trimming between single-message learning roles and multi-turn solver rollouts."""
    if len(messages) == 1 and CONVERSATION_HEADER in messages[0].get("content", ""):
        return fit_role_messages_to_context(client, messages)
    fitted, info = orch._fit_stage2_messages_to_context(client, messages)
    return fitted, {"trimmer": "solver_multi_turn", **info}


def make_appworld_resilient_learner_cls(base_cls):
    """Subclass ``RVAddOnlyLearner`` locally so AppWorld Reflector/Curator failures become
    ``rejected_unverified`` without modifying ``rv_ace.py`` (preserving FiNER amendment-1 hashes)
    or ``src/rsi/`` (preserving registered formal study hashes).
    """
    from rsi.ace import ACECapacityError, ACEError, ACEStop
    from rsi.client import ProviderError

    class ResilientRVAddOnlyLearner(base_cls):
        _REFLECTION_UNVERIFIED_KEY = "_rv_appworld_reflection_unverified"

        def _reflection(self, directory, task, rollout, playbook, *, cache_only=False):
            try:
                return super()._reflection(directory, task, rollout, playbook, cache_only=cache_only)
            except ACEStop:
                raise
            except ProviderError as exc:
                if cache_only:
                    raise
                return {
                    self._REFLECTION_UNVERIFIED_KEY: {
                        "reason": "reflector_unavailable",
                        "stage": "reflector",
                        "error_class": type(exc).__name__,
                    }
                }
            except ACEError as exc:
                if cache_only or str(exc) != "Native role response rejected without retry":
                    raise
                return {
                    self._REFLECTION_UNVERIFIED_KEY: {
                        "reason": "reflector_output_invalid",
                        "stage": "reflector",
                        "error_class": "ACEError",
                    }
                }

        def _unverified_decision(self, directory, rollout, playbook, *, stage: str, error_class: str,
                                 reason: str, extra: dict[str, Any]):
            directory = Path(directory)
            if self._rv_current is None or self._rv_current[0] != directory:
                raise ACEError("Replay gate lost track of the current training example")
            _, example, _ = self._rv_current
            key = self._rv_key(example)
            rollout_score = rollout.get("score")
            numeric = not isinstance(rollout_score, bool) and isinstance(rollout_score, (int, float))
            decision = {
                "format_version": 2,
                "example_key": key,
                "admission": self.rv_config.admission,
                "before_digest": playbook.digest,
                "source_score_before": None,
                "rollout_score": rollout_score if numeric else None,
                "replay_matches_rollout": None,
                "attempts": [],
                **extra,
                "unverified": {"stage": stage, "error_class": error_class},
            }
            # Preserve exact source observation for regression tracking if the item succeeded
            # (or if the source replay was already cached before Curator failed).
            observations: dict[str, float] = {}
            if numeric and float(rollout_score) >= 1.0 - 1e-9:
                observations[key] = float(rollout_score)
            return self._rv_finish(
                directory, decision, playbook,
                kind="rejected_unverified", observations=observations, reason=reason,
            )

        def _update(self, directory, task, rollout, reflection, playbook):
            if isinstance(reflection, dict) and self._REFLECTION_UNVERIFIED_KEY in reflection:
                info = reflection[self._REFLECTION_UNVERIFIED_KEY]
                return self._unverified_decision(
                    directory, rollout, playbook,
                    stage=info["stage"], error_class=info["error_class"], reason=info["reason"],
                    extra={"reflector_outcome": info["reason"]},
                )
            try:
                return super()._update(directory, task, rollout, reflection, playbook)
            except ACEStop:
                raise
            except ProviderError as exc:
                return self._unverified_decision(
                    directory, rollout, playbook,
                    stage="curator", error_class=type(exc).__name__, reason="curator_unavailable",
                    extra={"curator_outcome": "provider_error"},
                )
            except ACEError as exc:
                if str(exc) != "Native role response rejected without retry":
                    raise
                cause = getattr(exc, "__cause__", None)
                if isinstance(cause, ACECapacityError):
                    reason = "curator_capacity_exceeded"
                    curator_outcome = "rejected_capacity"
                else:
                    reason = "curator_output_invalid"
                    curator_outcome = "invalid_output"
                return self._unverified_decision(
                    directory, rollout, playbook,
                    stage="curator", error_class=type(cause).__name__ if cause else "ACEError",
                    reason=reason, extra={"curator_outcome": curator_outcome},
                )

    return ResilientRVAddOnlyLearner


def run_rv_stage1(orch, gpu: str, resume: bool) -> dict[str, Any]:
    from rsi.ace import ACEConfig, ACEStop
    from rsi.client import BudgetExceeded, ProviderError
    from rsi.io import atomic_json, digest
    from rsi.local_runner import LocalExperiment, make_local_client
    from rsi.protocol import lock_run
    from rsi.runner import Experiment, implementation_hashes
    from rv_ace import RVAddOnlyLearner, RVConfig, summarize_decisions

    plan = orch.PLAN
    ws = orch.RUNS_DIR / ARM
    ws.mkdir(parents=True, exist_ok=True)
    protocol = read_json(orch.BASE / "protocols" / f"{ARM}.json")
    client = make_local_client(orch.make_provider_file(ws / f"provider_{gpu}.json", gpu, ws / "usage.sqlite3"),
                               protocol)
    exp = LocalExperiment(protocol, client, ws)
    exp.train = [{"id": tid, "split": "train"} for tid in plan["train_ids"]]
    exp.val = [{"id": tid, "split": "val"} for tid in plan["val_ids"]]
    rv_config = RVConfig(**plan["rv_config"])
    identity = {"schema_version": 2, "experiment_id": plan["experiment_id"], "arm": ARM, "protocol": protocol,
                "provider": {k: v for k, v in asdict(client.config).items() if k != "base_url"},
                "source": exp.source, "implementation_hashes": implementation_hashes(),
                "rv_config": asdict(rv_config), "rv_ace_sha256": sha(HERE / "rv_ace.py"),
                "run_appworld_sha256": sha(Path(__file__).resolve()),
                "train_ids": plan["train_ids"], "val_ids": plan["val_ids"], "test_ids": plan["test_ids"]}
    lock_run(ws, identity, resume=resume)
    if (ws / "result.json").exists() and read_json(ws / "result.json").get("status") == "complete":
        orch.log_event({"event": "rv_stage1_reused_complete", "gpu": gpu})
        return read_json(ws / "result.json")

    trims = []
    original_completion = Experiment.completion

    def completion(self_exp, *, model, messages):
        # 仅溢出时裁剪：求解器多轮历史沿用阶段二裁剪器，Reflector/Curator 单消息按对话历史段确定性裁剪；
        # 不溢出时所有消息原样发送。
        try:
            return original_completion(self_exp, model=model, messages=messages)
        except ProviderError as exc:
            if not str(exc).startswith("Local context overflow:"):
                raise
            fitted, info = fit_stage1_messages_to_context(orch, self_exp.client, messages)
            trims.append(info)
            orch.log_event({"event": "rv_stage1_context_trimmed", "gpu": gpu, **info})
            return original_completion(self_exp, model=model, messages=fitted)

    Experiment.completion = completion

    def guarded(function):
        def call(*args, **kwargs):
            try:
                return function(*args, **kwargs)
            except BudgetExceeded as exc:
                raise ACEStop(str(exc)) from None
        return call

    complete = guarded(lambda **kwargs: exp.completion(**kwargs))
    generate = guarded(lambda example, playbook: exp.generate(example, lambda _: playbook.render()))
    validate = guarded(lambda playbook: exp.evaluate(lambda _: playbook.render(), "val")["score"])

    @guarded
    def replay(example, playbook):
        text = playbook.render()
        raw = exp._appworld_rollout(dict(example), lambda _: text, "train")
        score = partial_score(raw["tracker"], bool(raw["success"]))
        orch.log_event({"event": "rv_replay_done", "task_id": example["id"], "playbook": playbook.digest[:12],
                        "success": bool(raw["success"]), "partial_score": score, "steps": raw["steps"]})
        return {"score": score, "success": bool(raw["success"]), "steps": raw["steps"],
                "rollout_score": float(raw["success"])}

    config = ACEConfig(model=exp.model, epochs=protocol["ace_epochs"], patience=protocol["patience"],
                       max_llm_calls=protocol["max_learning_calls"], max_playbook_bytes=exp.context_bytes,
                       capacity_policy="strict", max_reflection_attempts=1, max_curator_attempts=1,
                       max_consecutive_failures=1)
    started = time.monotonic()
    learner_cls = make_appworld_resilient_learner_cls(RVAddOnlyLearner)
    try:
        learned = learner_cls(config, complete, generate, validate, ws / "learning",
                              rv_config=rv_config, replay=replay).run(
            exp.train_dicts(), task_spec=TASK_SPEC, resume=resume)
    finally:
        Experiment.completion = original_completion
    good = learned.stop_reason in {"epoch_limit", "validation_patience"} and all(
        row.get("status") == "complete" and row.get("item_failures", 0) == 0 for row in learned.history)
    result = {"artifact": {"kind": "ace", "playbook": learned.playbook.to_dict()},
              "score": learned.score, "best_epoch": learned.best_epoch, "stop_reason": learned.stop_reason,
              "status": "complete" if good else "interrupted", "history": list(learned.history),
              "bullets": len(learned.playbook.bullets),
              "rendered_bytes": len(learned.playbook.render().encode("utf-8")),
              "playbook_digest": learned.playbook.digest, "rv_config": asdict(rv_config),
              "rv_summary": summarize_decisions(ws / "learning"),
              "stage1_context_trims": len(trims),
              "stage1_context_trim_details": trims,
              "learning_seconds": time.monotonic() - started, "ledger_snapshot": client.ledger.summary(),
              "final_test_completed": False, "original_model_reproduction": False}
    atomic_json(ws / "result.json", result)
    orch.log_event({"event": "rv_stage1_finished", "status": result["status"], "val_score": result["score"],
                    "rv_summary": result["rv_summary"]})
    if not good:
        raise SystemExit(f"rv_ace ended with status=interrupted ({learned.stop_reason}); do not freeze")
    return result


def freeze_rv(orch) -> dict[str, Any]:
    """Same barrier format as the original freeze_all_arms, for the single RV arm."""
    from rsi.io import digest
    from rsi.protocol import freeze_run, verify_test_gate
    ws = orch.RUNS_DIR / ARM
    if read_json(ws / "result.json").get("status") != "complete":
        raise SystemExit("Cannot freeze: rv_ace is not complete")
    frozen = freeze_run(ws)
    verify_test_gate(ws)
    gate = {"experiment_id": orch.PLAN["experiment_id"], "plan_sha256": sha(orch.BASE / "plan.json"),
            "all_selections_complete": True, "frozen_utc": now(), "frozen_digests": {ARM: digest(frozen)}}
    path = orch.BASE / "all_frozen.json"
    if path.exists():
        existing = read_json(path)
        if existing["frozen_digests"] != gate["frozen_digests"] or existing["plan_sha256"] != gate["plan_sha256"]:
            raise SystemExit("Existing all_frozen.json differs; refusing to overwrite")
        return existing
    write_json(path, gate)
    orch.log_event({"event": "rv_frozen", "frozen_digests": gate["frozen_digests"]})
    return gate


def cmd_stage1(base: Path, orchestrator: Path, gpu: str, resume: bool, launch: bool) -> None:
    orch = load_orchestrator(orchestrator, base)
    require_runtime(orch)
    if not (base / "offline_checks.json").exists():
        raise SystemExit("Run `offline` first")
    with services(orch, launch):
        result = run_rv_stage1(orch, gpu, resume)
    freeze_rv(orch)
    print(json.dumps({k: result[k] for k in ("status", "score", "best_epoch", "bullets", "rendered_bytes",
                                             "rv_summary")}, indent=2))


# ---------------------------------------------------------------- stage 2

def cmd_stage2(base: Path, orchestrator: Path, launch: bool) -> None:
    orch = load_orchestrator(orchestrator, base)
    require_runtime(orch)
    orch.verify_global_freeze()
    with services(orch, launch):
        for split in SPLITS:
            if (orch.RUNS_DIR / ARM / f"evaluation_{split}.json").exists():
                continue
            specs = [(f"s2_{ARM}_{split}_{gpu}",
                      [sys.executable, str(Path(__file__).resolve()), "worker-stage2", "--base", str(base),
                       "--orchestrator", str(orchestrator), "--split", split, "--gpu", gpu],
                      base / "logs" / f"stage2_{ARM}_{split}_{gpu}.log") for gpu in ("gpu0", "gpu1")]
            orch.run_parallel_procs(specs)
            orch.merge_stage2_split(ARM, split)
    print(json.dumps({s: read_json(orch.RUNS_DIR / ARM / f"evaluation_{s}.json")["metrics"] for s in SPLITS},
                     indent=2))


# ---------------------------------------------------------------- analyze

def cmd_analyze(base: Path) -> None:
    sys.path.insert(0, str(HERE))
    from rv_stats import appworld_interval
    plan = read_json(base / "plan.json")
    published: dict[str, dict[str, dict[str, float]]] = {s: {"baseline": {}, "ace": {}, "mce": {}} for s in SPLITS}
    steps: dict[str, dict[str, dict[str, int]]] = {s: {"baseline": {}, "ace": {}, "mce": {}} for s in SPLITS}
    with (ROOT / "results" / "appworld" / "paired_test_tasks.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            for arm in ("baseline", "ace", "mce"):
                published[row["split"]][arm][row["task_id"]] = float(row[f"{arm}_score"])
                steps[row["split"]][arm][row["task_id"]] = int(row[f"{arm}_steps"])
    max_steps = read_json(base / "protocols" / f"{ARM}.json")["max_steps"]
    scores, table = {}, {}
    for split in SPLITS:
        saved = read_json(base / "runs" / ARM / f"evaluation_{split}.json")
        ids = plan["test_ids"][split]
        if [r["id"] for r in saved["per_example_scores"]] != ids or set(published[split]["ace"]) != set(ids):
            raise SystemExit(f"{split}: task IDs differ between the RV evaluation, the plan and the published CSV")
        scores[split] = {**published[split], ARM: {r["id"]: float(r["score"]) for r in saved["per_example_scores"]}}
        steps[split][ARM] = {r["id"]: int(r["steps"]) for r in saved["per_example_scores"]}
    scores["combined"] = {arm: {**scores["test_normal"][arm], **scores["test_challenge"][arm]}
                          for arm in scores["test_normal"]}
    steps["combined"] = {arm: {**steps["test_normal"][arm], **steps["test_challenge"][arm]}
                         for arm in steps["test_normal"]}
    for split, by_arm in scores.items():
        ids = plan["test_ids"]["test_normal"] + plan["test_ids"]["test_challenge"] if split == "combined" \
            else plan["test_ids"][split]
        groups: dict[str, list[str]] = {}
        for tid in ids:
            groups.setdefault(tid.rsplit("_", 1)[0], []).append(tid)
        table[split] = {arm: {"TGC": 100 * sum(values[t] for t in ids) / len(ids),
                              "SGC": 100 * sum(all(values[t] > 0.5 for t in g) for g in groups.values()) / len(groups),
                              "timeouts": sum(steps[split][arm][t] >= max_steps for t in ids)}
                        for arm, values in by_arm.items()}
    comparisons = []
    for reference in ("ace", "baseline", "mce"):
        for split, by_arm in scores.items():
            ids = list(by_arm[ARM])
            comparisons.append({"reference": reference, "candidate": ARM, "split": split,
                                **appworld_interval(by_arm[reference], by_arm[ARM], ids)})
    result = read_json(base / "runs" / ARM / "result.json")
    analysis = {"utc": now(), "plan_sha256": sha(base / "plan.json"), "metrics": table,
                "comparisons": comparisons,
                "training": {k: result.get(k) for k in ("score", "best_epoch", "bullets", "rendered_bytes",
                                                         "rv_summary", "stage1_context_trims", "learning_seconds")}}
    write_json(base / "analysis.json", analysis)
    lines = ["# RV-ACE AppWorld analysis", "", "| Split | Arm | TGC | SGC | 40-step timeouts |",
             "| --- | --- | ---: | ---: | ---: |"]
    for split, rows in table.items():
        for arm, row in rows.items():
            lines.append(f"| {split} | {arm} | {row['TGC']:.1f} | {row['SGC']:.1f} | {row['timeouts']} |")
    lines += ["", "| Reference | Split | ΔTGC | 95% CI | ΔSGC | 95% CI | +/− tasks |",
              "| --- | --- | ---: | --- | ---: | --- | --- |"]
    for row in comparisons:
        lines.append(f"| {row['reference']} | {row['split']} | {row['tgc_diff_pp']:+.1f} | "
                     f"[{row['tgc_95ci_pp'][0]:+.1f}, {row['tgc_95ci_pp'][1]:+.1f}] | {row['sgc_diff_pp']:+.1f} | "
                     f"[{row['sgc_95ci_pp'][0]:+.1f}, {row['sgc_95ci_pp'][1]:+.1f}] | "
                     f"+{row['improved']}/−{row['regressed']} |")
    (base / "analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("init", "offline", "selfcheck", "stage1", "stage2", "analyze", "worker-stage2"):
        p = sub.add_parser(name)
        p.add_argument("--base", type=Path, required=True, help="new directory for the RV-ACE AppWorld study")
        p.add_argument("--orchestrator", type=Path, default=None,
                       help="original run_experiment.py (default: base_dir from the repository plan)")
        if name in {"selfcheck", "stage1"}:
            p.add_argument("--gpu", choices=("gpu0", "gpu1"), default="gpu1")
        if name in {"selfcheck", "stage1", "stage2"}:
            p.add_argument("--launch", action="store_true", help="start and stop the model services")
        if name == "selfcheck":
            p.add_argument("--tasks", type=int, default=2)
        if name == "stage1":
            p.add_argument("--resume", action="store_true")
        if name == "worker-stage2":
            p.add_argument("--split", choices=SPLITS, required=True)
            p.add_argument("--gpu", choices=("gpu0", "gpu1"), required=True)
    args = parser.parse_args()
    base = args.base.resolve()
    orchestrator = (args.orchestrator or default_orchestrator()).resolve()
    if args.command == "init":
        cmd_init(base, orchestrator)
    elif args.command == "offline":
        cmd_offline(base, orchestrator)
    elif args.command == "selfcheck":
        cmd_selfcheck(base, orchestrator, args.gpu, args.tasks, args.launch)
    elif args.command == "stage1":
        cmd_stage1(base, orchestrator, args.gpu, args.resume, args.launch)
    elif args.command == "stage2":
        cmd_stage2(base, orchestrator, args.launch)
    elif args.command == "worker-stage2":
        orch = load_orchestrator(orchestrator, base)
        orch.run_stage2_worker(ARM, args.split, args.gpu)
    else:
        cmd_analyze(base)


if __name__ == "__main__":
    main()
