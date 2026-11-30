"""Dual-GPU formal AppWorld retrain & evaluation orchestrator (Baseline vs ACE vs MCE).

Stages:
  --offline        Validate backups, source hashes, split membership, and 40K MCE token budget (0 LLM calls).
  --stage stage1   Train ACE & MCE from empty context + evaluate Baseline on 30-task dev + global freeze.
  --stage stage2   Evaluate all 3 frozen arms on 25+25=50 test scenarios (150 tasks/arm) across 2 GPUs.
  --stage all      Run stage1, verify freeze, then run stage2.

Use --resume to safely continue an interrupted run without overwriting completed episodes or artifacts.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tarfile
import time
from typing import Any

BASE = Path(__file__).resolve().parent
PLAN = json.loads((BASE / "plan.json").read_text(encoding="utf-8"))
PROJECT = Path(PLAN["project_dir"])
RUNTIME = PLAN["runtime"]
STATUS_DIR = BASE / "status"
RUNS_DIR = BASE / "runs"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha(path: Path | str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def log_event(data: dict[str, Any]) -> None:
    row = {"utc": now(), **data}
    with (BASE / "progress.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(row, ensure_ascii=False), flush=True)


def update_status(key: str, data: dict[str, Any]) -> None:
    write_json(STATUS_DIR / f"{key}.json", {"updated_utc": now(), **data})


def make_provider_file(path: Path, gpu_slot: str, ledger_path: Path) -> Path:
    gpu_cfg = RUNTIME["gpus"][gpu_slot]
    provider = {
        "base_url": f"http://127.0.0.1:{gpu_cfg['port']}/v1",
        "model": RUNTIME["model"],
        "model_path": RUNTIME["model_path"],
        "model_revision": RUNTIME["model_revision"],
        "ledger_file": str(ledger_path.resolve()),
        "backend": "local_openai",
        "context_limit_tokens": RUNTIME["context_limit_tokens"],
        "max_output_tokens": RUNTIME["max_output_tokens"],
        "max_requests": gpu_cfg["max_requests"],
        "timeout_seconds": 240.0,
        "connect_timeout_seconds": 5.0,
        "cache_namespace": f"appworld-formal-retrain-20261127:{PLAN['project_source_digest'][:16]}",
        "enable_thinking": False,
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": 42,
        "max_response_bytes": 131072,
        "answer_parser": RUNTIME["answer_parser"],
        "generation_protocol": RUNTIME["generation_protocol"],
    }
    write_json(path, provider)
    return path


def verify_offline() -> dict[str, Any]:
    # 1. Verify pre-edit backup archive integrity
    backup = read_json(BASE / "backup_manifest.json")
    assert sha(BASE / backup["archive"]) == backup["archive_sha256"], "Pre-edit backup SHA mismatch"
    with tarfile.open(BASE / backup["archive"]) as tf:
        assert len(backup["members"]) == backup["member_count"]
        for rel, expected in backup["members"].items():
            f = tf.extractfile(rel)
            assert f is not None and hashlib.sha256(f.read()).hexdigest() == expected, f"Backup member mismatch: {rel}"

    # 2. Verify current isolated project source hashes match plan.json
    expected_sources = read_json(BASE / "project_source_hashes.json")
    for rel, expected in expected_sources.items():
        actual = sha(PROJECT / rel)
        assert actual == expected, f"Isolated source modified unexpectedly: {rel}"
    actual_digest = hashlib.sha256(json.dumps(expected_sources, sort_keys=True).encode("utf-8")).hexdigest()
    assert actual_digest == PLAN["project_source_digest"]

    # 3. Verify ROOT protected files were NOT modified (sanity spot check on ROOT/src/rsi/local_runner.py vs backup)
    root_path = Path(PLAN["root"])
    assert (root_path / "runs/local_qwen3_formal_40k_v1/registry.json").exists()
    assert sha(root_path / "src/rsi/ace.py") == read_json(root_path / "runs/local_qwen3_formal_40k_v1/registry.json")["implementation_hashes"]["src/rsi/ace.py"]

    # 4. Verify official split IDs & zero overlap
    sys.path.insert(0, str(PROJECT / "src"))
    from rsi.appworld_env import list_task_ids, select_scenarios
    from rsi.ace_appworld import validate_profile, prompt_hashes

    appworld_root = PROJECT / ".appworld"
    assert select_scenarios(list_task_ids(appworld_root, "train"), 4, 42) == PLAN["train_ids"]
    excluded = set(PLAN["excluded_dev_ids"])
    val_check = [x for x in select_scenarios(list_task_ids(appworld_root, "dev"), 19, 42) if x not in excluded][:30]
    assert val_check == PLAN["val_ids"]
    assert select_scenarios(list_task_ids(appworld_root, "test_normal"), 25, 20261123) == PLAN["test_ids"]["test_normal"]
    assert select_scenarios(list_task_ids(appworld_root, "test_challenge"), 25, 20261123) == PLAN["test_ids"]["test_challenge"]
    assert prompt_hashes() == PLAN["ace_prompt_hashes"]
    validate_profile(read_json(BASE / "protocols/ace.json"))

    # 5. Verify stage2 shards cover exact test IDs with zero duplicates
    for split in ("test_normal", "test_challenge"):
        g0 = PLAN["test_shards"][split]["gpu0"]
        g1 = PLAN["test_shards"][split]["gpu1"]
        assert g0 + g1 == PLAN["test_ids"][split]
        assert not (set(g0) & set(g1))

    # 6. Verify MCE compact view fits safely inside 40K token budget using actual 12 training trajectories from prior expanded run
    raw_dir = root_path / "reports/ace_expanded_controlled_20261126_162347/runs/new_train/raw_training"
    mce_budget_check = None
    if raw_dir.is_dir():
        from rsi.local_runner import compact_mce_appworld_rollout
        by_id = {}
        for p in sorted(raw_dir.glob("*.json")):
            d = read_json(p)
            if isinstance(d, dict) and d.get("id"):
                by_id[d["id"]] = d
        views = [compact_mce_appworld_rollout(by_id[tid], record_id="0" * 64) for tid in PLAN["train_ids"]]
        payload_bytes = len(json.dumps(views, ensure_ascii=False).encode("utf-8"))
        # Run exact Qwen3 tokenizer check via verl310 python
        tok_code = (
            "import json, sys; from transformers import AutoTokenizer; "
            f"tok = AutoTokenizer.from_pretrained({RUNTIME['model_path']!r}, local_files_only=True, trust_remote_code=False); "
            "payload = sys.stdin.read(); "
            "msgs = [{'role': 'system', 'content': 'S'*2000}, {'role': 'user', 'content': payload + 'K'*12000}]; "
            "rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False); "
            "print(len(tok(rendered, add_special_tokens=False)['input_ids']))"
        )
        out = subprocess.check_output(
            [RUNTIME["model_python"], "-c", tok_code],
            input=json.dumps(views, ensure_ascii=False),
            text=True,
        ).strip()
        worst_case_tokens = int(out)
        assert worst_case_tokens + RUNTIME["max_output_tokens"] <= RUNTIME["context_limit_tokens"], (
            f"MCE worst-case tokens {worst_case_tokens} + 4096 exceeds 40960"
        )
        mce_budget_check = {
            "train_count": len(views),
            "compact_views_bytes": payload_bytes,
            "worst_case_prompt_tokens_with_12kb_context": worst_case_tokens,
            "headroom_tokens": RUNTIME["context_limit_tokens"] - RUNTIME["max_output_tokens"] - worst_case_tokens,
        }

    report = {
        "status": "OFFLINE_VALIDATED",
        "checked_utc": now(),
        "model_calls": 0,
        "backup_members": backup["member_count"],
        "project_sources": len(expected_sources),
        "train_tasks": len(PLAN["train_ids"]),
        "val_tasks": len(PLAN["val_ids"]),
        "test_normal_tasks": len(PLAN["test_ids"]["test_normal"]),
        "test_challenge_tasks": len(PLAN["test_ids"]["test_challenge"]),
        "mce_40k_budget_check": mce_budget_check,
    }
    write_json(BASE / "offline_checks.json", report)
    return report


def run_stage1_worker(arm: str, gpu_slot: str, resume: bool) -> None:
    sys.path.insert(0, str(PROJECT / "src"))
    from rsi.ace import ACEConfig, ACEStop, Playbook
    from rsi.ace_appworld import AppWorldAddOnlyLearner
    from rsi.client import BudgetExceeded
    from rsi.clock import monotonic
    from rsi.io import atomic_json, digest
    from rsi.local_runner import LocalExperiment, make_local_client
    from rsi.mce import ContextArtifact, EvaluationResult, MCEConfig, MCELearner, MCEStop
    from rsi.protocol import lock_run
    from rsi.runner import Experiment, implementation_hashes

    workspace = RUNS_DIR / arm
    workspace.mkdir(parents=True, exist_ok=True)
    protocol = read_json(BASE / "protocols" / f"{arm}.json")
    provider_path = make_provider_file(workspace / f"provider_{gpu_slot}.json", gpu_slot, workspace / "usage.sqlite3")
    client = make_local_client(provider_path, protocol)
    exp = LocalExperiment(protocol, client, workspace)
    exp.train = [{"id": tid, "split": "train"} for tid in PLAN["train_ids"]]
    exp.val = [{"id": tid, "split": "val"} for tid in PLAN["val_ids"]]

    # Lock run identity (exclude base_url/port so resume works on either identical GPU if ever reassigned)
    prov_id = {k: v for k, v in asdict(client.config).items() if k != "base_url"}
    identity = {
        "schema_version": 2,
        "experiment_id": PLAN["experiment_id"],
        "arm": arm,
        "protocol": protocol,
        "provider": prov_id,
        "source": exp.source,
        "implementation_hashes": implementation_hashes(),
        "train_ids": PLAN["train_ids"],
        "val_ids": PLAN["val_ids"],
        "test_ids": PLAN["test_ids"],
    }
    lock_run(workspace, identity, resume=resume)

    status_key = f"stage1_{arm}"
    if (workspace / "result.json").exists():
        prev = read_json(workspace / "result.json")
        if prev.get("status") == "complete":
            update_status(status_key, {
                "stage": "stage1", "arm": arm, "gpu": gpu_slot, "state": "complete",
                "val_score": prev.get("score"), "ledger": client.ledger.summary(),
            })
            log_event({"event": "stage1_arm_reused_complete", "arm": arm, "gpu": gpu_slot, "val_score": prev.get("score")})
            return

    state = {
        "stage": "stage1",
        "arm": arm,
        "gpu": gpu_slot,
        "pid": os.getpid(),
        "state": "running",
        "subphase": "starting",
        "current_task": None,
        "current_step": 0,
        "completed_rollouts": 0,
        "completed_train_rollouts": 0,
        "completed_val_rollouts": 0,
        "last_val_score": None,
        "cache_hits": 0,
        "started_utc": now(),
    }
    update_status(status_key, state)

    orig_completion = Experiment.completion
    orig_rollout = LocalExperiment._appworld_rollout

    def tracked_completion(self_exp, *, model, messages):
        if state["current_task"] is not None:
            state["current_step"] += 1
        ans = orig_completion(self_exp, model=model, messages=messages)
        meta = getattr(self_exp.client, "last_metadata", {})
        if meta.get("cache_hit"):
            state["cache_hits"] += 1
        state["ledger"] = self_exp.client.ledger.summary()
        update_status(status_key, state)
        return ans

    def tracked_rollout(self_exp, example, render, split):
        state["subphase"] = f"{split}_rollout"
        state["current_task"] = example["id"]
        state["current_step"] = 0
        update_status(status_key, state)
        res = orig_rollout(self_exp, example, render, split)
        state["completed_rollouts"] += 1
        if split == "train":
            state["completed_train_rollouts"] += 1
        elif split == "val":
            state["completed_val_rollouts"] += 1
        state["current_task"] = None
        state["current_step"] = 0
        state["ledger"] = self_exp.client.ledger.summary()
        update_status(status_key, state)
        log_event({
            "event": "stage1_rollout_done", "arm": arm, "gpu": gpu_slot, "split": split,
            "task_id": example["id"], "success": bool(res["success"]), "steps": res["steps"],
        })
        return res

    Experiment.completion = tracked_completion
    LocalExperiment._appworld_rollout = tracked_rollout

    started = monotonic()
    try:
        if arm == "baseline":
            state["subphase"] = "val_empty"
            update_status(status_key, state)
            summary = exp.evaluate(lambda _: "", "val")
            state["last_val_score"] = summary["score"]
            result = {
                "artifact": {"kind": "empty"},
                "score": summary["score"],
                "val_metrics": summary["metrics"],
                "status": "complete",
                "stop_reason": "baseline_evaluated",
            }
        elif arm == "ace":
            def complete(**kwargs):
                try:
                    return exp.completion(**kwargs)
                except BudgetExceeded as exc:
                    raise ACEStop(str(exc)) from None

            def generate(example, playbook):
                try:
                    return exp.generate(example, lambda _: playbook.render())
                except BudgetExceeded as exc:
                    raise ACEStop(str(exc)) from None

            def validate(playbook):
                try:
                    state["subphase"] = "val_eval"
                    update_status(status_key, state)
                    sc = exp.evaluate(lambda _: playbook.render(), "val")["score"]
                    state["last_val_score"] = sc
                    update_status(status_key, state)
                    return sc
                except BudgetExceeded as exc:
                    raise ACEStop(str(exc)) from None

            cfg = ACEConfig(
                model=exp.model,
                epochs=protocol["ace_epochs"],
                patience=protocol["patience"],
                max_llm_calls=protocol["max_learning_calls"],
                max_playbook_bytes=exp.context_bytes,
                capacity_policy="strict",
                max_reflection_attempts=1,
                max_curator_attempts=1,
                max_consecutive_failures=1,
            )
            learned = AppWorldAddOnlyLearner(cfg, complete, generate, validate, workspace / "learning").run(
                exp.train_dicts(),
                task_spec="appworld: offline context learning. Only training feedback is available.",
                resume=resume,
            )
            good = learned.stop_reason in {"epoch_limit", "validation_patience"} and all(
                row.get("status") == "complete" and row.get("item_failures", 0) == 0 for row in learned.history
            )
            result = {
                "artifact": {"kind": "ace", "playbook": learned.playbook.to_dict()},
                "score": learned.score,
                "best_epoch": learned.best_epoch,
                "stop_reason": learned.stop_reason,
                "status": "complete" if good else "interrupted",
                "history": list(learned.history),
                "bullets": len(learned.playbook.bullets),
                "rendered_bytes": len(learned.playbook.render().encode("utf-8")),
                "playbook_digest": learned.playbook.digest,
            }
        elif arm == "mce":
            def complete(**kwargs):
                try:
                    return exp.completion(**kwargs)
                except BudgetExceeded as exc:
                    raise MCEStop(str(exc)) from None

            def evaluate(context, split):
                try:
                    state["subphase"] = f"mce_{split}_eval"
                    update_status(status_key, state)
                    metrics = exp.evaluate(lambda query: context.render(query, max_bytes=exp.context_bytes), split)
                    if split == "val":
                        state["last_val_score"] = metrics["score"]
                        update_status(status_key, state)
                except BudgetExceeded as exc:
                    raise MCEStop(str(exc)) from None
                return EvaluationResult(metrics["score"], metrics.get("rollouts", ()))

            cfg = MCEConfig(
                meta_model=exp.model,
                base_model=exp.model,
                iterations=protocol["mce_iterations"],
                patience=protocol["patience"],
                max_llm_calls=protocol["max_learning_calls"],
                max_artifact_bytes=exp.context_bytes,
                evolve_skills=True,
            )
            task_spec = (
                "appworld: improve the context-engineering procedure using only training feedback "
                "(query, score, report, reference_solution, executed_code_summary, error_observations) "
                "and aggregate validation scores. Write clear, concrete, reusable AppWorld API rules "
                "and checklists into concise markdown files within the 12000-byte limit."
            )
            learned = MCELearner(cfg, complete, evaluate, workspace / "learning").run(task_spec, resume=resume)
            good = learned.stop_reason in {"iteration_limit", "validation_patience"} and all(
                row.get("status") not in {"failed", "stopped"} for row in learned.history
            )
            result = {
                "artifact": {"kind": "mce", "files": dict(learned.context.files), "skill": learned.skill},
                "score": learned.score,
                "best_iteration": learned.best_iteration,
                "stop_reason": learned.stop_reason,
                "status": "complete" if good else "interrupted",
                "history": list(learned.history),
                "files": sorted(learned.context.files),
                "context_digest": learned.context.digest,
            }
        else:
            raise ValueError(f"Unknown arm: {arm}")

        result.update({
            "learning_seconds": monotonic() - started,
            "ledger_snapshot": client.ledger.summary(),
            "final_test_completed": False,
            "original_model_reproduction": False,
        })
        atomic_json(workspace / "result.json", result)
        state.update({
            "state": result["status"],
            "subphase": "finished",
            "val_score": result["score"],
            "ledger": client.ledger.summary(),
            "finished_utc": now(),
        })
        update_status(status_key, state)
        log_event({"event": "stage1_arm_finished", "arm": arm, "gpu": gpu_slot, "status": result["status"], "val_score": result["score"]})
        if result["status"] != "complete":
            raise RuntimeError(f"Stage 1 arm {arm} ended with status={result['status']} ({result.get('stop_reason')})")
    except BaseException as exc:
        state.update({"state": "failed", "error_class": type(exc).__name__, "error": str(exc)[:300]})
        update_status(status_key, state)
        log_event({"event": "stage1_arm_failed", "arm": arm, "gpu": gpu_slot, "error_class": type(exc).__name__, "error": str(exc)[:300]})
        raise


def freeze_all_arms() -> dict[str, Any]:
    sys.path.insert(0, str(PROJECT / "src"))
    from rsi.io import digest
    from rsi.protocol import freeze_run, verify_test_gate

    frozen_digests = {}
    stage1_summary = {"frozen_utc": now(), "arms": {}}
    for arm in PLAN["arms"]:
        ws = RUNS_DIR / arm
        res = read_json(ws / "result.json")
        if res.get("status") != "complete":
            raise RuntimeError(f"Cannot freeze: arm {arm} is not complete (status={res.get('status')})")
        frozen = freeze_run(ws)
        verify_test_gate(ws)
        frozen_digests[arm] = digest(frozen)
        stage1_summary["arms"][arm] = {
            "status": res["status"],
            "val_score": res["score"],
            "best_epoch": res.get("best_epoch"),
            "best_iteration": res.get("best_iteration"),
            "stop_reason": res.get("stop_reason"),
            "artifact_kind": res["artifact"]["kind"],
            "artifact_digest": frozen["artifact_digest"],
            "bullets": res.get("bullets"),
            "rendered_bytes": res.get("rendered_bytes"),
            "files": res.get("files"),
            "ledger_snapshot": res.get("ledger_snapshot"),
        }
    gate = {
        "experiment_id": PLAN["experiment_id"],
        "plan_sha256": sha(BASE / "plan.json"),
        "all_selections_complete": True,
        "frozen_utc": stage1_summary["frozen_utc"],
        "frozen_digests": frozen_digests,
    }
    gate_path = BASE / "all_frozen.json"
    if gate_path.exists():
        existing = read_json(gate_path)
        if existing["frozen_digests"] != frozen_digests or existing["plan_sha256"] != gate["plan_sha256"]:
            raise ValueError("Existing all_frozen.json differs from current frozen artifacts; refusing to overwrite")
    else:
        write_json(gate_path, gate)

    write_json(BASE / "stage1_summary.json", stage1_summary)
    lines = [
        "# Stage 1 Summary (AppWorld Retrain + 30-Task Dev Selection)",
        "",
        f"Frozen UTC: `{stage1_summary['frozen_utc']}`",
        "",
        "| Arm | Dev TGC (30 tasks) | Selected | Artifact Summary |",
        "| --- | ---: | --- | --- |",
    ]
    for arm, info in stage1_summary["arms"].items():
        sel = "empty" if arm == "baseline" else (
            f"epoch {info['best_epoch']}" if arm == "ace" else f"iteration {info['best_iteration']}"
        )
        desc = "empty" if arm == "baseline" else (
            f"{info['bullets']} bullets / {info['rendered_bytes']} B" if arm == "ace" else f"files={info['files']}"
        )
        lines.append(f"| {arm} | {info['val_score']*100:.2f}% | {sel} | {desc} |")
    (BASE / "STAGE1_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log_event({"event": "all_arms_frozen", "frozen_digests": frozen_digests})
    return gate


def verify_global_freeze() -> dict[str, Any]:
    sys.path.insert(0, str(PROJECT / "src"))
    from rsi.io import digest
    from rsi.protocol import verify_test_gate

    gate_path = BASE / "all_frozen.json"
    if not gate_path.exists():
        raise PermissionError("Stage 2 blocked: all_frozen.json missing. Complete Stage 1 first.")
    gate = read_json(gate_path)
    if gate.get("plan_sha256") != sha(BASE / "plan.json") or not gate.get("all_selections_complete"):
        raise PermissionError("Global freeze gate does not match current plan.json")
    for arm in PLAN["arms"]:
        ws = RUNS_DIR / arm
        verify_test_gate(ws)
        if digest(read_json(ws / "frozen.json")) != gate["frozen_digests"].get(arm):
            raise PermissionError(f"Frozen digest mismatch for arm {arm}")
    return gate


def _fit_stage2_messages_to_context(
    client: Any,
    messages: list[dict[str, str]],
    *,
    upstream_obs_char_cap: int = 20_000,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Overflow-only deterministic trimmer for Stage 2 AppWorld rollouts.

    Strictly preserves the instruction prompt (including few-shot demos and any
    frozen ACE/MCE playbook) and trims only live task history following
    upstream AppWorld/ACE's [NOT SHOWN FOR BREVITY] / [REST NOT SHOWN FOR BREVITY]
    conventions until exact chat-template input tokens fit within
    (context_limit_tokens - max_output_tokens).
    """
    max_input = client.config.context_limit_tokens - client.config.max_output_tokens
    orig_chars = sum(len(m["content"]) for m in messages)

    # Locate the exact boundary between instruction/demo prompt and live task history.
    marker = "Using these APIs, now generate code to solve the actual task:"
    prompt_end = 1
    for i, m in enumerate(messages):
        if m.get("role") == "user" and marker in m.get("content", ""):
            prompt_end = i + 1

    prompt = [dict(m) for m in messages[:prompt_end]]
    history = [dict(m) for m in messages[prompt_end:]]

    def is_output(msg: dict[str, str]) -> bool:
        return msg.get("role") == "user" and msg.get("content", "").startswith("Output:")

    def extract_output_body(content: str) -> str:
        body = content
        if body.startswith("Output:\n```\n"):
            body = body[len("Output:\n```\n"):]
        elif body.startswith("Output:\n"):
            body = body[len("Output:\n"):]
        if body.endswith("```\n\n"):
            body = body[:-len("```\n\n")]
        elif body.endswith("```"):
            body = body[:-3]
        return body

    def format_truncated_output(body: str, limit: int) -> str:
        return "Output:\n```\n" + body[:max(0, limit)] + "\n[REST NOT SHOWN FOR BREVITY]```\n\n"

    elided_marker = "Output:\n```\n[NOT SHOWN FOR BREVITY]```\n\n"
    actions: list[str] = []

    # Fast pre-cap on single gigantic (>120k chars) history observations so /tokenize never chokes.
    for idx, msg in enumerate(history):
        if is_output(msg) and len(msg["content"]) > 120_000:
            body = extract_output_body(msg["content"])
            msg["content"] = format_truncated_output(body, upstream_obs_char_cap)
            actions.append(f"precap_obs[{idx}]->{upstream_obs_char_cap}c")

    cur_tokens = client._input_tokens(prompt + history)

    # Stage 1: Elide older Output: observations in history[:-1] (oldest first).
    if cur_tokens > max_input:
        for idx in range(len(history) - 1):
            if is_output(history[idx]) and history[idx]["content"] != elided_marker:
                history[idx]["content"] = elided_marker
                actions.append(f"elide_obs[{idx}]")
                cur_tokens = client._input_tokens(prompt + history)
                if cur_tokens <= max_input:
                    break

    def _shrink_last_output(curr_tokens: int) -> int:
        if curr_tokens <= max_input or not history or not is_output(history[-1]):
            return curr_tokens
        orig_content = history[-1]["content"]
        body = extract_output_body(orig_content)
        if len(body) > upstream_obs_char_cap:
            history[-1]["content"] = format_truncated_output(body, upstream_obs_char_cap)
            actions.append(f"truncate_last_obs->{upstream_obs_char_cap}c")
            curr_tokens = client._input_tokens(prompt + history)
            if curr_tokens <= max_input:
                return curr_tokens
            body = body[:upstream_obs_char_cap]
        history[-1]["content"] = format_truncated_output(body, 0)
        zero_tokens = client._input_tokens(prompt + history)
        if zero_tokens <= max_input:
            lo, hi = 0, len(body)
            best_chars = 0
            best_tokens = zero_tokens
            while hi - lo > 256:
                mid = (lo + hi) // 2
                history[-1]["content"] = format_truncated_output(body, mid)
                toks = client._input_tokens(prompt + history)
                if toks <= max_input:
                    best_chars, best_tokens = mid, toks
                    lo = mid
                else:
                    hi = mid - 1
            history[-1]["content"] = format_truncated_output(body, best_chars)
            actions.append(f"bsearch_last_obs->{best_chars}c")
            return best_tokens
        # Even emptying the latest output wasn't enough -> overflow is in earlier turns;
        # restore the latest output (capped at upstream_obs_char_cap) so Stage 3 drops old turns first.
        history[-1]["content"] = (
            format_truncated_output(body, upstream_obs_char_cap)
            if len(extract_output_body(orig_content)) > upstream_obs_char_cap
            else orig_content
        )
        return client._input_tokens(prompt + history)

    # Stage 2: Truncate the latest Output: observation (upstream 20,000 chars -> binary search).
    cur_tokens = _shrink_last_output(cur_tokens)

    # Stage 3: Drop oldest history turns (assistant+user pairs) if still over budget.
    while cur_tokens > max_input and len(history) > 2:
        history = history[2:]
        actions.append("drop_oldest_turn")
        cur_tokens = client._input_tokens(prompt + history)

    # Re-apply Stage 2 once after dropping old turns in case the latest Output: is still oversized.
    cur_tokens = _shrink_last_output(cur_tokens)

    # Stage 4: Extreme fallback if a single remaining history message still overflows.
    if cur_tokens > max_input and history:
        for idx in range(len(history)):
            content = history[idx]["content"]
            if len(content) > 2000:
                lo, hi = 0, len(content)
                best_text = "[TRIMMED FOR BREVITY]"
                best_tokens = cur_tokens
                while hi - lo > 256:
                    mid = (lo + hi) // 2
                    cand = content[:mid] + "\n[TRIMMED FOR BREVITY]\n"
                    history[idx]["content"] = cand
                    toks = client._input_tokens(prompt + history)
                    if toks <= max_input:
                        best_text, best_tokens = cand, toks
                        lo = mid
                    else:
                        hi = mid - 1
                history[idx]["content"] = best_text
                cur_tokens = best_tokens
                actions.append(f"fallback_trim_hist[{idx}]")
                if cur_tokens <= max_input:
                    break

    fitted = prompt + history
    info = {
        "original_chars": orig_chars,
        "trimmed_chars": sum(len(m["content"]) for m in fitted),
        "trimmed_tokens": cur_tokens,
        "max_input_tokens": max_input,
        "actions": actions,
    }
    return fitted, info


def run_stage2_worker(arm: str, split: str, gpu_slot: str) -> None:
    verify_global_freeze()
    sys.path.insert(0, str(PROJECT / "src"))
    from rsi.ace import Playbook
    from rsi.client import ProviderError
    from rsi.io import atomic_json, digest
    from rsi.local_runner import LocalExperiment, make_local_client
    from rsi.mce import ContextArtifact
    from rsi.runner import Experiment

    arm_ws = RUNS_DIR / arm
    arm_result = read_json(arm_ws / "result.json")
    protocol = read_json(BASE / "protocols" / f"{arm}.json")
    shard_ids = PLAN["test_shards"][split][gpu_slot]

    artifact = arm_result["artifact"]
    if artifact["kind"] == "empty":
        render = lambda _: ""
    elif artifact["kind"] == "ace":
        playbook = Playbook.from_dict(artifact["playbook"])
        render = lambda _: playbook.render()
    else:
        context = ContextArtifact(artifact["files"], max_bytes=protocol["context_bytes"])
        render = lambda query: context.render(query, max_bytes=protocol["context_bytes"])

    shard_ws = arm_ws / "test_shards" / f"{split}_{gpu_slot}"
    shard_ws.mkdir(parents=True, exist_ok=True)
    provider_path = make_provider_file(shard_ws / f"provider_{gpu_slot}.json", gpu_slot, shard_ws / "usage.sqlite3")
    client = make_local_client(provider_path, protocol)
    exp = LocalExperiment(protocol, client, shard_ws)
    exp.phase = f"{split}_{gpu_slot}"

    status_key = f"stage2_{arm}_{split}_{gpu_slot}"
    shard_result_path = shard_ws / "shard_result.json"
    if shard_result_path.exists():
        prev = read_json(shard_result_path)
        if (prev.get("status") == "complete"
                and prev.get("task_ids") == shard_ids
                and prev.get("artifact_digest") == digest(artifact)):
            update_status(status_key, {
                "stage": "stage2", "arm": arm, "split": split, "gpu": gpu_slot,
                "state": "complete", "completed": len(shard_ids), "total": len(shard_ids),
                "successes": sum(1 for r in prev["per_example_scores"] if r["score"] > 0.5),
                "ledger": client.ledger.summary(),
            })
            log_event({"event": "stage2_shard_reused", "arm": arm, "split": split, "gpu": gpu_slot})
            return

    state = {
        "stage": "stage2",
        "arm": arm,
        "split": split,
        "gpu": gpu_slot,
        "pid": os.getpid(),
        "state": "running",
        "completed": 0,
        "total": len(shard_ids),
        "successes": 0,
        "current_task": None,
        "current_step": 0,
        "cache_hits": 0,
        "trimmed_calls": 0,
        "started_utc": now(),
    }
    update_status(status_key, state)

    orig_completion = Experiment.completion

    def tracked_completion(self_exp, *, model, messages):
        state["current_step"] += 1
        call_messages = messages
        total_chars = sum(len(m.get("content", "")) for m in messages)
        if total_chars > 500_000:
            call_messages, trim_info = _fit_stage2_messages_to_context(self_exp.client, messages)
            state["trimmed_calls"] += 1
            log_event({
                "event": "stage2_context_trimmed",
                "arm": arm,
                "split": split,
                "gpu": gpu_slot,
                "task_id": state["current_task"],
                "step": state["current_step"],
                "reason": "pre_cap_over_500k_chars",
                **trim_info,
            })
        try:
            ans = orig_completion(self_exp, model=model, messages=call_messages)
        except ProviderError as exc:
            if not str(exc).startswith("Local context overflow:"):
                raise
            call_messages, trim_info = _fit_stage2_messages_to_context(self_exp.client, call_messages)
            state["trimmed_calls"] += 1
            log_event({
                "event": "stage2_context_trimmed",
                "arm": arm,
                "split": split,
                "gpu": gpu_slot,
                "task_id": state["current_task"],
                "step": state["current_step"],
                "reason": str(exc),
                **trim_info,
            })
            ans = orig_completion(self_exp, model=model, messages=call_messages)
        meta = getattr(self_exp.client, "last_metadata", {})
        if meta.get("cache_hit"):
            state["cache_hits"] += 1
        state["ledger"] = self_exp.client.ledger.summary()
        update_status(status_key, state)
        return ans

    Experiment.completion = tracked_completion

    trackers: dict[str, Any] = {}
    per_example: list[dict[str, Any]] = []
    context_digests: list[str] = []
    try:
        for tid in shard_ids:
            state["current_task"] = tid
            state["current_step"] = 0
            update_status(status_key, state)
            res = exp._appworld_rollout({"id": tid, "split": split}, render, split)
            trackers[tid] = res["tracker"]
            ok = bool(res["success"])
            per_example.append({"id": tid, "score": float(ok), "steps": res["steps"]})
            context_digests.append(res["context_digest"])
            state["completed"] += 1
            state["successes"] += int(ok)
            state["current_task"] = None
            state["current_step"] = 0
            state["ledger"] = client.ledger.summary()
            update_status(status_key, state)
            log_event({
                "event": "stage2_task_done", "arm": arm, "split": split, "gpu": gpu_slot,
                "task_id": tid, "success": ok, "steps": res["steps"],
                "progress": f"{state['completed']}/{state['total']}",
            })

        shard_data = {
            "status": "complete",
            "arm": arm,
            "split": split,
            "gpu": gpu_slot,
            "artifact_digest": digest(artifact),
            "task_ids": shard_ids,
            "trackers": trackers,
            "per_example_scores": per_example,
            "context_digests": context_digests,
            "ledger_snapshot": client.ledger.summary(),
            "completed_utc": now(),
        }
        atomic_json(shard_result_path, shard_data)
        state.update({"state": "complete", "finished_utc": now(), "ledger": client.ledger.summary()})
        update_status(status_key, state)
        log_event({"event": "stage2_shard_finished", "arm": arm, "split": split, "gpu": gpu_slot, "successes": state["successes"], "total": state["total"]})
    except BaseException as exc:
        state.update({"state": "failed", "error_class": type(exc).__name__, "error": str(exc)[:300]})
        update_status(status_key, state)
        log_event({"event": "stage2_shard_failed", "arm": arm, "split": split, "gpu": gpu_slot, "error_class": type(exc).__name__, "error": str(exc)[:300]})
        raise


def merge_stage2_split(arm: str, split: str) -> dict[str, Any]:
    sys.path.insert(0, str(PROJECT / "src"))
    from rsi.appworld_env import aggregate_scores
    from rsi.io import atomic_json, digest

    arm_ws = RUNS_DIR / arm
    arm_result = read_json(arm_ws / "result.json")
    artifact_digest = digest(arm_result["artifact"])
    expected_ids = PLAN["test_ids"][split]

    s0 = read_json(arm_ws / "test_shards" / f"{split}_gpu0" / "shard_result.json")
    s1 = read_json(arm_ws / "test_shards" / f"{split}_gpu1" / "shard_result.json")
    assert s0["status"] == "complete" and s1["status"] == "complete"
    assert s0["artifact_digest"] == artifact_digest and s1["artifact_digest"] == artifact_digest

    trackers = {**s0["trackers"], **s1["trackers"]}
    per_example = s0["per_example_scores"] + s1["per_example_scores"]
    context_digests = s0["context_digests"] + s1["context_digests"]
    assert [r["id"] for r in per_example] == expected_ids
    assert set(trackers) == set(expected_ids)

    agg = aggregate_scores(trackers)
    merged = {
        "arm": arm,
        "split": split,
        "count": len(expected_ids),
        "score": agg["task_goal_completion"] / 100.0,
        "metrics": agg,
        "per_example_scores": per_example,
        "context_digests": context_digests,
        "artifact_digest": artifact_digest,
        "shard_ledgers": {
            "gpu0": s0["ledger_snapshot"],
            "gpu1": s1["ledger_snapshot"],
        },
        "merged_utc": now(),
    }
    atomic_json(arm_ws / f"evaluation_{split}.json", merged)
    log_event({
        "event": "stage2_split_merged", "arm": arm, "split": split,
        "TGC": agg["task_goal_completion"], "SGC": agg["scenario_goal_completion"],
    })
    return merged


def run_parallel_procs(specs: list[tuple[str, list[str], Path]]) -> None:
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1"}
    procs: list[tuple[str, subprocess.Popen, Any]] = []
    try:
        for name, cmd, log_path in specs:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            stream = log_path.open("ab")
            p = subprocess.Popen(cmd, cwd=BASE, env=env, stdout=stream, stderr=subprocess.STDOUT)
            procs.append((name, p, stream))
        failed = []
        for name, p, stream in procs:
            code = p.wait()
            stream.close()
            if code != 0:
                failed.append((name, code))
        if failed:
            raise RuntimeError(f"Parallel worker(s) failed: {failed}")
    except BaseException:
        for _, p, stream in procs:
            if p.poll() is None:
                try:
                    p.send_signal(signal.SIGINT)
                except OSError:
                    pass
        for _, p, stream in procs:
            if p.poll() is None:
                try:
                    p.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    p.kill()
            if not stream.closed:
                stream.close()
        raise


def execute_orchestrator(stage: str, resume: bool) -> None:
    if sys.executable != RUNTIME["appworld_python"]:
        raise ValueError(f"Orchestrator must run with {RUNTIME['appworld_python']}, got {sys.executable}")
    verify_offline()
    if stage == "stage2":
        verify_global_freeze()

    STATUS_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    with (BASE / "execution.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another run_experiment.py instance is already running!") from exc

        update_status("orchestrator", {"stage": stage, "state": "launching_servers", "pid": os.getpid(), "resume": resume})
        log_event({"event": "orchestrator_started", "stage": stage, "resume": resume, "pid": os.getpid()})
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1"}
        services_launched = False
        try:
            subprocess.run([RUNTIME["model_python"], str(BASE / "launch_services.py")], cwd=BASE, env=env, check=True)
            services_launched = True

            if stage in {"stage1", "all"}:
                update_status("orchestrator", {"stage": "stage1", "state": "running", "pid": os.getpid()})
                # GPU 1 (A800): baseline -> ace ; GPU 0 (A100): mce (well balanced ~2-2.5h total)
                resume_flag = ["--resume"] if resume else []
                gpu1_cmd = [
                    RUNTIME["appworld_python"], str(BASE / "run_experiment.py"),
                    "--stage1-worker", "baseline,ace", "--gpu", "gpu1", *resume_flag,
                ]
                gpu0_cmd = [
                    RUNTIME["appworld_python"], str(BASE / "run_experiment.py"),
                    "--stage1-worker", "mce", "--gpu", "gpu0", *resume_flag,
                ]
                run_parallel_procs([
                    ("stage1_gpu1_baseline_ace", gpu1_cmd, BASE / "logs/stage1_gpu1.log"),
                    ("stage1_gpu0_mce", gpu0_cmd, BASE / "logs/stage1_gpu0.log"),
                ])
                freeze_all_arms()
                update_status("orchestrator", {"stage": "stage1", "state": "complete", "pid": os.getpid()})

            if stage in {"stage2", "all"}:
                verify_global_freeze()
                update_status("orchestrator", {"stage": "stage2", "state": "running", "pid": os.getpid()})
                for arm in PLAN["arms"]:
                    for split in ("test_normal", "test_challenge"):
                        eval_file = RUNS_DIR / arm / f"evaluation_{split}.json"
                        if eval_file.exists():
                            log_event({"event": "stage2_split_already_merged", "arm": arm, "split": split})
                            continue
                        update_status("orchestrator", {
                            "stage": "stage2", "state": "running", "current_arm": arm,
                            "current_split": split, "pid": os.getpid(),
                        })
                        run_parallel_procs([
                            (
                                f"s2_{arm}_{split}_gpu0",
                                [RUNTIME["appworld_python"], str(BASE / "run_experiment.py"),
                                 "--stage2-worker", arm, "--split", split, "--gpu", "gpu0"],
                                BASE / f"logs/stage2_{arm}_{split}_gpu0.log",
                            ),
                            (
                                f"s2_{arm}_{split}_gpu1",
                                [RUNTIME["appworld_python"], str(BASE / "run_experiment.py"),
                                 "--stage2-worker", arm, "--split", split, "--gpu", "gpu1"],
                                BASE / f"logs/stage2_{arm}_{split}_gpu1.log",
                            ),
                        ])
                        merge_stage2_split(arm, split)
                subprocess.run([RUNTIME["appworld_python"], str(BASE / "summarize_results.py")], cwd=BASE, env=env, check=True)
                update_status("orchestrator", {"stage": stage, "state": "complete", "pid": os.getpid()})
            log_event({"event": "orchestrator_finished", "stage": stage, "status": "complete"})
        except BaseException as exc:
            update_status("orchestrator", {"stage": stage, "state": "failed", "error_class": type(exc).__name__, "error": str(exc)[:300]})
            log_event({"event": "orchestrator_failed", "stage": stage, "error_class": type(exc).__name__, "error": str(exc)[:300]})
            raise
        finally:
            if services_launched:
                subprocess.run([RUNTIME["model_python"], str(BASE / "stop_services.py")], cwd=BASE, env=env, check=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--stage", choices=("stage1", "stage2", "all"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stage1-worker", type=str, help="Comma-separated arm(s): baseline,ace,mce")
    parser.add_argument("--stage2-worker", choices=("baseline", "ace", "mce"))
    parser.add_argument("--split", choices=("test_normal", "test_challenge"))
    parser.add_argument("--gpu", choices=("gpu0", "gpu1"))
    args = parser.parse_args()

    if args.offline:
        print(json.dumps(verify_offline(), ensure_ascii=False, indent=2))
    elif args.stage1_worker:
        assert args.gpu
        for arm in [a.strip() for a in args.stage1_worker.split(",") if a.strip()]:
            assert arm in ("baseline", "ace", "mce"), f"Invalid arm: {arm}"
            run_stage1_worker(arm, args.gpu, resume=args.resume)
    elif args.stage2_worker:
        assert args.split and args.gpu
        run_stage2_worker(args.stage2_worker, args.split, args.gpu)
    elif args.stage:
        execute_orchestrator(args.stage, resume=args.resume)
    else:
        parser.error("Specify --offline or --stage {stage1|stage2|all}")


if __name__ == "__main__":
    main()