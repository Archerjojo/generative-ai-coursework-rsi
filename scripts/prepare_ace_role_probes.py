#!/usr/bin/env python3
"""Render six SAVED TRAIN episodes for both learning roles; never run inference.

Historical records did not capture initial messages. Reconstruct only their
matched initial prompt from public TRAIN specs and pinned prompt source, and
verify its context against the original episode. Future runs capture messages.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rsi.ace import Playbook
from rsi.ace_appworld import PROFILE, build_role_messages, prompt_hashes
from rsi.appworld_conversation import training_conversation
from rsi.appworld_env import _text_to_messages
from rsi.io import atomic_json, digest, read_json
from rsi.training_evidence import SCHEMA, TrainingEvidenceStore

TRAIN_IDS = ("afc0fce_1", "afc0fce_2", "afc0fce_3", "76f2c72_1", "76f2c72_2", "76f2c72_3")


def reconstruct_initial(source_root, raw, playbook):
    from jinja2 import StrictUndefined, Template
    if raw.get("split") != "train" or raw.get("id") not in TRAIN_IDS:
        raise PermissionError("Only the six registered TRAIN cases can be reconstructed")
    if digest(playbook.render()) != raw["context_digest"]:
        raise ValueError("Historical solver playbook does not match the saved episode")
    specs_path = source_root / ".appworld/data/tasks" / raw["id"] / "specs.json"
    specs = read_json(specs_path)
    if specs["instruction"] != raw["query"]:
        raise ValueError("Public training instruction differs from the saved episode")
    apps_path = source_root / "vendor/ace-appworld/src/appworld/apps/__init__.py"
    tree = ast.parse(apps_path.read_text())
    assignment = next(node for node in tree.body if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "APP_TO_DESCRIPTION" for t in node.targets))
    descriptions = ast.literal_eval(assignment.value)
    template_path = ROOT / "vendor/ace-appworld/experiments/prompts/react.txt"
    # The matched solver uses this template; do not change its demonstrations.
    rendered = Template(template_path.read_text(), undefined=StrictUndefined).render(
        input_str=raw["query"], main_user=specs["supervisor"],
        app_descriptions=json.dumps([{"name": k, "description": v}
            for k, v in descriptions.items()], indent=1), playbook=playbook.render()).lstrip()
    messages = _text_to_messages(rendered)
    if playbook.render():
        messages[-1]["content"] += (
            "\n\nReusable context from training tasks:\n### PLAYBOOK BEGIN\n"
            + playbook.render() + "\n### PLAYBOOK END\n")
    return messages, {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in (specs_path, apps_path, template_path)}


def prepare(source_root: Path, output: Path, *, tokenizer=None):
    if output.exists():
        raise ValueError("Use a fresh directory; offline requests are immutable")
    source_root = Path(source_root).resolve()
    learning = source_root / "runs/local_qwen3_formal_40k_v1/appworld_ace/learning/epoch_001"
    evidence = source_root / "runs/local_qwen3_formal_40k_v1/appworld_ace/training_evidence"
    playbook = Playbook()
    requests, rows = [], []
    # All paths below are explicit training artifacts. No validation/test loader.
    for index, task_id in enumerate(TRAIN_IDS):
        directory = learning / f"item_{index:05d}"
        generator_path = directory / "generator.json"
        saved_view = read_json(generator_path)["rollout"]
        if saved_view.get("id") != task_id or saved_view.get("split") != "train":
            raise ValueError("Saved training order differs from the registered six tasks")
        record_id = saved_view["_training_evidence"]["record_id"]
        if len(record_id) != 64 or any(c not in "0123456789abcdef" for c in record_id):
            raise ValueError("Invalid training evidence ID")
        raw_path = evidence / (record_id + ".json")
        raw = read_json(raw_path)
        # Validate without modifying the historical evidence directory.
        TrainingEvidenceStore(output / "unused", allowed_task_ids=TRAIN_IDS)._validate(raw)
        if (raw["id"] != task_id or raw["task_id"] != task_id
                or digest({"schema": SCHEMA, "raw": raw}) != record_id
                or digest(raw) != saved_view["_training_evidence"]["raw_sha256"]):
            raise ValueError("Historical TRAIN evidence provenance differs")
        initial, public_sources = reconstruct_initial(source_root, raw, playbook)
        reconstructed = {**raw, "solver_initial_messages": initial}
        view = training_conversation(reconstructed, record_id=record_id)
        # The view hashes the reconstructed record, not the historical file.
        view["_conversation_evidence"]["initial_messages_source"] = "offline_reconstruction_from_train_specs"
        reflection_path = directory / "reflector_01.json"
        reflection_text = read_json(reflection_path)["response"]
        for role in ("reflector", "curator"):
            messages = build_role_messages(role, view, playbook,
                reflection=reflection_text if role == "curator" else None)
            count = None
            if tokenizer is not None:
                count = len(tokenizer.apply_chat_template(messages, tokenize=True,
                    add_generation_prompt=True, enable_thinking=False))
                if count <= 0 or count + 4096 > 40960:
                    raise ValueError("Conversation fails 40K admission; no extra truncation permitted")
            request = {"model": "Qwen3-14B-local", "messages": messages}
            name = task_id + "_" + role + ".json"
            requests.append((name, request))
            rows.append({"task_id": task_id, "role": role, "request_file": name,
                "request_digest": digest(request), "input_tokens": count,
                "reserved_output_tokens": 4096,
                "admission": "PASS" if count is not None else "NOT_CHECKED_DO_NOT_SUBMIT",
                "source_raw_file": str(raw_path),
                "source_raw_file_sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
                "source_reflection_file": str(reflection_path) if role == "curator" else None,
                "source_reflection_file_sha256": hashlib.sha256(reflection_path.read_bytes()).hexdigest() if role == "curator" else None,
                "playbook_digest": playbook.digest,
                "public_reconstruction_sources": public_sources,
                "conversation": view["_conversation_evidence"]})
        playbook = Playbook.from_dict(read_json(directory / "record.json")["playbook"])
    output.mkdir(parents=True)
    for name, request in requests:
        atomic_json(output / name, request)
    manifest = {"status": "OFFLINE_RENDERED_NOT_RUN", "profile": PROFILE,
        "prompt_hashes": prompt_hashes(), "cases": rows, "context_limit_tokens": 40960,
        "actual_model_generations": 0, "new_environment_rollouts": 0,
        "evidence_page_followups": 0,
        "initial_messages": "Reconstructed historical matched prompt; future runs capture actual messages.",
        "curator_reflection": "Exact saved historical local-schema text, for offline inspection only; new training uses native Reflector output.",
        "terminal_observation": "Included, as in the local solver; pinned upstream appends outputs only before the next solver turn.",
        "purpose": "Offline input verification, not an execution plan or a learning-performance result."}
    atomic_json(output / "manifest.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokenizer-path", type=Path)
    args = parser.parse_args()
    tokenizer = None
    if args.tokenizer_path:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(args.tokenizer_path),
            local_files_only=True, trust_remote_code=False)
    result = prepare(args.source_root, args.output, tokenizer=tokenizer)
    print(json.dumps({"status": result["status"], "cases": [
        {key: row[key] for key in ("task_id", "role", "input_tokens", "admission")}
        for row in result["cases"]]}))


if __name__ == "__main__":
    main()
