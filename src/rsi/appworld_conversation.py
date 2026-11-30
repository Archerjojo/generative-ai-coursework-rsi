"""Offline learning-role history, following the pinned ACE AppWorld renderer.

This module never constructs an environment or calls a model. Solver messages
are captured before execution; stored assistant text is the actual executed
reply (including its prose), not code reconstructed from a deduplicated table.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping

from .ace import ACEError
from .io import digest
from .training_evidence import CORE

SCHEMA = "appworld-role-conversation-v1"
FEEDBACK_PROTOCOL = "upstream-conversation-v1"
UPSTREAM_COMMIT = "9f3e92155345a9159f3a8b25abc334eeca05b545"
MAX_OBSERVATION_CHARS = 20_000
MAX_HISTORY_CHARS = 400_000  # adaptation_react.py constructor default


def _validate_messages(messages):
    if (not isinstance(messages, list) or not messages
            or any(not isinstance(m, dict) or set(m) != {"role", "content"}
                   or m["role"] not in {"system", "user", "assistant"}
                   or not isinstance(m["content"], str) for m in messages)):
        raise ACEError("Complete ordered conversation messages are required")


def _messages_to_text(messages):
    return "".join(m["role"].upper() + ":\n" + m["content"] for m in messages)


def trim_upstream_messages(messages, instruction_count, *, max_chars=MAX_HISTORY_CHARS):
    """Port the pinned trimmed_messages algorithm, with a no-progress guard.

    Its size check starts after 'Task: ' in the final instruction message.
    It first replaces old Output blocks, then removes old history messages.
    No-progress inputs raise instead of entering the upstream infinite loop.
    """
    _validate_messages(messages)
    if (type(instruction_count) is not int or not 1 <= instruction_count <= len(messages)
            or type(max_chars) is not int or max_chars <= 0):
        raise ACEError("Invalid conversation history bounds")
    before = deepcopy(messages)
    pre = before[:instruction_count - 1]
    post = before[instruction_count - 1:]
    text = _messages_to_text(post)
    if "Task: " not in post[0]["content"]:
        raise ACEError("The final solver instruction must contain Task: ")
    prefix = text[:text.index("Task: ") + 6]
    text = text.removeprefix(prefix)
    observation_index = 0
    hidden = removed = 0
    while len(text) > max_chars:
        previous = deepcopy(post)
        found = False
        if observation_index < len(post) - 5:
            for index, message in enumerate(post[observation_index:]):
                if message["role"] == "user" and message["content"].startswith("Output:"):
                    message["content"] = "Output:\n```\n[NOT SHOWN FOR BREVITY]```\n\n"
                    observation_index += index + 1
                    hidden += 1
                    found = True
                    break
            if not found:
                observation_index = len(post)
        if not found and post:
            first = deepcopy(post[0])
            if not first["content"].endswith("[TRIMMED HISTORY]\n\n"):
                first["content"] += "[TRIMMED HISTORY]\n\n"
            removed += len(post[1:2])
            post = [first] + post[2:]
            found = True
        if not found or post == previous:
            raise ACEError("Conversation cannot fit the upstream history bound")
        text = _messages_to_text(post).removeprefix(prefix)
    return pre + post, {"observations_hidden": hidden, "history_messages_removed": removed}


def training_conversation(raw: Mapping[str, Any], *, record_id: str) -> dict:
    """Build a role view from a previously validated, registered TRAIN record."""
    if raw.get("split") != "train":
        raise PermissionError("Only explicit training conversations are accepted")
    initial = raw.get("solver_initial_messages")
    _validate_messages(initial)
    if initial[-1]["role"] != "user" or raw.get("query", "") not in initial[-1]["content"]:
        raise ACEError("Solver initial messages do not contain the current training task")
    trajectory = raw.get("trajectory")
    if not isinstance(trajectory, list) or len(trajectory) != raw.get("steps"):
        raise ACEError("Every training step must be present")
    messages = deepcopy(initial)
    truncated = []
    from .appworld_env import extract_react_code
    for index, step in enumerate(trajectory):
        if (not isinstance(step, dict) or step.get("steps") != index + 1
                or not isinstance(step.get("assistant_text"), str)
                or not isinstance(step.get("observation"), str)):
            raise ACEError("Every ordered step needs original assistant text and observation")
        if extract_react_code(step["assistant_text"])[0] != step.get("code"):
            raise ACEError("Assistant text differs from executed code")
        observation = step["observation"]
        if len(observation) > MAX_OBSERVATION_CHARS:
            observation = observation[:MAX_OBSERVATION_CHARS] + "\n[REST NOT SHOWN FOR BREVITY]"
            truncated.append(index + 1)
        messages.extend([
            {"role": "assistant", "content": step["assistant_text"] + "\n\n"},
            {"role": "user", "content": "Output:\n```\n" + observation + "```\n\n"},
        ])
    messages, trims = trim_upstream_messages(messages, len(initial))
    view = {key: deepcopy(raw[key]) for key in CORE if key in raw}
    view["conversation_messages"] = messages
    view["_conversation_evidence"] = {
        "schema": SCHEMA, "upstream_commit": UPSTREAM_COMMIT,
        "record_id": record_id, "raw_sha256": digest(dict(raw)),
        "messages_sha256": digest(messages), "initial_message_count": len(initial),
        "max_observation_chars": MAX_OBSERVATION_CHARS,
        "max_history_chars": MAX_HISTORY_CHARS,
        "observation_truncated_steps": truncated, **trims,
        "terminal_observation_included": True,
    }
    return view


def conversation_text(view):
    messages = view.get("conversation_messages")
    _validate_messages(messages)
    evidence = view.get("_conversation_evidence", {})
    if (evidence.get("schema") != SCHEMA
            or evidence.get("upstream_commit") != UPSTREAM_COMMIT
            or evidence.get("messages_sha256") != digest(messages)):
        raise ACEError("Conversation provenance is missing or differs")
    return "\n\n=== FULL CONVERSATION HISTORY ===\n" + "".join(
        f"[{index}] {message['role'].upper()}: {message['content']}\n\n"
        for index, message in enumerate(messages))
