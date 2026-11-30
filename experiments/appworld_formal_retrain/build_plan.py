"""Generate locked plan.json and per-arm protocol JSONs using official AppWorld split IDs only."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parent
PROJECT = BASE / "project"
ROOT = BASE.parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from rsi.appworld_env import list_task_ids, select_scenarios
from rsi.ace_appworld import PROFILE as ACE_PROFILE, prompt_hashes


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def main() -> None:
    appworld_root = PROJECT / ".appworld"
    # Read split IDs ONLY (never task text or references).
    train_all = list_task_ids(appworld_root, "train")
    dev_all = list_task_ids(appworld_root, "dev")
    normal_all = list_task_ids(appworld_root, "test_normal")
    challenge_all = list_task_ids(appworld_root, "test_challenge")

    train_ids = select_scenarios(train_all, 4, 42)
    excluded_dev = [
        "6c2c621_1", "6c2c621_2", "6c2c621_3",
        "6bdbc26_1", "6bdbc26_2", "6bdbc26_3",
    ]
    val_ids = [x for x in select_scenarios(dev_all, 19, 42) if x not in set(excluded_dev)][:30]
    test_normal_ids = select_scenarios(normal_all, 25, 20261123)
    test_challenge_ids = select_scenarios(challenge_all, 25, 20261123)

    # Sanity checks: complete 3-task scenarios and zero split overlap.
    assert len(train_ids) == 12
    assert len(val_ids) == 30
    assert len(test_normal_ids) == 75
    assert len(test_challenge_ids) == 75
    assert not (set(train_ids) & set(val_ids))
    assert not (set(train_ids) & set(test_normal_ids))
    assert not (set(train_ids) & set(test_challenge_ids))
    assert not (set(val_ids) & set(test_normal_ids))
    assert not (set(val_ids) & set(test_challenge_ids))
    assert not (set(test_normal_ids) & set(test_challenge_ids))
    for name, ids, expected_scenarios in (
        ("train", train_ids, 4),
        ("val", val_ids, 10),
        ("test_normal", test_normal_ids, 25),
        ("test_challenge", test_challenge_ids, 25),
    ):
        groups: dict[str, list[str]] = {}
        for tid in ids:
            groups.setdefault(tid.rsplit("_", 1)[0], []).append(tid)
        assert len(groups) == expected_scenarios, (name, len(groups))
        assert all(len(v) == 3 for v in groups.values()), name

    historical_reg = json.loads((ROOT / "runs/local_qwen3_formal_40k_v1/registry.json").read_text())
    hist_normal = historical_reg["task_ids"]["appworld"]["test"]["test_normal"]
    hist_challenge = historical_reg["task_ids"]["appworld"]["test"]["test_challenge"]

    # Deterministic 2-GPU test shards (complete scenarios per shard: 13 scenarios=39 tasks on gpu0, 12 scenarios=36 tasks on gpu1)
    test_shards = {
        "test_normal": {"gpu0": test_normal_ids[:39], "gpu1": test_normal_ids[39:]},
        "test_challenge": {"gpu0": test_challenge_ids[:39], "gpu1": test_challenge_ids[39:]},
    }
    assert test_shards["test_normal"]["gpu0"] + test_shards["test_normal"]["gpu1"] == test_normal_ids
    assert test_shards["test_challenge"]["gpu0"] + test_shards["test_challenge"]["gpu1"] == test_challenge_ids

    common_protocol = {
        "stage": "formal",
        "backend": "local_qwen3",
        "dataset": "appworld",
        "seed": 42,
        "test_seed": 20261123,
        "patience": 2,
        "context_bytes": 12000,
        "with_training_ground_truth": True,
        "eval_workers": 1,
        "train_scenarios": 4,
        "val_scenarios": 10,
        "test_scenarios_per_split": 25,
        "max_steps": 40,
        "environment_seed": 123,
        "environment_timeout_seconds": 100,
        "prompt_variant": "matched",
        "max_run_seconds": 86400,
        "context_extension_policy": "admission-40k-v1",
    }

    protocols = {
        "baseline": {
            **common_protocol,
            "method": "baseline",
            "protocol_revision": "appworld-formal-retrain-baseline-v1",
            "role_contract": "frozen-context-v1",
            "training_feedback_protocol": "upstream-conversation-v1",
            "max_learning_calls": 1,
        },
        "ace": {
            **common_protocol,
            "method": "ace",
            "protocol_revision": "appworld-upstream-conversation-add-only-v2",
            "role_contract": "upstream-conversation-v1",
            "training_feedback_protocol": "upstream-conversation-v1",
            "ace_role_profile": ACE_PROFILE,
            "ace_epochs": 1,
            "max_learning_calls": 24,
            "max_evidence_reads_per_completion": 0,
            "max_evidence_reads_total": 0,
            "learning_dialogue_reserve_tokens": 0,
            "capacity_policy": "strict",
        },
        "mce": {
            **common_protocol,
            "method": "mce",
            "protocol_revision": "appworld-formal-retrain-mce-compact-v1",
            "role_contract": "frozen-context-v1",
            "training_feedback_protocol": "mce-appworld-compact-v1",
            "mce_response_policy": "concise-actions-v1",
            "mce_iterations": 2,
            "max_learning_calls": 40,
            "max_evidence_reads_per_completion": 0,
            "max_evidence_reads_total": 0,
            "learning_dialogue_reserve_tokens": 0,
        },
    }

    for arm, proto in protocols.items():
        write_json(BASE / "protocols" / f"{arm}.json", proto)

    # Record current isolated project source hashes (after pre-edit backup & local_runner patch)
    source_hashes = {}
    for path in sorted(PROJECT.rglob("*")):
        rel = path.relative_to(PROJECT)
        if "__pycache__" in rel.parts or rel.parts[:2] in {(".appworld", "data"), (".appworld", "experiments")}:
            continue
        if path.is_file() and not path.is_symlink():
            source_hashes[str(rel)] = hashlib.sha256(path.read_bytes()).hexdigest()

    plan = {
        "experiment_id": "appworld_formal_retrain_20261127",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "root": str(ROOT),
        "base_dir": str(BASE),
        "project_dir": str(PROJECT),
        "arms": ["baseline", "ace", "mce"],
        "selection_policy": "strict-best on 10-scenario (30-task) held-out dev split; ties keep prior best; all 3 arms frozen before any test evaluation",
        "train_ids": train_ids,
        "val_ids": val_ids,
        "excluded_dev_ids": excluded_dev,
        "test_ids": {
            "test_normal": test_normal_ids,
            "test_challenge": test_challenge_ids,
        },
        "test_shards": test_shards,
        "historical_test_overlap": {
            "test_normal_overlap_count": len(set(test_normal_ids) & set(hist_normal)),
            "test_challenge_overlap_count": len(set(test_challenge_ids) & set(hist_challenge)),
            "note": "Selected 25+25 scenarios via seed=20261123 include the 3+3=18 historical tasks as prefix; also forms an exact prefix of full 56+139 official test splits for zero-waste future expansion.",
        },
        "runtime": {
            "model_python": "/home/linjiasu/miniconda3/envs/verl310/bin/python",
            "appworld_python": str(ROOT / ".venv-appworld/bin/python"),
            "torch": "2.9.0+cu128",
            "transformers": "4.56.2",
            "model": "Qwen3-14B-local",
            "model_path": "/home/linjiasu/work/models/Qwen3-14B",
            "model_revision": "40c069824f4251a91eefaf281ebe4c544efd3e18",
            "context_limit_tokens": 40960,
            "max_output_tokens": 4096,
            "generation_protocol": "suppress_think_tokens_v1",
            "answer_parser": "strict_nonthinking_v1",
            "gpus": {
                "gpu0": {
                    "gpu_uuid": "GPU-a535f224-08ad-a8ea-123f-623cebb5aab1",
                    "gpu_name": "NVIDIA A100 80GB PCIe",
                    "port": 8768,
                    "max_requests": 40000,
                },
                "gpu1": {
                    "gpu_uuid": "GPU-088300e0-f5e6-f36b-d0ae-9594318f7d28",
                    "gpu_name": "NVIDIA A800 80GB PCIe",
                    "port": 8766,
                    "max_requests": 40000,
                },
            },
        },
        "ace_prompt_hashes": prompt_hashes(),
        "project_source_count": len(source_hashes),
        "project_source_digest": hashlib.sha256(
            json.dumps(source_hashes, sort_keys=True).encode("utf-8")
        ).hexdigest(),
    }

    write_json(BASE / "project_source_hashes.json", source_hashes)
    write_json(BASE / "plan.json", plan)
    print(json.dumps({
        "status": "PLAN_GENERATED",
        "train_tasks": len(train_ids),
        "val_tasks": len(val_ids),
        "test_normal_tasks": len(test_normal_ids),
        "test_challenge_tasks": len(test_challenge_ids),
        "project_source_count": len(source_hashes),
        "project_source_digest": plan["project_source_digest"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()