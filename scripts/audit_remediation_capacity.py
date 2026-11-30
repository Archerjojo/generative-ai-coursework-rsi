"""Recount remediation learning prompts with the current role contracts; no inference."""
from __future__ import annotations

from pathlib import Path
import json
import sys
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rsi.io import canonical, read_json, atomic_json
from rsi.local_client import LocalClientConfig
from rsi.local_runner import LocalExperiment
from rsi.runner import Experiment
from rsi.mce import _BASE_PROMPT
from rsi.mce import MCELearner, MCEConfig
from rsi.finer import load_examples
from validate_local_remediation import fixed_inputs, engineering_experiment, RUN, PROTOCOL

MODEL = Path("/home/linjiasu/work/models/Qwen3-14B")
OUTPUT = RUN / "capacity_current.json"


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    count = lambda messages: len(tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, enable_thinking=False))
    _, base, app_raw, historical6 = fixed_inputs()
    checks = []

    class DummyClient:
        config = type("Config", (), {"max_output_tokens": 4096,
            "context_limit_tokens": 32768})()
        _input_tokens = staticmethod(count)

    with tempfile.TemporaryDirectory(prefix="rsi-remediation-capacity-") as temp:
        for sample_name, rows in (("appworld_local3", app_raw),
                                  ("appworld_historical6_capacity_only", historical6)):
            exp = engineering_experiment(rows, DummyClient(), Path(temp) / sample_name)
            views = [exp._training_view(row) for row in rows]
            envelope = json.loads(base[1]["content"])
            for context_name, files in (("empty", {}), ("representative12KB_not_worst_case",
                    {"rules.md": ("Verify app documentation and task constraints.\n" * 300)[:12000]})):
                constraints = MCELearner(MCEConfig(max_artifact_bytes=12000), None, None, temp)._constraints(files)
                payload = {**envelope, "training_rollouts": views, "prior_best_files": files,
                           "context_constraints": constraints}
                for point, tail in (("first", []), ("after_write", [
                    {"role": "assistant", "content": canonical({"action": "write",
                        "path": "rules.md", "content": "Verify documented parameters before API calls."})},
                    {"role": "user", "content": '{"written":"rules.md"}'}])):
                    messages = [{"role": "system", "content": _BASE_PROMPT},
                                {"role": "user", "content": canonical(payload)}, *tail]
                    with patch("rsi.runner.Experiment.completion", return_value="{}") as called:
                        exp.completion(model=exp.model, messages=messages)
                    sent = called.call_args.kwargs["messages"]
                    tokens = count(sent)
                    required = tokens + 4096 + 4096
                    checks.append({"sample": sample_name, "context": context_name,
                        "point": point, "input_tokens": tokens, "output_reserve": 4096,
                        "dialogue_reserve": 4096, "required": required,
                        "available": 32768, "fits": required <= 32768})

        finer = read_json(ROOT / "runs/formal_finer_mce/learning/iteration_001/prior_rollout/train.json")["rollouts"]
        examples = load_examples(ROOT / "data/finer", "train")
        rows = [row for row in finer if row.get("split") == "train"]
        exp = LocalExperiment.__new__(LocalExperiment)
        exp.protocol = {**PROTOCOL, "dataset": "finer"}
        exp.workspace, exp.dataset, exp.client = Path(temp) / "finer40", "finer", DummyClient()
        exp.model, exp.context_bytes, exp.train = "Qwen3-14B-local", 12000, [examples[0]]
        exp.started, exp.phase = 0, "capacity_only"
        exp.train_dicts = lambda: [{"id": row["id"], "split": "train"} for row in rows]
        views = [exp._training_view(row) for row in rows]
        skill = "Use exact training labels, predictions, scores, and reasoning; verify domain distinctions."
        for context_name, files in (("empty", {}), ("representative12KB_not_worst_case",
                {"rules.md": ("Distinguish closely related accounting tags.\n" * 300)[:12000]})):
            payload = {"task": "Choose the official US GAAP tag for the quoted entity in its sentence.",
                "skill": skill, "prior_best_files": files, "training_rollouts": views,
                "context_constraints": MCELearner(MCEConfig(max_artifact_bytes=12000), None, None, temp)._constraints(files)}
            messages = [{"role": "system", "content": _BASE_PROMPT},
                        {"role": "user", "content": canonical(payload)}]
            with patch("rsi.runner.Experiment.completion", return_value="{}") as called:
                exp.completion(model="Qwen3-14B-local", messages=messages)
            tokens = count(called.call_args.kwargs["messages"])
            required = tokens + 4096 + 4096
            checks.append({"sample": "finer_historical40_capacity_only", "context": context_name,
                "point": "first", "input_tokens": tokens, "output_reserve": 4096,
                "dialogue_reserve": 4096, "required": required,
                "available": 32768, "fits": required <= 32768,
                "training_rows": len(rows), "no_generation": True})

    result = {"identity": "remediation-capacity-audit-current-contract-v1",
        "model": "Qwen3-14B", "model_revision": "40c069824f4251a91eefaf281ebe4c544efd3e18",
        "context_limit": 32768, "no_generation": True, "final_test_accessed": False,
        "checks": checks, "all_fit": all(item["fits"] for item in checks),
        "note": "12KB contexts are representative samples, not worst-case bounds; dynamic guards remain active."}
    if args.output.exists():
        raise FileExistsError(args.output)
    atomic_json(args.output, result)
    print(json.dumps({"checks": len(checks), "all_fit": result["all_fit"],
        "max_required": max(item["required"] for item in checks),
        "failed": [item for item in checks if not item["fits"]]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
