#!/usr/bin/env python3
"""Bounded, offline Qwen3 load/inference checks; never opens final test data.

Run with the existing verl310 Python. This is an engineering validation,
not a registered experiment or an AppWorld benchmark run.
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rsi.io import atomic_json


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("/home/linjiasu/work/models/Qwen3-14B"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu-uuid", required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_uuid
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    state = {
        "kind": "local_model_engineering_validation",
        "started_at": utc(), "stage": "starting", "status": "running",
        "model_path": str(args.model.resolve()),
        "model_revision": "40c069824f4251a91eefaf281ebe4c544efd3e18",
        "gpu_uuid": args.gpu_uuid, "pid": os.getpid(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "final_test_accessed": False, "benchmark_run": False,
        "enable_thinking": False, "dtype": "bfloat16",
        "attention_implementation": "sdpa", "seed": 42,
        "generation": {"do_sample": False, "temperature": None, "top_p": None, "top_k": None},
        "context_limit_tokens": 16384, "per_call_max_time_seconds": 150,
        "probes": [],
    }
    model = tokenizer = None

    def save(stage: str) -> None:
        state["stage"] = stage
        state["updated_at"] = utc()
        atomic_json(args.output / "validation.json", state)
        print(json.dumps({"stage": stage, "at": state["updated_at"]}), flush=True)

    try:
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from rsi.appworld_env import extract_react_code
        from rsi.finer import generate_rollout, load_examples

        torch.set_num_threads(8)
        torch.manual_seed(42)
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Expected exactly one visible CUDA device")
        free, total = torch.cuda.mem_get_info(0)
        if free < 50 * 1024 ** 3:
            raise RuntimeError("Selected GPU has less than 50 GiB free; do not disturb other jobs")
        state["environment"] = {
            "python": sys.version, "executable": sys.executable,
            "torch": torch.__version__, "transformers": transformers.__version__,
            "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
            "gpu_free_bytes_before": free, "gpu_total_bytes": total,
        }
        save("loading")
        started = time.perf_counter()
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
        model = AutoModelForCausalLM.from_pretrained(
            args.model, local_files_only=True, trust_remote_code=False,
            dtype=torch.bfloat16, device_map={"": "cuda:0"}, attn_implementation="sdpa",
        ).eval()
        torch.cuda.synchronize()
        state["load_seconds"] = round(time.perf_counter() - started, 3)
        state["parameters"] = sum(p.numel() for p in model.parameters())
        state["parameter_dtypes"] = sorted({str(p.dtype) for p in model.parameters()})
        state["parameter_devices"] = sorted({str(p.device) for p in model.parameters()})
        state["model_loaded"] = True
        state["gpu_allocated_bytes_after_load"] = torch.cuda.memory_allocated()
        if state["parameter_dtypes"] != ["torch.bfloat16"]:
            raise RuntimeError("Unexpected model parameter dtype")
        save("loaded")

        def generate(name: str, messages: list[dict[str, str]], max_new_tokens: int) -> tuple[str, dict]:
            rendered = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )
            if not rendered.endswith("<think>\n\n</think>\n\n"):
                raise RuntimeError("Non-thinking chat template prefix not present")
            inputs = tokenizer(rendered, return_tensors="pt", add_special_tokens=False).to("cuda:0")
            count = inputs["input_ids"].shape[1]
            if count + max_new_tokens > state["context_limit_tokens"]:
                raise RuntimeError(f"Context overflow: {count} + {max_new_tokens}")
            save("generating_" + name)
            torch.cuda.synchronize()
            started = time.perf_counter()
            with torch.inference_mode():
                output = model.generate(
                    **inputs, max_new_tokens=max_new_tokens, max_time=150,
                    do_sample=False, temperature=None, top_p=None, top_k=None,
                    use_cache=True, pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=model.generation_config.eos_token_id,
                )
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            ids = output[0, count:].tolist()
            response = tokenizer.decode(ids, skip_special_tokens=True)
            eos_ids = model.generation_config.eos_token_id
            if isinstance(eos_ids, int):
                eos_ids = [eos_ids]
            probe = {
                "name": name, "messages": [dict(message) for message in messages], "input_tokens": count,
                "max_new_tokens": max_new_tokens, "generated_tokens": len(ids),
                "generation_seconds": round(elapsed, 3),
                "tokens_per_second": round(len(ids) / elapsed, 3),
                "ended_with_eos": bool(ids and ids[-1] in eos_ids),
                "new_thinking_tag_present": "<think>" in response or "</think>" in response,
                "output": response,
            }
            state["probes"].append(probe)
            save("generated_" + name)
            return response, probe

        text, probe = generate("basic", [{"role": "user", "content": "Reply with exactly MODEL_OK and nothing else."}], 32)
        probe["passed"] = text.strip() == "MODEL_OK"

        # Exactly one train example, fixed first eligible row; no validation or test loading.
        example = load_examples(ROOT / "data/finer", "train", limit=1)[0]
        def complete(**kwargs: object) -> str:
            response, _ = generate("finer_train_one", kwargs["messages"], 512)
            return response
        rollout = generate_rollout(example, "", complete, "Qwen3-14B-local-validation")
        state["finer"] = {
            "split": "train", "count": 1, "example_id": example.id,
            "score": rollout["score"], "format_error": rollout["format_error"],
            "prediction": rollout["prediction"], "label": example.label,
            "note": "One engineering check; not a capability estimate or benchmark result.",
        }
        state["probes"][-1]["passed"] = not rollout["format_error"]

        # Synthetic two-step action/observation protocol; model code is never executed.
        messages = [{"role": "user", "content": (
            "Synthetic AppWorld-style protocol check. Available mock API: "
            "apis.mock.list_items() returns item counts; apis.mock.complete_task(total=integer) finishes. "
            "For this first action, respond with exactly one fenced python block containing "
            "print(apis.mock.list_items()). Do not call complete_task yet."
        )}]
        text, probe = generate("appworld_synthetic_step1", messages, 160)
        code, fixed = extract_react_code(text)
        expected = ast.dump(ast.parse("print(apis.mock.list_items())"))
        try:
            probe["passed"] = bool(code) and ast.dump(ast.parse(code)) == expected
        except SyntaxError:
            probe["passed"] = False
        probe["extracted_code"] = code
        messages.extend([
            {"role": "assistant", "content": fixed},
            {"role": "user", "content": (
                'Output:\n```\n[{"count": 2}, {"count": 3}]\n```\n'
                'Finish by responding with one fenced python block containing '
                'apis.mock.complete_task(total=<sum of the returned counts>). Use a literal integer.'
            )},
        ])
        text, probe = generate("appworld_synthetic_step2", messages, 160)
        code, _ = extract_react_code(text)
        try:
            probe["passed"] = bool(code) and ast.dump(ast.parse(code)) == ast.dump(ast.parse("apis.mock.complete_task(total=5)"))
        except SyntaxError:
            probe["passed"] = False
        probe["extracted_code"] = code
        state["appworld"] = {
            "kind": "synthetic_two_turn_parser_check", "real_environment_used": False,
            "generated_code_executed": False,
        }

        # A bounded ~8K token synthetic context; not a claimed max-context benchmark.
        lines = [f"Memo {i:04d}: ordinary reference material; no actions required.\n" for i in range(530)]
        lines.insert(260, "The requested lookup value is CONTEXT_OK.\n")
        text, probe = generate("synthetic_context", [{"role": "user", "content": (
            "Read the memo and return only the requested lookup value.\n" + "".join(lines)
            + "\nWhat is the requested lookup value? Reply with only that value."
        )}], 32)
        probe["passed"] = text.strip() == "CONTEXT_OK"
        state["passed"] = all(p["passed"] and p["ended_with_eos"] and not p["new_thinking_tag_present"] for p in state["probes"])
        state["gpu_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        state["gpu_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        state["status"] = "passed" if state["passed"] else "checks_failed"
        save("checks_complete")
    except BaseException as exc:
        state["status"] = "error"
        state["error"] = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
        save("error")
    finally:
        model = None
        tokenizer = None
        gc.collect()
        if "torch" in sys.modules:
            import torch
            if torch.cuda.is_initialized():
                torch.cuda.empty_cache()
                state["gpu_allocated_bytes_after_cleanup"] = torch.cuda.memory_allocated()
        state["finished_at"] = utc()
        save("finished")
    return 0 if state["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
