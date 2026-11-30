"""Single-GPU, offline Transformers chat service for bounded local pilots."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import time
import uuid

from .io import atomic_json, canonical


GENERATION_PROTOCOLS = ("native_nonthinking_v1", "suppress_think_tokens_v1")


def generation_settings(tokenizer, protocol: str) -> tuple[dict, dict]:
    """Build a versioned decoding constraint without changing the task prompt.

    These are the dedicated Qwen thought-boundary tokens, not arbitrary text
    heuristics. Verify the actual tokenizer mapping before suppressing them.
    The strict client still rejects malformed text that escapes this constraint.
    """
    if protocol not in GENERATION_PROTOCOLS:
        raise ValueError("Unsupported local generation protocol")
    if protocol == "native_nonthinking_v1":
        return {}, {"generation_protocol": protocol, "suppressed_token_ids": []}
    tokens = {"<think>": 151667, "</think>": 151668}
    for text, expected in tokens.items():
        if (tokenizer.convert_tokens_to_ids(text) != expected
                or tokenizer.encode(text, add_special_tokens=False) != [expected]):
            raise ValueError("Qwen thinking-token identity differs from the registered protocol")
    ids = list(tokens.values())
    return {"suppress_tokens": ids}, {
        "generation_protocol": protocol, "suppressed_token_ids": ids}


def validate_generation_protocol(payload: dict, protocol: str) -> None:
    if payload.get("generation_protocol", "native_nonthinking_v1") != protocol:
        raise ValueError("Generation protocol differs from the server identity")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--gpu-uuid", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--context", type=int, default=32768)
    p.add_argument("--max-output", type=int, default=4096)
    p.add_argument("--max-requests", type=int, default=800)
    p.add_argument("--generation-protocol", choices=GENERATION_PROTOCOLS,
                   default="native_nonthinking_v1")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ.update(CUDA_VISIBLE_DEVICES=args.gpu_uuid, HF_HUB_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(8)
    torch.manual_seed(42)
    if torch.cuda.device_count() != 1 or torch.cuda.mem_get_info()[0] < 50 * 1024**3:
        raise RuntimeError("Select exactly one GPU with at least 50 GiB available")
    started = time.clock_gettime(time.CLOCK_MONOTONIC)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    decoding, protocol_identity = generation_settings(tokenizer, args.generation_protocol)
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True,
        trust_remote_code=False, dtype=torch.bfloat16, device_map={"": "cuda:0"},
        attn_implementation="sdpa").eval()
    eos = model.generation_config.eos_token_id
    eos = eos if isinstance(eos, list) else [eos]
    identity = {"model": "Qwen3-14B-local", "model_path": str(Path(args.model).resolve()),
        "model_revision": args.revision, "dtype": "bfloat16", "attention": "sdpa",
        "enable_thinking": False, "do_sample": False, "seed": 42,
        "context_limit_tokens": args.context, "max_output_tokens": args.max_output,
        "max_generation_seconds": 180, "max_requests": args.max_requests,
        "gpu_uuid": args.gpu_uuid, "gpu_name": torch.cuda.get_device_name(0),
        "torch": torch.__version__, "transformers": transformers.__version__,
        "pid": os.getpid(), "bind": f"127.0.0.1:{args.port}",
        "loaded_seconds": time.clock_gettime(time.CLOCK_MONOTONIC) - started,
        "started_at": datetime.now(timezone.utc).isoformat(), **protocol_identity}
    atomic_json(args.output / "server_identity.json", identity)
    counter = [0]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *values):
            pass

        def send_json(self, status, body):
            raw = canonical(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/health":
                self.send_json(200, {**identity, "requests": counter[0], "status": "ready"})
            else:
                self.send_json(404, {"error": "Unknown endpoint"})

        def do_POST(self):
            begin = time.clock_gettime(time.CLOCK_MONOTONIC)
            request_id = uuid.uuid4().hex
            record = {"request_id": request_id, "path": self.path,
                      "created_at": datetime.now(timezone.utc).isoformat()}
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 2_000_000:
                    raise ValueError("Request exceeds byte bound")
                payload = json.loads(self.rfile.read(size))
                record["payload"] = payload
                if self.path not in {"/tokenize", "/v1/chat/completions"}:
                    raise ValueError("Unknown endpoint")
                if payload.get("model") != identity["model"]:
                    raise ValueError("Model identity differs")
                if payload.get("chat_template_kwargs", {}).get("enable_thinking") is not False:
                    raise ValueError("Non-thinking mode must be explicit")
                messages = payload["messages"]
                if not isinstance(messages, list) or not messages or any(
                    not isinstance(m, dict) or m.get("role") not in {"system", "user", "assistant"}
                    or not isinstance(m.get("content"), str) for m in messages):
                    raise ValueError("Invalid messages")
                rendered = tokenizer.apply_chat_template(messages, tokenize=False,
                    add_generation_prompt=True, enable_thinking=False)
                if not rendered.endswith("<think>\n\n</think>\n\n"):
                    raise ValueError("Non-thinking template unavailable")
                inputs = tokenizer(rendered, return_tensors="pt", add_special_tokens=False)
                count = inputs["input_ids"].shape[1]
                if self.path == "/tokenize":
                    self.send_json(200, {"count": count})
                    return
                validate_generation_protocol(payload, args.generation_protocol)
                cap = payload["max_tokens"]
                if (type(cap) is not int or not 0 < cap <= args.max_output
                    or count + cap > args.context or payload.get("temperature") != 0
                    or payload.get("top_p") != 1 or payload.get("seed") != 42
                    or payload.get("stream") is not False):
                    raise ValueError("Context or decoding settings differ")
                if counter[0] >= args.max_requests:
                    raise ValueError("Server request limit reached")
                counter[0] += 1
                inputs = inputs.to("cuda:0")
                torch.cuda.synchronize()
                generation_begin = time.clock_gettime(time.CLOCK_MONOTONIC)
                with torch.inference_mode():
                    output = model.generate(**inputs, max_new_tokens=cap, max_time=180,
                        do_sample=False, temperature=None, top_p=None, top_k=None,
                        use_cache=True, pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=eos, **decoding)
                torch.cuda.synchronize()
                ids = output[0, count:].tolist()
                text = tokenizer.decode(ids, skip_special_tokens=True)
                ended = bool(ids and ids[-1] in eos)
                finish = "stop" if ended else ("length" if len(ids) >= cap else "timeout")
                body = {"id": request_id, "model": identity["model"],
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                                 "finish_reason": finish}],
                    "usage": {"prompt_tokens": count, "completion_tokens": len(ids),
                              "total_tokens": count + len(ids)}}
                record.update(status="complete", response=body,
                    generation_seconds=time.clock_gettime(time.CLOCK_MONOTONIC)-generation_begin,
                    gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    ended_with_eos=ended)
                with (args.output / "generations.jsonl").open("a") as f:
                    f.write(canonical(record) + "\n")
                print(canonical({"completed": counter[0], "usage": body["usage"],
                                 "finish_reason": finish}), flush=True)
                del inputs, output
                self.send_json(200, body)
            except Exception as exc:
                record.update(status="error", error_class=type(exc).__name__, error=str(exc),
                    elapsed_seconds=time.clock_gettime(time.CLOCK_MONOTONIC)-begin)
                with (args.output / "errors.jsonl").open("a") as f:
                    f.write(canonical(record) + "\n")
                self.send_json(400, {"error": type(exc).__name__})

    server = HTTPServer(("127.0.0.1", args.port), Handler)
    print(canonical({"ready": identity}), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        atomic_json(args.output / "server_stopped.json", {"requests": counter[0], "pid": os.getpid(),
                    "stopped_at": datetime.now(timezone.utc).isoformat()})


if __name__ == "__main__":
    main()
