"""Offline Qwen thought-token constraint and historical failure verification.

No model weights are loaded; this never rewrites or salvages pilot responses.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rsi.io import atomic_json
from rsi.local_server import generation_settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("/home/linjiasu/work/models/Qwen3-14B"))
    parser.add_argument("--pilot", type=Path, default=ROOT / "runs/local_qwen3_pilot_v3")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/local_output_protocol_offline_20261124.json")
    args = parser.parse_args()
    import torch
    import transformers
    from transformers import AutoTokenizer
    from transformers.generation.logits_process import SuppressTokensLogitsProcessor

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    settings, identity = generation_settings(tokenizer, "suppress_think_tokens_v1")
    ids = identity["suppressed_token_ids"]
    vocab_size = len(tokenizer)
    scores = torch.zeros((1, vocab_size))
    scores[0, ids] = 100
    processor = SuppressTokensLogitsProcessor(settings["suppress_tokens"], device="cpu")
    constrained = processor(torch.tensor([[1]], dtype=torch.long), scores.clone())
    config = json.loads((args.model / "generation_config.json").read_text())
    eos_ids = config["eos_token_id"]
    assert all(torch.isneginf(constrained[0, value]).item() for value in ids)
    assert all(torch.isfinite(constrained[0, value]).item() for value in eos_ids)
    unaffected = [value for value in range(vocab_size) if value not in ids]
    assert torch.equal(constrained[0, unaffected], scores[0, unaffected])

    source = args.pilot / "server/generations.jsonl"
    generations = [json.loads(line) for line in source.open()]
    counter = Counter()
    malformed = []
    for row in generations:
        raw = row["response"]["choices"][0]["message"]["content"]
        has_boundary = "<think>" in raw or "</think>" in raw
        counter["with_boundary" if has_boundary else "without_boundary"] += 1
        if has_boundary:
            malformed.append({"request_id": row["request_id"],
                "raw_sha256": hashlib.sha256(raw.encode()).hexdigest(),
                "think_open_count": raw.count("<think>"),
                "think_close_count": raw.count("</think>"),
                "empty_final_suffix": "</think>" in raw and not raw.rsplit("</think>", 1)[1].strip(),
                "usage": row["response"]["usage"],
                "strict_parser_usable": False})
    result = {"kind": "qwen_output_protocol_offline_validation", **identity,
        "torch": torch.__version__, "transformers": transformers.__version__,
        "model_revision": "40c069824f4251a91eefaf281ebe4c544efd3e18",
        "no_model_generation": True, "no_final_test_read": True,
        "actual_logits_processor_checked": True, "only_boundary_logits_changed": True,
        "eos_ids_remain_available": eos_ids,
        "historical_response_count": len(generations), "historical_counts": dict(counter),
        "historical_malformed_responses": malformed,
        "source_sha256": {str(source.relative_to(ROOT)): hashlib.sha256(source.read_bytes()).hexdigest(),
            "src/rsi/local_server.py": hashlib.sha256((ROOT / "src/rsi/local_server.py").read_bytes()).hexdigest(),
            "src/rsi/local_client.py": hashlib.sha256((ROOT / "src/rsi/local_client.py").read_bytes()).hexdigest()},
        "historical_outputs_reinterpreted": False,
        "limitations": ["Token suppression changes decoding and requires a new experiment identity.",
            "Offline checks do not establish real-model output quality or zero future format errors.",
            "Strict parsing still rejects any residual boundary text; no prefix salvage or automatic retry."]}
    atomic_json(args.output, result)
    print(json.dumps({"output": str(args.output), "historical_response_count": len(generations),
                      "malformed_count": len(malformed), "offline_checks_passed": True}))


if __name__ == "__main__":
    main()
