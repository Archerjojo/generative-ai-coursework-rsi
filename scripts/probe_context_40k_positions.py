#!/usr/bin/env python3
"""One preregistered position/KV resource stress; no semantic acceptance claim."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src')]
from rsi.io import atomic_json, digest, read_json

GPU = 'GPU-088300e0-f5e6-f36b-d0ae-9594318f7d28'
OUTPUT = ROOT / 'reports/context_40k_position_resource_v3'
PLAN = ROOT / 'reports/context_40k_position_resource_registration.json'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    plan = read_json(PLAN)
    for relative, expected in plan['source_sha256'].items():
        if sha(ROOT / relative) != expected:
            raise ValueError('Registered source/evidence changed')
    if (plan['attempts'] != 1 or plan['max_actual_generations'] != 1
            or plan['cases'] != [{'name': 'synthetic_40k_position_kv_stress',
                                  'input_tokens': 40959, 'max_new_tokens': 1}]):
        raise ValueError('Unexpected preregistered scope')
    OUTPUT.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    state = {'kind': '40k-position-resource-v3', 'started_beijing': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        'script_sha256': sha(__file__), 'plan_sha256': sha(PLAN), 'gpu_uuid': GPU,
        'context_limit_tokens': 40960, 'max_output_tokens': 4096, 'dialogue_reserve_tokens': 4096,
        'mce_response_policy': 'concise-actions-v1',
        'mce_contract_sha256': sha(ROOT / 'scripts/mce_output_contract.py'),
        'parent_failed_probe': {'path': 'reports/context_40k_resource_probe_v1/results.json',
            'sha256': sha(ROOT / 'reports/context_40k_resource_probe_v1/results.json')},
        'failed_format_probe': {'path': 'reports/context_40k_mce_format_probe_v2/results.json',
            'sha256': sha(ROOT / 'reports/context_40k_mce_format_probe_v2/results.json')},
        'model_identity_manifest': {'path': 'reports/model_identity_40k.json',
            'sha256': sha(ROOT / 'reports/model_identity_40k.json')},
        'final_test_accessed': False, 'included_in_study_scores': False,
        'semantic_completion_claimed': False, 'inference_calls': 0, 'cases': [], 'all_pass': False}
    def save():
        atomic_json(OUTPUT / 'results.json', state)
    save()
    try:
        gpu_rows = subprocess.run(['nvidia-smi', '--query-gpu=uuid,memory.free', '--format=csv,noheader,nounits'],
            capture_output=True, text=True, check=True, timeout=15).stdout.splitlines()
        free = [int(row.split(',')[1]) for row in gpu_rows if row.split(',')[0].strip() == GPU]
        apps = subprocess.run(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader'],
            capture_output=True, text=True, check=True, timeout=15).stdout
        if len(free) != 1 or free[0] < 70 * 1024 or any(line.startswith(GPU) for line in apps.splitlines()):
            raise RuntimeError('GPU1 is not exclusively free')
        os.environ.update(CUDA_VISIBLE_DEVICES=GPU, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from rsi.local_server import generation_settings
        torch.set_num_threads(8)
        torch.manual_seed(42)
        model_path = '/home/linjiasu/work/models/Qwen3-14B'
        config = read_json(Path(model_path) / 'config.json')
        if config['max_position_embeddings'] != 40960 or config.get('rope_scaling') is not None:
            raise ValueError('Position/RoPE configuration changed')
        state.update(pid=os.getpid(), model_path=model_path, model_config_sha256=sha(Path(model_path) / 'config.json'),
            torch=torch.__version__, transformers=transformers.__version__, status='loading')
        save()
        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
        load_started = time.monotonic()
        model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True, trust_remote_code=False,
            dtype=torch.bfloat16, device_map={'': 'cuda:0'}, attn_implementation='sdpa').eval()
        state['load_seconds'] = time.monotonic() - load_started
        decoding, identity = generation_settings(tokenizer, 'suppress_think_tokens_v1')
        state.update(generation_protocol=identity, device_name=torch.cuda.get_device_name(0))
        n = 40900
        for _ in range(8):
            messages = [{'role': 'system', 'content': 'Synthetic position and KV memory stress only.'},
                {'role': 'user', 'content': ' x' * n}]
            ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, enable_thinking=False)
            if len(ids) == 40959:
                break
            n += 40959 - len(ids)
        if len(ids) != 40959:
            raise ValueError('Exact synthetic input length was not reached')
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        tensor = torch.tensor([ids], dtype=torch.long, device='cuda:0')
        state.update(status='generating', inference_calls=1)
        save()
        generated_started = time.monotonic()
        with torch.inference_mode():
            output = model.generate(input_ids=tensor, attention_mask=torch.ones_like(tensor), max_new_tokens=1,
                max_time=180, do_sample=False, temperature=None, top_p=None, top_k=None, use_cache=True,
                pad_token_id=tokenizer.pad_token_id, eos_token_id=model.generation_config.eos_token_id, **decoding)
        torch.cuda.synchronize()
        seconds = time.monotonic() - generated_started
        emitted = output[0, len(ids):].tolist()
        eos = model.generation_config.eos_token_id
        eos = eos if isinstance(eos, list) else [eos]
        row = {'name': 'synthetic_40k_position_kv_stress', 'synthetic': True,
            'input_tokens': len(ids), 'max_new_tokens': 1, 'generated_tokens': len(emitted),
            'input_ids_sha256': digest(ids), 'output_ids_sha256': digest(emitted),
            'seconds': seconds, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
            'peak_reserved_bytes': torch.cuda.max_memory_reserved(), 'resource_stress_only': True,
            'ended_with_eos': bool(emitted and emitted[-1] in eos), 'semantic_completion_claimed': False}
        row['passed'] = (len(emitted) == 1 and seconds < 195 and 0 < row['peak_reserved_bytes'] < 78 * 1024**3)
        state['cases'].append(row)
        state['token_usage'] = {'prompt_tokens': len(ids), 'completion_tokens': len(emitted), 'total_tokens': len(ids) + len(emitted)}
        state.update(status='complete' if row['passed'] else 'failed', all_pass=row['passed'],
            finished_beijing=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
            limitation='Resource acceptance only. Single-token boundary termination is not EOS/JSON quality. Prior v2 remains failed; its actual Base3 success is a separate local semantic observation. No guarantee of future 40K completion or full 4096-token decoding within 180 seconds.')
        print(json.dumps(row), flush=True)
        if not row['passed']:
            raise RuntimeError('Position/KV resource acceptance failed')
    except BaseException as exc:
        state.update(status='failed', error_class=type(exc).__name__, all_pass=False)
        raise
    finally:
        state['total_elapsed_seconds'] = time.monotonic() - started
        save()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
