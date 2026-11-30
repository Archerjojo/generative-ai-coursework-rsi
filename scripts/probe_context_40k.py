#!/usr/bin/env python3
"""Bounded GPU1 resource probe; synthetic/train inputs only, no study scores."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import patch
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
from rsi.io import atomic_json, digest, read_json

GPU = 'GPU-088300e0-f5e6-f36b-d0ae-9594318f7d28'
PARENT = ROOT.with_name('rsi-context-project') / 'runs/local_qwen3_formal_v3'


def reconstruct_train_request(parent):
    # The parser skips solver messages and answers without decoding them.
    from audit_local_execution import _server_row, load
    from rsi.mce import MCELearner, MCEConfig, _json
    learning = parent / 'finer_mce/learning'
    saved = read_json(learning / 'iteration_002/base_call_002.json')
    prior = read_json(learning / 'iteration_001/bundle.json')
    manifest = read_json(learning / 'manifest.json')
    found = []
    for raw in (parent / 'server/generations.jsonl').read_bytes().splitlines():
        row = _server_row(raw)
        if (row.get('learner_request_hash') == saved['request_hash']
                and row.get('response_sha256') == hashlib.sha256(saved['response'].encode()).hexdigest()):
            found.append((row, load(row['payload_raw'])))
    if len(found) != 1:
        raise ValueError('Actual train Base2 source is not unique')
    origin, payload = found[0]
    learner = MCELearner(MCEConfig(**manifest['config']), None, None, ROOT / 'unused')
    feedback = {'content': prior['files']['rules.md'], 'context_constraints': learner._constraints(prior['files'])}
    clean = [*origin['train_messages'], {'role': 'assistant', 'content': saved['response']},
             {'role': 'user', 'content': _json(feedback)}]
    return clean, [{**clean[0], 'content': payload['messages'][0]['content']}, *clean[1:]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mce-response-policy', choices=('concise-actions-v1',))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    state = {'kind': '40k-resource-probe-v1', 'started_beijing': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
             'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             'gpu_uuid': GPU, 'context_limit_tokens': 40960, 'max_output_tokens': 4096,
             'dialogue_reserve_tokens': 4096, 'final_test_accessed': False,
             'included_in_study_scores': False, 'cases': [], 'inference_calls': 0, 'all_pass': False}
    probe_started = time.monotonic()
    if args.mce_response_policy:
        from mce_output_contract import mce_task_spec
        prior_probe = ROOT / 'reports/context_40k_resource_probe_v1/results.json'
        previous = read_json(prior_probe)
        if previous['all_pass'] or previous['inference_calls'] != 1:
            raise ValueError('Unexpected prior pure-40K probe')
        state.update(mce_response_policy=args.mce_response_policy,
                     mce_contract_sha256=hashlib.sha256((ROOT / 'scripts/mce_output_contract.py').read_bytes()).hexdigest(),
                     parent_failed_probe={'path': str(prior_probe.relative_to(ROOT)),
                                          'sha256': hashlib.sha256(prior_probe.read_bytes()).hexdigest()},
                     model_identity_manifest={'path': 'reports/model_identity_40k.json',
                         'sha256': hashlib.sha256((ROOT / 'reports/model_identity_40k.json').read_bytes()).hexdigest()})
    def save():
        atomic_json(args.output / 'results.json', state)
    save()
    gpu_rows = subprocess.run(['nvidia-smi', '--query-gpu=uuid,memory.free', '--format=csv,noheader,nounits'],
                              capture_output=True, text=True, check=True, timeout=15).stdout.splitlines()
    free = [int(row.split(',')[1]) for row in gpu_rows if row.split(',')[0].strip() == GPU]
    apps = subprocess.run(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader'],
                           capture_output=True, text=True, check=True, timeout=15).stdout
    if len(free) != 1 or free[0] < 70 * 1024 or any(line.startswith(GPU) for line in apps.splitlines()):
        raise RuntimeError('GPU1 is not exclusively free; probe not started')
    os.environ.update(CUDA_VISIBLE_DEVICES=GPU, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from rsi.local_server import generation_settings
    model_path = '/home/linjiasu/work/models/Qwen3-14B'
    config = read_json(Path(model_path) / 'config.json')
    if config['max_position_embeddings'] != 40960 or config.get('rope_scaling') is not None:
        raise ValueError('Model config/RoPE differs from the approved parent')
    state.update(model_path=model_path, model_config_sha256=hashlib.sha256((Path(model_path) / 'config.json').read_bytes()).hexdigest(),
                 torch=torch.__version__, transformers=transformers.__version__, pid=os.getpid(), status='loading')
    save()
    torch.set_num_threads(8)
    torch.manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    count = lambda messages: len(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, enable_thinking=False))
    clean, exact = reconstruct_train_request(PARENT)
    if count(exact) != 24852:
        raise ValueError('Actual blocked request reconstruction differs')
    state['original_blocked_input_tokens'] = 24852
    if args.mce_response_policy:
        from rsi.mce import _json
        task_payload = json.loads(clean[1]['content'])
        if task_payload['task'] != mce_task_spec('finer'):
            raise ValueError('Original Base task text differs')
        task_payload['task'] = mce_task_spec('finer', args.mce_response_policy)
        clean = [clean[0], {'role': 'user', 'content': _json(task_payload)}, *clean[2:]]
        exact = [exact[0], *clean[1:]]
    input_count = count(exact)
    # Exercise the actual adapter, while forbidding all real inference callbacks.
    from rsi.local_runner import LocalExperiment
    from rsi.runner import Experiment
    from rsi.finer import load_examples
    from rsi.client import BudgetExceeded
    reg = read_json(PARENT / 'registry.json')
    checks = []
    for limit in (32768, 40960):
        exp = LocalExperiment.__new__(LocalExperiment)
        exp.dataset, exp.protocol, exp.workspace = 'finer', reg['protocols']['finer'], args.output
        exp.train = load_examples(ROOT / 'data/finer', 'train', 1)
        exp.client = SimpleNamespace(config=SimpleNamespace(max_output_tokens=4096, context_limit_tokens=limit), _input_tokens=count)
        with patch.object(Experiment, 'completion', return_value='OFFLINE_ADMITTED') as callback:
            try:
                result = exp.completion(model=reg['provider']['model'], messages=clean)
                accepted = result == 'OFFLINE_ADMITTED'
            except BudgetExceeded:
                accepted = False
        if accepted != (limit == 40960) or callback.call_count != int(accepted):
            raise ValueError('Actual adapter budget behavior differs')
        checks.append({'limit': limit, 'input_tokens': input_count, 'total_required': input_count + 8192,
                       'admitted_to_stub_only': accepted, 'actual_inference_calls': 0})
    state['actual_failure_offline_replay'] = checks
    started = time.monotonic()
    model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True, trust_remote_code=False,
        dtype=torch.bfloat16, device_map={'': 'cuda:0'}, attn_implementation='sdpa').eval()
    decoding, identity = generation_settings(tokenizer, 'suppress_think_tokens_v1')
    eos = model.generation_config.eos_token_id
    eos = eos if isinstance(eos, list) else [eos]
    state.update(load_seconds=time.monotonic() - started, status='probing', generation_protocol=identity,
                 device_name=torch.cuda.get_device_name(0))
    save()

    def synthetic(target, long_output=False):
        instruction = ('Continue enumerating consecutive positive integers separated by spaces for as long as possible. '
                       'Begin with 1 2 3. ' if long_output else 'Reply with exactly CONTEXT_OK. ')
        n = max(1, target - 50)
        for _ in range(8):
            messages = [{'role': 'system', 'content': 'Follow the final instruction after the synthetic filler.'},
                        {'role': 'user', 'content': (' x' * n) + '\n' + instruction}]
            ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, enable_thinking=False)
            if len(ids) == target:
                return ids
            n += target - len(ids)
        raise ValueError('Could not construct an exact synthetic input size')

    def generate(name, ids, cap, *, stress=False, forced=False):
        if len(ids) + cap > 40960:
            raise ValueError('Probe exceeds the model position configuration')
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        tensor = torch.tensor([ids], dtype=torch.long, device='cuda:0')
        state.update(status='generating', current_case=name)
        save()
        begin = time.monotonic()
        state['inference_calls'] += 1
        kwargs = dict(max_new_tokens=cap, max_time=180, do_sample=False, temperature=None, top_p=None, top_k=None,
                      use_cache=True, pad_token_id=tokenizer.pad_token_id, eos_token_id=eos, **decoding)
        if forced:
            kwargs['min_new_tokens'] = cap - 1
        with torch.inference_mode():
            output = model.generate(input_ids=tensor, attention_mask=torch.ones_like(tensor), **kwargs)
        torch.cuda.synchronize()
        seconds = time.monotonic() - begin
        emitted = output[0, len(ids):].tolist()
        text = tokenizer.decode(emitted, skip_special_tokens=True)
        row = {'name': name, 'synthetic': name != 'actual_blocked_base3', 'input_tokens': len(ids),
               'max_new_tokens': cap, 'generated_tokens': len(emitted), 'seconds': seconds,
               'input_ids_sha256': digest(ids), 'ended_with_eos': bool(emitted and emitted[-1] in eos),
               'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
               'peak_reserved_bytes': torch.cuda.max_memory_reserved(), 'output_sha256': hashlib.sha256(text.encode()).hexdigest(),
               'resource_stress_only': stress, 'forced_decode': forced,
               'forced_decode_reached_cap': bool(forced and len(emitted) == cap),
               'no_unexpected_think_tags': '<think>' not in text and '</think>' not in text}
        # Stress cases deliberately exercise a token/time boundary; their output
        # is not a completion-quality sample and cannot be used as a study result.
        row['passed'] = (seconds < 195 and row['no_unexpected_think_tags']
                         and row['peak_reserved_bytes'] < 78 * 1024**3
                         and (stress or row['ended_with_eos']))
        if name == 'actual_blocked_base3' and args.mce_response_policy:
            from rsi.mce import ContextArtifact
            prior_files = read_json(PARENT / 'finer_mce/learning/iteration_001/bundle.json')['files']
            try:
                action = json.loads(text)
                operation = action.get('action')
                if 'files' in action:
                    ContextArtifact(action['files'], 12000)
                elif operation == 'write':
                    ContextArtifact({**prior_files, action['path']: action['content']}, 12000)
                elif operation == 'delete':
                    if action['path'] not in prior_files:
                        raise ValueError('Unknown delete path')
                elif operation == 'read':
                    if action['path'] not in prior_files:
                        raise ValueError('Unknown read path')
                elif operation not in {'list', 'finish'}:
                    raise ValueError('Unknown Base action')
                row['valid_base_action'] = True
            except (ValueError, TypeError, KeyError):
                row['valid_base_action'] = False
                row['passed'] = False
        atomic_json(args.output / (name + '_output.json'), {'output': text, 'metadata': row})
        state['cases'].append(row)
        state.update(status='probing', current_case=None)
        save()
        del output, tensor
        print(json.dumps(row), flush=True)
        if not row['passed']:
            raise RuntimeError('40K resource/decoding acceptance failed: ' + name)

    try:
        generate('actual_blocked_base3', tokenizer.apply_chat_template(exact, tokenize=True, add_generation_prompt=True, enable_thinking=False), 4096)
        generate('synthetic_32k_learning_boundary', synthetic(32768), 4096)
        generate('synthetic_36k_hard_input', synthetic(36864), 4096)
        generate('synthetic_40k_position_stress', synthetic(40959), 1, stress=True)
        generate('synthetic_32k_long_decode_stress', synthetic(32768, True), 4096, stress=True, forced=True)
        state.update(status='complete', all_pass=all(row['passed'] for row in state['cases']),
                     finished_beijing=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                     limitation='Synthetic stress does not guarantee all future AppWorld/history prompts fit; forced decode may hit the unchanged 180s limit.')
    except BaseException as exc:
        state.update(status='failed', error_class=type(exc).__name__, all_pass=False)
        raise
    finally:
        state['total_elapsed_seconds'] = time.monotonic() - probe_started
        save()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
