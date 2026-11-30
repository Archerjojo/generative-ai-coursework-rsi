#!/usr/bin/env python3
"""Tokenize exact-core historical TRAIN traces; no inference or final answers."""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
from rsi.io import atomic_json, read_json
from rsi.local_runner import LocalExperiment
from rsi.runner import Experiment
from rsi.mce import MCELearner, MCEConfig, _BASE_PROMPT, _json
from rsi.client import BudgetExceeded
from mce_output_contract import mce_task_spec, POLICY


def main():
    from transformers import AutoTokenizer
    old = ROOT.with_name('rsi-context-project')
    parent = old / 'runs/local_qwen3_formal_v3'
    prior = old / 'runs/formal_appworld_mce/learning/iteration_001/prior_rollout/train.json'
    wanted = {(r['id'], r['context_digest']) for r in read_json(prior)['rollouts']}
    rows, sources = [], [prior]
    for p in sorted((old / 'runs/formal_appworld_mce/episodes/train').glob('*.json')):
        raw = read_json(p)
        if (raw['id'], raw['context_digest']) in wanted:
            rows.append({**raw, 'split': 'train'})
            sources.append(p)
    if len(rows) != 6:
        raise ValueError('Expected six matching historical training episodes')
    output = ROOT / 'reports/context_40k_capacity_preflight'
    output.mkdir(exist_ok=False)
    reg = read_json(parent / 'registry.json')
    bundle_path = old / 'runs/local_qwen3_pilot_v3/appworld_mce/learning/iteration_001/bundle.json'
    bundle = read_json(bundle_path)
    sources += [parent / 'registry.json', bundle_path]
    tokenizer = AutoTokenizer.from_pretrained('/home/linjiasu/work/models/Qwen3-14B', local_files_only=True, trust_remote_code=False)
    count = lambda messages: len(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, enable_thinking=False))
    exp = LocalExperiment.__new__(LocalExperiment)
    exp.dataset, exp.protocol, exp.workspace = 'appworld', reg['protocols']['appworld'], output
    exp.train_dicts = lambda: [{'id': r['id'], 'split': 'train'} for r in rows]
    exp.client = SimpleNamespace(config=SimpleNamespace(context_limit_tokens=40960, max_output_tokens=4096), _input_tokens=count)
    views = [exp._training_view(row) for row in rows]
    learner = MCELearner(MCEConfig(max_artifact_bytes=12000), None, None, output / 'unused')
    checks = []
    for name, files in [('actual_pilot_context', bundle['files']),
                        ('representative_near_12kb_not_worst_case', {'rules.md': ('Verify documented API parameters and check returned state.\n' * 230)[:11900]})]:
        initial = [{'role': 'system', 'content': _BASE_PROMPT}, {'role': 'user', 'content': _json({
            'task': mce_task_spec('appworld', POLICY), 'skill': bundle['skill'],
            'prior_best_files': files, 'training_rollouts': views, 'context_constraints': learner._constraints(files)})}]
        filename = sorted(files)[0]
        tails = {'first': [], 'after_list_and_read': [
            {'role': 'assistant', 'content': _json({'action': 'list'})},
            {'role': 'user', 'content': _json({'files': sorted(files), 'context_constraints': learner._constraints(files)})},
            {'role': 'assistant', 'content': _json({'action': 'read', 'path': filename})},
            {'role': 'user', 'content': _json({'content': files[filename], 'context_constraints': learner._constraints(files)})}],
            'after_small_write': [
            {'role': 'assistant', 'content': _json({'action': 'write', 'path': 'rules.md', 'content': 'Check API documentation before writes.\n' * 50})},
            {'role': 'user', 'content': _json({'written': 'rules.md', 'context_constraints': learner._constraints({'rules.md': 'Check API documentation before writes.\n' * 50})})}]}
        for point, tail in tails.items():
            measured = []
            def capture(model, messages):
                measured.append(count(messages))
                return '{"action":"finish"}'
            # Count even when the guard refuses; use the same actual adapter.
            def tokenizer_counter(messages):
                n = count(messages)
                measured.append(n)
                return n
            exp.client._input_tokens = tokenizer_counter
            with patch.object(Experiment, 'completion', side_effect=capture):
                try:
                    exp.completion(model=reg['provider']['model'], messages=initial + tail)
                    admitted = True
                except BudgetExceeded:
                    admitted = False
            n = measured[0]
            checks.append({'sample': name, 'point': point, 'train_count': len(rows), 'input_tokens': n,
                           'total_with_output_and_dialogue': n + 8192, 'admitted_40k': admitted})
    result = {'kind': '40k-train-capacity-preflight-v1', 'model_calls': 0, 'final_test_accessed': False,
              'mce_response_policy': POLICY, 'sample_matches_current_train_membership': sorted(r['id'] for r in rows) == sorted(reg['task_ids']['appworld']['train']),
              'checks': checks, 'all_sampled_paths_fit': all(r['admitted_40k'] for r in checks),
              'source_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
              'limitations': ['Historical training trajectories are capacity samples, not fresh Qwen performance.',
                              'Actual pilot skill and representative context do not bound unknown future history, skills, or tool steps.']}
    atomic_json(output / 'results.json', result)
    print(json.dumps({k: v for k, v in result.items() if k not in {'source_sha256'}}, ensure_ascii=False))


if __name__ == '__main__':
    main()
