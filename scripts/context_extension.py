#!/usr/bin/env python3
"""Register an audited 40K/MCE-output revision with two inherited selections.

This module never performs inference or executes a generated retriever. Parent
authority is checked in the original checkout, in a separate read-only process.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from rsi.io import atomic_json, digest, read_json
from rsi.local_client import LocalUsageLedger

POLICY = 'admission-40k-v1'
MCE_RESPONSE_POLICY = 'concise-actions-v1'
FAILED_PROBE_PATH = 'reports/context_40k_resource_probe_v1/results.json'
FAILED_PROBE_SHA256 = 'a5c64c51797ecefa01af5e1ef42a95760ef51d702c36723fc0776a053765b694'
MODEL_IDENTITY_PATH = 'reports/model_identity_40k.json'
MODEL_IDENTITY_SHA256 = '2a3af62255ef653eb51ca8a2d398847dc3199c1df1309317349c01515f101c32'
FAILED_FORMAT_PROBE_PATH = 'reports/context_40k_mce_format_probe_v2/results.json'
FAILED_FORMAT_PROBE_SHA256 = 'a78d2439addbc81d643e9ed82d339c8b63628d1139f33e4dac353d3567c99fb4'
LIVE_PROBE_PATH = 'reports/context_40k_position_resource_v3/results.json'
PROBE_PLAN_PATH = 'reports/context_40k_position_resource_registration.json'
PROBE_PLAN_SHA256 = 'b44f0319fd58b5bba0ddf34f54c28349b8b7331a7e6a2e05fe5e4b7b435b8cdc'
SCIENTIFIC_CHANGE = ('Window admission 32768 to 40960 plus concise-actions-v1 MCE-only task guidance, applied to evolving/fixed MCE alike. '
                     'Baseline/ACE prompts and selections are unchanged. No YaRN, source/history truncation, output/reserve reduction, '
                     'score-based reselection or MCE checkpoint reuse. Combined engineering acceptance prospectively separates the unique '
                     'v2 actual Base3 EOS/valid-action observation from v3 position/KV resource-only stress. Both original probes remain failed. '
                     'The failed v2 synthetic 32K output is only a recorded resource observation; future ordinary EOS or full 4096-token '
                     'decoding within the unchanged 180-second generation limit is not guaranteed.')
FIXED_PARENT = Path('/home/linjiasu/Generative Artificial Intelligence/rsi-context-project/runs/local_qwen3_formal_v3')
PARENT_REGISTRY_DIGEST = '1878be84b09d66447bf4531c8ae0a59d38bc9cf38f395df4cade15e450d6757e'
PARENT_AUDITOR_SHA256 = '01bc4294e5b5902deaf3336b35715a167a0fc7d649425af61f47ddf69c3d921e'
PARENT_RUNTIME_SHA256 = {
    'usage.sqlite3': '0f3aafe968bff7c24f79d9d345632c442973555f8de90db88cf5b29aa182365f',
    'server/generations.jsonl': '2875b30d96231ded7ca995efbd93eb0916f9065e5c22907e8271072247fdd499',
    'server/server_identity.json': '58896fdd905b10546b36b1fe2d93b096e8c7183148d5ae21cde150142c5a6d26',
    'shutdown.json': '6f76ff42f2338d38e446f25bb40bfcc9142247985f58fc0918edfe90fd944161',
    'finer_baseline/result.json': '4d801ad685e11c1a46a952f8bc2a8601cec04ffb722ff802ad232259bd8b1dff',
    'finer_ace/result.json': 'f635eae3a899e63511c74041c02d39fb7acbe90f3679808cb18a53682e687818',
    'finer_baseline/experiment.json': '081a40824461245b339f1518160409ec5fbf8699247fdbd3a3119753d3364243',
    'finer_ace/experiment.json': '772b895f6d4c07a804382e8f9e86caf22bff890f483984f43c1f1588c6b4fbe9',
    'finer_mce/learning/iteration_001/bundle.json': 'bf2c664a87b6e015cbd74439e5087722729a86b1d11314296d63188d5d70a406',
}
INHERITED_ARMS = ('finer_baseline', 'finer_ace')
MODEL_FILE_SHA256 = {
    'config.json': 'e73c3664ca09b10a673fef0c22e8a6b456201d49bd4713c9691f775720e8857a',
    'generation_config.json': '2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2',
    'tokenizer_config.json': 'd5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101',
    'tokenizer.json': 'aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4',
    'model.safetensors.index.json': '62d7ad35757bae5e7baa452cb1483178b7daa50e869e923226b8da10871f7ebc',
}
REVIEW_CHECKS = ('no_core_change', 'inheritance_audited', 'offline_checks_passed',
                 'resource_checks_passed', 'non_score_selected_revision')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _unsymlinked(path):
    path = Path(path).absolute()
    if any(part.is_symlink() for part in (path, *path.parents)):
        raise ValueError('Study/source/authority paths must not traverse symlinks')
    return path


def _pinned_parent(parent):
    for relative, expected in PARENT_RUNTIME_SHA256.items():
        if sha(_unsymlinked(Path(parent) / relative)) != expected:
            raise ValueError('The externally pinned stopped parent runtime changed')


def _core():
    sys.path.insert(0, str(ROOT / 'scripts'))
    import local_study
    return local_study


def extension_sources():
    """Bind reporting/probe/registration code as well as the 30 core sources."""
    paths = sorted((ROOT / 'scripts').glob('*.py'))
    for name in ('test_context_extension.py', 'test_context_extension_reporting.py',
                 'test_supervise_local_study.py', 'test_critical_feedback_view.py'):
        test = ROOT / 'tests' / name
        if test.exists():
            paths.append(test)
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}


def _tree(directory):
    result = {}
    for path in sorted(Path(directory).rglob('*')):
        if path.is_symlink():
            raise ValueError('Inherited/source evidence must not contain symlinks')
        if path.is_file():
            result[str(path.relative_to(directory))] = {'sha256': sha(path), 'bytes': path.stat().st_size}
    return result


def _no_final_access(parent):
    forbidden = {'all_frozen.json', 'STUDY_COMPLETED.json', 'frozen.json'}
    for path in Path(parent).rglob('*'):
        if path.is_file() and (path.name in forbidden or path.name.startswith(('started_test', 'evaluation_test'))
                               or 'test' in path.relative_to(parent).parts):
            raise ValueError('Context extension cannot inherit after freeze/final-test access')


def _parent_validation(parent):
    """Production trust seam; tests may replace only this external authority call."""
    parent = _unsymlinked(parent).resolve()
    if parent != FIXED_PARENT.resolve():
        raise ValueError('Only the explicitly authorized parent study can be inherited')
    reg = read_json(parent / 'registry.json')
    if digest(reg) != PARENT_REGISTRY_DIGEST:
        raise ValueError('Authorized parent registry changed')
    parent_root = parent.parents[1]
    for relative, expected in reg['implementation_hashes'].items():
        if (sha(parent_root / relative) != expected
                or sha(parent / 'source_snapshot' / relative) != expected):
            raise ValueError('Parent current/source-snapshot implementation changed')
    if sha(parent_root / 'scripts/audit_local_execution.py') != PARENT_AUDITOR_SHA256:
        raise ValueError('Original parent execution auditor changed')
    _no_final_access(parent)
    program = '''import json,sys
from pathlib import Path
root=Path(sys.argv[1]); parent=Path(sys.argv[2])
sys.path.insert(0,str(root/'scripts'))
import local_study as core
import audit_local_execution as execution
reg=core.load_registry(parent)
official=core.verify(parent)
for method in ('baseline','ace'): core.validate_selection(parent,reg,'finer',method)
audit=execution.audit(parent,root=root)
seconds={arm:core.read_json(parent/arm/'result.json')['learning_seconds'] for arm in ('finer_baseline','finer_ace','finer_mce')}
print(json.dumps({'registry':reg,'official_verify':official,'audit':audit,'learning_seconds':seconds,'shutdown_elapsed':core.read_json(parent/'shutdown.json')['elapsed_seconds']}))
'''
    executable = parent_root / '.venv-appworld/bin/python'
    process = subprocess.run([str(executable), '-B', '-c', program, str(parent_root), str(parent)],
        cwd=parent_root, env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'},
        text=True, capture_output=True, timeout=120, check=False)
    if process.returncode:
        raise ValueError('Original-checkout parent verification failed')
    return json.loads(process.stdout)


def _check_parent_report(info):
    reg, audit = info['registry'], info['audit']
    if (digest(reg) != PARENT_REGISTRY_DIGEST or info['official_verify'].get('valid') is not True
            or info['official_verify'].get('completed') is not False or audit.get('failures')
            or audit.get('checks') != {'registry_digest': True, 'server_identity': True, 'ledger_limits': True}
            or audit['ledger']['requests'] != 408 or audit['ledger']['statuses'] != {'complete': 408}
            or audit['server']['complete_records'] != 408
            or audit.get('pending') != [{'code': 'unmaterialized_learner_attempts',
                'path': 'finer_mce/learning/calls.json', 'attempts': 1}]):
        raise ValueError('Parent is not the audited 408-generation stopped study')
    arms = {row['dataset'] + '_' + row['method']: row for row in audit['arms']}
    expected = {'finer_baseline': (20, 0, 20), 'finer_ace': (305, 20, 285)}
    for name, counts in expected.items():
        row = arms[name]
        if (row['selection_status'] != 'complete'
                or (row['events'], row['cache_hits'], row['uncached_events']) != counts):
            raise ValueError('Inherited selection event/generation accounting changed')
    if (arms['finer_ace']['stable_training_records'] != {'complete': 78, 'rejected_capacity': 2}
            or arms['finer_ace']['generator_calls'] != 80
            or audit['saved_roles'].get('ACE Curator') != 85
            or audit['saved_roles'].get('ACE Reflector') != 80):
        raise ValueError('The complete 80-transaction ACE source chain is required')


def _authority_files(parent, reg):
    """Recompute original authorities, never accept a self-consistent child list."""
    parent, root = Path(parent), Path(parent).parents[1]
    files, seen = {}, set()

    def add(path, expected=None):
        path = _unsymlinked(path)
        path = path.resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError('Parent authority path escaped its original project')
        value = sha(path)
        if expected is not None and value != expected:
            raise ValueError('Recursive parent approval evidence changed')
        files[str(path)] = value

    def registry(directory):
        directory = Path(directory).resolve()
        if directory in seen:
            return
        seen.add(directory)
        value = read_json(directory / 'registry.json')
        add(directory / 'registry.json')
        add(directory / 'registry_digest.json')
        if read_json(directory / 'registry_digest.json') != {'digest': digest(value)}:
            raise ValueError('Recursive parent registry digest changed')
        for rel, expected in value['implementation_hashes'].items():
            add(directory / 'source_snapshot' / rel, expected)
        for key in ('pilot_approval', 'engineering_amendment'):
            if value.get(key):
                review(value[key])
        if value.get('pilot_study'):
            registry(root / value['pilot_study'])

    def review(binding):
        path = root / binding['path']
        add(path, binding['sha256'])
        value = read_json(path)
        for rel, expected in value.get('evidence_sha256', {}).items():
            add(root / rel, expected)
        for key in ('semantic_report', 'automatic_snapshot'):
            if value.get(key):
                add(root / value[key], value[key + '_sha256'])
        if value.get('previous_amendment'):
            review(value['previous_amendment'])
        for key in ('parent_study', 'pilot_study'):
            if value.get(key):
                registry(root / value[key])

    registry(parent)
    for rel, expected in reg['implementation_hashes'].items():
        add(root / rel, expected)
    add(root / 'scripts/audit_local_execution.py', PARENT_AUDITOR_SHA256)
    for rel in ('provider.json', 'usage.sqlite3', 'server/server_identity.json',
                'server/generations.jsonl', 'server/errors.jsonl', 'launch.json',
                'shutdown.json', 'supervisor_status.json'):
        if (parent / rel).exists():
            add(parent / rel)
    for arm in INHERITED_ARMS:
        for rel, meta in _tree(parent / arm).items():
            add(parent / arm / rel, meta['sha256'])
    for relative, expected in PARENT_RUNTIME_SHA256.items():
        add(parent / relative, expected)
    return dict(sorted(files.items()))


def _model_files(provider):
    directory = Path(provider['model_path'])
    actual = {name: sha(directory / name) for name in MODEL_FILE_SHA256}
    if actual != MODEL_FILE_SHA256:
        raise ValueError('Pinned model/config/tokenizer metadata changed')
    config = read_json(directory / 'config.json')
    if config.get('max_position_embeddings') != 40960 or config.get('rope_scaling') is not None:
        raise ValueError('40K revision requires unchanged default positions and no YaRN')
    return actual


def _failed_probe():
    path = ROOT / FAILED_PROBE_PATH
    if sha(path) != FAILED_PROBE_SHA256:
        raise ValueError('The original failed 40K probe evidence changed')
    value = read_json(path)
    cases = value.get('cases', [])
    if (value.get('all_pass') is not False or value.get('inference_calls') != 1
            or len(cases) != 1 or cases[0].get('name') != 'actual_blocked_base3'
            or cases[0].get('input_tokens') != 24852 or cases[0].get('generated_tokens') != 4096
            or cases[0].get('ended_with_eos') is not False):
        raise ValueError('The original failed/capped request cannot be erased or reclassified')
    return {'path': FAILED_PROBE_PATH, 'sha256': FAILED_PROBE_SHA256}, value


def _failed_format_probe():
    path = ROOT / FAILED_FORMAT_PROBE_PATH
    if sha(path) != FAILED_FORMAT_PROBE_SHA256:
        raise ValueError('The original failed five-case format probe changed')
    value = read_json(path)
    cases = value.get('cases', [])
    if (value.get('all_pass') is not False or value.get('status') != 'failed'
            or value.get('inference_calls') != 2 or len(cases) != 2
            or value.get('mce_response_policy') != MCE_RESPONSE_POLICY
            or value.get('mce_contract_sha256') != sha(ROOT / 'scripts/mce_output_contract.py')
            or cases[0].get('name') != 'actual_blocked_base3'
            or cases[0].get('input_tokens') != 24997 or cases[0].get('generated_tokens') != 1034
            or cases[0].get('max_new_tokens') != 4096
            or cases[0].get('ended_with_eos') is not True or cases[0].get('valid_base_action') is not True
            or cases[0].get('passed') is not True or cases[0].get('resource_stress_only') is not False
            or cases[0].get('no_unexpected_think_tags') is not True
            or cases[1].get('name') != 'synthetic_32k_learning_boundary'
            or cases[1].get('input_tokens') != 32768 or cases[1].get('generated_tokens') != 4030
            or cases[1].get('max_new_tokens') != 4096
            or cases[1].get('ended_with_eos') is not False or cases[1].get('passed') is not False
            or cases[1].get('resource_stress_only') is not False
            or cases[1].get('no_unexpected_think_tags') is not True
            or value.get('final_test_accessed') is not False
            or value.get('included_in_study_scores') is not False):
        raise ValueError('Failed v2 history and its two distinct observations must remain unchanged')
    if value.get('actual_failure_offline_replay') != [
        {'limit': limit, 'input_tokens': 24997, 'total_required': 33189,
         'admitted_to_stub_only': limit == 40960, 'actual_inference_calls': 0}
        for limit in (32768, 40960)]:
        raise ValueError('Original amended Base3 input-boundary reconstruction changed')
    actual_path = path.parent / 'actual_blocked_base3_output.json'
    actual = read_json(actual_path)
    if (actual.get('metadata') != cases[0] or not isinstance(actual.get('output'), str)
            or hashlib.sha256(actual['output'].encode()).hexdigest() != cases[0].get('output_sha256')):
        raise ValueError('Actual Base3 output does not match the original EOS observation')
    action = json.loads(actual['output'])
    if not isinstance(action, dict):
        raise ValueError('Actual Base3 must produce a complete existing JSON action')
    # Validate syntax, paths and both byte budgets without running retrieval code.
    from rsi.mce import ContextArtifact
    prior = read_json(FIXED_PARENT / 'finer_mce/learning/iteration_001/bundle.json')['files']
    files = dict(prior)
    if 'files' in action:
        files = action['files']
    elif action.get('action') == 'write':
        files[action['path']] = action['content']
    elif action.get('action') == 'delete':
        del files[action['path']]
    elif action.get('action') == 'read':
        if action['path'] not in files:
            raise ValueError('Actual Base3 read an unknown path')
    elif action.get('action') not in {'list', 'finish'}:
        raise ValueError('Actual Base3 action is outside the existing schema')
    artifact = ContextArtifact(files, 12000)
    rendered = '\n\n'.join(f'# {name}\n{text}' for name, text in sorted(artifact.files.items())
                            if name != 'retrieve_context.py')
    if len(rendered.encode()) > 12000:
        raise ValueError('Actual Base action exceeds the unchanged rendered artifact budget')
    return {'path': FAILED_FORMAT_PROBE_PATH, 'sha256': FAILED_FORMAT_PROBE_SHA256}, value


def _model_identity(provider):
    path = ROOT / MODEL_IDENTITY_PATH
    if sha(path) != MODEL_IDENTITY_SHA256:
        raise ValueError('Full model identity evidence changed')
    identity = read_json(path)
    if (identity.get('kind') != 'qwen3-local-model-identity-v1'
            or identity.get('model_path') != provider['model_path']
            or identity.get('model_revision') != provider['model_revision']
            or identity.get('no_files_modified') is not True):
        raise ValueError('Full model identity does not bind the parent model')
    files = identity['files']
    names = set(MODEL_FILE_SHA256) | {'vocab.json', 'merges.txt'} | {
        f'model-{i:05d}-of-00008.safetensors' for i in range(1, 9)}
    if set(files) != names:
        raise ValueError('Full model evidence must bind every weight/tokenizer file')
    directory = Path(provider['model_path'])
    for name, meta in files.items():
        target = directory / name
        stat = target.stat()
        if target.is_symlink() or stat.st_size != meta['bytes'] or stat.st_mtime_ns != meta['mtime_ns']:
            raise ValueError('Model file metadata changed after its full SHA audit')
        if not name.endswith('.safetensors') and sha(target) != meta['sha256']:
            raise ValueError('Model/tokenizer metadata bytes changed')
    return {'path': MODEL_IDENTITY_PATH, 'sha256': MODEL_IDENTITY_SHA256}


def _probe_plan(live_probe, live):
    if Path(live_probe).resolve() != (ROOT / LIVE_PROBE_PATH).resolve():
        raise ValueError('Only the unique preregistered position-resource attempt can authorize this revision')
    path = ROOT / PROBE_PLAN_PATH
    if sha(path) != PROBE_PLAN_SHA256:
        raise ValueError('The preregistered combined engineering plan changed')
    plan = read_json(path)
    if (plan.get('kind') != '40k-combined-admission-registration-v1'
            or plan.get('policy') != MCE_RESPONSE_POLICY or plan.get('attempts') != 1
            or plan.get('max_actual_generations') != 1
            or plan.get('cases') != [{'name': 'synthetic_40k_position_kv_stress',
                                    'input_tokens': 40959, 'max_new_tokens': 1}]
            or plan.get('no_final_test_access') is not True
            or plan.get('prior_failed_probes_preserved') is not True):
        raise ValueError('The unique resource-only attempt must preserve both earlier failures')
    for relative, expected in plan['source_sha256'].items():
        target = (ROOT / relative).resolve()
        if not target.is_relative_to(ROOT.resolve()) or sha(target) != expected:
            raise ValueError('Registered source or original failed evidence changed')
    if (live.get('kind') != '40k-position-resource-v3'
            or live.get('plan_sha256') != PROBE_PLAN_SHA256
            or live.get('inference_calls') != 1 or live.get('status') != 'complete'
            or live.get('all_pass') is not True
            or live.get('final_test_accessed') is not False
            or live.get('included_in_study_scores') is not False
            or live.get('semantic_completion_claimed') is not False
            or live.get('dialogue_reserve_tokens') != 4096):
        raise ValueError('Resource-only evidence must not claim semantic completion')
    cases = live.get('cases', [])
    if len(cases) != 1:
        raise ValueError('Exactly one position/KV resource case is authorized')
    case = cases[0]
    if (case.get('name') != 'synthetic_40k_position_kv_stress'
            or case.get('passed') is not True or case.get('synthetic') is not True
            or case.get('input_tokens') != 40959 or case.get('max_new_tokens') != 1
            or case.get('generated_tokens') != 1 or case.get('resource_stress_only') is not True
            or case.get('semantic_completion_claimed') is not False
            or type(case.get('ended_with_eos')) is not bool
            or not 0 < case.get('seconds', 0) < 195
            or not 0 < case.get('peak_reserved_bytes', 0) < 78 * 1024**3):
        raise ValueError('Position/KV resource evidence violates its registered boundary')
    usage = {'prompt_tokens': 40959, 'completion_tokens': 1, 'total_tokens': 40960}
    if live.get('token_usage') != usage:
        raise ValueError('Position-resource tokens must include its one actual generation')
    return {'path': PROBE_PLAN_PATH, 'sha256': PROBE_PLAN_SHA256}


def _approval(approval, live_probe, offline_report, parent_reg):
    approval, live_probe, offline_report = map(Path, (approval, live_probe, offline_report))
    review, live, offline = map(read_json, (approval, live_probe, offline_report))
    sources = extension_sources()
    failed_binding, _ = _failed_probe()
    format_binding, _ = _failed_format_probe()
    model_identity = _model_identity(parent_reg['provider'])
    plan = _probe_plan(live_probe, live)
    if (review.get('kind') != 'context-extension-review-v1' or review.get('decision') != 'pass'
            or review.get('parent_registry_digest') != digest(parent_reg)
            or review.get('implementation_hashes') != _core().hashes()
            or review.get('extension_source_hashes') != sources
            or review.get('live_report_sha256') != sha(live_probe)
            or review.get('offline_report_sha256') != sha(offline_report)
            or review.get('final_test_accessed') is not False
            or any(review.get('checks', {}).get(key) is not True for key in REVIEW_CHECKS)
            or live.get('all_pass') is not True or offline.get('all_pass') is not True
            or offline.get('implementation_hashes') != _core().hashes()
            or offline.get('extension_source_hashes') != sources
            or type(offline.get('test_count')) is not int or offline['test_count'] <= 0
            or offline.get('final_test_accessed') is not False
            or live.get('context_limit_tokens') != 40960 or live.get('max_output_tokens') != 4096
            or live.get('mce_response_policy') != MCE_RESPONSE_POLICY
            or live.get('mce_contract_sha256') != sha(ROOT / 'scripts/mce_output_contract.py')
            or live.get('parent_failed_probe') != failed_binding
            or live.get('failed_format_probe') != format_binding
            or live.get('model_identity_manifest') != model_identity
            or live.get('model_files_sha256', _model_files(parent_reg['provider'])) != _model_files(parent_reg['provider'])
            or live.get('model_config_sha256', MODEL_FILE_SHA256['config.json']) != MODEL_FILE_SHA256['config.json']
            or live.get('script_sha256', live.get('source_sha256')) != sha(ROOT / 'scripts/probe_context_40k_positions.py')
            or type(live.get('inference_calls')) is not int or live['inference_calls'] <= 0
            or type(live.get('total_elapsed_seconds')) not in (int, float)
            or not math.isfinite(live['total_elapsed_seconds']) or live['total_elapsed_seconds'] <= 0):
        raise ValueError('Passed independent offline/resource/revision review is required')
    if any(not p.resolve().is_relative_to(ROOT.resolve()) for p in (approval, live_probe, offline_report)):
        raise ValueError('New approval evidence must remain inside the candidate project')
    return {'approval': {'path': str(approval.resolve().relative_to(ROOT)), 'sha256': sha(approval)},
            'live_probe': {'path': str(live_probe.resolve().relative_to(ROOT)), 'sha256': sha(live_probe)},
            'offline_report': {'path': str(offline_report.resolve().relative_to(ROOT)), 'sha256': sha(offline_report)},
            'parent_failed_probe': failed_binding, 'failed_format_probe': format_binding,
            'model_identity': model_identity,
            'probe_plan': plan}, live


def _expected_registry(parent_reg, study, accounting):
    """A complete allowlist, including formerly descriptive gate settings."""
    reg = deepcopy(parent_reg)
    reg.pop('engineering_amendment', None)
    reg['protocols'] = {name: {**value, 'context_extension_policy': POLICY,
                             'mce_response_policy': MCE_RESPONSE_POLICY}
                        for name, value in parent_reg['protocols'].items()}
    reg['provider'] = {**parent_reg['provider'], 'context_limit_tokens': 40960,
        'max_requests': accounting['new_max_requests'], 'ledger_file': str(study / 'usage.sqlite3'),
        'cache_namespace': 'qwen3-admission-40k-v1:' + digest({'study': str(study), 'parent': digest(parent_reg)})}
    reg['server_limits'] = {**parent_reg['server_limits'], 'max_requests': accounting['new_max_requests'],
                            'wall_seconds': accounting['new_server_wall_seconds']}
    reg['implementation_hashes'] = _core().hashes()
    reg['cache_policy'] = 'Fresh child ledger/cache only; inherited selections retain explicit original 32K generation provenance.'
    reg['request_budget_scope'] = {**reg['request_budget_scope'], 'cumulative_revision': accounting}
    return reg


def _accounting(info, live):
    parent_requests = info['audit']['ledger']['requests']
    _, prior = _failed_probe()
    _, failed_format = _failed_format_probe()
    probe_calls = prior['inference_calls'] + failed_format['inference_calls'] + live['inference_calls']
    prior_seconds = (prior['total_elapsed_seconds'] if 'total_elapsed_seconds' in prior else
                     prior['load_seconds'] + sum(case['seconds'] for case in prior['cases']))
    current_usage = live.get('token_usage', {
        'prompt_tokens': sum(case['input_tokens'] for case in live.get('cases', [])),
        'completion_tokens': sum(case['generated_tokens'] for case in live.get('cases', [])),
        'total_tokens': sum(case['input_tokens'] + case['generated_tokens'] for case in live.get('cases', []))})
    prior_usage = {'prompt_tokens': 24852, 'completion_tokens': 4096, 'total_tokens': 28948}
    format_usage = {'prompt_tokens': sum(case['input_tokens'] for case in failed_format['cases']),
        'completion_tokens': sum(case['generated_tokens'] for case in failed_format['cases']),
        'total_tokens': sum(case['input_tokens'] + case['generated_tokens'] for case in failed_format['cases'])}
    format_seconds = failed_format['total_elapsed_seconds']
    total_usage = {key: current_usage.get(key, 0) + value + format_usage[key]
                   for key, value in prior_usage.items()}
    elapsed = info['shutdown_elapsed']
    if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed <= 0:
        raise ValueError('A verified positive parent active-service duration is required')
    remaining = 172800 - math.ceil(elapsed + prior_seconds + format_seconds + live['total_elapsed_seconds'])
    requests = 12000 - parent_requests - probe_calls
    if min(remaining, requests) <= 0:
        raise ValueError('The cumulative request/active-service-time budget is exhausted')
    return {'total_request_limit': 12000, 'parent_actual_generations': parent_requests,
        'inherited_actual_generations': 305, 'discarded_parent_mce_generations': 103,
        'probe_actual_generations': probe_calls, 'new_max_requests': requests,
        'prior_failed_probe_actual_generations': prior['inference_calls'],
        'failed_format_probe_actual_generations': failed_format['inference_calls'],
        'current_probe_actual_generations': live['inference_calls'],
        'parent_token_usage': info['audit']['ledger']['completed_usage'],
        'probe_token_usage': total_usage, 'current_probe_token_usage': current_usage,
        'prior_failed_probe_token_usage': prior_usage,
        'failed_format_probe_token_usage': format_usage,
        'parent_learning_seconds': info['learning_seconds'],
        'total_active_service_seconds_limit': 172800,
        'parent_active_service_seconds': elapsed,
        'probe_active_service_seconds': live['total_elapsed_seconds'],
        'prior_failed_probe_active_service_seconds': prior_seconds,
        'failed_format_probe_active_service_seconds': format_seconds,
        'new_server_wall_seconds': remaining,
        'time_scope': 'Cumulative parent supervisor time plus all three engineering probes (original v1 load/generation; v2 and current position probe full elapsed). Stopped/offline/review waiting is excluded. Both original failed probes remain charged.',
        'inheritance_scope': '305 original generations reused once; not a new independent replicate. All 103 discarded parent MCE generations remain charged.'}


def _inheritance(parent, arm, parent_reg):
    original = _tree(parent / arm)
    if not original or 'experiment.json' not in original or 'result.json' not in original:
        raise ValueError('Complete inherited selection files are missing')
    inherited = dict(original)
    inherited['inherited_parent_identity.json'] = inherited.pop('experiment.json')
    return {'schema': 'inherited-selection-v1', 'arm': arm,
        'parent_study': str(parent), 'parent_registry_digest': digest(parent_reg),
        'parent_identity_sha256': original['experiment.json']['sha256'],
        'parent_files_sha256': original, 'inherited_files_sha256': inherited,
        'actual_generations': 20 if arm == 'finer_baseline' else 285,
        'child_identity_rule': 'expected_identity(child_registry)',
        'completion_event_policy': 'Original bytes are an immutable prefix; only registered final-test events may be appended after the all-arm freeze.'}


def prepare_context_extension(study, *, parent_study=FIXED_PARENT, approval, live_probe, offline_report):
    study, parent = _unsymlinked(study).resolve(), _unsymlinked(parent_study).resolve()
    if study.exists() or not study.is_relative_to((ROOT / 'runs').resolve()) or study.is_relative_to(parent):
        raise ValueError('Use a new independent candidate runs directory')
    info = _parent_validation(parent)
    _check_parent_report(info)
    _pinned_parent(parent)
    parent_reg = info['registry']
    _no_final_access(parent)
    core = _core()
    if core._core_hashes(core.hashes()) != core._core_hashes(parent_reg['implementation_hashes']):
        raise ValueError('All 26 parent core/vendor sources must remain byte-identical')
    evidence, live = _approval(approval, live_probe, offline_report, parent_reg)
    if core.data_sources() != parent_reg['data_sources']:
        raise ValueError('Candidate data sources differ from the parent')
    for dataset, protocol in parent_reg['protocols'].items():
        if core.task_ids(protocol) != parent_reg['task_ids'][dataset]:
            raise ValueError('Candidate task memberships differ from the parent')
    accounting = _accounting(info, live)
    reg = _expected_registry(parent_reg, study, accounting)
    inheritance = {arm: _inheritance(parent, arm, parent_reg) for arm in INHERITED_ARMS}
    manifest = {'schema': POLICY, 'parent_study': str(parent), 'parent_registry_digest': digest(parent_reg),
        'parent_evidence_sha256': _authority_files(parent, parent_reg),
        'model_files_sha256': _model_files(parent_reg['provider']),
        'implementation_hashes': reg['implementation_hashes'], 'extension_source_hashes': extension_sources(),
        'evidence': evidence, 'accounting': accounting,
        'inherited_arms': {arm: {'path': arm + '/inheritance.json', 'sha256':
            hashlib.sha256((json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode()).hexdigest()}
            for arm, value in inheritance.items()},
        'scientific_change': SCIENTIFIC_CHANGE,
        'fresh_arms': [dataset + '_' + method for dataset, methods in reg['arms'].items()
                       for method in methods if dataset + '_' + method not in INHERITED_ARMS]}
    # atomic_json's formatting is the canonical on-disk binding, avoiding an identity/hash cycle.
    study.mkdir(parents=True)
    for arm, value in inheritance.items():
        shutil.copytree(parent / arm, study / arm)
        (study / arm / 'experiment.json').rename(study / arm / 'inherited_parent_identity.json')
        atomic_json(study / arm / 'inheritance.json', value)
        manifest['inherited_arms'][arm]['sha256'] = sha(study / arm / 'inheritance.json')
    atomic_json(study / 'context_extension.json', manifest)
    reg['context_extension'] = {'path': 'context_extension.json', 'sha256': sha(study / 'context_extension.json')}
    atomic_json(study / 'registry.json', reg)
    atomic_json(study / 'registry_digest.json', {'digest': digest(reg)})
    atomic_json(study / 'provider.json', reg['provider'])
    for name, protocol in reg['protocols'].items():
        atomic_json(study / (name + '.json'), protocol)
    for relative in set(reg['implementation_hashes']) | set(manifest['extension_source_hashes']):
        dest = study / 'source_snapshot' / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, dest)
    for arm in INHERITED_ARMS:
        dataset, method = arm.split('_', 1)
        atomic_json(study / arm / 'experiment.json', core.expected_identity(reg, dataset, method))
    LocalUsageLedger(study / 'usage.sqlite3', accounting['new_max_requests'])
    validate_context_extension(study, reg)
    return {'registered': True, 'registry_digest': digest(reg), 'inherited_arms': list(INHERITED_ARMS),
            'accounting': accounting}


def load_manifest(study, registry=None):
    study = Path(study).resolve()
    reg = registry if registry is not None else read_json(study / 'registry.json')
    bound = reg.get('context_extension')
    if not isinstance(bound, dict) or bound.get('path') != 'context_extension.json':
        raise ValueError('40K registry requires its explicitly bound extension manifest')
    path = study / bound['path']
    if path.is_symlink() or sha(path) != bound.get('sha256'):
        raise ValueError('Context-extension manifest changed')
    manifest = read_json(path)
    if manifest.get('schema') != POLICY:
        raise ValueError('Unknown context-extension policy')
    return manifest


def validate_context_extension(study, registry, *, verify_parent=True):
    # There is intentionally no production bypass of parent authority verification.
    if verify_parent is not True:
        raise ValueError('Parent verification cannot be bypassed')
    study, reg, core = _unsymlinked(study).resolve(), registry, _core()
    manifest = load_manifest(study, reg)
    parent = _unsymlinked(manifest['parent_study']).resolve()
    if parent != FIXED_PARENT.resolve() or manifest['parent_registry_digest'] != PARENT_REGISTRY_DIGEST:
        raise ValueError('Unapproved context-extension parent')
    _no_final_access(parent)
    info = _parent_validation(parent)
    _check_parent_report(info)
    _pinned_parent(parent)
    parent_reg = info['registry']
    manifest_keys = {'schema', 'parent_study', 'parent_registry_digest', 'parent_evidence_sha256',
        'model_files_sha256', 'implementation_hashes', 'extension_source_hashes', 'evidence',
        'accounting', 'inherited_arms', 'scientific_change', 'fresh_arms'}
    fresh = [dataset + '_' + method for dataset, methods in parent_reg['arms'].items()
             for method in methods if dataset + '_' + method not in INHERITED_ARMS]
    if (set(manifest) != manifest_keys or manifest.get('scientific_change') != SCIENTIFIC_CHANGE
            or manifest.get('fresh_arms') != fresh):
        raise ValueError('The complete revision/methodology declaration changed')
    if (manifest['parent_evidence_sha256'] != _authority_files(parent, parent_reg)
            or manifest['model_files_sha256'] != _model_files(parent_reg['provider'])
            or manifest['implementation_hashes'] != core.hashes()
            or manifest['extension_source_hashes'] != extension_sources()
            or core._core_hashes(core.hashes()) != core._core_hashes(parent_reg['implementation_hashes'])):
        raise ValueError('Original authority/core/model or candidate source bindings changed')
    for relative, expected in {**core.hashes(), **extension_sources()}.items():
        if sha(study / 'source_snapshot' / relative) != expected:
            raise ValueError('Candidate source snapshot changed')
    ev = manifest['evidence']
    for value in ev.values():
        path = (ROOT / value['path']).resolve()
        if not path.is_relative_to(ROOT.resolve()) or sha(path) != value['sha256']:
            raise ValueError('New review/resource/offline evidence changed')
    checked, live = _approval(ROOT / ev['approval']['path'], ROOT / ev['live_probe']['path'],
                              ROOT / ev['offline_report']['path'], parent_reg)
    accounting = _accounting(info, live)
    expected_reg = _expected_registry(parent_reg, study, accounting)
    expected_reg['context_extension'] = reg['context_extension']
    if reg != expected_reg:
        raise ValueError('Registry changes exceed the explicitly approved context-only revision')
    expected_protocols = {name: {**value, 'context_extension_policy': POLICY,
                               'mce_response_policy': MCE_RESPONSE_POLICY}
                          for name, value in parent_reg['protocols'].items()}
    expected_provider = {**parent_reg['provider'], 'context_limit_tokens': 40960,
        'max_requests': accounting['new_max_requests'], 'ledger_file': str(study / 'usage.sqlite3'),
        'cache_namespace': 'qwen3-admission-40k-v1:' + digest({'study': str(study), 'parent': digest(parent_reg)})}
    expected_limits = {**parent_reg['server_limits'], 'max_requests': accounting['new_max_requests'],
                        'wall_seconds': accounting['new_server_wall_seconds']}
    if (ev != checked or manifest['accounting'] != accounting
            or reg['provider'] != expected_provider or reg['protocols'] != expected_protocols
            or reg['server_limits'] != expected_limits or reg['arms'] != parent_reg['arms']
            or reg['data_sources'] != parent_reg['data_sources'] or core.data_sources() != parent_reg['data_sources']
            or reg['task_ids'] != parent_reg['task_ids']
            or reg.get('request_budget_scope', {}).get('cumulative_revision') != accounting
            or reg.get('engineering_amendment') is not None):
        raise ValueError('Context-only revision configuration/data/accounting changed')
    for dataset, protocol in reg['protocols'].items():
        if (core.task_ids(protocol) != reg['task_ids'][dataset]
                or read_json(study / (dataset + '.json')) != protocol):
            raise ValueError('Context extension protocol/task membership changed')
    if (read_json(study / 'provider.json') != expected_provider
            or read_json(study / 'registry_digest.json') != {'digest': digest(reg)}):
        raise ValueError('Context extension provider/registry identity changed')
    if set(manifest['inherited_arms']) != set(INHERITED_ARMS):
        raise ValueError('Only the two declared complete selections can be inherited')
    final_checked = False

    def require_final_gate():
        nonlocal final_checked
        if not final_checked:
            core.all_frozen(study, reg)
            final_checked = True

    for arm in INHERITED_ARMS:
        binding = manifest['inherited_arms'][arm]
        path = study / arm / 'inheritance.json'
        expected = _inheritance(parent, arm, parent_reg)
        if (binding != {'path': arm + '/inheritance.json', 'sha256': sha(path)}
                or read_json(path) != expected):
            raise ValueError('Inherited arm origin or file manifest changed')
        directory = study / arm
        actual_files = set(_tree(directory))
        stable_files = set(expected['inherited_files_sha256']) | {'experiment.json', 'inheritance.json'}
        extras = actual_files - stable_files
        if stable_files - actual_files:
            raise ValueError('Inherited arm evidence files are missing')
        for relative in extras:
            if relative == 'frozen.json':
                core.verify_test_gate(directory)
            elif (relative in {'started_test.json', 'evaluation_test.json'}
                    or relative.startswith('metrics/test/')):
                require_final_gate()
                if not (directory / 'started_test.json').exists():
                    raise ValueError('Final artifacts require the declared test-start marker')
            else:
                raise ValueError('Unexpected added file in inherited selection')
        for relative, meta in expected['inherited_files_sha256'].items():
            target = directory / relative
            raw = target.read_bytes()
            original = raw[:meta['bytes']]
            if target.is_symlink() or len(original) != meta['bytes'] or hashlib.sha256(original).hexdigest() != meta['sha256']:
                raise ValueError('Inherited selection evidence bytes changed')
            if len(raw) != meta['bytes']:
                if relative != 'completion_events.jsonl' or not (study / 'all_frozen.json').exists():
                    raise ValueError('Inherited files cannot be replaced or extended')
                require_final_gate()
                for line in raw[meta['bytes']:].splitlines():
                    event = json.loads(line)
                    if (event.get('phase') != 'test' or event.get('purpose') != f'finer:{arm.split("_", 1)[1]}:{arm}:test'
                            or not (directory / 'started_test.json').exists()):
                        raise ValueError('Only registered post-freeze final events may extend inherited events')
        dataset, method = arm.split('_', 1)
        if read_json(directory / 'experiment.json') != core.expected_identity(reg, dataset, method):
            raise ValueError('Inherited child identity does not match the current registry')
        result = read_json(directory / 'result.json')
        if result.get('status') != 'complete' or result.get('stop_reason') not in {'baseline_evaluated', 'epoch_limit', 'validation_patience'}:
            raise ValueError('Interrupted/token-limited selections cannot be inherited')
    ledger = study / 'usage.sqlite3'
    if ledger.is_symlink() or not ledger.is_file() or ledger.resolve() == (parent / 'usage.sqlite3').resolve():
        raise ValueError('Child ledger must be independent and present')
    with sqlite3.connect(ledger.as_uri() + '?mode=ro', uri=True) as db:
        limit = db.execute('SELECT max_requests FROM limits WHERE id=1').fetchone()
        count = db.execute('SELECT COUNT(*) FROM requests').fetchone()[0]
        if limit != (accounting['new_max_requests'],) or count > accounting['new_max_requests']:
            raise ValueError('Cumulative revision request limit changed/exceeded')
        rows = db.execute('SELECT id,cache_key,metadata FROM requests').fetchall()
    with sqlite3.connect((parent / 'usage.sqlite3').as_uri() + '?mode=ro', uri=True) as db:
        old_rows = db.execute('SELECT id,cache_key FROM requests').fetchall()
    old_ids, old_keys = {row[0] for row in old_rows}, {row[1] for row in old_rows}
    for request_id, key, raw in rows:
        metadata = json.loads(raw)
        if (request_id in old_ids or key in old_keys or metadata.get('context_limit_tokens') != 40960
                or metadata.get('max_tokens') != 4096
                or metadata.get('model_revision') != expected_provider['model_revision']):
            raise ValueError('Old cache/request identities cannot be imported into the child ledger')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'validate'))
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--approval', type=Path)
    parser.add_argument('--live-probe', type=Path)
    parser.add_argument('--offline-report', type=Path)
    args = parser.parse_args()
    if args.action == 'prepare':
        if not all((args.approval, args.live_probe, args.offline_report)):
            parser.error('prepare requires --approval, --live-probe and --offline-report')
        result = prepare_context_extension(args.study, approval=args.approval,
            live_probe=args.live_probe, offline_report=args.offline_report)
    else:
        reg = _core().load_registry(args.study)
        result = {'valid': True, 'registry_digest': digest(reg)}
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
