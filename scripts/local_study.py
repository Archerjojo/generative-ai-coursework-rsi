#!/usr/bin/env python3
"""Isolated local formal study: registry, selection and all-arm final-test gates.

This entry never constructs the paid ChatClient. The pilot and old API study
remain separate. Registration is an offline operation after a recorded review.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from rsi.clock import monotonic
from rsi.io import atomic_json, canonical, digest, read_json
from rsi.local_runner import LocalExperiment, make_local_client
from rsi.local_client import LocalClientConfig
from rsi.protocol import lock_run, freeze_run, verify_test_gate
from rsi.runner import Experiment, implementation_hashes

ARMS = {'finer': ['baseline', 'ace', 'mce', 'ace_no_reflection', 'ace_rewrite', 'mce_fixed_skill'],
        'appworld': ['baseline', 'ace', 'mce', 'mce_fixed_skill']}
SCRIPT_NAMES = ('local_study.py', 'run_local_study.py', 'supervise_local_study.py',
                'context_extension.py', 'mce_output_contract.py')
CAPACITY_REJECTION_REVISION = 'local-formal-v4-capacity-rejection'
CAPACITY_REJECTION_AMENDMENT = 'capacity-rejection-amendment-v2'
# Broader implementation changes require their own explicit review protocol.
CAPACITY_REJECTION_FILES = {'src/rsi/ace.py', 'scripts/local_study.py'}
EVIDENCE_PROTOCOL = {
    'training_feedback_protocol': 'exact-core-paged-v1', 'evidence_page_bytes': 4096,
    'max_evidence_reads_per_completion': 6, 'max_evidence_reads_total': 60,
    'learning_dialogue_reserve_tokens': 4096,
}


def require_remediation_protocol(protocols, provider):
    extensions = [p.get('context_extension_policy') for p in protocols.values()]
    extended = bool(extensions) and all(value == 'admission-40k-v1' for value in extensions)
    if any(value is not None for value in extensions) and not extended:
        raise ValueError('40K admission requires the same explicit policy for every dataset')
    if extended and any(p.get('mce_response_policy') != 'concise-actions-v1' for p in protocols.values()):
        raise ValueError('40K profile requires its explicit verified MCE output guidance')
    if not extended and any(p.get('mce_response_policy') is not None for p in protocols.values()):
        raise ValueError('MCE output guidance requires the bound 40K revision')
    if (provider.get('generation_protocol') != 'suppress_think_tokens_v1'
            or provider.get('answer_parser') != 'strict_nonthinking_v1'
            or provider.get('enable_thinking') is not False
            or provider.get('context_limit_tokens') != (40960 if extended else 32768)
            or provider.get('max_output_tokens') != 4096):
        raise ValueError('Formal study requires the verified non-thinking decoding protocol')
    for protocol in protocols.values():
        if any(protocol.get(key) != value for key, value in EVIDENCE_PROTOCOL.items()):
            raise ValueError('Formal study requires the verified exact training evidence protocol')
        policy = protocol.get('capacity_policy', 'strict')
        if (policy not in {'strict', 'reject_update'}
                or (policy == 'reject_update') != (protocol.get('protocol_revision') == CAPACITY_REJECTION_REVISION)):
            raise ValueError('Capacity rejection requires its explicit registered protocol')


def hashes():
    result = implementation_hashes()
    for name in SCRIPT_NAMES:
        path = ROOT / 'scripts' / name
        result[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def _root_path(relative):
    path = (ROOT / relative).resolve()
    if not path.is_relative_to(ROOT.resolve()):
        raise ValueError('Amendment paths must remain inside the project')
    return path


def _core_hashes(source):
    return {key: value for key, value in source.items() if not key.startswith('scripts/')}


def _no_final_access(parent):
    if (any((parent / name).exists() for name in ('all_frozen.json', 'STUDY_COMPLETED.json'))
            or any(parent.rglob('started_test*.json')) or any(parent.rglob('evaluation_test*.json'))):
        raise ValueError('Capacity amendment cannot follow final-test access')


def validate_amendment(path, pilot_digest, before, after, *, pilot_hashes=None,
                       source_after=None, _seen=()):
    """Bind immutable review evidence and the complete path back to the pilot.

    v1 retains the historical pilot-to-v2 capacity feedback contract. v2 binds
    its immediate parent's complete source snapshot and predecessor review.
    """
    path = Path(path).resolve()
    if path in _seen or len(_seen) >= 16:
        raise ValueError('Capacity amendment chain is cyclic or too deep')
    review = read_json(path)
    kind = review.get('kind')
    if (kind not in {'capacity-feedback-amendment-v1', CAPACITY_REJECTION_AMENDMENT}
            or review.get('decision') != 'pass'
            or review.get('pilot_registry_digest') != pilot_digest
            or review.get('before_implementation_hashes') != before
            or review.get('after_implementation_hashes') != after):
        raise ValueError('Capacity amendment does not bind approved and current implementation')
    changed = {name for name in set(before) | set(after) if before.get(name) != after.get(name)}
    allowed = ({'src/rsi/ace.py', 'src/rsi/mce.py'} if kind == 'capacity-feedback-amendment-v1'
               else {'src/rsi/ace.py'})
    if not changed or not changed <= allowed:
        raise ValueError('Capacity amendment permits only ACE/MCE capacity changes')
    parent = _root_path(review['parent_study'])
    registry = read_json(parent / 'registry.json')
    if (digest(registry) != review.get('parent_registry_digest')
            or read_json(parent / 'registry_digest.json') != {'digest': digest(registry)}
            or registry.get('pilot_registry_digest') != pilot_digest
            or any(registry['implementation_hashes'].get(k) != v for k, v in before.items())):
        raise ValueError('Capacity amendment parent identity differs')
    _no_final_access(parent)
    if kind == CAPACITY_REJECTION_AMENDMENT:
        full_before = review.get('before_source_hashes')
        full_after = review.get('after_source_hashes')
        if (not isinstance(full_before, dict) or not isinstance(full_after, dict)
                or full_before != registry['implementation_hashes']
                or full_after != source_after or set(full_before) != set(full_after)
                or _core_hashes(full_before) != before or _core_hashes(full_after) != after
                or any('scripts/' + name not in full_after for name in SCRIPT_NAMES)):
            raise ValueError('Capacity amendment must bind complete parent/current sources')
        changed_sources = {key for key in full_before if full_before[key] != full_after[key]}
        if not changed_sources <= CAPACITY_REJECTION_FILES:
            raise ValueError('Capacity rejection amendment changes unapproved sources')
        if (review.get('capacity_policy') != 'reject_update'
                or review.get('protocol_revision') != CAPACITY_REJECTION_REVISION
                or review.get('final_test_accessed') is not False
                or review.get('scores_reused') is not False):
            raise ValueError('Capacity rejection amendment must declare its new isolated policy')
        for relative, sha in full_before.items():
            if hashlib.sha256((parent / 'source_snapshot' / relative).read_bytes()).hexdigest() != sha:
                raise ValueError('Capacity amendment parent source snapshot changed')
        previous = registry.get('engineering_amendment')
        if not previous or review.get('previous_amendment') != previous or pilot_hashes is None:
            raise ValueError('Capacity amendment must bind the predecessor and pilot anchor')
        previous_path = _root_path(previous['path'])
        if hashlib.sha256(previous_path.read_bytes()).hexdigest() != previous['sha256']:
            raise ValueError('Capacity amendment predecessor evidence changed')
        previous_review = read_json(previous_path)
        validate_amendment(previous_path, pilot_digest,
            previous_review['before_implementation_hashes'], before,
            pilot_hashes=pilot_hashes, source_after=full_before, _seen=(*_seen, path))
    elif pilot_hashes is not None and before != pilot_hashes:
        raise ValueError('Capacity amendment chain does not begin at the approved pilot')
    evidence = review.get('evidence_sha256', {})
    if (review.get('live_report') not in evidence
            or not review.get('offline_checks_passed') or not review.get('live_capacity_checks_passed')):
        raise ValueError('Capacity amendment needs offline and live capacity evidence')
    for relative, sha in evidence.items():
        if hashlib.sha256(_root_path(relative).read_bytes()).hexdigest() != sha:
            raise ValueError('Capacity amendment evidence changed')
    live = read_json(_root_path(review['live_report']))
    if (not live.get('all_pass') or live.get('implementation_hashes') != after
            or live.get('final_test_accessed') is not False):
        raise ValueError('Live capacity evidence does not validate current implementation')
    if kind == CAPACITY_REJECTION_AMENDMENT and (
            live.get('source_hashes') != source_after
            or live.get('parent_registry_digest') != review['parent_registry_digest']
            or live.get('capacity_policy') != 'reject_update'
            or live.get('included_in_study_scores') is not False):
        raise ValueError('Live capacity evidence does not bind the parent and rejection policy')
    return {'path': str(path.relative_to(ROOT)), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


class FormalExperiment(LocalExperiment):
    def __init__(self, protocol, client, workspace):
        if protocol.get('backend') != 'local_qwen3' or protocol.get('stage') != 'formal':
            raise ValueError('Only an independently registered local formal protocol is accepted')
        require_remediation_protocol({protocol['dataset']: protocol}, vars(client.config))
        Experiment.__init__(self, protocol, client, workspace)

    def evaluate(self, render, split, *, allow_test=False):
        if split.startswith('test'):
            if not allow_test:
                raise PermissionError('Explicit all-arm frozen test gate is required')
            return Experiment.evaluate(self, render, split, allow_test=True)
        return LocalExperiment.evaluate(self, render, split, allow_test=allow_test)


def protocol_for(registry, dataset, method):
    if method not in registry['arms'].get(dataset, []):
        raise ValueError('Unregistered arm')
    return {**registry['protocols'][dataset], 'method': method}


def task_ids(protocol):
    """Lock memberships without loading final-test answers."""
    import random
    dataset = protocol['dataset']
    if dataset == 'finer':
        from rsi.finer import load_examples
        train = load_examples(ROOT / 'data/finer', 'train')
        val = load_examples(ROOT / 'data/finer', 'val')
        random.Random(protocol['seed']).shuffle(train)
        random.Random(protocol['seed'] + 1).shuffle(val)
        manifest = read_json(ROOT / 'data/finer/manifest.json')
        count = manifest['files']['test.jsonl']['count']
        return {'train': [v.id for v in train[:protocol['train_limit']]],
                'val': [v.id for v in val[:protocol['val_limit']]],
                'test': {'test': [str(i) for i in range(count)]}}
    from rsi.appworld_env import DEFAULT_ROOT, list_task_ids, select_scenarios
    return {'train': select_scenarios(list_task_ids(DEFAULT_ROOT, 'train'), protocol['train_scenarios'], protocol['seed']),
            'val': select_scenarios(list_task_ids(DEFAULT_ROOT, 'dev'), protocol['val_scenarios'], protocol['seed']),
            'test': {split: select_scenarios(list_task_ids(DEFAULT_ROOT, split), protocol['test_scenarios_per_split'], protocol['test_seed'])
                     for split in ('test_normal', 'test_challenge')}}


def data_sources():
    from rsi.appworld_env import DEFAULT_ROOT
    finer = read_json(ROOT / 'data/finer/manifest.json')
    # Hash all pinned source files as bytes; do not parse final examples/answers.
    for name, meta in finer['files'].items():
        path = ROOT / 'data/finer' / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != meta['sha256']:
            raise ValueError('FiNER source integrity differs from the manifest')
    return {'finer': finer, 'appworld': read_json(DEFAULT_ROOT / 'DATA_SOURCE.json')}


def load_registry(study):
    study = Path(study).resolve()
    reg = read_json(study / 'registry.json')
    if reg.get('kind') != 'local-qwen3-formal-v2' or reg['arms'] != ARMS:
        raise ValueError('Not this local formal study')
    if read_json(study / 'registry_digest.json') != {'digest': digest(reg)}:
        raise ValueError('Registry digest mismatch')
    if reg['implementation_hashes'] != hashes():
        raise ValueError('Implementation differs from the registered local study')
    if reg['data_sources'] != data_sources():
        raise ValueError('Dataset provenance changed')
    if Path(reg['provider']['ledger_file']).resolve().parent != study:
        raise ValueError('Ledger must be independent and inside the local formal study')
    if reg['provider'] != read_json(study / 'provider.json'):
        raise ValueError('Provider configuration changed')
    if reg['server_limits']['max_requests'] != reg['provider']['max_requests']:
        raise ValueError('Registered client and server generation caps differ')
    require_remediation_protocol(reg['protocols'], reg['provider'])
    for dataset in ARMS:
        if read_json(study / (dataset + '.json')) != reg['protocols'][dataset]:
            raise ValueError('Protocol configuration changed')
        if task_ids(reg['protocols'][dataset]) != reg['task_ids'][dataset]:
            raise ValueError('Predeclared task membership changed')
    if reg.get('context_extension') is not None:
        sys.path.insert(0, str(ROOT / 'scripts'))
        from context_extension import validate_context_extension
        validate_context_extension(study, reg)
        return reg
    if any(p.get('context_extension_policy') is not None for p in reg['protocols'].values()):
        raise ValueError('40K policy requires an independently bound context-extension revision')
    review_path = ROOT / reg['pilot_approval']['path']
    if hashlib.sha256(review_path.read_bytes()).hexdigest() != reg['pilot_approval']['sha256']:
        raise ValueError('Pilot approval changed')
    if reg.get('engineering_amendment'):
        bound = reg['engineering_amendment']
        amendment_path = ROOT / bound['path']
        if hashlib.sha256(amendment_path.read_bytes()).hexdigest() != bound['sha256']:
            raise ValueError('Capacity amendment changed')
        amendment = read_json(amendment_path)
        pilot_hashes = None
        if amendment.get('kind') == CAPACITY_REJECTION_AMENDMENT:
            pilot = _root_path(reg['pilot_study'])
            anchor = read_json(pilot / 'registry.json')
            if (digest(anchor) != reg['pilot_registry_digest']
                    or read_json(pilot / 'registry_digest.json') != {'digest': digest(anchor)}
                    or amendment.get('pilot_study') != reg['pilot_study']):
                raise ValueError('Capacity amendment approved pilot anchor differs')
            pilot_hashes = anchor['implementation_hashes']
            if (amendment.get('new_study') != str(study.relative_to(ROOT))
                    or any(p.get('capacity_policy') != 'reject_update'
                           or p.get('protocol_revision') != CAPACITY_REJECTION_REVISION
                           for p in reg['protocols'].values())):
                raise ValueError('Capacity rejection study/policy differs from its review')
        validate_amendment(amendment_path, reg['pilot_registry_digest'],
                           amendment['before_implementation_hashes'], implementation_hashes(),
                           pilot_hashes=pilot_hashes, source_after=hashes())
    elif any(p.get('capacity_policy') == 'reject_update' for p in reg['protocols'].values()):
        raise ValueError('Capacity rejection requires a bound amendment review')
    return reg


def expected_identity(reg, dataset, method):
    protocol = protocol_for(reg, dataset, method)
    provider = {**reg['provider'], 'cache_namespace':
                f"{reg['provider']['cache_namespace']}:{dataset}:seed-{protocol['seed']}"}
    ids = reg['task_ids'][dataset]
    return {'schema_version': 2, 'implementation': 'local-qwen3-formal-v2',
            'study_registry_digest': digest(reg), 'protocol': protocol, 'provider': provider,
            'source': reg['data_sources'][dataset], 'implementation_hashes': reg['implementation_hashes'],
            'train_ids': ids['train'], 'val_ids': ids['val'], 'test_ids': ids['test']}


def _replay_ace_stage(directory, stage, prompt, payload, attempts, parser, model):
    """Read saved train-only requests and reapply parsing without any model calls."""
    from rsi.ace import ACEError, ACECapacityError, _digest, _json
    messages = [{'role': 'system', 'content': prompt}, {'role': 'user', 'content': _json(payload)}]
    failures = []
    def check_files(count, errors):
        responses = [f'{stage}_{i:02d}.json' for i in range(1, count + 1)]
        if (sorted(p.name for p in directory.glob(f'{stage}_[0-9][0-9].json')) != responses
                or sorted(p.name for p in directory.glob(f'{stage}_error_*.json')) !=
                   [entry['error_file'] for entry in errors]):
            raise ValueError('ACE stage evidence count differs from bounded attempts')
    for attempt in range(1, attempts + 1):
        response_file = f'{stage}_{attempt:02d}.json'
        cache = read_json(directory / response_file)
        if cache.get('request_hash') != _digest({'model': model, 'messages': messages}):
            raise ValueError('ACE saved request does not match its training input')
        response = cache['response']
        if not isinstance(response, str):
            raise ValueError('ACE saved response is not text')
        try:
            value = json.loads(response)
            if not isinstance(value, dict):
                raise ACEError('Expected a JSON object')
            parsed = parser(value)
        except (ValueError, KeyError, TypeError) as exc:
            detail = (str(exc) if isinstance(exc, ACEError)
                      else 'Invalid JSON object or required schema field/type')
            error_file = f'{stage}_error_{attempt:02d}.json'
            error = read_json(directory / error_file)
            expected = {'attempt': attempt, 'error_class': type(exc).__name__, 'detail': detail}
            if isinstance(exc, ACECapacityError):
                expected.update(exc.evidence)
            if error != expected:
                raise ValueError('ACE stage error audit differs from replayed candidate')
            failures.append({**expected, 'response_file': response_file, 'error_file': error_file,
                'request_hash': cache['request_hash'],
                'response_sha256': hashlib.sha256(response.encode('utf-8')).hexdigest()})
            messages.extend([{'role': 'assistant', 'content': response},
                {'role': 'user', 'content': _json({'error': detail,
                    'instruction': 'Return corrected JSON using the required schema and '
                    'supplied constraints. The previous candidate was rejected atomically; '
                    'start from the original supplied playbook, not that candidate.'})}])
        else:
            if ((directory / f'{stage}_error_{attempt:02d}.json').exists()
                    or any((directory / f'{stage}_{later:02d}.json').exists()
                           for later in range(attempt + 1, attempts + 1))):
                raise ValueError('ACE stage has evidence after an accepted candidate')
            check_files(attempt, failures)
            return parsed, failures
    check_files(attempts, failures)
    return None, failures


def _ace_train_examples(reg, dataset):
    """Reconstruct only permitted train inputs; never load dev or test rows."""
    protocol = reg['protocols'][dataset]
    if dataset == 'finer':
        import random
        from rsi.finer import load_examples
        examples = load_examples(ROOT / 'data/finer', 'train')
        if protocol.get('sample_order', 'source') == 'seeded_shuffle':
            random.Random(protocol['seed']).shuffle(examples)
        elif protocol.get('sample_order', 'source') != 'source':
            raise ValueError('Unsupported registered training sample order')
        examples = [asdict(value) for value in examples[:protocol.get('train_limit')]]
    else:
        examples = [{'id': identifier, 'split': 'train'} for identifier in reg['task_ids'][dataset]['train']]
    if [row['id'] for row in examples] != reg['task_ids'][dataset]['train']:
        raise ValueError('ACE source training examples differ from registered membership')
    return examples


def _validate_ace_capacity_selection(workspace, reg, dataset, method, result):
    """Audit the new transaction policy, all training items, and best selection."""
    from rsi.ace import (ACEConfig, ACELearner, ACEError, Playbook,
                         _REFLECTOR, _CURATOR, _REWRITE, _digest)
    protocol = protocol_for(reg, dataset, method)
    learning = workspace / 'learning'
    manifest = read_json(learning / 'manifest.json')
    config = ACEConfig(**manifest['config'])
    expected_config = ACEConfig(model=reg['provider']['model'], epochs=protocol['ace_epochs'],
        patience=protocol['patience'], max_llm_calls=protocol['max_learning_calls'],
        max_playbook_bytes=protocol['context_bytes'], without_reflection=method == 'ace_no_reflection',
        whole_rewrite=method == 'ace_rewrite', capacity_policy='reject_update')
    if canonical(manifest['config']) != canonical(asdict(expected_config)):
        raise ValueError('ACE capacity policy manifest differs from registration')
    checker = ACELearner(config, None, None, None, learning)
    task = f'{dataset}: offline context learning. Only training feedback is available.'
    examples = _ace_train_examples(reg, dataset)
    if (manifest.get('training_hash') != _digest(examples) or manifest.get('format_version') != 1 or manifest.get('task_spec_hash') != _digest(task)
            or manifest.get('generator_model_contract') != config.model):
        raise ValueError('ACE training manifest does not bind the registered role task')
    current = best = Playbook()
    baseline = read_json(learning / 'baseline/validation.json')
    best_score = baseline['score']
    if (baseline.get('playbook_digest') != current.digest or isinstance(best_score, bool)
            or not isinstance(best_score, (float, int)) or not math.isfinite(best_score)
            or not 0 <= best_score <= 1):
        raise ValueError('ACE baseline selection evidence is invalid')
    best_epoch, stale, total_rejections = 0, 0, 0
    history = result.get('history')
    if not isinstance(history, list) or not history or len(history) > config.epochs:
        raise ValueError('ACE capacity selection needs complete epoch history')
    epochs = [f'epoch_{epoch:03d}' for epoch in range(1, len(history) + 1)]
    if sorted(path.name for path in learning.glob('epoch_*') if path.is_dir()) != epochs:
        raise ValueError('ACE training epoch membership differs from history')
    for epoch, row in enumerate(history, 1):
        if (row.get('epoch') != epoch or row.get('status') != 'complete'
                or type(row.get('item_failures')) is not int or row.get('item_failures') != 0):
            raise ValueError('ACE real item failures still block formal completion')
        directory = learning / f'epoch_{epoch:03d}'
        item_names = [f'item_{i:05d}' for i in range(len(reg['task_ids'][dataset]['train']))]
        if sorted(path.name for path in directory.glob('item_*') if path.is_dir()) != item_names:
            raise ValueError('ACE selection needs every registered training item')
        rejections = 0
        for index, identifier in enumerate(reg['task_ids'][dataset]['train']):
            item = directory / f'item_{index:05d}'
            record = read_json(item / 'record.json')
            if (record.get('epoch') != epoch or record.get('index') != index
                    or record.get('before_digest') != current.digest):
                raise ValueError('ACE training playbook chain differs')
            generator = read_json(item / 'generator.json')
            if generator.get('request_hash') != _digest({'example': examples[index], 'playbook': current.to_dict()}):
                raise ValueError('ACE Generator request differs from registered training input')
            rollout = generator['rollout']
            if str(rollout.get('id')) != str(identifier) or rollout.get('split') not in {None, 'train'}:
                raise ValueError('ACE saved rollout is not its registered training item')
            if config.without_reflection:
                reflection = {'analysis': 'Reflector ablated; Curator consumes raw training feedback.',
                              'lessons': [], 'bullet_feedback': []}
            else:
                def parse_reflection(value):
                    if (not isinstance(value.get('lessons'), list)
                            or not all(isinstance(v, str) for v in value['lessons'])
                            or not isinstance(value.get('analysis', ''), str)):
                        raise ACEError('Invalid reflection schema')
                    tags = value.get('bullet_feedback', [])
                    if not isinstance(tags, list):
                        raise ACEError('Invalid feedback schema')
                    current.apply_feedback(tags)
                    return {'analysis': value.get('analysis', ''), 'lessons': value['lessons'],
                            'bullet_feedback': tags}
                reflection, _ = _replay_ace_stage(item, 'reflector', _REFLECTOR,
                    {'task': task, 'training_rollout': rollout, 'playbook': current.to_dict()},
                    config.max_reflection_attempts, parse_reflection, config.model)
                if reflection is None:
                    raise ValueError('ACE failed reflection blocks formal completion')
            tags = rollout.get('bullet_feedback', [])
            if not isinstance(tags, list):
                tags = []
            valid_ids = {bullet.id for bullet in current.bullets}
            labels = {tag['id']: tag for tag in tags if isinstance(tag, dict)
                      and tag.get('id') in valid_ids and tag.get('label') in {'helpful', 'harmful', 'neutral'}}
            labels.update({tag['id']: tag for tag in reflection['bullet_feedback']})
            tagged = current.apply_feedback(list(labels.values()))
            def parse_candidate(value):
                candidate = (tagged.rewrite(value['bullets']) if config.whole_rewrite
                             else tagged.apply_delta(value['operations'], max_operations=config.max_operations))
                return checker._check_playbook(candidate)
            candidate, failures = _replay_ace_stage(item, 'curator', _REWRITE if config.whole_rewrite else _CURATOR,
                {'task': task, 'training_rollout': rollout, 'reflection': reflection,
                 'playbook': tagged.to_dict(), 'playbook_constraints': checker._playbook_constraints(tagged)},
                config.max_curator_attempts, parse_candidate, config.model)
            if record.get('status') == 'rejected_capacity':
                audit = read_json(item / 'update_outcome.json')
                before_bytes = len(current.render().encode('utf-8'))
                expected = {'format_version': 1, 'outcome': 'rejected_capacity', 'policy': 'reject_update',
                    'before_playbook': current.to_dict(), 'tagged_playbook': tagged.to_dict(),
                    'before_digest': current.digest, 'after_digest': current.digest,
                    'before_rendered_bytes': before_bytes, 'after_rendered_bytes': before_bytes,
                    'max_rendered_bytes': config.max_playbook_bytes, 'whole_rewrite': config.whole_rewrite,
                    'attempts': failures}
                if (candidate is not None or len(failures) != 2
                        or any(f['error_class'] != 'ACECapacityError' for f in failures)
                        or audit != expected or record.get('capacity_policy') != 'reject_update'
                        or record.get('after_digest') != current.digest
                        or record.get('update_outcome') != 'update_outcome.json'
                        or record.get('playbook') != current.to_dict()):
                    raise ValueError('ACE capacity rejection lacks independent atomic audit')
                rejections += 1
            elif record.get('status') == 'complete' and candidate is not None:
                accepted = read_json(item / 'update_outcome.json')
                if accepted != {'format_version': 1, 'policy': 'reject_update', 'outcome': 'accepted',
                                'before_digest': current.digest, 'after_digest': candidate.digest}:
                    raise ValueError('ACE accepted transaction audit differs from replayed candidate')
                if (record.get('playbook') != candidate.to_dict()
                        or record.get('after_digest') != candidate.digest):
                    raise ValueError('ACE committed playbook differs from replayed candidate')
                current = candidate
            else:
                raise ValueError('ACE real item failures still block formal completion')
            checkpoint = read_json(item / 'playbook.json')
            if checkpoint.get('playbook') != current.to_dict() or checkpoint.get('playbook_digest') != current.digest:
                raise ValueError('ACE item checkpoint differs from its transaction')
        if (type(row.get('item_capacity_rejections')) is not int
                or row.get('item_capacity_rejections') != rejections or row.get('playbook_digest') != current.digest):
            raise ValueError('ACE history capacity rejection totals or playbook differ')
        validation = read_json(directory / 'validation.json')
        score = row.get('val_score')
        if (isinstance(score, bool) or not isinstance(score, (float, int)) or not math.isfinite(score)
                or not 0 <= score <= 1 or validation != {'playbook_digest': current.digest, 'score': score}):
            raise ValueError('ACE aggregate validation evidence differs')
        checkpoint = read_json(directory / 'playbook.json')
        if checkpoint.get('playbook') != current.to_dict() or checkpoint.get('playbook_digest') != current.digest:
            raise ValueError('ACE epoch checkpoint differs')
        if score > best_score:
            best, best_score, best_epoch, stale = current, score, epoch, 0
        else:
            stale += 1
        total_rejections += rejections
        if stale >= config.patience and epoch != len(history):
            raise ValueError('ACE selection continued after validation patience')
    stop_reason = 'validation_patience' if stale >= config.patience else 'epoch_limit'
    if stop_reason == 'epoch_limit' and len(history) != config.epochs:
        raise ValueError('ACE selection ended before its registered epoch limit')
    best_checkpoint = read_json(learning / 'best/playbook.json')
    saved = read_json(learning / 'result.json')
    if (result.get('capacity_policy') != 'reject_update'
            or type(result.get('item_capacity_rejections')) is not int
            or result.get('item_capacity_rejections') != total_rejections
            or result.get('best_epoch') != best_epoch or result.get('score') != best_score
            or result.get('artifact', {}).get('playbook') != best.to_dict()
            or result.get('stop_reason') != stop_reason
            or best_checkpoint.get('playbook') != best.to_dict()
            or best_checkpoint.get('playbook_digest') != best.digest
            or any(saved.get(key) != value for key, value in
                   {'history': history, 'best_epoch': best_epoch, 'score': best_score, 'stop_reason': stop_reason}.items())):
        raise ValueError('ACE selected artifact or rejection statistics differ from audited learning')


def validate_selection(study, reg, dataset, method):
    workspace = Path(study) / (dataset + '_' + method)
    if read_json(workspace / 'experiment.json') != expected_identity(reg, dataset, method):
        raise ValueError('Selection identity differs from registration')
    result = read_json(workspace / 'result.json')
    if result.get('status') != 'complete':
        raise ValueError('An incomplete selection blocks all final tests')
    score = result.get('score')
    if isinstance(score, bool) or not isinstance(score, (float, int)) or not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError('Selection metric must be finite and in [0,1]')
    kind = 'empty' if method == 'baseline' else 'ace' if method.startswith('ace') else 'mce'
    if result.get('artifact', {}).get('kind') != kind:
        raise ValueError('Selected artifact type differs from its method')
    if result.get('original_model_reproduction') is not False or result.get('final_test_completed') is not False:
        raise ValueError('Unexpected selection provenance')
    if method.startswith('ace'):
        protocol = protocol_for(reg, dataset, method)
        if protocol.get('capacity_policy') == 'reject_update':
            _validate_ace_capacity_selection(workspace, reg, dataset, method, result)
        elif (result.get('item_capacity_rejections', 0)
                or any(row.get('item_capacity_rejections', 0) for row in result.get('history', []))
                or any(read_json(path).get('status') == 'rejected_capacity'
                       for path in (workspace / 'learning').glob('epoch_*/item_*/record.json'))):
            raise ValueError('Capacity rejection is forbidden by the registered strict policy')
    return result


def all_frozen(study, reg):
    for dataset, methods in reg['arms'].items():
        for method in methods:
            validate_selection(study, reg, dataset, method)
            verify_test_gate(Path(study) / (dataset + '_' + method))
    gate = read_json(Path(study) / 'all_frozen.json')
    if gate != frozen_gate(study, reg):
        raise ValueError('All-arm frozen barrier differs from current selections')


def frozen_gate(study, reg):
    return {'registry_digest': digest(reg), 'all_selections_complete': True,
            'frozen_digests': {dataset + '_' + method: digest(read_json(Path(study) / (dataset + '_' + method) / 'frozen.json'))
                              for dataset, methods in reg['arms'].items() for method in methods}}


def freeze_all(study):
    reg = load_registry(study)
    # Check every arm before writing the first freeze.
    for dataset, methods in ARMS.items():
        for method in methods:
            validate_selection(study, reg, dataset, method)
    for dataset, methods in ARMS.items():
        for method in methods:
            freeze_run(Path(study) / (dataset + '_' + method))
    gate = frozen_gate(study, reg)
    target = Path(study) / 'all_frozen.json'
    if target.exists() and read_json(target) != gate:
        raise ValueError('An existing all-arm barrier cannot be replaced')
    atomic_json(target, gate)
    return gate


def select(study, dataset, method):
    reg = load_registry(study)
    protocol = protocol_for(reg, dataset, method)
    workspace = Path(study) / (dataset + '_' + method)
    identity = expected_identity(reg, dataset, method)
    if workspace.exists():
        if (workspace / 'result.json').exists():
            return validate_selection(study, reg, dataset, method)
        raise ValueError('Existing incomplete selection cannot be blindly resumed or overwritten')
    client = make_local_client(Path(study) / 'provider.json', protocol)
    exp = FormalExperiment(protocol, client, workspace)
    actual = {'train': [v['id'] for v in exp.train_dicts()],
              'val': [v.id if dataset == 'finer' else v['id'] for v in exp.val]}
    if actual['train'] != identity['train_ids'] or actual['val'] != identity['val_ids'] or exp.source != identity['source']:
        raise ValueError('Loaded learning data differs from preregistration')
    lock_run(workspace, identity, resume=False)
    started = monotonic()
    # Learner behavior and ablation flags match the pilot, using the same local
    # role contract. Only sample sizes, iterations and budgets are formalized.
    from rsi.client import BudgetExceeded
    try:
        if method == 'baseline':
            result = {'artifact': {'kind': 'empty'}, 'score': exp.evaluate(lambda _: '', 'val')['score'],
                      'status': 'complete', 'stop_reason': 'baseline_evaluated'}
        elif method.startswith('ace'):
            from rsi.ace import ACEConfig, ACELearner, ACEStop
            def complete(**kwargs):
                try: return exp.completion(**kwargs)
                except BudgetExceeded as exc: raise ACEStop(str(exc)) from None
            def generate(example, playbook):
                try: return exp.generate(example, lambda _: playbook.render())
                except BudgetExceeded as exc: raise ACEStop(str(exc)) from None
            def validate(playbook):
                try: return exp.evaluate(lambda _: playbook.render(), 'val')['score']
                except BudgetExceeded as exc: raise ACEStop(str(exc)) from None
            learned = ACELearner(ACEConfig(model=exp.model, epochs=protocol['ace_epochs'],
                patience=protocol['patience'], max_llm_calls=protocol['max_learning_calls'],
                max_playbook_bytes=exp.context_bytes, without_reflection=method == 'ace_no_reflection',
                whole_rewrite=method == 'ace_rewrite',
                capacity_policy=protocol.get('capacity_policy', 'strict')), complete, generate, validate, workspace / 'learning').run(
                    exp.train_dicts(), task_spec=f'{dataset}: offline context learning. Only training feedback is available.')
            good = learned.stop_reason in {'epoch_limit', 'validation_patience'} and all(
                row.get('status') == 'complete' and row.get('item_failures', 0) == 0 for row in learned.history)
            result = {'artifact': {'kind': 'ace', 'playbook': learned.playbook.to_dict()},
                'score': learned.score, 'best_epoch': learned.best_epoch, 'stop_reason': learned.stop_reason,
                'status': 'complete' if good else 'interrupted', 'history': list(learned.history),
                'capacity_policy': protocol.get('capacity_policy', 'strict'),
                'item_capacity_rejections': sum(row.get('item_capacity_rejections', 0) for row in learned.history)}
        else:
            from rsi.mce import MCEConfig, MCELearner, MCEStop, EvaluationResult
            sys.path.insert(0, str(ROOT / 'scripts'))
            from mce_output_contract import mce_task_spec
            def complete(**kwargs):
                try: return exp.completion(**kwargs)
                except BudgetExceeded as exc: raise MCEStop(str(exc)) from None
            def evaluate(context, split):
                try: metric = exp.evaluate(lambda query: context.render(query, max_bytes=exp.context_bytes), split)
                except BudgetExceeded as exc: raise MCEStop(str(exc)) from None
                return EvaluationResult(metric['score'], metric.get('rollouts', ()))
            learned = MCELearner(MCEConfig(meta_model=exp.model, base_model=exp.model,
                iterations=protocol['mce_iterations'], patience=protocol['patience'],
                max_llm_calls=protocol['max_learning_calls'], max_artifact_bytes=exp.context_bytes,
                evolve_skills=method != 'mce_fixed_skill'), complete, evaluate, workspace / 'learning').run(
                    mce_task_spec(dataset, protocol.get('mce_response_policy')))
            good = learned.stop_reason in {'iteration_limit', 'validation_patience'} and all(
                row.get('status') not in {'failed', 'stopped'} for row in learned.history)
            result = {'artifact': {'kind': 'mce', 'files': dict(learned.context.files), 'skill': learned.skill},
                'score': learned.score, 'best_iteration': learned.best_iteration, 'stop_reason': learned.stop_reason,
                'status': 'complete' if good else 'interrupted', 'history': list(learned.history)}
    except Exception as exc:
        atomic_json(workspace / 'interrupted.json', {'error_class': type(exc).__name__,
            'elapsed_seconds': monotonic() - started, 'ledger': client.ledger.summary()})
        raise
    result.update(learning_seconds=monotonic() - started, ledger_snapshot=client.ledger.summary(),
                  final_test_completed=False, original_model_reproduction=False)
    atomic_json(workspace / 'result.json', result)
    if result['status'] != 'complete':
        raise RuntimeError('Selection incomplete; final-test barrier remains closed')
    return validate_selection(study, reg, dataset, method)


def evaluation_valid(study, reg, dataset, method, split, saved):
    workspace = Path(study) / (dataset + '_' + method)
    identity = expected_identity(reg, dataset, method)
    result = validate_selection(study, reg, dataset, method)
    ids = reg['task_ids'][dataset]['test'].get(split)
    if ids is None or saved.get('identity_digest') != digest(identity) or saved.get('artifact_digest') != digest(result['artifact']):
        raise ValueError('Saved evaluation identity/artifact mismatch')
    score = saved.get('score')
    if isinstance(score, bool) or not isinstance(score, (float, int)) or not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError('Evaluation metric must be finite and in [0,1]')
    if saved.get('split') != split or saved.get('count') != len(ids) or [v['id'] for v in saved.get('per_example_scores', [])] != ids:
        raise ValueError('Evaluation does not match the registered test membership')


def evaluate_saved(study, dataset, method, split):
    reg = load_registry(study)
    all_frozen(study, reg)
    workspace = Path(study) / (dataset + '_' + method)
    identity = expected_identity(reg, dataset, method)
    result = validate_selection(study, reg, dataset, method)
    if split not in reg['task_ids'][dataset]['test']:
        raise ValueError('Unregistered final split')
    saved_path = workspace / ('evaluation_' + split + '.json')
    if saved_path.exists():
        saved = read_json(saved_path)
        evaluation_valid(study, reg, dataset, method, split, saved)
        return saved
    # Partial final evaluations are retained for diagnosis, never blindly rerun.
    marker = workspace / ('started_' + split + '.json')
    if marker.exists():
        raise ValueError('Interrupted final evaluation requires diagnosis; automatic replay forbidden')
    client = make_local_client(Path(study) / 'provider.json', identity['protocol'])
    exp = FormalExperiment(identity['protocol'], client, workspace)
    exp.phase = split
    artifact = result['artifact']
    if artifact['kind'] == 'empty': render = lambda _: ''
    elif artifact['kind'] == 'ace':
        from rsi.ace import Playbook
        playbook = Playbook.from_dict(artifact['playbook'])
        render = lambda _: playbook.render()
    elif artifact['kind'] == 'mce':
        from rsi.mce import ContextArtifact
        context = ContextArtifact(artifact['files'])
        render = lambda query: context.render(query, max_bytes=exp.context_bytes)
    else: raise ValueError('Unknown artifact type')
    atomic_json(marker, {'identity_digest': digest(identity), 'artifact_digest': digest(artifact)})
    summary = exp.evaluate(render, split, allow_test=True)
    summary.pop('rollouts', None)
    summary.update(identity_digest=digest(identity), artifact_digest=digest(artifact), ledger_snapshot=client.ledger.summary())
    evaluation_valid(study, reg, dataset, method, split, summary)
    atomic_json(saved_path, summary)
    return summary


def verify(study, *, completed=False):
    reg = load_registry(study)
    if completed:
        all_frozen(study, reg)
        for dataset, methods in ARMS.items():
            for method in methods:
                for split in reg['task_ids'][dataset]['test']:
                    saved = read_json(Path(study) / (dataset + '_' + method) / ('evaluation_' + split + '.json'))
                    evaluation_valid(study, reg, dataset, method, split, saved)
    return {'valid': True, 'registry_digest': digest(reg), 'completed': completed}


def register(study, pilot, approval, amendment=None):
    study, pilot, approval = Path(study).resolve(), Path(pilot).resolve(), Path(approval).resolve()
    if study.exists():
        raise ValueError('Refuse to replace an existing registered study')
    sys.path.insert(0, str(ROOT / 'scripts'))
    from report_local_pilot import snapshot
    snap = snapshot(pilot)
    review = read_json(approval)
    if not snap['automatic_checks_passed'] or review.get('decision') != 'pass' or review.get('pilot_registry_digest') != snap['registry_digest']:
        raise ValueError('A complete automatic and semantic pilot approval is required')
    pilot_registry = read_json(pilot / 'registry.json')
    amendment_binding = None
    rejection_revision = False
    if amendment is not None:
        amendment_review = read_json(amendment)
        rejection_revision = amendment_review.get('kind') == CAPACITY_REJECTION_AMENDMENT
        before = (amendment_review['before_implementation_hashes'] if rejection_revision
                  else pilot_registry['implementation_hashes'])
        amendment_binding = validate_amendment(amendment, snap['registry_digest'], before,
            implementation_hashes(), pilot_hashes=pilot_registry['implementation_hashes'], source_after=hashes())
        if rejection_revision and (amendment_review.get('pilot_study') != str(pilot.relative_to(ROOT))
                or amendment_review.get('new_study') != str(study.relative_to(ROOT))):
            raise ValueError('Capacity amendment must name this pilot and new study')
    elif pilot_registry['implementation_hashes'] != implementation_hashes():
        raise ValueError('Current implementation differs from the approved pilot')
    require_remediation_protocol(pilot_registry['protocols'], pilot_registry['provider'])
    semantic_path = ROOT / review['semantic_report']
    if hashlib.sha256(semantic_path.read_bytes()).hexdigest() != review['semantic_report_sha256']:
        raise ValueError('Semantic review digest changed')
    base = {'stage': 'formal', 'backend': 'local_qwen3', 'protocol_revision': 'local-formal-v2-exact-evidence',
        'seed': 42, 'patience': 2, 'mce_iterations': 2, 'context_bytes': 12000,
        'with_training_ground_truth': True, 'method': 'baseline', 'eval_workers': 1,
        'role_contract': 'frozen-context-v1',
        **EVIDENCE_PROTOCOL}
    protocols = {
        'finer': {**base, 'dataset': 'finer', 'train_limit': 40, 'val_limit': 20,
            'ace_epochs': 2, 'sample_order': 'seeded_shuffle', 'max_learning_calls': 320, 'max_run_seconds': 28800},
        'appworld': {**base, 'dataset': 'appworld', 'train_scenarios': 2, 'val_scenarios': 2,
            'ace_epochs': 1, 'max_steps': 40, 'environment_seed': 123, 'environment_timeout_seconds': 100,
            'prompt_variant': 'matched', 'test_scenarios_per_split': 3, 'test_seed': 20261123,
            'max_learning_calls': 60, 'max_run_seconds': 28800}}
    provider = {**pilot_registry['provider'], 'max_requests': 12000,
        'ledger_file': str(study / 'usage.sqlite3'), 'cache_namespace': 'qwen3-bf16-transformers-sdpa-greedy-local-formal-v2'}
    provider = asdict(LocalClientConfig(**provider))
    if amendment_binding:
        for protocol in protocols.values():
            protocol['protocol_revision'] = 'local-formal-v3-capacity-feedback'
        provider['cache_namespace'] = 'qwen3-bf16-transformers-sdpa-greedy-local-formal-v3-capacity'
    if rejection_revision:
        for protocol in protocols.values():
            protocol.update(protocol_revision=CAPACITY_REJECTION_REVISION, capacity_policy='reject_update')
        provider['cache_namespace'] = 'qwen3-bf16-transformers-sdpa-greedy-local-formal-v4-capacity-rejection'
    reg = {'kind': 'local-qwen3-formal-v2', 'arms': ARMS, 'protocols': protocols, 'provider': provider,
        'implementation_hashes': hashes(), 'data_sources': data_sources(),
        'task_ids': {d: task_ids(p) for d, p in protocols.items()},
        'pilot_approval': {'path': str(approval.relative_to(ROOT)), 'sha256': hashlib.sha256(approval.read_bytes()).hexdigest()},
        'pilot_registry_digest': snap['registry_digest'], 'all_selection_before_any_final_test': True,
        'no_automatic_replay': True, 'max_protocol_revisions': 0,
        'server_limits': {'max_requests': 12000, 'wall_seconds': 172800, 'generation_seconds': 180},
        'cost_scope': 'no API charges; electricity and hardware not estimated',
        'request_budget_scope': {
            'learner_max_learning_calls': 'calls counted by ACE/MCELearner; these exclude evidence-tool subrequests',
            'provider_and_server_max_requests': 'every actual generation, including evidence-tool follow-up requests',
            'evidence_reads': 'at most 6 per logical role invocation and 60 per arm; invalid requests consume the read budget',
            'reporting': 'learner counts, completion_events, evidence_access, and actual ledger generations are reported separately'},
        'original_model_reproduction': False, 'statistical_scope': 'one seed and small complete scenario subsets',
        'cache_policy': 'same-input deterministic cache shared between methods; actual and cached calls reported separately'}
    if rejection_revision:
        reg['pilot_study'] = str(pilot.relative_to(ROOT))
    if amendment_binding:
        reg['engineering_amendment'] = amendment_binding
        parent = read_json(ROOT / read_json(amendment)['parent_study'] / 'registry.json')
        if reg['task_ids'] != parent['task_ids']:
            raise ValueError('Capacity amendment must preserve every task membership')
        if rejection_revision:
            strip_protocol = lambda value: {key: val for key, val in value.items()
                if key not in {'protocol_revision', 'capacity_policy'}}
            strip_provider = lambda value: {key: val for key, val in value.items()
                if key not in {'ledger_file', 'cache_namespace'}}
            if (reg['arms'] != parent['arms'] or reg['data_sources'] != parent['data_sources']
                    or reg['server_limits'] != parent['server_limits']
                    or strip_provider(reg['provider']) != strip_provider(parent['provider'])
                    or any(strip_protocol(reg['protocols'][name]) != strip_protocol(parent['protocols'][name])
                           for name in ARMS)):
                raise ValueError('Capacity rejection revision must preserve scientific settings and budgets')
    study.mkdir(parents=True)
    atomic_json(study / 'registry.json', reg)
    atomic_json(study / 'registry_digest.json', {'digest': digest(reg)})
    atomic_json(study / 'provider.json', provider)
    for dataset, protocol in protocols.items(): atomic_json(study / (dataset + '.json'), protocol)
    import shutil
    for relative in reg['implementation_hashes']:
        dest = study / 'source_snapshot' / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, dest)
    return {'registered': True, 'registry_digest': digest(reg)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['register', 'verify', 'select', 'freeze-all', 'evaluate'])
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--dataset', choices=list(ARMS))
    parser.add_argument('--method')
    parser.add_argument('--split')
    parser.add_argument('--pilot', type=Path)
    parser.add_argument('--approval', type=Path)
    parser.add_argument('--amendment', type=Path)
    parser.add_argument('--completed', action='store_true')
    args = parser.parse_args()
    if args.action == 'register': result = register(args.study, args.pilot, args.approval, args.amendment)
    elif args.action == 'verify': result = verify(args.study, completed=args.completed)
    elif args.action == 'freeze-all': result = freeze_all(args.study)
    elif args.action == 'select': result = select(args.study, args.dataset, args.method)
    else: result = evaluate_saved(args.study, args.dataset, args.method, args.split)
    print(canonical(result), flush=True)


if __name__ == '__main__':
    main()
