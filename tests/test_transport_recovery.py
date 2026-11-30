"""A transport replay must preserve failed evidence and the global ledger."""
import importlib.util
import json
from pathlib import Path
import sqlite3

import pytest
from rsi.runner import implementation_hashes

spec = importlib.util.spec_from_file_location('transport_recovery', Path(__file__).parents[1] / 'scripts/recover_transport_attempts.py')
recovery = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recovery)


@pytest.fixture
def study(tmp_path, monkeypatch):
    def write(name, value):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))
    write('runs/FORMAL_REGISTRY.json', {'arms': {'finer': ['mce']}, 'implementation_hashes': implementation_hashes()})
    base = 'runs/formal_finer_mce/'
    write(base + 'result.json', {'status': 'interrupted'})
    write(base + 'experiment.json', {'protocol': {'dataset': 'finer', 'method': 'mce'}})
    write(base + 'learning/iteration_002/record.json', {'status': 'failed', 'error': 'ProviderError'})
    write(base + 'episodes/train/complete.json', {'success': True})
    write('runs/provider_diagnostics.jsonl', {'purpose': 'finer:mce:formal_finer_mce:learning_and_validation', 'detail': 'Transport failure (ReadTimeout)'})
    (tmp_path / 'runs/diagnostics').mkdir()
    with sqlite3.connect(tmp_path / 'runs/relay_usage.sqlite3') as db:
        db.execute('CREATE TABLE requests (id TEXT, status TEXT)')
        db.execute("INSERT INTO requests VALUES ('failed-request','uncertain')")
        db.execute('CREATE TABLE holds (id INTEGER, reason TEXT)')
    monkeypatch.setattr(recovery, 'active_processes', lambda root: [])
    return tmp_path, write


def test_archive_replay_preserves_failed_records_and_request_rows(study):
    root, _ = study
    result = recovery.recover(root, apply=True)
    row = result['candidates'][0]
    archived = root / row['archived_workspace']
    assert json.loads((archived / 'learning/iteration_002/record.json').read_text())['status'] == 'failed'
    canonical = root / 'runs/formal_finer_mce'
    assert not (canonical / 'result.json').exists()
    assert not (canonical / 'learning').exists()
    assert (canonical / 'episodes/train/complete.json').is_file()
    assert json.loads((canonical / 'recovery.json').read_text())['attempt_paths'] == [row['archived_workspace']]
    with sqlite3.connect(root / 'runs/relay_usage.sqlite3') as db:
        assert db.execute('SELECT * FROM requests').fetchall() == [('failed-request', 'uncertain')]
    assert result['request_rows_modified'] is False


def test_active_coordinator_blocks_mutation(study, monkeypatch):
    root, _ = study
    monkeypatch.setattr(recovery, 'active_processes', lambda root: [123])
    with pytest.raises(ValueError, match='coordinator'):
        recovery.recover(root, apply=True)
    assert (root / 'runs/formal_finer_mce/result.json').exists()
    assert not (root / 'runs/attempts').exists()


def test_deterministic_failure_and_exhausted_replays_require_new_diagnosis(study):
    root, write = study
    write('runs/formal_finer_mce/recovery.json', {'transport_replay_count': 2})
    with pytest.raises(ValueError, match='exhausted'):
        recovery.plan(root)


def test_selected_arm_plan_does_not_visit_unrelated_exhausted_arm(study):
    root, write = study
    # The fixture's single arm is already exhausted, so the targeted request
    # must still enforce its own limit rather than silently skipping it.
    write('runs/formal_finer_mce/recovery.json', {'transport_replay_count': 2})
    with pytest.raises(ValueError, match='exhausted'):
        recovery.plan(root, only='finer:mce')


def test_selected_arm_ignores_unselected_exhausted_arm(tmp_path, monkeypatch):
    def write(name, value):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))
    write('runs/FORMAL_REGISTRY.json', {
        'arms': {'finer': ['ace', 'ace_rewrite']},
        'implementation_hashes': implementation_hashes()})
    for method, replay_count in [('ace', 2), ('ace_rewrite', 1)]:
        base = f'runs/formal_finer_{method}/'
        write(base + 'result.json', {'status': 'interrupted'})
        write(base + 'learning/epoch_001/item_00000/record.json',
              {'status': 'failed', 'error': 'ProviderError'})
        write(base + 'recovery.json', {'transport_replay_count': replay_count})
    diagnostic_path = tmp_path / 'runs/provider_diagnostics.jsonl'
    diagnostic_path.parent.mkdir(parents=True, exist_ok=True)
    diagnostic_path.write_text('\n'.join(json.dumps(
        {'purpose': f'finer:{method}:formal_finer_{method}:learning_and_validation',
         'detail': 'Transport failure (ReadTimeout)'})
        for method in ('ace', 'ace_rewrite')) + '\n')
    candidates = recovery.plan(tmp_path, only='finer:ace_rewrite')
    assert len(candidates) == 1
    assert candidates[0]['selection'] == 'finer:ace_rewrite'
    assert candidates[0]['prior_replay_count'] == 1
    with pytest.raises(ValueError, match='exhausted'):
        recovery.plan(tmp_path)


def test_final_post_probe_replay_requires_scoped_registered_evidence(study):
    root, write = study
    write('runs/FORMAL_REGISTRY.json', {
        'arms': {'finer': ['ace']}, 'implementation_hashes': implementation_hashes()})
    base = 'runs/formal_finer_ace/'
    write(base + 'result.json', {'status': 'interrupted'})
    write(base + 'learning/epoch_002/item_00030/record.json',
          {'status': 'failed', 'error': 'ProviderError'})
    write(base + 'recovery.json', {'transport_replay_count': 2})
    purpose = 'finer:ace:formal_finer_ace:learning_and_validation'
    (root / 'runs/provider_diagnostics.jsonl').write_text(json.dumps(
        {'purpose': purpose, 'detail': 'Transport failure (ReadTimeout)'}) + '\n')
    probes = [{'name': f'short_{i}', 'status': 'complete', 'cache_hit': False}
              for i in range(1, 4)]
    probes.extend([
        {'name': 'medium_8k', 'status': 'complete', 'cache_hit': False},
        {'name': 'large_32k', 'status': 'complete', 'cache_hit': False},
        {'name': 'long_generation_512cap', 'status': 'complete', 'cache_hit': False,
         'usage': {'completion_tokens': 547}},
    ])
    write('runs/diagnostics/network_probe_20261124.json', {
        'endpoint': 'https://vibeai.tech/v1', 'requested_model': 'gpt-5.6-sol',
        'probes': probes, 'result_counts': {'complete': 6, 'failed': 0}})
    write('runs/OPERATIONAL_AMENDMENTS.json', {
        'amendments': [{'id': recovery.FINAL_POST_PROBE_POLICY}]})

    rows = recovery.plan(root, only='finer:ace', final_post_probe=True)
    assert rows[0]['prior_replay_count'] == 2
    assert rows[0]['final_post_probe_replay'] is True
    with pytest.raises(ValueError, match='restricted'):
        recovery.plan(root, only='finer:mce', final_post_probe=True)
    with pytest.raises(ValueError, match='exhausted'):
        recovery.plan(root, only='finer:ace')


def test_final_post_probe_apply_increments_without_resetting_history(study):
    root, write = study
    write('runs/FORMAL_REGISTRY.json', {
        'arms': {'finer': ['ace_rewrite']}, 'implementation_hashes': implementation_hashes()})
    base = 'runs/formal_finer_ace_rewrite/'
    write(base + 'result.json', {'status': 'interrupted'})
    write(base + 'learning/epoch_001/item_00009/record.json',
          {'status': 'failed', 'error': 'ProviderError'})
    write(base + 'recovery.json', {'transport_replay_count': 2, 'attempt_paths': ['older-1', 'older-2']})
    purpose = 'finer:ace_rewrite:formal_finer_ace_rewrite:learning_and_validation'
    (root / 'runs/provider_diagnostics.jsonl').write_text(json.dumps(
        {'purpose': purpose, 'detail': 'Transport failure (ReadTimeout)'}) + '\n')
    write('runs/diagnostics/network_probe_20261124.json', {
        'endpoint': 'https://vibeai.tech/v1', 'requested_model': 'gpt-5.6-sol',
        'probes': [
            *[{'name': f'short_{i}', 'status': 'complete', 'cache_hit': False} for i in range(1, 4)],
            {'name': 'medium_8k', 'status': 'complete', 'cache_hit': False},
            {'name': 'large_32k', 'status': 'complete', 'cache_hit': False},
            {'name': 'long_generation_512cap', 'status': 'complete', 'cache_hit': False,
             'usage': {'completion_tokens': 547}},
        ], 'result_counts': {'complete': 6, 'failed': 0}})
    write('runs/OPERATIONAL_AMENDMENTS.json', {
        'amendments': [{'id': recovery.FINAL_POST_PROBE_POLICY}]})

    result = recovery.recover(root, apply=True, only='finer:ace_rewrite', final_post_probe=True)
    canonical = root / base
    saved = json.loads((canonical / 'recovery.json').read_text())
    assert saved['transport_replay_count'] == 3
    assert saved['post_probe_replay_count'] == 1
    assert saved['attempt_paths'][:2] == ['older-1', 'older-2']
    assert saved['last_recovery_policy'] == recovery.FINAL_POST_PROBE_POLICY
    write(base + 'result.json', {'status': 'interrupted'})
    write(base + 'learning/epoch_001/item_00009/record.json',
          {'status': 'failed', 'error': 'ProviderError'})
    with pytest.raises(ValueError, match='exhausted'):
        recovery.plan(root, only='finer:ace_rewrite', final_post_probe=True)
    assert result['request_rows_modified'] is False


def test_live_archival_needs_collected_terminal_outcome(study):
    root, write = study
    write('runs/study_revision2.log', {'dataset': 'finer', 'method': 'mce', 'action': 'run', 'status': 'complete'})
    candidates = recovery.plan(root)
    with pytest.raises(ValueError, match='not yet collected'):
        recovery.verify_other_selections_only(root, [], candidates)
    write('runs/study_revision2.log', {'dataset': 'finer', 'method': 'mce', 'action': 'run', 'status': 'interrupted'})
    recovery.verify_other_selections_only(root, [], candidates)
    write('runs/formal_finer_mce/recovery.json', {})
    write('runs/formal_finer_mce/learning/iteration_002/record.json', {'status': 'failed', 'error': 'MCEError'})
    with pytest.raises(ValueError, match='beyond transport'):
        recovery.plan(root)
