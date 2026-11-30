"""Exhausted interrupted attempts cannot send requests through the coordinator."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from rsi.io import digest
from rsi.runner import implementation_hashes


spec = importlib.util.spec_from_file_location('run_study', Path(__file__).parents[1] / 'scripts/run_study.py')
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(study, 'ROOT', tmp_path)
    root = tmp_path / 'runs/formal_finer_ace'

    def write(name, value):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    return root, write


@pytest.mark.parametrize('count,marker,value', [
    (2, 'result.json', {'status': 'interrupted'}),
    (3, 'interrupted.json', {'error_class': 'ProviderError'}),
    (3, 'learning/result.json', {'stop_reason': 'validation_failed', 'history': []}),
    (2, 'learning/epoch_001/item_00000/record.json', {'status': 'failed'}),
])
def test_exhausted_terminal_attempt_rejected_before_subprocess(workspace, monkeypatch, count, marker, value):
    root, write = workspace
    write('recovery.json', {'transport_replay_count': count, 'post_probe_replay_count': count - 2})
    write(marker, value)
    before = {path: path.read_bytes() for path in root.rglob('*') if path.is_file()}
    monkeypatch.setattr(study.subprocess, 'run', lambda *a, **kw: pytest.fail('Must reject before starting a provider process'))

    with pytest.raises(RuntimeError, match='exhausted.*Ordinary --resume is blocked'):
        study.execute('finer', 'ace', 'run')

    assert {path: path.read_bytes() for path in root.rglob('*') if path.is_file()} == before
    assert not (study.ROOT / 'runs/coordinator_logs').exists()


def test_main_checks_all_arms_before_dispatching_any_worker(workspace, monkeypatch):
    _, write = workspace
    write('recovery.json', {'transport_replay_count': 3, 'post_probe_replay_count': 1})
    write('result.json', {'status': 'interrupted'})
    monkeypatch.setattr(study, 'ARMS', {'finer': ('baseline', 'ace')})
    protocol = {'stage': 'formal', 'dataset': 'finer'}
    (study.ROOT / 'configs').mkdir()
    (study.ROOT / 'configs/formal_finer.json').write_text(json.dumps(protocol))
    (study.ROOT / 'runs/FORMAL_REGISTRY.json').write_text(json.dumps({
        'implementation_hashes': implementation_hashes(),
        'protocol_digests': {'finer': digest(protocol)}, 'arms': {'finer': ['baseline', 'ace']}}))
    monkeypatch.setattr(study, 'ThreadPoolExecutor', lambda *a, **kw: pytest.fail('No worker may start before all preflights pass'))

    with pytest.raises(RuntimeError, match='exhausted'):
        study.main()


def test_complete_attempt_is_reused_even_at_final_recovery_count(workspace, monkeypatch):
    _, write = workspace
    protocol = {'stage': 'formal', 'dataset': 'finer'}
    (study.ROOT / 'configs').mkdir()
    (study.ROOT / 'configs/formal_finer.json').write_text(json.dumps(protocol))
    write('experiment.json', {'protocol': {**protocol, 'method': 'ace'}, 'implementation_hashes': implementation_hashes()})
    write('recovery.json', {'transport_replay_count': 3, 'post_probe_replay_count': 1})
    write('result.json', {'status': 'complete', 'score': 0.85})
    monkeypatch.setattr(study.subprocess, 'run', lambda *a, **kw: pytest.fail('Complete selection must be reused'))

    assert study.execute('finer', 'ace', 'run')['reuse_completed_selection'] is True


@pytest.mark.parametrize('started', [False, True])
def test_fresh_archive_attempt_without_terminal_evidence_can_run(workspace, monkeypatch, started):
    _, write = workspace
    write('recovery.json', {'transport_replay_count': 3, 'post_probe_replay_count': 1})
    if started:
        write('experiment.json', {'protocol': {}})
        write('learning/epoch_001/item_00000/record.json', {'status': 'complete'})
    calls = []
    monkeypatch.setattr(study.subprocess, 'run', lambda command, **kw: (calls.append(command) or SimpleNamespace(returncode=0)))

    assert study.execute('finer', 'ace', 'run')['exit_code'] == 0
    assert len(calls) == 1
    assert ('--resume' in calls[0]) is started


@pytest.mark.parametrize('action,split', [('freeze', None), ('evaluate', 'test')])
def test_selection_guard_does_not_replace_freeze_or_evaluation_gates(workspace, monkeypatch, action, split):
    _, write = workspace
    write('recovery.json', {'transport_replay_count': 3, 'post_probe_replay_count': 1})
    write('result.json', {'status': 'interrupted'})
    calls = []
    monkeypatch.setattr(study.subprocess, 'run', lambda command, **kw: (calls.append(command) or SimpleNamespace(returncode=1)))

    assert study.execute('finer', 'ace', action, split)['exit_code'] == 1
    assert len(calls) == 1
    assert action in calls[0]
