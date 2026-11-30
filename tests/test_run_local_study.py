"""Serial queue, bounded process and immutable-study integration without inference."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from rsi.io import atomic_json, read_json

spec = importlib.util.spec_from_file_location('local_queue_test', Path(__file__).parents[1] / 'scripts/run_local_study.py')
queue = importlib.util.module_from_spec(spec)
spec.loader.exec_module(queue)


@pytest.fixture
def registered(tmp_path, monkeypatch):
    reg = {'arms': queue.core.ARMS,
           'protocols': {d: {'max_run_seconds': 600} for d in queue.core.ARMS},
           'task_ids': {'finer': {'test': {'test': ['0']}},
                        'appworld': {'test': {'test_normal': ['a'], 'test_challenge': ['b']}}}}
    monkeypatch.setattr(queue.core, 'load_registry', Mock(return_value=reg))
    monkeypatch.setattr(queue.core, 'validate_selection', Mock(return_value={'status': 'complete'}))
    monkeypatch.setattr(queue.core, 'all_frozen', Mock())
    monkeypatch.setattr(queue.core, 'evaluation_valid', Mock())
    monkeypatch.setattr(queue.core, 'verify', Mock())
    return tmp_path, reg


def test_serial_order_has_one_global_freeze_before_fourteen_tests(registered, monkeypatch):
    study, reg = registered
    calls = []
    def run(command, **kwargs):
        action = command[7]
        dataset = command[command.index('--dataset') + 1] if '--dataset' in command else None
        method = command[command.index('--method') + 1] if '--method' in command else None
        split = command[command.index('--split') + 1] if '--split' in command else None
        calls.append((action, dataset, method, split))
        assert command[0:4] == ['timeout', '--foreground', '--signal=INT', '--kill-after=30s']
        assert command[6].endswith('scripts/local_study.py')
        assert 'relay' not in ' '.join(command)
        if action == 'select': atomic_json(study / f'{dataset}_{method}/result.json', {'status': 'complete'})
        if action == 'evaluate': atomic_json(study / f'{dataset}_{method}/evaluation_{split}.json', {'split': split})
        assert '.venv-appworld/bin/python' in command[5]
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(queue.subprocess, 'run', run)
    queue.run_study(study)
    assert [row[0] for row in calls] == ['select'] * 10 + ['freeze-all'] + ['evaluate'] * 14 + ['verify']
    assert read_json(study / 'STUDY_COMPLETED.json')['final_evaluations'] == 14
    queue.core.verify.assert_called_once_with(study, completed=True)


def test_failed_child_stops_queue_and_is_never_replayed(registered, monkeypatch):
    study, reg = registered
    child = Mock(return_value=SimpleNamespace(returncode=124))
    monkeypatch.setattr(queue.subprocess, 'run', child)
    with pytest.raises(RuntimeError, match='all further jobs stopped'): queue.run_study(study)
    assert child.call_count == 1
    assert not (study / 'STUDY_COMPLETED.json').exists()
    with pytest.raises(ValueError, match='abandoned'): queue.run_study(study)
    assert child.call_count == 1


def test_completed_select_reused_without_subprocess(registered, monkeypatch):
    study, reg = registered
    atomic_json(study / 'finer_ace/result.json', {'status': 'complete'})
    child = Mock(); monkeypatch.setattr(queue.subprocess, 'run', child)
    assert queue.execute(study, reg, 'select', 'finer', 'ace')['reused']
    child.assert_not_called()


def test_existing_later_failed_arm_blocks_first_child(registered, monkeypatch):
    study, reg = registered
    atomic_json(study / 'appworld_mce/result.json', {'status': 'interrupted'})
    queue.core.validate_selection.side_effect = ValueError('incomplete selection')
    child = Mock(); monkeypatch.setattr(queue.subprocess, 'run', child)
    with pytest.raises(ValueError, match='incomplete'): queue.run_study(study)
    child.assert_not_called()


def test_freeze_failure_blocks_every_test(registered, monkeypatch):
    study, reg = registered
    calls = []
    def run(command, **kwargs):
        action = command[7]; calls.append(action)
        if action == 'select':
            d = command[command.index('--dataset')+1]; m = command[command.index('--method')+1]
            atomic_json(study / f'{d}_{m}/result.json', {'status': 'complete'})
        return SimpleNamespace(returncode=2 if action == 'freeze-all' else 0)
    monkeypatch.setattr(queue.subprocess, 'run', run)
    with pytest.raises(RuntimeError): queue.run_study(study)
    assert calls == ['select'] * 10 + ['freeze-all']
    assert not (study / 'STUDY_COMPLETED.json').exists()


def test_source_or_provider_change_precedes_subprocess(registered, monkeypatch):
    study, reg = registered
    queue.core.load_registry.side_effect = ValueError('source/provider changed')
    child = Mock(); monkeypatch.setattr(queue.subprocess, 'run', child)
    with pytest.raises(ValueError): queue.execute(study, reg, 'select', 'finer', 'baseline')
    child.assert_not_called()
