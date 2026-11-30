"""Monitor never mistakes a dead heartbeat or lone completion marker for success."""
import importlib.util
from pathlib import Path
import sys

import pytest

spec = importlib.util.spec_from_file_location('formal_progress_test',
    Path(__file__).parents[1] / 'scripts/local_study_progress.py')
progress = importlib.util.module_from_spec(spec)
spec.loader.exec_module(progress)
sys.path.insert(0, str(Path(__file__).parents[1] / 'src'))
from rsi.io import atomic_json


@pytest.fixture
def study(tmp_path):
    atomic_json(tmp_path / 'registry.json', {
        'arms': {'finer': ['baseline']}, 'provider': {'max_requests': 12000},
        'protocols': {'finer': {'ace_epochs': 2, 'mce_iterations': 2}},
        'task_ids': {'finer': {'train': ['train'], 'test': {'test': ['0']}}}})
    atomic_json(tmp_path / 'registry_digest.json', {'digest': 'pinned'})
    atomic_json(tmp_path / 'queue_status.json', {
        'status': 'running', 'dataset': 'finer', 'method': 'baseline', 'action': 'select'})
    atomic_json(tmp_path / 'supervisor_status.json', {
        'status': 'running', 'utc': '2026-11-24T15:00:00+00:00'})
    return tmp_path


def test_fresh_heartbeat_running_and_old_heartbeat_stale(study):
    now = progress.datetime.fromisoformat('2026-11-24T15:00:30+00:00').timestamp()
    assert progress.snapshot(study, now)['state'] == 'running'
    assert progress.snapshot(study, now + 121)['state'] == 'stale'


def test_completion_marker_alone_is_not_success(study):
    atomic_json(study / 'STUDY_COMPLETED.json', {'complete': True, 'registry_digest': 'pinned'})
    assert progress.snapshot(study)['state'] != 'complete'
    atomic_json(study / 'supervisor_status.json', {'status': 'complete'})
    assert progress.snapshot(study)['state'] == 'inconsistent'


def test_complete_requires_frozen_all_results_and_matching_marker(study):
    atomic_json(study / 'all_frozen.json', {'frozen': True})
    atomic_json(study / 'finer_baseline/result.json', {'status': 'complete', 'score': .5})
    atomic_json(study / 'finer_baseline/evaluation_test.json', {'count': 1, 'score': .5})
    atomic_json(study / 'supervisor_status.json', {'status': 'complete'})
    atomic_json(study / 'STUDY_COMPLETED.json', {'complete': True, 'registry_digest': 'other'})
    assert progress.snapshot(study)['state'] == 'inconsistent'
    atomic_json(study / 'STUDY_COMPLETED.json', {'complete': True, 'registry_digest': 'pinned'})
    state = progress.snapshot(study)
    assert state['state'] == 'complete'
    assert state['selections'] == state['evaluations'] == 1


def test_unfrozen_evaluation_is_never_parsed(study):
    path = study / 'finer_baseline/evaluation_test.json'
    path.parent.mkdir()
    path.write_text('THIS IS NOT JSON AND MUST NEVER BE READ BEFORE FREEZE')
    assert progress.snapshot(study)['evaluations'] == 0


def test_explicit_stop_overrides_fresh_heartbeat(study):
    atomic_json(study / 'queue_status.json', {'status': 'stopped', 'error_class': 'RuntimeError'})
    state = progress.snapshot(study)
    assert state['state'] == 'stopped'
    assert state['error_class'] == 'RuntimeError'
