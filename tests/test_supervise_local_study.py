"""Formal service identity, one-shot launch and real owned-process cleanup."""
import importlib.util
import hashlib
import os
from pathlib import Path
import signal
import subprocess
import sys
from unittest.mock import Mock

import pytest
from rsi.io import atomic_json

spec = importlib.util.spec_from_file_location('formal_supervisor_test',
    Path(__file__).parents[1] / 'scripts/supervise_local_study.py')
supervisor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(supervisor)


def test_health_rejects_wrong_pid_gpu_or_decoding():
    cfg = {'model': 'Qwen3-14B-local', 'model_path': '/model', 'model_revision': 'pinned',
           'enable_thinking': False, 'seed': 42, 'context_limit_tokens': 32768,
           'max_output_tokens': 4096, 'max_requests': 12000,
           'generation_protocol': 'suppress_think_tokens_v1'}
    reg = {'provider': cfg}
    health = {**cfg, 'status': 'ready', 'pid': 123, 'dtype': 'bfloat16', 'attention': 'sdpa',
        'gpu_uuid': supervisor.GPU_UUID, 'do_sample': False, 'max_generation_seconds': 180,
        'suppressed_token_ids': [151667, 151668]}
    assert supervisor.health_matches(health, reg, 123)
    for key, value in (('pid', 124), ('gpu_uuid', 'different'), ('enable_thinking', True),
                       ('max_requests', 1400), ('suppressed_token_ids', [])):
        assert not supervisor.health_matches({**health, key: value}, reg, 123)


def test_prior_launch_blocks_resource_checks_and_all_processes(tmp_path, monkeypatch):
    monkeypatch.setattr(supervisor.core, 'load_registry', Mock(return_value={}))
    resource = Mock(); monkeypatch.setattr(supervisor, 'assert_resources', resource)
    spawn = Mock(); monkeypatch.setattr(supervisor.subprocess, 'Popen', spawn)
    atomic_json(tmp_path / 'launch.json', {'attempted': True})
    with pytest.raises(RuntimeError, match='already attempted'):
        supervisor.supervise(tmp_path)
    resource.assert_not_called()
    spawn.assert_not_called()


def test_extension_launch_checks_original_pilot_without_copying_or_rewriting(tmp_path, monkeypatch):
    import context_extension
    parent_root = tmp_path / 'original'
    parent = parent_root / 'runs/parent'
    parent.mkdir(parents=True)
    evidence = parent_root / 'evidence.json'
    atomic_json(evidence, {'accepted': True})
    approval = parent_root / 'approval.json'
    atomic_json(approval, {'evidence_sha256': {'evidence.json': hashlib.sha256(evidence.read_bytes()).hexdigest()}})
    reg = {'context_extension': {'path': 'context_extension.json'},
           'pilot_approval': {'path': 'approval.json', 'sha256': hashlib.sha256(approval.read_bytes()).hexdigest()}}
    monkeypatch.setattr(context_extension, 'FIXED_PARENT', parent)
    monkeypatch.setattr(context_extension, 'load_manifest', lambda *_: {'parent_study': str(parent)})
    monkeypatch.setattr(supervisor, 'ROOT', tmp_path / 'candidate')
    supervisor.verify_pilot_evidence(tmp_path / 'candidate/runs/new', reg)
    assert not (tmp_path / 'candidate/approval.json').exists()
    atomic_json(evidence, {'accepted': False})
    with pytest.raises(ValueError, match='Bound pilot evidence changed'):
        supervisor.verify_pilot_evidence(tmp_path / 'candidate/runs/new', reg)


def test_owned_process_group_is_interrupted_and_reaped(tmp_path):
    # Both processes share only the fresh session created for this test.
    child_file = tmp_path / 'child.pid'
    script = ('import pathlib,subprocess,sys,time; '
              'p=subprocess.Popen([sys.executable,"-c","import time; time.sleep(60)"]); '
              f'pathlib.Path({str(child_file)!r}).write_text(str(p.pid)); '
              '\ntry: time.sleep(60)\nfinally: p.wait()\n')
    proc = subprocess.Popen([sys.executable, '-c', script], start_new_session=True,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        import time
        deadline = time.monotonic() + 5
        while not child_file.exists() and time.monotonic() < deadline:
            time.sleep(.02)
        assert child_file.exists()
        child_pid = int(child_file.read_text())
        assert supervisor.stop_owned_group(proc, grace=5) == 'SIGINT_clean_exit'
        assert proc.poll() is not None
        with pytest.raises(ProcessLookupError): os.kill(child_pid, 0)
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def test_unresponsive_owned_process_has_bounded_kill_fallback(tmp_path):
    ready = tmp_path / 'ready'
    script = ('import signal,time,pathlib; signal.signal(signal.SIGINT,signal.SIG_IGN); '
              f'pathlib.Path({str(ready)!r}).touch(); time.sleep(60)')
    proc = subprocess.Popen([sys.executable, '-c', script], start_new_session=True)
    try:
        import time
        deadline = time.monotonic() + 5
        while not ready.exists() and time.monotonic() < deadline: time.sleep(.02)
        assert ready.exists()
        assert supervisor.stop_owned_group(proc, grace=.1) == 'SIGKILL_owned_group_after_SIGINT_timeout'
        assert proc.returncode == -signal.SIGKILL
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
