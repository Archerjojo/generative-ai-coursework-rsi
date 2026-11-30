#!/usr/bin/env python3
"""One-shot local formal launch with owned process groups and bounded supervision."""
from __future__ import annotations

import argparse
from contextlib import closing
from datetime import datetime, timezone
import fcntl
import hashlib
import os
from pathlib import Path
import signal
import socket
import sqlite3
import subprocess
import sys
import time
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
import local_study as core
from rsi.io import atomic_json, canonical, digest, read_json

GPU_UUID = 'GPU-088300e0-f5e6-f36b-d0ae-9594318f7d28'
SERVER_PYTHON = Path('/home/linjiasu/miniconda3/envs/verl310/bin/python')


def utc():
    return datetime.now(timezone.utc).isoformat()


def assert_resources(reg):
    parsed = urlparse(reg['provider']['base_url'])
    if parsed.hostname != '127.0.0.1' or parsed.port != 8766:
        raise ValueError('Unexpected formal loopback address')
    with socket.socket() as sock:
        sock.settimeout(.5)
        if sock.connect_ex((parsed.hostname, parsed.port)) == 0:
            raise RuntimeError('Formal port already occupied; no launch')
    result = subprocess.run(['nvidia-smi', '--query-gpu=uuid,memory.free',
        '--format=csv,noheader,nounits'], capture_output=True, text=True, check=True, timeout=15)
    found = [line.split(',') for line in result.stdout.splitlines()
             if line.split(',')[0].strip() == GPU_UUID]
    if len(found) != 1 or int(found[0][1]) < 70 * 1024:
        raise RuntimeError('Registered GPU is absent or lacks free memory')
    result = subprocess.run(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
        '--format=csv,noheader'], capture_output=True, text=True, check=True, timeout=15)
    if any(line.split(',')[0].strip() == GPU_UUID for line in result.stdout.splitlines()):
        raise RuntimeError('Registered GPU has another compute process; no launch')


def server_command(study, reg):
    cfg, limits = reg['provider'], reg['server_limits']
    return [str(SERVER_PYTHON), '-u', '-m', 'rsi.local_server', '--model', cfg['model_path'],
        '--revision', cfg['model_revision'], '--gpu-uuid', GPU_UUID, '--port', '8766',
        '--context', str(cfg['context_limit_tokens']), '--max-output', str(cfg['max_output_tokens']),
        '--max-requests', str(limits['max_requests']), '--generation-protocol', cfg['generation_protocol'],
        '--output', str(study / 'server')]


def health_matches(health, reg, pid):
    cfg = reg['provider']
    expected = {key: cfg[key] for key in ('model', 'model_path', 'model_revision',
        'enable_thinking', 'seed', 'context_limit_tokens', 'max_output_tokens',
        'max_requests', 'generation_protocol')}
    expected.update(status='ready', pid=pid, dtype='bfloat16', attention='sdpa',
        gpu_uuid=GPU_UUID, do_sample=False, max_generation_seconds=180,
        suppressed_token_ids=[151667, 151668])
    return all(health.get(key) == value for key, value in expected.items())


def wait_ready(proc, reg, seconds=1200):
    import requests
    session = requests.Session()
    session.trust_env = False
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError('Owned model process exited during loading')
        try:
            response = session.get('http://127.0.0.1:8766/health', timeout=5, allow_redirects=False)
            if response.status_code == 200:
                health = response.json()
                if not health_matches(health, reg, proc.pid):
                    raise RuntimeError('Model health identity differs from registration')
                return health
        except (requests.RequestException, ValueError):
            pass
        time.sleep(2)
    raise TimeoutError('Model startup exceeded 1200 seconds; no replay')


def group_alive(pid):
    try:
        os.killpg(pid, 0)
        return True
    except ProcessLookupError:
        return False


def stop_owned_group(proc, grace=35):
    """Only groups created by this launch; also reap descendants after leader exit."""
    if not group_alive(proc.pid):
        proc.wait(timeout=5)
        return 'already_exited'
    os.killpg(proc.pid, signal.SIGINT)
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline:
        proc.poll()
        if not group_alive(proc.pid):
            return 'SIGINT_clean_exit'
        time.sleep(.2)
    if group_alive(proc.pid):
        os.killpg(proc.pid, signal.SIGKILL)
    proc.wait(timeout=10)
    return 'SIGKILL_owned_group_after_SIGINT_timeout'


def ledger_status(study):
    path = study / 'usage.sqlite3'
    if not path.exists():
        return {}
    with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True, timeout=5)) as db:
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if 'requests' not in tables:
            return {}
        return dict(db.execute('SELECT status,COUNT(*) FROM requests GROUP BY status'))


def verify_pilot_evidence(study, reg):
    evidence_root = ROOT
    if reg.get('context_extension') is not None:
        from context_extension import FIXED_PARENT, load_manifest
        parent = Path(load_manifest(study, reg)['parent_study']).resolve()
        if parent != FIXED_PARENT.resolve():
            raise ValueError('Unexpected inherited pilot authority')
        evidence_root = parent.parents[1]
    bound = reg['pilot_approval']
    review_path = evidence_root / bound['path']
    if hashlib.sha256(review_path.read_bytes()).hexdigest() != bound['sha256']:
        raise ValueError('Bound pilot approval changed')
    review = read_json(review_path)
    for relative, sha in review['evidence_sha256'].items():
        if hashlib.sha256((evidence_root / relative).read_bytes()).hexdigest() != sha:
            raise ValueError('Bound pilot evidence changed')


def supervise(study):
    study = Path(study).resolve()
    reg = core.load_registry(study)
    with (study / 'supervisor.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('A supervisor already owns this study') from None
        if any((study / name).exists() for name in ('launch.json', 'server', 'coordinator_attempts')):
            raise RuntimeError('Launch already attempted; diagnose, never automatically replay')
        # Verify all bound approval evidence without rewriting the pilot.
        verify_pilot_evidence(study, reg)
        assert_resources(reg)
        command = server_command(study, reg)
        coordinator_cmd = [sys.executable, '-u', str(ROOT / 'scripts/run_local_study.py'),
                           '--study', str(study)]
        atomic_json(study / 'launch.json', {'registry_digest': digest(reg), 'owner_uid': os.getuid(),
            'owner': os.environ.get('USER'), 'supervisor_pid': os.getpid(), 'started_utc': utc(),
            'server_command': command, 'coordinator_command': coordinator_cmd,
            'wall_seconds': reg['server_limits']['wall_seconds'], 'no_progress_seconds': 600,
            'no_automatic_replay': True, 'process_groups': 'each owned child starts a new session'})
        env = {**os.environ, 'PYTHONPATH': str(ROOT / 'src'), 'PYTHONUNBUFFERED': '1'}
        server = coordinator = None
        started = time.monotonic()
        try:
            with (study / 'server_console.log').open('x') as server_log, \
                    (study / 'coordinator_console.log').open('x') as coordinator_log:
                server = subprocess.Popen(command, cwd=ROOT, env=env, start_new_session=True,
                                          stdout=server_log, stderr=subprocess.STDOUT)
                atomic_json(study / 'server_process.json', {'pid': server.pid, 'pgid': server.pid,
                    'owner_uid': os.getuid(), 'command': command, 'started_utc': utc()})
                health = wait_ready(server, reg)
                atomic_json(study / 'server_ready.json', {'ready_utc': utc(), 'health': health})
                core.load_registry(study)
                coordinator = subprocess.Popen(coordinator_cmd, cwd=ROOT, env=env, start_new_session=True,
                                               stdout=coordinator_log, stderr=subprocess.STDOUT)
                atomic_json(study / 'coordinator_process.json', {'pid': coordinator.pid,
                    'pgid': coordinator.pid, 'owner_uid': os.getuid(), 'command': coordinator_cmd})
                last_change, prior = time.monotonic(), None
                while coordinator.poll() is None:
                    if server.poll() is not None:
                        raise RuntimeError('Model server exited; stop queue without retry')
                    if time.monotonic() - started > reg['server_limits']['wall_seconds']:
                        raise TimeoutError('Formal server lifetime exhausted')
                    statuses = ledger_status(study)
                    if statuses.get('uncertain', 0) or statuses.get('failed', 0):
                        raise RuntimeError('Uncertain/failed generation; stop without retry')
                    queue_path = study / 'queue_status.json'
                    queue_state = read_json(queue_path) if queue_path.exists() else {}
                    progress = (statuses, queue_state)
                    if progress != prior:
                        last_change, prior = time.monotonic(), progress
                    if time.monotonic() - last_change > 600:
                        raise TimeoutError('No recorded progress for 600 seconds')
                    row = {'utc': utc(), 'elapsed_seconds': time.monotonic() - started,
                           'server_pid': server.pid, 'coordinator_pid': coordinator.pid,
                           'ledger_statuses': statuses, 'queue': queue_state,
                           'seconds_since_progress': time.monotonic() - last_change}
                    atomic_json(study / 'supervisor_status.json', {'status': 'running', **row})
                    with (study / 'supervision.jsonl').open('a') as stream:
                        stream.write(canonical(row) + '\n')
                    time.sleep(30)
                if coordinator.returncode or not (study / 'STUDY_COMPLETED.json').exists():
                    raise RuntimeError('Formal coordinator stopped before completion; no retry')
                core.verify(study, completed=True)
                atomic_json(study / 'supervisor_status.json', {'status': 'complete', 'finished_utc': utc()})
        except BaseException as exc:
            atomic_json(study / 'supervisor_status.json', {'status': 'stopped', 'error_class': type(exc).__name__,
                'finished_utc': utc(), 'no_automatic_replay': True})
            raise
        finally:
            cleanup = {}
            for name, proc in (('coordinator', coordinator), ('server', server)):
                if proc is not None:
                    cleanup[name] = {'pid': proc.pid, 'method': stop_owned_group(proc),
                                     'returncode': proc.returncode}
            atomic_json(study / 'shutdown.json', {'finished_utc': utc(), 'children': cleanup,
                                                'elapsed_seconds': time.monotonic() - started})
    return read_json(study / 'supervisor_status.json')


def main():
    def interrupted(signum, _frame):
        raise RuntimeError(f'Supervisor interrupted by signal {signum}; no replay')
    signal.signal(signal.SIGINT, interrupted)
    signal.signal(signal.SIGTERM, interrupted)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', required=True, type=Path)
    args = parser.parse_args()
    print(canonical(supervise(args.study)), flush=True)


if __name__ == '__main__':
    main()
