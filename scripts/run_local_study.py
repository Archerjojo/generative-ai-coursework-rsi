#!/usr/bin/env python3
"""Bounded serial coordinator for scripts/local_study.py only.

Ten complete selections, one all-arm freeze, fourteen final evaluations, then
an independent completed verification. Never replay failed or abandoned work.
"""
from __future__ import annotations

import argparse
import fcntl
import os
import signal
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
import local_study as core
from rsi.io import atomic_json, canonical, digest, read_json


def jobs(reg):
    return [(dataset, method) for dataset, methods in reg['arms'].items() for method in methods]


def preflight(study, reg):
    """Inspect every existing arm before any child can generate."""
    for dataset, method in jobs(reg):
        workspace = study / (dataset + '_' + method)
        if workspace.exists():
            core.validate_selection(study, reg, dataset, method)
        marker = study / 'coordinator_attempts' / (dataset + '_' + method + '_select.json')
        if marker.exists() and not (workspace / 'result.json').exists():
            raise ValueError('An abandoned selection cannot be automatically replayed')
        for split in reg['task_ids'][dataset]['test']:
            name = dataset + '_' + method + '_evaluate_' + split
            marker = study / 'coordinator_attempts' / (name + '.json')
            target = workspace / ('evaluation_' + split + '.json')
            if marker.exists() and not target.exists():
                raise ValueError('An abandoned final evaluation cannot be automatically replayed')
            if target.exists():
                core.all_frozen(study, reg)
                core.evaluation_valid(study, reg, dataset, method, split, read_json(target))


def execute(study, reg, action, dataset=None, method=None, split=None):
    # Recheck immutable files before every child, including offline operations.
    core.load_registry(study)
    name = '_'.join(str(v) for v in (dataset, method, action, split) if v is not None)
    marker = study / 'coordinator_attempts' / (name + '.json')
    reusable = False
    if action == 'select':
        workspace = study / (dataset + '_' + method)
        if (workspace / 'result.json').exists():
            core.validate_selection(study, reg, dataset, method)
            reusable = True
        elif workspace.exists():
            raise ValueError('An incomplete selection cannot be replayed')
    elif action == 'evaluate':
        core.all_frozen(study, reg)
        workspace = study / (dataset + '_' + method)
        saved = workspace / ('evaluation_' + split + '.json')
        if saved.exists():
            core.evaluation_valid(study, reg, dataset, method, split, read_json(saved))
            reusable = True
    if action in {'select', 'evaluate'} and marker.exists() and not reusable:
        raise RuntimeError('Prior model job exists: automatic replay is blocked')
    if reusable:
        return {'action': action, 'dataset': dataset, 'method': method, 'split': split,
                'exit_code': 0, 'reused': True}
    if action in {'select', 'evaluate'}:
        atomic_json(marker, {'action': action, 'dataset': dataset, 'method': method,
                            'split': split, 'registry_digest': digest(reg), 'started_epoch': time.time()})
    # Every formal command revalidates memberships for BOTH datasets, including
    # FiNER-only selection and global freeze/verify. All need AppWorld installed.
    interpreter = ROOT / '.venv-appworld' / 'bin/python'
    seconds = int(reg['protocols'][dataset]['max_run_seconds']) + 120 if dataset else 300
    # Foreground timeout keeps each worker in the coordinator's process group.
    # The outer supervisor can therefore interrupt the whole owned tree.
    command = ['timeout', '--foreground', '--signal=INT', '--kill-after=30s', str(seconds) + 's', str(interpreter),
               str(ROOT / 'scripts/local_study.py'), action, '--study', str(study)]
    if dataset: command += ['--dataset', dataset, '--method', method]
    if split: command += ['--split', split]
    if action == 'verify': command += ['--completed']
    log_path = study / 'coordinator_logs' / (name + '.log')
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    atomic_json(study / 'queue_status.json', {'status': 'running', 'action': action,
        'dataset': dataset, 'method': method, 'split': split, 'command': command, 'started_epoch': time.time()})
    with log_path.open('a') as log:
        completed = subprocess.run(command, cwd=ROOT, env={**os.environ, 'PYTHONPATH': str(ROOT / 'src')},
                                   stdout=log, stderr=subprocess.STDOUT)
    event = {'action': action, 'dataset': dataset, 'method': method, 'split': split,
             'exit_code': completed.returncode, 'elapsed_seconds': time.monotonic() - started, 'log': str(log_path)}
    with (study / 'coordinator_events.jsonl').open('a') as stream: stream.write(canonical(event) + '\n')
    if completed.returncode:
        atomic_json(study / 'queue_status.json', {'status': 'stopped', **event})
        raise RuntimeError('Local job failed; all further jobs stopped without retry')
    if action == 'select': core.validate_selection(study, reg, dataset, method)
    elif action == 'freeze-all': core.all_frozen(study, reg)
    elif action == 'evaluate':
        core.evaluation_valid(study, reg, dataset, method, split,
            read_json(study / (dataset + '_' + method) / ('evaluation_' + split + '.json')))
    return event


def run_study(study):
    study = Path(study).resolve()
    reg = core.load_registry(study)
    # A separate lock file prevents two coordinators even before the first arm.
    with (study / 'coordinator.lock').open('a') as lock:
        try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError: raise RuntimeError('Another local coordinator holds this study') from None
        try:
            preflight(study, reg)
            for dataset, method in jobs(reg): execute(study, reg, 'select', dataset, method)
            execute(study, reg, 'freeze-all')
            for dataset, method in jobs(reg):
                for split in reg['task_ids'][dataset]['test']:
                    execute(study, reg, 'evaluate', dataset, method, split)
            execute(study, reg, 'verify')
            core.verify(study, completed=True)
            atomic_json(study / 'STUDY_COMPLETED.json', {'complete': True, 'registry_digest': digest(reg),
                'selections': 10, 'final_evaluations': 14, 'finished_epoch': time.time()})
            atomic_json(study / 'queue_status.json', {'status': 'complete', 'finished_epoch': time.time()})
        except Exception as exc:
            current = read_json(study / 'queue_status.json') if (study / 'queue_status.json').exists() else {}
            atomic_json(study / 'queue_status.json', {**current, 'status': 'stopped', 'error_class': type(exc).__name__})
            raise


def main():
    def interrupted(signum, _frame):
        raise RuntimeError(f'Coordinator interrupted by signal {signum}; no replay')
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', required=True, type=Path)
    args = parser.parse_args()
    run_study(args.study)


if __name__ == '__main__': main()
