#!/usr/bin/env python3
"""One bounded train-only probe of the registered capacity-rejection protocol.

This checks execution and artifact bounds; accepted and rejected updates are
reported separately. No task scores or final-test examples are evaluated.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
from rsi.ace import ACEConfig, ACELearner, Playbook
from rsi.io import atomic_json, read_json, digest
from rsi.local_client import LocalClientConfig, LocalChatClient, LocalUsageLedger
from rsi.local_runner import LocalExperiment
from rsi.runner import implementation_hashes
import local_study
import supervise_local_study as supervisor

PARENT = ROOT / 'runs/local_qwen3_formal_v2'
INDICES = (5, 11)


def experiment(client, workspace, views):
    exp = LocalExperiment.__new__(LocalExperiment)
    exp.protocol = {**read_json(PARENT / 'finer.json'), 'method': 'capacity_verification',
                    'max_run_seconds': 1800}
    exp.workspace, exp.dataset, exp.client = workspace, 'finer', client
    exp.model, exp.context_bytes = client.config.model, 12000
    exp.started, exp.phase, exp._events_lock = time.monotonic(), 'train_capacity_check', threading.Lock()
    from rsi.finer import load_examples
    exp.train = load_examples(ROOT / 'data/finer', 'train', 1)
    exp.train_dicts = lambda: [{'id': row['id']} for row in views]
    return exp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    cfg = LocalClientConfig(**{**read_json(PARENT / 'provider.json'),
        'ledger_file': str(out / 'usage.sqlite3'), 'max_requests': 12,
        'cache_namespace': 'capacity-rejection-train-only-v1'})
    atomic_json(out / 'provider.json', asdict(cfg))
    source = implementation_hashes()
    formal_source = local_study.hashes()
    registry = {'kind': 'bounded-capacity-rejection-verification-v1',
        'implementation_hashes': source, 'source_hashes': formal_source,
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'parent_registry_digest': read_json(PARENT / 'registry_digest.json')['digest'],
        'capacity_policy': 'reject_update',
        'cases': ['ace:' + str(i) for i in INDICES] + ['ace_empty_control', 'ace_rewrite:11'],
        'max_requests': 12, 'wall_seconds': 1800, 'cleanup_grace_seconds': 45, 'max_replays': 0,
        'final_test_accessed': False, 'included_in_study_scores': False,
        'acceptance': 'all callbacks finish; each full update is either accepted within 12000 UTF-8 bytes or explicitly capacity-rejected with original playbook unchanged; this is not model accuracy'}
    atomic_json(out / 'registry.json', registry)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_path, local_files_only=True, trust_remote_code=False)
    client = LocalChatClient(cfg, LocalUsageLedger(cfg.ledger_file, cfg.max_requests), tokenizer=tokenizer)
    item_root = PARENT / 'finer_ace/learning/epoch_002'
    views = [read_json(item_root / f'item_{i:05d}/generator.json')['rollout'] for i in INDICES]
    exp = experiment(client, out / 'evidence', views)
    for view in views:
        raw = read_json(PARENT / 'finer_ace/training_evidence' / (view['_training_evidence']['record_id'] + '.json'))
        if exp._training_view(raw) != view:
            raise ValueError('Training evidence differs from preserved parent')
    reg = {'provider': asdict(cfg), 'server_limits': {'max_requests': 12}}
    supervisor.assert_resources(reg)
    command = supervisor.server_command(out, reg)
    atomic_json(out / 'launch.json', {'owner_uid': os.getuid(), 'command': command,
        'started_utc': datetime.now(timezone.utc).isoformat(), 'max_seconds': 1800,
        'only_project_model_process': True, 'not_codex_app_server': True})
    cases = []
    checks_finished = cleanup_verified = False
    overall_error = None
    def save():
        ledger = client.ledger.summary()
        ledger_complete = (bool(ledger['by_status']) and set(ledger['by_status']) == {'complete'}
                           and ledger.get('halt_reason') is None and ledger.get('missing_usage_requests') == 0)
        atomic_json(out / 'result.json', {**registry, 'cases': cases,
            'all_pass': (checks_finished and cleanup_verified and overall_error is None and ledger_complete
                         and len(cases) == 4 and all(c['passed'] for c in cases)),
            'checks_finished': checks_finished, 'cleanup_verified': cleanup_verified,
            'overall_error_class': overall_error, 'ledger_complete': ledger_complete,
            'accepted_updates': sum(c.get('outcome') == 'accepted' for c in cases),
            'capacity_rejected_updates': sum(c.get('outcome') == 'rejected_capacity' for c in cases),
            'ledger': ledger})
    proc = None
    watchdog = threading.Timer(max(.01, 1800 - (time.monotonic() - exp.started)),
                               lambda: os.kill(os.getpid(), signal.SIGTERM))
    watchdog.daemon = True
    watchdog.start()
    try:
        with (out / 'server_console.log').open('x') as log:
            proc = subprocess.Popen(command, cwd=ROOT,
                env={**os.environ, 'PYTHONPATH': str(ROOT / 'src')},
                start_new_session=True, stdout=log, stderr=subprocess.STDOUT)
            atomic_json(out / 'server_process.json', {'pid': proc.pid, 'pgid': proc.pid,
                'owner_uid': os.getuid(), 'command': command})
            health = supervisor.wait_ready(proc, reg)
            atomic_json(out / 'server_ready.json', health)
            definitions = [('ace:' + str(i), i, False, False) for i in INDICES]
            definitions += [('ace_empty_control', 11, False, True), ('ace_rewrite:11', 11, True, False)]
            for name, index, rewrite, empty in definitions:
                if time.monotonic() - exp.started > 1800:
                    raise TimeoutError('Capacity probe wall limit reached; no replay')
                item = item_root / f'item_{index:05d}'
                playbook = Playbook() if empty else Playbook.from_dict(read_json(item / 'record.json')['playbook'])
                reflection = ({'analysis': 'Compact reusable training guidance only.', 'lessons': [], 'bullet_feedback': []}
                              if empty else json.loads(read_json(item / 'reflector_01.json')['response']))
                view = views[INDICES.index(index)]
                destination = out / name.replace(':', '_')
                destination.mkdir()
                learner = ACELearner(ACEConfig(model=cfg.model, max_playbook_bytes=12000,
                    max_llm_calls=2, whole_rewrite=rewrite, capacity_policy='reject_update'),
                    exp.completion, None, None, destination)
                try:
                    candidate = learner._update(destination, 'finer: offline context learning. Only training feedback is available.',
                                                view, reflection, playbook)
                    outcome = read_json(destination / 'update_outcome.json')
                    status = outcome['outcome']
                    if status not in {'accepted', 'rejected_capacity'}:
                        raise ValueError('Unrecognized update outcome')
                    if empty and status != 'accepted':
                        raise ValueError('Empty-playbook legal-update control was not accepted')
                    unchanged = candidate.to_dict() == playbook.to_dict()
                    if len(candidate.render().encode()) > 12000 or (status == 'rejected_capacity' and not unchanged):
                        raise ValueError('Capacity transaction invariant failed')
                    cases.append({'case': name, 'passed': True, 'outcome': status,
                        'before_bytes': len(playbook.render().encode()),
                        'after_bytes': len(candidate.render().encode()),
                        'unchanged': unchanged, 'logical_calls': learner._calls})
                    atomic_json(destination / 'candidate.json', candidate.to_dict())
                except Exception as exc:
                    cases.append({'case': name, 'passed': False, 'error_class': type(exc).__name__})
                    save()
                    raise
                save()
            if implementation_hashes() != source or local_study.hashes() != formal_source:
                raise RuntimeError('Implementation changed during verification')
            checks_finished = True
    except BaseException as exc:
        overall_error = type(exc).__name__
        raise
    finally:
        watchdog.cancel()
        try:
            if proc is not None:
                method = supervisor.stop_owned_group(proc)
                atomic_json(out / 'shutdown.json', {'pid': proc.pid, 'method': method, 'returncode': proc.returncode})
                supervisor.assert_resources(reg)
                if proc.returncode != 0 or supervisor.group_alive(proc.pid):
                    raise RuntimeError('Owned capacity model service did not exit cleanly')
                cleanup_verified = True
        except BaseException as exc:
            overall_error = overall_error or type(exc).__name__
            raise
        finally:
            save()


if __name__ == '__main__':
    def interrupted(signum, _frame):
        raise RuntimeError(f'Capacity verification interrupted by signal {signum}; no replay')
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    main()
