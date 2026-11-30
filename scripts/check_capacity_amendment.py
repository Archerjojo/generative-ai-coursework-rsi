"""One bounded train-only capacity verification, isolated from all study scores."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import os
import signal
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
from rsi.ace import ACEConfig, ACELearner, Playbook
from rsi.mce import MCEConfig, MCELearner, ContextArtifact
from rsi.io import atomic_json, read_json, digest
from rsi.local_client import LocalClientConfig, LocalChatClient, LocalUsageLedger
from rsi.local_runner import LocalExperiment
from rsi.runner import implementation_hashes
import supervise_local_study as supervisor

PARENT = ROOT / 'runs/local_qwen3_formal_v1a'
INDICES = (8, 25, 31, 38, 39)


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
        'ledger_file': str(out / 'usage.sqlite3'), 'max_requests': 32,
        'cache_namespace': 'capacity-amendment-train-only-v1'})
    atomic_json(out / 'provider.json', asdict(cfg))
    source = implementation_hashes()
    registry = {'kind': 'bounded-capacity-verification-v1', 'implementation_hashes': source,
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'parent_registry_digest': read_json(PARENT / 'registry_digest.json')['digest'],
        'cases': ['ace:' + str(i) for i in INDICES] + ['mce_near_capacity'],
        'max_requests': 32, 'wall_seconds': 1800, 'max_replays': 0,
        'final_test_accessed': False, 'included_in_study_scores': False}
    atomic_json(out / 'registry.json', registry)
    # Tokenize actual current role envelopes, including their local evidence contract.
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_path, local_files_only=True, trust_remote_code=False)
    client = LocalChatClient(cfg, LocalUsageLedger(cfg.ledger_file, cfg.max_requests), tokenizer=tokenizer)
    item_root = PARENT / 'finer_ace/learning/epoch_002'
    views = [read_json(item_root / f'item_{i:05d}/generator.json')['rollout'] for i in INDICES]
    exp = experiment(client, out / 'evidence', views)
    for view in views:
        raw = read_json(PARENT / 'finer_ace/training_evidence' / (view['_training_evidence']['record_id'] + '.json'))
        assert exp._training_view(raw) == view
    reg = {'provider': asdict(cfg), 'server_limits': {'max_requests': 32}}
    supervisor.assert_resources(reg)
    command = supervisor.server_command(out, reg)
    atomic_json(out / 'launch.json', {'owner_uid': os.getuid(), 'command': command,
        'started_utc': datetime.now(timezone.utc).isoformat(), 'max_seconds': 1800})
    cases = []
    def save():
        atomic_json(out / 'result.json', {**registry, 'cases': cases,
            'all_pass': len(cases) == 6 and all(c['passed'] for c in cases),
            'ledger': client.ledger.summary()})
    proc = None
    try:
        with (out / 'server_console.log').open('x') as log:
            proc = subprocess.Popen(command, cwd=ROOT,
                env={**os.environ, 'PYTHONPATH': str(ROOT / 'src')},
                start_new_session=True, stdout=log, stderr=subprocess.STDOUT)
            atomic_json(out / 'server_process.json', {'pid': proc.pid, 'pgid': proc.pid,
                'owner_uid': os.getuid(), 'command': command})
            supervisor.wait_ready(proc, reg)
            learner = ACELearner(ACEConfig(model=cfg.model, max_playbook_bytes=12000,
                max_llm_calls=12), exp.completion, None, None, out / 'ace')
            for i, view in zip(INDICES, views):
                item = item_root / f'item_{i:05d}'
                playbook = Playbook.from_dict(read_json(item / 'record.json')['playbook'])
                import json
                reflection = json.loads(read_json(item / 'reflector_01.json')['response'])
                destination = out / 'ace' / f'item_{i:05d}'
                destination.mkdir(parents=True)
                try:
                    candidate = learner._update(destination, 'finer: offline context learning. Only training feedback is available.',
                                                view, reflection, playbook)
                    cases.append({'case': f'ace:{i}', 'passed': True,
                        'before_bytes': len(playbook.render().encode()),
                        'after_bytes': len(candidate.render().encode()),
                        'changed': candidate.digest != playbook.digest})
                    atomic_json(destination / 'candidate.json', candidate.to_dict())
                except Exception as exc:
                    cases.append({'case': f'ace:{i}', 'passed': False, 'error_class': type(exc).__name__})
                    save()
                    raise
                save()
            # This artificial resource is explicitly a capacity test, never a learned score.
            near = {'rules.md': ('Check authoritative labels and distinguish close financial tags.\n' * 220)[:11500]}
            mce = MCELearner(MCEConfig(meta_model=cfg.model, base_model=cfg.model,
                max_artifact_bytes=12000, max_base_steps=8, max_llm_calls=8),
                exp.completion, None, out / 'mce')
            trace = []
            candidate = mce._engineer(out / 'mce',
                'Analyze authoritative training labels and solver errors. Consolidate duplicated guidance; '
                'preserve useful facts and keep the solver artifact comfortably within the supplied byte limits.',
                ContextArtifact(near, 12000), [views[-1]], 'finer: offline context learning.', trace)
            rendered = candidate.render(views[-1]['query'], max_bytes=12000)
            cases.append({'case': 'mce_near_capacity', 'passed': True,
                'stored_bytes': sum(len(k.encode()) + len(v.encode()) for k, v in candidate.files.items()),
                'rendered_bytes': len(rendered.encode()), 'steps': len(trace)})
            atomic_json(out / 'mce/candidate.json', {'files': dict(candidate.files), 'trace': trace})
            save()
            if implementation_hashes() != source:
                raise RuntimeError('Implementation changed during verification')
    finally:
        if proc is not None:
            method = supervisor.stop_owned_group(proc)
            atomic_json(out / 'shutdown.json', {'pid': proc.pid, 'method': method, 'returncode': proc.returncode})
        save()


if __name__ == '__main__':
    def interrupted(signum, _frame):
        raise RuntimeError(f'Capacity verification interrupted by signal {signum}; no replay')
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    main()
