#!/usr/bin/env python3
"""Archive interrupted transport attempts, then replay the same locked study.

Dry-run by default. Never sends requests, edits a checkpoint or changes a
protocol. Existing outcomes stay in the archived workspace and the shared
request ledger is preserved. The default --apply requires an exited coordinator; live archival is explicit and verifies that only unrelated selection writers remain.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3

ROOT = Path(__file__).resolve().parents[1]
FINAL_POST_PROBE_POLICY = 'final_bounded_replay_after_network_probe_20261124'
FINAL_POST_PROBE_ARMS = {'finer:ace', 'finer:ace_rewrite'}


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def active_processes(root: Path) -> list[int]:
    active = []
    for process in Path('/proc').glob('[0-9]*'):
        try:
            if int(process.name) == os.getpid() or (process / 'cwd').resolve() != root.resolve():
                continue
            args = (process / 'cmdline').read_bytes().decode(errors='replace').split('\0')
            if any(Path(arg).name in {'run_study.py', 'diagnose_cli.py'} for arg in args):
                active.append(int(process.name))
        except (OSError, ValueError):
            continue
    return active


def verify_final_post_probe_evidence(root: Path, only: str | None) -> None:
    if only not in FINAL_POST_PROBE_ARMS:
        raise ValueError('Final post-probe replay is restricted to the two incomplete FiNER arms')
    probe_path = root / 'runs/diagnostics/network_probe_20261124.json'
    if not probe_path.exists():
        raise ValueError('Final post-probe replay requires the saved six-request diagnostic')
    probe = read(probe_path)
    rows = probe.get('probes', [])
    if (probe.get('endpoint') != 'https://vibeai.tech/v1'
            or probe.get('requested_model') != 'gpt-5.6-sol'
            or probe.get('result_counts') != {'complete': 6, 'failed': 0}
            or len(rows) != 6
            or any(row.get('status') != 'complete' or row.get('cache_hit') for row in rows)
            or not any(row.get('name') == 'large_32k' for row in rows)
            or not any(row.get('name') == 'long_generation_512cap'
                       and row.get('usage', {}).get('completion_tokens', 0) >= 500 for row in rows)):
        raise ValueError('Saved network diagnostic does not meet the registered 6/6 evidence condition')
    amendments_path = root / 'runs/OPERATIONAL_AMENDMENTS.json'
    amendments = read(amendments_path).get('amendments', []) if amendments_path.exists() else []
    if not any(row.get('id') == FINAL_POST_PROBE_POLICY for row in amendments):
        raise ValueError('Final post-probe replay requires its operational amendment to be recorded first')


def plan(root: Path, only: str | None = None, *, final_post_probe: bool = False) -> list[dict]:
    if final_post_probe:
        verify_final_post_probe_evidence(root, only)
    registry = read(root / 'runs/FORMAL_REGISTRY.json')
    diagnostics = [json.loads(line) for line in (root / 'runs/provider_diagnostics.jsonl').read_text().splitlines() if line.strip()]
    candidates = []
    for dataset, methods in registry['arms'].items():
        for method in methods:
            selection = f'{dataset}:{method}'
            if only is not None and selection != only:
                continue
            workspace = root / 'runs' / f'formal_{dataset}_{method}'
            if not (workspace / 'result.json').exists() and not (workspace / 'interrupted.json').exists():
                continue
            result = read(workspace / 'result.json') if (workspace / 'result.json').exists() else {'status': 'interrupted'}
            if result.get('status') == 'complete':
                continue
            if (workspace / 'frozen.json').exists() or list(workspace.glob('evaluation_test*.json')):
                raise ValueError('Cannot replay a frozen or tested arm')
            records = [(p, read(p)) for p in workspace.glob('learning/**/record.json')]
            failures = [(p, r) for p, r in records if r.get('status') in {'failed', 'stopped'}]
            if not failures or any(r.get('error') != 'ProviderError' for _, r in failures):
                raise ValueError('Interrupted arm requires diagnosis beyond transport replay: ' + workspace.name)
            purpose = f'{dataset}:{method}:{workspace.name}:learning_and_validation'
            relevant = [r for r in diagnostics if r.get('purpose') == purpose and str(r.get('detail', '')).startswith('Transport failure (')]
            if not relevant:
                raise ValueError('No controlled transport evidence for ' + workspace.name)
            previous = read(workspace / 'recovery.json') if (workspace / 'recovery.json').exists() else {}
            replay_count = previous.get('transport_replay_count', 0)
            final_replay = (final_post_probe and selection in FINAL_POST_PROBE_ARMS
                            and replay_count == 2
                            and previous.get('post_probe_replay_count', 0) == 0)
            if replay_count >= 2 and not final_replay:
                raise ValueError('Bounded transport replays exhausted: ' + workspace.name)
            if final_post_probe and not final_replay:
                raise ValueError('Final post-probe replay applies only once at the exhausted boundary: ' + workspace.name)
            candidates.append({'workspace': str(workspace.relative_to(root)),
                               'selection': selection,
                               'failed_records': [str(p.relative_to(workspace)) for p, _ in failures],
                               'transport_diagnostics': len(relevant),
                               'prior_replay_count': replay_count,
                               'final_post_probe_replay': final_replay})
    if only is not None and not candidates:
        raise ValueError('No eligible interrupted transport attempt for selected arm: ' + only)
    return candidates


def verify_other_selections_only(root: Path, processes: list[int], candidates: list[dict]) -> None:
    """Allow a completed arm's archival while another arm still selects.

    A coordinator's saved terminal log proves it already collected the failed
    outcome. Its in-memory failure keeps its global test barrier closed.
    """
    targets = {(root / row['workspace']).resolve() for row in candidates}
    for pid in processes:
        args = (Path('/proc') / str(pid) / 'cmdline').read_bytes().decode().split('\0')
        if any(Path(arg).name == 'diagnose_cli.py' for arg in args):
            if 'run' not in args or '--workspace' not in args:
                raise ValueError('Freeze or evaluation processes prevent live archival')
            workspace = Path(args[args.index('--workspace') + 1]).resolve()
            if workspace in targets:
                raise ValueError('A target arm still has an active writer')
    log = root / 'runs/study_revision2.log'
    collected = [json.loads(line) for line in log.read_text().splitlines() if line.startswith('{')]
    for row in candidates:
        name = Path(row['workspace']).name
        if not any(f"formal_{r.get('dataset')}_{r.get('method')}" == name
                   and r.get('action') == 'run' and (r.get('status') == 'interrupted' or r.get('exit_code', 0) != 0) for r in collected):
            raise ValueError('Coordinator has not yet collected the failed arm')


def recover(root: Path, *, apply: bool, allow_other_selections: bool = False,
            only: str | None = None, final_post_probe: bool = False) -> dict:
    processes = active_processes(root)
    candidates = plan(root, only=only, final_post_probe=final_post_probe)
    result = {'dry_run': not apply, 'active_study_pids': processes, 'only': only,
              'final_post_probe': final_post_probe,
              'candidates': candidates}
    if not apply:
        return result
    if processes and not allow_other_selections:
        raise ValueError('Wait for the existing coordinator and selection processes to exit')
    if processes:
        verify_other_selections_only(root, processes, candidates)
    from rsi.runner import implementation_hashes
    from rsi.io import digest
    registry = read(root / 'runs/FORMAL_REGISTRY.json')
    if implementation_hashes() != registry['implementation_hashes']:
        raise ValueError('Locked implementation changed')
    timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    destination = root / 'runs/attempts' / ('revision2_transport_' + timestamp)
    destination.mkdir(parents=True, exist_ok=False)
    ledger = root / 'runs/relay_usage.sqlite3'
    backup = root / 'runs/diagnostics' / ('ledger_before_transport_replay_' + timestamp + '.sqlite3')
    with sqlite3.connect(ledger.as_uri() + '?mode=ro', uri=True) as source, sqlite3.connect(backup) as target:
        if source.execute('SELECT reason FROM holds WHERE id=1').fetchone():
            raise ValueError('Ledger hold requires separate reconciliation')
        if not allow_other_selections and source.execute("SELECT count(*) FROM requests WHERE status='reserved'").fetchone()[0]:
            raise ValueError('Outstanding requests require diagnosis')
        source.backup(target)
        statuses = dict(source.execute('SELECT status,count(*) FROM requests GROUP BY status'))
    for row in candidates:
        workspace = root / row['workspace']
        archive = destination / workspace.name
        previous = read(workspace / 'recovery.json') if (workspace / 'recovery.json').exists() else {}
        manifest = {str(p.relative_to(workspace)): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in sorted(workspace.rglob('*')) if p.is_file()}
        workspace.rename(archive)
        workspace.mkdir()
        # Only complete raw AppWorld episodes can be reused by their existing
        # task/context/protocol digest. No learner stage or outcome is copied.
        if (archive / 'episodes').is_dir():
            shutil.copytree(archive / 'episodes', workspace / 'episodes')
        paths = previous.get('attempt_paths', []) + [str(archive.relative_to(root))]
        recovery = {**previous, 'attempt_paths': list(dict.fromkeys(paths)),
                    'transport_replay_count': row['prior_replay_count'] + 1,
                    'last_transport_replay_utc': timestamp,
                    'same_locked_source_protocol_provider': True,
                    'learner_checkpoints_copied': False,
                    'complete_raw_episodes_reused': (workspace / 'episodes').is_dir(),
                    'all_prior_requests_retained': True,
                    'reused_request_cache_not_independent_replication': True}
        if row.get('final_post_probe_replay'):
            recovery.update({'post_probe_replay_count': previous.get('post_probe_replay_count', 0) + 1,
                             'last_recovery_policy': FINAL_POST_PROBE_POLICY})
        write(workspace / 'recovery.json', recovery)
        row.update(archived_workspace=str(archive.relative_to(root)), archived_file_sha256=manifest)
    result.update(registry_digest=digest(registry), ledger_statuses_before=statuses,
                  ledger_backup=str(backup.relative_to(root)), request_rows_modified=False,
                  science_or_provider_config_modified=False, other_selection_processes_allowed=allow_other_selections)
    write(root / 'runs/diagnostics' / ('transport_replay_' + timestamp + '.json'), result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true')
    parser.add_argument('--allow-other-selections', action='store_true',
                        help='Only archive terminal arms already collected by an active coordinator; reject target writers and evaluation')
    parser.add_argument('--only', choices=[f'{dataset}:{method}'
                        for dataset, methods in {'finer': ('baseline', 'ace', 'mce', 'ace_no_reflection', 'ace_rewrite', 'mce_fixed_skill'),
                                                 'appworld': ('baseline', 'ace', 'mce', 'mce_fixed_skill')}.items()
                        for method in methods],
                        help='Plan/archive only this preregistered arm; still enforce its replay limit')
    parser.add_argument('--final-post-probe', action='store_true',
                        help='Allow one registered final archive replay for a specified exhausted FiNER arm after verified 6/6 diagnostics')
    args = parser.parse_args()
    output = recover(ROOT, apply=args.apply, allow_other_selections=args.allow_other_selections,
                     only=args.only, final_post_probe=args.final_post_probe)
    # Archive manifest hashes are stored locally; keep interactive output small.
    for row in output['candidates']:
        row.pop('archived_file_sha256', None)
    print(json.dumps(output, ensure_ascii=False, indent=2))
