#!/usr/bin/env python3
"""Read-only formal progress page. Never controls inference or loads task text."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sqlite3
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import context_extension_reporting as extension_reporting

ROOT = Path(__file__).resolve().parents[1]
PAGE = Path(__file__).with_suffix('.html')
DEFAULT_STUDY = ROOT / 'runs/local_qwen3_formal_v2'


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def snapshot(study, now=None):
    study = Path(study).resolve()
    now = time.time() if now is None else now
    reg = read(study / 'registry.json')
    queue = read(study / 'queue_status.json')
    supervisor = read(study / 'supervisor_status.json')
    launch = read(study / 'launch.json')
    completed = read(study / 'STUDY_COMPLETED.json')
    expected_digest = read(study / 'registry_digest.json').get('digest')
    heartbeat = supervisor.get('utc') or supervisor.get('finished_utc')
    heartbeat_age = max(0, now - datetime.fromisoformat(heartbeat).timestamp()) if heartbeat else None
    rows = []
    frozen = (study / 'all_frozen.json').exists()
    for dataset, methods in reg['arms'].items():
        for method in methods:
            workspace = study / f'{dataset}_{method}'
            result = read(workspace / 'result.json')
            active = queue.get('dataset') == dataset and queue.get('method') == method
            status = result.get('status') or ('interrupted' if (workspace / 'interrupted.json').exists()
                                             else 'running' if active else 'pending')
            protocol = reg['protocols'][dataset]
            item_count = len(list(workspace.glob('learning/epoch_*/item_*/record.json')))
            iteration_count = len(list(workspace.glob('learning/iteration_*/record.json')))
            detail = ''
            if method.startswith('ace'):
                count = len(reg['task_ids'][dataset]['train']) * protocol['ace_epochs']
                detail = f'训练记录 {item_count}/{count}'
            elif method.startswith('mce'):
                detail = f'演化轮次记录 {iteration_count}/{protocol["mce_iterations"]}'
            tests = []
            for split in reg['task_ids'][dataset]['test']:
                path = workspace / ('evaluation_' + split + '.json')
                # No evaluation file is parsed before the global freeze barrier.
                evaluated = read(path) if frozen and path.exists() else {}
                valid = (isinstance(evaluated.get('score'), (float, int))
                         and evaluated.get('count') == len(reg['task_ids'][dataset]['test'][split]))
                tests.append({'split': split, 'complete': bool(valid),
                              'score': evaluated.get('score') if valid else None})
            rows.append({'dataset': dataset, 'method': method, 'status': status,
                         'score': result.get('score'), 'detail': detail, 'tests': tests,
                         'selection_origin': 'inherited_32k' if (workspace / 'inheritance.json').exists() else 'current_study'})
    statuses = {}
    ledger = study / 'usage.sqlite3'
    if ledger.exists():
        with sqlite3.connect(ledger.as_uri() + '?mode=ro', uri=True, timeout=3) as db:
            statuses = dict(db.execute('SELECT status,COUNT(*) FROM requests GROUP BY status'))
    selections = sum(row['status'] == 'complete' for row in rows)
    evaluations = sum(test['complete'] for row in rows for test in row['tests'])
    total_evaluations = sum(len(row['tests']) for row in rows)
    evidence_complete = (completed.get('complete') is True
                         and completed.get('registry_digest') == expected_digest
                         and selections == len(rows) and evaluations == total_evaluations and frozen)
    # A marker or idle worker alone is not evidence of a successfully completed study.
    if supervisor.get('status') == 'stopped' or queue.get('status') == 'stopped':
        state = 'stopped'
    elif evidence_complete and supervisor.get('status') == 'complete':
        state = 'complete'
    elif supervisor.get('status') == 'complete':
        state = 'inconsistent'
    elif heartbeat_age is None or heartbeat_age > 120:
        state = 'stale'
    else:
        state = 'running'
    started = launch.get('started_utc')
    elapsed = max(0, now - datetime.fromisoformat(started).timestamp()) if started else 0
    cumulative = extension_reporting.cumulative_accounting(study, reg) if reg.get('context_extension') else None
    return {'study': study.name, 'updated_utc': datetime.fromtimestamp(now, timezone.utc).isoformat(),
            'state': state, 'selections': selections, 'selection_total': len(rows),
            'evaluations': evaluations, 'evaluation_total': total_evaluations,
            'all_frozen': frozen, 'elapsed_seconds': elapsed, 'heartbeat_age_seconds': heartbeat_age,
            'queue': {key: queue.get(key) for key in ('action', 'dataset', 'method', 'split')},
            'error_class': supervisor.get('error_class') or queue.get('error_class'),
            'ledger': statuses, 'request_cap': reg['provider']['max_requests'], 'rows': rows,
            **({'cumulative_accounting': cumulative} if cumulative else {}),
            'seconds_since_progress': supervisor.get('seconds_since_progress'),
            'cleanup_recorded': (study / 'shutdown.json').exists()}


def serve(study, port):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_GET(self):
            path = self.path.split('?', 1)[0]
            code = 200
            if path == '/':
                body, mime = PAGE.read_bytes(), 'text/html; charset=utf-8'
            elif path == '/status.json':
                try:
                    body = json.dumps(snapshot(study), ensure_ascii=False).encode()
                except Exception as exc:
                    code = 503
                    body = json.dumps({'error': type(exc).__name__}).encode()
                mime = 'application/json; charset=utf-8'
            else:
                code, body, mime = 404, b'Not found', 'text/plain'
            self.send_response(code)
            self.send_header('Content-Type', mime)
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    server.timeout = 1
    deadline = time.monotonic() + 49 * 3600
    print(f'Progress: http://127.0.0.1:{port} (read-only; 49h lifetime)', flush=True)
    try:
        while time.monotonic() < deadline:
            server.handle_request()
    finally:
        server.server_close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, default=DEFAULT_STUDY)
    parser.add_argument('--serve', action='store_true')
    parser.add_argument('--port', type=int, default=8767)
    args = parser.parse_args()
    if args.serve:
        serve(args.study, args.port)
    else:
        print(json.dumps(snapshot(args.study), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
