"""Synthetic execution records; no model, benchmark or running-process access."""
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import time

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import analyze_local_results as analysis
import audit_local_execution as audit
from rsi.training_evidence import TrainingEvidenceStore

SOLVER_SECRET = 'OPAQUE_SOLVER_SENTINEL_验证正文不可解码'
TRAIN_SECRET = 'TRAIN_ONLY_SENTINEL_不可输出'


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(audit.canonical(value) + b'\n')


def fixture(root, *, role=True, cached=False, evidence_followup=False):
    study = root / 'runs/synthetic_execution'
    provider = {'backend': 'local_openai', 'model': 'synthetic', 'model_path': str(root / 'model'),
                'model_revision': 'fixture-revision', 'ledger_file': str(study / 'usage.sqlite3'),
                'context_limit_tokens': 32768, 'max_output_tokens': 4096, 'max_requests': 100,
                'cache_namespace': 'synthetic-formal', 'enable_thinking': False, 'temperature': 0,
                'top_p': 1, 'seed': 42, 'answer_parser': 'strict_nonthinking_v1',
                'generation_protocol': 'suppress_think_tokens_v1'}
    protocol = {'seed': 42, 'ace_epochs': 2, 'max_learning_calls': 10, 'max_evidence_reads_total': 60,
                'max_evidence_reads_per_completion': 6, 'learning_dialogue_reserve_tokens': 4096,
                'evidence_page_bytes': 4096}
    source = b'# synthetic registered source\n'
    reg = {'kind': 'local-qwen3-formal-v2', 'arms': deepcopy(analysis.ARMS), 'provider': provider,
           'protocols': {d: dict(protocol, dataset=d) for d in analysis.ARMS},
           'implementation_hashes': {'src/rsi/fixture.py': hashlib.sha256(source).hexdigest()},
           'server_limits': {'max_requests': 100, 'generation_seconds': 180},
           'task_ids': {'finer': {'train': ['train-a'], 'val': ['val-a'], 'test': {'test': ['test-a']}},
                        'appworld': {'train': ['train-b'], 'val': ['val-b'], 'test': {'test_normal': ['n_1'], 'test_challenge': ['c_1']}}}}
    put(study / 'registry.json', reg)
    put(study / 'registry_digest.json', {'digest': analysis.digest(reg)})
    source_path = study / 'source_snapshot/src/rsi/fixture.py'
    source_path.parent.mkdir(parents=True)
    source_path.write_bytes(source)
    identity = {key: provider[key] for key in ('model', 'model_path', 'model_revision', 'context_limit_tokens',
                                               'max_output_tokens', 'enable_thinking', 'seed', 'generation_protocol', 'max_requests')}
    identity.update(dtype='bfloat16', do_sample=False, max_generation_seconds=180)
    put(study / 'server/server_identity.json', identity)
    method = 'ace' if role else 'baseline'
    workspace = study / ('finer_' + method)
    workspace.mkdir(parents=True, exist_ok=True)
    view = None
    if role:
        store = TrainingEvidenceStore(workspace / 'training_evidence', allowed_task_ids=['train-a'])
        view = store.register({'id': 'train-a', 'split': 'train', 'query': TRAIN_SECRET, 'label': 'Good',
                               'prediction': 'Bad', 'score': 0, 'format_error': False})
        original = [{'role': 'system', 'content': 'You are the ACE Reflector. Synthetic train role.'},
                    {'role': 'user', 'content': json.dumps({'task': 'finer train only', 'training_rollout': view, 'context_constraints': {}}, sort_keys=True)}]
        messages = [{**original[0], 'content': original[0]['content'] + audit.CAPABILITY + '\nsynthetic contract\nTRAINING EVIDENCE ACCESS (exact-core-paged-v1):\n'}, original[1]]
        answer = json.dumps({'analysis': TRAIN_SECRET, 'lessons': [], 'bullet_feedback': []})
    else:
        original = messages = [{'role': 'system', 'content': SOLVER_SECRET}, {'role': 'user', 'content': SOLVER_SECRET}]
        answer = SOLVER_SECRET
    generations = []
    if evidence_followup:
        action = {'tool': 'read_training_evidence', 'record_id': view['_training_evidence']['record_id'],
                  'field': 'query', 'offset': 0, 'length': 4096}
        result = store.read(**{k: v for k, v in action.items() if k != 'tool'})
        put(workspace / 'evidence_access.jsonl', {'request': action, 'result': result})
        first_messages = deepcopy(messages)
        messages = [*messages, {'role': 'assistant', 'content': json.dumps(action)},
                    {'role': 'user', 'content': json.dumps({'training_evidence_result': result})}]
    else:
        first_messages = None
    now = time.time() - 30
    def generation(messages, text, rid):
        payload = {'model': provider['model'], 'messages': messages, 'max_tokens': 4096, 'stream': False,
                   'temperature': 0, 'top_p': 1, 'seed': 42, 'chat_template_kwargs': {'enable_thinking': False},
                   'generation_protocol': provider['generation_protocol']}
        return {'request_id': rid, 'created_at': datetime.fromtimestamp(now, timezone.utc).isoformat(),
                'status': 'complete', 'path': '/v1/chat/completions', 'payload': payload,
                'response': {'id': rid, 'model': provider['model'], 'usage': {'prompt_tokens': 100, 'completion_tokens': 20, 'total_tokens': 120},
                             'choices': [{'index': 0, 'finish_reason': 'stop', 'message': {'role': 'assistant', 'content': text}}]},
                'ended_with_eos': True, 'generation_seconds': 1.0}
    if first_messages is not None:
        generations.append(generation(first_messages, json.dumps(action), 'evidence-generation'))
    generations.append(generation(messages, answer, 'role-generation' if role else 'solver-generation'))
    gen_path = study / 'server/generations.jsonl'
    gen_path.write_bytes(b''.join(audit.canonical(g) + b'\n' for g in generations))
    events = []
    with sqlite3.connect(study / 'usage.sqlite3') as db:
        db.executescript('CREATE TABLE requests (id TEXT,cache_key TEXT,created REAL,status TEXT,charged REAL,reserved REAL,metadata TEXT,response TEXT); CREATE TABLE limits (id INTEGER,budget REAL,currency TEXT,max_requests INTEGER); CREATE TABLE holds (id INTEGER,reason TEXT); CREATE TABLE local_backend (id INTEGER,backend TEXT);')
        db.execute('INSERT INTO limits VALUES (1,1e90,?,100)', ('CNY',))
        db.execute('INSERT INTO local_backend VALUES (1,?)', ('local_openai',))
        for i, g in enumerate(generations):
            meta = {key: provider[key] for key in ('backend', 'model_path', 'model_revision', 'context_limit_tokens', 'enable_thinking', 'generation_protocol')}
            meta.update(purpose=f'finer:{method}:finer_{method}:learning_and_validation', requested_model=provider['model'], max_tokens=4096, prompt_tokens_checked=100)
            response = {**meta, 'actual_model': provider['model'], 'usage': g['response']['usage'], 'provider_request_id': g['request_id'],
                        'finish_reason': 'stop', 'seconds': 1.1, 'output_usable': True, 'parser_error': None,
                        'think_open_count': 0, 'think_close_count': 0, 'raw_output_sha256': hashlib.sha256(g['response']['choices'][0]['message']['content'].encode()).hexdigest(),
                        'answer_parser': provider['answer_parser'], 'pricing_status': 'local_no_api_charge', 'accounted_cost': 0}
            parsed = audit._server_row(audit.canonical(g))
            key = audit._cache_key(parsed, provider, 'finer', reg['protocols']['finer'])
            db.execute('INSERT INTO requests VALUES (?,?,?,?,?,?,?,?)', (f'ledger-{i}', key, now, 'complete', 0, 0, json.dumps(meta), json.dumps({'text': SOLVER_SECRET, 'metadata': response})))
            events.append({'purpose': meta['purpose'], 'phase': 'learning_and_validation', 'epoch_time': now + 2,
                           'cache_hit': False, 'usage': g['response']['usage'], 'actual_model': provider['model'],
                           'elapsed_seconds': 1.2, 'seconds': 1.1, 'request_digest': analysis.digest({'model': provider['model'], 'messages': g['payload']['messages']})})
    if cached:
        events.append({**events[-1], 'cache_hit': True, 'epoch_time': now + 3, 'elapsed_seconds': .001})
    (workspace / 'completion_events.jsonl').write_bytes(b''.join(audit.canonical(e) + b'\n' for e in events))
    if role:
        put(workspace / 'learning/epoch_001/item_00000/reflector_01.json', {'request_hash': audit.learner_digest({'model': provider['model'], 'messages': original}), 'response': answer})
        put(workspace / 'learning/calls.json', {'llm_calls': 1, 'generator_calls': 1})
        put(workspace / 'learning/epoch_001/item_00000/record.json', {'status': 'complete'})
    return study, reg, workspace, gen_path


def failure_codes(report):
    return {row['code'] for row in report['failures']}


def test_train_role_and_evidence_followup_have_exact_sources_without_text_output(tmp_path):
    study, _, _, _ = fixture(tmp_path, cached=True, evidence_followup=True)
    report = audit.audit(study, root=tmp_path)
    assert report['observed_consistent'] and not report['pending'] and not report['passed']
    assert report['server']['complete_records'] == 2
    arm = next(a for a in report['arms'] if a['method'] == 'ace' and a['dataset'] == 'finer')
    assert arm['events'] == 3 and arm['cache_hits'] == 1 and arm['logical_learner_calls'] == 1
    assert arm['saved_role_responses'][0]['evidence_followup_count'] == 1
    assert TRAIN_SECRET not in json.dumps(report, ensure_ascii=False)
    assert SOLVER_SECRET not in json.dumps(report, ensure_ascii=False)
    assert TRAIN_SECRET not in audit.markdown(report)


def test_solver_messages_and_answers_are_never_json_decoded(tmp_path, monkeypatch):
    study, _, _, _ = fixture(tmp_path, role=False)
    original = audit.load
    def guarded(raw):
        assert SOLVER_SECRET not in (raw.decode() if isinstance(raw, bytes) else raw)
        return original(raw)
    monkeypatch.setattr(audit, 'load', guarded)
    report = audit.audit(study, root=tmp_path)
    assert report['observed_consistent'] and not report['failures']


@pytest.mark.parametrize('mutation, expected', [
    ('usage', 'ledger_generation_metadata_mismatch'),
    ('cache_key', 'ledger_generation_cache_key_mismatch'),
    ('uncertain', 'noncomplete_ledger_request'),
    ('hold', 'ledger_limits_failed'),
    ('missing_role', 'saved_role_origin_or_train_source_mismatch'),
    ('tampered_train', 'saved_role_origin_or_train_source_mismatch'),
    ('budget', 'learner_call_budget_or_saved_count_mismatch'),
    ('event_usage', 'completion_event_source_mismatch'),
    ('duplicate_event', 'uncached_completion_event_bijection'),
    ('eos', 'invalid_generation_record'),
])
def test_tampering_or_accounting_failure_is_not_a_consistent_draft(tmp_path, mutation, expected):
    study, _, workspace, gen_path = fixture(tmp_path)
    with sqlite3.connect(study / 'usage.sqlite3') as db:
        if mutation == 'usage':
            db.execute("UPDATE requests SET response=json_set(response,'$.metadata.usage.total_tokens',999)")
        elif mutation == 'cache_key':
            db.execute('UPDATE requests SET cache_key=?', ('0' * 64,))
        elif mutation == 'uncertain':
            db.execute("UPDATE requests SET status='uncertain'")
        elif mutation == 'hold':
            db.execute("INSERT INTO holds VALUES (1,'synthetic hold')")
    if mutation == 'missing_role':
        path = workspace / 'learning/epoch_001/item_00000/reflector_01.json'
        row = json.loads(path.read_bytes()); row['response'] = 'tampered'; put(path, row)
    elif mutation == 'tampered_train':
        path = next((workspace / 'training_evidence').glob('*.json'))
        row = json.loads(path.read_bytes()); row['label'] = 'wrong'; put(path, row)
    elif mutation == 'budget':
        put(workspace / 'learning/calls.json', {'llm_calls': 99, 'generator_calls': 1})
    elif mutation == 'event_usage':
        path = workspace / 'completion_events.jsonl'
        row = json.loads(path.read_bytes()); row['usage']['total_tokens'] = 999; put(path, row)
    elif mutation == 'duplicate_event':
        path = workspace / 'completion_events.jsonl'; path.write_bytes(path.read_bytes() * 2)
    elif mutation == 'eos':
        row = json.loads(gen_path.read_bytes()); row['ended_with_eos'] = False; put(gen_path, row)
    report = audit.audit(study, root=tmp_path)
    assert not report['observed_consistent'] and expected in failure_codes(report)
    assert not report['passed']


def test_partial_log_and_reserved_request_are_pending_not_final_pass(tmp_path):
    study, _, _, gen_path = fixture(tmp_path)
    with gen_path.open('ab') as stream:
        stream.write(b'{"incomplete":')
    with sqlite3.connect(study / 'usage.sqlite3') as db:
        row = db.execute('SELECT * FROM requests').fetchone()
        db.execute('INSERT INTO requests VALUES (?,?,?,?,?,?,?,?)', ('reserved', 'pending-key', time.time(), 'reserved', 0, 0, row[6], None))
    report = audit.audit(study, root=tmp_path)
    assert report['observed_consistent'] and not report['passed']
    assert {'reserved_request', 'partial_append_tail'} <= {r['code'] for r in report['pending']}


def test_final_rejects_missing_marker_before_server_or_role_reads(tmp_path, monkeypatch):
    study, _, _, gen_path = fixture(tmp_path)
    gen_path.write_bytes(b'not valid JSON\n')
    monkeypatch.setattr(analysis, '_verify_completed', lambda _: pytest.fail('Marker must be checked first'))
    with pytest.raises(analysis.AnalysisError, match='STUDY_COMPLETED'):
        audit.audit(study, final=True, root=tmp_path)


def test_final_requires_official_verifier_and_refuses_pending(tmp_path, monkeypatch):
    study, reg, _, gen_path = fixture(tmp_path)
    put(study / 'STUDY_COMPLETED.json', {'complete': True, 'registry_digest': analysis.digest(reg),
                                       'selections': 10, 'final_evaluations': 14, 'finished_epoch': 1})
    calls = []
    monkeypatch.setattr(analysis, '_verify_completed', lambda path: calls.append(path) or {'valid': True, 'registry_digest': analysis.digest(reg), 'completed': True})
    report = audit.audit(study, final=True, root=tmp_path)
    assert calls == [study] and report['passed'] and report['status'] == 'final_verified'
    with gen_path.open('ab') as stream:
        stream.write(b'{')
    report = audit.audit(study, final=True, root=tmp_path)
    assert not report['passed'] and 'final_audit_has_pending_evidence' in failure_codes(report)


def test_saved_symlink_is_refused(tmp_path):
    study, _, workspace, _ = fixture(tmp_path)
    path = workspace / 'learning/epoch_001/item_00000/reflector_01.json'
    moved = workspace / 'saved.json'; path.rename(moved); path.symlink_to(moved)
    with pytest.raises(audit.AuditError, match='Symlink'):
        audit.audit(study, root=tmp_path)


def final_gate(study, reg, monkeypatch):
    # Isolate the new audit AFTER the existing official-completion gate.
    put(study / 'STUDY_COMPLETED.json', {'complete': True, 'registry_digest': analysis.digest(reg),
        'selections': 10, 'final_evaluations': 14, 'finished_epoch': 1})
    monkeypatch.setattr(analysis, '_verify_completed', lambda _: {
        'valid': True, 'registry_digest': analysis.digest(reg), 'completed': True})


@pytest.mark.parametrize('distinct_time', [False, True])
def test_cached_event_duplicate_requires_distinct_logical_event_time(tmp_path, monkeypatch, distinct_time):
    study, reg, workspace, _ = fixture(tmp_path, cached=True)
    final_gate(study, reg, monkeypatch)
    path = workspace / 'completion_events.jsonl'
    event = json.loads(path.read_bytes().splitlines()[-1])
    if distinct_time:
        event['epoch_time'] += .25
    with path.open('ab') as stream:
        stream.write(audit.canonical(event) + b'\n')
    report = audit.audit(study, final=True, root=tmp_path)
    assert report['passed'] is distinct_time
    assert ('duplicate_completion_event' in failure_codes(report)) is (not distinct_time)


def mce_fixture(root):
    """A real-shaped saved MCE role with an empty selected context/skill."""
    study, reg, workspace, gen_path = fixture(root)
    moved = study / 'finer_mce'
    workspace.rename(moved)
    saved_path = moved / 'learning/epoch_001/item_00000/reflector_01.json'
    saved = json.loads(saved_path.read_bytes())
    saved_path.unlink()
    generation = json.loads(gen_path.read_bytes())
    generation['payload']['messages'][0]['content'] = generation['payload']['messages'][0]['content'].replace(
        'You are the ACE Reflector', 'You are the MCE meta-agent', 1)
    put(gen_path, generation)
    row = audit._server_row(audit.canonical(generation))
    saved['request_hash'] = row['learner_request_hash']
    saved_path = moved / 'learning/iteration_001/meta_call.json'
    put(saved_path, saved)
    put(moved / 'learning/calls.json', {'attempted_calls': 1})
    put(moved / 'result.json', {'status': 'complete', 'artifact': {'kind': 'mce', 'files': {}, 'skill': None}})
    purpose = 'finer:mce:finer_mce:learning_and_validation'
    with sqlite3.connect(study / 'usage.sqlite3') as db:
        stored = db.execute('SELECT metadata,response FROM requests').fetchone()
        meta, response = json.loads(stored[0]), json.loads(stored[1])
        meta['purpose'] = purpose
        response['metadata']['purpose'] = purpose
        db.execute('UPDATE requests SET cache_key=?,metadata=?,response=?', (
            audit._cache_key(row, reg['provider'], 'finer', reg['protocols']['finer']), json.dumps(meta), json.dumps(response)))
    event_path = moved / 'completion_events.jsonl'
    event = json.loads(event_path.read_bytes())
    event.update(purpose=purpose, request_digest=row['request_digest'])
    put(event_path, event)
    return study, reg, moved, gen_path, saved_path


def test_completed_mce_empty_selection_still_has_verified_learning_sources(tmp_path, monkeypatch):
    study, reg, _, _, _ = mce_fixture(tmp_path)
    final_gate(study, reg, monkeypatch)
    report = audit.audit(study, final=True, root=tmp_path)
    assert report['passed'] and report['saved_roles']['MCE meta-agent'] == 1


def test_completed_learner_cannot_pass_with_entire_role_provenance_erased(tmp_path, monkeypatch):
    study, reg, workspace, gen_path, saved_path = mce_fixture(tmp_path)
    final_gate(study, reg, monkeypatch)
    saved_path.unlink()
    (workspace / 'learning/calls.json').unlink()
    gen_path.unlink()
    (workspace / 'completion_events.jsonl').unlink()
    with sqlite3.connect(study / 'usage.sqlite3') as db:
        db.execute('DELETE FROM requests')
    report = audit.audit(study, final=True, root=tmp_path)
    assert not report['passed'] and report['status'] == 'final_rejected'
    assert {'completed_learner_role_evidence_missing', 'completed_learner_counts_missing'} <= failure_codes(report)
