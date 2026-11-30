"""Offline exact-template capacity of the unintegrated feedback candidate."""
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from critical_feedback_view import protect_training_rollouts, guard_messages, CriticalFeedbackOverflow, byte_size


def main():
    from transformers import AutoTokenizer
    pilot = ROOT / 'runs/local_qwen3_pilot_v3'
    generations = [json.loads(line) for line in (pilot / 'server/generations.jsonl').open()]
    payload = next(row['payload'] for row in generations
        if row['payload']['messages'][0]['content'].startswith('You are the MCE base-agent')
        and json.loads(row['payload']['messages'][1]['content']).get('task', '').startswith('appworld:'))
    messages = payload['messages'][:2]
    envelope = json.loads(messages[1]['content'])
    local_path = next((pilot / 'appworld_mce/raw_training').glob('*.json'))
    local = json.loads(local_path.read_text())
    old_prior = ROOT / 'runs/formal_appworld_mce/learning/iteration_001/prior_rollout/train.json'
    wanted = {(row['id'], row['context_digest']) for row in json.loads(old_prior.read_text())['rollouts']}
    historical_sources = []
    for path in sorted((ROOT / 'runs/formal_appworld_mce/episodes/train').glob('*.json')):
        row = json.loads(path.read_text())
        if (row['id'], row['context_digest']) in wanted:
            historical_sources.append((path, row))
    assert len(historical_sources) == 6
    # Historical episodes predate the explicit split field. Tagging is permitted
    # here only because membership is verified against the saved TRAIN rollout.
    historical = [{**row, 'split': 'train'} for path, row in historical_sources]
    tokenizer = AutoTokenizer.from_pretrained('/home/linjiasu/work/models/Qwen3-14B',
        local_files_only=True, trust_remote_code=False)
    def count_tokens(value):
        return len(tokenizer.apply_chat_template(value, tokenize=True,
            add_generation_prompt=True, enable_thinking=False))
    bundle = json.loads((pilot / 'appworld_mce/learning/iteration_001/bundle.json').read_text())
    base_call = json.loads((pilot / 'appworld_mce/learning/iteration_001/base_call_001.json').read_text())['response']
    results = []
    for name, rows in [('local_v3_three', local), ('historical_training_six_capacity_only', historical)]:
        for cap in (128, 256):
            views = protect_training_rollouts(rows, max_bytes=200000, observation_bytes_per_step=cap)
            for context_name, files in [('empty', {}), ('actual_v3_candidate', bundle['files']),
                    ('representative_12KB_text_not_worst_case', {'rules.md': ('Verify app documentation and task constraints.\n' * 300)[:12000]})]:
                content = {**envelope, 'training_rollouts': views, 'prior_best_files': files}
                first = [messages[0], {'role': 'user', 'content': json.dumps(content, ensure_ascii=False, sort_keys=True)}]
                for stage, full in [('first_call', first), ('after_actual_write_reply', first + [
                        {'role': 'assistant', 'content': base_call},
                        {'role': 'user', 'content': '{"written": "rules.md"}'}])]:
                    tokens = count_tokens(full)
                    try:
                        guard = guard_messages(full, count_tokens)
                        passed, overflow = True, None
                    except CriticalFeedbackOverflow as exc:
                        guard = None
                        passed, overflow = False, {'required': exc.required, 'available': exc.available}
                    results.append({'sample': name, 'count': len(rows), 'observation_bytes_per_step': cap,
                        'feedback_bytes': byte_size(views), 'context': context_name,
                        'context_utf8_bytes': sum(len(text.encode()) for text in files.values()),
                        'stage': stage, 'prompt_tokens': tokens, 'output_reserve_tokens': 4096,
                        'dialogue_reserve_tokens': 4096, 'fits_with_reserves': passed,
                        'guard': guard, 'overflow': overflow})
    sources = [local_path, old_prior, pilot / 'server/generations.jsonl'] + [p for p, _ in historical_sources]
    report = {'kind': 'offline_unintegrated_candidate_capacity', 'no_generation': True,
        'no_final_test_read': True, 'model_revision': '40c069824f4251a91eefaf281ebe4c544efd3e18',
        'source_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        'results': results, 'formal_ready': False,
        'limitations': ['Historical training samples only measure capacity, not local model performance.',
            'Observation excerpts may still omit necessary evidence; no evidence read tool implemented.',
            'Actual v3 skill and one write reply do not bound all future histories or generated skills.',
            'Representative 12KB text is not a tokenizer worst case.',
            'Candidate is not integrated or semantically validated; v3 is preserved without replay.']}
    target = ROOT / 'reports/critical_feedback_candidate_capacity_20261124.json'
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'output': str(target), 'checks': len(results),
        'fit': sum(r['fits_with_reserves'] for r in results),
        'overflow': sum(not r['fits_with_reserves'] for r in results)}))


if __name__ == '__main__':
    main()
