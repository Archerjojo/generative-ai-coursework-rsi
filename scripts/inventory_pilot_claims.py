#!/usr/bin/env python3
"""Inventory generated learning text only; no model calls or held-out data reads."""
from __future__ import annotations
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def inventory(run, dataset):
    grouped = defaultdict(list)
    objects, empty = [], []
    for method in ('ace', 'mce'):
        work = run / f'{dataset}_{method}'
        selected = read(work/'result.json') if (work/'result.json').exists() else {}
        best = selected.get('best_epoch' if method == 'ace' else 'best_iteration', 0)

        def add(path, pointer, text, stage, status, kind):
            if not isinstance(text, str) or not text.strip():
                return
            obj = {'path': str(path.relative_to(ROOT)), 'sha256': sha(path), 'pointer': pointer,
                   'stage': stage, 'selection_status': status, 'kind': kind,
                   'text_sha256': hashlib.sha256(text.encode()).hexdigest()}
            objects.append(obj)
            # Sentence boundaries follow punctuation+space. Decimal points and
            # API names contain no such boundary. All non-heading lines remain.
            for lineno, line in enumerate(text.splitlines(), 1):
                if not line.strip() or line.lstrip().startswith('#'):
                    continue
                # Numeric outlines and bold section labels carry no factual
                # proposition; their associated following bullet text does.
                if re.fullmatch(r'\s*\d+\.\s*\*\*[^*]+\*\*:\s*', line):
                    continue
                line = re.sub(r'^\s*\d+\.\s+', '', line)
                chunks = re.split(r'(?<=[.!?])\s+(?=[A-Z])', line.strip())
                for chunk in chunks:
                    claim = re.sub(r'^\s*[-*]\s+', '', chunk).strip()
                    if claim:
                        grouped[(method, kind, claim)].append({**obj, 'text_line': lineno})

        if method == 'ace':
            for path in sorted((work/'learning').glob('epoch_*/item_*/reflector_*.json')):
                response = json.loads(read(path)['response'])
                stage = str(path.parent.relative_to(work/'learning'))
                add(path, '/response/analysis', response.get('analysis', ''), stage, 'training_diagnostic', 'reflection')
                for i, text in enumerate(response.get('lessons', [])):
                    add(path, f'/response/lessons/{i}', text, stage, 'training_diagnostic', 'lesson')
            for path in sorted((work/'learning').glob('epoch_*/item_*/curator_*.json')):
                response = json.loads(read(path)['response'])
                stage = str(path.parent.relative_to(work/'learning'))
                for i, operation in enumerate(response.get('operations', [])):
                    if 'content' in operation:
                        add(path, f'/response/operations/{i}/content', operation['content'], stage, 'delta_proposal', 'playbook')
            for path in sorted((work/'learning').glob('**/playbook.json')):
                value = read(path)
                bullets = value['playbook']['bullets']
                stage = str(path.parent.relative_to(work/'learning'))
                match = re.match(r'epoch_(\d+)$', stage)
                status = ('selected' if stage == 'best' or (match and int(match[1]) == best)
                          else 'empty-baseline' if stage == 'baseline'
                          else 'rejected' if match else 'intermediate')
                if not bullets:
                    empty.append({'path': str(path.relative_to(ROOT)), 'sha256': sha(path), 'status': status})
                for i, bullet in enumerate(bullets):
                    add(path, f'/playbook/bullets/{i}/content', bullet['content'], stage, status, 'playbook')
            for i, bullet in enumerate(selected.get('artifact', {}).get('playbook', {}).get('bullets', [])):
                add(work/'result.json', f'/artifact/playbook/bullets/{i}/content', bullet['content'], 'result', 'selected', 'playbook')
        else:
            for path in sorted((work/'learning').glob('iteration_*/meta_call.json')):
                val = json.loads(read(path)['response'])
                add(path, '/response/skill', val.get('skill', ''), path.parent.name, 'skill_proposal', 'skill')
            for path in sorted((work/'learning').glob('iteration_*/base_call_*.json')):
                val = json.loads(read(path)['response'])
                if val.get('action') == 'write':
                    add(path, '/response/content', val.get('content', ''), path.parent.name, 'context_proposal', 'context')
                for key, text in val.get('files', {}).items():
                    add(path, '/response/files/'+key.replace('~','~0').replace('/','~1'), text, path.parent.name, 'context_proposal', 'context')
            for path in sorted((work/'learning').glob('**/bundle.json')):
                val = read(path)
                stage = path.parent.name
                match = re.fullmatch(r'iteration_(\d+)', stage)
                status = ('selected' if stage == 'best' or (match and int(match[1]) == best)
                          else 'empty-baseline' if stage == 'baseline' else 'rejected')
                if not val.get('files'):
                    empty.append({'path': str(path.relative_to(ROOT)), 'sha256': sha(path), 'status': status})
                add(path, '/skill', val.get('skill'), stage, status, 'skill')
                for key, text in val.get('files', {}).items():
                    add(path, '/files/'+key.replace('~','~0').replace('/','~1'), text, stage, status, 'context')
            for kind, text in [('skill',selected.get('artifact',{}).get('skill'))]:
                add(work/'result.json', '/artifact/skill', text, 'result', 'selected', kind)
            for key, text in selected.get('artifact',{}).get('files',{}).items():
                add(work/'result.json', '/artifact/files/'+key.replace('~','~0').replace('/','~1'), text, 'result', 'selected', 'context')
    claims = []
    for index, ((method, kind, claim), locations) in enumerate(grouped.items(),1):
        claims.append({'claim_id': f'{dataset}_{index:03}', 'dataset':dataset, 'method':method,
                       'kind':kind, 'claim':claim, 'locations':locations,
                       'assessment':'pending', 'sources':[], 'explanation':'',
                       'validity_impact':'none_method_error'})
    return {'dataset':dataset, 'registry_digest':read(run/'registry_digest.json')['digest'],
            'claims':claims,'text_objects':objects,'empty_artifacts':empty,
            'coverage_note':'All non-heading text in reflection/lesson/delta/playbook/skill/context candidates. Identical claims deduplicated by method and kind; all source locations retained. Pointers under response refer to decoded JSON string.'}


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path);p.add_argument('dataset',choices=['finer','appworld']);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(); report=inventory(a.run.resolve(),a.dataset)
    a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'claims':len(report['claims']),'text_objects':len(report['text_objects'])}))
