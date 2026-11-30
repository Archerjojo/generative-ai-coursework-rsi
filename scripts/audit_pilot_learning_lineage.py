#!/usr/bin/env python3
"""Read-only learning lineage, strict selection and registered train reference audit."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
def read(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def digest(v): return hashlib.sha256(json.dumps(v,ensure_ascii=False,sort_keys=True,allow_nan=False).encode()).hexdigest()

def audit(run):
    from rsi.ace import Playbook
    reg=read(run/'registry.json'); origins=defaultdict(list)
    for line in (run/'server/generations.jsonl').open():
        g=json.loads(line); messages=g['payload']['messages']
        system=messages[0].get('content','')
        if not any(role in system for role in ('ACE Reflector','ACE Curator','MCE meta-agent','MCE base-agent')):continue
        clean=[{**messages[0],'content':system.split('\nLOCAL STUDY CAPABILITY AND EVIDENCE CONTRACT:')[0]},*messages[1:]]
        h=digest({'model':g['payload']['model'],'messages':clean})
        origins[h].append((g,clean))
    rows=[];errors=[]
    for dataset,methods in reg['arms'].items():
        for method in methods:
            if method=='baseline':continue
            w=run/f'{dataset}_{method}'; result=read(w/'result.json') if (w/'result.json').exists() else {}
            row={'arm':w.name,'calls':[],'stages':[]}
            if result.get('status') != 'complete':errors.append(w.name+': incomplete arm')
            for pattern in ('epoch_*/item_*/reflector_*.json','epoch_*/item_*/curator_*.json','iteration_*/meta_call.json','iteration_*/base_call_*.json'):
                for p in sorted((w/'learning').glob(pattern)):
                    call=read(p); candidates=origins.get(call['request_hash'],[])
                    matched=[(g,msg) for g,msg in candidates if g['response']['choices'][0]['message']['content']==call['response']]
                    if not matched:errors.append(str(p.relative_to(ROOT))+': no exact generation origin')
                    row['calls'].append({'path':str(p.relative_to(ROOT)),'sha256':sha(p),'request_hash':call['request_hash'],'generation_ids':[g['request_id'] for g,_ in matched]})
            if method=='ace':
                current=Playbook();best=Playbook(); best_index=0
                best_score=read(w/'learning/baseline/validation.json')['score']
                for epoch in range(1,reg['protocols'][dataset]['ace_epochs']+1):
                    directory=w/f'learning/epoch_{epoch:03}'
                    for p in sorted(directory.glob('item_*/record.json')):
                        record=read(p); before=current.digest
                        if record['before_digest']!=before:errors.append(str(p)+': parent digest')
                        generator=read(p.parent/'generator.json')['rollout']
                        reflector=json.loads(read(p.parent/'reflector_01.json')['response'])
                        tags=generator.get('bullet_feedback',[]); valid={b.id for b in current.bullets}
                        labels={t['id']:t for t in tags if isinstance(t,dict) and t.get('id') in valid and t.get('label') in {'helpful','harmful','neutral'}}
                        labels.update({t['id']:t for t in reflector['bullet_feedback']})
                        delta=json.loads(read(p.parent/'curator_01.json')['response'])
                        current=current.apply_feedback(list(labels.values())).apply_delta(delta['operations'])
                        if current.to_dict()!=record['playbook']:errors.append(str(p)+': delta reconstruction')
                        saved=read(p.parent/'playbook.json')
                        if saved['playbook']!=current.to_dict() or saved['playbook_digest']!=current.digest:errors.append(str(p)+': checkpoint')
                        row['stages'].append({'stage':str(p.parent.relative_to(w)),'record_sha256':sha(p),'parent_context_digest':before,'context_digest':current.digest,'train_record_id':generator['_training_evidence']['record_id']})
                    if not (directory/'validation.json').exists():continue
                    score=read(directory/'validation.json')['score']
                    if score>best_score:best,best_score,best_index=current,score,epoch
                if result and (result['artifact']['playbook']!=best.to_dict() or result['score']!=best_score or result['best_epoch']!=best_index):errors.append(w.name+': strict ACE selection')
                for p in (w/'learning').glob('**/playbook.json'):
                    value=read(p); book=Playbook.from_dict(value['playbook'])
                    if value['playbook_digest']!=book.digest or (p.parent/'playbook.md').read_text()!=book.render():errors.append(str(p)+': materialized playbook')
                if read(w/'learning/best/playbook.json')['playbook']!=best.to_dict():errors.append(w.name+': best ACE checkpoint')
                row['selected_stage']=best_index;row['selected_score']=best_score
            else:
                best_files={};best_index=0;best_skill=None;history=[]
                best_score=read(w/'learning/baseline/val.json')['score']
                for p in sorted((w/'learning').glob('iteration_*/record.json')):
                    record=read(p); d=p.parent; meta=read(d/'meta_call.json')
                    matches=origins.get(meta['request_hash'],[])
                    if not matches: errors.append(str(p)+': meta origin absent');continue
                    user=json.loads(matches[0][1][1]['content'])
                    if user['history']!=history or user['prior_best_files']!=best_files:errors.append(str(p)+': full meta history')
                    if record['prior_context_digest']!=digest(best_files) or record['prior_best_iteration']!=best_index:errors.append(str(p)+': MCE parent digest')
                    skill=json.loads(meta['response'])['skill']
                    if skill!=record['skill']:errors.append(str(p)+': skill origin')
                    base=read(d/'base_call_001.json');matches=origins.get(base['request_hash'],[])
                    if not matches:errors.append(str(p)+': base origin absent');continue
                    user=json.loads(matches[0][1][1]['content']); roll=read(d/'prior_rollout/train.json')
                    if user['skill']!=skill or user['prior_best_files']!=best_files or user['training_rollouts']!=roll['rollouts']:errors.append(str(p)+': base inputs')
                    files=dict(best_files)
                    for q in sorted(d.glob('base_call_*.json')):
                        a=json.loads(read(q)['response'])
                        if 'files' in a:files=a['files'];break
                        if a.get('action')=='write':files[a['path']]=a['content']
                        elif a.get('action')=='delete':files.pop(a['path'])
                        elif a.get('action')=='finish':break
                    bundle=read(d/'bundle.json')
                    if files!=record['files'] or files!=bundle['files'] or skill!=bundle['skill'] or digest(files)!=record['context_digest']:errors.append(str(p)+': context origin')
                    row['stages'].append({'stage':d.name,'record_sha256':sha(p),'parent_context_digest':record['prior_context_digest'],'context_digest':record['context_digest'],'meta_history_count':len(history),'train_record_ids':[r['_training_evidence']['record_id'] for r in roll['rollouts']],'train_score':record['train_score'],'val_score':record['val_score']})
                    if record['val_score']>best_score:best_files,best_skill,best_index,best_score=files,skill,record['iteration'],record['val_score']
                    history.append(record)
                if result and (result['artifact']['files']!=best_files or result['artifact']['skill']!=best_skill or result['score']!=best_score or result['best_iteration']!=best_index):errors.append(w.name+': strict MCE selection')
                for p in (w/'learning').glob('**/bundle.json'):
                    value=read(p)
                    if digest(value['files'])!=value['context_digest']:errors.append(str(p)+': bundle digest')
                    if value['skill'] is not None and (p.parent/'SKILL.md').read_text()!=value['skill']:errors.append(str(p)+': materialized skill')
                    for name,text in value['files'].items():
                        if (p.parent/'context'/name).read_text()!=text:errors.append(str(p)+': materialized context')
                selected=read(w/'learning/best/bundle.json')
                if selected['files']!=best_files or selected['skill']!=best_skill:errors.append(w.name+': best MCE checkpoint')
                row['selected_stage']=best_index;row['selected_score']=best_score
            rows.append(row)
    return {'as_of_utc':datetime.now(timezone.utc).isoformat(),'registry_digest':read(run/'registry_digest.json')['digest'],'passed':not errors,'errors':errors,'arms':rows,'scope':'Learner generations, artifacts and train evidence only; dev aggregate scalars for fixed selection.'}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    report=audit(a.run.resolve());a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps({'passed':report['passed'],'errors':report['errors'],'calls':sum(len(r['calls']) for r in report['arms'])}))
