"""One declared follow-up: protocol reminder and actual bounded learner parsers."""
import json
from pathlib import Path
import sys
import hashlib
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'),str(ROOT/'scripts')]
from rsi.io import atomic_json, read_json, canonical, digest
from rsi.runner import implementation_hashes
from rsi.ace import ACELearner, ACEConfig, Playbook
from rsi.mce import MCELearner, MCEConfig, ContextArtifact
from rsi.local_runner import make_local_client
from validate_local_remediation import fixed_inputs, engineering_experiment, RUN, PROTOCOL


def main():
    out=RUN/'followup'
    out.mkdir(exist_ok=False)
    atomic_json(out/'registry.json',{
        'identity':'remediation-followup-v1','source_hashes':implementation_hashes(),
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'previous_failed_attempt_retained':'../initial_attempt_failed.json',
        'max_followups_after_this':0,'max_total_server_requests':32,'max_seconds':1200,
        'final_test_allowed':False,'formal_run_allowed':False,
        'changes':['Clarify step numbers are not bullet IDs; empty playbook requires empty feedback.',
                   'Use actual ACE bounded schema correction (max2), rather than failing at first schema error.',
                   'Evidence-interface probe has one explicit reminder, checked by actual access trace.'],
        'cases':['required evidence page','ACE reflect/curate all3train','MCE base3train'],
        'positive_gain_required':False})
    _,base,raw,_=fixed_inputs()
    client=make_local_client(RUN/'provider.json',PROTOCOL)
    exp=engineering_experiment(raw,client,out/'learning',protocol={'max_run_seconds':1200})
    exp.workspace.mkdir(parents=True)
    views=[exp._training_view(r) for r in raw]
    cases=[]
    def save():
        atomic_json(out/'results.json',{'cases':cases,'all_pass':len(cases)==5 and all(v['passed'] for v in cases),
          'ledger_cumulative':client.ledger.summary(),'formal_ready':False,'final_test_accessed':False})
    # This check is intentionally explicit and excluded from method scores.
    marker=views[0]['_training_evidence']['record_id']
    action={'tool':'read_training_evidence','record_id':marker,'field':'observation','step':0,'offset':0,'length':256}
    messages=[{'role':'system','content':'You are the ACE Reflector. EVIDENCE INTERFACE TEST. '
       'You must execute the requested read BEFORE returning a result. Your FIRST response MUST be the exact tool JSON given in required_first_action. '
       'Return {"verified":true} ONLY AFTER a user message with training_evidence_result has been received.'},
       {'role':'user','content':canonical({'training_rollout':views[0],'required_first_action':action})}]
    try:
        response=exp.completion(model=exp.model,messages=messages)
        if not getattr(exp,'_evidence_reads_used',0):
            messages.extend([{'role':'assistant','content':response},{'role':'user','content':
               'No read has occurred. That result is rejected. Return ONLY this read action now: '+canonical(action)}])
            response=exp.completion(model=exp.model,messages=messages)
        assert getattr(exp,'_evidence_reads_used',0)>0 and json.loads(response).get('verified') is True
        cases.append({'case':'real_model_page_read','passed':True})
    except Exception as exc:
        cases.append({'case':'real_model_page_read','passed':False,'error':type(exc).__name__})
    save()
    learner=ACELearner(ACEConfig(model=exp.model,max_reflection_attempts=2,max_curator_attempts=2,
        max_llm_calls=20,max_playbook_bytes=12000),exp.completion,None,None,out/'ace')
    for raw_row,view in zip(raw,views):
        path=out/'ace'/raw_row['id'];path.mkdir(parents=True)
        try:
            reflection=learner._reflection(path,'appworld: offline context learning.',view,Playbook())
            candidate=learner._update(path,'appworld: offline context learning.',view,reflection,Playbook())
            atomic_json(path/'checked_artifact.json',{'reflection':reflection,'playbook':candidate.to_dict()})
            cases.append({'case':'ace:'+raw_row['id'],'passed':True})
        except Exception as exc:
            cases.append({'case':'ace:'+raw_row['id'],'passed':False,'error':type(exc).__name__})
        save()
    mce=MCELearner(MCEConfig(meta_model=exp.model,base_model=exp.model,max_base_steps=4,
        max_llm_calls=8,max_artifact_bytes=12000),exp.completion,None,out/'mce')
    trace=[]
    try:
        from rsi.io import read_json
        skill=json.loads(base[1]['content'])['skill']
        path=out/'mce';path.mkdir(exist_ok=True)
        candidate=mce._engineer(path,skill,ContextArtifact({},12000),views,
            'appworld: offline context learning.',trace)
        assert candidate.files
        atomic_json(path/'checked_artifact.json',{'files':dict(candidate.files),'trace':trace})
        cases.append({'case':'mce_base','passed':True})
    except Exception as exc:
        cases.append({'case':'mce_base','passed':False,'error':type(exc).__name__,'trace':trace})
    save()
    print(canonical({'cases':cases,'cumulative_requests':client.ledger.summary()['requests']}))


if __name__=='__main__':
    main()
