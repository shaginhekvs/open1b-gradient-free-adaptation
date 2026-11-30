"""Coordinator-only append ledger and bounded trial accounting."""
from pathlib import Path
import datetime,json
ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'research/residual-open1b'
def dump(path,obj):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(obj,indent=2)+'\n')
def event(tid,kind,**extra):
 with (RUN/'ledger.jsonl').open('a') as f:f.write(json.dumps({'timestamp':datetime.datetime.now(datetime.timezone.utc).isoformat(),'trial_id':tid,'event':kind,**extra})+'\n')
def reserve(hypothesis,stage='development',parents=(),**extra):
 state=json.loads((RUN/'state.json').read_text());n=state['last_id']+1
 if state['charged']>=state['max_trials']:raise RuntimeError('Trial budget exhausted')
 if stage!='confirmation' and state['charged']>=state['max_trials']-state['confirmation_reserve']:raise RuntimeError('Confirmation reserve protected')
 tid=f'R{n:03d}';p=RUN/'trials'/tid;p.mkdir()
 dump(p/'hypothesis.json',{'id':tid,'hypothesis':hypothesis,'stage':stage,'parents':list(parents),'optimization_target':'artifact','artifact_version':'1','harness_version':'residual-v1','procedure_version':'1','resource_cap':'local; campaign21600s; no paid resources',**extra})
 event(tid,'reserved',budget_charge=1)
 state.update(charged=state['charged']+1,last_id=n);dump(RUN/'state.tmp',state);(RUN/'state.tmp').replace(RUN/'state.json')
 return tid

def finish(tid,result,decision='verified',diagnosis=None):
 p=RUN/'trials'/tid
 if (p/'decision.json').exists():raise RuntimeError('Immutable trial already complete')
 dump(p/'results.json',result);dump(p/'diagnosis.json',diagnosis or {'observation':decision,'suspected_cause':None,'alternative_explanations':[],'next_test':None})
 dump(p/'decision.json',{'status':decision});event(tid,'completed',decision=decision,evidence=str(p.relative_to(ROOT)))
