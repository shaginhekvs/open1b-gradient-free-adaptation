"""Merge the independently admitted original CPU default, without changing gates."""
import ast,hashlib,json
from pathlib import Path
import numpy as np
from residual_open1b.campaign import RUN,ROOT,dump,finish
from residual_open1b.data import load
from residual_open1b.selection import readout_summary
def main():
 freeze=json.loads((RUN/'final-freeze.json').read_text());out=json.loads((RUN/'final-results.json').read_text())
 for rel,h in freeze['hashes'].items():assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==h,rel
 tree=ast.parse((ROOT/'residual_open1b/evaluate.py').read_text());selected=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('validate_records','score','ci')];ns={'np':np};exec(compile(ast.Module(body=selected,type_ignores=[]),'<frozen-evaluator-arithmetic>','exec'),ns)
 for name,c in freeze['conditions'].items():
  if c['type']!='cpu_reference':continue
  folder=RUN/'trials'/c['trial']/'observations';complete=json.loads((folder/'results.json').read_text());assert complete['complete'];rr=json.loads((folder/'measurements.json').read_text());assert set(rr)=={'arc','memory','updates'}
  for task in rr:
   rows=[json.loads(s) for s in (folder/f'{task}-final.jsonl').read_text().splitlines()];truth=load(task,'final','evaluator');recomputed=ns['score'](rows,truth);assert recomputed==rr[task];z=np.load(folder/f'{task}-final.states.npz',allow_pickle=False);assert z['ids'].tolist()==[r['id'] for r in truth] and z['readout'].shape==(len(truth),2048) and np.isfinite(z['readout']).all()
  rr['readout_summary']=readout_summary(folder/'memory-final.states.npz');out['conditions'][name]=rr;out['dirs'][name]=str(folder);out['state_dirs'][name]=str(folder)
  if not (RUN/'trials'/c['trial']/'decision.json').exists():finish(c['trial'],rr,'verified',{'observation':'Original default CPU LSQ reference complete; gates unchanged; descriptive cross-backend reference only','suspected_cause':None,'alternative_explanations':[],'next_test':'Independent raw arithmetic audit'})
  comparisons={}
  for other,v in out['conditions'].items():
   if other==name:continue
   comparisons[other]={}
   for task in ('arc','memory','updates'):
    if task not in v:continue
    a=[json.loads(s) for s in (Path(out['dirs'][other])/f'{task}-final.jsonl').read_text().splitlines()];b=[json.loads(s) for s in (folder/f'{task}-final.jsonl').read_text().splitlines()];comparisons[other][task]=ns['ci'](a,b,load(task,'final','evaluator'))
  out['released_default_reference']={'name':name,'comparisons_descriptive95':comparisons,'scope':'Original source Torch CPU quantized_forward=True, exact admitted hidden probes. Different backend and arithmetic route from BF16 candidates; comparisons do not isolate any edit effect and are not extra formal claims. No adaptation after final outcomes.'}
 dump(RUN/'final-results.json',out);print(json.dumps({'merged_reference':name,'scores':{t:rr[t]['accuracy'] for t in ('arc','memory','updates')}}))
if __name__=='__main__':main()
