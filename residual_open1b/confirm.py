"""Frozen final-only measurement and adjusted conjunctive claim gates."""
import hashlib,json
from pathlib import Path
import mlx.core as mx
import numpy as np
from residual_open1b.campaign import RUN,ROOT,dump,finish
from residual_open1b.data import load
from residual_open1b.model import load_base
from residual_open1b.evaluate import run,ci
from residual_open1b.selection import ALPHA,FORMAL_CENTRAL_CONFIDENCE,readout_summary,loss_guard
from residual_open1b.head_runner import evaluate_folder

def rows(folder,task):return [json.loads(x) for x in (Path(folder)/f'{task}-final.jsonl').read_text().splitlines()]
def check(f):
 for rel,h in f['hashes'].items():
  if hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()!=h:raise ValueError('Final frozen input/source drift:'+rel)
 st=(RUN/'upstream-source/model.safetensors').stat();assert st.st_size==f['checkpoint_stat']['size'] and st.st_mtime_ns==f['checkpoint_stat']['mtime_ns']
def retention(a,b,y):
 aa={r['id']:r for r in a};bb={r['id']:r for r in b};x=np.array(['error' not in aa[t['id']] and aa[t['id']]['prediction']==t['gold'] for t in y]);z=np.array(['error' not in bb[t['id']] and bb[t['id']]['prediction']==t['gold'] for t in y]);return {'control_correct':int(z.sum()),'retained':int((x&z).sum()),'forgotten':int((~x&z).sum()),'newly_correct':int((x&~z).sum()),'conditional_retention':float(x[z].mean()) if z.any() else None}
def contrast(a,b,truth):return {'descriptive95':ci(a,b,truth,confidence=.95),'formal':ci(a,b,truth,confidence=FORMAL_CENTRAL_CONFIDENCE)}
def lower(v):return v['formal']['ci'][0]
def main():
 f=json.loads((RUN/'final-freeze.json').read_text());check(f);m,tok=load_base();result={};dirs={};state_dirs={}
 for name,c in f['conditions'].items():
  if c['type']=='cpu_reference':continue
  from residual_open1b.row_program import reset_rows,apply_rows,load_program
  reset_rows(m)
  tid=c['trial'];folder=RUN/'trials'/tid/'observations';dirs[name]=str(folder)
  if c['type'] in ['forward','row_forward']:
   if c['type']=='row_forward':
    program=load_program(c['row_program_path']);apply_rows(m,program);dump(RUN/'trials'/tid/'row-program-binding.json',{'path':c['row_program_path'],'sha256':hashlib.sha256(Path(c['row_program_path']).read_bytes()).hexdigest(),'applied_before_head_row_extraction':True})
   rr={t:run(m,tok,c['artifact'],t,'final',folder,ensemble=c.get('ensemble',False)) for t in ['arc','memory','updates']};state_dirs[name]=str(folder);dump(RUN/'trials'/tid/'artifact.json',c['artifact']);rr['readout_summary']=readout_summary(folder/'memory-final.states.npz')
  elif c['type']=='head':
   w=np.load(c['weight_path']);r=evaluate_folder(dirs['native'],w,c['alpha'],name,folder,splits=('final',),weight_path=c['weight_path']);rr={t:v['final'] for t,v in r.items()};state_dirs[name]=dirs['native'];rr['readout_summary']=result['native']['readout_summary'];dump(RUN/'trials'/tid/'artifact.json',c)
  else:raise ValueError(c['type'])
  result[name]=rr;check(f);finish(tid,rr,'verified',{'observation':'Frozen final measurement, not automatic promotion','suspected_cause':None,'alternative_explanations':[],'next_test':'predeclared adjusted gates and independent arithmetic audit'});dump(RUN/'final-measurements.json',{'conditions':result,'dirs':dirs,'state_dirs':state_dirs});print(json.dumps({'condition':name,'trial':tid,'scores':{t:v['accuracy'] for t,v in rr.items() if t!='readout_summary'}}),flush=True);mx.clear_cache()
 comparisons={};ret={};guards={};gates={}
 for name,c in f['conditions'].items():
  if c['type']=='cpu_reference':continue
  comparisons[name]={};ret[name]={}
  tasks=['memory','updates'] if c['type']=='head' else ['arc','memory','updates']
  for task in tasks:
   truth=load(task,'final','evaluator');a=rows(dirs[name],task);comparisons[name][task]={}
   bases=['native','ensemble','naive_residual','naive_physical','physical_onepass','residual_uniform','head_random','head_shuffle']
   for base in bases:
    if base in result and task in result[base]:comparisons[name][task][base]=contrast(a,rows(dirs[base],task),truth)
   ret[name][task]=retention(a,rows(dirs['native'],task),truth)
  rr=result[name];state=rr['readout_summary'];base=result['native']['readout_summary'];z=np.load(Path(state_dirs[name])/'memory-final.states.npz',allow_pickle=False);expected=[r['id'] for r in load('memory','final')];complete=(z['ids'].tolist()==expected and np.isfinite(z['readout']).all() and state['cases']==len(expected));finite=bool(complete and all(rr[t]['unanswered']==0 for t in tasks))
  for task in tasks:
   st=np.load(Path(state_dirs[name])/f'{task}-final.states.npz',allow_pickle=False);expected_ids=[r['id'] for r in load(task,'final')]
   finite=bool(finite and st['ids'].tolist()==expected_ids and all(np.isfinite(st[k]).all() for k in ['states','anchors','readout']) and st['readout'].shape==(len(expected_ids),2048))
  varratio=state['across_case_variance']/max(base['across_case_variance'],1e-30);rankratio=state['effective_rank']/max(base['effective_rank'],1e-30);noncollapsed=bool(varratio>=.1 and rankratio>=.1)
  eligible=bool(c.get('development_eligible',False));kind=c.get('kind');claim=False;details={}
  if kind in ['residual','physical_step','direct_weight']:
   gg=loss_guard(rows(dirs[name],'memory'),rows(dirs['native'],'memory'),load('memory','final','evaluator'));guards[name]=gg;cc=comparisons[name];work=sum(rr[t]['token_layer_applications'] for t in ['arc','memory']);controlwork=sum(result['ensemble'][t]['token_layer_applications'] for t in ['arc','memory']);details={'arc_vs_native_lower':lower(cc['arc']['native']),'arc_vs_ensemble_lower':lower(cc['arc']['ensemble']),'memory_vs_native_lower':lower(cc['memory']['native']),'nominal_work_le_ensemble':work<=controlwork,'memory_pair_loss_guard':gg['passed_5pp_guard']};claim=eligible and finite and noncollapsed and details['arc_vs_native_lower']>0 and details['arc_vs_ensemble_lower']>0 and details['memory_vs_native_lower']>-.05 and gg['passed_5pp_guard'] and work<=controlwork
  elif kind=='head':
   gg=loss_guard(rows(dirs[name],'updates'),rows(dirs['native'],'updates'),load('updates','final','evaluator'));guards[name]=gg;cc=comparisons[name];details={'memory_lower_vs_'+b:lower(cc['memory'][b]) for b in ['native','head_random','head_shuffle']};details['updates_vs_native_lower']=lower(cc['updates']['native']);details['update_pair_loss_guard']=gg['passed_5pp_guard'];claim=eligible and finite and noncollapsed and all(details['memory_lower_vs_'+b]>0 for b in ['native','head_random','head_shuffle']) and details['updates_vs_native_lower']>-.05 and gg['passed_5pp_guard']
  gates[name]={'kind':kind,'development_eligible':eligible,'finite_complete_saved_observations':finite,'noncollapsed_normalized_readout':noncollapsed,'readout_variance_ratio_vs_native':varratio,'readout_effective_rank_ratio_vs_native':rankratio,'adjusted_conjunction_claim_passed':bool(claim),'details':details,'alpha_per_claim':ALPHA,'formal_central_confidence':FORMAL_CENTRAL_CONFIDENCE}
 final={'conditions':result,'dirs':dirs,'state_dirs':state_dirs,'comparisons':comparisons,'retention':ret,'NI_pair_loss_guards':guards,'gates':gates,'inference_scope':'one model execution per frozencondition/finalcase; headusesimmutablefreshnativefeatures; no postfinal adaptation','statistical_scope':'MAX3IUTconjunctionclaimsBonferroni, bootstrapapproximate;CPguardindependentexchangeablepairmodelqualifiedforstrata; descriptive95separate'};dump(RUN/'final-results.json',final);check(f);print(json.dumps({'gates':gates},indent=2))
if __name__=='__main__':main()
