"""Descriptive extraction of saved loop diagnostics; no inference or formal claim.

Actual reads require root's post-completion authorization. Self-test uses only
invented state arrays/diagnostics and never reads final data or results.
"""
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
RUN=ROOT/'research/residual-open1b'
MATCHES=(('residual','naive_residual'),('physical','naive_physical'))
FIELDS=('mean_token_l2','rms','feature_variance','mean_last_token_cosine_previous','relative_change_previous')

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read_json(path):return json.loads(Path(path).read_text())
def distribution(values):
 a=np.asarray(values,dtype=float);good=a[np.isfinite(a)]
 return {'n':len(a),'finite_n':len(good),'mean':float(good.mean()) if len(good) else None,'median':float(np.median(good)) if len(good) else None,'minimum':float(good.min()) if len(good) else None,'maximum':float(good.max()) if len(good) else None}
def extract(rr,states,state_ids):
 assert [r['id'] for r in rr if 'error' not in r]==list(state_ids),'Saved states do not match successful records'
 a=np.asarray(states,dtype=np.float64);assert a.ndim==3 and a.shape[0]==len(state_ids) and a.shape[2]==2048 and np.isfinite(a).all()
 diag={r['id']:([] if 'error' in r else r.get('diagnostics',{}).get('pass_statistics',[])) for r in rr};steps=[];checked_cosines=[]
 for j in range(a.shape[1]):
  present=[s[j] for s in diag.values() if len(s)>j];row={'step_index':j+1,'records_total':len(rr),'records_with_this_diagnostic':len(present),'diagnostic_coverage_complete':len(present)==len(rr),'finite_flag_true_n':sum(s.get('finite') is True for s in present),'finite_flag_true_fraction_of_all_cases':sum(s.get('finite') is True for s in present)/len(rr),'diagnostic_aggregates':{key:distribution([s[key] for s in present if key in s]) for key in FIELDS}}
  x=a[:,j,:];row['saved_last_token_rms']=distribution(np.sqrt(np.square(x).mean(1)))
  if j:
   old=a[:,j-1,:];cos=np.einsum('ij,ij->i',x,old)/np.maximum(np.linalg.norm(x,axis=1)*np.linalg.norm(old,axis=1),1e-30);rel=np.linalg.norm(x-old,axis=1)/np.maximum(np.linalg.norm(old,axis=1),1e-30)
   row['independently_derived_last_token_cosine']=distribution(cos);row['independently_derived_last_token_relative_change']=distribution(rel)
   for i,record_id in enumerate(state_ids):
    if len(diag[record_id])>j and 'mean_last_token_cosine_previous' in diag[record_id][j]:
     difference=abs(float(cos[i])-diag[record_id][j]['mean_last_token_cosine_previous']);assert difference<1e-8,'Saved diagnostic cosine differs from states';checked_cosines.append(difference)
  steps.append(row)
 return {'records':len(rr),'unanswered':sum('error' in r for r in rr),'saved_successful_states':len(state_ids),'capture_steps_observed':a.shape[1],'steps':steps,'cosine_recalculation_cases':len(checked_cosines),'cosine_max_abs_recalculation_error':max(checked_cosines,default=0.)}

def summarize():
 audit=read_json(RUN/'independent-final-audit.json');assert audit['arithmetic_matches'] and audit['status']=='passed','Require passed independent raw audit first'
 result=read_json(RUN/'final-results.json');freeze=read_json(RUN/'final-freeze.json');assert digest(RUN/'final-freeze.json')==audit['freeze_sha256']
 conditions={};inputs={};comparisons={}
 for candidate,control in MATCHES:
  assert candidate in freeze['conditions'] and control in freeze['conditions']
  ca=freeze['conditions'][candidate]['artifact'];co=freeze['conditions'][control]['artifact'];assert all(ca[k]==co[k] for k in ['start','end','passes']),'Control window/depth mismatch'
  for name in [candidate,control]:
   if name in conditions:continue
   folder=Path(result['dirs'][name]);conditions[name]={}
   for task in ['arc','memory','updates']:
    path=folder/f'{task}-final.jsonl';rr=[json.loads(s) for s in path.read_text().splitlines()];state=path.with_suffix('.states.npz')
    with np.load(state,allow_pickle=False) as z:extracted=extract(rr,z['states'],z['ids'].tolist())
    extracted['task_accuracy']=result['conditions'][name][task]['accuracy'];extracted['both_pair_accuracy']=result['conditions'][name][task]['pair_accuracy'];extracted['native_retention']=audit['recomputed']['retention'][name][task];conditions[name][task]=extracted
    inputs[str(path.relative_to(ROOT))]=digest(path);inputs[str(state.relative_to(ROOT))]=digest(state)
   summary=audit['recomputed']['conditions'][name]['readout_summary'];gate=audit['recomputed']['gates'][name];conditions[name]['common_output_readout']={'moments':summary,'variance_ratio_vs_native':gate['readout_variance_ratio_vs_native'],'effective_rank_ratio_vs_native':gate['readout_effective_rank_ratio_vs_native'],'operational_input_distinction_passed':gate['noncollapsed_normalized_readout'],'scope':'Across cases, final-normalized last-token readout. Separate from per-case within-feature variance in pass diagnostics.'}
  comparisons[candidate+'_vs_'+control]={'window':[ca['start'],ca['end']],'passes':ca['passes'],'nominal_layers_each':24+(ca['end']-ca['start'])*(ca['passes']-1),'task_accuracy_difference':{t:conditions[candidate][t]['task_accuracy']-conditions[control][t]['task_accuracy'] for t in ['arc','memory','updates']},'interpretation':'Matched window/depth/work, different update operators. Descriptive point differences; no additional adjusted claim.'}
 for rel in ['final-results.json','independent-final-audit.json','final-freeze.json']:inputs[str((RUN/rel).relative_to(ROOT))]=digest(RUN/rel)
 out={'status':'descriptive_posthoc_summary_of_preregistered_measurements','conditions':conditions,'matched_comparisons':comparisons,'metric_scope':{'mean_token_l2_and_rms':'Per-case raw window state over captured last up-to-eight sequence positions; summarize the recorded per-case values. Means of case RMS values are not a pooled/global RMS.','feature_variance':'Within-case across-hidden-coordinate variance over captured positions, not between-input information retention.','mean_last_token_cosine_previous':'Adjacent saved window steps at the final sequence position; independently recomputed from raw saved last-token states.','relative_change_previous':'Recorded Frobenius change over captured last up-to-eight positions; independent last-token-only change is separately labeled.','saved_last_token_rms':'Independently derived over2048coordinates at one final sequence position only.','finite_flags':'Finite captured positions and saved states, not a proof that every activation in the model is finite. Missing diagnostics/errors are not treated as finite successes.','common_output_readout':'Across-case variance and effective rank are operational input distinction checks on comparable final output representations.'},'interpretation_limits':['High successive cosine or small update alone can describe an input-independent attractor; consult accuracy, conditional retention and input distinction together.','An operational variance/rank guard is not proof of semantic memory preservation or interpretable neurons/circuits.','Residual and physical-step operators have different nonlinear computation and nominal integration geometry.','No global contraction, asymptotic convergence, monotonic depth improvement or persistent cross-request memory claim.','No new inference, candidate tuning or acceptance promotion was performed; point summaries are descriptive and do not create a fourth formal claim.'],'source_hashes':inputs,'generator_sha256':digest(Path(__file__))}
 (RUN/'loop-dynamics-summary.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({'status':out['status'],'conditions':list(conditions),'new_inference':False,'cosine_checks':sum(conditions[n][t]['cosine_recalculation_cases'] for n in conditions for t in ['arc','memory','updates'])}))

def selftest():
 state=np.zeros((2,2,2048),np.float32);state[:,0,0]=1;state[:,1,1]=1;rr=[]
 for i in range(2):rr.append({'id':str(i),'diagnostics':{'pass_statistics':[{'finite':True,'rms':.5,'mean_token_l2':1.,'feature_variance':.2},{'finite':True,'rms':.7,'mean_token_l2':1.,'feature_variance':.3,'mean_last_token_cosine_previous':0.,'relative_change_previous':math.sqrt(2)}]}})
 out=extract(rr,state,['0','1']);assert out['cosine_recalculation_cases']==2 and out['cosine_max_abs_recalculation_error']==0 and out['steps'][1]['independently_derived_last_token_cosine']['mean']==0
 error=rr[:1]+[rr[1]|{'error':'invented'}];missing=extract(error,state[:1],['0']);assert not missing['steps'][0]['diagnostic_coverage_complete'] and missing['steps'][0]['finite_flag_true_fraction_of_all_cases']==.5
 result={'passed':True,'final_data_or_outputs_read':False,'model_calls':0,'checks':['Adjacent last-token cosine recomputation','Diagnostic distribution aggregation','Missing/error diagnostics do not inflate finite coverage'],'generator_sha256':digest(Path(__file__))};(RUN/'loop-dynamics-selftest.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))

if __name__=='__main__':
 p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True);g.add_argument('--self-test',action='store_true');g.add_argument('--authorize-final-read',action='store_true');a=p.parse_args()
 selftest() if a.self_test else summarize()
