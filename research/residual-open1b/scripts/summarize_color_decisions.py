"""Pure-CPU descriptive colour-decision accounting, never model selection.

--self-test touches only invented Python rows. Actual final evidence requires
explicit root authorization after completed inference and raw arithmetic audit.
No gradients, inference, coefficient adjustment, ledger writes, or new claims.
"""
from __future__ import annotations
import argparse,datetime,hashlib,json,math
from pathlib import Path

COLORS=('red','blue','green','yellow')
DECISIONS=COLORS+('unanswered',)
CONDITIONS=('native','head','color_row_control','head_shuffle')
TASKS=('memory','updates')
DEFAULT_ROOT=Path(__file__).resolve().parents[3]
DEFAULT_RUN=DEFAULT_ROOT/'research/residual-open1b'

def digest(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for chunk in iter(lambda:f.read(8<<20),b''):h.update(chunk)
 return h.hexdigest()
def read_json(path):return json.loads(Path(path).read_text())
def read_rows(path):return [json.loads(s) for s in Path(path).read_text().splitlines()]

def semantic_rows(records,visible,truth):
 """Validate exact IDs and map option indices to colour identities.

 Error records are always unanswered, even if they carry a stale prediction.
 Candidate probabilities are conditional answer-alias masses, not generative
 full-vocabulary probabilities. No probabilities are altered by this analysis.
 """
 ids=[r['id'] for r in records];vids=[r['id'] for r in visible];tids=[r['id'] for r in truth]
 if ids!=vids or ids!=tids or len(ids)!=len(set(ids)):
  raise ValueError('Duplicate, missing, extra, or reordered IDs')
 result=[]
 for r,v,t in zip(records,visible,truth):
  options=v['options']
  if len(options)!=4 or set(options)!=set(COLORS):raise ValueError('Expected exact four-colour option set')
  gold=t['gold']
  if type(gold) is not int or not 0<=gold<4:raise ValueError('Invalid evaluator gold index')
  if 'error' in r:
   prediction='unanswered'
  else:
   predicted=r.get('prediction');p=r.get('p')
   if type(predicted) is not int or not 0<=predicted<4:raise ValueError('Invalid prediction index')
   if not isinstance(p,list) or len(p)!=4 or any(not isinstance(x,(int,float)) or not math.isfinite(x) or x<0 for x in p):raise ValueError('Invalid conditional probability vector')
   if not math.isclose(sum(p),1.,rel_tol=0.,abs_tol=1e-6):raise ValueError('Conditional probabilities do not sum to one')
   if predicted!=max(range(4),key=lambda i:p[i]):raise ValueError('Prediction and first-argmax probability disagree')
   prediction=options[predicted]
  result.append({'id':r['id'],'true_color':options[gold],'prediction_color':prediction,'correct':prediction==options[gold]})
 return result

def _matrix():return [[0 for _ in DECISIONS] for _ in DECISIONS]

def summarize(native,candidate):
 if [r['id'] for r in native]!=[r['id'] for r in candidate]:raise ValueError('Comparison ID mismatch')
 if any(a['true_color']!=b['true_color'] for a,b in zip(native,candidate)):raise ValueError('Comparison target mismatch')
 confusion=[[0 for _ in DECISIONS] for _ in COLORS]
 transitions=_matrix();by_true={c:_matrix() for c in COLORS}
 per_true={c:{'n':0,'correct':0,'unanswered':0,'native_correct':0,'retained':0,'forgotten':0,'newly_correct':0,'both_wrong':0,'prediction_changed':0} for c in COLORS}
 totals={'n':len(candidate),'correct':0,'unanswered':0,'native_correct':0,'retained':0,'forgotten':0,'newly_correct':0,'both_wrong':0,'prediction_changed':0}
 for a,b in zip(native,candidate):
  true=b['true_color'];old=a['prediction_color'];new=b['prediction_color'];before=a['correct'];after=b['correct'];group=per_true[true];group['n']+=1
  confusion[COLORS.index(true)][DECISIONS.index(new)]+=1
  transitions[DECISIONS.index(old)][DECISIONS.index(new)]+=1
  by_true[true][DECISIONS.index(old)][DECISIONS.index(new)]+=1
  flags={'correct':after,'unanswered':new=='unanswered','native_correct':before,'retained':before and after,'forgotten':before and not after,'newly_correct':not before and after,'both_wrong':not before and not after,'prediction_changed':old!=new}
  for k,on in flags.items():group[k]+=int(on);totals[k]+=int(on)
 for group in [totals,*per_true.values()]:
  group['accuracy']=group['correct']/group['n'] if group['n'] else None
  group['native_correct_retention']=group['retained']/group['native_correct'] if group['native_correct'] else None
  group['accuracy_difference_vs_native']=(group['newly_correct']-group['forgotten'])/group['n'] if group['n'] else None
  assert group['correct']==group['retained']+group['newly_correct']
  assert group['native_correct']==group['retained']+group['forgotten']
  assert group['n']==group['retained']+group['forgotten']+group['newly_correct']+group['both_wrong']
 assert sum(map(sum,confusion))==sum(map(sum,transitions))==totals['n']
 return {'totals':totals,'per_true_color':per_true,'prediction_confusion':{'rows_true_color':list(COLORS),'columns_predicted_color':list(DECISIONS),'counts':confusion},'native_to_candidate_decisions':{'rows_native_prediction':list(DECISIONS),'columns_candidate_prediction':list(DECISIONS),'counts':transitions},'native_to_candidate_by_true_color':{'rows_native_prediction':list(DECISIONS),'columns_candidate_prediction':list(DECISIONS),'counts':by_true},'interpretation':'Prediction transitions alone do not indicate correctness; consult gold-conditioned correction/loss counts.'}

def selftest():
 visible=[{'id':'a','options':['yellow','red','green','blue']},{'id':'b','options':['green','blue','red','yellow']},{'id':'c','options':['blue','yellow','green','red']},{'id':'d','options':['red','green','blue','yellow']}]
 truth=[{'id':v['id'],'gold':g} for v,g in zip(visible,[1,1,2,3])]
 def rec(i,p):return {'id':i,'prediction':p,'p':[float(j==p) for j in range(4)]}
 base=[rec(v['id'],p) for v,p in zip(visible,[1,0,2,0])]
 changed=[rec('a',3),rec('b',1),rec('c',2),rec('d',3)|{'error':'invented_failure_with_stale_prediction'}]
 a,b=semantic_rows(base,visible,truth),semantic_rows(changed,visible,truth);s=summarize(a,b);t=s['totals']
 assert {k:t[k] for k in ['n','correct','native_correct','retained','forgotten','newly_correct','both_wrong','unanswered']}=={'n':4,'correct':2,'native_correct':2,'retained':1,'forgotten':1,'newly_correct':1,'both_wrong':1,'unanswered':1}
 assert s['per_true_color']['red']['forgotten']==1 and s['per_true_color']['blue']['newly_correct']==1
 assert s['per_true_color']['green']['retained']==1 and s['per_true_color']['yellow']['unanswered']==1
 assert s['prediction_confusion']['counts'][3][4]==1
 ident=summarize(a,a);assert ident['totals']['forgotten']==ident['totals']['newly_correct']==0
 single=summarize(a[:1],a[:1]);assert single['per_true_color']['blue']['n']==0 and single['per_true_color']['blue']['accuracy'] is None
 try:semantic_rows(base[::-1],visible,truth)
 except ValueError:pass
 else:raise AssertionError('Reordered IDs accepted')
 try:semantic_rows(base+[base[0]],visible,truth)
 except ValueError:pass
 else:raise AssertionError('Duplicate IDs accepted')
 print(json.dumps({'invented_selftest_passed':True,'real_final_files_read':False,'model_calls':0,'checks':['semanticoptionreordering','retained/forgotten/newcorrect identities','staleerrorpredictioncountsunanswered','nativeidentity','zerodenominatornull','reordered/duplicateIDsrejected']}))

def final_summary(args):
 if not args.authorize_final_read:raise ValueError('Final reading requires explicit coordinator authorization')
 if args.audit is None:raise ValueError('Supply the completed independent raw-audit file')
 run=Path(args.run).resolve();project=Path(args.project_root).resolve();audit=Path(args.audit).resolve();audit_report=read_json(audit)
 # Root's explicit permission certifies completion/audit status. Retain the audit
 # itself and its hash; do not infer a fresh statistical claim from its wording.
 freeze_path=run/'final-freeze.json';freeze=read_json(freeze_path)
 for rel,h in freeze['hashes'].items():
  if digest(project/rel)!=h:raise ValueError('Final source/input freeze changed: '+rel)
 st=(run/'upstream-source/model.safetensors').stat();expected=freeze['checkpoint_stat']
 if st.st_size!=expected['size'] or st.st_mtime_ns!=expected['mtime_ns']:raise ValueError('Pinned checkpoint stat changed')
 result={};input_hashes={str(freeze_path):digest(freeze_path),str(audit):digest(audit)}
 for task in TASKS:
  vp=run/'data-v3'/task/'final.visible.jsonl';tp=run/'data-v3'/task/'final.evaluator.jsonl';visible,truth=read_rows(vp),read_rows(tp);input_hashes[str(vp)]=digest(vp);input_hashes[str(tp)]=digest(tp);sem={}
  for name in CONDITIONS:
   c=freeze['conditions'][name]
   if name in ('head','head_shuffle') and c['type']!='head':raise ValueError('Semantic sidecar route changed')
   if name=='color_row_control' and (c['type']!='row_forward' or c['artifact']['mode']!='native' or c['artifact']['passes']!=1):raise ValueError('Colour row control is not native-body output-only')
   path=run/'trials'/c['trial']/'observations'/f'{task}-final.jsonl';raw=read_rows(path);input_hashes[str(path)]=digest(path);sem[name]=semantic_rows(raw,visible,truth)
  result[task]={name:summarize(sem['native'],sem[name]) for name in CONDITIONS}
 out={'analysis':'post-hoc descriptive accounting of already-frozen final decisions','created_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'conditions':list(CONDITIONS),'tasks':result,'color_order':list(COLORS),'input_sha256':input_hashes,'script_sha256':digest(Path(__file__)),'authorization':'Coordinator explicitly notified completed inference and raw audit before --authorize-final-read; supplied audit retained by hash','same_body_caveat':'H02 semantic head, colour-row program, and shuffled-label head modify output decisions on the native transformer body; these counts do not show newly learned hidden reasoning or a weight-edit-specific mechanism. Class-prior rebalancing is a possible explanation, not established from counts alone.','probability_scope':'Conditional stable-answer-alias probabilities; not full-vocabulary generation or global calibration','statistical_scope':'Descriptive totals only, no new p-values, confidence intervals, claims, selection or adaptation; paired synthetic rows remain dependent','no_inference_or_training':True,'no_ledger_or_frozen_source_changes':True,'audit_file_present':bool(audit_report)}
 # No overwrite: analysis updates get a new path/version instead of rewriting evidence.
 output=Path(args.output) if args.output else run/'color-decision-analysis.json';output.parent.mkdir(parents=True,exist_ok=True)
 with output.open('x') as f:json.dump(out,f,indent=2);f.write('\n')
 print(json.dumps({'output':str(output),'conditions':list(CONDITIONS),'descriptive_only':True,'input_files_hashed':len(input_hashes)}))

def main():
 p=argparse.ArgumentParser();p.add_argument('--self-test',action='store_true');p.add_argument('--authorize-final-read',action='store_true');p.add_argument('--audit');p.add_argument('--run',default=str(DEFAULT_RUN));p.add_argument('--project-root',default=str(DEFAULT_ROOT));p.add_argument('--output');args=p.parse_args()
 if args.self_test:
  if args.authorize_final_read:raise ValueError('Use invented self-test separately from final mode')
  selftest()
 elif args.authorize_final_read:final_summary(args)
 else:p.error('Choose --self-test or root-authorized --authorize-final-read --audit PATH')
if __name__=='__main__':main()
