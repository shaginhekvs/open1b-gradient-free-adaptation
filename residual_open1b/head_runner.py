"""Coordinator CPU fitting and scoring over cached native features only."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
from residual_open1b.campaign import RUN,ROOT,dump,reserve,finish
from residual_open1b.data import load
from residual_open1b.head import COLOR_ORDER,FROZEN_OPTIONS,fit,apply

def records(path):return [json.loads(x) for x in Path(path).read_text().splitlines()]
def cached(folder,task,split,labels=True):
 folder=Path(folder);meta=json.loads((folder/f'{task}-{split}.meta.json').read_text());expected=json.loads((RUN/'development-freeze.json').read_text());a=meta['artifact']
 assert a['mode']=='native' and a['passes']==1 and a.get('gain',1)==1 and not meta['ensemble'],'Head features must be nonensemble native baseline'
 assert meta['evaluator_version']=='residual-v1_readoutv2fixed_officialhealing' and meta['source_sha256']==expected['core_hashes']['residual_open1b/evaluate.py']
 rr=records(folder/f'{task}-{split}.jsonl');z=np.load(folder/f'{task}-{split}.states.npz',allow_pickle=False);visible=load(task,split);truth=load(task,split,'evaluator') if labels else None;ids=[r['id'] for r in rr];assert ids==z['ids'].tolist()==[r['id'] for r in visible];assert truth is None or ids==[r['id'] for r in truth];assert all('error' not in r for r in rr)
 assert z['readout'].shape==(len(rr),2048) and np.isfinite(z['readout']).all()
 p=np.empty((len(rr),4));gold=[];mappings=[]
 for i,(r,v) in enumerate(zip(rr,visible)):
  assert set(v['options'])==set(COLOR_ORDER);mapping=[v['options'].index(c) for c in COLOR_ORDER];p[i]=np.asarray(r['p'])[mapping];
  if labels:gold.append(COLOR_ORDER.index(v['options'][truth[i]['gold']]))
  mappings.append(mapping)
 return {'records':rr,'features':z['readout'],'p':p,'gold':np.array(gold,dtype=int),'mapping':mappings,'truth':truth}
def score(rr,truth):
 assert [r['id'] for r in rr]==[r['id'] for r in truth];ok=np.array([r['prediction']==t['gold'] for r,t in zip(rr,truth)]);groups={}
 for i,t in enumerate(truth):groups.setdefault(t['group'],[]).append(i)
 return {'n':len(rr),'correct':int(ok.sum()),'accuracy':float(ok.mean()),'pair_accuracy':float(np.mean([ok[ii].all() for ii in groups.values()])),'groups':len(groups),'unanswered':0,'log_loss':float(np.mean([-np.log(max(r['p'][t['gold']],1e-9)) for r,t in zip(rr,truth)])),'log_loss_scope':'answeredonly; allanswered','model_seconds':sum(r['seconds'] for r in rr),'token_layer_applications':sum(r['token_layer_applications'] for r in rr),'timing_scope':'reusednativeinstrumentedforwardtimes; not measuredheadendtoendlatency'}
def transform(c,W,alpha,head_id):
 begin=time.perf_counter();pp=apply(c['features'],c['p'],W,alpha);secs=time.perf_counter()-begin;out=[]
 for r,m,p in zip(c['records'],c['mapping'],pp):
  original=np.empty(4);original[m]=p;out.append(r|{'p':original.tolist(),'prediction':int(np.argmax(original)),'head_id':head_id,'head_alpha':alpha,'head_transform_seconds_batch_amortized':secs/len(pp),'source_native_prediction':r['prediction'],'source_native_p':r['p']})
 return out

def evaluate_folder(native_folder,W,alpha,head_id,outfolder,splits=('calibration','selection'),weight_path=None):
 outfolder=Path(outfolder);outfolder.mkdir(parents=True,exist_ok=True);result={}
 for task in ['memory','updates']:
  result[task]={}
  for split in splits:
   c=cached(native_folder,task,split,labels=False);out=outfolder/f'{task}-{split}.jsonl';assert not out.exists(),out;rr=transform(c,W,alpha,head_id);out.write_text(''.join(json.dumps(r)+'\n' for r in rr));result[task][split]=score(rr,load(task,split,'evaluator'))
   # Verify exact alpha-zero identity in original choice order, including ties.
   ident=transform(c,W,0,head_id+'_zero');assert all(r['p']==base['p'] and r['prediction']==base['prediction'] for r,base in zip(ident,c['records']))
   state=Path(native_folder)/f'{task}-{split}.states.npz';dump(out.with_suffix('.meta.json'),{'type':'head','source_native_folder':str(native_folder),'source_native_jsonl_sha256':hashlib.sha256((Path(native_folder)/f'{task}-{split}.jsonl').read_bytes()).hexdigest(),'source_native_states_sha256':hashlib.sha256(state.read_bytes()).hexdigest(),'weight_sha256':hashlib.sha256(Path(weight_path).read_bytes()).hexdigest() if weight_path else None,'feature_origin':'immutable_native_final_normalized_readout','no_new_backbone_forward':True,'head_id':head_id,'alpha':alpha,'head_weight_bytes_sha256':hashlib.sha256(np.ascontiguousarray(W).tobytes()).hexdigest(),'native_feature_file':str(state),'native_feature_sha256':hashlib.sha256(state.read_bytes()).hexdigest(),'features_reused_unchanged':True,'alpha_zero_exact_identity':True,'prediction_labels_read':False,'labels_loaded_after_prediction_write_for_scoring':True,'head_scope':'semantic-logit sidecar; not baked original lm_head weights','timing_scope':'cached transform; no freshmodelrerun or endtoend latencyclaim'})
 return result

def choose(options,baseline):
 def rank(r):return (np.mean([r['results'][t]['selection']['accuracy'] for t in ['memory','updates']]),-np.mean([r['results'][t]['selection']['log_loss'] for t in ['memory','updates']]))
 eligible=[r for r in options.values() if r['results']['memory']['selection']['accuracy']>=baseline['results']['memory']['selection']['accuracy']+1/128-1e-12 and r['results']['updates']['selection']['accuracy']>=baseline['results']['updates']['selection']['accuracy']-.05]
 r=max(eligible or list(options.values()),key=rank);return r|{'development_eligible':bool(eligible),'guarded_pool_size':len(eligible),'selection_rule':'equalmeanmemory+updates;lowermeanloss; memory>=native+1/128 andupdates>=native-.05'}
def phase_check():
 freeze=json.loads((RUN/'head-phase-freeze.json').read_text())
 for rel,h in freeze['hashes'].items():assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==h,'Headphase input/source drift:'+rel
 return freeze

def main():
 phase_check()
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['fit','controls']);args=p.parse_args();base=json.loads((RUN/'baseline-development.json').read_text());native=RUN/'trials'/base['trial']/'observations';cache=[cached(native,t,'calibration') for t in ['memory','updates']];X=np.concatenate([c['features'] for c in cache]);p0=np.concatenate([c['p'] for c in cache]);y=np.concatenate([c['gold'] for c in cache]);assert len(X)==96
 source_hash=hashlib.sha256((ROOT/'residual_open1b/head.py').read_bytes()).hexdigest();fit_cache={};out={}
 if args.stage=='fit':settings=[dict(s) for s in FROZEN_OPTIONS]
 else:
  selected=json.loads((RUN/'head-selection.json').read_text());settings=[{'id':'head_random','kind':'normmatched_random','lambda':selected['artifact']['lambda'],'alpha':selected['artifact']['alpha']},{'id':'head_shuffle','kind':'labelshuffle','lambda':selected['artifact']['lambda'],'alpha':selected['artifact']['alpha']}]
 for s in settings:
  phase_check();tid=reserve('Targeted no-gradient semantic head '+s['id'],parents=['R004',base['trial']],acceptance='calibrationlabelsfitonly; selectionranking; nofinaldatafit; separatefromliteralweights',head_spec=s);folder=RUN/'trials'/tid;kind=s.get('kind','supervised_ridge');start=time.perf_counter()
  if kind=='normmatched_random':
   chosen=np.load(selected['weight_path']);rng=np.random.default_rng(2026112937);W=rng.standard_normal(chosen.shape);W-=W.mean(axis=1,keepdims=True);W*=np.linalg.norm(chosen)/np.linalg.norm(W);meta={'method':'onefixedseednormmatchedrandomhead','seed':2026112937,'matched_to':selected['artifact']['id']}
  elif kind=='labelshuffle':
   yy=np.random.default_rng(2026112938).permutation(y);W,meta=fit(X,p0,yy,s['lambda']);meta|={'labels_shuffled':True,'shuffle_seed':2026112938}
  else:
   lam=s['lambda']
   if lam not in fit_cache:fit_cache[lam]=fit(X,p0,y,lam)
   W,meta=fit_cache[lam];meta=meta|{'reused_same_lambda_fit':s['id'] in ['H02','H04']}
  W=W.astype(np.float32);weight_path=folder/'head-weight.npy';np.save(weight_path,W);meta=meta|{'source_sha256':source_hash,'runner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'weight_sha256':hashlib.sha256(weight_path.read_bytes()).hexdigest(),'runtime_weight_dtype':'float32; applycomputesfloat64','wall_fit_seconds':time.perf_counter()-start,'no_gradients':True,'labels_fit_n':96 if kind!='normmatched_random' else 0};dump(folder/'fit.json',meta);dump(folder/'artifact.json',s)
  rr=evaluate_folder(native,W,s['alpha'],s['id'],folder/'observations',weight_path=weight_path);entry={'artifact':s,'weight_path':str(weight_path),'results':rr,'trial':tid,'fit':meta};phase_check();finish(tid,rr,'archived-promising');out[s['id']]=entry;dump(RUN/('head-development.json' if args.stage=='fit' else 'head-control-development.json'),out);print(json.dumps({'trial':tid,'id':s['id'],'selection':{k:v['selection']['accuracy'] for k,v in rr.items()}}),flush=True)
 if args.stage=='fit':dump(RUN/'head-selection.json',choose(out,base))
if __name__=='__main__':main()
