"""Fixed readout-v2 evaluation for residual campaign; labels enter only scoring."""
import hashlib,json,time
from pathlib import Path
import mlx.core as mx
import numpy as np
from residual_open1b.campaign import RUN,dump
from residual_open1b.data import load
from residual_open1b.model import hidden
VERSION='residual-v1_readoutv2fixed_officialhealing'

def prompt(tok,row,reverse=False):
 order=list(range(len(row['options'])))
 if reverse:order.reverse()
 memory=row.get('task_kind') in ('memory','updates')
 if memory:
  instruction='Give only the assigned colour word.' if reverse else 'Answer with exactly one colour word.'
  text=row['prompt']+'\n'+instruction
 else:text=row['prompt']+'\n\n'+'\n'.join(f'{chr(65+i)}. {row["options"][j]}' for i,j in enumerate(order))+'\nReply with only the letter of the correct answer.'
 text=tok.apply_chat_template([{'role':'user','content':text}],tokenize=False,add_generation_prompt=True)+('The colour is' if memory else '')
 tokens=tok.encode(text,add_special_tokens=False)
 if not memory:
  # Exact pinned Open1BTokenizerFast._encode_healed policy for bare generation.
  full=tok.encode(text+'a',add_special_tokens=False);tail=tok.encode('a',add_special_tokens=False)
  if tail and full[-len(tail):]==tail:tokens=full[:-len(tail)]
 aliases=[]
 for i in range(len(order)):
  aa=[];answer=row['options'][order[i]] if memory else chr(65+i)
  for a in [answer,' '+answer]:
   ids=tok.encode(a,add_special_tokens=False)
   if len(ids)==1 and tok.encode(text+a,add_special_tokens=False)==tokens+ids:aa.append(ids[0])
  if not aa:raise ValueError('No stable one-token answer alias; evaluator change requires versioned rebaseline')
  aliases.append(sorted(set(aa)))
 return tokens,aliases,order,hashlib.sha256(text.encode()).hexdigest()

def logits_to_p(z,aliases):
 vals=np.array([np.logaddexp.reduce(z[ii]) for ii in aliases]);p=np.exp(vals-vals.max());return p/p.sum()

def get_one(model,tok,row,a,bridge=None,reverse=False,capture=True):
 tokens,aliases,order,h=prompt(tok,row,reverse)
 if len(tokens)>4096:return {'id':row['id'],'error':'context_cap','tokens':len(tokens),'seconds':0.,'token_layer_applications':0},None
 all_ids=sorted(set(i for aa in aliases for i in aa));remap={v:i for i,v in enumerate(all_ids)};head=model.lm_head.weight[mx.array(all_ids)].astype(mx.float32)
 mx.synchronize();begin=time.perf_counter();hh,diag,cap=hidden(model,[tokens],a,capture=capture,bridge=bridge);readout=hh[:,-1,:].astype(mx.float32);z=readout@head.T;mx.eval(z,readout);mx.synchronize();secs=time.perf_counter()-begin
 common={'id':row['id'],'tokens':len(tokens),'seconds':secs,'edit_reset_seconds':diag.get('physical_edits',{}).get('reset_seconds',0),'token_layer_applications':len(tokens)*diag['layer_applications']}
 zz=np.asarray(z);readout_np=np.asarray(readout)
 if not np.isfinite(zz).all() or not np.isfinite(readout_np).all():return common|{'error':'nonfinite_logits_or_readout'},None
 if cap is not None:
  if not np.isfinite(cap['anchor']).all() or not all(np.isfinite(v).all() for v in cap['passes']):return common|{'error':'nonfinite_captured_state'},None
  cap={**cap,'readout':readout_np.copy()}
 pp=logits_to_p(zz[0],[[remap[v] for v in aa] for aa in aliases]);p=np.zeros(len(order));p[order]=pp
 if not np.isfinite(p).all():return common|{'error':'nonfinite_probabilities'},None
 return common|{'p':p.tolist(),'prediction':int(np.argmax(p)),'prompt_sha256':h,'token_ids_sha256':hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),'diagnostics':{k:v for k,v in diag.items() if k!='physical_edits'}},cap

def run(model,tok,a,task,split,folder,bridge=None,ensemble=False,limit=None):
 rows=load(task,split)
 if limit is not None:
  if limit<1:raise ValueError('limit must be positive')
  rows=rows[:limit]
 folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);out=folder/f'{task}-{split}.jsonl'
 if out.exists():raise FileExistsError(out)
 records=[];states=[];anchors=[];readouts=[];state_ids=[];start=time.monotonic()
 with out.open('w') as f:
  for i,row in enumerate(rows):
   poisoned=row|{'id':'POISON','gold':999,'group':'POISON','distractor_sentences':999,'query_name':'POISON'}
   if prompt(tok,row)[0]!=prompt(tok,poisoned)[0]:raise ValueError('Visible input metadata guard failed')
   r,cap=get_one(model,tok,row,a,bridge)
   if ensemble and 'error' not in r:
    second,_=get_one(model,tok,row,a,bridge,reverse=True,capture=True)
    if 'error' in second:
     r=r|{'error':'ensemble_second_'+second['error'],'seconds':r['seconds']+second.get('seconds',0),'token_layer_applications':r['token_layer_applications']+second.get('token_layer_applications',0)};cap=None
    else:
     r['p']=((np.array(r['p'])+second['p'])/2).tolist();r['prediction']=int(np.argmax(r['p']));r['seconds']+=second['seconds'];r['token_layer_applications']+=second['token_layer_applications'];r['ensemble_reverse_prompt_sha256']=second['prompt_sha256'];r['tokens']+=second['tokens']
   records.append(r);f.write(json.dumps(r)+'\n');f.flush()
   if cap is not None and 'error' not in r:
    states.append(np.stack([v[0,-1,:] for v in cap['passes']]));anchors.append(cap['anchor'][0,-1,:]);readouts.append(cap['readout'][0]);state_ids.append(row['id'])
   if i%16==0:print(json.dumps({'artifact':a['id'],'task':task,'split':split,'done':i+1,'n':len(rows),'seconds':time.monotonic()-start}),flush=True)
 if states:np.savez_compressed(out.with_suffix('.states.npz'),states=np.array(states),anchors=np.array(anchors),readout=np.array(readouts),ids=np.array(state_ids))
 dump(out.with_suffix('.meta.json'),{'artifact':a,'task':task,'split':split,'n':len(rows),'ensemble':ensemble,'wall_seconds':time.monotonic()-start,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'evaluator_version':VERSION,'cache_mode':'none','aliases':'fixedstablebare/spacedletterARC orcolourwordmemory masses; previousreadoutv2family','labels_in_input':False,'states_scope':'lastmiddle-state token acrosscases; readout is normalizedlasttoken; ensemble features from firstprompt only','timing_scope':'instrumentedforward+headreadout+physicaleditreset; NumPyfeaturecopy/storageexcluded; not service latency or FLOPexact'})
 return score(records,load(task,split,'evaluator')[:len(rows)])

def validate_records(records,truth):
 ids=[r['id'] for r in records];goldids=[t['id'] for t in truth];assert len(ids)==len(set(ids)) and len(goldids)==len(set(goldids));assert ids==goldids
 for r,t in zip(records,truth):
  if 'error' in r:continue
  p=np.asarray(r['p']);assert p.ndim==1 and np.isfinite(p).all() and (p>=0).all() and np.isclose(p.sum(),1,atol=1e-6)
  assert r['prediction']==int(p.argmax()) and 0<=t['gold']<len(p)

def score(records,truth):
 validate_records(records,truth)
 ok=np.array(['error' not in r and r['prediction']==t['gold'] for r,t in zip(records,truth)]);groups={}
 for i,t in enumerate(truth):groups.setdefault(t['group'],[]).append(i)
 loss=[-np.log(max(r['p'][t['gold']],1e-9)) for r,t in zip(records,truth) if 'error' not in r]
 return {'n':len(ok),'correct':int(ok.sum()),'accuracy':float(ok.mean()),'pair_accuracy':float(np.mean([ok[ii].all() for ii in groups.values()])),'groups':len(groups),'unanswered':sum('error' in r for r in records),'log_loss':float(np.mean(loss)) if loss else None,'log_loss_scope':'answeredonly; unansweredwronginaccuracy','model_seconds':sum(r.get('seconds',0) for r in records),'token_layer_applications':sum(r.get('token_layer_applications',0) for r in records)}

def ci(ra,rb,truth,seed=20261129,confidence=.95):
 if not 0<confidence<1:raise ValueError(confidence)
 validate_records(ra,truth);validate_records(rb,truth);y={t['id']:t for t in truth};aa={r['id']:r for r in ra};bb={r['id']:r for r in rb};gg={}
 for t in truth:gg.setdefault(t['group'],[]).append(t['id'])
 delta=[];sizes=[]
 for ids in gg.values():
  delta.append(sum(int('error' not in aa[i] and aa[i]['prediction']==y[i]['gold'])-int('error' not in bb[i] and bb[i]['prediction']==y[i]['gold']) for i in ids));sizes.append(len(ids))
 delta=np.array(delta);sizes=np.array(sizes);rng=np.random.default_rng(seed);draws=[]
 for _ in range(20):
  ii=rng.integers(0,len(delta),(500,len(delta)));draws.extend((delta[ii].sum(1)/sizes[ii].sum(1)).tolist())
 alpha=(1-confidence)/2;bounds=np.quantile(draws,[alpha,1-alpha]).tolist()
 return {'difference':float(delta.sum()/sizes.sum()),'ci95':bounds if confidence==.95 else None,'ci':bounds,'confidence':confidence,'lower_tail_probability':alpha,'draws':10000,'resampling_unit':'group','seed':seed,'scope':'pairedpercentilebootstrap; finite-samplecoverageapproximate'}
