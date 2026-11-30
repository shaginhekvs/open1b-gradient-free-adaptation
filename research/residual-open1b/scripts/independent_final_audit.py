"""Independent CPU audit; final reads require an explicit completion-authorized flag.

No imports from the campaign's model, evaluator, selector or head implementation.
Self-test uses synthetic values only and never opens final data or freeze files.
"""
import argparse,ast,hashlib,json,math
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import beta

ROOT=Path(__file__).resolve().parents[3]
RUN=ROOT/'research/residual-open1b'
DATA=RUN/'data-v3'
ALPHA=.05/3
FORMAL_CONFIDENCE=1-2*ALPHA
COLOR_ORDER=('red','blue','green','yellow')
KNOWN_CHECKPOINT_SHA='a0fb727eda6b319f4cae8cfa6749d25764143e2a717cce74a4b3e7bd79fda5fa'
KNOWN_EVALUATOR_VERSION='residual-v1_readoutv2fixed_officialhealing'
BASE_NAMES=('native','ensemble','naive_residual','naive_physical','physical_onepass','residual_uniform','head_random','head_shuffle')


def digest(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
 return h.hexdigest()
def json_file(path):return json.loads(Path(path).read_text())
def records(path):return [json.loads(s) for s in Path(path).read_text().splitlines()]
def owned_path(path):
 p=Path(path);p=(ROOT/p).resolve() if not p.is_absolute() else p.resolve()
 assert p==ROOT or ROOT in p.parents,'Input path outside project:'+str(p)
 return p


def validate(rr,truth):
 ids=[r['id'] for r in rr];expected=[r['id'] for r in truth]
 assert len(set(ids))==len(ids) and len(set(expected))==len(expected),'Duplicate IDs'
 assert ids==expected,'Missing/extra/reordered IDs'
 good=[]
 for r,t in zip(rr,truth):
  if 'error' in r:good.append(False);continue
  p=np.asarray(r['p'],dtype=np.float64)
  assert p.ndim==1 and len(p)>=2 and np.isfinite(p).all() and (p>=0).all(),'Invalid probabilities'
  assert np.isclose(p.sum(),1.,atol=1e-6),'Probability sum'
  assert isinstance(r['prediction'],int) and r['prediction']==int(np.argmax(p)),'Prediction/argmax mismatch'
  assert 0<=t['gold']<len(p),'Gold outside choices'
  good.append(r['prediction']==t['gold'])
 return np.asarray(good,dtype=bool)


def metrics(rr,truth,head=False):
 good=validate(rr,truth);groups=defaultdict(list)
 for i,t in enumerate(truth):groups[t['group']].append(i)
 loss=[-math.log(max(float(r['p'][t['gold']]),1e-9)) for r,t in zip(rr,truth) if 'error' not in r]
 return {'n':len(rr),'correct':int(good.sum()),'accuracy':float(good.mean()),'pair_accuracy':float(np.mean([good[ii].all() for ii in groups.values()])),'groups':len(groups),'unanswered':sum('error' in r for r in rr),'log_loss':float(np.mean(loss)) if loss else None,'log_loss_scope':'answeredonly; allanswered' if head else 'answeredonly; unansweredwronginaccuracy','model_seconds':sum(r.get('seconds',0.) for r in rr),'token_layer_applications':sum(r.get('token_layer_applications',0) for r in rr)}


def differences(a,b,truth,seed=20261129):
 x,y=validate(a,truth),validate(b,truth);groups=defaultdict(list)
 for i,t in enumerate(truth):groups[t['group']].append(i)
 values=np.array([(x[ii].astype(int)-y[ii].astype(int)).sum() for ii in groups.values()]);sizes=np.array([len(ii) for ii in groups.values()]);rng=np.random.default_rng(seed);sample=[]
 # Different chunking from evaluator, same seeded stream and paired group law.
 for _ in range(40):
  draw=rng.integers(len(values),size=(250,len(values)));sample.append(values[draw].sum(axis=1)/sizes[draw].sum(axis=1))
 draws=np.concatenate(sample)
 def interval(confidence):
  tail=(1-confidence)/2;bounds=np.quantile(draws,[tail,1-tail]).tolist()
  return {'difference':float(values.sum()/sizes.sum()),'ci95':bounds if confidence==.95 else None,'ci':bounds,'confidence':confidence,'lower_tail_probability':tail,'draws':10000,'resampling_unit':'group','seed':seed,'scope':'pairedpercentilebootstrap; finite-samplecoverageapproximate'}
 return {'descriptive95':interval(.95),'formal':interval(FORMAL_CONFIDENCE)}


def retention(a,b,truth):
 x,y=validate(a,truth),validate(b,truth)
 return {'control_correct':int(y.sum()),'retained':int(np.sum(x&y)),'forgotten':int(np.sum(~x&y)),'newly_correct':int(np.sum(x&~y)),'conditional_retention':float(x[y].mean()) if y.any() else None}


def pair_loss_guard(a,b,truth):
 x,y=validate(a,truth),validate(b,truth);groups=defaultdict(list)
 for i,t in enumerate(truth):groups[t['group']].append(i)
 assert all(len(ii)==2 for ii in groups.values()),'NI guard requires complete pairs'
 losses=sum(int(x[ii].sum())<int(y[ii].sum()) for ii in groups.values());n=len(groups);upper=1. if losses==n else float(beta.ppf(1-ALPHA,losses+1,n-losses))
 return {'net_loss_groups':int(losses),'groups':n,'upper_pair_loss_probability':upper,'passed_5pp_guard':upper<.05,'alpha':ALPHA,'method':'one-sidedClopperPearson; E[groupaccuracydelta]>=-P(netlossgroup); ignoresgains','assumptions':'independentexchangeablepairs model; fixedbalancedstrata qualified; bootstrapcoveragealsoapproximate'}


def moments(values):
 a=np.asarray(values,dtype=np.float64);assert a.ndim==2 and a.shape[1]==2048 and len(a)>0 and np.isfinite(a).all(),'Invalid readout features'
 centered=a-a.mean(axis=0,keepdims=True);spectrum=np.linalg.eigh(centered@centered.T)[0];spectrum=np.clip(spectrum,0,None);mass=spectrum/spectrum.sum() if spectrum.sum()>0 else spectrum;positive=mass[mass>0];rank=float(np.exp(-np.dot(positive,np.log(positive)))) if len(positive) else 0.
 return {'cases':len(a),'mean_l2':float(np.sqrt(np.square(a).sum(1)).mean()),'across_case_variance':float(np.square(centered).sum()/len(a)),'effective_rank':rank,'scope':'normalizedfinaltokenreadout; not whole-networkcontraction'}


def load_states(path,truth):
 with np.load(path,allow_pickle=False) as z:
  ids=z['ids'].tolist();readout=z['readout'].copy();states=z['states'];anchors=z['anchors']
  assert ids==[t['id'] for t in truth] and len(set(ids))==len(ids),'State IDs incomplete/reordered'
  assert readout.shape==(len(ids),2048),'Readout shape'
  assert states.ndim==3 and states.shape[0]==len(ids) and states.shape[2]==2048 and states.shape[1]>=1,'Captured state shape'
  assert anchors.shape==(len(ids),2048),'Anchor shape'
  assert all(np.isfinite(v).all() for v in [readout,states,anchors]),'Nonfinite stored state'
  capture_count=int(states.shape[1])
 return readout,moments(readout),capture_count


def independent_head(native_rr,readout,visible,weights,alpha):
 assert np.asarray(weights).shape==(2048,4) and np.isfinite(weights).all();assert 0<=alpha<=1
 base=np.asarray([r['p'] for r in native_rr],dtype=np.float64);mapping=np.asarray([[v['options'].index(c) for c in COLOR_ORDER] for v in visible]);assert all(set(v['options'])==set(COLOR_ORDER) for v in visible)
 semantic=np.take_along_axis(base,mapping,axis=1)
 if alpha==0 or not np.any(weights):edited=semantic
 else:
  x=np.asarray(readout,dtype=np.float64);x=x/np.maximum(np.sqrt(np.square(x).sum(1,keepdims=True)),1e-12);correction=x@np.asarray(weights,dtype=np.float64);correction-=correction.mean(1,keepdims=True)
  with np.errstate(divide='ignore'):score=np.log(semantic)+alpha*correction
  score-=score.max(1,keepdims=True);edited=np.exp(score);edited/=edited.sum(1,keepdims=True)
 choice=np.empty_like(edited)
 np.put_along_axis(choice,mapping,edited,axis=1)
 return choice,np.argmax(choice,axis=1)


def compare_subset(actual,reported,path='root',mismatches=None):
 if mismatches is None:mismatches=[]
 if isinstance(actual,dict):
  if not isinstance(reported,dict):mismatches.append(path+':type');return mismatches
  for key,value in actual.items():
   if key not in reported:mismatches.append(path+'/'+key+':missing')
   else:compare_subset(value,reported[key],path+'/'+key,mismatches)
 elif isinstance(actual,(list,tuple)):
  if not isinstance(reported,(list,tuple)) or len(actual)!=len(reported):mismatches.append(path+':length/type')
  else:
   for i,(x,y) in enumerate(zip(actual,reported)):compare_subset(x,y,path+f'/{i}',mismatches)
 elif isinstance(actual,(float,np.floating)):
  if not isinstance(reported,(int,float)) or not math.isclose(float(actual),float(reported),rel_tol=1e-8,abs_tol=1e-8):mismatches.append(path+f':{actual!r}!={reported!r}')
 elif actual!=reported:mismatches.append(path+f':{actual!r}!={reported!r}')
 return mismatches


def verify_inputs(f):
 assert isinstance(f.get('hashes'),dict) and f['hashes'],'Unknown freeze/hash schema'
 checked={};cache={}
 def once(path):
  p=owned_path(path)
  if p not in cache:cache[p]=digest(p)
  return cache[p]
 required=['research/residual-open1b/contract-v2.json','research/residual-open1b/baseline-choice-v2.json']+[f'residual_open1b/{n}.py' for n in ['model','verified_base','data','evaluate','selection','confirm']]+[f'research/residual-open1b/data-v3/{task}/final.{kind}.jsonl' for task in ['arc','memory','updates'] for kind in ['visible','evaluator']]+[f'research/residual-open1b/upstream-source/{n}' for n in ['tokenizer.json','tokenizer_config.json','chat_template.jinja']]
 if any(c['type']=='head' for c in f['conditions'].values()):required += ['residual_open1b/head.py','residual_open1b/head_runner.py']+[str(owned_path(c['weight_path']).relative_to(ROOT)) for c in f['conditions'].values() if c['type']=='head']
 
 if any(c['type']=='row_forward' for c in f['conditions'].values()):required += ['residual_open1b/row_program.py','research/residual-open1b/contract-v3-addendum.json','research/residual-open1b/sparse-row-proposal.json','research/residual-open1b/sparse-phase-freeze.json']+[str(owned_path(c['row_program_path']).relative_to(ROOT)) for c in f['conditions'].values() if c['type']=='row_forward']+[str(owned_path(c['row_program_path']).with_suffix('.json').relative_to(ROOT)) for c in f['conditions'].values() if c['type']=='row_forward']
 if any(c['type']=='cpu_reference' for c in f['conditions'].values()):required += ['residual_open1b/cpu_reference.py','residual_open1b/merge_reference.py']
 assert all(rel in f['hashes'] for rel in required),'Freeze missingrequiredsource/data/tokenizer/head inputhash'
 for rel,expected in f['hashes'].items():
  observed=once(rel);checked[rel]=observed==expected;assert checked[rel],'Frozen hash mismatch:'+rel
 checkpoint=RUN/'upstream-source/model.safetensors';actual=once(checkpoint);assert actual==KNOWN_CHECKPOINT_SHA,'Pinned checkpoint full SHA mismatch'
 if 'checkpoint_sha256' in f:assert f['checkpoint_sha256']==KNOWN_CHECKPOINT_SHA,'Unrecognized frozen checkpoint version'
 st=checkpoint.stat();assert st.st_size==f['checkpoint_stat']['size'] and st.st_mtime_ns==f['checkpoint_stat']['mtime_ns'],'Checkpoint stat mismatch'
 return {'all_frozen_hashes_match':all(checked.values()),'files_checked':len(checked),'checkpoint_full_sha256':actual,'checkpoint_full_hash_computed_once':True,'hashes':checked},cache


def head_meta_check(meta,condition,native_folder,task,head_name):
 # Root agreed schema; aliases are documented rather than guessed silently.
 required=['source_native_folder','source_native_jsonl_sha256','source_native_states_sha256','weight_sha256','alpha','head_id','feature_origin','no_new_backbone_forward']
 missing=[k for k in required if k not in meta];assert not missing,'Unknown/incomplete head metadata schema: '+str(missing)
 assert meta.get('type','head')=='head' and meta['head_id']==head_name and meta['alpha']==condition['alpha']
 assert owned_path(meta['source_native_folder'])==native_folder.resolve()
 assert meta['source_native_jsonl_sha256']==digest(native_folder/f'{task}-final.jsonl')
 assert meta['source_native_states_sha256']==digest(native_folder/f'{task}-final.states.npz')
 assert meta['weight_sha256']==digest(owned_path(condition['weight_path']))
 assert meta['feature_origin']=='immutable_native_final_normalized_readout' and meta['no_new_backbone_forward'] is True


def bf16_round(values):
 a=np.asarray(values,dtype=np.float32);assert np.isfinite(a).all()
 u=a.view(np.uint32);return ((u+np.uint32(32767)+((u>>16)&1))&np.uint32(0xffff0000)).view(np.float32)
def array_sha(values):
 a=np.ascontiguousarray(values);h=hashlib.sha256();h.update(str(a.dtype).encode());h.update(json.dumps(list(a.shape)).encode());h.update(a.tobytes());return h.hexdigest()
def alias_prompt(tok,row,task):
 memory=task in ['memory','updates']
 if memory:text=row['prompt']+'\nAnswer with exactly one colour word.'
 else:text=row['prompt']+'\n\n'+'\n'.join(chr(65+i)+'. '+v for i,v in enumerate(row['options']))+'\nReply with only the letter of the correct answer.'
 text=tok.apply_chat_template([{'role':'user','content':text}],tokenize=False,add_generation_prompt=True)+('The colour is' if memory else '')
 tokens=tok.encode(text,add_special_tokens=False)
 if not memory:
  full=tok.encode(text+'a',add_special_tokens=False);tail=tok.encode('a',add_special_tokens=False)
  if tail and full[-len(tail):]==tail:tokens=full[:-len(tail)]
 aliases=[]
 for i,opt in enumerate(row['options']):
  target=opt if memory else chr(65+i);aa=[]
  for token in [target,' '+target]:
   ids=tok.encode(token,add_special_tokens=False)
   if len(ids)==1 and tok.encode(text+token,add_special_tokens=False)==tokens+ids:aa.append(ids[0])
  assert aa,'Unstable row-audit alias';aliases.append(sorted(set(aa)))
 return tokens,aliases,hashlib.sha256(text.encode()).hexdigest()
def original_rows(ids):
 from safetensors import safe_open
 with safe_open(str(RUN/'upstream-source/model.safetensors'),framework='np') as f:
  part=f.get_slice('embedding.output.weight');raw=np.concatenate([part[int(i):int(i)+1,:] for i in ids]).astype(np.float32)
 return bf16_round(raw)
def row_program_check(condition,freeze):
 path=owned_path(condition['row_program_path']);side=path.with_suffix('.json');required=[path,side,RUN/'sparse-row-proposal.json',RUN/'sparse-phase-freeze.json',RUN/'contract-v3-addendum.json']
 assert all(str(p.relative_to(ROOT)) in freeze['hashes'] for p in required),'Row sources/program not final-frozen'
 meta=json_file(side);assert meta['shape']==[128256,2048];assert digest(path)==meta['npz_sha256'];proposal=json_file(RUN/'sparse-row-proposal.json');phase=json_file(RUN/'sparse-phase-freeze.json');family=meta['family'];assert family in ['color','arc_letter']
 with np.load(path,allow_pickle=False) as z:program={k:z[k].copy() for k in z.files}
 ids=program['token_ids'];stored=program['row_values_f32'];original=program['original_rows_f32'];mean=program['raw_mean'];delta=program['delta_f64'];assert ids.ndim==1 and ids.dtype.kind in 'iu' and len(ids)==len(set(ids.tolist())) and ((ids>=0)&(ids<128256)).all();assert stored.shape==original.shape==(len(ids),2048) and mean.shape==(2048,)
 assert np.isfinite(stored).all() and np.isfinite(mean).all() and np.array_equal(stored,bf16_round(stored));assert array_sha(stored)==meta['edited_rows_sha256'] and array_sha(original)==meta['original_rows_sha256']
 expected_classes=COLOR_ORDER if family=='color' else ('A','B','C','D');assert tuple(meta['classes'])==expected_classes and set(meta['aliases'])==set(expected_classes)
 row_class={}
 for i,c in enumerate(expected_classes):
  for rid in meta['aliases'][c]:assert rid not in row_class;row_class[rid]=i
 assert sorted(row_class)==ids.tolist();assert meta['aliases']==phase['aliases']['edited_aliases'][family]
 b=np.asarray(proposal['coefficients'][family]['values']);assert np.array_equal(b,np.asarray(meta['class_coefficients']));coeff=np.asarray([b[row_class[int(rid)]] for rid in ids]);u=mean.astype(np.float64);den=float(u@u);assert np.isfinite(den) and den>0
 expected_delta=coeff[:,None]*u[None,:]/den;assert np.array_equal(delta,expected_delta),'Row construction direction/coefficient drift'
 assert np.array_equal(original,original_rows(ids)),'Original rows differ from admitted source BF16 cast';assert np.array_equal(stored,bf16_round(original+expected_delta.astype(np.float32))),'Compiled row values differ from recipe'
 changed=int(np.count_nonzero(stored.astype(np.float64)-original.astype(np.float64)));assert changed==meta['changed_scalar_entries'];assert math.isclose(float(np.linalg.norm(stored.astype(float)-original.astype(float))),meta['realized_delta_frobenius'],rel_tol=1e-12,abs_tol=1e-12)
 meanfile=owned_path(meta['source_meta']['mean_file']);assert digest(meanfile)==meta['source_meta']['mean_file_sha256']==proposal['actual_weight_edit']['family_mean_hashes_from_packet'][family];assert np.array_equal(np.load(meanfile,allow_pickle=False),mean)
 assert meta['source_meta']['proposal_sha256']==digest(RUN/'sparse-row-proposal.json') and meta['source_meta']['phase_freeze_sha256']==digest(RUN/'sparse-phase-freeze.json')
 binding=json_file(RUN/'trials'/condition['trial']/'row-program-binding.json');assert owned_path(binding['path'])==path and binding['sha256']==digest(path) and binding['applied_before_head_row_extraction'] is True
 return program,meta,{'changed_scalar_entries':changed,'family':family,'row_count':len(ids),'weight_recipe_exact':True,'source_original_rows_exact':True,'nonzero':changed>0}
def check_row_probabilities(program,meta,raw,feature_by_task,visible,native_readout,tok):
 results={};matrix_rows={int(i):r for i,r in zip(program['token_ids'],program['row_values_f32'])};original_cache={};all_changed=set(matrix_rows)
 for task,rr in raw.items():
  features=feature_by_task[task];assert np.array_equal(features,native_readout[task]),'Row program unexpectedly changed backbone readout'
  parsed=[alias_prompt(tok,v,task) for v in visible[task]];needed=sorted({i for _,aa,_ in parsed for a in aa for i in a});missing=[i for i in needed if i not in original_cache]
  if missing:original_cache.update({i:r for i,r in zip(missing,original_rows(missing))})
  max_error=0.;ambiguities=[]
  for row,h,(tokens,aa,prompt_sha) in zip(rr,features,parsed):
   assert row['prompt_sha256']==prompt_sha and row['token_ids_sha256']==hashlib.sha256(json.dumps(tokens).encode()).hexdigest()
   ids=sorted({i for a in aa for i in a});position={v:i for i,v in enumerate(ids)};w=np.asarray([matrix_rows.get(i,original_cache[i]) for i in ids],dtype=np.float64);logits=np.asarray(h,dtype=np.float64)@w.T;values=np.asarray([np.logaddexp.reduce(logits[[position[i] for i in a]]) for a in aa]);p=np.exp(values-values.max());p/=p.sum();saved=np.asarray(row['p']);error=float(np.max(np.abs(p-saved)));max_error=max(max_error,error);assert error<=1e-4,'Row CPU-vs-MLX probability tolerance exceeded'
   if int(np.argmax(p))!=row['prediction']:
    margin=lambda q:float(np.sort(q)[-1]-np.sort(q)[-2]);assert margin(p)<=2e-4 and margin(saved)<=2e-4,'Row disagreement outside predeclared near-tie tolerance';ambiguities.append(row['id'])
  results[task]={'max_absolute_probability_error':max_error,'probability_tolerance':1e-4,'near_tie_prediction_ambiguity_n':len(ambiguities),'near_tie_ids':ambiguities,'backbone_readout_bitidentical_native':True,'saved_prediction_metrics_audited_exactly':True,'independent_row_numerical_scope':'CPUF64 vsMLXF32 toleranced readout; no exactcrossbackendclaim'}
 return results

def audit():
 # Everything below this line may read sealed outcomes, only after CLI consent.
 freeze_path=RUN/'final-freeze.json';f=json_file(freeze_path);integrity,_=verify_inputs(f);contract=json_file(RUN/'contract-v2.json');assert contract['version']==2 and contract['max_claims']==3
 assert math.isclose(contract['alpha_per_conjunction_claim'],ALPHA) and math.isclose(contract['formal_component_central_interval'],FORMAL_CONFIDENCE)
 assert contract['data_version']=='data-v3';expected=contract['final_n'];assert expected=={'arc':913,'memory':640,'updates':256},'Unknown data counts/version'
 truth={t:records(DATA/t/'final.evaluator.jsonl') for t in expected};visible={t:records(DATA/t/'final.visible.jsonl') for t in expected}
 for task,n in expected.items():assert len(truth[task])==len(visible[task])==n and [r['id'] for r in truth[task]]==[r['id'] for r in visible[task]]
 conditions=f['conditions'];assert conditions['native']['type']=='forward' and not conditions['native'].get('ensemble',False)
 assert sum(c.get('kind') in ['residual','physical_step','direct_weight'] for c in conditions.values())<=2 and sum(c.get('kind')=='head' for c in conditions.values())<=1,'More than registered claim slots'
 primary_pools=['direct_weight' if c.get('kind') in ['physical_step','direct_weight'] else 'residual' for c in conditions.values() if c.get('kind') in ['residual','physical_step','direct_weight']];assert len(set(primary_pools))==len(primary_pools),'Duplicate primary pool'
 reported=json_file(RUN/'final-results.json');dirs={};state_dirs={};raw={};scores={};summaries={};readouts={};capture_counts={};head_differences={};state_coverage={};row_checks={};all_readouts={};warnings=[];row_tokenizer=None
 for name,c in conditions.items():
  folder=RUN/'trials'/c['trial']/'observations';dirs[name]=str(folder);raw[name]={};scores[name]={};tasks=['memory','updates'] if c['type']=='head' else ['arc','memory','updates']
  assert c['type'] in ['forward','row_forward','head','cpu_reference'],'Unknown condition type'
  if c['type']=='head':assert 'native' in dirs and conditions['native']['type']=='forward','Head requires completed native first'
  for task in tasks:
   rr=records(folder/f'{task}-final.jsonl');raw[name][task]=rr;scores[name][task]=metrics(rr,truth[task],head=c['type']=='head');meta=json_file(folder/f'{task}-final.meta.json')
   if c['type'] in ['forward','row_forward','cpu_reference']:
    assert meta['artifact']==c['artifact'] and meta['n']==expected[task] and meta['ensemble']==c.get('ensemble',False)
    assert meta['evaluator_version']==KNOWN_EVALUATOR_VERSION,'Unknown evaluator version'
    if c['type']=='cpu_reference':
     assert meta['prompt_evaluator_sha256']==f['hashes']['residual_open1b/evaluate.py'] and meta['runner_sha256']==f['hashes']['residual_open1b/cpu_reference.py'];tree=ast.parse((ROOT/'residual_open1b/evaluate.py').read_text());subset=ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in {'prompt','logits_to_p','validate_records','score'}],type_ignores=[]);assert meta['pure_evaluator_ast_sha256']==hashlib.sha256(ast.dump(subset,include_attributes=False).encode()).hexdigest();assert meta['backend']=='torch_cpu_originalLSQTrue' and meta['quantized_forward'] is True;assert meta['states_scope']=='normalizedfinaltokenonly;notrawloopstates'
    else:assert meta['source_sha256']==f['hashes']['residual_open1b/evaluate.py'],'Evaluator hash provenance'
    successful=[t for r,t in zip(rr,truth[task]) if 'error' not in r];readout,summary,count=load_states(folder/f'{task}-final.states.npz',successful);capture_counts[name+'/'+task]=count;state_coverage[name+'/'+task]={'expected':len(truth[task]),'stored_successful':len(readout),'unanswered':scores[name][task]['unanswered'],'all_ids_covered':len(readout)==len(truth[task])}
    all_readouts.setdefault(name,{})[task]=readout
    if task=='memory':readouts[name]=readout;summaries[name]=summary
   else:
    native_folder=Path(dirs['native']);head_meta_check(meta,c,native_folder,task,name);source_readout,_,_=load_states(native_folder/f'{task}-final.states.npz',truth[task]);weights=np.load(owned_path(c['weight_path']),allow_pickle=False);assert weights.dtype==np.float32,'Unknown runtime head dtype'
    pp,pred=independent_head(raw['native'][task],source_readout,visible[task],weights,c['alpha']);recorded=np.asarray([r['p'] for r in rr]);assert np.array_equal(pred,np.array([r['prediction'] for r in rr])),'Head predictions disagree'
    error=float(np.max(np.abs(recorded-pp)));assert error<1e-12,'Independent head probabilities disagree';head_differences[name+'/'+task]=error
    for row,source in zip(rr,raw['native'][task]):
     assert row['seconds']==source['seconds'] and row['token_layer_applications']==source['token_layer_applications'],'Head copied backbone cost mismatch'
     if 'source_native_p' in row:assert row['source_native_p']==source['p'] and row['source_native_prediction']==source['prediction']
  if c['type']=='head':summaries[name]=summaries['native'];readouts[name]=readouts['native'];state_dirs[name]=dirs['native']
  else:state_dirs[name]=str(folder)
  scores[name]['readout_summary']=summaries[name]
  if c['type']=='row_forward':
   assert not c.get('ensemble',False),'Unregistered row+ensemble combination';assert f['row_recomputation_tolerance']['probability_max_abs']==1e-4 and f['row_recomputation_tolerance']['near_tie_margin']==2e-4;program,rowmeta,construction=row_program_check(c,f)
   if c.get('development_eligible'):assert construction['nonzero'],'Identity row edit cannot be eligible'
   if row_tokenizer is None:
    from transformers import AutoTokenizer
    row_tokenizer=AutoTokenizer.from_pretrained(str(RUN/'upstream-source'),local_files_only=True,trust_remote_code=False)
   row_checks[name]={'construction':construction,'readout':check_row_probabilities(program,rowmeta,raw[name],all_readouts[name],visible,all_readouts['native'],row_tokenizer)}
  mode=c.get('artifact',{}).get('mode')
  if c['type']=='forward' and mode not in ['native','naive','residual','physical_step','layerwise_residual','layerwise_physical_step']:warnings.append('Unrecognized mode, capture count not inferred: '+str(mode))
 comparisons={};retained={};guards={};gates={}
 for name,c in conditions.items():
  if c['type']=='cpu_reference':continue
  comparisons[name]={};retained[name]={};tasks=list(raw[name]);rr=scores[name]
  for task in tasks:
   bases=list(BASE_NAMES)+[v for v in reported.get('comparisons',{}).get(name,{}).get(task,{}) if v not in BASE_NAMES];assert all(v in conditions for v in bases if v in reported.get('comparisons',{}).get(name,{}).get(task,{}))
   comparisons[name][task]={base:differences(raw[name][task],raw[base][task],truth[task]) for base in bases if base in raw and task in raw[base]}
   retained[name][task]=retention(raw[name][task],raw['native'][task],truth[task])
  summary=summaries[name];native=summaries['native'];finite=all(rr[t]['unanswered']==0 for t in tasks) and len(readouts[name])==640 and np.isfinite(readouts[name]).all();vr=summary['across_case_variance']/max(native['across_case_variance'],1e-30);er=summary['effective_rank']/max(native['effective_rank'],1e-30);noncollapsed=bool(vr>=.1 and er>=.1);eligible=bool(c.get('development_eligible',False));kind=c.get('kind');claim=False;details={}
  lo=lambda task,base:comparisons[name][task][base]['formal']['ci'][0]
  if kind in ['residual','physical_step','direct_weight']:
   assert c['type'] in ['forward','row_forward'] and c['artifact'].get('gain',1)>0,'Non-discovery primary artifact'
   if c['type']=='row_forward':assert kind=='direct_weight' and row_checks[name]['construction']['nonzero'] and row_checks[name]['construction']['family']=='arc_letter'
   else:assert c['artifact']['passes']>=2
   guard=pair_loss_guard(raw[name]['memory'],raw['native']['memory'],truth['memory']);guards[name]=guard;work=sum(rr[t]['token_layer_applications'] for t in ['arc','memory']);control=sum(scores['ensemble'][t]['token_layer_applications'] for t in ['arc','memory']);details={'arc_vs_native_lower':lo('arc','native'),'arc_vs_ensemble_lower':lo('arc','ensemble'),'memory_vs_native_lower':lo('memory','native'),'nominal_work_le_ensemble':work<=control,'memory_pair_loss_guard':guard['passed_5pp_guard']};claim=eligible and finite and noncollapsed and details['arc_vs_native_lower']>0 and details['arc_vs_ensemble_lower']>0 and details['memory_vs_native_lower']>-.05 and guard['passed_5pp_guard'] and work<=control
  elif kind=='head':
   assert c['type'] in ['head','row_forward'];
   if c['type']=='row_forward':assert row_checks[name]['construction']['nonzero'] and row_checks[name]['construction']['family']=='color'
   guard=pair_loss_guard(raw[name]['updates'],raw['native']['updates'],truth['updates']);guards[name]=guard;details={'memory_lower_vs_'+base:lo('memory',base) for base in ['native','head_random','head_shuffle']};details['updates_vs_native_lower']=lo('updates','native');details['update_pair_loss_guard']=guard['passed_5pp_guard'];claim=eligible and finite and noncollapsed and all(details['memory_lower_vs_'+base]>0 for base in ['native','head_random','head_shuffle']) and details['updates_vs_native_lower']>-.05 and guard['passed_5pp_guard']
  gates[name]={'kind':kind,'development_eligible':eligible,'finite_complete_saved_observations':bool(finite),'noncollapsed_normalized_readout':noncollapsed,'readout_variance_ratio_vs_native':vr,'readout_effective_rank_ratio_vs_native':er,'adjusted_conjunction_claim_passed':bool(claim),'details':details,'alpha_per_claim':ALPHA,'formal_central_confidence':FORMAL_CONFIDENCE}
 external={}
 for reference,c in conditions.items():
  if c['type']!='cpu_reference':continue
  assert reference in reported['conditions'] and reference in reported['dirs'],'Declared CPU reference not merged/complete'
  complete=json_file(Path(dirs[reference])/'results.json');assert complete['complete'] and complete['mode']=='final';env=json_file(Path(dirs[reference])/'environment.json');assert env['quantized_forward'] is True and env['checkpoint_sha256']==KNOWN_CHECKPOINT_SHA and env['freeze_sha256']==digest(freeze_path);assert env['parameter_dtype']=='bfloat16'
  assert 'released_default_reference' in reported and reported['released_default_reference']['name']==reference
  extra={name:{task:differences(rr,raw[reference][task],truth[task])['descriptive95'] for task,rr in tasks.items()} for name,tasks in raw.items() if name!=reference}
  external={'name':reference,'comparisons_descriptive95':extra}
 recomputed={'conditions':scores,'dirs':dirs,'state_dirs':state_dirs,'comparisons':comparisons,'retention':retained,'NI_pair_loss_guards':guards,'gates':gates};mismatches=compare_subset(recomputed,reported)
 if external:mismatches+=compare_subset(external,reported['released_default_reference'],'released_default_reference')
 result={'status':'passed' if not mismatches else 'FAILED','arithmetic_matches':not mismatches,'mismatches':mismatches,'integrity':integrity,'freeze_sha256':digest(freeze_path),'audit_script_sha256':digest(Path(__file__)),'contract_sha256':digest(RUN/'contract-v2.json'),'raw_ids_complete':True,'all_forward_state_ids_arrays_complete_finite':all(v['all_ids_covered'] and v['unanswered']==0 for v in state_coverage.values()),'forward_state_coverage':state_coverage,'head_probabilities_independently_recomputed':head_differences,'row_program_checks':row_checks,'CPU_reference_complete_and_audited':bool(external),'capture_counts_observed_not_assumed':capture_counts,'warnings':warnings,'recomputed':recomputed,'scope':'CPU raw-record/serialization arithmetic audit; no model rerun; nominal IUT/Bonferroni conditional on declared bootstrap/pair assumptions'}
 (RUN/'independent-final-audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'status':result['status'],'mismatches':mismatches,'head_errors':head_differences,'warnings':warnings}));assert not mismatches,'Final arithmetic mismatch'


def self_test():
 # No final/data/freeze access in this branch.
 y=[{'id':str(i),'gold':i%2,'group':str(i//2)} for i in range(4)]
 def rr(pred):return [{'id':str(i),'prediction':p,'p':[.8,.2] if p==0 else [.2,.8],'seconds':0.,'token_layer_applications':24} for i,p in enumerate(pred)]
 a,b=rr([0,0,0,0]),rr([1,1,1,1]);d=differences(a,b,y);assert d['descriptive95']['ci']==[0.,0.] and d['formal']['ci']==[0.,0.];assert metrics(a,y)['correct']==2 and metrics(a,y)['pair_accuracy']==0
 for bad in [a+a,[a[1],a[0],*a[2:]],a[:2]]:
  try:validate(bad,y)
  except AssertionError:pass
  else:raise AssertionError('ID guard missed')
 big=[{'id':str(i),'gold':0,'group':str(i//2)} for i in range(640)];correct=[{'id':str(i),'prediction':0,'p':[1.,0.]} for i in range(640)];g=pair_loss_guard(correct,correct,big);assert g['passed_5pp_guard'] and math.isclose(g['upper_pair_loss_probability'],1-ALPHA**(1/320),abs_tol=1e-12)
 assert retention(a,a,y)['conditional_retention']==1 and retention(a,b,y)['retained']==0
 rng=np.random.default_rng(2026112949);features=rng.normal(size=(4,2048));m=moments(features);assert m['cases']==4 and 1<=m['effective_rank']<=3.0000001
 visible=[{'options':['yellow','red','blue','green']} for _ in range(4)];native=[{'p':[.4,.4,.1,.1]} for _ in range(4)];W=rng.normal(size=(2048,4)).astype(np.float32)
 p,pred=independent_head(native,features,visible,W,0.);assert np.array_equal(p,np.array([r['p'] for r in native])) and np.all(pred==0)
 p,pred=independent_head(native,features,visible,np.zeros((2048,4),np.float32),.75);assert np.array_equal(p,np.array([r['p'] for r in native]))
 assert np.array_equal(bf16_round(np.array([1.00390625,1.01171875,-1.00390625],np.float32)),np.array([1.,1.015625,-1.],np.float32))
 original=bf16_round(rng.normal(size=(4,2048)).astype(np.float32));u=np.ones(2048);coeff=np.array([.19,-.31,-.25,.37]);delta=coeff[:,None]*u/(u@u);changed=bf16_round(original+delta.astype(np.float32));assert np.isfinite(changed).all() and np.any(changed!=original)
 assert not compare_subset({'a':[1.,2.]},{'a':[1.,2.],'extra':True}) and compare_subset({'a':1},{'a':2})
 output={'passed':True,'final_data_or_freeze_read':False,'model_calls':0,'checks':['pairedgroupcancelingchanges bootstrap95/formal','uniqueorderedID guards','pairedaccuracy','CPzero-loss closedform','retention','normalizedreadoutmoments/effectiverank','headsemanticchoicepermutation andalpha0/W0ties','numericcomparison','BF16RNE tie-to-even values','synthetic row constructionnonzero'],'script_sha256':digest(Path(__file__))}
 (RUN/'independent-audit-selftest.json').write_text(json.dumps(output,indent=2)+'\n');print(json.dumps(output))


if __name__=='__main__':
 parser=argparse.ArgumentParser();choice=parser.add_mutually_exclusive_group(required=True);choice.add_argument('--self-test',action='store_true');choice.add_argument('--authorize-final-read',action='store_true');args=parser.parse_args()
 if args.self_test:self_test()
 else:audit()
