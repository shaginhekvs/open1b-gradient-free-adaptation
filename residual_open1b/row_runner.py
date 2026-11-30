"""Reserved sparse-row/bias controls on immutable native cached features.

No trial allocation or final cases. Per-case MLX F32 alias GEMMs reproduce the
frozen evaluator's shape and aggregation, then labels enter only after writes.
"""
import argparse,hashlib,json,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from residual_open1b.campaign import RUN,ROOT,dump
from residual_open1b.row_program import FAMILIES,make_program,save_program,load_program,apply_rows,reset_rows,bf16_values,array_sha,sha

def rows(path):return [json.loads(x) for x in Path(path).read_text().splitlines()]
def source_rows(ids):
 from safetensors import safe_open
 import mlx.core as mx
 with safe_open(str(RUN/'upstream-source/model.safetensors'),framework='np') as f:
  ss=f.get_slice('embedding.output.weight');parts=[ss[int(i):int(i)+1,:] for i in ids]
 raw=np.concatenate(parts).astype(np.float32);out=mx.array(raw).astype(mx.bfloat16).astype(mx.float32);mx.eval(out);out=np.asarray(out).copy()
 if not np.array_equal(out,bf16_values(raw)):raise ValueError('Original BF16 row cast differs from CPU check')
 return out

def alias_freeze(tok):
 from residual_open1b.data import load
 from residual_open1b.evaluate import prompt
 maps={f:{c:set() for c in cc} for f,cc in FAMILIES.items()};prompt_hashes=[]
 for task in ['arc','memory','updates']:
  for row in load(task,'calibration'):
   _,aliases,order,h=prompt(tok,row);prompt_hashes.append(h)
   for i,aa in enumerate(aliases):
    family='arc_letter' if task=='arc' else 'color';c=chr(65+i) if task=='arc' else row['options'][order[i]]
    if c in maps[family]:maps[family][c].update(aa)
 maps={f:{c:sorted(ids) for c,ids in mm.items()} for f,mm in maps.items()}
 # Unedited E-Z are frozen independently of selection/test choice counts.
 probe={'id':'fixed_alias_probe','task_kind':'arc','prompt':'Readout alias probe.','options':[str(i) for i in range(26)]};_,aa,_,_=prompt(tok,probe)
 readout={chr(65+i):v for i,v in enumerate(aa)}|maps['color']
 for c,ids in maps['arc_letter'].items():
  if not set(ids).issubset(readout[c]):raise ValueError('Canonical letter alias probe differs from calibration')
  readout[c]=sorted(set(readout[c])|set(ids))
 color_ids=set(i for ids in maps['color'].values() for i in ids);letter_ids=set(i for ids in maps['arc_letter'].values() for i in ids)
 if color_ids.intersection(letter_ids):raise ValueError('Conflicting cross-family alias IDs')
 return {'edited_aliases':maps,'readout_aliases':readout,'calibration_prompt_hashes':prompt_hashes,'extra_letter_policy':'E-Z frozen by synthetic tokenizer-only probe; no coefficients authored','labels_used':False}

def synthetic_put_check():
 import mlx.core as mx
 # No language model: exercise functional put/reset on a small BF16 head.
 a=np.arange(12*2048,dtype=np.float32).reshape(12,2048)/128;arr=mx.array(a).astype(mx.bfloat16);mx.eval(arr);base=np.asarray(arr.astype(mx.float32)).copy();ids=np.array([1,3],dtype=np.int32);new=bf16_values(base[ids]+.5);p={'token_ids':ids,'row_values_f32':new,'original_rows_f32':base[ids],'metadata':{'shape':[12,2048],'edited_rows_sha256':array_sha(new)}};m=SimpleNamespace(lm_head=SimpleNamespace(weight=arr));apply_rows(m,p);got=np.asarray(m.lm_head.weight.astype(mx.float32));expected=base.copy();expected[ids]=new;assert np.array_equal(got,expected);assert np.array_equal(np.asarray(arr.astype(mx.float32)),base);assert apply_rows(m,p)['cached'];reset_rows(m);assert m.lm_head.weight is arr;reset_rows(m,release=True)
 return {'functional_put_exact':True,'original_array_unchanged':True,'idempotence':True,'reset_original_identity':True,'shape':[12,2048]}

def phase_check(f):
 for rel,h in f['hashes'].items():
  if sha(ROOT/rel)!=h:raise ValueError('Sparse phase frozen file drift:'+rel)
 st=(RUN/'upstream-source/model.safetensors').stat();assert {'size':st.st_size,'mtime_ns':st.st_mtime_ns}==f['checkpoint_stat']

def evaluate_cached(native,program,bias,all_ids,all_original,freeze,outfolder):
 import mlx.core as mx
 from residual_open1b.data import load
 from residual_open1b.evaluate import prompt,logits_to_p,score,VERSION
 from transformers import AutoTokenizer
 tok=AutoTokenizer.from_pretrained(str(RUN/'upstream-source'),local_files_only=True,trust_remote_code=False);outfolder=Path(outfolder);outfolder.mkdir(parents=True,exist_ok=True);position={int(i):j for j,i in enumerate(all_ids)};edited=all_original.copy();coeff=np.zeros(len(all_ids),dtype=np.float32);meta=program['metadata']
 for i,rid in enumerate(program['token_ids']):edited[position[int(rid)]]=program['row_values_f32'][i];coeff[position[int(rid)]]=meta['token_coefficients'][i]
 use_rows=all_original if bias else edited;result={};checks=[]
 for task in ['arc','memory','updates']:
  result[task]={}
  for split in ['calibration','selection']:
   phase_check(freeze);path=Path(native)/f'{task}-{split}.jsonl';base=rows(path);state=path.with_suffix('.states.npz');env=json.loads(path.with_suffix('.meta.json').read_text());assert env['evaluator_version']==VERSION and env['artifact']['mode']=='native' and env['artifact']['passes']==1 and env['artifact'].get('gain',1)==1 and not env['ensemble'];assert env['source_sha256']==freeze['hashes']['residual_open1b/evaluate.py']
   with np.load(state,allow_pickle=False) as z:X=z['readout'].copy();ids=z['ids'].tolist()
   diagnostics=[];visible=load(task,split);assert ids==[r['id'] for r in base]==[r['id'] for r in visible];assert X.shape==(len(base),2048) and np.isfinite(X).all();records=[];out=outfolder/f'{task}-{split}.jsonl';assert not out.exists(),out
   with out.open('w') as f:
    for i,(r,v) in enumerate(zip(base,visible)):
     assert 'error' not in r
     _,aliases,order,h=prompt(tok,v);assert h==r['prompt_sha256'];needed=sorted(set(j for aa in aliases for j in aa));ix=[]
     for alias_set,k in zip(aliases,range(len(order))):
      key=chr(65+k) if task=='arc' else v['options'][order[k]]
      if not set(alias_set).issubset(freeze['aliases']['readout_aliases'][key]):raise ValueError('Previously unfrozen readout alias')
     ix=[position[j] for j in needed];remap={j:k for k,j in enumerate(needed)};x=mx.array(X[i:i+1],dtype=mx.float32);original_head=mx.array(all_original[ix],dtype=mx.float32);z0=x@original_head.T;mx.eval(z0);p0=logits_to_p(np.asarray(z0)[0],[[remap[j] for j in aa] for aa in aliases]);p0_order=np.zeros(len(order));p0_order[order]=p0
     if not np.array_equal(p0_order,np.asarray(r['p'])) or int(p0_order.argmax())!=r['prediction']:raise ValueError('Cached native probability reconstruction is not exact')
     head=mx.array(use_rows[ix],dtype=mx.float32);zz=x@head.T
     if bias:zz=zz+mx.array(coeff[ix][None,:],dtype=mx.float32)
     mx.eval(zz);zznp=np.asarray(zz)[0];z0np=np.asarray(z0)[0];unedited=coeff[ix]==0
     if not np.array_equal(zznp[unedited],z0np[unedited]):raise ValueError('Fixed-hidden unedited alias raw logits changed')
     uf=np.asarray(program['raw_mean'],dtype=np.float64);rho=float(np.asarray(X[i],dtype=np.float64)@uf/meta['original_mean_denominator_f64']);use=coeff[ix]!=0
     desired=coeff[ix].astype(np.float64)*(1. if bias else rho)
     algebraic=coeff[ix].astype(np.float64) if bias else np.asarray(X[i],dtype=np.float64)@(edited[ix].astype(np.float64)-all_original[ix].astype(np.float64)).T
     diag={'id':r['id'],'rho':rho,'edited_alias_ids':[j for j,on in zip(needed,use) if on],'desired_shift':desired[use].tolist(),'actual_h_deltaW_shift':algebraic[use].tolist(),'observed_F32_logit_difference':(zznp-z0np)[use].tolist(),'unedited_evaluated_alias_logits_exact':True};diagnostics.append(diag)
     pp=logits_to_p(np.asarray(zz)[0],[[remap[j] for j in aa] for aa in aliases]);p=np.zeros(len(order));p[order]=pp
     rr=r|{'p':p.tolist(),'prediction':int(p.argmax()),'row_program_id':meta['id'],'row_program_kind':'direct_alias_logit_bias_control' if bias else 'actual_BF16_original_output_row_edit','source_native_prediction':r['prediction'],'source_native_p':r['p'],'cached_feature_sha256':array_sha(X[i]),'no_new_backbone_forward':True,'row_diagnostics':diag};records.append(rr);f.write(json.dumps(rr)+'\n')
   result[task][split]=score(records,load(task,split,'evaluator'));errors=np.array([a-b for d in diagnostics for a,b in zip(d['actual_h_deltaW_shift'],d['desired_shift'])]);gemm_errors=np.array([a-b for d in diagnostics for a,b in zip(d['observed_F32_logit_difference'],d['desired_shift'])]);rhos=[d['rho'] for d in diagnostics];mechanism={'rho_min':min(rhos),'rho_max':max(rhos),'rho_mean':float(np.mean(rhos)),'edited_alias_observations':len(errors),'actual_h_deltaW_vs_desired_RMSE':float(np.sqrt(np.mean(errors**2))) if len(errors) else None,'actual_h_deltaW_vs_desired_max_abs':float(np.max(np.abs(errors))) if len(errors) else None,'F32_observed_shift_vs_desired_RMSE':float(np.sqrt(np.mean(gemm_errors**2))) if len(errors) else None,'F32_observed_shift_vs_desired_max_abs':float(np.max(np.abs(gemm_errors))) if len(errors) else None,'unedited_evaluated_alias_raw_logits_exact':True,'not_general_generation_locality':True};dump(outfolder/f'{task}-{split}.mechanism.json',mechanism);checks.append({'task':task,'split':split,'native_reconstruction_exact':True,'n':len(records)});dump(out.with_suffix('.meta.json'),{'artifact':meta,'bias_control':bias,'native_source_jsonl_sha256':sha(path),'native_source_states_sha256':sha(state),'evaluator_version':VERSION,'runner_sha256':sha(Path(__file__)),'program_npz_sha256':meta.get('npz_sha256'),'no_new_backbone_forward':True,'prediction_labels_read':False,'labels_loaded_after_prediction_write':True,'timing_scope':'native recordedforwardtimes reused; cachedheadreadout not service latency','source_features':'immutable raw native normalized readout; no unitL2 normalization','native_reconstruction_exact':True,'mechanism':mechanism})
 return result,checks

def main():
 p=argparse.ArgumentParser();p.add_argument('--execute',action='store_true',help='Root authorization required; uses pre-reserved R041-R044');args=p.parse_args()
 if not args.execute:raise SystemExit('No execution without root-authorized --execute')
 from transformers import AutoTokenizer
 proposal_path=RUN/'sparse-row-proposal.json';proposal=json.loads(proposal_path.read_text());packet=RUN/'calibration-packet-v2.json';assert sha(packet)==proposal['construction_input']['sha256'];base=json.loads((RUN/'baseline-development.json').read_text());native=RUN/'trials'/base['trial']/'observations';tok=AutoTokenizer.from_pretrained(str(RUN/'upstream-source'),local_files_only=True,trust_remote_code=False);aliases=alias_freeze(tok)
 files=[Path(__file__),ROOT/'residual_open1b/row_program.py',proposal_path,packet,RUN/'sparse-row-provenance.json',RUN/'sparse-phase-plan.json',RUN/'contract-v3-addendum.json',RUN/'sparse-phase-prereg-review.json',RUN/'calibration-unlabeled-rawmean-colour.npy',RUN/'calibration-unlabeled-rawmean-arc.npy',RUN/'baseline-development.json']
 dev=json.loads((RUN/'development-freeze.json').read_text())
 files += [ROOT/rel for rel in dev['core_hashes']]
 for task in ['arc','memory','updates']:
  for split in ['calibration','selection']:
   stem=native/f'{task}-{split}';files.extend([stem.with_suffix('.jsonl'),stem.with_suffix('.meta.json'),stem.with_suffix('.states.npz')]);files.extend([RUN/'data-v3'/task/f'{split}.{kind}.jsonl' for kind in ['visible','evaluator']])
 files += [RUN/'upstream-source'/name for name in ['tokenizer.json','tokenizer_config.json','chat_template.jinja']]
 st=(RUN/'upstream-source/model.safetensors').stat();freeze={'hashes':{str(f.relative_to(ROOT)):sha(f) for f in files},'aliases':aliases,'checkpoint_stat':{'size':st.st_size,'mtime_ns':st.st_mtime_ns},'scope':'calibration/selection only; no labels enter row construction','reserved_trials':{'color':'R041','arc_letter':'R042','bias_color':'R043','bias_arc_letter':'R044'}};fp=RUN/'sparse-phase-freeze.json';assert not fp.exists();dump(fp,freeze);phase_check(freeze)
 checks=synthetic_put_check();dump(RUN/'trials/R041/synthetic-put-check.json',checks)
 all_ids=sorted(set(i for ids in aliases['readout_aliases'].values() for i in ids));original=source_rows(all_ids);pos={i:j for j,i in enumerate(all_ids)};programs={}
 for family,mean_name in [('color','calibration-unlabeled-rawmean-colour.npy'),('arc_letter','calibration-unlabeled-rawmean-arc.npy')]:
  mean_path=RUN/mean_name;expected=proposal['actual_weight_edit']['family_mean_hashes_from_packet'][family];assert sha(mean_path)==expected;u=np.load(mean_path,allow_pickle=False);mapping=aliases['edited_aliases'][family];ids=sorted(i for a in mapping.values() for i in a);program=make_program(family,mapping,original[[pos[i] for i in ids]],u,proposal,{'proposal_sha256':sha(proposal_path),'mean_file':str(mean_path),'mean_file_sha256':expected,'source_checkpoint_stat':freeze['checkpoint_stat'],'phase_freeze_sha256':sha(fp)});tid=freeze['reserved_trials'][family];path=RUN/'trials'/tid/'row-program.npz';save_program(path,program);programs[family]=(load_program(path),str(path))
 out={}
 for family,bias,tid in [('color',False,'R041'),('arc_letter',False,'R042'),('color',True,'R043'),('arc_letter',True,'R044')]:
  phase_check(freeze);program,path=programs[family];result,reconstruction=evaluate_cached(native,program,bias,all_ids,original,freeze,RUN/'trials'/tid/'observations');entry={'trial':tid,'artifact':{'id':('bias_' if bias else '')+program['metadata']['id'],'type':'bias_control' if bias else 'row_forward','family':family,'row_program_path':path,'mode':'native','passes':1,'start':10,'end':14,'gain':1.0},'row_program_path':path,'results':result,'construction':program['metadata'],'native_reconstruction_checks':reconstruction,'bias_control':bias};dump(RUN/'trials'/tid/'artifact.json',entry['artifact']);dump(RUN/'trials'/tid/'row-execution.json',entry);out[tid]=entry;dump(RUN/'sparse-development.json',out);phase_check(freeze);print(json.dumps({'trial':tid,'family':family,'bias':bias,'selection':{t:s['selection']['accuracy'] for t,s in result.items()}}),flush=True)
 agreement={}
 for family,tid,bid in [('color','R041','R043'),('arc_letter','R042','R044')]:
  agreement[family]={}
  for task in ['arc','memory','updates']:
   agreement[family][task]={}
   for split in ['calibration','selection']:
    a=rows(RUN/'trials'/tid/'observations'/f'{task}-{split}.jsonl');b=rows(RUN/'trials'/bid/'observations'/f'{task}-{split}.jsonl');assert [r['id'] for r in a]==[r['id'] for r in b];same=sum(x['prediction']==y['prediction'] for x,y in zip(a,b));agreement[family][task][split]={'n':len(a),'prediction_agreement':same,'prediction_agreement_fraction':same/len(a),'max_abs_probability_difference':float(max(np.max(np.abs(np.array(x['p'])-y['p'])) for x,y in zip(a,b)))}
 dump(RUN/'sparse-row-vs-bias-agreement.json',agreement)
 dump(RUN/'sparse-completion.json',{'trials':list(out),'root_must_finish_ledger':True,'all_original_reconstructions_exact':True,'synthetic_functional_put':checks,'row_vs_bias_agreement':agreement,'freeze_sha256':sha(fp)});print('SPARSE_PHASE_DONE',flush=True)
if __name__=='__main__':main()
