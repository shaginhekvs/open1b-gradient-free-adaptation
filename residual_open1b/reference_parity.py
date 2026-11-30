"""Root-invoked parity probes using reviewed pinned source; never used as a benchmark.

Subcommands run separately so the PyTorch reference and MLX native model do not
coexist in memory. This module imports only stdlib until a subcommand executes.
No downloads, installs, model generation, or gradient updates are performed.
"""
from __future__ import annotations
import argparse,datetime,hashlib,importlib.util,json,math,signal,sys,time,types
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
PINNED_SOURCE={
 'modeling_open1b.py':'f7454f04b2e00560a7df4da995738010f8c619158e00e600c1a7676c85c073a5',
 'configuration_open1b.py':'8ff3f45724019fb7ca76644e28327e60af376601ced7ba94f73b7c97c253e97c',
 'config.json':'fb50855584c995ee52a9631bb4d3bc30c574199640aca8e4f07a36ba69217863'}
CHECKPOINT_SHA256='a0fb727eda6b319f4cae8cfa6749d25764143e2a717cce74a4b3e7bd79fda5fa'

def digest(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for block in iter(lambda:f.read(8<<20),b''):h.update(block)
 return h.hexdigest()

def dump(path,value):Path(path).write_text(json.dumps(value,indent=2)+'\n')

def cases(path):
 x=json.loads(Path(path).read_text());x=x['cases'] if isinstance(x,dict) else x
 assert isinstance(x,list) and x
 seen=set()
 for r in x:
  assert isinstance(r['id'],str) and r['id'] not in seen;seen.add(r['id'])
  assert isinstance(r['tokens'],list) and 0<len(r['tokens'])<=4096
  assert all(type(v) is int and 0<=v<128256 for v in r['tokens'])
 return x

def check_time_limit(seconds):
 if seconds<=0:raise ValueError('A positive job time bound is required')
 def timeout(_signum,_frame):raise TimeoutError('Parity job time budget exhausted')
 signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,seconds)

def source_module(folder):
 for name,expected in PINNED_SOURCE.items():
  if digest(folder/name)!=expected:raise ValueError('Unreviewed reference source: '+name)
 pkg='_open1b_reviewed_reference';package=types.ModuleType(pkg);package.__path__=[str(folder)];sys.modules[pkg]=package
 result={}
 for stem in ['configuration_open1b','modeling_open1b']:
  name=pkg+'.'+stem;spec=importlib.util.spec_from_file_location(name,folder/(stem+'.py'));mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod);result[stem]=mod
 return result

def start_output(args,rr):
 out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
 dump(out/'cases.json',rr)
 env={'started_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'script_sha256':digest(Path(__file__)),'cases_sha256':digest(Path(args.cases)),'case_count':len(rr),'time_bound_seconds':args.max_seconds,'scope':'fixed token-ID parity probes, not public capability evaluation','gradients_used':False}
 return out,env

def save_case(out,index,row,hidden,logits,seconds):
 import numpy as np
 hidden=np.asarray(hidden,dtype=np.float32);logits=np.asarray(logits,dtype=np.float32)
 assert hidden.shape==(2048,) and logits.shape==(128256,)
 assert np.isfinite(hidden).all() and np.isfinite(logits).all()
 np.savez(out/f'case-{index:03d}.npz',hidden=hidden,logits=logits)
 top=np.argsort(logits)[-10:][::-1].tolist()
 result={'id':row['id'],'tokens':len(row['tokens']),'seconds':seconds,'top10_token_ids':top,'top10_logits':[float(logits[i]) for i in top],'file':f'case-{index:03d}.npz'}
 print(json.dumps(result),flush=True);return result

def reference(args):
 import torch
 from safetensors import safe_open
 rr=cases(args.cases);out,env=start_output(args,rr);torch.set_num_threads(args.threads);torch.manual_seed(2026112905)
 source=Path(args.source);checkpoint=Path(args.checkpoint)
 assert checkpoint.stat().st_size==6432081672,'Unexpected original checkpoint size'
 actual=digest(checkpoint)
 if actual!=CHECKPOINT_SHA256:raise ValueError('Original checkpoint hash mismatch')
 mods=source_module(source);cfg=mods['configuration_open1b'].Open1BConfig.from_json_file(str(source/'config.json'));cfg.quantized_forward=args.quantized=='true';cfg.use_cache=False;cfg._attn_implementation='eager'
 env.update(route='pinned upstream PyTorch CPU BF16 inference',quantized_forward=cfg.quantized_forward,torch_version=torch.__version__,threads=args.threads,mask_helper_backend='eager (source calls raw SDPA itself; source class does not advertise HF SDPA dispatch)',checkpoint_sha256=actual,source_hashes=PINNED_SOURCE,weight_scale_dtype='BF16 like ordinary torch_dtype=bfloat16 loading; arithmetic float32 in source forward',readout='source full BF16 lm_head, final token only',training_stack_replay=False)
 dump(out/'environment.json',env)
 with torch.device('meta'):
  model=mods['modeling_open1b'].Open1BForCausalLM(cfg).to(dtype=torch.bfloat16)
 expected=set(model.state_dict());state={};omitted=[]
 with safe_open(str(checkpoint),framework='pt',device='cpu') as f:
  original=set(f.keys());assert len(original)==340
  for name in sorted(original):
   if name not in expected:
    assert not cfg.quantized_forward and name.endswith('.weight_scale'),name
    omitted.append(name);continue
   state[name]=f.get_tensor(name).to(dtype=torch.bfloat16,device='cpu')
 assert set(state)==expected,{'missing':sorted(expected-set(state))}
 assert len(omitted)==(0 if cfg.quantized_forward else 144)
 model.load_state_dict(state,strict=True,assign=True);del state;model.eval();assert all(p.device.type=='cpu' and p.dtype==torch.bfloat16 for p in model.parameters())
 env.update(loaded_tensors=len(expected),omitted_scale_tensors=len(omitted));dump(out/'environment.json',env)
 results=[];captured={}
 def hook(_module,_args,output):captured['last_normalized_hidden']=output[0,-1].detach().float().cpu().numpy().copy()
 handle=model.norm_out.register_forward_hook(hook)
 try:
  with torch.inference_mode():
   for i,row in enumerate(rr):
    begin=time.perf_counter();x=torch.tensor([row['tokens']],dtype=torch.long,device='cpu');y=model(input_ids=x,use_cache=False);logits=y.logits[0,-1].detach().float().cpu().numpy();hidden=captured.pop('last_normalized_hidden');results.append(save_case(out,i,row,hidden,logits,time.perf_counter()-begin));del y,x
 finally:handle.remove()
 dump(out/'results.json',{'cases':results,'complete':True,'route':env['route'],'quantized_forward':cfg.quantized_forward})

def native(args):
 import mlx.core as mx
 import numpy as np
 from mlx_lm import load
 rr=cases(args.cases);out,env=start_output(args,rr);modelpath=Path(args.model);m,t=load(str(modelpath));mx.eval(m.parameters())
 env.update(route='current native MLX body and full BF16 lm_head',model_path=str(modelpath),model_sha256=digest(modelpath/'model.safetensors'),config_sha256=digest(modelpath/'config.json'),readout='BF16 full head, not FP32 sliced benchmark head',cache=None)
 dump(out/'environment.json',env);results=[]
 for i,row in enumerate(rr):
  mx.synchronize();begin=time.perf_counter();h=m.model(mx.array([row['tokens']],dtype=mx.int32));z=m.lm_head(h[:,-1,:]);mx.eval(h,z);mx.synchronize();seconds=time.perf_counter()-begin
  results.append(save_case(out,i,row,np.asarray(h[0,-1].astype(mx.float32)),np.asarray(z[0].astype(mx.float32)),seconds))
 dump(out/'results.json',{'cases':results,'complete':True,'route':env['route']})

def compare(args):
 import numpy as np
 a=Path(args.reference);b=Path(args.candidate);aa=json.loads((a/'cases.json').read_text());bb=json.loads((b/'cases.json').read_text());assert aa==bb,'Parity inputs differ'
 assert json.loads((a/'results.json').read_text())['complete'] and json.loads((b/'results.json').read_text())['complete']
 output=[]
 for i,row in enumerate(aa):
  x=np.load(a/f'case-{i:03d}.npz');y=np.load(b/f'case-{i:03d}.npz');entry={'id':row['id'],'tokens':len(row['tokens'])}
  for kind in ['hidden','logits']:
   ref=x[kind].astype(np.float64);cand=y[kind].astype(np.float64);delta=cand-ref
   entry[kind]={'relative_l2':float(np.linalg.norm(delta)/max(np.linalg.norm(ref),1e-30)),'rms_difference':float(np.sqrt(np.mean(delta**2))),'max_absolute_difference':float(np.max(np.abs(delta))),'cosine':float(np.dot(ref,cand)/max(np.linalg.norm(ref)*np.linalg.norm(cand),1e-30))}
  p=x['logits'].astype(np.float64);q=y['logits'].astype(np.float64);lp=p-(p.max()+np.log(np.exp(p-p.max()).sum()));lq=q-(q.max()+np.log(np.exp(q-q.max()).sum()));entry['distribution']={'KL_reference_to_candidate_nats':float(np.sum(np.exp(lp)*(lp-lq))),'top1_match':bool(p.argmax()==q.argmax()),'top10_overlap_fraction':len(set(np.argsort(p)[-10:])&set(np.argsort(q)[-10:]))/10}
  output.append(entry)
 result={'reference':str(a),'candidate':str(b),'cases':output,'case_count':len(output),'top1_matches':sum(r['distribution']['top1_match'] for r in output),'scope':'descriptive final-token parity on synthetic fixed-ID probes; no post-hoc tolerance or model-quality conclusion','reference_environment':json.loads((a/'environment.json').read_text()),'candidate_environment':json.loads((b/'environment.json').read_text())}
 dest=Path(args.output)
 if dest.exists():raise FileExistsError(dest)
 dump(dest,result);print(json.dumps(result,indent=2))

def main():
 p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True)
 for name in ['reference','native']:
  q=sub.add_parser(name);q.add_argument('--cases',required=True);q.add_argument('--output',required=True);q.add_argument('--max-seconds',type=int,default=900)
  if name=='reference':q.add_argument('--source',required=True);q.add_argument('--checkpoint',required=True);q.add_argument('--quantized',choices=['true','false'],required=True);q.add_argument('--threads',type=int,default=1)
  else:q.add_argument('--model',default=str(ROOT/'models/open1b-sft-mlx-bf16'))
 q=sub.add_parser('compare');q.add_argument('--reference',required=True);q.add_argument('--candidate',required=True);q.add_argument('--output',required=True)
 args=p.parse_args()
 if args.command!='compare':check_time_limit(args.max_seconds)
 {'reference':reference,'native':native,'compare':compare}[args.command](args)
if __name__=='__main__':main()
