"""Optional root-invoked original-source LSQ CPU control, never an MLX route.

No model is imported or constructed on module import. The root must reserve a
trial and admit the three fixed numerical probes before a final control run.
Original source tensors stay BF16; exact rounded weight grids are cached as
int8 outside nn.Module, then cast to FP32 only on use. A private norm_out hook
stops the source forward before the full-vocabulary sequence head.
"""
from __future__ import annotations
import argparse,ast,datetime,hashlib,json,os,re,resource,sys,threading,time,traceback,types,weakref
from pathlib import Path
import numpy as np
from residual_open1b.reference_parity import ROOT,PINNED_SOURCE,CHECKPOINT_SHA256,digest,source_module
RUN=ROOT/'research/residual-open1b'
SOURCE=RUN/'upstream-source'
PARITY_CASES_SHA256='a22af648b5184ac7367aa8062c052caece21cbe421bb16d3e908f38c6c5524a8'
_CACHE=weakref.WeakKeyDictionary()
_CACHE_STATS={'builds':0,'hits':0,'untracked_version_bypasses':0}

class _HiddenReady(Exception):
    """Private sentinel; only its exact raised instance is swallowed."""

def dump(path,value):
    Path(path).write_text(json.dumps(value,indent=2)+'\n')

def clear_weight_cache():
    _CACHE.clear()
    for key in _CACHE_STATS:_CACHE_STATS[key]=0

def _version(tensor):
    try:return tensor._version
    except RuntimeError:return None

def _signature(weight,scale):
    return (id(weight),_version(weight),tuple(weight.shape),str(weight.dtype),str(weight.device),
            id(scale),_version(scale),tuple(scale.shape),str(scale.dtype),str(scale.device))

def _cached_linear_forward(self,x):
    import torch
    import torch.nn.functional as F
    # Source operation order is unchanged. No FP32 weight matrix is retained.
    scale=self.weight_scale.float().abs().clamp_min(1e-12)
    signature=_signature(self.weight,self.weight_scale)
    tracked=signature[1] is not None and signature[6] is not None
    entry=_CACHE.get(self) if tracked else None
    if entry is not None and entry['signature']==signature and entry['weight'] is self.weight and entry['scale'] is self.weight_scale:
        grid=entry['grid'];_CACHE_STATS['hits']+=1
    else:
        rounded=(self.weight.float()/scale.unsqueeze(1)).clamp(-127.0,127.0).round()
        grid=rounded.to(dtype=torch.int8);del rounded
        if tracked:
            _CACHE[self]={'signature':signature,'weight':self.weight,'scale':self.weight_scale,'grid':grid}
            _CACHE_STATS['builds']+=1
        else:_CACHE_STATS['untracked_version_bypasses']+=1
    wq=grid.float()
    xf=x.float();x_scale=xf.abs().amax().clamp_min(1e-12)/127.0
    xq=(xf/x_scale).round().clamp(-127.0,127.0)
    result=F.linear(xq,wq)*(x_scale*scale)
    return result.to(x.dtype)

def cache_summary():
    return dict(_CACHE_STATS,entries=len(_CACHE),int8_grid_bytes=sum(v['grid'].numel()*v['grid'].element_size() for v in _CACHE.values()),
                retained_fp32_grid_bytes=0,invalidation='parameter identity+tensor version+shape/dtype/device; untracked versions bypass cache',
                unsafe_data_mutation_policy='Explicit clear_weight_cache required after .data/storage mutations that bypass version counters')

def _peak_rss_bytes():
    value=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform=='darwin' else value*1024)

def shared_evaluator(path):
    """Compile only frozen pure scoring functions, without importing MLX."""
    names={'prompt','logits_to_p','validate_records','score'}
    tree=ast.parse(Path(path).read_text());functions=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name in names]
    if {n.name for n in functions}!=names:raise ValueError('Frozen evaluator pure API changed')
    version=None
    for n in tree.body:
        if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='VERSION' for t in n.targets):version=ast.literal_eval(n.value)
    if not isinstance(version,str):raise ValueError('Missing evaluator version')
    subset=ast.Module(body=functions,type_ignores=[]);namespace={'np':np,'hashlib':hashlib,'json':json}
    exec(compile(ast.fix_missing_locations(subset),str(path)+'[pure_functions]','exec'),namespace)
    return types.SimpleNamespace(**{n:namespace[n] for n in names},version=version,source_sha256=digest(path),
                                 function_ast_sha256=hashlib.sha256(ast.dump(subset,include_attributes=False).encode()).hexdigest())

def freeze_check(path,checkpoint,expected_sha=None):
    if expected_sha is not None and digest(path)!=expected_sha:raise ValueError('Freeze file itself changed')
    f=json.loads(Path(path).read_text());hashes={}
    for key in ['hashes','core_hashes','small_input_hashes','source_hashes','data_hashes','weight_hashes']:
        part=f.get(key,{})
        if isinstance(part,dict):hashes.update(part)
    if not hashes:raise ValueError('Freeze contains no input/source hashes')
    for rel,expected in hashes.items():
        p=Path(rel) if Path(rel).is_absolute() else ROOT/rel
        if digest(p)!=expected:raise ValueError('Frozen input/source drift: '+rel)
    st=checkpoint.stat();expected=f.get('checkpoint_stat')
    if expected:
        if st.st_size!=expected['size'] or st.st_mtime_ns!=expected['mtime_ns']:raise ValueError('Frozen checkpoint stat changed')
    return f,hashes

def load_model(checkpoint):
    """Reviewed source, CPU only, all340 original keys strictly loaded as BF16."""
    import torch
    from safetensors import safe_open
    from transformers import AutoTokenizer
    torch.set_num_threads(4);torch.manual_seed(2026112905)
    if checkpoint.stat().st_size!=6432081672 or digest(checkpoint)!=CHECKPOINT_SHA256:raise ValueError('Pinned original checkpoint mismatch')
    modules=source_module(SOURCE)
    cfg=modules['configuration_open1b'].Open1BConfig.from_json_file(str(SOURCE/'config.json'))
    cfg.quantized_forward=True;cfg.use_cache=False;cfg._attn_implementation='eager'
    with torch.device('meta'):
        model=modules['modeling_open1b'].Open1BForCausalLM(cfg).to(dtype=torch.bfloat16)
    expected=set(model.state_dict());weights={}
    with safe_open(str(checkpoint),framework='pt',device='cpu') as sf:
        if set(sf.keys())!=expected or len(expected)!=340:raise ValueError('Original default tensor inventory mismatch')
        for name in sorted(expected):weights[name]=sf.get_tensor(name).to(dtype=torch.bfloat16,device='cpu')
    model.load_state_dict(weights,strict=True,assign=True);del weights;model.eval()
    if not all(p.device.type=='cpu' and p.dtype==torch.bfloat16 for p in model.parameters()):raise ValueError('Unexpected parameter route')
    clear_weight_cache();patched=0
    for module in model.modules():
        if isinstance(module,modules['modeling_open1b'].Open1BLinear) and module.weight_scale is not None:
            module.forward=types.MethodType(_cached_linear_forward,module);patched+=1
    if patched!=144 or len(model.state_dict())!=340:raise ValueError('Unexpected cache module count or registered tensors')
    tokenizer=AutoTokenizer.from_pretrained(str(SOURCE),trust_remote_code=False,local_files_only=True)
    return model,tokenizer,{'torch_version':torch.__version__,'threads':torch.get_num_threads(),'source_tensor_count':340,
                           'cached_linear_count':patched,'parameter_dtype':'bfloat16','quantized_forward':True,
                           'source_hashes':PINNED_SOURCE,'checkpoint_sha256':CHECKPOINT_SHA256}

def normalized_hidden(model,tokens):
    import torch
    captured={};sentinel=_HiddenReady('normalized final token captured')
    def stop(_module,_inputs,output):
        captured['hidden']=output[0,-1].detach().clone()
        raise sentinel
    handle=model.norm_out.register_forward_hook(stop)
    try:
        with torch.inference_mode():
            model(input_ids=torch.tensor([tokens],dtype=torch.long,device='cpu'),use_cache=False)
        raise RuntimeError('Source forward did not reach the intercept hook')
    except _HiddenReady as error:
        if error is not sentinel:raise
    finally:
        handle.remove();sentinel.__traceback__=None
    hidden=captured.pop('hidden')
    if tuple(hidden.shape)!=(2048,):raise ValueError('Unexpected normalized readout shape')
    return hidden

def selected_logits(model,hidden,ids):
    import torch
    import torch.nn.functional as F
    with torch.inference_mode():
        rows=model.embedding.output.weight[torch.tensor(ids,dtype=torch.long,device='cpu')].float()
        logits=F.linear(hidden.float().unsqueeze(0),rows)[0]
    return logits.detach().cpu().numpy()

def _check_tokens(tokens):
    if not isinstance(tokens,list) or not 0<len(tokens)<=4096 or any(type(i) is not int or not 0<=i<128256 for i in tokens):raise ValueError('Invalid input token IDs')

def prediction(model,tok,evaluator,row):
    tokens,aliases,order,prompt_hash=evaluator.prompt(tok,row)
    poisoned=row|{'id':'POISON','gold':999,'group':'POISON','distractor_sentences':999,'query_name':'POISON'}
    if evaluator.prompt(tok,poisoned)[0]!=tokens:raise ValueError('Visible metadata guard failed')
    common={'id':row['id'],'tokens':len(tokens),'edit_reset_seconds':0.0,'token_layer_applications':len(tokens)*24,
            'prompt_sha256':prompt_hash,'token_ids_sha256':hashlib.sha256(json.dumps(tokens).encode()).hexdigest()}
    if len(tokens)>4096:return common|{'error':'context_cap','seconds':0.0},None
    _check_tokens(tokens);all_ids=sorted({i for aa in aliases for i in aa});mapping={i:k for k,i in enumerate(all_ids)}
    begin=time.perf_counter();hidden=normalized_hidden(model,tokens);logits=selected_logits(model,hidden,all_ids)
    readout=hidden.float().cpu().numpy().copy();seconds=time.perf_counter()-begin
    common['seconds']=seconds
    if not np.isfinite(readout).all() or not np.isfinite(logits).all():return common|{'error':'nonfinite_logits_or_readout'},None
    pp=evaluator.logits_to_p(logits,[[mapping[i] for i in aa] for aa in aliases]);probabilities=np.zeros(len(order));probabilities[order]=pp
    if not np.isfinite(probabilities).all():return common|{'error':'nonfinite_probabilities'},None
    return common|{'p':probabilities.tolist(),'prediction':int(np.argmax(probabilities)),
                   'diagnostics':{'backend':'torch_cpu_originalLSQTrue','layer_applications':24,'quantized_forward':True,
                                  'cache_mode':'None;fullprefix','hook':'private norm_out sentinel before vocabulary head',
                                  'capture_scope':'normalizedfinaltokenonly;notrawloopstates'}},readout

def read_visible(task,split):
    p=RUN/'data-v3'/task/(split+'.visible.jsonl');rows=[json.loads(x) for x in p.read_text().splitlines()]
    if len({r['id'] for r in rows})!=len(rows):raise ValueError('Duplicate visible IDs')
    for row in rows:
        if set(row)!={'id','prompt','options'}:raise ValueError('Unexpected model-visible fields')
    return [r|{'task_kind':task} for r in rows]

def read_truth(task,split):
    return [json.loads(x) for x in (RUN/'data-v3'/task/(split+'.evaluator.jsonl')).read_text().splitlines()]

def run_task(model,tok,evaluator,task,folder,artifact):
    rows=read_visible(task,'final');out=folder/(task+'-final.jsonl')
    if out.exists():raise FileExistsError(out)
    records=[];features=[];ids=[];begin=time.perf_counter()
    with out.open('x') as handle:
        for index,row in enumerate(rows):
            record,hidden=prediction(model,tok,evaluator,row);records.append(record);handle.write(json.dumps(record)+'\n');handle.flush()
            if hidden is not None:features.append(hidden);ids.append(row['id'])
            if index%16==0:print(json.dumps({'backend':'torch_cpu_originalLSQTrue','task':task,'done':index+1,'n':len(rows),'seconds':time.perf_counter()-begin,'peak_rss_bytes':_peak_rss_bytes()}),flush=True)
        os.fsync(handle.fileno())
    # Gold data is not loaded until EVERY prediction for this task is on disk.
    if features:
        readouts=np.asarray(features,dtype=np.float32)
        np.savez_compressed(out.with_suffix('.states.npz'),states=readouts[:,None,:],anchors=readouts,readout=readouts,ids=np.asarray(ids))
    meta={'artifact':artifact,'task':task,'split':'final','n':len(rows),'ensemble':False,
          'backend':'torch_cpu_originalLSQTrue','quantized_forward':True,'runner_sha256':digest(Path(__file__)),
          'prompt_evaluator_sha256':evaluator.source_sha256,'pure_evaluator_ast_sha256':evaluator.function_ast_sha256,
          'evaluator_version':evaluator.version,'wall_seconds':time.perf_counter()-begin,
          'states_scope':'normalizedfinaltokenonly;notrawloopstates','state_shape':'[N,1,2048] normalizedreadout repeated solelyforcontrolcompatibility',
          'anchors_scope':'same normalizedfinaltoken, not originalwindowanchor','readout_scope':'[N,2048] actual source norm_out output',
          'labels_in_input':False,'labels_loaded_after_complete_task_predictions_written':True,
          'head_readout':'original untied BF16 head selected rows castFP32, same conditionalalias scoring policy as frozenMLXevaluator',
          'timing_scope':'CPUforward+cachewarmup/cast+normalizedreadoutcopy+selectedF32head; notservice latency orFLOPexact',
          'nominal_layer_work':24,'cache':cache_summary(),'peak_rss_bytes':_peak_rss_bytes()}
    dump(out.with_suffix('.meta.json'),meta)
    truth=read_truth(task,'final');return evaluator.score(records,truth)

def admission(model,tok,evaluator,folder,reference):
    casefile=RUN/'parity-cases.json'
    if digest(casefile)!=PARITY_CASES_SHA256:raise ValueError('Fixed parity probes changed')
    cases=json.loads(casefile.read_text())['cases'];expected=json.loads((reference/'cases.json').read_text())
    if cases!=expected or len(cases)!=3 or [len(r['tokens']) for r in cases]!=[32,128,513]:raise ValueError('Only the three original numerical probes are admitted')
    if not json.loads((reference/'results.json').read_text())['complete']:raise ValueError('Reference probes incomplete')
    environment=json.loads((reference/'environment.json').read_text())
    if environment.get('quantized_forward') is not True or environment.get('checkpoint_sha256')!=CHECKPOINT_SHA256:raise ValueError('Wrong original default reference')
    # Fixed alias IDs are derived without benchmark rows or labels.
    aliases=[]
    for letter in ['A','B','C','D']:
        tokenids=tok.encode(letter,add_special_tokens=False)
        if len(tokenids)!=1:raise ValueError('Probe letter not single token')
        aliases.append(tokenids[0])
    reference_hashes={name:digest(reference/name) for name in ['environment.json','results.json','cases.json']+[f'case-{i:03d}.npz' for i in range(3)]}
    details=[]
    for index,row in enumerate(cases):
        _check_tokens(row['tokens']);begin=time.perf_counter();hidden=normalized_hidden(model,row['tokens']);actual=hidden.float().cpu().numpy().copy()
        prior=np.load(reference/f'case-{index:03d}.npz',allow_pickle=False)['hidden'].astype(np.float32)
        logits=selected_logits(model,hidden,aliases);seconds=time.perf_counter()-begin;delta=actual.astype(float)-prior.astype(float)
        # This expected readout uses the SAVED original hidden, not another forward.
        import torch
        expected_logits=selected_logits(model,torch.from_numpy(prior),aliases)
        np.savez(folder/f'case-{index:03d}.npz',hidden=actual,alias_logits=logits,alias_ids=np.asarray(aliases))
        result={'id':row['id'],'tokens':len(row['tokens']),'seconds':seconds,'hidden_max_abs_difference':float(np.max(np.abs(delta))),
                'hidden_relative_l2':float(np.linalg.norm(delta)/max(np.linalg.norm(prior.astype(float)),1e-30)),
                'hidden_exact':bool(np.array_equal(actual,prior)),'alias_F32_logits_max_difference_from_reference_hidden':float(np.max(np.abs(logits-expected_logits))),
                'cache':cache_summary(),'peak_rss_bytes':_peak_rss_bytes()};details.append(result);print(json.dumps(result),flush=True)
    if any(digest(reference/name)!=h for name,h in reference_hashes.items()):raise ValueError('Saved numerical reference changed during admission')
    result={'reference_file_hashes':reference_hashes,'complete':True,'admitted_exact_hidden':all(r['hidden_exact'] for r in details),'cases':details,
            'scope':'cached sourceLSQ CPU hidden versus saved uncached originalforward; no task quality or finaldata',
            'reference_threads':environment.get('threads'),'candidate_threads':4,'reference_environment_sha256':digest(reference/'environment.json'),
            'pure_prompt_evaluator_sha256':evaluator.source_sha256,'cache':cache_summary()}
    dump(folder/'admission.json',result);return result

def main():
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['admit','final']);parser.add_argument('--trial',required=True);parser.add_argument('--output',required=True);parser.add_argument('--freeze',required=True);parser.add_argument('--max-seconds',required=True,type=int);parser.add_argument('--reference',default=str(RUN/'parity-reference-lsq'));args=parser.parse_args()
    if not re.fullmatch(r'R[0-9]{3}',args.trial):raise ValueError('Expected reserved R trial ID')
    trial=RUN/'trials'/args.trial
    if not (trial/'hypothesis.json').exists() or (trial/'decision.json').exists():raise ValueError('Fresh durably reserved trial required')
    folder=Path(args.output).resolve()
    if not folder.is_relative_to(trial.resolve()):raise ValueError('Output must be inside the reserved trial directory')
    if not 0<args.max_seconds<=21600:raise ValueError('Positive bounded job time required')
    state=json.loads((RUN/'state.json').read_text());remaining=(datetime.datetime.fromisoformat(state['deadline'])-datetime.datetime.now(datetime.timezone.utc)).total_seconds()-15
    if remaining<=0:raise TimeoutError('Campaign deadline has no cleanup reserve')
    seconds=min(float(args.max_seconds),remaining);folder.mkdir(parents=True,exist_ok=False)
    owned={'pid':os.getpid(),'parent_pid':os.getppid(),'trial':args.trial,'mode':args.mode,'started_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),
           'hard_timeout_seconds':seconds,'script_sha256':digest(Path(__file__)),'backend':'torch_cpu_originalLSQTrue','uses_GPU':False}
    dump(folder/'runner.json',owned)
    def timeout():
        dump(folder/'timeout.json',{'status':'timeout','pid':os.getpid(),'seconds':seconds,'complete':False,'note':'Only campaign-owned current process exits; raw completed predictions retained.'})
        os._exit(124)
    timer=threading.Timer(seconds,timeout);timer.daemon=True;timer.start();checkpoint=SOURCE/'model.safetensors'
    try:
        before=checkpoint.stat();freeze_sha=digest(Path(args.freeze))
        freeze,hashes=freeze_check(Path(args.freeze),checkpoint,freeze_sha)
        evaluator_rel='residual_open1b/evaluate.py'
        if evaluator_rel not in hashes and str(ROOT/evaluator_rel) not in hashes:raise ValueError('Prompt evaluator must be hashed in freeze')
        if args.mode=='final':
            runner_rel='residual_open1b/cpu_reference.py'
            if runner_rel not in hashes and str(ROOT/runner_rel) not in hashes:raise ValueError('CPU runner must be hashed in final freeze')
            matches=[(name,c) for name,c in freeze.get('conditions',{}).items() if c.get('trial')==args.trial]
            if len(matches)!=1 or matches[0][1].get('type')!='cpu_reference':raise ValueError('Final freeze must explicitly register this cpu_reference trial')
            name,condition=matches[0];tasks=condition.get('tasks',['arc','memory','updates'])
            if not tasks or any(t not in ['arc','memory','updates'] for t in tasks) or len(set(tasks))!=len(tasks):raise ValueError('Invalid frozen task list')
            admission_path=condition.get('admission_path')
            if not admission_path:raise ValueError('Frozen CPU control admission evidence required')
            ap=Path(admission_path) if Path(admission_path).is_absolute() else ROOT/admission_path
            if not json.loads(ap.read_text())['admitted_exact_hidden']:raise ValueError('Original CPU control has not passed exact-hidden admission')
            if str(ap.relative_to(ROOT)) not in hashes and str(ap) not in hashes:raise ValueError('CPU admission must be hashed in final freeze')
        evaluator=shared_evaluator(ROOT/'residual_open1b/evaluate.py');model,tok,env=load_model(checkpoint)
        env.update(owned,checkpoint_mtime_ns=before.st_mtime_ns,prompt_evaluator_sha256=evaluator.source_sha256,pure_evaluator_ast_sha256=evaluator.function_ast_sha256,
                   evaluator_version=evaluator.version,freeze_sha256=digest(Path(args.freeze)),peak_rss_bytes=_peak_rss_bytes(),
                   resource_scope='originalBF16parameters plus externalint8Wqcache; no permanentF32weightcache; no ledger/state writes')
        dump(folder/'environment.json',env)
        if args.mode=='admit':result=admission(model,tok,evaluator,folder,Path(args.reference))
        else:
            artifact=condition.get('artifact',{'id':name,'mode':'native','passes':1,'gain':1.0,'backend':'torch_cpu_originalLSQTrue'})
            dump(folder/'artifact.json',artifact);result={}
            for task in tasks:
                result[task]=run_task(model,tok,evaluator,task,folder,artifact);freeze_check(Path(args.freeze),checkpoint,freeze_sha);dump(folder/'measurements.json',result)
        freeze_check(Path(args.freeze),checkpoint,freeze_sha);after=checkpoint.stat()
        if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):raise ValueError('Master checkpoint changed during CPU run')
        dump(folder/'results.json',{'complete':True,'mode':args.mode,'results':result,'cache':cache_summary(),'peak_rss_bytes':_peak_rss_bytes(),
                                   'seconds':(datetime.datetime.now(datetime.timezone.utc)-datetime.datetime.fromisoformat(owned['started_at'])).total_seconds()})
    except BaseException as error:
        dump(folder/'failure.json',{'complete':False,'type':type(error).__name__,'message':str(error),'traceback':traceback.format_exc(),'pid':os.getpid(),'peak_rss_bytes':_peak_rss_bytes()})
        raise
    finally:timer.cancel()
if __name__=='__main__':main()
