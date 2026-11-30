"""Local replay adapters; graph recipes, physical overlays and semantic sidecars."""
import hashlib,json
from pathlib import Path
import mlx.core as mx
import numpy as np
from residual_open1b.campaign import ROOT,dump
from residual_open1b.model import load_base,hidden,apply_edits,_core,_modules
from residual_open1b.evaluate import get_one
from residual_open1b.head import COLOR_ORDER,apply as apply_head
MASTER=ROOT/'research/residual-open1b/upstream-source/model.safetensors'
def digest(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def base_manifest():
 p=ROOT/'research/residual-open1b/upstream-source';return {'checkpoint':str(MASTER),'checkpoint_sha256':'a0fb727eda6b319f4cae8cfa6749d25764143e2a717cce74a4b3e7bd79fda5fa','files':{str(f.relative_to(ROOT)):digest(f) for f in p.iterdir() if f.is_file() and f.name!='model.safetensors'},'quantized_forward':False,'base_not_bundled':True}
def export_forward(m,a,path):
 path=Path(path);path.mkdir(parents=True,exist_ok=False);report=apply_edits(m,a);arrays={name:module.weight for name,_,module in _modules(_core(m)) if report['matrix_literal_scales'][name]!=1}
 runtime=dict(a)
 if arrays:
  mx.save_safetensors(str(path/'weight-overlay.safetensors'),arrays)
  # Already-scaled matrices must simply be reapplied K times, never rescaled.
  assert a['mode']=='physical_step';runtime=runtime|{'mode':'naive','gain':1.0};runtime.pop('step_weights',None)
 meta={'format':'sourceBF16-residual-adapter-v1','kind':'forward','source_recipe':a,'runtime_recipe':runtime,'physical_overlay_baked':bool(arrays),'overlay_sha256':digest(path/'weight-overlay.safetensors') if arrays else None,'changed_matrix_count':len(arrays),'base':base_manifest(),'scope':'localcache-freefullprefixprototype; not upstreamHFstandalonecheckpoint','recipe_storage':'exactJSONfloatrepresentations; inferencecastsasfrozenmodel.py','source_hashes':{str(p.relative_to(ROOT)):digest(p) for p in [ROOT/'residual_open1b/model.py',ROOT/'residual_open1b/verified_base.py',ROOT/'residual_open1b/artifact.py',ROOT/'residual_open1b/evaluate.py']}}
 dump(path/'adapter.json',meta);return meta
def export_head(W,alpha,path,source_artifact):
 path=Path(path);path.mkdir(parents=True,exist_ok=False);np.save(path/'head-weight.npy',np.asarray(W,dtype=np.float32));meta={'format':'sourceBF16-semantic-sidecar-v1','kind':'head','alpha':float(alpha),'source_artifact':source_artifact,'head_sha256':digest(path/'head-weight.npy'),'shape':[2048,4],'color_order':list(COLOR_ORDER),'base':base_manifest(),'scope':'new normalizedfeaturesemantic-logithead; not baked original lm_head; no gradients','source_hashes':{str(p.relative_to(ROOT)):digest(p) for p in [ROOT/'residual_open1b/head.py',ROOT/'residual_open1b/model.py',ROOT/'residual_open1b/verified_base.py',ROOT/'residual_open1b/artifact.py',ROOT/'residual_open1b/evaluate.py']}};dump(path/'adapter.json',meta);return meta
def export_rows(program_path,path):
 import shutil
 from residual_open1b.row_program import load_program
 program_path=Path(program_path);program=load_program(program_path);path=Path(path);path.mkdir(parents=True,exist_ok=False)
 shutil.copy2(program_path,path/'row-program.npz');shutil.copy2(program_path.with_suffix('.json'),path/'row-program.json')
 meta={'format':'sourceBF16-original-output-rows-v1','kind':'row_forward','runtime_recipe':{'id':'sparse_original_rows','mode':'native','start':10,'end':14,'passes':1,'gain':1.0},'program_sha256':digest(path/'row-program.npz'),'program_metadata_sha256':digest(path/'row-program.json'),'base':base_manifest(),'scope':'actual existing output-row replacement; unchanged parameter count; no new architecture; no global quality/locality guarantee','source_hashes':{str(p.relative_to(ROOT)):digest(p) for p in [ROOT/'residual_open1b/model.py',ROOT/'residual_open1b/verified_base.py',ROOT/'residual_open1b/artifact.py',ROOT/'residual_open1b/evaluate.py',ROOT/'residual_open1b/row_program.py']}}
 dump(path/'adapter.json',meta);return meta
class Adapter:
 def __init__(self,base,tok,recipe,head=None,alpha=None):self.base=base;self.tokenizer=tok;self.recipe=recipe;self.head=head;self.alpha=alpha
 def last_logits(self,tokens):
  if self.head is not None:raise ValueError('Semantic sidecar has predict(row), not a full-vocabulary generation head')
  h,diag,_=hidden(self.base,[tokens],self.recipe);return self.base.lm_head(h[:,-1,:]),diag
 def predict(self,row):
  r,cap=get_one(self.base,self.tokenizer,row,self.recipe,capture=True)
  if 'error' in r:return r
  if self.head is not None:
   assert set(row['options'])==set(COLOR_ORDER);mapping=[row['options'].index(c) for c in COLOR_ORDER];p=apply_head(cap['readout'],np.asarray(r['p'])[mapping][None],self.head,self.alpha)[0];original=np.empty(4);original[mapping]=p;r=r|{'p':original.tolist(),'prediction':int(np.argmax(original))}
  return r|{'answer':row['options'][r['prediction']]}
 def generate(self,prompt,max_new_tokens=16):
  if self.head is not None:raise ValueError('Semantic sidecar supports four-color decisions only')
  tokens=self.tokenizer.encode(prompt,add_special_tokens=False);out=[];eos=self.tokenizer.eos_token_id;eos=set(eos) if isinstance(eos,list) else {eos}
  for _ in range(max_new_tokens):
   z,_=self.last_logits(tokens);mx.eval(z);i=int(mx.argmax(z,axis=-1).item())
   if i in eos:break
   tokens.append(i);out.append(i)
  return {'text':self.tokenizer.decode(out),'token_ids':out,'cache':'none; fullprefixrecomputation','quality_benchmark':False}
def load(path,verify_master=True):
 path=Path(path);meta=json.loads((path/'adapter.json').read_text())
 for rel,h in meta['source_hashes'].items():assert digest(ROOT/rel)==h,'Adapter code differs from exportedrecipe'
 for rel,h in meta['base']['files'].items():assert digest(ROOT/rel)==h,'Pinned base asset changed'
 if verify_master:assert digest(MASTER)==meta['base']['checkpoint_sha256'],'Base master changed'
 m,tok=load_base()
 if meta['kind']=='row_forward':
  from residual_open1b.row_program import load_program,apply_rows
  assert digest(path/'row-program.npz')==meta['program_sha256'] and digest(path/'row-program.json')==meta['program_metadata_sha256']
  apply_rows(m,load_program(path/'row-program.npz'));return Adapter(m,tok,meta['runtime_recipe'])
 if meta['kind']=='forward':
  if meta['physical_overlay_baked']:
   assert digest(path/'weight-overlay.safetensors')==meta['overlay_sha256'];arrays=mx.load(str(path/'weight-overlay.safetensors'));m.load_weights(list(arrays.items()),strict=False);mx.eval(m.parameters())
  return Adapter(m,tok,meta['runtime_recipe'])
 assert digest(path/'head-weight.npy')==meta['head_sha256'];W=np.load(path/'head-weight.npy');return Adapter(m,tok,{'id':'sidecar_native','mode':'native','start':10,'end':14,'passes':1,'gain':1.0},W,meta['alpha'])
