"""R007 root-owned numerical parity and exact-cache/adapter reset admission."""
import gc,json,time
from pathlib import Path
import mlx.core as mx
import numpy as np
from residual_open1b.campaign import RUN,dump
from residual_open1b.verified_base import load_verified,clear_quant_cache,SourceLinear
from residual_open1b.reference_parity import save_case,digest
from residual_open1b.model import hidden,apply_edits,release_originals

def main():
 rows=json.loads((RUN/'parity-cases.json').read_text())['cases'];checks={}
 for quant in [False,True]:
  name='lsq' if quant else 'bf16';out=RUN/('parity-verified-'+name);out.mkdir(exist_ok=False);dump(out/'cases.json',rows);m,tok=load_verified(quantized_forward=quant,cache_quantized_weights=False);dump(out/'environment.json',{'route':'independent source-semantics MLX','quantized_forward':quant,'load_report':m.load_report if hasattr(m,'load_report') else 'see verified-base-notes','source_sha256':digest(Path('residual_open1b/verified_base.py')),'readout':'fullBF16head','checkpoint_sha256':'a0fb727eda6b319f4cae8cfa6749d25764143e2a717cce74a4b3e7bd79fda5fa'});rr=[]
  uncached=None
  if quant:
   h=m.model(mx.array([rows[0]['tokens']]));z=m.lm_head(h[:,-1,:]);mx.eval(z);uncached=np.asarray(z.astype(mx.float32)).copy()
   for layer in m.model.layers:
    for module in [layer.self_attn.q_proj,layer.self_attn.k_proj,layer.self_attn.v_proj,layer.self_attn.o_proj,layer.mlp.gate_up_proj,layer.mlp.down_proj]:module.cache_quantized_weights=True
  for i,row in enumerate(rows):
   mx.synchronize();begin=time.perf_counter();h=m.model(mx.array([row['tokens']]));z=m.lm_head(h[:,-1,:]);mx.eval(h,z);mx.synchronize();znp=np.asarray(z[0].astype(mx.float32));rr.append(save_case(out,i,row,np.asarray(h[0,-1].astype(mx.float32)),znp,time.perf_counter()-begin))
   if quant and i==0:checks['quant_cache_max_logit_diff']=float(np.max(np.abs(znp-uncached[0])));assert checks['quant_cache_max_logit_diff']==0
  dump(out/'results.json',{'cases':rr,'complete':True,'route':'source-semantics MLX','quantized_forward':quant})
  if quant:
   a={'id':'admission_native','mode':'native','start':10,'end':14,'passes':1};ids=[rows[0]['tokens']];ref=m.model(mx.array(ids));h,_,cap=hidden(m,ids,a,capture=True);mx.eval(ref,h);checks['manual_K1_max_hidden_diff']=float(mx.max(mx.abs(h.astype(mx.float32)-ref.astype(mx.float32))).item());assert checks['manual_K1_max_hidden_diff']==0
   for window in [(8,12),(12,16)]:
    p={'id':'physical_reset_probe','mode':'physical_step','start':window[0],'end':window[1],'passes':2,'gain':1.};r=apply_edits(m,p);assert r['changed_matrix_count']==8
    r2=apply_edits(m,p);assert r2['cached'];hidden(m,ids,p,capture=True)
   h,_,_=hidden(m,ids,a,capture=True);mx.eval(h);checks['reset_after_moved_window_max_hidden_diff']=float(mx.max(mx.abs(h.astype(mx.float32)-ref.astype(mx.float32))).item());assert checks['reset_after_moved_window_max_hidden_diff']==0
   checks['capture_shapes']={'anchor':list(cap['anchor'].shape),'passes':[list(s.shape) for s in cap['passes']]};release_originals(m)
  del m,tok,h,z;gc.collect();clear_quant_cache();mx.clear_cache()
 dump(RUN/'parity-exact-checks.json',checks);print(json.dumps(checks,indent=2))
if __name__=='__main__':main()
