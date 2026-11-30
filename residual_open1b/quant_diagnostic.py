import argparse,json
from pathlib import Path
import numpy as np
from residual_open1b.campaign import RUN,dump
P=RUN/'quant-diagnostic'
def cpu():
 import torch
 import torch.nn.functional as F
 from safetensors import safe_open
 torch.set_num_threads(4);P.mkdir(exist_ok=False);ids=json.loads((RUN/'parity-cases.json').read_text())['cases'][0]['tokens']
 with safe_open(str(RUN/'upstream-source/model.safetensors'),framework='pt',device='cpu') as f:
  emb=f.get_tensor('embedding.tok_embeddings.weight')[torch.tensor([ids])].to(torch.bfloat16);en=f.get_tensor('emb_norm.weight').to(torch.bfloat16);n1=f.get_tensor('blocks.0.norm1.weight').to(torch.bfloat16);w=f.get_tensor('blocks.0.attn.wq.weight').to(torch.bfloat16);s=f.get_tensor('blocks.0.attn.wq.weight_scale').to(torch.bfloat16).float().abs().clamp_min(1e-12)
 def norm(x,g):
  xf=x.float();return (xf*torch.rsqrt(xf.square().mean(-1,keepdim=True)+1e-5)).to(x.dtype)*g
 h=norm(emb,en);x=norm(h,n1);xs=x.float().abs().amax().clamp_min(1e-12)/127;wq=torch.round(torch.clamp(w.float()/s[:,None],-127,127));xq=torch.clamp(torch.round(x.float()/xs),-127,127);prod=F.linear(xq,wq);y=(prod*(xs*s)).to(torch.bfloat16)
 np.savez(P/'torch-first-linear.npz',emb=emb.float().numpy(),embedding_norm=h.float().numpy(),x=x.float().numpy(),xscale=xs.numpy(),wq=wq.to(torch.int8).numpy(),xq=xq.to(torch.int8).numpy(),product=prod.numpy(),y=y.float().numpy(),norm1=n1.float().numpy(),embnorm_weight=en.float().numpy())
 dump(P/'torch-toy-round.json',{'input':[.5,1.5,2.5,-.5,-1.5,-2.5],'output':torch.round(torch.tensor([.5,1.5,2.5,-.5,-1.5,-2.5])).tolist()});print('CPU exactinputs saved')
def gpu():
 import mlx.core as mx
 from residual_open1b.verified_base import SourceRMSNorm
 z=np.load(P/'torch-first-linear.npz');weights=mx.load(str(RUN/'upstream-source/model.safetensors'));w=weights['blocks.0.attn.wq.weight'].astype(mx.bfloat16);s=weights['blocks.0.attn.wq.weight_scale'].astype(mx.bfloat16);del weights;mx.eval(w,s);s=mx.maximum(mx.abs(s.astype(mx.float32)),1e-12);x=mx.array(z['x'],mx.bfloat16);xs=mx.maximum(mx.max(mx.abs(x.astype(mx.float32))),1e-12)/127;wq=mx.round(mx.clip(w.astype(mx.float32)/s[:,None],-127,127));xq=mx.clip(mx.round(x.astype(mx.float32)/xs),-127,127);prod=xq@wq.T;y=(prod*(xs*s)).astype(mx.bfloat16);toy=mx.round(mx.array([.5,1.5,2.5,-.5,-1.5,-2.5]));h=SourceRMSNorm(1e-5,mx.array(z['embnorm_weight'],mx.bfloat16))(mx.array(z['emb'],mx.bfloat16));xx=SourceRMSNorm(1e-5,mx.array(z['norm1'],mx.bfloat16))(h);mx.eval(wq,xq,prod,y,toy,h,xx)
 arrays={'wq':np.asarray(wq.astype(mx.int8)),'xq':np.asarray(xq.astype(mx.int8)),'product':np.asarray(prod),'y':np.asarray(y.astype(mx.float32)),'embedding_norm':np.asarray(h.astype(mx.float32)),'x':np.asarray(xx.astype(mx.float32))};result={}
 for name,a in arrays.items():
  b=z[name];result[name]={'different_elements':int(np.count_nonzero(a!=b)),'elements':a.size,'max_abs_diff':float(np.max(np.abs(a.astype(float)-b.astype(float)))),'relative_l2':float(np.linalg.norm(a.astype(float)-b.astype(float))/max(np.linalg.norm(b.astype(float)),1e-20))}
 result['toy_round']=np.asarray(toy).tolist();result['source_xscale']=float(z['xscale']);result['mlx_xscale']=float(xs.item());dump(P/'comparison.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['cpu','gpu']);a=p.parse_args();{'cpu':cpu,'gpu':gpu}[a.mode]()
