"""Sparse literal coefficients mechanically compiled into existing BF16 head rows.

No backbone inference, fitting, labels or mutable campaign state in this module.
MLX is imported lazily only for actual BF16 construction/apply/reset operations.
"""
from __future__ import annotations
import hashlib,json,math,weakref
from pathlib import Path
import numpy as np

WIDTH=2048
VOCAB=128256
FAMILIES={'color':('red','blue','green','yellow'),'arc_letter':('A','B','C','D')}
_ORIGINAL_HEAD={}

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def array_sha(x):
 a=np.ascontiguousarray(x);h=hashlib.sha256();h.update(str(a.dtype).encode());h.update(json.dumps(list(a.shape)).encode());h.update(a.tobytes());return h.hexdigest()
def bf16_values(x):
 """CPU RNE BF16 round-trip, for construction checks; finite float32 inputs."""
 a=np.asarray(x,dtype=np.float32)
 if not np.isfinite(a).all():raise ValueError('Nonfinite row values')
 bits=a.view(np.uint32);rounded=(bits+np.uint32(0x7fff)+((bits>>16)&1))&np.uint32(0xffff0000)
 return rounded.view(np.float32)
def validate_alias_map(family,aliases):
 if family not in FAMILIES or set(aliases)!=set(FAMILIES[family]):raise ValueError('Family classes must match frozen order')
 output={};seen=set()
 for c in FAMILIES[family]:
  ids=aliases[c]
  if not ids or any(type(i) is not int or not 0<=i<VOCAB for i in ids):raise ValueError('Invalid alias ID')
  if len(ids)!=len(set(ids)) or seen.intersection(ids):raise ValueError('Alias IDs overlap within/between classes')
  output[c]=sorted(ids);seen.update(ids)
 return output

def intended_rows(original,u,row_coefficients):
 """Compute exact recipe in F64, then operational F32 addition before BF16."""
 original=np.asarray(original,dtype=np.float32);u=np.asarray(u)
 b=np.asarray(row_coefficients,dtype=np.float64)
 if original.shape!=(len(b),WIDTH) or u.shape!=(WIDTH,) or not np.isfinite(u).all():raise ValueError('Invalid rows/raw mean')
 if not np.array_equal(bf16_values(original),original):raise ValueError('Original rows must already be BF16 representable')
 uf=u.astype(np.float64);den=float(uf@uf)
 if not math.isfinite(den) or den<=0 or not np.isfinite(b).all():raise ValueError('Invalid raw mean norm or coefficients')
 delta=b[:,None]*uf[None,:]/den
 summed=(original+delta.astype(np.float32)).astype(np.float32)
 return delta,bf16_values(summed),den

def make_program(family,aliases,original_rows,raw_mean,proposal,source_meta=None):
 aliases=validate_alias_map(family,aliases);spec=proposal['coefficients'][family]
 if tuple(spec['class_order'])!=FAMILIES[family]:raise ValueError('Coefficient class order changed')
 b=np.asarray(spec['values'],dtype=np.float64)
 if b.shape!=(4,) or not np.isfinite(b).all() or np.max(np.abs(b))>2 or abs(b.sum())>1e-10:raise ValueError('Invalid frozen coefficients')
 ids=sorted(i for cc in aliases.values() for i in cc);mapping={i:j for j,cc in enumerate(FAMILIES[family]) for i in aliases[cc]};coeff=np.array([b[mapping[i]] for i in ids]);original=np.asarray(original_rows,dtype=np.float32)
 delta,expected,den=intended_rows(original,raw_mean,coeff)
 import mlx.core as mx
 actual=mx.array(original,dtype=mx.float32)+mx.array(delta.astype(np.float32),dtype=mx.float32);actual=actual.astype(mx.bfloat16).astype(mx.float32);mx.eval(actual);actual=np.asarray(actual).copy()
 if not np.array_equal(actual,expected):raise ValueError('CPU/MLX BF16 construction disagree')
 realized=actual.astype(np.float64)-original.astype(np.float64);uf=np.asarray(raw_mean,dtype=np.float64)
 meta={'schema_version':1,'id':proposal['id']+'_'+family,'family':family,'classes':list(FAMILIES[family]),'aliases':aliases,'class_coefficients':b.tolist(),'token_coefficients':coeff.tolist(),'shape':[VOCAB,WIDTH],'row_count':len(ids),'authored_coefficient_count':4,'literal_independent_matrix_entries':False,'original_mean_denominator_f64':den,'construction':'deltaF64=b*u/(u@u); delta castF32; sum with original BF16-representable row inF32; finalBF16cast','mean_feature_origin':'raw original native final-normalized token state, before any unitL2 feature normalization','intended_delta_frobenius':float(np.linalg.norm(delta)),'realized_delta_frobenius':float(np.linalg.norm(realized)),'realized_row_relative_frobenius':float(np.linalg.norm(realized)/max(np.linalg.norm(original),1e-30)),'changed_scalar_entries':int(np.count_nonzero(realized)),'intended_shift_at_mean':coeff.tolist(),'actual_shift_at_mean':(realized@uf).tolist(),'original_rows_sha256':array_sha(original),'edited_rows_sha256':array_sha(actual),'raw_mean_bytes_sha256':array_sha(np.asarray(raw_mean)),'source_meta':source_meta or {},'body_unchanged':True,'no_new_head_architecture':True,'no_gradients_or_labels_in_construction':True,'global_row_semantics':'Same physical rows for every input; no task/choice-count gating; other symbols unedited','locality':'Unedited raw logits unchanged for fixed hidden state; full softmax and generation can change globally'}
 return {'token_ids':np.array(ids,dtype=np.int32),'row_values_f32':actual,'original_rows_f32':original.copy(),'raw_mean':np.asarray(raw_mean).copy(),'delta_f64':delta,'metadata':meta}

def save_program(path,program):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 if path.exists() or path.with_suffix('.json').exists():raise FileExistsError(path)
 np.savez_compressed(path,**{k:program[k] for k in ['token_ids','row_values_f32','original_rows_f32','raw_mean','delta_f64']})
 meta=program['metadata']|{'npz_sha256':sha(path)};path.with_suffix('.json').write_text(json.dumps(meta,indent=2)+'\n');return meta

def load_program(path):
 path=Path(path);meta=json.loads(path.with_suffix('.json').read_text())
 if sha(path)!=meta['npz_sha256']:raise ValueError('Row program file hash mismatch')
 with np.load(path,allow_pickle=False) as z:p={k:z[k].copy() for k in z.files}
 ids=p['token_ids'];rows=p['row_values_f32'];original=p['original_rows_f32']
 if ids.ndim!=1 or ids.dtype.kind not in 'iu' or len(set(ids.tolist()))!=len(ids):raise ValueError('Invalid token IDs')
 vocab,width=meta['shape']
 if rows.shape!=(len(ids),width) or original.shape!=rows.shape or (ids<0).any() or (ids>=vocab).any():raise ValueError('Invalid rows/IDs')
 if not np.isfinite(rows).all() or not np.array_equal(bf16_values(rows),rows):raise ValueError('Rows not finiteBF16values')
 if array_sha(rows)!=meta['edited_rows_sha256'] or array_sha(original)!=meta['original_rows_sha256']:raise ValueError('Row array hashes changed')
 p['metadata']=meta;return p

def _state(model):
 key=id(model);state=_ORIGINAL_HEAD.get(key)
 if state is None:
  state={'original':model.lm_head.weight,'active':None,'signature':None}
  try:state['owner_ref']=weakref.ref(model,lambda _r,k=key:_ORIGINAL_HEAD.pop(k,None))
  except TypeError:state['owner_ref']=None
  _ORIGINAL_HEAD[key]=state
 return state

def reset_rows(model,release=False):
 state=_ORIGINAL_HEAD.get(id(model))
 if state is None:return {'reset':False,'reason':'no row edits retained'}
 model.lm_head.weight=state['original'];state['active']=None;state['signature']=None
 if release:_ORIGINAL_HEAD.pop(id(model),None)
 return {'reset':True,'restored_original_array':True,'source_checkpoint_written':False}

def apply_rows(model,program):
 """Functional whole-head replacement from retained original; never accumulates."""
 import mlx.core as mx
 p=load_program(program) if isinstance(program,(str,Path)) else program;meta=p['metadata'];state=_state(model);original=state['original']
 if tuple(original.shape)!=tuple(meta['shape']):raise ValueError('Model/program shape mismatch')
 sig=(array_sha(p['token_ids']),meta['edited_rows_sha256'])
 if state['signature']==sig and model.lm_head.weight is state['active']:return {'cached':True,'row_count':len(p['token_ids']),'source_checkpoint_written':False}
 ids=mx.array(p['token_ids'],dtype=mx.int32);base_rows=original[ids].astype(mx.float32);mx.eval(base_rows)
 if not np.array_equal(np.asarray(base_rows),p['original_rows_f32']):raise ValueError('Model original head rows differ from frozen program')
 if original.dtype!=mx.bfloat16:raise ValueError('Only admitted BF16 physical head rows supported')
 replacement=mx.put_along_axis(original,ids[:,None],mx.array(p['row_values_f32'],dtype=mx.bfloat16),axis=0);mx.eval(replacement);model.lm_head.weight=replacement;state['active']=replacement;state['signature']=sig
 return {'cached':False,'row_count':len(p['token_ids']),'source_checkpoint_written':False,'global_rows':True,'actual_weight_dtype':str(replacement.dtype),'head_array_replaced':True,'changed_scalar_entries':meta.get('changed_scalar_entries'),'edited_rows_sha256':meta['edited_rows_sha256']}
