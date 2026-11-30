"""Pure-function invariants; intentionally no MLX import/model calls."""
import ast,hashlib,json,re
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];RUN=ROOT/'research/residual-open1b'
source=ROOT/'residual_open1b/evaluate.py';tree=ast.parse(source.read_text());names={'prompt','logits_to_p','validate_records','score','ci'};module=ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names],type_ignores=[]);scope={'np':np,'hashlib':hashlib};exec(compile(module,str(source),'exec'),scope)
class Tokenizer:
 def __init__(self):self.ids={}
 def encode(self,s,add_special_tokens=False):
  out=[]
  for part in re.findall(r'[A-Za-z]+|[^A-Za-z\s]',s):
   if part not in self.ids:self.ids[part]=len(self.ids)
   out.append(self.ids[part])
  return out
 def apply_chat_template(self,messages,tokenize=False,add_generation_prompt=True):return '<user>\n'+messages[0]['content']+'\n<assistant>\n'
tok=Tokenizer();row={'id':'x','prompt':'According to the assignments which colour belongs to Ada?','options':['red','blue','green','yellow'],'task_kind':'memory'};prompt=scope['prompt'];r1=prompt(tok,row);r2=prompt(tok,row|{'id':'other','gold':3,'group':'secret','query_name':'changed'});assert r1==r2
normal=prompt(tok,row);reverse=prompt(tok,row,True);z=np.zeros(max(tok.ids.values())+1);z[tok.ids['blue']]=3
probs=[]
for _,aliases,order,_ in [normal,reverse]:
 pp=scope['logits_to_p'](z,aliases);p=np.zeros(4);p[order]=pp;probs.append(p)
assert np.allclose(*probs) and probs[0].argmax()==1
truth=[{'id':str(i),'gold':i%2,'group':str(i//2)} for i in range(4)]
def rec(pred):return [{'id':str(i),'prediction':v,'p':[.9,.1] if v==0 else [.1,.9]} for i,v in enumerate(pred)]
a=rec([0,0,0,0]);b=rec([1,1,1,1]);q=scope['ci'](a,b,truth);assert q['difference']==0 and q['ci95']==[0,0]
assert scope['score'](a,truth)['correct']==2 and scope['score'](a,truth)['pair_accuracy']==0
for bad in [a+a,[a[1],a[0],*a[2:]],a[:2]]:
 try:scope['score'](bad,truth)
 except AssertionError:pass
 else:raise AssertionError('recordguardmiss')
bad=[dict(r) for r in a];bad[0]['p']=[float('nan'),0]
try:scope['score'](bad,truth)
except AssertionError:pass
else:raise AssertionError('NaNguardmiss')
bad=[dict(r) for r in a];bad[0]={'id':'0','error':'test','seconds':0,'token_layer_applications':0};score=scope['score'](bad,truth);assert score['unanswered']==1 and score['correct']==1
out={'passed':True,'model_calls':0,'final_data_or_labels_accessed':False,'checks':['metadata-poison prompt invariance with toy tokenizer','colour alias semantic remap under reversed order','groupbootstrap retains exactzero when withinpair changescancel','pairedaccuracy requiresbothmembers','duplicate/missing/reordered ID guards','nonfinite probability guard','unanswered countedwrong'],'limit':'toy tokenizer verifiespurelogic only; realtokenizeraliases/contextparity require rootpreflight','evaluator_sha256':hashlib.sha256(source.read_bytes()).hexdigest()}
(RUN/'evaluator-cpu-checks.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
