"""R009 source-BF16/evaluator admission; final rows receive tokenization only."""
import hashlib,importlib.util,json
from pathlib import Path
import mlx.core as mx
import numpy as np
from residual_open1b.campaign import RUN,dump,finish
from residual_open1b.model import load_base,hidden,apply_edits,release_originals
from residual_open1b.data import load,DATA
from residual_open1b.evaluate import prompt

def main():
 m,tok=load_base();counts={};maximum=0
 for task in ['arc','memory','updates']:
  counts[task]={}
  for split in ['calibration','selection','final']:
   rows=load(task,split);lengths=[]
   for row in rows:
    tokens,aliases,_,_=prompt(tok,row);assert len(tokens)<=4096;lengths.append(len(tokens));assert all(aliases)
    assert prompt(tok,row|{'id':'POISON','gold':999,'group':'POISON'})[0]==tokens
   counts[task][split]={'n':len(rows),'min_tokens':min(lengths),'max_tokens':max(lengths)};maximum=max(maximum,max(lengths))
 source=RUN/'upstream-source';spec=importlib.util.spec_from_file_location('_reviewed_open1b_tokenizer',source/'tokenization_open1b.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);ref_tok=mod.Open1BTokenizerFast.from_pretrained(str(source),local_files_only=True)
 for row in load('arc','calibration')[:4]:
  text=row['prompt']+'\n\n'+'\n'.join(f'{chr(65+i)}. {option}' for i,option in enumerate(row['options']))+'\nReply with only the letter of the correct answer.'
  reference=ref_tok.apply_chat_template([{'role':'user','content':text}],tokenize=True,add_generation_prompt=True,return_dict=False);assert reference==prompt(tok,row)[0]
 ids=[json.loads((RUN/'parity-cases.json').read_text())['cases'][0]['tokens']];native={'id':'admit_native','mode':'native','start':10,'end':14,'passes':1};base=m.model(mx.array(ids));got,_,cap=hidden(m,ids,native,capture=True);mx.eval(base,got);diff=float(mx.max(mx.abs(base.astype(mx.float32)-got.astype(mx.float32))).item());assert diff==0
 for start,end in [(8,12),(12,16)]:
  a={'id':'admit_physical','mode':'physical_step','start':start,'end':end,'passes':2,'gain':1.};r=apply_edits(m,a);assert r['changed_matrix_count']==8;hidden(m,ids,a,capture=True)
 reset,_,_=hidden(m,ids,native,capture=True);mx.eval(reset);rdiff=float(mx.max(mx.abs(base.astype(mx.float32)-reset.astype(mx.float32))).item());assert rdiff==0
 release_originals(m);result={'tokenization_only_on_final':True,'counts':counts,'max_tokens':maximum,'official_healed_ARC_cases_matching':4,'manual_K1_max_hidden_difference':diff,'reset_after_two_windows_max_hidden_difference':rdiff,'data':str(DATA),'quantized_forward':False,'no_task_labels_or_accuracy_used':True,'scope':'3numericalprobes+tokenizer/contextadmission; sourceBF16variantnotdefaultLSQ'}
 dump(RUN/'evaluator-admission.json',result);finish('R009',result,'verified');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
