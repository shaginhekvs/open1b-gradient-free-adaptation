"""One bounded final behavioral diagnostic over previously frozen artifacts."""
import argparse,json
import mlx.core as mx
import numpy as np
from residual_open1b.confirm import check
from residual_open1b.campaign import RUN,dump,finish
from residual_open1b.model import load_base
from residual_open1b.artifact import Adapter
from residual_open1b.row_program import load_program,apply_rows,reset_rows
from residual_open1b.interventions import diagnose,selftest
def main():
 p=argparse.ArgumentParser();p.add_argument('--trial',required=True);args=p.parse_args();folder=RUN/'trials'/args.trial;assert (folder/'hypothesis.json').exists() and not (folder/'decision.json').exists();selftest()
 f=json.loads((RUN/'final-freeze.json').read_text());check(f);m,tok=load_base();active={'name':None};predictors={}
 for name,c in f['conditions'].items():
  if name not in ('native','color_row_control') and c.get('kind') not in ('residual','physical_step','direct_weight','head'):continue
  if c['type']=='head':adapter=Adapter(m,tok,{'id':'head_native','mode':'native','start':10,'end':14,'passes':1,'gain':1.0},np.load(c['weight_path']),c['alpha'])
  else:adapter=Adapter(m,tok,c['artifact'])
  program=load_program(c['row_program_path']) if c['type']=='row_forward' else None
  def predict(row,adapter=adapter,name=name,program=program):
   if active['name']!=name:
    reset_rows(m)
    if program is not None:apply_rows(m,program)
    active['name']=name
   return adapter.predict(row)
  predictors[name]=predict
 result=diagnose(predictors,folder/'observations');check(f);dump(RUN/'intervention-results.json',{'results':result,'n_per_condition':96,'scope':'Fixed first16 memory and16update cases, original/current-fact/stale-or-other-fact variants; duplicatecolors allowed in counterfactuals; descriptive behavior, not neuron/circuit interpretability or broad transfer.'});finish(args.trial,result,'verified',{'observation':'Fixed descriptive intervention diagnostic complete; no candidate adaptation','suspected_cause':None,'alternative_explanations':['Small fixed sample','Counterfactuals differ from bijective generator'],'next_test':None});print(json.dumps(result))
if __name__=='__main__':main()
