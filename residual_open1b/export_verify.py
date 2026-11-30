"""Export the three preselected artifacts and verify fresh-model replay."""
import argparse,gc,hashlib,json
from pathlib import Path
import mlx.core as mx
import numpy as np
from residual_open1b.confirm import check
from residual_open1b.campaign import RUN,ROOT,dump,finish
from residual_open1b.data import load
from residual_open1b.model import load_base
from residual_open1b.artifact import Adapter,export_forward,export_head,export_rows,load as reload_adapter
from residual_open1b.row_program import load_program,apply_rows,reset_rows
def main():
 p=argparse.ArgumentParser();p.add_argument('--trial',required=True);args=p.parse_args();folder=RUN/'trials'/args.trial;assert (folder/'hypothesis.json').exists() and not (folder/'decision.json').exists()
 freeze=json.loads((RUN/'final-freeze.json').read_text());check(freeze);reports={};exports=RUN/'adapters';exports.mkdir(exist_ok=True)
 for name,c in freeze['conditions'].items():
  if c.get('kind') not in ('residual','physical_step','direct_weight','head') and name!='color_row_control':continue
  m,tok=load_base();W=None
  if c['type']=='head':W=np.load(c['weight_path']);adapter=Adapter(m,tok,{'id':'head_native','mode':'native','start':10,'end':14,'passes':1,'gain':1.0},W,c['alpha'])
  else:
   if c['type']=='row_forward':apply_rows(m,load_program(c['row_program_path']))
   adapter=Adapter(m,tok,c['artifact'])
  tasks=('memory','updates') if c['type']=='head' else ('arc','memory','updates');examples=[load(t,'final')[0] for t in tasks];before=[adapter.predict(r) for r in examples];path=exports/name
  if c['type']=='head':meta=export_head(W,c['alpha'],path,c)
  elif c['type']=='row_forward':meta=export_rows(c['row_program_path'],path)
  else:meta=export_forward(m,c['artifact'],path)
  del adapter,m,tok;gc.collect();mx.clear_cache()
  restored=reload_adapter(path);after=[restored.predict(r) for r in examples]
  checks=[{'id':r['id'],'prediction_equal':a.get('prediction')==b.get('prediction'),'probabilities_exact':np.array_equal(a.get('p'),b.get('p')),'max_probability_difference':float(np.max(np.abs(np.array(a['p'])-np.array(b['p'])))) if 'p' in a and 'p' in b else None,'both_answered':all('error' not in x for x in (a,b))} for r,a,b in zip(examples,before,after)]
  passed=all(x['prediction_equal'] and x['probabilities_exact'] and x['both_answered'] for x in checks);reports[name]={'path':str(path),'export_metadata':meta,'checks':checks,'fresh_reload_passed':passed,'scope':'One fresh held-out example per supported task; exact decision replay. Not an exhaustive equivalence or generation-quality test.'};dump(folder/(name+'-replay.json'),{'before':before,'after':after,'report':reports[name]});del restored;gc.collect();mx.clear_cache()
 check(freeze);result={'artifacts':reports,'passed':all(v['fresh_reload_passed'] for v in reports.values()),'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()};dump(RUN/'artifact-verification.json',result);finish(args.trial,result,'verified' if result['passed'] else 'rejected');print(json.dumps({'all_exact_fresh_replays':result['passed'],'artifacts':list(reports)}))
if __name__=='__main__':main()
