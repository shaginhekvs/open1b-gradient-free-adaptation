"""Coordinator-owned frozen development measurements; no final capability reads."""
import argparse,datetime,hashlib,json,traceback
from pathlib import Path
import mlx.core as mx
from residual_open1b.campaign import RUN,ROOT,dump,reserve,finish
from residual_open1b.model import load_base,apply_edits
from residual_open1b.evaluate import run
CORE=['campaign.py','model.py','verified_base.py','data.py','evaluate.py','experiment.py']
BASE={'id':'B00_native','mode':'native','start':10,'end':14,'passes':1,'gain':1.0}
def hashes():return {f'residual_open1b/{n}':hashlib.sha256((ROOT/'residual_open1b'/n).read_bytes()).hexdigest() for n in CORE}
def check():
 freeze=json.loads((RUN/'development-freeze.json').read_text())
 assert hashes()==freeze['core_hashes'],'Core source drift'
 for rel,h in freeze['small_input_hashes'].items():assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==h,'Frozen input drift:'+rel
 stat=(RUN/'upstream-source/model.safetensors').stat();assert stat.st_size==freeze['checkpoint_stat']['size'] and stat.st_mtime_ns==freeze['checkpoint_stat']['mtime_ns'],'Master checkpoint changed'
 return freeze
def time_guard():
 state=json.loads((RUN/'state.json').read_text());now=datetime.datetime.now(datetime.timezone.utc);deadline=datetime.datetime.fromisoformat(state['deadline'])
 if (deadline-now).total_seconds()<5400:raise RuntimeError('Discovery stopped: 90-minute final-confirmation/paper time reserve')
def execute(m,tok,a,tid,ensemble=False):
 freeze=check();folder=RUN/'trials'/tid/'observations';dump(RUN/'trials'/tid/'artifact.json',a);report=apply_edits(m,a);dump(RUN/'trials'/tid/'execution.json',{'core_hashes':hashes(),'checkpoint_sha256':freeze['checkpoint_sha256'],'quantized_forward':False,'ensemble':ensemble,'edit_report':report,'evaluator_version':freeze['evaluator_version'],'timing_scope':'instrumented; not service latency'})
 results={}
 for task in ['arc','memory','updates']:
  results[task]={}
  for split in ['calibration','selection']:results[task][split]=run(m,tok,a,task,split,folder,ensemble=ensemble)
 check();finish(tid,results,'archived-promising',{'observation':'Fixed development measurements; final confirmation pending','suspected_cause':None,'alternative_explanations':['selection noise','task-specific readout effects'],'next_test':'frozen fresh final cases after selection'})
 return results
def main():
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['baseline','ensemble','literal']);args=p.parse_args();check();m,tok=load_base();out={}
 if args.stage in ['baseline','ensemble']:
  ensemble=args.stage=='ensemble';a=BASE|{'id':'B01_ensemble' if ensemble else 'B00_native'};tid=reserve('Development baseline: '+args.stage,stage='baseline' if not ensemble else 'control',acceptance='unchanged admitted BF16 source model; fixed allcal/selection cases');rr=execute(m,tok,a,tid,ensemble);dump(RUN/(args.stage+'-development.json'),{'artifact':a,'results':rr,'trial':tid,'ensemble':ensemble});print(json.dumps({'trial':tid,'condition':a['id'],'selection':{k:v['selection']['accuracy'] for k,v in rr.items()}}),flush=True)
 else:
  proposals=json.loads((RUN/'weight-proposals.json').read_text())['recipes']
  for item in proposals:
   time_guard();a=item['artifact'] if 'artifact' in item else {k:item[k] for k in ['id','mode','start','end','passes','gain','step_weights'] if k in item};tid=reserve('Frozen literal recipe '+a['id'],parents=['R004'],proposal=item,acceptance='developmentonly; no taskfinal feedback')
   try:rr=execute(m,tok,a,tid)
   except Exception as e:
    error={'type':type(e).__name__,'message':str(e),'traceback':traceback.format_exc()};dump(RUN/'trials'/tid/'error.json',error)
    if not (RUN/'trials'/tid/'decision.json').exists():finish(tid,{'error':error},'rejected')
    raise
   out[a['id']]={'artifact':a,'results':rr,'trial':tid};dump(RUN/'literal-development.json',out);print(json.dumps({'trial':tid,'id':a['id'],'selection':{k:v['selection']['accuracy'] for k,v in rr.items()}}),flush=True);mx.clear_cache()
if __name__=='__main__':main()
