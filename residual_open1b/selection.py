"""Frozen coordinator selection and output-state diagnostics; no model calls."""
import json
from pathlib import Path
import numpy as np
from residual_open1b.campaign import RUN,dump
ALPHA=.05/3
FORMAL_CENTRAL_CONFIDENCE=1-2*ALPHA

def choose(records,mode,baseline):
 base=baseline['results'];pool=[]
 for r in records.values():
  a=r['artifact'];res=r['results']
  if a['mode']!=mode or a['passes']<2 or a.get('gain',1)<=0:continue
  if any(v[s]['unanswered'] for v in res.values() for s in ['calibration','selection']):continue
  pool.append(r)
 def rank(r):return (np.mean([r['results'][t]['selection']['accuracy'] for t in ['arc','memory']]),-np.mean([r['results'][t]['selection']['log_loss'] for t in ['arc','memory']]))
 eligible=[r for r in pool if r['results']['arc']['selection']['accuracy']>=base['arc']['selection']['accuracy']+1/96-1e-12 and r['results']['memory']['selection']['accuracy']>=base['memory']['selection']['accuracy']-.05]
 if not pool:return None
 winner=max(eligible or pool,key=rank)
 return winner|{'development_eligible':bool(eligible),'selection_pool':mode,'pool_size':len(pool),'guarded_pool_size':len(eligible),'rule':'equalmeanARC+memory;lowermeanloss;stableorder; ARC>=native+1/96 andmemory>=native-.05'}
def readout_summary(path):
 z=np.load(path);a=z['readout'].astype(np.float64);assert np.isfinite(a).all();c=a-a.mean(0,keepdims=True);values=np.maximum(np.linalg.eigvalsh(c@c.T),0);p=values/max(values.sum(),1e-30);rank=float(np.exp(-np.sum(p[p>0]*np.log(p[p>0])))) if p.sum()>0 else 0
 return {'cases':len(a),'mean_l2':float(np.linalg.norm(a,axis=1).mean()),'across_case_variance':float(np.square(c).sum()/len(a)),'effective_rank':rank,'scope':'normalizedfinaltokenreadout; not whole-networkcontraction'}
def loss_guard(candidate,baseline,truth,alpha=ALPHA):
 from scipy.stats import beta
 aa={r['id']:r for r in candidate};bb={r['id']:r for r in baseline};groups={}
 for t in truth:groups.setdefault(t['group'],[]).append(t)
 losses=0
 for rows in groups.values():
  assert len(rows)==2
  ca=sum('error' not in aa[t['id']] and aa[t['id']]['prediction']==t['gold'] for t in rows);ba=sum('error' not in bb[t['id']] and bb[t['id']]['prediction']==t['gold'] for t in rows);losses+=ca<ba
 n=len(groups);upper=float(beta.ppf(1-alpha,losses+1,n-losses)) if losses<n else 1.
 return {'net_loss_groups':int(losses),'groups':n,'upper_pair_loss_probability':upper,'passed_5pp_guard':upper<.05,'alpha':alpha,'method':'one-sidedClopperPearson; E[groupaccuracydelta]>=-P(netlossgroup); ignoresgains','assumptions':'independentexchangeablepairs model; fixedbalancedstrata qualified; bootstrapcoveragealsoapproximate'}
def main():
 records=json.loads((RUN/'literal-development.json').read_text());base=json.loads((RUN/'baseline-development.json').read_text());r=RUN/'literal-refinement.json'
 if r.exists():records.update(json.loads(r.read_text()))
 out={m:choose(records,m,base) for m in ['residual','physical_step']};dump(RUN/'development-selection.json',out);print(json.dumps({k:None if v is None else {'id':v['artifact']['id'],'eligible':v['development_eligible']} for k,v in out.items()}))
if __name__=='__main__':main()
