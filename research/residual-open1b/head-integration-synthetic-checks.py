"""Independent synthetic-only checks of CPU head math/caller transport."""
import ast,hashlib,json,tempfile,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];RUN=ROOT/'research/residual-open1b'
# The head module is CPU-only, contains no model/data I/O.
import sys
sys.path.insert(0,str(ROOT))
from residual_open1b.head import fit,apply,COLOR_ORDER
source=ROOT/'residual_open1b/head_runner.py';tree=ast.parse(source.read_text());names={'records','cached','transform','choose','score','phase_check'};scope={'np':np,'hashlib':hashlib,'json':json,'Path':Path,'time':time,'apply':apply,'COLOR_ORDER':COLOR_ORDER};exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names],type_ignores=[]),str(source),'exec'),scope)
rng=np.random.default_rng(2026112941);X=rng.normal(size=(12,2048)).astype(np.float32);base=rng.dirichlet(np.ones(4),size=12);gold=np.arange(12)%4;W,meta=fit(X,base,gold,.01)
x=X.astype(float);x/=np.linalg.norm(x,axis=1,keepdims=True);q=np.full((12,4),.05);q[np.arange(12),gold]=.85;target=np.log(q)-np.log(q).mean(1,keepdims=True);logp=np.log(base);target-=logp-logp.mean(1,keepdims=True);normal_residual=x.T@(x@W-target)+12*.01*W;assert np.linalg.norm(normal_residual)<1e-10
assert np.max(np.abs(W.mean(1)))<1e-12
# Non-self-inverse choice permutation and a semantic/choice tie expose remap bugs.
choice=np.array([.4,.4,.1,.1],dtype=np.float64);mapping=[1,2,3,0];semantic=choice[mapping][None,:];features=np.ones((1,2048),np.float32);record={'id':'synthetic','p':choice.tolist(),'prediction':0,'seconds':1.,'token_layer_applications':24};cache={'features':features,'p':semantic,'mapping':[mapping],'records':[record]}
for ww,alpha in [(W.astype(np.float32),0),(np.zeros((2048,4),np.float32),.75)]:
 rr=scope['transform'](cache,ww,alpha,'test')[0];assert rr['p']==record['p'] and rr['prediction']==0
# Serialized runtime matrix must be exactly the same float32 values and output.
with tempfile.TemporaryDirectory(prefix='head-review-',dir='/tmp') as temp:
 path=Path(temp)/'weight.npy';W32=W.astype(np.float32);np.save(path,W32);loaded=np.load(path);assert np.array_equal(W32,loaded)
 before=apply(X,base,W32,.75);after=apply(X,base,loaded,.75);assert np.array_equal(before,after)
 # Mimic native cache transport without reading any campaign examples.
 folder=Path(temp);rows=[{'id':'synthetic','p':choice.tolist(),'prediction':0,'seconds':1.,'token_layer_applications':24}];(folder/'memory-calibration.jsonl').write_text(json.dumps(rows[0])+'\n');np.savez_compressed(folder/'memory-calibration.states.npz',ids=np.array(['synthetic']),readout=features)
 options=['yellow','red','blue','green'];v=[{'id':'synthetic','options':options}];truth=[{'id':'synthetic','gold':1,'group':'g'}];scope['load']=lambda task,split,kind='visible':truth if kind=='evaluator' else v;scope['RUN']=folder/'campaign';scope['RUN'].mkdir();(scope['RUN']/'development-freeze.json').write_text(json.dumps({'core_hashes':{'residual_open1b/evaluate.py':'synthetic-evaluator'}}));metadata={'artifact':{'mode':'native','passes':1,'gain':1},'ensemble':False,'evaluator_version':'residual-v1_readoutv2fixed_officialhealing','source_sha256':'synthetic-evaluator'};(folder/'memory-calibration.meta.json').write_text(json.dumps(metadata));c=scope['cached'](folder,'memory','calibration');expected_mapping=[options.index(c) for c in COLOR_ORDER];assert c['mapping']==[expected_mapping] and np.array_equal(c['p'][0],choice[expected_mapping]) and c['gold'].tolist()==[0] and np.array_equal(c['features'],features)
 def visible_only(task,split,kind='visible'):
  assert kind=='visible','labelfilewasread';return v
 scope['load']=visible_only;unlabelled=scope['cached'](folder,'memory','calibration',labels=False);assert unlabelled['gold'].size==0 and unlabelled['truth'] is None
 scope['load']=lambda task,split,kind='visible':truth if kind=='evaluator' else v
 # Native/nonensemble/expected-evaluator guards reject altered provenance.
 for field,value in [('artifact',{'mode':'residual','passes':2,'gain':1}),('ensemble',True),('source_sha256','wrong')]:
  bad=metadata|{field:value};(folder/'memory-calibration.meta.json').write_text(json.dumps(bad))
  try:scope['cached'](folder,'memory','calibration')
  except AssertionError:pass
  else:raise AssertionError('badprovenanceaccepted')
 (folder/'memory-calibration.meta.json').write_text(json.dumps(metadata))
 scope['ROOT']=folder;owned=folder/'owned.txt';owned.write_text('frozen');(scope['RUN']/'head-phase-freeze.json').write_text(json.dumps({'hashes':{'owned.txt':hashlib.sha256(owned.read_bytes()).hexdigest()}}));scope['phase_check']();owned.write_text('changed')
 try:scope['phase_check']()
 except AssertionError:pass
 else:raise AssertionError('phasedriftnotrejected')
# Selection guards: +one recallcase and updateswithin5pp, stablebestmean.
def option(i,mem,upd,loss=1):return {'artifact':{'id':i},'results':{'memory':{'selection':{'accuracy':mem,'log_loss':loss}},'updates':{'selection':{'accuracy':upd,'log_loss':loss}}}}
baseline={'results':{'memory':{'selection':{'accuracy':.5}},'updates':{'selection':{'accuracy':.9}}}}
a=option('a',.5,.9);b=option('b',.5+1/128,.9);c=option('c',.8,.8);sel=scope['choose']({'a':a,'b':b,'c':c},baseline);assert sel['artifact']['id']=='b' and sel['development_eligible']
fallback=scope['choose']({'a':a,'c':c},baseline);assert not fallback['development_eligible']
out={'passed':True,'data':'synthetic only; no realfitfeatures/tasklabels/finaldata accessed','model_calls':0,'checks':['dual-ridge normal-equation residual<1e-10','centeredfouroutputweights','alpha0 exactchoice-orderprobabilityandtieidentity','zeroW exactchoice-orderidentity','float32save/load valueandapplyoutputidentity','2048Dfeaturecachetransportandsemanticgold/optionmapping','developmentguard/selectorfallback','native/nonensemble/evaluator provenanceguards','headphase hashdriftrejects','labelsFalsecachetransport doesnotreadgold'],'provenance_guard_status':'currentpatchrejects mismatchednative/nonensemble/evaluator provenance andphasehashdrift; actualfreezecontents remainrootowned','head_sha256':hashlib.sha256((ROOT/'residual_open1b/head.py').read_bytes()).hexdigest(),'runner_sha256':hashlib.sha256(source.read_bytes()).hexdigest()}
(RUN/'head-integration-synthetic-checks.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
