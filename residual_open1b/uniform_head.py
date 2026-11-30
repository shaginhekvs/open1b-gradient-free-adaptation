"""One frozen uniform-target ridge control over existing native CPU caches.

The fit uses features and baseline semantic probabilities, never gold labels.
Gold labels enter only the unchanged head_runner scorer AFTER predictions are
written. This is numerical calibration fitting, not literal authored entries.
The root reserves/finishes the trial; this module never writes ledger/state.
"""
from __future__ import annotations
import argparse,datetime,hashlib,json,time,traceback
from pathlib import Path
import numpy as np
from residual_open1b.campaign import RUN,ROOT,dump
from residual_open1b.head import _features,_probabilities,_center4,_array_hash
from residual_open1b.head_runner import cached,evaluate_folder,phase_check
SPEC={'id':'head_uniform','kind':'uniform_target_label_free_fit','lambda':0.001,'alpha':0.75,'matched_setting':'H02','target_probabilities':[0.25]*4}

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def fit_uniform(features,baseline_p_semantic):
    """Same ridge objective and normalization as H02, with fixed q=(.25)*4."""
    _,p=_probabilities(baseline_p_semantic);n=len(p)
    if n!=96:raise ValueError('Frozen calibration requires64 recall+32 update rows')
    x=_features(features,n);target=np.full((n,4),0.25,dtype=np.float64)
    residual=_center4(np.log(target))-_center4(np.log(np.maximum(p,1e-9)))
    system=x@x.T;system.flat[::n+1]+=n*SPEC['lambda']
    try:
        factor=np.linalg.cholesky(system);dual=np.linalg.solve(factor.T,np.linalg.solve(factor,residual));solver='numpy_cholesky_two_solves'
    except np.linalg.LinAlgError:
        dual=np.linalg.solve(system,residual);solver='numpy_solve_identical_system_fallback'
    w=_center4(x.T@dual)
    if w.shape!=(2048,4) or not np.isfinite(w).all():raise ValueError('Invalid uniform-target solution')
    return w,{'method':'numerically_fitted_dual_ridge_uniform_target_no_gradients','literal_llm_authored_matrix_entries':False,
              'scope':'secondary_memory_and_updates_control','rows':n,'labels_fit_n':0,'gold_labels_used_in_fit':False,
              'lambda':SPEC['lambda'],'alpha':SPEC['alpha'],'matched_setting':'H02','target_probabilities':[0.25]*4,
              'target_depends_on_gold':False,'solver':solver,'dtype':'float64','width':2048,
              'objective':'mean_squared_residual_plus_lambda_frobenius_squared','dual_diagonal_regularizer':n*SPEC['lambda'],
              'feature_normalization':'per_row_L2_floor_1e-12_no_learned_statistics','probability_floor_fit_only':1e-9,
              'source_feature_head':'immutable_native_final_normalized_readout','semantic_color_order':['red','blue','green','yellow'],
              'centered_output_columns':True,'normalized_features_sha256':_array_hash(x),
              'baseline_probabilities_float64_sha256':_array_hash(p),'weights_float64_sha256':_array_hash(w),
              'calibration_residual_mse_before':float(np.mean(residual**2)),'calibration_residual_mse_after':float(np.mean((x@w-residual)**2)),
              'fit_scope':'Unlabeled fit only; the root-controlled evaluation campaign still uses labels for scoring.'}

def check(freeze_path,expected_freeze_sha=None):
    if expected_freeze_sha is not None and digest(freeze_path)!=expected_freeze_sha:raise ValueError('Uniform control freeze changed')
    f=json.loads(Path(freeze_path).read_text())
    if f.get('spec')!=SPEC:raise ValueError('Only the one fixed H02-matched uniform control is allowed')
    for rel,h in f['hashes'].items():
        if digest(ROOT/rel)!=h:raise ValueError('Uniform input/source drift: '+rel)
    for rel in ['residual_open1b/uniform_head.py','residual_open1b/head.py','residual_open1b/head_runner.py']:
        if rel not in f['hashes']:raise ValueError('Required control source not frozen: '+rel)
    phase_check();return f

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--trial',required=True);parser.add_argument('--freeze',required=True);args=parser.parse_args()
    freeze_sha=digest(args.freeze);f=check(args.freeze,freeze_sha)
    if f['trial']!=args.trial:raise ValueError('Reserved trial mismatch')
    folder=RUN/'trials'/args.trial
    if not (folder/'hypothesis.json').exists() or (folder/'decision.json').exists():raise ValueError('Fresh root-reserved trial required')
    if (folder/'head-weight.npy').exists() or (folder/'artifact.json').exists():raise FileExistsError('Uniform control already started; do not overwrite')
    state=json.loads((RUN/'state.json').read_text())
    if datetime.datetime.now(datetime.timezone.utc)>=datetime.datetime.fromisoformat(state['deadline']):raise TimeoutError('Campaign deadline exhausted')
    native=ROOT/f['native_folder'];cache=[cached(native,t,'calibration',labels=False) for t in ['memory','updates']]
    if any(c['truth'] is not None or c['gold'].size for c in cache):raise ValueError('Fit unexpectedly loaded gold labels')
    if [len(c['features']) for c in cache]!=[64,32]:raise ValueError('Wrong fixed calibration counts')
    x=np.concatenate([c['features'] for c in cache]);p0=np.concatenate([c['p'] for c in cache]);begin=time.perf_counter()
    try:
        weights,metadata=fit_uniform(x,p0);weights=weights.astype(np.float32);weight_path=folder/'head-weight.npy';np.save(weight_path,weights)
        metadata.update(source_sha256=digest(ROOT/'residual_open1b/head.py'),runner_sha256=digest(Path(__file__)),weight_sha256=digest(weight_path),
                        runtime_weight_dtype='float32; shared apply computesfloat64',wall_fit_seconds=time.perf_counter()-begin,
                        no_gradients=True,fit_labels_accessed=False,freeze_sha256=freeze_sha,source_native_folder=str(native))
        dump(folder/'artifact.json',SPEC);dump(folder/'fit.json',metadata)
        # Shared evaluator writes predictions before loading each split's truth.
        results=evaluate_folder(native,weights,SPEC['alpha'],SPEC['id'],folder/'observations',splits=('calibration','selection'),weight_path=weight_path)
        check(args.freeze,freeze_sha)
        entry={'artifact':SPEC,'weight_path':str(weight_path),'results':results,'trial':args.trial,'fit':metadata}
        dump(folder/'uniform-entry.json',entry)
        target=RUN/'uniform-head-development.json'
        if target.exists():raise FileExistsError(target)
        dump(target,{SPEC['id']:entry})
        print(json.dumps({'trial':args.trial,'id':SPEC['id'],'selection':{t:v['selection']['accuracy'] for t,v in results.items()},'labels_fit_n':0,'no_new_model_calls':True},indent=2))
    except Exception as error:
        dump(folder/'uniform-error.json',{'type':type(error).__name__,'message':str(error),'traceback':traceback.format_exc()});raise
if __name__=='__main__':main()
