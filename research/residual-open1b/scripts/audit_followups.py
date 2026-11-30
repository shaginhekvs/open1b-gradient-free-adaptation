"""CPU-only arithmetic/provenance audits of frozen behavioral/export records."""
import argparse,hashlib,importlib.util,json,re
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3];RUN=ROOT/'research/residual-open1b';DATA=RUN/'data-v3'
def read(path):return json.loads(Path(path).read_text())
def rows(path):return [json.loads(s) for s in Path(path).read_text().splitlines()]
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def auditor():
 p=RUN/'scripts/independent_final_audit.py';spec=importlib.util.spec_from_file_location('independent_helper',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
C=('red','blue','green','yellow')
def edits(row,task):
 text=row['prompt'];query=re.findall(r'which colour belongs to ([A-Za-z]+)\?',text);assert len(query)==1;name=query[0];bindings=list(re.finditer(r"\b([A-Za-z]+)'s assigned colour is (red|blue|green|yellow)\.",text));assert len(bindings)==4;updates=list(re.finditer(r"Update: ([A-Za-z]+)'s assigned colour is now (red|blue|green|yellow);",text));assert len(updates)==(task=='updates')
 target=updates[-1] if updates else [m for m in bindings if m.group(1)==name][0];assert target.group(1)==name
 nuisance=([m for m in bindings if m.group(1)==name] if updates else [m for m in bindings if m.group(1)!=name])[0]
 def replace(match):
  old=match.group(2);new=C[(C.index(old)+1)%4];start,end=match.span(2);return text[:start]+new+text[end:],new
 changed,new=replace(target);irrelevant,_=replace(nuisance);oldgold=row['options'].index(target.group(2));newgold=row['options'].index(new);assert oldgold!=newgold
 return {'original':(row['prompt'],oldgold),'relevant':(changed,newgold),'irrelevant':(irrelevant,oldgold)}
def intervention_audit():
 from transformers import AutoTokenizer
 helper=auditor();tokenizer=AutoTokenizer.from_pretrained(str(RUN/'upstream-source'),local_files_only=True,trust_remote_code=False);reported=read(RUN/'intervention-results.json');final=read(RUN/'final-results.json');rawdir=RUN/'trials/R058/observations';expected_names=['native','residual','physical','head','color_row_control'];assert set(reported['results'])==set(expected_names);truth={t:{r['id']:r for r in rows(DATA/t/'final.evaluator.jsonl')} for t in ['memory','updates']};selected={t:rows(DATA/t/'final.visible.jsonl')[:16] for t in truth};summary={};differences={};hashes={};total=0
 for name in expected_names:
  rr=rows(rawdir/(name+'.jsonl'));assert len(rr)==96 and len({r['id'] for r in rr})==96 and all('error' not in r for r in rr);byid={r['id']:r for r in rr};summary[name]={};differences[name]={};total+=len(rr);hashes[str((rawdir/(name+'.jsonl')).relative_to(ROOT))]=sha(rawdir/(name+'.jsonl'))
  for task,originals in selected.items():
   good={k:0 for k in ['original','relevant','irrelevant']};invariant=0;switch=0;max_original_difference=0.;archive={r['id']:r for r in rows(Path(final['dirs'][name])/f'{task}-final.jsonl')}
   for original in originals:
    variants=edits(original,task);assert variants['original'][1]==truth[task][original['id']]['gold'];assert variants['irrelevant'][1]==variants['original'][1];group={}
    for kind,(prompt,gold) in variants.items():
     edited=original|{'id':original['id']+':'+kind,'prompt':prompt};record=byid[edited['id']];assert record['task_kind']==task and record['intervention_kind']==kind and record['original_id']==original['id'];tokens,_,ph=helper.alias_prompt(tokenizer,edited,task);assert record['prompt_sha256']==ph and record['token_ids_sha256']==hashlib.sha256(json.dumps(tokens).encode()).hexdigest();p=np.asarray(record['p']);assert np.isfinite(p).all() and (p>=0).all() and np.isclose(p.sum(),1) and record['prediction']==int(p.argmax());assert record['answer']==original['options'][record['prediction']];good[kind]+=record['prediction']==gold;group[kind]=(record,gold)
    old=group['original'][0];prior=archive[original['id']];assert old['prediction']==prior['prediction'];error=float(np.max(np.abs(np.asarray(old['p'])-prior['p'])));assert error<1e-12;max_original_difference=max(max_original_difference,error)
    invariant+=group['original'][0]['prediction']==group['irrelevant'][0]['prediction'];switch+=(group['original'][0]['prediction']==group['original'][1] and group['relevant'][0]['prediction']==group['relevant'][1])
   summary[name][task]={'n_original':16,'n_inferences':48,'accuracy':{k:v/16 for k,v in good.items()},'irrelevant_prediction_invariance':invariant/16,'relevant_correct_switch':switch/16,'unanswered':0};differences[name][task]=max_original_difference
  assert not helper.compare_subset(summary[name],reported['results'][name])
 out={'status':'passed','conditions':5,'records_checked':total,'no_errors':True,'facts_targets_reconstructed_independently':True,'all_prompt_and_token_hashes_match_reconstructed_variants':True,'original_predictions_match_final_archive':True,'maximum_original_probability_differences':differences,'recomputed':summary,'scope':'CPU arithmetic/input reconstruction only; no modelrerun;16originalcases/task comprise8counterfactualpairs, variants arecorrelated, no inferentialintervalorformalinterpretabilityclaim','interpretation':'H02 improves recallcorrectswitch6/16to12/16 but worsensother-factpredictioninvariance12/16to10/16. Updatestalenuisance15/16to16/16. Mixedbehavioralresult, notunqualifiedinterpretabilityimprovement. Recallcyclingmakesduplicatecolorsoutsideoriginalbijectivegenerator.','source_hashes':hashes|{'research/residual-open1b/intervention-results.json':sha(RUN/'intervention-results.json')},'generator_sha256':sha(Path(__file__))};(RUN/'intervention-audit.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({'status':out['status'],'records':total,'max_original_difference':max(v for d in differences.values() for v in d.values()),'interpretation':out['interpretation']}))
def artifact_audit():
 helper=auditor();freeze=read(RUN/'final-freeze.json');report=read(RUN/'artifact-verification.json');audit=read(RUN/'independent-final-audit.json');assert audit['status']=='passed' and report['passed'];assert report['code_sha256']==freeze['hashes']['residual_open1b/export_verify.py'];assert set(report['artifacts'])=={'residual','physical','head','color_row_control'};checks={};inputs={};total=0
 for name,item in report['artifacts'].items():
  path=Path(item['path']);meta=read(path/'adapter.json');assert meta==item['export_metadata'];before_after=read(RUN/'trials/R059'/(name+'-replay.json'));before,after=before_after['before'],before_after['after'];assert len(before)==len(after)==(2 if name=='head' else 3);assert before_after['report']==item;total+=len(before);casechecks=[]
  for a,b,declared in zip(before,after,item['checks']):
   assert 'error' not in a and 'error' not in b and a['id']==b['id']==declared['id'];assert np.array_equal(np.asarray(a['p']),np.asarray(b['p'])) and a['prediction']==b['prediction']==int(np.argmax(a['p']));assert declared['prediction_equal'] and declared['probabilities_exact'] and declared['both_answered'] and declared['max_probability_difference']==0
   task='arc' if a['id'].startswith('arc:') else ('updates' if ':updates:' in a['id'] else 'memory');archived={r['id']:r for r in rows(Path(audit['recomputed']['dirs'][name])/f'{task}-final.jsonl')};prior=archived[a['id']];difference=float(np.max(np.abs(np.asarray(a['p'])-prior['p'])));assert a['prediction']==prior['prediction'] and difference<1e-12;casechecks.append({'id':a['id'],'before_after_exact':True,'archived_final_probability_difference':difference})
  assert meta['base']['checkpoint_sha256']==audit['integrity']['checkpoint_full_sha256'] and meta['base']['quantized_forward'] is False and meta['base']['base_not_bundled'];st=Path(meta['base']['checkpoint']).stat();assert st.st_size==freeze['checkpoint_stat']['size'] and st.st_mtime_ns==freeze['checkpoint_stat']['mtime_ns']
  for rel,h in meta['base']['files'].items():assert sha(ROOT/rel)==h==freeze['hashes'][rel]
  for rel,h in meta['source_hashes'].items():assert sha(ROOT/rel)==h==freeze['hashes'][rel]
  special={}
  if name=='physical':
   assert meta['kind']=='forward' and meta['physical_overlay_baked'] and meta['runtime_recipe']['mode']=='naive' and meta['runtime_recipe']['passes']==meta['source_recipe']['passes'];overlay=path/'weight-overlay.safetensors';assert sha(overlay)==meta['overlay_sha256'];
   from safetensors import safe_open
   import torch
   with safe_open(str(overlay),framework='pt',device='cpu') as edited,safe_open(str(RUN/'upstream-source/model.safetensors'),framework='np') as source:
    keys=list(edited.keys());assert len(keys)==meta['changed_matrix_count']==8;factor=meta['source_recipe']['gain']/meta['source_recipe']['passes'];elements=0
    for key in keys:
     parts=key.split('.');layer=int(parts[2]);assert meta['source_recipe']['start']<=layer<meta['source_recipe']['end'];sourcekey=f'blocks.{layer}.'+('attn.wo.weight' if '.self_attn.o_proj.' in key else 'ffn.w_down.weight');raw=source.get_tensor(sourcekey).astype(np.float32);expected=helper.bf16_round(helper.bf16_round(raw)*factor);actual=edited.get_tensor(key);assert actual.dtype==torch.bfloat16;actual=actual.float().numpy();assert np.array_equal(actual,expected);elements+=actual.size
   special={'overlay_matrices':8,'elements':elements,'all_BF16_values_match_scaled_original_source':True,'no_double_scaling_recipe':True}
  elif name=='head':
   assert meta['kind']=='head' and meta['shape']==[2048,4] and tuple(meta['color_order'])==C;weight=path/'head-weight.npy';assert sha(weight)==meta['head_sha256']==sha(Path(freeze['conditions'][name]['weight_path']));w=np.load(weight,allow_pickle=False);assert w.dtype==np.float32 and w.shape==(2048,4) and np.isfinite(w).all();special={'float32_sidecar_weights_exact_selected_file':True,'parameters':8192,'not_baked_original_lm_head':True}
  elif name=='color_row_control':
   assert meta['kind']=='row_forward';npz=path/'row-program.npz';side=path/'row-program.json';source=Path(freeze['conditions'][name]['row_program_path']);assert sha(npz)==meta['program_sha256']==sha(source) and sha(side)==meta['program_metadata_sha256']==sha(source.with_suffix('.json'));special={'original_row_program_copy_exact':True,'source_recipe_validated_in_raw_audit':True}
  else:assert meta['kind']=='forward' and not meta['physical_overlay_baked'] and meta['changed_matrix_count']==0 and meta['runtime_recipe']==freeze['conditions'][name]['artifact'];special={'graph_recipe_exact':True,'no_original_parameter_array_edit':True}
  checks[name]={'case_pairs':len(before),'checks':casechecks,'metadata_and_base_source_hashes_match':True,'details':special};inputs[str((path/'adapter.json').relative_to(ROOT))]=sha(path/'adapter.json');inputs[str((RUN/'trials/R059'/(name+'-replay.json')).relative_to(ROOT))]=sha(RUN/'trials/R059'/(name+'-replay.json'))
 assert total==11
 out={'status':'passed','fresh_instance_replay_case_pairs':total,'adapters':checks,'scope':'Independent CPU audit of recordedbefore/after predictions, serializedarrays andmanifestlineage; freshsourceinstances wereexecutedbyfrozenR059driver, not independently rerunbythisauditor. Oneexample/supportedtaskisnotexhaustiveequivalence orqualitybenchmark.','full_checkpoint_hash':'ReuseindependentrawauditfullSHA plusunchangedstat; frozendriverrecordsfullmasterverificationoneachfreshadapterload. No newmodelcalls.','source_hashes':inputs|{'research/residual-open1b/artifact-verification.json':sha(RUN/'artifact-verification.json')},'generator_sha256':sha(Path(__file__))};(RUN/'artifact-audit.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({'status':out['status'],'case_pairs':total,'adapters':list(checks)}))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['interventions','artifacts']);p.add_argument('--authorize-final-read',action='store_true',required=True);a=p.parse_args();intervention_audit() if a.stage=='interventions' else artifact_audit()
