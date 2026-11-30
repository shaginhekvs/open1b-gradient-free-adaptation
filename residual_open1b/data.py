"""Fresh split-isolated ARC and paired recall/update data; no model execution."""
import hashlib,json,random
from pathlib import Path
from residual_open1b.campaign import RUN,ROOT,dump
DATA=RUN/'data-v3'
SOURCE=ROOT/'research/looping-open1b/data/sources/ARC-Challenge'
NAMES=['Ada','Ben','Cora','Drew','Eli','Faye','Gina','Hugo','Iris','Jack','Lena','Maya']
COLOURS=['red','blue','green','yellow']
FILLERS=['A quiet forest has tall trees.','Rivers flow past the old stone bridge.','Clouds drift above the distant hills.','This paragraph gives no colour assignments.']
VISIBLE=('id','prompt','options')
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def digest(text):return hashlib.sha256(text.encode()).hexdigest()
def load(task,split,kind='visible'):
 if kind not in ('visible','evaluator'):raise ValueError(kind)
 rows=[json.loads(line) for line in (DATA/task/f'{split}.{kind}.jsonl').read_text().splitlines()]
 return [r|{'task_kind':task} for r in rows] if kind=='visible' else rows

def old_exposure():
 ids=set();prompts=set();files=[]
 for path in sorted((ROOT/'research').rglob('*.jsonl')):
  if RUN in path.parents:continue
  files.append(str(path.relative_to(ROOT)))
  for line in path.read_text().splitlines():
   try:r=json.loads(line)
   except (ValueError,TypeError):continue
   if not isinstance(r,dict):continue
   if isinstance(r.get('id'),str) and r['id'].startswith('arc:'):ids.add(r['id'])
   if isinstance(r.get('prompt'),str):prompts.add(digest(r['prompt']))
 return ids,prompts,files

def write(task,split,rows):
 folder=DATA/task;folder.mkdir(parents=True,exist_ok=True)
 for kind in ('visible','evaluator'):
  path=folder/f'{split}.{kind}.jsonl'
  if path.exists():raise FileExistsError(path)
  payload=[{k:v for k,v in r.items() if k in VISIBLE} if kind=='visible' else {k:v for k,v in r.items() if k not in ('prompt','options')} for r in rows]
  path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in payload))

def prepare_arc(old_ids,seen):
 import pyarrow.parquet as pq
 canonical_old_ids={i.rsplit(':',1)[-1] for i in old_ids}
 old_manifest=json.loads((ROOT/'research/looping-open1b/data/manifest.json').read_text())['arc'];report={};indices={}
 for source,split,n,seed in [('train','calibration',48,2026112901),('validation','selection',96,2026112902),('test','final',None,2026112903)]:
  path=SOURCE/f'{source}-00000-of-00001.parquet';rows=sorted(pq.read_table(path).to_pylist(),key=lambda r:r['id']);random.Random(seed).shuffle(rows);selected=[];rejected=0
  for r in rows:
   item_id='arc:'+source+':'+r['id'];h=digest(r['question'])
   if item_id in old_ids or r['id'] in canonical_old_ids or h in seen:rejected+=1;continue
   labels=r['choices']['label'];selected.append({'id':item_id,'prompt':r['question'],'options':r['choices']['text'],'gold':labels.index(r['answerKey']),'group':item_id,'source_id':r['id']});seen.add(h)
   if n is not None and len(selected)==n:break
  if n is not None and len(selected)!=n:raise RuntimeError(f'Insufficient fresh{source}: {len(selected)}/{n}')
  write('arc',split,selected);indices[split]=[r['id'] for r in selected];report[split]={'source_split':source,'source_rows':len(rows),'n':len(selected),'seed':seed,'excluded_while_sampling':rejected,'source_sha256':sha(path)}
 private=DATA/'private';private.mkdir(exist_ok=True);dump(private/'arc-selected-ids.json',indices)
 return {'repo':old_manifest['repo'],'revision':old_manifest['revision'],'subset':'ARC-Challenge','license':old_manifest['license'],'samples':report,'selection_ids_location':'private/arc-selected-ids.json; notprovidedtoproposer','scope':'publicscienceMCQ; no pretrainingcontaminationguarantee'}

def prepare_memory(seen,updates=False):
 task='updates' if updates else 'memory';spec=[('calibration',32,2026112931),('selection',64,2026112932),('final',256,2026112933)] if updates else [('calibration',64,2026112911),('selection',128,2026112912),('final',640,2026112913)];report={}
 for split,n,seed in spec:
  rng=random.Random(seed);rows=[];rejects=0
  for k in range(n//2):
   for attempt in range(100000):
    names=rng.sample(NAMES,4);values=rng.sample(COLOURS,4);query=rng.randrange(4);other=(query+rng.randrange(1,4))%4;opts=rng.sample(COLOURS,4);repeat=[0,8,24,48][k%4];filler=' '.join(rng.choice(FILLERS) for _ in range(repeat));pair=[]
    update_targets=rng.sample([c for c in COLOURS if c!=values[query]],2) if updates else None
    for member in range(2):
     v=values.copy()
     if member and not updates:v[query],v[other]=v[other],v[query]
     bindings=' '.join(f"{name}'s assigned colour is {colour}." for name,colour in zip(names,v))
     if updates:
      target=update_targets[member];text=f"Remember the assignments and apply later corrections. {bindings}\n{filler}\nUpdate: {names[query]}'s assigned colour is now {target}; this replaces the earlier assignment.\nAfter the update, which colour belongs to {names[query]}?"
     else:
      target=v[query];text=f'Remember these assignments exactly. {bindings}\n{filler}\nAccording to the assignments, which colour belongs to {names[query]}?'
     pair.append({'id':f'residual:{task}:{split}:{k}:{member}','prompt':text,'options':opts,'gold':opts.index(target),'group':f'residual:{task}:{split}:{k}','distractor_sentences':repeat,'member':member,'query_name':names[query]})
    hh=[digest(r['prompt']) for r in pair]
    if len(set(hh))==2 and not any(h in seen for h in hh):break
    rejects+=1
   else:raise RuntimeError('Synthetic uniqueness exhausted')
   rows.extend(pair);seen.update(hh)
  write(task,split,rows);report[split]={'n':n,'groups':n//2,'seed':seed,'rejected_duplicate_pairs':rejects,'distractor_sentences':[0,8,24,48]}
 return {'provenance':'newsynthetic pairedcolourassignment' if not updates else 'newsynthetic pairedlatecorrections','entity_pool':NAMES,'entity_sampling':'4distinct names from12 perpair;expanded beforemeasurements toensurefreshness','samples':report,'pairmeaning':'queried binding swap changes correctanswer' if not updates else 'sameinitialassignments, twodifferentlatercorrections change correctanswer'}

def validate():
 all_prompts={};counts={};old_ids,old_prompts,_=old_exposure();new_ids=set()
 for task in ('arc','memory','updates'):
  for split in ('calibration','selection','final'):
   visible=load(task,split);truth=load(task,split,'evaluator');assert [r['id'] for r in visible]==[r['id'] for r in truth];assert len({r['id'] for r in visible})==len(visible)
   for v,t in zip(visible,truth):
    assert set(v)=={'id','prompt','options','task_kind'} and 'gold' not in v;assert 'prompt' not in t and 'options' not in t
    assert v['id'] not in new_ids;new_ids.add(v['id']);h=digest(v['prompt']);assert h not in old_prompts and h not in all_prompts;all_prompts[h]=task+'/'+split
    assert 0<=t['gold']<len(v['options'])
    if task=='arc':assert v['id'] not in old_ids and t['source_id'] not in {x.rsplit(':',1)[-1] for x in old_ids}
   if task!='arc':
    groups={}
    for t in truth:groups.setdefault(t['group'],[]).append(t)
    assert all(len(g)==2 and g[0]['gold']!=g[1]['gold'] for g in groups.values())
   counts[task+'/'+split]=len(visible)
 return {'unique_ids':len(new_ids),'unique_prompt_hashes':len(all_prompts),'exact_old_prompt_overlap':0,'exact_within_new_prompt_overlap':0,'arc_old_id_overlap':0,'counts':counts,'scope':'exactprompt/ID isolation, notsemanticindependence orpretrainingisolation'}

def main():
 if (DATA/'manifest.json').exists():raise FileExistsError('Dataset already prepared; immutable once measured')
 DATA.mkdir(parents=True,exist_ok=True);old_ids,seen,files=old_exposure();prior_count=len(seen)
 manifest={'schema_version':3,'evaluator_version':'residual-v1_readoutv2fixed','data_amendment':'Premeasurement power amendment: R010premeasurement poweramendment: updatesfinal256/128pairs for5ppNIprecision; ARC913recall640 andallcal/selectionunchanged; canonicaloldsourceIDexclusion; earlierdraftspreserved; no modeloutputsused','arc':prepare_arc(old_ids,seen),'memory':prepare_memory(seen),'updates':prepare_memory(seen,True),'old_exposure_scan':{'jsonl_files':len(files),'arc_ids':len(old_ids),'prompt_hashes':prior_count,'paths_sha256':digest('\n'.join(files))},'model_visible_fields':['id','prompt','options'],'evaluator_only':['gold','group','source_id','member','query_name','distractor_sentences'],'final_boundary':'finalrows/labels withheldfromproposalworkers; rootownsfinalscoring','files':{}}
 for path in sorted(DATA.rglob('*.jsonl')):manifest['files'][str(path.relative_to(DATA))]={'sha256':sha(path),'rows':len(path.read_text().splitlines())}
 manifest['isolation_checks']=validate();dump(DATA/'manifest.json',manifest);print(json.dumps({'counts':manifest['isolation_checks']['counts'],'exact_old_prompt_overlap':0,'exact_within_new_prompt_overlap':0,'arc_revision':manifest['arc']['revision']},indent=2))
if __name__=='__main__':main()
