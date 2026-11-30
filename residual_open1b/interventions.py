"""Preregistered behavioral fact interventions; no neuron interpretability claim."""
import json,re
from pathlib import Path
COLORS=('red','blue','green','yellow')
BIND=re.compile(r"([A-Z][a-z]+)'s assigned colour is (red|blue|green|yellow)\.")
UPDATE=re.compile(r"Update: ([A-Z][a-z]+)'s assigned colour is now (red|blue|green|yellow);")
QUERY=re.compile(r"which colour belongs to ([A-Z][a-z]+)\?")
def variants(row):
 text=row['prompt'];qm=QUERY.search(text);assert qm;name=qm.group(1);bindings=list(BIND.finditer(text));assert len(bindings)==4
 up=UPDATE.search(text);target=up if up else next(m for m in bindings if m.group(1)==name)
 assert target.group(1)==name
 # For updates, alter only the obsolete queried binding; for recall, a different entity.
 nuisance=next(m for m in bindings if (m.group(1)==name if up else m.group(1)!=name))
 def edit(m):
  before=m.group(2);after=COLORS[(COLORS.index(before)+1)%4];a,b=m.span(2)
  return text[:a]+after+text[b:],after
 relevant,new=edit(target);irrelevant,_=edit(nuisance)
 expected=row['options'].index(target.group(2));new_expected=row['options'].index(new)
 return [(row|{'id':row['id']+':original'},expected,'original'),(row|{'id':row['id']+':relevant','prompt':relevant},new_expected,'relevant'),(row|{'id':row['id']+':irrelevant','prompt':irrelevant},expected,'irrelevant')]
def selftest():
 base={'id':'invented','task_kind':'memory','options':list(COLORS),'prompt':"Remember these assignments exactly. Ada's assigned colour is red. Ben's assigned colour is blue. Cora's assigned colour is green. Drew's assigned colour is yellow.\nAccording to the assignments, which colour belongs to Ada?"}
 v=variants(base);assert [a[1] for a in v]==[0,1,0];assert "Ben's assigned colour is green." in v[2][0]['prompt']
 u=base|{'task_kind':'updates','prompt':base['prompt'].split('\n')[0]+"\nUpdate: Ada's assigned colour is now green; this replaces the earlier assignment.\nAfter the update, which colour belongs to Ada?"};v=variants(u);assert [a[1] for a in v]==[2,3,2];assert "Ada's assigned colour is blue." in v[2][0]['prompt'];assert 'is now green;' in v[2][0]['prompt']
 return {'invented_parser_checks_passed':True,'empirical_cases':0}
def diagnose(predictors,folder):
 """predictors maps frozen name to callback(row)->prediction record. No tuning."""
 from residual_open1b.data import load
 folder=Path(folder);folder.mkdir(parents=True,exist_ok=False);allresult={}
 for name,predict in predictors.items():
  out=[];spec=[]
  for task in ('memory','updates'):
   selected=load(task,'final')[:16]
   for row in selected:
    for edited,gold,kind in variants(row):
     out.append(predict(edited)|{'task_kind':task,'intervention_kind':kind,'original_id':row['id']});spec.append({'id':edited['id'],'gold':gold,'kind':kind,'task':task,'original_id':row['id']})
  path=folder/(name+'.jsonl');assert not path.exists();path.write_text(''.join(json.dumps(r)+'\n' for r in out))
  # Cross-check parser-derived original targets against held-out evaluator only after predictions close.
  truths={r['id']:r['gold'] for t in ('memory','updates') for r in load(t,'final','evaluator')}
  assert all(s['gold']==truths[s['original_id']] for s in spec if s['kind']!='relevant')
  summary={}
  for task in ('memory','updates'):
   rr=[(r,s) for r,s in zip(out,spec) if s['task']==task];groups={}
   for r,s in rr:groups.setdefault(s['original_id'],{})[s['kind']]=(r,s)
   summary[task]={'n_original':16,'n_inferences':48,'accuracy':{k:sum(r.get('prediction')==s['gold'] for r,s in rr if s['kind']==k)/16 for k in ('original','relevant','irrelevant')},'irrelevant_prediction_invariance':sum(all('error' not in g[k][0] and 'prediction' in g[k][0] for k in ('original','irrelevant')) and g['original'][0]['prediction']==g['irrelevant'][0]['prediction'] for g in groups.values())/16,'relevant_correct_switch':sum(g['original'][0].get('prediction')==g['original'][1]['gold'] and g['relevant'][0].get('prediction')==g['relevant'][1]['gold'] for g in groups.values())/16,'unanswered':sum('error' in r for r,s in rr)}
  allresult[name]=summary
 (folder/'summary.json').write_text(json.dumps({'results':allresult,'scope':'descriptive fixed first16 per task; relevant current-fact response and irrelevant/stale-fact invariance; not mechanistic neuron/circuit attribution; counterfactual duplicate-color assignments differ from original bijective generator; errors count as failures; no tuning or multiplicity-adjusted claim'},indent=2)+'\n');return allresult
if __name__=='__main__':print(json.dumps(selftest()))
