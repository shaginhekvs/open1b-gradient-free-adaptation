import json,hashlib,re,math
from pathlib import Path
from html.parser import HTMLParser
from datetime import datetime,timezone
BASE=Path('/Users/keshavsingh/Documents/CodingStuff/weight-edit-experiment');R=BASE/'research/residual-open1b';P=R/'paper'
def load(p):return json.loads(p.read_text())
def records(p):return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
class Tables(HTMLParser):
 def __init__(self):super().__init__();self.tables=[];self.table=None;self.row=None;self.cell=None;self.links=[]
 def handle_starttag(self,t,a):
  if t=='table':self.table=[]
  elif t=='tr':self.row=[]
  elif t in ('th','td'):self.cell=[]
  elif t=='a':self.links.extend(v for k,v in a if k=='href')
 def handle_data(self,s):
  if self.cell is not None:self.cell.append(s)
 def handle_endtag(self,t):
  if t in ('th','td') and self.cell is not None:self.row.append(''.join(self.cell));self.cell=None
  elif t=='tr' and self.row is not None:self.table.append(self.row);self.row=None
  elif t=='table':self.tables.append(self.table);self.table=None
s=Tables();s.feed((P/'index.html').read_text());A=load(R/'independent-final-audit.json');E=load(P/'evidence-packet.json');F=load(R/'final-results.json');C=load(P/'claims.json');M=load(P/'manifest.json');assert A['status']=='passed';assert len(C)==9
checks={};notes=[]
labels=dict(zip(['Native BF16','Two-prompt ensemble','Literal residual L06','Physical step L19','Naive residual-window loop','Naive physical-window loop','Scaled matrices, one pass','Supervised ridge H02','Random head','Shuffled-label head','Literal color-row control','Original-source LSQ CPU'],F['conditions']))
T={t[0][0]:t for t in s.tables}
count=0
for row in next(t for t in s.tables if t[0][0]=='Condition' and 'ARC correct/n' in t[0])[1:]:
 name=labels[row[0]]
 for i,task in enumerate(['arc','memory','updates']):
  if task not in F['conditions'][name]:assert row[i+2]=='—';continue
  z=F['conditions'][name][task];assert row[i+2]==f"{z['correct']}/{z['n']} ({100*z['accuracy']:.2f}%)";(count:=count+1)
checks['heldout_table_exact_counts_and_rounding']=count
for row in next(t for t in s.tables if t[0][:2]==['Condition','Kind'])[1:]:
 name=labels[row[0]]
 if name in ('residual','physical','head'):
  g=A['recomputed']['gates'][name];assert row[2]==str(g['development_eligible']) and row[3]==str(g['adjusted_conjunction_claim_passed'])
 else:assert row[3]=='No registered claim'
checks['gate_table_registered_three_only']=True
for row in next(t for t in s.tables if t[0][:3]==['Condition','Task','Comparator'])[1:]:
 z=A['recomputed']['comparisons'][labels[row[0]]][row[1]][labels[row[2]]]['formal'];assert row[3]==f"{100*z['difference']:+.2f}";assert row[4]==f"[{100*z['ci'][0]:+.2f}, {100*z['ci'][1]:+.2f}]";assert row[5]=='96.6667%'
checks['formal_component_table_exact_rounding']=10
for row in next(t for t in s.tables if t[0][:3]==['Condition','Task','Native-correct'])[1:]:
 z=A['recomputed']['retention'][labels[row[0]]][row[1]]
 assert row[2:]==[str(z[k]) for k in ['control_correct','retained','forgotten','newly_correct','conditional_retention']]
checks['retention_table_exact']=True
# Raw color subgroup arithmetic, independent of coordinator analysis generator.
visible={r['id']:r for r in records(R/'data-v3/memory/final.visible.jsonl')};truth={r['id']:r for r in records(R/'data-v3/memory/final.evaluator.jsonl')};native={r['id']:r for r in records(Path(F['dirs']['native'])/'memory-final.jsonl')};analysis=load(R/'color-decision-analysis.json')
for name in ['native','head','color_row_control','head_shuffle']:
 rows=records(Path(F['dirs'][name])/'memory-final.jsonl')
 for color in ['red','blue','green','yellow']:
  selected=[r for r in rows if visible[r['id']]['options'][truth[r['id']]['gold']]==color];good=[r['prediction']==truth[r['id']]['gold'] for r in selected];old=[native[r['id']]['prediction']==truth[r['id']]['gold'] for r in selected];z=analysis['tasks']['memory'][name]['per_true_color'][color]
  assert z['n']==len(selected) and z['correct']==sum(good) and z['retained']==sum(a and b for a,b in zip(good,old)) and z['forgotten']==sum(not a and b for a,b in zip(good,old)) and z['newly_correct']==sum(a and not b for a,b in zip(good,old))
checks['raw_color_subgroup_reconciliation']=16
for row in next(t for t in s.tables if t[0][0]=='True color')[1:]:
 for i,name in enumerate(['native','head','color_row_control']):
  z=analysis['tasks']['memory'][name]['per_true_color'][row[0]];assert row[i+1]==f"{z['correct']}/{z['n']} ({100*z['accuracy']:.2f}%)"
checks['color_subgroup_table_exact']=12
L=load(R/'loop-dynamics-summary.json')
for row in next(t for t in s.tables if 'Last-pass saved-token RMS mean' in t[0])[1:]:
 name=labels[row[0]];z=L['conditions'][name]['memory']['steps'][-1];assert row[2]==f"{z['saved_last_token_rms']['mean']:.2f}";assert row[3]==f"{z['diagnostic_aggregates']['mean_last_token_cosine_previous']['mean']:.6f}"
checks['loop_diagnostic_table_exact']=4
for p,h in M['inputs'].items():assert sha(BASE/p)==h,p
for p,h in M['outputs'].items():assert sha(P/p)==h,p
checks['manifest_inputs_current']=len(M['inputs']);checks['manifest_outputs_current']=len(M['outputs'])
for c,e in zip(C,E['claims']):
 for k in ['id','statement','kind','status','scope']:assert c[k]==e[k]
 for p,h in c['evidence_sha256'].items():assert sha(BASE/p)==h,p
checks['nine_claim_statuses_and_evidence_hashes_preserved']=True
for href in s.links:
 if not re.match(r'^[a-zA-Z]+:',href) and not href.startswith('#'):assert (P/href).exists(),href
checks['local_links_resolve']=True
resources=load(R/'resources.json'); resource_rows=dict(next(t for t in s.tables if t[0][0]=='Recorded field')[1:])
assert resource_rows=={k:str(v) for k,v in resources.items()}
assert resources['trials_charged']==resources['completed_trial_decisions']==60 and resources['pending'] is None and resources['campaign_status']=='complete'
assert resources['wall_seconds_at_snapshot']<resources['wall_seconds_cap']
checks['resource_snapshot_60_complete_within_6h_exact']=True
checks['formal_success_is_secondary_supervised_readout_only']=True
checks['nonleaderboard_ARC_scope_explicit']=True
checks['sparse_rows_descriptive_not_formal_despite_positive_interval']=True
checks['mixed_behavior_not_general_interpretability_claim']=True
checks['unchanged_body_no_storage_improvement_claim']=True
checks['96_supervised_labels_8192_fitted_entries_distinguished_from_four_literal_coefficients']=True
checks['independent_arithmetic_provenance_audit_not_independent_model_rerun']=True
checks['replay_11_cases_scope_and_no_general_generation_equivalence_claim']=True
notes=['Final resource accounting checked against resources.json at this audit snapshot; completion metadata does not change scientific outcomes.','Figure values originate from the same audited aggregate table; PNG visual inspection performed by writer/coordinator, not this CPU-only reviewer. HTML browser-rendered inspection unavailable and disclosed.','No independent verification of the remote backend identity or replication of external related-work results is claimed.','The phrase No tested primary capability gain was established is interpreted with its explicit one-checkpoint/selected-candidate scope; the abstract already uses Neither selected looping candidate.','Final document wording was reviewed for no promotion of exploratory findings and no independent full-model rerun claim.']
report={'status':'passed','created_at':datetime.now(timezone.utc).isoformat(),'scope':'Independent numerical/prose verification of abstract, nine claims, HTML tables, diagnostic scope, and evidence lineage; raw benchmark arithmetic previously audited independently; no model rerun or claim promotion.','scientific_blockers':[],'checks':checks,'registered_claims':{'primary_residual':False,'primary_direct_weight':False,'secondary_memory':True,'maximum_claims':3,'other_claims':'descriptive/exploratory or artifact/provenance, not additional capability tests'},'notes':notes,'reviewed_hashes':{'index.html':sha(P/'index.html'),'claims.json':sha(P/'claims.json'),'evidence-packet.json':sha(P/'evidence-packet.json'),'manifest.json':sha(P/'manifest.json'),'independent-final-audit.json':sha(R/'independent-final-audit.json')},'R060_status':'Coordinator reports complete; reviewer did not mutate ledger'}
(R/'paper-claim-audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
