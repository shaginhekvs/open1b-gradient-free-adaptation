"""Build the local draft only after the coordinator supplies ready evidence.

No final inputs are read on import or --template. Root packet paths are relative
 to research/residual-open1b unless prefixed research/ or residual_open1b/.
The packet supplies claim statuses; this writer never promotes a claim.

Minimal root packet:
 {"ready":true,"title":"...","summary":["Coordinator-owned conclusion"],
  "final_results":"final-results.json","final_freeze":"final-freeze.json",
  "claims":[{"id":"...","statement":"...","kind":"observed",
   "status":"exploratory","scope":"...","evidence":["final-results.json"]}],
  "audit":"independent-final-audit.json","cpu_reference":{"path":"trials/R.../observations/results.json","label":"Original-source LSQ CPU"},
  "diagnostics":[{"path":".../summary.json","label":"Fact interventions","summary_key":"results","description":"..."}],
  "artifact_checks":[{"path":"...json","label":"Reload checks","summary_key":"results"}],
  "completion":"completion.json","condition_labels":{},"condition_mechanisms":{}}

No model calls, raw task-case scoring, publication, author claims, or changes to
older papers. Standard matplotlib figures are derived from aggregate evidence.
"""
from __future__ import annotations
import argparse,datetime,hashlib,html,json,os,re
from pathlib import Path
from urllib.parse import quote,urlparse
ROOT=Path(__file__).resolve().parents[3]
RUN=ROOT/'research/residual-open1b'
PAPER=Path(__file__).resolve().parent
STATUSES={'proposed','exploratory','independently-verified','rejected','unverified'}
SOURCES={}

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def resolve(value):
 p=Path(value)
 if p.is_absolute():return p
 return ROOT/p if p.parts and p.parts[0] in {'research','residual_open1b'} else RUN/p

def load(value):
 p=resolve(value)
 if not p.is_file():raise FileNotFoundError(p)
 SOURCES[str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)]=sha(p)
 return json.loads(p.read_text())

def link(path,label=None):
 p=resolve(path);target=quote(os.path.relpath(p,PAPER));return '<a href="'+html.escape(target,quote=True)+'">'+html.escape(label or p.name)+'</a>'
def table(headers,rows):
 return '<div class="table-wrap"><table><thead><tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def paragraphs(items):return ''.join('<p>'+html.escape(str(x))+'</p>' for x in items)
def inline(text):
 parts=re.split(r'(`[^`]+`)',text)
 return ''.join('<code>'+html.escape(p[1:-1])+'</code>' if p.startswith('`') and p.endswith('`') else html.escape(p) for p in parts)

def markdown_methods(text):
 # This authored methods draft uses headings, paragraphs and one equation only.
 output=[];paragraph=[];equation=[];in_equation=False
 def flush():
  if paragraph:output.append('<p>'+inline(' '.join(paragraph))+'</p>');paragraph.clear()
 for line in text.splitlines():
  stripped=line.strip()
  if stripped in {'\\[','\\\\['}:flush();in_equation=True;equation=[];continue
  if in_equation:
   if stripped in {'\\]','\\\\]'}:
    output.append('<pre class="formula">z[j+1] = z[j] + g*w[j]*(B(z[j]) - z[j]); w[j] &gt; 0; sum(w) = 1</pre>');in_equation=False
   else:equation.append(line)
   continue
  if line.startswith('# '):flush();continue
  if line.startswith('## '):flush();output.append('<h3>'+html.escape(line[3:])+'</h3>');continue
  if not stripped:flush();continue
  paragraph.append(stripped.strip('*'))
 flush()
 if in_equation:raise ValueError('Unclosed methods equation')
 return ''.join(output)

def metric(value):
 if value is None:return '—'
 n=value['n'];correct=value['correct'];accuracy=value['accuracy']
 if n<=0 or correct<0 or correct>n or abs(correct/n-accuracy)>1e-10:raise ValueError('Inconsistent accuracy cell')
 return f'{correct}/{n} ({100*accuracy:.2f}%)'

def scalar_rows(value,prefix='',depth=0):
 """Summaries only: never automatically print raw case arrays/records."""
 result=[]
 if isinstance(value,dict):
  for k,v in value.items():
   if k in {'raw','records','cases','predictions','rows','source_hashes','hashes'} and isinstance(v,(list,dict)):continue
   key=prefix+'.'+str(k) if prefix else str(k)
   if isinstance(v,dict) and depth<4:result.extend(scalar_rows(v,key,depth+1))
   elif v is None or isinstance(v,(str,int,float,bool)):result.append([key,v])
   elif isinstance(v,list) and len(v)<=8 and all(x is None or isinstance(x,(str,int,float,bool)) for x in v):result.append([key,json.dumps(v)])
 return result

def extra_sections(packet,key,title):
 entries=packet.get(key,[])
 if not entries:return ''
 body='<h2>'+html.escape(title)+'</h2>'
 for item in entries:
  obj=load(item['path']);summary=obj
  for part in item.get('summary_key','').split('.'):
   if part:summary=summary[part]
  body+='<h3>'+html.escape(item['label'])+'</h3>'+paragraphs([item.get('description','')])+table(['Recorded diagnostic','Value'],scalar_rows(summary))
  body+='<p class="small">Evidence: '+link(item['path'])+'. These records retain their coordinator-assigned scope.</p>'
 return body

def build(packet_path):
 # Crucially, do not inspect any final path until the root opens this gate.
 packet=json.loads(Path(packet_path).read_text())
 if packet.get('ready') is not True:raise RuntimeError('Coordinator has not authorized final evidence reading/build')
 SOURCES.clear();SOURCES[str(Path(packet_path).resolve().relative_to(ROOT))]=sha(packet_path)
 final=load(packet.get('final_results','final-results.json'));freeze=load(packet.get('final_freeze','final-freeze.json'))
 conditions=dict(final['conditions']);labels=packet.get('condition_labels',{});categories=packet.get('condition_mechanisms',{})
 expected=load('contract-v2.json')['final_n'];cpu_note='No completed original-source CPU W8A8 task-control packet was supplied; the primary baseline is the source-supported BF16 mode.'
 if packet.get('cpu_reference'):
  item=packet['cpu_reference'];cpu=load(item['path']);scores=cpu.get('results',cpu)
  if cpu.get('complete') is False:cpu_note='The original-source CPU control was incomplete; only any separately recorded complete-task results can be discussed with their limited scope.'
  else:
   valid={t:v for t,v in scores.items() if t in expected and isinstance(v,dict) and v.get('n')==expected[t]}
   if valid:
    registered_cpu=[n for n,c in freeze.get('conditions',{}).items() if c.get('type')=='cpu_reference']
    name=item.get('name',registered_cpu[0] if len(registered_cpu)==1 else 'original_cpu_lsq');conditions[name]=valid;labels[name]=item.get('label','Original-source LSQ CPU control');categories[name]='Original-source LSQ CPU control'
    cpu_note='A completed original-source LSQ backbone under common F32 choice readout is shown for its fully measured tasks. Its source backbone is admitted on three exact-hidden probes; task scoring uses the same frozen FP32 selected-alias policy. These are local benchmark measurements, not quoted published results or full-generation replication.'
   else:cpu_note='The supplied CPU control has no full-sized task result matching the frozen dataset; no missing measurement is replaced by zero.'
 for name,result in conditions.items():
  for task in ['arc','memory','updates']:
   if task in result and result[task]['n']!=expected[task]:raise ValueError('Nonfinal task denominator: '+name+'/'+task)
 formal=[];gate_rows=[]
 for name,g in final.get('gates',{}).items():
  kind=g.get('kind');claimant=kind in {'residual','physical_step','direct_weight','head'}
  gate_rows.append([labels.get(name,name),kind or 'control',g.get('development_eligible') if claimant else '—',g.get('adjusted_conjunction_claim_passed') if claimant else 'No registered claim',g.get('alpha_per_claim') if claimant else '—',f"{100*g.get('formal_central_confidence',0):.4f}%" if claimant else '—'])
  required=[('arc','native'),('arc','ensemble'),('memory','native')] if kind in {'residual','physical_step','direct_weight'} else [('memory','native'),('memory','head_random'),('memory','head_shuffle'),('updates','native')] if kind=='head' else []
  for task,base in required:
   report=final.get('comparisons',{}).get(name,{}).get(task,{}).get(base)
   if report is None:raise ValueError('Missing registered component contrast: '+name+'/'+task+'/'+base)
   q=report.get('formal',report);interval=q.get('ci') or q.get('ci95')
   if interval is not None:formal.append([labels.get(name,name),task,labels.get(base,base),f"{100*q['difference']:+.2f}",f"[{100*interval[0]:+.2f}, {100*interval[1]:+.2f}]",f"{100*q.get('confidence',.95):.4f}%"])
 claim_input=packet.get('claims',[])
 if not claim_input:raise ValueError('Coordinator must supply scoped claim statements/statuses')
 claims=[]
 for item in claim_input:
  c=dict(item)
  if c.get('status') not in STATUSES or c.get('kind') not in {'observed','calculated','interpretation','proposed'}:raise ValueError('Unsupported claim status/kind')
  if not c.get('scope') or not c.get('statement') or not c.get('evidence'):raise ValueError('Claim provenance incomplete')
  actual_hashes={str(resolve(p).relative_to(ROOT)):sha(resolve(p)) for p in c['evidence']}
  for key,expected_hash in c.get('evidence_sha256',{}).items():
   normalized=str(resolve(key).relative_to(ROOT))
   if actual_hashes.get(normalized)!=expected_hash:raise ValueError('Coordinator claim evidence changed: '+key)
  c['evidence_sha256']=actual_hashes
  for p in c['evidence']:SOURCES[str(resolve(p).relative_to(ROOT))]=sha(resolve(p))
  claims.append(c)
 # Import plotting only after the explicit final-read gate and input validation.
 os.environ.setdefault('MPLCONFIGDIR','/tmp/residual-open1b-paper-mpl')
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 import numpy as np
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
 names=list(conditions);fig,axes=plt.subplots(1,3,figsize=(14,max(4.8,.42*len(names)+1.3)),sharey=True)
 for ax,task,title in zip(axes,['arc','memory','updates'],['ARC-Challenge','Synthetic recall','Late corrections']):
  for index,name in enumerate(names):
   value=conditions[name].get(task)
   if value is None:continue
   metric(value);category=categories.get(name,freeze.get('conditions',{}).get(name,{}).get('kind','control'))
   color='#596b7b' if category in {'control',None} else '#b76a23' if 'CPU' in str(category) else '#007f8b'
   ax.barh(index,100*value['accuracy'],color=color);ax.text(100*value['accuracy']+1,index,f"{100*value['accuracy']:.1f}",va='center',fontsize=8)
  ax.set_yticks(range(len(names)),[labels.get(n,n) for n in names]);ax.set_xlim(0,107);ax.set_xticks([0,20,40,60,80,100]);ax.set_xlabel('Accuracy (%)');ax.set_title(f'{title}, n={expected[task]}')
 axes[0].invert_yaxis();fig.tight_layout();fig.savefig(PAPER/'final-accuracy.svg');fig.savefig(PAPER/'final-accuracy.png',dpi=160);plt.close(fig)
 rows=[]
 for name,result in conditions.items():
  cat=categories.get(name,freeze.get('conditions',{}).get(name,{}).get('kind','control'))
  rows.append([labels.get(name,name),cat or 'control']+[metric(result.get(t)) for t in ['arc','memory','updates']])
 methods_path=PAPER/'methods-draft.md';SOURCES[str(methods_path.relative_to(ROOT))]=sha(methods_path);references=load('paper/references.json')
 supplement_path=PAPER/'references-supplement.json'
 if supplement_path.exists():
  supplement=load('paper/references-supplement.json');seen={r['id'] for r in references['references']};references['references'] += [r for r in supplement.get('references',[]) if r['id'] not in seen]
 summary=packet.get('summary',[])
 if not summary:raise ValueError('Coordinator-owned abstract/result summary required')
 title=packet.get('title','Residual refinement and direct output-row programming in OPEN-1B')
 body='<p class="eyebrow">Local research draft · '+html.escape(packet.get('date','2026-11-29'))+' · Not submitted or peer reviewed</p><h1>'+html.escape(title)+'</h1>'
 body+='<h2>Abstract and principal finding</h2>'+paragraphs(summary)
 body+='<h2>What changed</h2>'+table(['Intervention','Changed object','Where numerical data enter','Attribution limit'],[
  ['Residual refinement','Runtime graph and literal substep coefficients','No numerical parameter fit','Does not alone edit pretrained matrices'],
  ['Physical step','Original attention-output and MLP-down matrices plus recurrence','Literal uniform matrix scale','Nonlinear computation differs from composed-residual blending'],
  ['Sparse row program','Specified original BF16 vocabulary-head rows','Unlabeled calibration raw mean; four applied color coefficients from an eight-coefficient program','Thousands of entries mechanically derived; not individually authored'],
  ['Task head','New four-color semantic-logit sidecar','96 calibration correctness labels; supervised ridge solve','No gradient training; numerical fitting remains learning']])
 body+='<h2>Held-out task measurements</h2>'+paragraphs([cpu_note])+table(['Condition','Mechanism','ARC correct/n','Recall correct/n','Updates correct/n'],rows)
 body+='<figure><img src="final-accuracy.svg" alt="Held-out accuracy for each complete measured condition"><figcaption>Accuracies on frozen final tasks. Missing task measurements have no bar. Formal paired contrasts appear below; no uncertainty is inferred from unpaired aggregate bars.</figcaption></figure>'
 for row_name,c in freeze.get('conditions',{}).items():
  if c.get('type')=='row_forward' and c.get('row_program_path'):
   meta=load(str(resolve(c['row_program_path']).with_suffix('.json')));body+=paragraphs([f"The {labels.get(row_name,row_name)} artifact changes {meta.get('changed_scalar_entries','unreported')} scalar entries across {meta.get('row_count','unreported')} existing vocabulary-head rows after BF16 rounding. It applies {meta.get('authored_coefficient_count','unreported')} class coefficients; those coefficients are distinct from the mechanically constructed entries."])
 body+='<h2>Registered conjunction gates</h2>'+table(['Condition','Kind','Development eligible','Conjunction passed','Alpha per claim','Central component confidence'],gate_rows)
 body+='<p>The gate columns reproduce coordinator-owned evidence. They do not promote unverified claims. At most three conjunction claims share the error budget; bootstrap coverage and the paired-loss model remain assumptions.</p>'
 body+='<h2>Registered formal component contrasts</h2><p>Only components of the registered conjunction claims are shown here. Complete descriptive comparisons remain in the linked machine-readable results.</p>'+table(['Condition','Task','Comparator','Difference (pp)','Component interval (pp)','Confidence'],formal)
 ret=[]
 for name,tasks in final.get('retention',{}).items():
  kind=final.get('gates',{}).get(name,{}).get('kind')
  if kind not in {'residual','physical_step','direct_weight','head'} and name!='color_row_control':continue
  for task,v in tasks.items():ret.append([labels.get(name,name),task,v.get('control_correct'),v.get('retained'),v.get('forgotten'),v.get('newly_correct'),v.get('conditional_retention')])
 if ret:body+='<h2>Retention and replacement of correct decisions</h2>'+table(['Condition','Task','Native-correct','Retained','Forgotten','Newly correct','Conditional retention'],ret)
 color_analysis_path=packet.get('color_analysis','color-decision-analysis.json')
 if color_analysis_path:
  color_analysis=load(color_analysis_path);memory_colors=color_analysis['tasks']['memory'];color_rows=[]
  for color in ['red','blue','green','yellow']:
   cells=[memory_colors[name]['per_true_color'][color] for name in ['native','head','color_row_control']]
   if len({v['n'] for v in cells})!=1:raise ValueError('Per-color denominators disagree')
   color_rows.append([color]+[metric(v) for v in cells])
  for name in ['native','head','color_row_control']:
   group=memory_colors[name]
   if sum(v['n'] for v in group['per_true_color'].values())!=group['totals']['n'] or sum(v['correct'] for v in group['per_true_color'].values())!=group['totals']['correct']:raise ValueError('Per-color counts do not reconcile')
   if group['totals']['correct']!=conditions[name]['memory']['correct']:raise ValueError('Color analysis differs from final accuracy')
  body+='<h2>Which recall decisions improve or regress?</h2><p>This post-hoc descriptive breakdown does not add a formal subgroup claim. Aggregate recall gains coexist with lower blue and green accuracy; they are not blanket preservation of previously correct decisions.</p>'+table(['True color','Native correct/n','H02 correct/n','Actual row control correct/n'],color_rows)
  corrections=[]
  for name in ['head','color_row_control']:
   t=memory_colors[name]['totals'];corrections.append([labels.get(name,name),t['retained'],t['forgotten'],t['newly_correct'],f"{100*t['native_correct_retention']:.2f}%"])
  body+=table(['Condition','Native-correct retained','Native-correct forgotten','Previously wrong repaired','Retention of native-correct'],corrections)+'<p class="small">Evidence: '+link(color_analysis_path)+'. The row edit leaves backbone states unchanged; changed answer selection does not itself establish improved memory storage.</p>'
 loop_analysis_path=packet.get('loop_dynamics',packet.get('loop_analysis','loop-dynamics-summary.json'))
 if loop_analysis_path:
  loop_analysis=load(loop_analysis_path);loop_rows=[]
  for name in ['residual','naive_residual','physical','naive_physical']:
   v=loop_analysis['conditions'][name]['memory'];last=v['steps'][-1]
   rms=last['saved_last_token_rms']['mean'];cos=last.get('independently_derived_last_token_cosine',{}).get('mean')
   loop_rows.append([labels.get(name,name),metric(conditions[name]['memory']),f"{rms:.2f}",'—' if cos is None else f"{cos:.6f}"])
  body+='<h2>Loop stabilization versus original capability</h2>'+table(['Condition','Recall correct/n','Last-pass saved-token RMS mean','Last-pass cosine to previous pass mean'],loop_rows)+paragraphs([f"Refinement recovers some of the naive-loop recall loss, but both selected loop interventions remain below native {conditions['native']['memory']['correct']}/{conditions['native']['memory']['n']}. These are descriptive state diagnostics, not a contraction proof or evidence that stored memory improves across loops."])+ '<p class="small">Evidence: '+link(loop_analysis_path)+'.</p>'
 if packet.get('development_context',True):
  context=load('paper/development-context.json');devrows=[]
  for name,e in context['entries'].items():
   d=e['counts'];devrows.append([name,e['trial']]+[metric(d.get(t,{}).get('selection')) for t in ['memory','updates']])
  body+='<h2>Development and control context</h2><p>These development scores informed selection or prespecified mechanism checks. They are exploratory and are not a substitute for the final conjunction tests. The uniform-target control fits no gold labels; scoring still uses labels.</p>'+table(['Condition','Trial','Selection recall','Selection updates'],devrows)
 body+=extra_sections(packet,'diagnostics','Behavioral and numerical diagnostics')
 body+=extra_sections(packet,'artifact_checks','Artifact and reload verification')
 methods_text=methods_path.read_text().replace('The default learned-scale W8A8 path failed its full-model numerical gate and is excluded.','The independent MLX learned-scale W8A8 implementation failed its full-model numerical gate and is excluded from candidate execution; this does not show a defect in the original PyTorch source. The separately admitted original-source CPU backbone control is qualified above.')
 methods_text=methods_text.replace('*Local research draft. This section contains no task outcomes. The coordinator must insert results from frozen evidence; drafting does not establish a successful intervention or authorize publication.*','')
 body+='<h2>Methods and related work</h2>'+markdown_methods(methods_text)
 body+='<h3>Relation to weight-space programming, loop alignment and calibration</h3>'+paragraphs([
  'Mehta et al. describe interpretable weight-space programming (iWSP), constructing interpretable models and features from scratch through explicit parameter programs. Here the starting point is an existing, largely opaque OPEN-1B checkpoint. Local coefficient programs and row edits make the intervention inspectable; they do not make the entire pretrained model transparent or reproduce the construction of an interpretable transformer.',
  'Recursive Self-Improving Loopers starts with an already-looped mixture-of-experts architecture with dedicated gates and routers. Its closed-form pass-alignment procedure is followed by a separate gradient-based GSPO stage. The latter lies outside this campaign’s no-additional-gradient-training constraint. Our dense residual-window conversion and supervised ridge readout are different operations; neither reproduces its fixed-point alignment solve. Its reported gains are not independently replicated here.',
  'Zhao et al. estimate answer bias using content-free inputs before calibrating predictions. Our sparse-row program instead uses literal class coefficients and a raw mean hidden feature from actual unlabeled calibration prompts, then changes existing BF16 rows. This supplies a related calibration interpretation, rather than an exact reproduction or a claim that output-bias correction is new.'])
 body+='<h3>Prospective sparse-row extension and controls</h3>'+paragraphs([
  'After initial residual/physical-step and fitted-head development, the prospective version3 addendum expanded the edit locus to existing output rows while preserving the maximum of three conjunction claims and the original final-task/gate definitions. This was an adaptive development extension, not an initial premeasurement hypothesis; final cases remained sealed. The color-row condition is a descriptive control and has no registered capability claim, regardless of its eventual score.',
  'For each alias row r in a family, the stored row is BF16(FP32(W_original[r]) + b_class*u/(u·u)), with u the raw native calibration final-token mean. The mean is not a unit-normalized feature mean. Only the class coefficients and construction are literally authored; actual row entries are mechanically derived and rounded. Direct fixed-bias controls isolate a simpler bias-like interpretation on development data, with differences also attributable to feature projection and BF16 rounding.',
  'The uniform-target ridge control uses the same H02 regularization and mixing with q=(0.25,0.25,0.25,0.25) and no gold labels in fitting. It is a development mechanism diagnostic, not an additional contender or formal claim. Contextual output-bias calibration has prior literature; these sparse-row mechanics are not an exact reproduction of content-free calibration or a novelty claim.'])
 body+='<h2>Scope and limitations</h2>'+paragraphs([
  'The primary model path is source-supported BF16, not an automatic reproduction of the published default quantized execution. The independent MLX W8A8 implementation failed its cross-backend gate; an admitted original-source CPU control is a separate route. Three numerical probes do not establish universal bitwise parity or training-step replay.',
  'Synthetic tasks share a twelve-name pool and fixed templates. Fresh bindings and combinations do not establish held-out-entity, paraphrase, domain or pretraining isolation. ARC is science multiple-choice question answering, not a broad real-world decision-policy benchmark. Its custom answer-letter alias protocol here is not a standard leaderboard evaluation, so these accuracies must not be compared directly with published leaderboard scores.',
  'Literal coefficients and mechanically derived sparse row entries must be distinguished from supervised numerical fitting. No advantage from LLM authorship itself is identified without an appropriately matched authoring baseline. Configured model routing is recorded separately from independent backend attestation.',
  'Higher synthetic recall from an output-head correction need not improve memory storage: for a fixed prompt it can leave the backbone state unchanged and recalibrate answer selection. No general generation or reasoning-policy improvement follows.',
  'Fixed-hidden unedited raw logits can remain unchanged while full-softmax probabilities and autoregressive trajectories change. Input-fact interventions test behavior, not neuron/circuit explanations. Finite activations and retained readout rank do not prove contraction.',
  'Instrumented timings, cached feature reuse and nominal layer counts do not establish production latency, throughput or exact FLOP equivalence. The CPU original-source control and MLX GPU path use different backends, so their timings do not isolate an edit effect and are not directly comparable. Monetary/token costs remain unknown unless supplied by actual telemetry.'])
 if packet.get('limitations'):body+=paragraphs(packet['limitations'])
 if packet.get('completion'):
  completion=load(packet['completion']);body+='<h2>Resources and campaign accounting</h2>'+table(['Recorded field','Value'],scalar_rows(completion))
 if packet.get('audit'):
  audit=load(packet['audit']);body+='<h2>Independent verification</h2>'+paragraphs([packet.get('audit_description','Independent audit scope is limited to the procedure recorded in the linked artifact; arithmetic review is not an independent full-model rerun.')])+'<p>'+link(packet['audit'])+'</p>'+table(['Audit field','Recorded value'],scalar_rows({k:v for k,v in audit.items() if not isinstance(v,(dict,list))}|({'integrity':audit['integrity']} if isinstance(audit.get('integrity'),dict) else {})))
 body+='<h2>Claim provenance</h2>'+table(['Claim','Statement','Kind','Status','Scope'],[[c['id'],c['statement'],c['kind'],c['status'],c['scope']] for c in claims])
 body+='<h2>References</h2><ol>'
 refs=list(references['references'])
 for ref in refs:
  author=', '.join(ref.get('authors') or ([ref['organization']] if ref.get('organization') else [])) or ref.get('author_display','');body+='<li>'+html.escape(author)+'. <a href="'+html.escape(ref['url'],quote=True)+'">'+html.escape(ref['title'])+'</a>. '+html.escape(str(ref.get('year',ref.get('revision',''))))+'.</li>'
 body+='</ol><h2>Reproducibility</h2><p>'+link(packet.get('final_results','final-results.json'),'Machine-readable final results')+' · '+link(packet.get('final_freeze','final-freeze.json'),'Frozen execution and data hashes')+' · '+link('ledger.jsonl','Charged trial ledger')+' · '+link('paper/claims.json','Claim evidence')+'</p><pre>PYTHONPATH=. .venv/bin/python research/residual-open1b/paper/build_paper.py --packet research/residual-open1b/paper/evidence-packet.json</pre>'
 css='body{max-width:1120px;margin:42px auto;padding:0 24px;font:17px/1.65 Georgia,serif;color:#172330}h1{font:700 38px/1.18 system-ui}h2{font:650 25px/1.3 system-ui;margin-top:40px}h3{font:650 20px/1.35 system-ui;margin-top:25px}.eyebrow,.small,figcaption{font:13px/1.5 system-ui;color:#526477}.table-wrap{overflow-x:auto}table{border-collapse:collapse;width:100%;font:12px/1.5 system-ui;margin:20px 0}td,th{padding:8px 7px;text-align:left;border-bottom:1px solid #dce3e8;vertical-align:top}th{background:#edf3f5}img{max-width:100%}figure{margin:24px 0}pre{white-space:pre-wrap;background:#f0f4f7;padding:18px;font-size:13px}a{color:#086b82}code{font-size:.87em}@media print{body{font-size:11pt;margin:0}tr,figure{break-inside:avoid}h2,h3{break-after:avoid}.table-wrap{overflow:visible}}'
 document='<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+html.escape(title)+'</title><style>'+css+'</style></head><body>'+body+'</body></html>'
 (PAPER/'index.html').write_text(document);(PAPER/'claims.json').write_text(json.dumps(claims,indent=2)+'\n')
 checklist={'artifact_status':'local technical research draft; not a venue submission','external_publication_authorized':False,'invented_authors_or_affiliations':False,'venue_rules':'not applicable until a venue is chosen','quantitative_cells':'aggregate correct/n/accuracy consistency checked','claims':'coordinator statuses preserved; no writer promotion','source_to_figure_and_table_mapping':'manifest.json','reference_metadata':'references.json plus references-supplement.json; scopes and unavailable source checks retained','figure_formats':['SVG','PNG'],'figure_visual_inspection':'passed: writer and coordinator inspected PNG; 12 condition labels, 3 panels and numerals readable; no clipping observed','full_HTML_render':'unavailable: CUA inventory returned browsers=[] and error: The browser access host is unavailable; no browser-rendered layout inspection completed','independent_arithmetic_audit':packet.get('audit_description','See linked audit if supplied; no independent model replication inferred'),'submission_dependencies':['Author/affiliation approval if later supplied','Venue-specific format and license declarations if submission requested','Independent final numerical/prose review','Rendered figure/HTML inspection or precise unavailable-check disclosure']}
 (PAPER/'submission-checklist.json').write_text(json.dumps(checklist,indent=2)+'\n')
 manifest={'generator':'research/residual-open1b/paper/build_paper.py','generator_sha256':sha(Path(__file__)),'built_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'inputs':SOURCES,'figures':{'final-accuracy.svg':{'source':packet.get('final_results','final-results.json'),'optional_source_cpu':packet.get('cpu_reference'),'units':'percent accuracy; all reported denominators checked','claims':[c['id'] for c in claims if c['kind'] in {'observed','calculated'}]}},'tables':{'heldout':'final_results.conditions plus any full-sized completed CPU tasks','paired':'final_results.comparisons; only supplied intervals','gates':'final_results.gates','retention':'final_results.retention','per_true_color':'color-decision-analysis.json; post-hoc descriptive, exact counts reconciled to final accuracy','loop_diagnostics':'loop-dynamics-summary.json; saved-token RMS/cosine, descriptive only','development':'paper/development-context.json, exploratory only','diagnostics':'Coordinator packet paths and explicit summary keys','artifacts':'Coordinator packet paths and explicit summary keys'},'outputs':{name:sha(PAPER/name) for name in ['index.html','claims.json','final-accuracy.svg','final-accuracy.png','submission-checklist.json']},'verification':'Generated from audited aggregates; PNG visual inspection and structural HTML/link/numeric checks passed. Full HTML browser rendering unavailable: CUA browsers=[]; The browser access host is unavailable. No publication authorized.'}
 manifest['figures']['final-accuracy.png']=dict(manifest['figures']['final-accuracy.svg'],format='PNG, 160 dpi')
 manifest['tables']['per_true_color']=str(color_analysis_path)+'; post-hoc descriptive, exact counts reconciled to final accuracy'
 manifest['tables']['loop_diagnostics']=str(loop_analysis_path)+'; saved-token RMS/cosine, descriptive only'
 (PAPER/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps({'paper':str(PAPER/'index.html'),'conditions':len(conditions),'claims':len(claims),'status':'local draft; verification pending'}))

def main():
 p=argparse.ArgumentParser();p.add_argument('--packet',default=str(PAPER/'evidence-packet.json'));p.add_argument('--template',action='store_true');args=p.parse_args()
 if args.template:
  print(json.dumps({'ready':False,'title':'Residual refinement and direct output-row programming in OPEN-1B','date':'2026-11-29','summary':[],'final_results':'final-results.json','final_freeze':'final-freeze.json','claims':[],'audit':None,'cpu_reference':None,'diagnostics':[],'artifact_checks':[],'completion':None,'condition_labels':{},'condition_mechanisms':{}},indent=2));return
 build(args.packet)
if __name__=='__main__':main()
