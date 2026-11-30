"""Generate manuscript-only tables/plots from completed immutable reports. No inference."""
import os,json,hashlib,math
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/open1b-manuscript-mpl')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
HERE=Path(__file__).resolve().parent
RUN=HERE.parent
SOURCES={}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(rel):
 p=RUN/rel;SOURCES[rel]=sha(p);return json.loads(p.read_text())
def esc(s):
 return str(s).replace('&',r'\&').replace('%',r'\%').replace('_',r'\_')
def table(name,headers,rows,caption,label,wide=False):
 env='table*' if wide else 'table';fmt='l'+'r'*(len(headers)-1)
 placement='[!ht]' if name=='color-counts.tex' else '[t]'
 text='\\begin{'+env+'}'+placement+'\n\\centering\n\\small\n\\setlength{\\tabcolsep}{4pt}\n\\begin{tabular}{'+fmt+'}\n\\toprule\n'
 text+=' & '.join(esc(x) for x in headers)+r' \\'+'\n\\midrule\n'
 for row in rows:text+=' & '.join(esc(x) for x in row)+r' \\'+'\n'
 text+='\\bottomrule\n\\end{tabular}\n\\caption{'+caption+'}\n\\label{'+label+'}\n\\end{'+env+'}\n'
 (HERE/'tables'/name).write_text(text)
 return {'source_reports':list(SOURCES),'rows':len(rows),'caption':caption}
def save(fig,name):
 for ext in ('svg','pdf','png'):fig.savefig(HERE/'figures'/f'{name}.{ext}',dpi=180,bbox_inches='tight',metadata={'Creator':'OPEN-1B manuscript asset generator'} if ext!='png' else None)
 plt.close(fig)
def main():
 baseline=load('manuscript/evidence-manifest.json')
 for rel,h in baseline['inputs'].items():assert sha(RUN/rel)==h,'Completed study evidence changed: '+rel
 f=load('final-results.json');freeze=load('final-freeze.json');contract=load('contract-v2.json');colors=load('color-decision-analysis.json');inter=load('intervention-results.json');loop=load('loop-dynamics-summary.json');program=load('trials/R041/row-program.json')
 tables={};counts=contract['final_n']
 rows=[[{'arc':'ARC','memory':'Recall','updates':'Corrections'}[t],contract['calibration_n'][t],contract['selection_n'][t],counts[t]] for t in ('arc','memory','updates')]
 tables['splits.tex']=table('splits.tex',['Task','Cal.','Select.','Final'],rows,'Disjoint splits used for construction, selection and final reporting. Synthetic uncertainty uses complete two-case pairs. ARC splits follow official train, validation and test sources after prior-exposure exclusions.','tab:splits')
 labels={'native':'Unchanged BF16','ensemble':'Two-prompt ensemble','residual':'Residual substeps','physical':'Scaled internal loop','naive_residual':'Naive two-layer repeat','naive_physical':'Naive four-layer repeat','physical_onepass':'Scaled window, one pass','head':'Fitted readout','head_random':'Random readout','head_shuffle':'Shuffled-label readout','color_row_control':'Literal output rows','released_default_cpu':'Original-source LSQ body (CPU)'}
 rows=[]
 for name,v in f['conditions'].items():
  row=[labels[name]]
  for t in ('arc','memory','updates'):
   if t not in v:row.append('--');continue
   q=v[t];assert q['correct']/q['n']==q['accuracy'];row.append(f"{q['correct']} ({100*q['accuracy']:.2f})")
  rows.append(row)
 tables['outcomes.tex']=table('outcomes.tex',['Method','ARC / 913','Recall / 640','Corrections / 256'],rows,'Final correct counts (accuracy in percent). The fitted and control sidecars support only four-color decisions, so ARC is not measured for them. Literal output rows are a diagnostic control, not an additional registered success. The CPU reference changes arithmetic/backend as well as quantization mode; it is contextual, not an isolated edit comparison.','tab:outcomes',True)
 rows=[]
 for name in ('residual','physical','head'):
  tasks=[('arc','native'),('arc','ensemble'),('memory','native')] if name!='head' else [('memory','native'),('memory','head_random'),('memory','head_shuffle'),('updates','native')]
  for task,other in tasks:
   c=f['comparisons'][name][task][other]['formal'];lo,hi=np.array(c['ci'])*100
   rows.append([labels[name],task,labels[other],f"{100*c['difference']:+.2f}",f'[{lo:+.2f}, {hi:+.2f}]'])
 # Formal table column types are descriptive text until numeric contrast columns.
 text='\\begin{table}[!ht]\n\\centering\\small\n\\setlength{\\tabcolsep}{4pt}\n\\begin{tabular}{lllrr}\n\\toprule\nMethod & Task & Comparator & Difference (pp) & Component interval (pp) \\\\\n\\midrule\n'
 for row in rows:text+=' & '.join(esc(x) for x in row)+r' \\'+'\n'
 text+='\\bottomrule\n\\end{tabular}\n\\caption{All registered bootstrap components, using central 96.6667\\% paired intervals. ARC superiority requires a positive lower endpoint against both unchanged and ensemble controls; recall or correction noninferiority uses a $-5$ point margin plus the separate pair-loss guard. These are component intervals, not independent additional capability claims.}\n\\label{tab:formal}\n\\end{table}\n'
 (HERE/'tables/formal.tex').write_text(text);tables['formal.tex']={'source_reports':['final-results.json'],'rows':len(rows)}
 rows=[]
 for name in ('native','head','color_row_control'):
  a=inter['results'][name];rows.append([labels[name],int(16*a['memory']['relevant_correct_switch']),int(16*a['memory']['irrelevant_prediction_invariance']),int(16*a['updates']['irrelevant_prediction_invariance'])])
 tables['behavior.tex']=table('behavior.tex',['Method','Recall switch','Recall invariant','Stale update invariant'],rows,'Fixed behavioral diagnostics: each cell has denominator 16. Switch requires both the original and relevant-fact variant to be correct; invariance alone can include consistent mistakes. Current-fact changes and other/stale-fact changes are different interventions. These correlated, small-sample rates are descriptive.','tab:behavior',True)
 rows=[]
 for c in colors['color_order']:
  vals=colors['tasks']['memory'];n=vals['native']['per_true_color'][c]['n'];rows.append([c.capitalize(),n]+[vals[k]['per_true_color'][c]['correct'] for k in ('native','head','color_row_control')])
 tables['color-counts.tex']=table('color-counts.tex',['Color','n','Native','Fitted','Literal'],rows,'Recall correct counts by true color. All four subgroups are shown, including blue and green regressions. This is descriptive subgroup accounting, not four new superiority tests.','tab:colors')
 nums={
 'NativeRecall':100*f['conditions']['native']['memory']['accuracy'],'HeadRecall':100*f['conditions']['head']['memory']['accuracy'],'RowRecall':100*f['conditions']['color_row_control']['memory']['accuracy'],
 'HeadGain':100*f['comparisons']['head']['memory']['native']['formal']['difference'],'HeadLo':100*f['comparisons']['head']['memory']['native']['formal']['ci'][0],'HeadHi':100*f['comparisons']['head']['memory']['native']['formal']['ci'][1],
 'RowGain':100*f['comparisons']['color_row_control']['memory']['native']['descriptive95']['difference'],'RowLo':100*f['comparisons']['color_row_control']['memory']['native']['descriptive95']['ci'][0],'RowHi':100*f['comparisons']['color_row_control']['memory']['native']['descriptive95']['ci'][1],
 'OddsMultiplier':math.exp(.37-(-.31))}
 (HERE/'numbers.json').write_text(json.dumps(nums,indent=2)+'\n');(HERE/'numbers.tex').write_text(''.join('\\newcommand{\\'+k+'}{'+f'{v:.2f}'+'}\n' for k,v in nums.items()))
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
 # Two encoder paths distinguish changed latent computation from changed readout.
 fig,ax=plt.subplots(figsize=(7.05,2.8));ax.set_xlim(-.1,7.4);ax.set_ylim(-.08,3.3);ax.axis('off')
 def box(x,y,w,h,text,color):
  ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.04',facecolor=color,edgecolor='#445366',lw=.8));ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=8)
 def arrow(a,b):ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=8,lw=.9,color='#445366',connectionstyle='arc3'))
 box(0,1.4,.9,.6,'Prompt\ntokens','#edf1f5');box(1.35,1.9,1.55,.65,'Original body\n24 fixed layers','#edf1f5');box(1.35,.1,1.9,.65,'Repeated window\nbetween prefix/suffix','#eee7f4')
 ax.text(3.18,2.2,r'$h_0$',ha='center',fontsize=11);ax.text(3.40,.42,r'$h_L$',ha='center',fontsize=11)
 box(3.8,2.55,2.0,.52,'Original vocabulary rows','#edf1f5');box(3.8,1.66,2.0,.52,'Edited existing color rows','#f8ebd9');box(3.8,.78,2.0,.52,'Original aliases + fitted\nfeature correction','#dff0ef');box(3.8,.02,2.0,.5,'Original vocabulary rows','#edf1f5')
 for y,label in [(2.81,'Native decision'),(1.92,'Literal-row decision'),(1.04,'Fitted-head decision'),(.27,'Loop decision')]:
  ax.text(6.15,y,label,va='center',fontsize=8);arrow((5.86,y),(6.04,y))
 arrow((.96,1.8),(1.27,2.19));arrow((.96,1.48),(1.27,.43));arrow((2.97,2.22),(3.1,2.22));arrow((3.3,2.22),(3.72,2.80));arrow((3.3,2.17),(3.72,1.92));arrow((3.3,2.09),(3.72,1.07));arrow((3.51,.42),(3.72,.27))
 ax.text(0,3.17,'Implemented paths (schematic; not measured timing)',fontsize=8.5,weight='bold');save(fig,'mechanism')
 names=['residual','physical','head','head_random','head_shuffle','color_row_control'];fig,ax=plt.subplots(figsize=(3.4,2.65))
 for i,n in enumerate(names):
  q=f['comparisons'][n]['memory']['native']['descriptive95'];d=100*q['difference'];lo,hi=np.array(q['ci'])*100;color='#007c83' if n=='head' else '#ad6327' if n=='color_row_control' else '#52677b'
  ax.errorbar(d,i,xerr=[[d-lo],[hi-d]],fmt='o',color=color,capsize=3,lw=1.2,markersize=4)
 ax.axvline(0,color='#666',ls='--',lw=.8);ax.set_yticks(range(len(names)),[labels[n] for n in names]);ax.invert_yaxis();ax.set_xlabel('Recall difference from native (percentage points)');ax.set_xlim(-7,18);fig.tight_layout();save(fig,'recall-effects')
 fig,ax=plt.subplots(figsize=(3.4,2.65));x=np.arange(4);palette=['#52677b','#007c83','#ad6327']
 for j,n in enumerate(('native','head','color_row_control')):
  vals=colors['tasks']['memory'][n]['per_true_color'];ax.bar(x+(j-1)*.24,[100*vals[c]['accuracy'] for c in colors['color_order']],width=.23,color=palette[j],label={'native':'Native','head':'Fitted','color_row_control':'Literal'}[n])
 ax.set_xticks(x,[f'{c.capitalize()}\nn={colors["tasks"]["memory"]["native"]["per_true_color"][c]["n"]}' for c in colors['color_order']]);ax.set_ylabel('Recall accuracy (%)');ax.set_ylim(0,108);ax.legend(ncol=3,loc='upper center',fontsize=7,frameon=False);fig.tight_layout();save(fig,'class-shifts')
 # Standard BibTeX metadata from previously verified primary-source records.
 refs=load('paper/references.json')['references']+load('paper/references-supplement.json')['references'];unique={r['id']:r for r in refs};entries=[]
 for key,r in unique.items():
  authors=' and '.join(r.get('authors',[])) or '{'+r.get('organization',r.get('author_display','Source contributors'))+'}'
  fields={'title':'{'+r['title']+'}','author':authors,'year':str(r.get('year',2026)),'url':r['url']}
  if r.get('journal'):fields.update(journal=r['journal'],volume=str(r.get('volume','')),number=str(r.get('issue','')),pages=r.get('pages','').replace('\u2013','--'),doi=r.get('doi',''))
  else:fields['note']=r.get('version',r.get('venue','Research artifact; accessed 2026-11-29'))
  # Corporate source URLs carry the version pin; do not invent a publication venue.
  entry_type='article' if r.get('journal') else 'misc'
  if entry_type=='misc':fields['howpublished']=r'\url{'+r['url']+'}'
  else:fields['note']=r'\url{'+r['url']+'}'
  if 'arxiv.org/abs/' in r['url']:fields['note']='arXiv:'+r['url'].split('/abs/',1)[1]+' (preprint)'
  fields={k:str(v).replace('accessed2026','accessed 2026') for k,v in fields.items()}
  entries.append('@'+entry_type+'{'+key+',\n'+',\n'.join('  '+k+' = {'+str(v).replace('&',r'\&')+'}' for k,v in fields.items())+'\n}\n')
 (HERE/'references.bib').write_text('\n'.join(entries))
 outputs=[p for p in HERE.rglob('*') if p.is_file() and (p.parent.name in ('tables','figures') or p.name in ('numbers.json','numbers.tex','references.bib'))]
 (HERE/'assets-provenance.json').write_text(json.dumps({'generator_sha256':sha(__file__),'software':{'numpy':np.__version__,'matplotlib':matplotlib.__version__},'source_hashes':SOURCES,'tables':tables,'figures':{'mechanism':'Implemented architecture schematic; no timing/performance evidence','recall-effects':'final-results paired descriptive95% intervals; registered96.6667% tests reported separately','class-shifts':'color-decision-analysis finalmicroclassrates; descriptive, no newtests'},'output_hashes':{str(p.relative_to(HERE)):sha(p) for p in outputs}},indent=2)+'\n')
 print(json.dumps({'tables':len(tables),'figures':3,'bib_entries':len(unique),'no_inference':True}))
if __name__=='__main__':main()
