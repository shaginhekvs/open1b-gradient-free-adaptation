"""Restricted TeX-to-Markdown/HTML export for this canonical manuscript."""
import os,re,json,html,hashlib,base64
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/open1b-html-mpl')
import matplotlib
matplotlib.use('Agg')
from matplotlib.mathtext import math_to_image
import markdown
HERE=Path(__file__).resolve().parent;RUN=HERE.parent
refs=json.loads((RUN/'paper/references.json').read_text())['references']+json.loads((RUN/'paper/references-supplement.json').read_text())['references'];REFS={r['id']:r for r in refs}
LABELS={};MATH={};CITED=[]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def getmacro(text,name):
 m=re.search(r'\\'+name+r'\{',text);assert m,(name,text[:50]);start=m.end();depth=1;i=start
 while depth:
  if text[i]=='{':depth+=1
  elif text[i]=='}':depth-=1
  i+=1
 return text[start:i-1]
def macro(text,name,fn):
 pattern=re.compile(r'\\'+name+r'\{')
 while m:=pattern.search(text):
  start=m.end();depth=1;i=start
  while depth:
   if text[i]=='{':depth+=1
   elif text[i]=='}':depth-=1
   i+=1
  text=text[:m.start()]+fn(text[start:i-1])+text[i:]
 return text

def mathsvg(expr,display=False):
 key=hashlib.sha256(expr.encode()).hexdigest()[:16];folder=HERE/'math';folder.mkdir(exist_ok=True);p=folder/(key+'.svg')
 if not p.exists():math_to_image('$'+expr+'$',p,format='svg',dpi=160,color='#1e2935')
 MATH[str(p.relative_to(HERE))]=sha(p);data=base64.b64encode(p.read_bytes()).decode();cls='display-math' if display else 'inline-math'
 return '<img class="'+cls+'" src="data:image/svg+xml;base64,'+data+'" alt="'+html.escape(expr,quote=True)+'">'
def cite(keys):
 out=[]
 for k in keys.split(','):
  r=REFS[k]
  if k not in CITED:CITED.append(k)
  author=r.get('authors',[r.get('organization',r.get('author_display','Source'))])[0].split()[-1]
  label=author+(' et al.' if len(r.get('authors',[]))>1 else '')+', '+str(r.get('year',2026));out.append('['+label+'](#ref-'+k+')')
 return '; '.join(out)
def clean(s,math=True):
 s=macro(s,'texttt',lambda x:'`'+x.replace(r'\_','_')+'`');s=macro(s,'emph',lambda x:'*'+x+'*');s=macro(s,'textbf',lambda x:'**'+x+'**');s=macro(s,'cite',cite);s=macro(s,'ref',lambda x:'['+LABELS[x]+'](#'+x+')')
 s=s.replace(r'\%', '%').replace(r'\&','&').replace(r'\_','_').replace('~',' ').replace(r'\,',' ').replace('---','—').replace('--','–')
 if math:s=re.sub(r'\$([^$]+)\$',lambda m:mathsvg(m.group(1)),s)
 return s

def main():
 src=(HERE/'main.tex').read_text();title=getmacro(src,'title').replace(r'\\',' ')
 numbers=json.loads((HERE/'numbers.json').read_text())
 for k,v in numbers.items():src=re.sub(r'\\'+k+r'\b(?:\{\})?',f'{v:.2f}',src)
 src=re.sub(r'\\input\{(tables/[^}]+)\}',lambda m:(HERE/m.group(1)).read_text(),src)
 body=src.split(r'\begin{document}',1)[1].split(r'\end{document}',1)[0]
 # Establish semantic numbering before replacing blocks.
 counters={'figure':0,'table':0,'equation':0}
 for m in re.finditer(r'\\begin\{(figure\*?|table\*?|equation)\}.*?\\end\{\1\}',body,re.S):
  typ=m.group(1).rstrip('*');counters[typ]+=1;label=getmacro(m.group(),'label');LABELS[label]=str(counters[typ])
 def equation(m):
  block=m.group();label=getmacro(block,'label');expr=re.sub(r'\\label\{[^}]+\}','',block.split(r'\begin{equation}',1)[1].split(r'\end{equation}',1)[0]).strip()
  return '\n\n<div class="equation" id="'+label+'">'+mathsvg(expr,True)+'<span>('+LABELS[label]+')</span></div>\n\n'
 def figure(m):
  block=m.group();label=getmacro(block,'label');path=re.search(r'\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}',block).group(1);p=HERE/Path(path).with_suffix('.svg');svg=p.read_text();svg=svg[svg.index('<svg'):];prefix=p.stem+'-'
  svg=re.sub(r'id="([^"]+)"',lambda x:'id="'+prefix+x.group(1)+'"',svg);svg=re.sub(r'url\(#([^)]+)\)',lambda x:'url(#'+prefix+x.group(1)+')',svg);svg=re.sub(r'((?:xlink:href|href)=")#([^"]+)"',lambda x:x.group(1)+'#'+prefix+x.group(2)+'"',svg)
  cap=markdown.markdown(clean(getmacro(block,'caption')))
  return '\n\n<figure id="'+label+'">'+svg+'<figcaption><strong>Figure '+LABELS[label]+'.</strong> '+cap+'</figcaption></figure>\n\n'
 def table(m):
  block=m.group();label=getmacro(block,'label');tb=block.split(r'\begin{tabular}',1)[1];assert tb.startswith('{');end=tb.index('}');content=tb[end+1:].split(r'\end{tabular}',1)[0];content=re.sub(r'\\(?:toprule|midrule|bottomrule)','',content)
  rows=[[clean(c.strip()) for c in row.strip().split('&')] for row in content.split(r'\\') if row.strip()];assert all(len(row)==len(rows[0]) for row in rows)
  text='<div class="table-scroll" id="'+label+'"><table><thead><tr>'+''.join('<th>'+markdown.markdown(c).removeprefix('<p>').removesuffix('</p>')+'</th>' for c in rows[0])+'</tr></thead><tbody>'
  for row in rows[1:]:text+='<tr>'+''.join('<td>'+markdown.markdown(c).removeprefix('<p>').removesuffix('</p>')+'</td>' for c in row)+'</tr>'
  cap=markdown.markdown(clean(getmacro(block,'caption')));return '\n\n'+text+'</tbody></table><div class="caption"><strong>Table '+LABELS[label]+'.</strong> '+cap+'</div></div>\n\n'
 body=re.sub(r'\\begin\{equation\}.*?\\end\{equation\}',equation,body,flags=re.S)
 body=re.sub(r'\\begin\{figure\*?\}.*?\\end\{figure\*?\}',figure,body,flags=re.S)
 body=re.sub(r'\\begin\{table\*?\}.*?\\end\{table\*?\}',table,body,flags=re.S)
 # Replaced blocks are protected from a second clean pass (inline math is already embedded).
 protected=[]
 def hold(m):protected.append(m.group());return '\n\nBLOCK'+str(len(protected)-1)+'END\n\n'
 body=re.sub(r'<(?:figure|div)\b.*?</(?:figure|div)>\n\n',hold,body,flags=re.S)
 body=body.replace(r'\begin{abstract}','\n## Abstract\n').replace(r'\end{abstract}','\n')
 for command,level in [('section',2),('subsection',3)]:body=macro(body,command,lambda x,level=level:'\n\n'+'#'*level+' '+x+'\n\n')
 for token in [r'\raggedbottom',r'\maketitle',r'\appendix',r'\clearpage',r'\onecolumn',r'\twocolumn']:body=body.replace(token,'')
 body=re.sub(r'\\bibliographystyle\{[^}]+\}|\\bibliography\{[^}]+\}','',body);body=clean(body)
 for i,v in enumerate(protected):body=body.replace('BLOCK'+str(i)+'END',v)
 bibliography=[]
 for k in CITED:
  r=REFS[k];authors=', '.join(r.get('authors',[])) or r.get('organization',r.get('author_display','Source'));detail=r.get('version',r.get('venue',r.get('journal','Research artifact')))
  bibliography.append('<div class="reference" id="ref-'+k+'">'+html.escape(authors)+'. <a href="'+html.escape(r['url'],quote=True)+'">'+html.escape(r['title'])+'</a>. '+html.escape(str(r.get('year',2026)))+'. '+html.escape(detail)+'.</div>')
 md='# '+title+'\n\n**Research draft — November 30, 2026.** Experiments: November 29. No authorship or affiliation is inferred.\n\n[Compiled PDF](main.pdf) · [LaTeX source](main.tex) · [Evidence ledger](claims.json) · [Earlier audit report](../paper/index.html)\n\n'+body+'\n\n## References\n\n'+'\n\n'.join(bibliography)
 (HERE/'manuscript.md').write_text(md)
 article=markdown.markdown(md,extensions=['tables','toc','fenced_code'])
 css="""
body{margin:0;background:#f3f5f7;color:#202936;font:17px/1.7 Georgia,"Times New Roman",serif}main{max-width:1000px;margin:32px auto;padding:42px 54px;background:#fff;border:1px solid #dae1e8;border-radius:8px}h1{font-size:2rem;line-height:1.2}h2{font-size:1.45rem;margin-top:2.2em;border-top:1px solid #dae1e8;padding-top:1em}h3{font-size:1.13rem;margin-top:1.7em}a{color:#165a79}code{font-size:.84em;overflow-wrap:anywhere}figure{margin:30px 0}figure>svg{width:100%;height:auto}figcaption,.caption{font-size:.89rem;color:#4c5e70;line-height:1.5;margin-top:9px}figcaption p,.caption p{display:inline}.table-scroll{overflow-x:auto;margin:25px 0}table{border-collapse:collapse;width:100%;font:14px/1.5 system-ui,sans-serif}td,th{padding:9px 10px;border-bottom:1px solid #d8e0e8;text-align:left;white-space:nowrap}th{background:#edf2f7}td:not(:first-child){font-variant-numeric:tabular-nums}img.inline-math{height:1.2em;max-width:100%;vertical-align:-.22em}.equation{display:flex;align-items:center;justify-content:space-between;gap:18px;margin:25px 0;padding:12px;background:#f6f8fa}.display-math{max-width:92%;height:auto}.reference{margin:15px 0;font-size:.93rem}p{margin:1em 0}@media(max-width:720px){main{margin:0;padding:24px 18px;border:0}h1{font-size:1.65rem}body{font-size:16px}}@media print{body{background:white;font-size:11pt}main{max-width:none;border:0;margin:0;padding:0}h2,h3{break-after:avoid}figure,table{break-inside:avoid}}
"""
 doc='<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+html.escape(title)+'</title><style>'+css+'</style></head><body><main>'+article+'</main></body></html>'
 (HERE/'index.html').write_text(doc)
 outputs=['index.html','manuscript.md'];(HERE/'export-provenance.json').write_text(json.dumps({'canonical':'main.tex','source_sha256':sha(HERE/'main.tex'),'exporter_sha256':sha(__file__),'semantic_labels':LABELS,'cited_keys':CITED,'math_svg_hashes':MATH,'output_sha256':{n:sha(HERE/n) for n in outputs},'scope':'Restricted deterministic exporter for this manuscript; no empirical results modified'},indent=2)+'\n')
 print(json.dumps({'exported':outputs,'figures':counters['figure'],'tables':counters['table'],'equations':counters['equation'],'inline_math_assets':len(MATH)}))
if __name__=='__main__':main()
