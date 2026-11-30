from pathlib import Path
from html.parser import HTMLParser
from urllib.parse import unquote,urlparse
import hashlib,json,re,shutil
import pymupdf as fitz
P=Path(__file__).resolve().parent;R=P.parent
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
class Check(HTMLParser):
 def __init__(self):super().__init__();self.ids=[];self.hrefs=[];self.imgs=[];self.tables=0;self.figures=0;self.script=0;self.stack=[]
 def handle_starttag(self,t,a):
  a=dict(a)
  if 'id'in a:self.ids.append(a['id'])
  if t=='a':self.hrefs.append(a.get('href',''))
  if t=='img':self.imgs.append(a.get('src',''))
  self.tables+=t=='table';self.figures+=t=='figure';self.script+=t=='script'
h=Check();ht=(P/'index.html').read_text();h.feed(ht);assert len(h.ids)==len(set(h.ids));assert h.tables==5 and h.figures==3
for a in h.hrefs:
 if a.startswith('#'):assert unquote(a[1:]) in h.ids,a
 elif not urlparse(a).scheme:assert (P/unquote(a.split('#')[0])).exists(),a
assert all(a.startswith('data:') or (P/a).exists() for a in h.imgs)
assert h.script==0
assert not re.search(r'\\(?:begin|end|cite|ref|input)\{',ht),'Unconverted TeX command'
for rel,s in json.loads((P/'evidence-manifest.json').read_text())['inputs'].items():assert sha(R/rel)==s,rel
F=json.loads((R/'final-freeze.json').read_text());project=R.parents[1]
for rel,s in F['hashes'].items():assert sha(project/rel)==s,rel
assert sha(P/'claims.json')==sha(R/'paper/claims.json')
log=(P/'main.log').read_text();critical=[line for line in log.splitlines() if any(x in line.lower() for x in ['overfull','undefined','missing character','emergency stop','fatal error'])];assert not critical,critical
bbl=(P/'main.bbl').read_text();assert len(re.findall(r'\\bibitem\{',bbl))==9
tex=(P/'main.tex').read_text();assert r'\author{}' in tex
pdf=fitz.open(P/'main.pdf');assert len(pdf)==9;assert pdf.metadata['author']==''
render=P/'rendered';render.mkdir(exist_ok=True);unchanged=[];changed=[];outside=[]
for i,page in enumerate(pdf):
 f=render/f'page-{i+1:02d}.png';old=sha(f) if f.exists() else None;page.get_pixmap(matrix=fitz.Matrix(1.4,1.4)).save(str(f));(unchanged if old==sha(f) else changed).append(i+1)
 assert '??' not in page.get_text() and '\ufffd' not in page.get_text()
 for w in page.get_text('words'):
  if w[0]<20 or w[1]<20 or w[2]>page.rect.width-20 or w[3]>page.rect.height-10:outside.append({'page':i+1,'word':w[4],'bbox':list(w[:4])})
assert not outside,outside[:5]
output=project/'output/pdf/open1b-gradient-free-adaptation-2026-11-30.pdf';output.parent.mkdir(parents=True,exist_ok=True)
if output.exists() and sha(output)!=sha(P/'main.pdf'):
 previous=json.loads((P/'checks.json').read_text()) if (P/'checks.json').exists() else {}
 assert sha(output)==previous.get('output_sha256'),'Output changed outside the build; preserve it before replacing'
shutil.copy2(P/'main.pdf',output)
report={'status':'passed','pages':len(pdf),'all_pages_rendered':True,'renderer':'PyMuPDF '+fitz.VersionBind,'unchanged_from_visually_inspected_pages':unchanged,'updated_pages_requiring_visual_recheck':changed,'critical_TeX_warnings':critical,'all_glyphs_and_text_within_page_bounds':True,'resolved_bib_entries':9,'HTML_tables':h.tables,'HTML_embedded_vector_figures':h.figures,'HTML_embedded_math_images':len(h.imgs),'HTML_links_resolve':True,'HTML_unique_ids':len(h.ids),'HTML_external_scripts':h.script,'completed_study_report_hashes_unchanged':True,'frozen_experiment_inputs_unchanged':len(F['hashes']),'claim_ledger_preserved_exactly':True,'PDF_author_not_invented':True,'output_pdf':str(output),'output_sha256':sha(output),'no_new_model_benchmark_calls':True}
(P/'checks.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
