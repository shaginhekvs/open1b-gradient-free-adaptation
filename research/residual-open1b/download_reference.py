import hashlib,json,time,urllib.request
from pathlib import Path
out=Path('research/residual-open1b/upstream-source');rev='f478f330f171dc5fa30bb772e48c1b9e7507ddc2';base=f'https://huggingface.co/Gensyn/open-1b-sft/resolve/{rev}/'
for name in ['tokenizer.json','chat_template.jinja','tokenization_open1b.py','generation_config.json']:
 with urllib.request.urlopen(base+name,timeout=120) as r:(out/name).write_bytes(r.read())
path=out/'model.safetensors';part=out/'model.safetensors.partial';expected='a0fb727eda6b319f4cae8cfa6749d25764143e2a717cce74a4b3e7bd79fda5fa';h=hashlib.sha256();begin=time.monotonic();n=0;reported=0
if path.exists():
 with path.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b);n+=len(b)
else:
 with urllib.request.urlopen(base+'model.safetensors',timeout=300) as r,part.open('wb') as f:
  while True:
   b=r.read(8<<20)
   if not b:break
   f.write(b);h.update(b);n+=len(b)
   if n-reported>=256<<20:print(json.dumps({'downloaded_mib':n/(1<<20),'seconds':time.monotonic()-begin}),flush=True);reported=n
assert n==6432081672,(n,'size');assert h.hexdigest()==expected,('hashmismatch',h.hexdigest())
if part.exists() and not path.exists():part.replace(path)
(out/'checkpoint-verification.json').write_text(json.dumps({'revision':rev,'sha256':h.hexdigest(),'bytes':n,'seconds':time.monotonic()-begin,'verified_against':'HFpinnedLFSmetadata'},indent=2)+'\n');print('Pinned checkpoint verified',flush=True)
