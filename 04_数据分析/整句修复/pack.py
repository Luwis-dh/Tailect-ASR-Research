import json,hashlib,os,sys,collections,re,pathlib
P=pathlib.Path
d=P(sys.argv[1])
a,b=json.load(open(os.path.expandvars(r'%TEMP%/taicheck-16530660-8c4a-4e1f-af2d-ef9349b5ec29/inventory.json')))
h=lambda x:hashlib.sha256(x.encode()).hexdigest()[:32]
rows=[json.loads(l) for l in (d/'manifest.jsonl').open(encoding='utf-8-sig')]
missing=[x for x in rows if h(x['audio']) not in a]
def locate(p):
 f=d/p
 return f if f.is_file() else P('E:/方言')/p[6:]

import tarfile,wave
assert len(missing)==1082 and len(rows)==142035
checks={}
with tarfile.open('delta.tar.gz','w:gz',compresslevel=2) as t:
 for i,x in enumerate(missing):
  p=x['audio'];f=locate(p)
  assert p.startswith('audio/') and '..' not in P(p).parts
  data=f.read_bytes()
  checks[p]=hashlib.sha256(data).hexdigest()
  t.add(f,arcname=p)
  if i%200==0:print(i,flush=True)
 for name in ['manifest.jsonl','package_summary.json','train.jsonl','validation.jsonl','test.jsonl']:
  t.add(d/name,arcname=name)
 P('checks.json').write_text(json.dumps(checks),encoding='utf8')
 t.add('checks.json')
print(P('delta.tar.gz').stat().st_size,hashlib.file_digest(open('delta.tar.gz','rb'),'sha256').hexdigest())

