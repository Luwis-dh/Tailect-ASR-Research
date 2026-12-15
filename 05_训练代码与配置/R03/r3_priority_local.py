"""Local-only listening. Requires preselected approved non-call validation waveform hashes.
Emits a single base64 wave to its caller, never to a file or to a network service."""
from pathlib import Path as P
if not __debug__: raise RuntimeError('checks required')
import sys,hashlib,json,io,base64,re
import soundfile as sf
ROOT=P(__file__).resolve().parents[1].parent
sys.path.insert(0,str(ROOT/'08_可视化看板'/'R03'))
import prepare
def read(f):return json.loads(f.read_bytes())
def sha(n):return hashlib.sha256(n.encode()).hexdigest()
def main(scope,mode,alias=None,left=None,right=None):
 assert __debug__ and scope in ('priority1','priority2','priority3')
 root=ROOT/'06_实验记录'/'R03'/('blind_'+scope)
 draw=read(root/'draw.json')
 assert draw['scope']==scope
 cards=draw['cards'];dest=root/'private_paths.json'
 assert len(cards)<=34 and len({r['alias']for r in cards})==len(cards)
 if mode=='match':
  index={}
  for r in cards:index.setdefault(r['filename_sha'],[]).append(r)
  paths={}
  hits={k:set() for k in index}
  for line in (prepare.LIB/'validation.jsonl').open(encoding='utf8'):
   if '110_audio' in line:continue
   # Parse only the path field. Never read text fields as labels here.
   m=re.search(r'"audio"\s*:\s*("(?:[^"\\]|\\.)*")',line)
   if m is None:continue
   path=P(json.loads(m.group(1)))
   if not prepare.SOURCES.intersection(path.parts):continue
   q=index.get(sha(path.name))
   if not q:continue
   try:f=prepare.sourcefile(str(path))
   except (FileNotFoundError,ValueError):continue
   hits[sha(path.name)].add(f)
  print('ambiguous basenames checked by PCM',sum(len(v)>1 for v in hits.values()))
  for k,files in hits.items():
   for f in sorted(files):
    z,s=sf.read(f,dtype='float32',always_2d=True);fingerprint=prepare.digest(z,s)
    for q in index[k]:
     if fingerprint==q['pcm']:
      assert abs(len(z)/s-q['seconds'])<1e-3
      paths.setdefault(q['alias'],str(f.relative_to(prepare.LIB.resolve())))
  if dest.exists():assert read(dest)==paths
  else:dest.write_text(json.dumps(paths,ensure_ascii=False),encoding='utf8')
  print('matched',len(paths),'of',len(cards))
  print({r['alias']:r['seconds']for r in cards if r['alias'] in paths})
  return
 assert mode=='listen'
 item=next(x for x in cards if x['alias']==alias)
 f=prepare.sourcefile(read(dest)[alias])
 q,s=sf.read(f,dtype='float32',always_2d=True)
 assert prepare.digest(q,s)==item['pcm']
 if left is not None:
  i=int(float(left)*s);j=min(len(q),int(float(right)*s))
  assert 0<=i<j<=len(q)
  q=q[i:j]
 buf=io.BytesIO();sf.write(buf,q,s,subtype='PCM_16',format='WAV')
 print(base64.b64encode(buf.getvalue()).decode())
if __name__=='__main__':main(*sys.argv[1:])
