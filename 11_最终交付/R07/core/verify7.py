"""Read only the archived aggregates locally, check transport integrity and local source digests."""
from pathlib import Path
import json,hashlib,zipfile,sys
D=Path(__file__).resolve().parent
T=D.parent/'实测'
def filehash(f):
 with f.open('rb') as x:return hashlib.file_digest(x,'sha256').hexdigest()
def main():
 z=T/'runs7.zip'
 assert len(sys.argv)==2 and filehash(z)==sys.argv[1].lower()
 with zipfile.ZipFile(z) as t:
  assert t.testzip() is None and len(set(t.namelist()))==len(t.namelist())
  for n in t.namelist():
   f=(T/n).resolve()
   assert f.parent in {T,T/'logs'} and not f.is_symlink() and f.name not in ['verify7.py','runs7.zip']
   x=t.read(n)
   if f.exists():
    assert f.read_bytes()==x,f
   else:
    f.parent.mkdir(exist_ok=True)
    with f.open('xb') as w:w.write(x)
  print('entries',len(t.namelist()))
 for table,base in [('results.sha256',T),('core7.sha256',D)]:
  lines=(T/table).read_text(encoding='utf8').splitlines()
  changed=[]
  for s in lines:
   h,n=s.split('  ',1);p=base/n
   if not p.is_file() or filehash(p)!=h:changed.append(n)
  print(table,len(lines),'unmatched',changed)
  if changed:raise ValueError(changed)
 p=json.loads((T/'audit7.json').read_bytes())
 assert filehash(T/'selection.lock')==p['lock']=='1b73a602161a2d90f43f6501f2c475a6b206d38fa16d7a9672f768dfc3964efd'
 for f in T.glob('*.brief.json'):
  part=f.name.split('.')[0]
  for k,v in json.loads(f.read_bytes()).items():
   file=part+'.'+k+'.jsonl'
   assert any(i.endswith('/'+file) and z['sha']==v.get('sha',v.get('file')) for i,z in p['predictions'].items()),file
 print('audited',len(p['predictions']),sum(v['n'] for v in p['predictions'].values()),len(p['checkpoints']))
if __name__=='__main__':main()
