"""核实六条既有录音。只往本机写入核准清单里的缺件，不动用户词库。"""
import os,sys,zipfile,json,hashlib,shutil,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'core'))
from localdemo8 import verify,digest,IDS
d=Path(os.environ['LOCALAPPDATA'])/'Tailect'/'R08'/'实测原声'
d.mkdir(parents=True,exist_ok=True)
if d.resolve()!=d.absolute():raise ValueError('示例目录需要是真实目录')
archive=d/'listen-old8.private.zip'
verify(archive)
with zipfile.ZipFile(archive) as z:
 for name,(_,h) in IDS.items():
  dst=d/name
  if dst.exists():
   assert dst.resolve()==dst and digest(dst.read_bytes())==h
  else:
   with open(dst,'xb') as stream:stream.write(z.read(name))
  assert digest(dst.read_bytes())==h
f=d/'samples.json'
old=f.read_bytes() if f.exists() else b'[]'
rows=json.loads(old)
assert isinstance(rows,list)
index={r.get('name'):r for r in rows}
needed=['Pomelo3.wav','Oil1.wav','Pomelo1.wav','Pomelo4.wav','Pomelo2.wav','PomeloTeaching.wav']
for i,name in enumerate(needed):
 h=IDS[name][1]
 meta=dict(name=name,sha256=h)
 if i<5:meta.update(scene='近音对照 %02d  ·  先听名词与前后文'%(i+1))
 else:meta.update(support='柚子')
 if name in index:assert index[name]==meta
 else:rows.append(meta)
if rows!=json.loads(old):
 tmp=f.with_suffix('.'+str(time.time_ns())+'.new')
 with open(tmp,'x',encoding='utf8',newline='\n') as stream:json.dump(rows,stream,ensure_ascii=False,indent=1)
 if f.exists():
  assert f.resolve()==f and f.read_bytes()==old
  bak=f.with_suffix('.before-'+digest(old)[:14]+'.json')
  if not bak.exists():
   with open(bak,'xb') as dest:dest.write(old)
  assert bak.read_bytes()==old
 tmp.replace(f)
assert json.loads(f.read_bytes())==rows
print('已核对 6 条旧样例。示范只供试听，尚未登记到个人词库。')
