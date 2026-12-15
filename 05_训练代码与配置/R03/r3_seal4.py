"""Immutable delivery hash manifest plus offline recovery inventory. No corpus or raw result copy."""
from pathlib import Path as P
import os,json,socket,hashlib,datetime,subprocess,sys,shutil
def raw(p):return json.loads(P(p).read_bytes())
def hashfile(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def keep(f,content):
 if f.exists():assert f.read_bytes()==content and not f.is_symlink();return
 part=f.with_name('.'+f.name+'.tmp')
 with part.open('xb') as o:o.write(content);o.flush();os.fsync(o.fileno())
 os.link(part,f);part.unlink()
def measure(f):
 f=P(f)
 stat=f.stat()
 assert f.is_file() and not f.is_symlink()
 digest=hashfile(f)
 assert stat.st_mtime_ns==f.stat().st_mtime_ns and stat.st_size==f.stat().st_size
 return dict(sha256=digest,bytes=stat.st_size)
def main():
 assert __debug__ and socket.gethostname()=='autodl-container-d9d74196c3-fc583f1c'
 os.umask(0o077)
 job=P('/root/autodl-tmp/tt_asr_R01');app=job.parent/'Tiantai_ASR_R03'
 assert P.cwd()==job and app.resolve()==app and app.is_dir()
 frozen=raw('state/R03_frozen.json')
 d=raw(app/'MODEL.json')
 assert d['freeze']==hashfile('state/R03_frozen.json') and d['candidate']==frozen['models']['new']
 assert [d['tag'],str(d['step'])]==frozen['manifest']['new']['spec']
 assert raw('runs/R03_runtime/summary.json')['runtime_pass']
 assert raw('runs/R03_Show/summary.json')['model']==hashfile(app/'MODEL.json')
 assert hashfile(app/'README.md')==hashfile('R03_README.md')
 assert hashfile(app/'MANUAL.md')==hashfile('R03_MANUAL.md')
 assert (app/'README.md').is_file() and (app/'check_channels.py').is_file()
 assert (app/'run.sh').is_file() and os.access(app/'run.sh',os.X_OK)
 assert not (app/'staging').exists()
 assert not (app/'.guard51_prepare').exists()
 guard=raw(app/'guard51'/'MODEL.json')
 assert hashfile(app/'guard51'/'MODEL.json')=='35657696265485d266c2e7f14b9afa9eebd0ae370f6fd6f096ea255d265f73d7'
 assert guard['identity']==frozen['all_models']['vcontrol'] and not guard['trained']
 assert raw('runs/R03_GC01/summary.json')['runtime_pass']
 assert raw('runs/R03_PW02/summary.json')['complete']
 ed=raw('runs/R03_ED01/summary.json')
 assert ed['long']['complete'] and ed['review']==hashfile(app/'review.py')
 assert all(not seg['conflict'] or seg['critical_alert'] for k in ('r03','guard51') for seg in ed['long'][k]['parts'])
 assert raw('runs/R03_PW02/summary.json')['helper']==hashfile(app/'review_pair.py')
 assert raw('runs/R03_Live/summary.json')['sha256']==hashfile('runs/R03_Live/paired_live.json')
 assert os.access(app/'guard51/run.sh',os.X_OK)
 files={};symlinks={}
 for f in sorted(app.rglob('*')):
  rel=str(f.relative_to(app))
  if f.is_symlink():
   assert rel=='runtime/lib64' and os.readlink(f)=='lib' and f.resolve()==app/'runtime/lib'
   symlinks[rel]=os.readlink(f);continue
  if f.is_dir():continue
  if rel=='SHA256SUMS':continue
  assert all(v not in rel for v in ('\n','\r','\\')) and not rel.endswith(('.part','.tmp'))
  files[rel]=measure(f)
 assert len(files)>10000
 for section,prefix in [('script',''),('model','model/')]:
  assert all(files[prefix+k]['sha256']==v for k,v in d[section].items())
 assert {s[6:] for s in files if s.startswith('model/')}==set(d['model'])
 for section,prefix in [('script','guard51/'),('model','guard51/model/')]:
  assert all(files[prefix+k]['sha256']==v for k,v in guard[section].items())
 assert {s.removeprefix('guard51/model/')for s in files if s.startswith('guard51/model/')}==set(guard['model'])
 checks=app/'SHA256SUMS'
 keep(checks,''.join(q['sha256']+'  '+k+'\n' for k,q in files.items()).encode())
 print('[HASHES]',len(files),hashfile(checks),flush=True)
 subprocess.run(['sha256sum','--check','--strict','--quiet','SHA256SUMS'],cwd=app,check=True)
 tracked={}
 for name,step in [(d['tag'],int(d['step'])),('R03_E3',1280),('R03_EC0',512),('R03_F1',4000),('R03_E5',4000),('R03_F2',1280),('R02_C1',480),('R03_E0',1280),('R03_E1',1280),('R03_E2',1280),('R03_E4',4000),('R03_EC1',512),('R03_EP0',320),('R03_EP1',320),('R03_F0',1280)]:
  r=P('runs')/name;chosen=r/'checkpoints'/('step-%08d'%step)
  for f in [r/'config.json',r/'latest.json',r/'best_proxy.json',r/'metrics.jsonl',r/'schedule.json']:
   if f.is_file():tracked[str(f)]=measure(f)
  pointers=[raw(r/v)for v in ('latest.json','best_proxy.json')if (r/v).is_file()]
  for folder in {chosen,*[r/q['path'] for q in pointers]}:
   assert folder.resolve().is_relative_to((r/'checkpoints').resolve())
   proofs=folder/'checksums.json'
   tracked[str(proofs)]=measure(proofs)
   items=raw(proofs)
   assert {'adapter.safetensors','state.pt'}<=set(items)
   for file,sha in items.items():
    assert P(file).name==file
    key=str(folder/file)
    if key not in tracked:tracked[key]=measure(key)
    assert tracked[key]['sha256']==sha
 assert tracked['runs/%s/checkpoints/step-%08d/adapter.safetensors'%(d['tag'],d['step'])]['sha256']==d['adapter']
 for f in ['runs/R03_NegCTC/checkpoint.pt','runs/R03_NegCTC/best.safetensors','runs/R03_runtime/summary.json','runs/R03_MA01/summary.json','runs/R03_Show/summary.json','state/R03_dev2.json','state/R03_frozen.json']:
  tracked[f]=measure(f)
 for tag in ('Pieces','PolarPool','PolarPair','GC01','RG01','PW01','PW02','ED01','Live','BW01','ST01','complete_lock','complete_dev2'):
  f='runs/R03_'+tag+'/summary.json';tracked[f]=measure(f)
 for scope in ['dev2','lock']:
  for n in ('report','receipts','slices','exposures','judged'):
   f=f'runs/R03_reg_{scope}/{n}.json';tracked[f]=measure(f)
 blocks={}
 for k,v in files.items():
  prefix=k.split('/')[0] if '/' in k else 'root'
  group=blocks.setdefault(prefix,dict(files=0,bytes=0))
  group['files']+=1;group['bytes']+=v['bytes']
 info=dict(system=d,delivery=str(app),job=str(job),verified=True,sha256sum_file=measure(checks),model_json=measure(app/'MODEL.json'),links=symlinks,
  count=len(files),total_bytes=sum(z['bytes']for z in files.values()),bundles=blocks,
  heavy_or_entry={k:v for k,v in files.items()if v['bytes']>=16*2**20 or not k.startswith('runtime/')},protected=tracked,
  script=hashfile(__file__),storage_after_check=shutil.disk_usage(app).free)
 out=P('state/R03_delivery_inventory.json')
 keep(out,json.dumps(info,ensure_ascii=False,sort_keys=True,indent=1).encode())
 print('[VERIFIED]',hashfile(out),info['total_bytes'],len(tracked))
if __name__=='__main__':main()
