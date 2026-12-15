"""Export the nominated R03 candidate from the verified original shards and registered adapter.
After export neither the training tree nor its adapter is required by the inference program."""
import os,sys,hashlib,shutil,json,socket,time,datetime,re,argparse
from pathlib import Path as P
import torch
from safetensors.torch import save_file
from safetensors import safe_open
import r3_register2 as reg
ac=reg.ac
c=reg.c
dest=P('/root/autodl-tmp/Tiantai_ASR_R03')
requirement='bcc5b764ba74dc864a7dc9c7b46d972ed980b1fbe97514ea1b8d81e8d12e5249'
import zipfile
files={'engine.py': '9a0fdca9ffd9f2fe37736ab539345548bc8554ec687d7f6725ded41dec4f77e0', 'transcribe.py': '136c0497da049f0255d5d18f0adb8f443bcc3b44919bcd28b24fd9586cf1a2a7', 'session.py': 'f7b7f3d1be1eae768df8f87946f2c718625373643b12f9b194fa310f338c4fb3', 'run.sh': '48eca817fe57eb7faf17d04ff69d2c36edf5ad02cf2e5c35632f08d8b4da1637', 'policy.json': '459e392a6389b3ac4d4245d9de5025e19560759fe24869b475da2eeeb7e7c90b', 'test_cpu.py': 'b4bc4811b7cac0d51b190d1f6e9b02159108f1b0605547d57778eb56978eb038', 'test_supervision.py': 'fbc28e5bbc96762ef3c027675e4a5befb8484cc803a645a3da6a3375f7858464', 'r3_stream.py': 'ddb48754daa3353fa2800b5c6135b3a6d589f5932262a31a13aac51192f94297', 'r3_reviewengine.py': 'c4e60d35a1ce395b958c4321a8f46347cd96a2703ee2b8ad3947710afcfb691a'}
def stage_app():
 with zipfile.ZipFile("R03_app1.zip") as z:
  assert sorted(z.namelist())==sorted(files)
  for n,h in files.items():assert hashlib.sha256(z.read(n)).hexdigest()==h
  for n,h in files.items():
   assert not (dest/n).is_symlink()
   if (dest/n).exists():assert ac.digest(dest/n)==h
   else:
    with (dest/n).open("xb") as f:f.write(z.read(n))
    assert ac.digest(dest/n)==h
 (dest/'run.sh').chmod(0o700)
 print('[APP]',ac.digest('R03_app1.zip'),len(files))
def guard():
 assert __debug__ and socket.gethostname()=='autodl-container-d9d74196c3-fc583f1c'
 assert P.cwd()==P('/root/autodl-tmp/tt_asr_R01')
 assert dest.resolve()==dest and (dest/'.R03').read_text()=='R03 runtime'
 assert ac.digest(dest/'requirements.lock')==requirement
 assert (dest/'runtime/bin/python').is_file() and (dest/'qwen_asr/__init__.py').is_file()
 assert not (dest/'MODEL.json').exists()
 assert all(ac.digest(n)==files[n] for n in ('engine.py','r3_reviewengine.py','r3_stream.py','policy.json'))
 assert all(not (dest/n).is_symlink() for n in tuple(files)+('model','MODEL.json','staging'))
 print('[RUNTIME]',requirement)
def verify(tensors,index,root):
 checks={}
 for name in sorted(set(index['weight_map'].values())):
  want=sorted(k for k,n in index['weight_map'].items() if n==name)
  with safe_open(root/name,framework='pt',device='cpu') as h:
   assert sorted(h.keys())==want
   for k in want:
    current=h.get_tensor(k)
    src=tensors[k].detach().cpu()
    assert current.dtype==src.dtype and torch.equal(current,src),k
   checks[name]=len(want)
 return checks
@torch.inference_mode()
def main(a):
 os.umask(0o077)
 guard()
 if a.stage_app:stage_app();return
 if a.check_only:return
 a.scope='lock'
 d,auth=reg.loadplan(a)
 f=d['manifest']['new']
 assert f==reg.info('new',f['spec'])
 receipt=ac.read(reg.paths('lock')[1]/'receipts.json')
 assert receipt['new_batch']['identity']==d['models']['new']
 tag,step=f['spec']
 assert all(ac.digest(ac.B/k)==v for k,v in f['model']['model']['base'].items())
 path,q=c.checkpoint(tag,step)
 assert f['model']['model']['adapter']==q
 assert ac.digest(path)==q['sha256']
 assert ac.digest('engine.py')==d['technical']['engine.py'] and ac.digest('policy.json')==d['technical']['policy.json']
 target=dest/'model'
 stage=dest/'staging'
 assert not (stage.exists() and target.exists())
 if not (target.exists() or stage.exists()):assert shutil.disk_usage(dest).free>9*1024**3
 w=c.merge(ac.load(ac.B),path)
 idx=ac.read(ac.B/'model.safetensors.index.json')
 weights=idx['weight_map']
 tensors=w.model.state_dict()
 assert set(tensors)==set(weights)
 if not target.exists():
  stage.mkdir(exist_ok=True,mode=0o700)
  for shard in sorted(set(weights.values())):
   assert re.fullmatch('model-[0-9]+-of-[0-9]+[.]safetensors',shard)
   p=stage/shard
   if not p.exists():
    v={k:tensors[k].detach().to('cpu',copy=True).contiguous() for k in sorted(weights) if weights[k]==shard}
    save_file(v,str(p)+'.part',metadata={'format':'pt'});del v
    os.replace(str(p)+'.part',p)
  for src in ac.B.iterdir():
   if src.suffix in ('.txt','.json','.md','.jinja','.model'):
    assert src.is_file()
    shutil.copy2(src,stage/src.name)
  assert not list(stage.glob('*.part'))
  stage.rename(target)
 check=verify(tensors,idx,target)
 assert set(f.name for f in target.glob('*.safetensors'))==set(check)
 for k,v in f['model']['model']['base'].items():
  if not k.endswith('.safetensors'):assert ac.digest(target/k)==v
 for name,h in files.items():
  assert ac.digest(dest/name)==h
 info=dict(system='Tiantai_ASR_R03',tag=tag,step=int(step),adapter=q['sha256'],parent='Qwen3-ASR-1.7B',
   freeze=a.authorization,candidate=d['models']['new'],timestamp=datetime.datetime.now().astimezone().isoformat(),
   model={p.name:ac.digest(p)for p in sorted(target.iterdir())},verified_tensor_count=check,
   script={name:ac.digest(dest/name)for name in tuple(files)+('requirements.lock','QWEN_LICENSE')},
   exporter_sha256=ac.digest(__file__))
 ac.write(dest/'MODEL.json',info)
 print('[EXPORTED]',tag,step,check,ac.digest(dest/'MODEL.json'))
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('--authorization')
 p.add_argument('--stage-app',action='store_true')
 p.add_argument('--check-only',action='store_true')
 main(p.parse_args())
