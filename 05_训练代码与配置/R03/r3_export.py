"""Export the nominated R03 candidate from the verified original shards and registered adapter.
After export neither the training tree nor its adapter is required by the inference program."""
import os,sys,hashlib,shutil,json,socket,time,datetime,re,argparse
from pathlib import Path as P
import torch
from safetensors.torch import save_file
from safetensors import safe_open
import r3_register as reg
ac=reg.ac
c=reg.c
dest=P('/root/autodl-tmp/Tiantai_ASR_R03')
requirement='bcc5b764ba74dc864a7dc9c7b46d972ed980b1fbe97514ea1b8d81e8d12e5249'
files=('engine.py','transcribe.py','session.py','run.sh','policy.json','test_cpu.py')
def guard():
 assert __debug__ and socket.gethostname()=='autodl-container-d9d74196c3-fc583f1c'
 assert P.cwd()==P('/root/autodl-tmp/tt_asr_R01')
 assert dest.resolve()==dest and (dest/'.R03').read_text()=='R03 runtime'
 assert ac.digest(dest/'requirements.lock')==requirement
 assert (dest/'runtime/bin/python').is_file() and (dest/'qwen_asr/__init__.py').is_file()
 assert not (dest/'MODEL.json').exists()
 assert all(P(n).is_file() and not P(n).is_symlink() for n in files)
 assert all(not (dest/n).is_symlink() for n in files+('model','MODEL.json','staging'))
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
 for name in files:
  if (dest/name).is_file():assert ac.digest(dest/name)==ac.digest(name)
  else:shutil.copy2(name,dest/name)
 (dest/'run.sh').chmod(0o700)
 info=dict(system='Tiantai_ASR_R03',tag=tag,step=int(step),adapter=q['sha256'],parent='Qwen3-ASR-1.7B',
   freeze=a.authorization,candidate=d['models']['new'],timestamp=datetime.datetime.now().astimezone().isoformat(),
   model={p.name:ac.digest(p)for p in sorted(target.iterdir())},verified_tensor_count=check,
   script={name:ac.digest(dest/name)for name in files+('requirements.lock','QWEN_LICENSE')},
   exporter_sha256=ac.digest(__file__))
 ac.write(dest/'MODEL.json',info)
 print('[EXPORTED]',tag,step,check,ac.digest(dest/'MODEL.json'))
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('--authorization')
 p.add_argument('--check-only',action='store_true')
 main(p.parse_args())
