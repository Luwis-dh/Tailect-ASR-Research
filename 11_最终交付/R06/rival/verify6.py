"""Read-only verifier for a single-file deployment carrying V5.1 tokenizer and code.
Runs on CPU. Supports pure V51 and raw mid50, plus additional external branches.
For baked-in fine-tuning changes, use the appropriate verifier for those parameters instead.
"""
from trace6 import *
import argparse,hashlib
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as src:
  for b in iter(lambda:src.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def verify(target,name):
 torch.set_num_threads(2)
 assert target.is_dir() and not (target/'model.safetensors.index.json').exists()
 assert [p.name for p in target.glob('*.safetensors')]==['model.safetensors']
 for p in sorted(V.iterdir()):
  if p.is_file() and p.suffix in ('.txt','.json','.jinja'):
   assert digest(p)==digest(target/p.name),p.name
 src=tensors(target);v=tensors(V);f=tensors(F)
 assert set(src)==set(v) and len(src)==707
 assert set(f)-set(v)=={'thinker.lm_head.weight'}
 assert src['thinker.model.embed_tokens.weight'].metadata()['format']=='pt'
 count=0
 for k in sorted(v):
  c=src[k].get_tensor(k)
  x=v[k].get_tensor(k)
  y=f[k].get_tensor(k)
  assert c.dtype==x.dtype==y.dtype==torch.bfloat16 and c.shape==x.shape==y.shape
  count+=c.numel()
  for a,b,z in zip(*(t.flatten().split(2**21) for t in [x,y,c]),strict=True):
   expected=a if name=='V51' else torch.lerp(a.float(),b.float(),.5).to(c.dtype)
   assert torch.equal(expected,z),k
 print('[DONE]',name,len(src),count,digest(target/'model.safetensors'))
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('target',type=Path)
 p.add_argument('name',choices=['mid50','V51'])
 a=p.parse_args()
 verify(a.target,a.name)
