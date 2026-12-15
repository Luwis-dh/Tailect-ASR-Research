from base6 import *
import shutil
from safetensors.torch import save_file
def build(release,conf):
 dest=D/release
 dest.mkdir(exist_ok=False,mode=0o700)
 def copy(src,out):
  shutil.copy2(src,out)
  assert src.read_bytes()==out.read_bytes()
 v=APP/'guard51/model'
 model=dest/'model'
 model.mkdir()
 for f in v.iterdir():
  if f.is_file() and f.suffix in ('.json','.txt','.jinja') and not f.name.endswith('index.json'):copy(f,model/f.name)
 for k in 'QWEN_LICENSE requirements.lock run.sh engine.py policy.json'.split():copy(APP/k,dest/k)
 for k in ('session.py','transcribe.py'):
  src=(APP/k).read_text();assert 'from r3_stream import Engine' in src
  (dest/k).write_text(src.replace('from r3_stream import Engine','from runtime6 import Engine'))
 for k in ['runtime6.py','fusion.py','lexical.py']:copy(D/k,dest/k)
 shutil.copytree(APP/'qwen_asr',dest/'qwen_asr',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
 (dest/'model6.json').write_text(json.dumps(conf,indent=2))
 if conf['branch']:copy(D/(conf['weight']+'.pt'),dest/'dialect.pt')
 e=mid() if conf['base']=='mid50' else old()
 m=e.w.model
 assert m.thinker.lm_head.weight.data_ptr()==m.thinker.model.embed_tokens.weight.data_ptr()
 pars={k:p.detach().cpu().contiguous() for k,p in m.named_parameters()}
 assert len(pars)==707 and 'thinker.lm_head.weight' not in pars
 print('export',len(pars),sum(x.numel() for x in pars.values()))
 save_file(pars,model/'model.safetensors',metadata={'format':'pt'})
 print('[DONE]',dest)
if __name__=='__main__':build('release',json.load(open(D/'choice.json')))
