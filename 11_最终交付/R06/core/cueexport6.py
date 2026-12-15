"""Package the functional one-reference conditional model with no dependencies on training code."""
from pathlib import Path
import shutil
D=Path(__file__).resolve().parent
src=D/'release'
dest=D/'word_asr'
dest.mkdir(mode=0o700,exist_ok=False)
for name in ['engine.py','fusion.py','QWEN_LICENSE','requirements.lock','policy.json']:shutil.copy2(src/name,dest/name)
shutil.copytree(src/'qwen_asr',dest/'qwen_asr',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
for name in ['ctc7.pt','relate900.pt','tutor360.pt','cuebg.pt']:shutil.copyfile(D/name,dest/name)
def take(file,a,b):
 text=(D/file).read_text()
 return text[text.index(a):text.index(b,text.index(a))]
text="""from pathlib import Path
import argparse,types,numpy as np,torch,json
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
import engine
from fusion import Bridge
D=Path(__file__).resolve().parent
"""
text+=take('optional/pilot.py','def pool','def loadstudent')
text+=take('episode.py','def wordrange','def render')
text+=take('data6.py','@torch.no_grad()\ndef encode','def extract')
text+=take('teach6.py','@torch.no_grad()\ndef embed','def project')
text+="""
def loadstudent(e):
 m=Relate();m.load_state_dict(torch.load(D/'relate900.pt',map_location='cpu',weights_only=True)['net'])
 h=Tutor();h.load_state_dict(torch.load(D/'tutor360.pt',map_location='cpu',weights_only=True)['net'])
 return Live(e,h.eval().requires_grad_(False).cuda(),bare(),m.eval().requires_grad_(False).cuda(),None,None)
"""
text+=take('onecue6.py','def hook(e,d)','def test()')
text+="""
class Engine(engine.Engine):
 def __init__(self,model=None):
  super().__init__(Path(model) if model else D/'model')
  self.cfg['pauses']=False
  self.cue=None
 def clear(self):
  if self.cue:self.cue.remove()
  self.cue=None
 def enroll(self,audio,word):
  self.clear()
  if isinstance(audio,(str,Path)):audio=engine.read_audio(audio)
  self.cue,span=prompt(self,audio,word)
  return tuple(int(i)/16000 for i in span)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('--model',type=Path)
 p.add_argument('--word',required=True)
 p.add_argument('--reference',type=Path,required=True)
 p.add_argument('audio',nargs='+',type=Path)
 args=p.parse_args();torch.set_num_threads(2)
 e=Engine(args.model)
 counts=[]
 observer=e.w.model.thinker.audio_tower.register_forward_pre_hook(lambda m,a:counts.append(1))
 gen=e.w.model.generate;decodes=[]
 def watch(*a,**kw):
  decodes.append(1);return gen(*a,**kw)
 e.w.model.generate=watch
 span=e.enroll(args.reference,args.word)
 assert len(counts)==1 and not decodes
 for audio in args.audio:
  counts.clear();decodes.clear()
  out=e.transcribe(audio)
  assert len(counts)==len(decodes)<=len(out['segments'])
  out.update(reference_bounds=span,word=args.word,calls=len(counts),decodes=len(decodes))
  print(json.dumps(out,ensure_ascii=False,allow_nan=False))
"""
compile(text,'cue_asr.py','exec')
(dest/'cue_asr.py').write_text(text)
print('[READY]',dest)
