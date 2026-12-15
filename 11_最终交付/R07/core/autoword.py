"""R07. One speech encoding and one autoregressive generation per non-silent segment."""
import torch,sys,json,argparse
from pathlib import Path
from parser7 import Router
from lexicon7 import entry7,BASE
import engine
read_audio=engine.read_audio
class Engine(engine.Engine):
 version='R07'
 def __init__(self,config=None,model=None,mode='c'):
  super().__init__(Path(model) if model else BASE/'model')
  self.cfg['pauses']=False
  self.router=Router(self,mode);self.router.setup(config or {})
  self.router.install()
 def configure(self,config):
  self.router.setup(config)
 def teach(self,w,x):
  if isinstance(x,(str,Path)):x=read_audio(x)
  self.router.remove()
  try:return entry7(self,self.router.ctc,w,x)
  finally:self.router.install()
 def transcribe(self,x,callback=None):
  events=[]
  def hook(what,*args):
   if what=='begin':self.router.last=[]
   if what=='result':
    row=args[0]
    for z in self.router.events([row])[0]:
     z.update(start=round(z['start']+row['start'],3),end=round(z['end']+row['start'],3))
     events.append(z)
   if callback:callback(what,*args)
  v=super().transcribe(x,hook);v.update(hits=events);return v
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('audio',type=Path);p.add_argument('--bank',type=Path);p.add_argument('--model',type=Path)
 args=p.parse_args();torch.set_num_threads(2)
 e=Engine(json.loads(args.bank.read_text()) if args.bank else None,model=args.model)
 print(json.dumps(e.transcribe(args.audio),ensure_ascii=False,allow_nan=False))
