"""R08 guarded full speech recognition and fully automatic vocabulary search."""
from pathlib import Path
import torch,time,sys,json
from torch.nn import functional as F
from ear8 import R,D,A,Q,readbank,decode,Encoder,VOICE,engine,nets,sha
from terms8 import resample
from evidence8 import Index,permutation,soundscore
from voice8 import model,Recorder,prefix
from word8 import Alphabet,stripped
from judgment8 import choose
from sound8 import floor
from rescore8 import views,compute
G=R.parents[1]/'Tiantai_ASR_R03/guard51'
sys.path.insert(1,str(G))
import r3_stream
def guarded():
 return r3_stream.Engine(G/'model')
def likely_equal(x,h,entries):
 # Only equality of the re-encoded spoken example, never file names, IDs or challenge scripts.
 if not entries or not 3200<=len(x)<=160000:return None
 a,b=nets.wordrange(x)
 l=min(len(h)-1,int(a*13/16000));r=max(l+1,round(b*13/16000))
 k=resample(h[l:r],16)
 match=(entries['refs']==k).flatten(1).all(1).nonzero().flatten().tolist()
 return entries['words'][match[0]] if len(match)==1 else None
def detach(v):
 if isinstance(v,dict):return {k:detach(x) for k,x in v.items()}
 if isinstance(v,(tuple,list)):return [detach(x) for x in v]
 if hasattr(v,'item'):return v.item()
 return v
class Engine:
 version='R08'
 def __init__(self,config=None,backbone=None,base='v51',mode='normal',threshold=1.45,grids=None,index=None):
  self.base=base
  self.original=backbone if backbone is not None else guarded() if base=='v51' else model(base)
  self.w=self.original.w;prefix(self.original)
  self.index=index or Index(grids=['gridA','gridB'])
  self.threshold=threshold
  self.grids=grids or dict(gridA=.5,gridB=.5)
  self.alphabet=Alphabet()
  self.configure(config if config is not None else {},mode)
 def configure(self,config,mode='normal'):
  if mode not in ('normal','script','swap','salt','empty'):raise ValueError(mode)
  self.mode=mode;self.lookup=None
  self.index.configure(config if mode!='empty' else dict(factory=False),mode if mode in ('salt','swap') else 'normal')
  self.words=self.index.words
  if self.words and mode not in ('script','empty'):
   x=torch.stack([decode(e,self.index.encoder.fmt) for e in self.index.entries]).cuda()
   self.lookup=dict(refs=x[permutation(self.words,mode)],words=self.words)
 @torch.inference_mode()
 def recognize_base(self,x,precompute=True):
  if floor(x):return dict(hyp='[听不清]',tokens=0,status='silent',empty=True,seconds=round(len(x)/16000.,4)),None,None
  with Recorder(self.original) as saved:
   r=self.original.recognize([x],diagnostic=True)[0]
  h=None
  if precompute and len(x)>=1600 and r['status']!='silent':h=self.encode_sound(x)
  return r,saved.ob[0] if saved.ob else None,h
 def encode_sound(self,x):return self.index.encoder.frame(x)
 @torch.inference_mode()
 def process(self,x,base,feature,h,start=0.):
  r=dict(base)
  if h is None or not self.words:return r['hyp'],[],None
  out=self.index.listen(h)
  if self.mode=='script':
   for n in self.grids:out[n]=torch.full_like(out[n],-1.)
   out['an']=torch.full_like(out['an'],.8);out['a']=torch.full_like(out['a'],.27)
  truth=stripped(r['hyp']).strip()
  rec=views(truth,self.words,self.alphabet,self.index.encoder.alphabet,out,self.grids)
  rec.update(status=r['status'],original=r['hyp'],
             caution=bool(r.get('used_parts') or r.get('critical_review') or r.get('check_incomplete') or r.get('recovered') or '[听不清]' in r['hyp']),
             replay=likely_equal(x,h,self.lookup),alerts=[])
  if self.mode!='script':
   a=soundscore(out,{'gridB':1.},2.8)
   at=(out['gridB']+2.8*(out['an']-1.)).argmax(0)
   rec['alerts']=[dict(word=w,t=t,value=z) for w,t,z in zip(self.words,at.tolist(),a.tolist()) if z>=4.1]
  if rec['offers'] and feature is not None and not rec['caution'] and len(truth)<=166 and r.get('status')=='ok' and not rec['replay']:
   try:compute(self.original,[rec],[feature])
   except ValueError as err:
    if str(err) not in ('special token','length'):raise
    rec['caution']=True
  y,hits=choose(rec,self.words,len(x)/16000.,start,self.threshold)
  return y,hits,rec
 @torch.inference_mode()
 def transcribe(self,x,callback=None,trace=False):
  if isinstance(x,(str,Path)):x=engine.read_audio(x)
  spans=list(engine.bounds(x,pauses=False));parts=[];hits=[];detail=[];last=False
  for j,(a,b,hard) in enumerate(spans):
   tic=time.monotonic();clip=x[a:b]
   if callback:callback('begin',j,len(spans),a/16000.,b/16000.)
   z,feat,h=self.recognize_base(clip,bool(self.words))
   text,events,rec=self.process(clip,z,feat,h,a/16000.)
   if last:text='[不确定]'+text
   if hard:text+='[不确定]'
   done=dict(start=round(a/16000.,4),end=round(b/16000.,4),hyp=text,status=z['status'],
             elapsed=round(time.monotonic()-tic,4),tokens=z.get('tokens',0),empty=z.get('empty',False))
   last=hard;parts.append(done);hits.extend(events)
   if trace:detail.append(detach(rec))
   if callback:callback('result',done)
  resp=engine.combine(parts);resp['hits']=hits
  if trace:resp['trace']=detail
  return resp
if __name__=='__main__':
 import argparse,fcntl
 p=argparse.ArgumentParser()
 p.add_argument('input',type=Path);p.add_argument('output',type=Path)
 p.add_argument('--bank',type=Path);p.add_argument('--base',default='v51');p.add_argument('--mode',default='normal')
 c=p.parse_args();torch.set_num_threads(2)
 with (R.parent/'R06/gpu.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  cfg=json.load(open(c.bank)) if c.bank else {}
  e=Engine(cfg,base=c.base,mode=c.mode)
  v=e.transcribe(c.input)
  c.output.write_text(json.dumps(v,ensure_ascii=False,allow_nan=False))
