"""Separate post-lock experiment. Does a competing natural pronunciation deserve veto power?
Never rewrites the frozen production candidate or the first readout of fresh/foil.
"""
from bench7 import *
import types
def attach(e):
 r=e.router
 r.remove()
 v=torch.load(R/'rivalscan.pt',map_location='cpu',weights_only=True)
 # Tokenizer maps many Chinese units to one token. Verify full token roundtrip, skip partial byte sequences.
 ids=r.tok(v['terms'],add_special_tokens=False)['input_ids']
 items=[(t[0],i) for i,t in enumerate(ids) if len(t)==1 and r.tok.decode(t)==v['terms'][i]]
 r.alt=torch.zeros((r.t.lm_head.weight.size(0),192),device='cuda')
 ids,row=zip(*items);r.alt[list(ids)]=v['keys'][list(row)].cuda()
 print('rivals',len(items))
 orig=r.duet.scan
 def remember(x):
  a=orig(x);r.frames=a;return a
 r.duet.scan=remember
 decide=r.decide
 def guarded(m,args,out):
  if not r.words:return out
  old=out[:,-1,:].clone();best=old.argmax(1);prior=r.progress
  decide(m,args,out)
  s,win,gap,take,chosen,ptr,frame,alternate=r.last[-1]
  n=len(frame);ix=torch.arange(n,device='cuda')
  which=chosen.flatten()
  times=(frame[:,None]+torch.arange(-2,6,device='cuda')).clamp(0,r.frames.size(1)-1)
  seg=r.frames[ix[:,None],times]
  other=(seg*r.alt[best,None,:]).sum(-1).amax(1)
  own=(seg*r.refs[which,None,:]).sum(-1).amax(1)
  # No learned term-specific exceptions. A competing spoken phrase must be at least as plausible.
  reject=(other>.62)&(other>=own-.02)&take.flatten()
  out[:,-1,:]=torch.where(reject[:,None],old,out[:,-1,:])
  r.lastword=torch.where(reject[:,None],best[:,None],r.lastword)
  r.progress=torch.where(reject[:,None],0,r.progress)
  r.cache=torch.where(reject[:,None],0.,r.cache)
  r.last[-1]=(s,win,gap,take&~reject[:,None],chosen,ptr,frame,alternate)
  if r.log7:
   r.details.append(torch.stack([s,gap,ptr,win.float(),r.audio],-1))
  return out
 r.decide=guarded;r.log7=False;r.install()
def inspect(e,part):
 # Diagnostic over all recordings, not a path for selecting targets from eval labels.
 r=e.router;r.log7=True
 inp=rows(R/'panel'/(part+'.inputs.jsonl'))
 pred=sorted(inp,key=lambda z:sf.info(z['audio']).frames)
 names=r.words
 result={}
 for j in range(0,len(pred),16):
  r.details=[];g=pred[j:j+16];wave=[read_audio(x['audio']) for x in g]
  raw=e.recognize(wave)
  if not r.details:continue
  v=torch.stack(r.details,1).cpu()
  for i,(x,z) in enumerate(zip(g,raw)):
   if z['tokens']==0:continue
   a=v[i,:z['tokens']];idx=(a[:,:,0]-a[:,:,1]).argmax(0)
   result[x['id']]=dict(text=z['hyp'],peak=a[idx,torch.arange(len(names))].tolist())
 torch.save(dict(words=names,events=result),R/(part+'.retrieval.pt'))
 r.log7=False
def main():
 torch.set_num_threads(2)
 e=Engine();attach(e)
 if 'stress' in sys.argv:
  e.router.remove();e.cfg['pauses']=False
  # Vanilla engine wrapper with the same weights and no router.
  base=engine.Engine(BASE/'model',wrapper=e.w);base.cfg['pauses']=False
  run(base,'stress','V51');e.router.install()
  e.configure({})
  # Use unmodified C on the same panel. Avoid recomputing prototypes.
  from parser7 import Router
  r=e.router;r.remove();saved=r.decide;r.decide=types.MethodType(Router.decide,r)
  r.install();run(e,'stress','R07')
  e.configure(json.loads((R/'cold.bank.json').read_text()));run(e,'stress','R74');e.configure({})
  r.remove();r.decide=saved;r.install();run(e,'stress','veto')
  config=json.loads((R/'cold.bank.json').read_text());e.configure(config)
  run(e,'stress','veto74')
 if 'inspect' in sys.argv:
  e.configure(json.loads((R/'cold.bank.json').read_text()))
  inspect(e,'cold')
if __name__=='__main__':main()
