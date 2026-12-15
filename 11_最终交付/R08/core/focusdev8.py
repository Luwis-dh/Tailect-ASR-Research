"""Screen focus checkpoints only on open proxy and historical material. Batches are diagnostic."""
from focus8 import Focus,Index,CHANNEL,spanmask
from lesson8 import rename,retag
from trymem8 import material,source,load,C,features,counts,prefix,engine,openlearner,permutation,fromtape,resample
from ear8 import torch,R,D,readbank,Encoder
from intake8 import assignment
from pathlib import Path
import os,sys,time,numpy as np,json
@torch.inference_mode()
def signals(label,FO,ix,wrong):
 w,refs,xs,gold,y=material('hearB',label)
 bank=assignment(label);a,entries,keys=readbank(bank,ix.encoder.fmt)
 assert sorted(w)==a
 w=a
 ix0=permutation(w,'salt') if wrong else list(range(len(w)))
 FO.install(keys[ix0])
 order=sorted(range(len(xs)),key=lambda i:len(xs[i]));z=[None]*len(xs)
 for j in range(0,len(xs),18):
  ids=order[j:j+18]
  h=torch.nn.utils.rnn.pad_sequence([xs[i] for i in ids],batch_first=True).cuda().float()
  m=spanmask(torch.tensor([len(xs[i]) for i in ids],device='cuda'),h.size(1))
  f=FO.batch(h,m)
  for i,arr in zip(ids,zip(*[r.tolist() for r in f])):z[i]=list(zip(*arr))
 assert all(len(v)==6 for v in z)
 return z
@torch.inference_mode()
def test(l,spec,name,label,mode,threshold,seq,bs=20):
 folder=R/'training/focusdev';folder.mkdir(exist_ok=True)
 fp=folder/(name+'.'+label+'.'+mode+'.'+str(threshold)+'.jsonl')
 w=sorted(__import__('trial8').wordlist(label));s,truth=source(label)
 mapping=rename(w) if mode.startswith('alias') else {t:t for t in w}
 expected=list(map(mapping.__getitem__,w))
 actual=[retag(t,mapping) for t in truth] if mode.startswith('alias') else truth
 tok=[l.tok.encode(k,add_special_tokens=False) for k in expected]
 prev=C/f'voice8.{label}.v51.pt'
 aud=None
 if prev.exists():
  z=load(prev,mmap=True);assert z['ids']==[r['id'] for r in s]
  aud=z['audios']
 if not fp.exists():
  order=sorted(range(len(s)),key=lambda i:len(aud[i]) if aud is not None else os.stat(s[i]['audio']).st_size)
  out=[None]*len(s)
  for j in range(0,len(s),bs):
   ids=order[j:j+bs];wav=[engine.read_audio(s[i]['audio']) for i in ids]
   a=[aud[i] for i in ids] if aud is not None else list(features(l.e,wav))
   keep=[[(t,idx,v) for idx,t,v,p in seq[i] if p>=threshold] for i in ids]
   plans=[[(t,tok[idx],v) for t,idx,v in raw] for raw in keep]
   hyp=fromtape(l.e,wav,l.merge(a,plans,layout=spec['layout']))
   for i,k,q in zip(ids,keep,hyp):
    out[i]=dict(id=s[i]['id'],text=q['hyp'],status=q['status'],candidate=[expected[idx] for t,idx,v in k])
  tmp=fp.with_suffix('.tmp')
  tmp.write_text(''.join(json.dumps(z,ensure_ascii=False)+'\n' for z in out))
  tmp.replace(fp)
 data=[json.loads(t) for t in fp.read_text().splitlines()]
 assert [z['id'] for z in data]==[z['id'] for z in actual]
 left=counts(expected,actual,[z['text'] for z in data])
 hits=sum(w in r['ref'] for r,z in zip(actual,data) for w in z['candidate'])
 absent=sum(w not in r['ref'] for r,z in zip(actual,data) for w in z['candidate'])
 print('[SELECT]',name,label,mode,threshold,hits,absent,left)
 return dict(**left,hits=hits,absent=absent)
def run(name,job):
 os.umask(0o077);torch.set_num_threads(2)
 torch.cuda.set_per_process_memory_fraction(.44)
 l,spec=openlearner(name);prefix(l.e)
 ix=Index(Encoder(False),['gridA','gridB']);fo=Focus(ix,spec['lessons']['channel'])
 report={}
 for label in ['cold','proxy']:
  seq=signals(label,fo,ix,False)
  tests=[('alias',-.5),('alias',-2.0),('alias',.75),('normal',-.5)] if job=='full' else [('alias',-.5),('normal',-.5)]
  for mode,th in tests:
   v=test(l,spec,name,label,mode,th,seq)
   report[label+mode+str(th)]=v
  other=signals(label,fo,ix,True)
  for mode in ['aliaswrong','wrong']:
   v=test(l,spec,name,label,mode,-.5,other)
   report[label+mode]=v
 path=R/'logs'/('focus.'+name+'.'+job+'.json')
 data=json.dumps(report,sort_keys=True,allow_nan=False,indent=1)
 if path.exists():assert path.read_text()==data
 else:path.write_text(data)
if __name__=='__main__':run(*sys.argv[1:])

