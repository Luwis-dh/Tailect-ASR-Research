"""Real lexical use compared to an explicitly artificial renaming. Opened material only."""
from mem8 import openlearner,fromtape
from trial8 import *
from inspectmeta8 import material
from terms8 import resample
from evidence8 import Index,permutation
from ear8 import Encoder
from pack8 import proj,cues,GRIDS,spanmask,load
import random,collections,hashlib
def rename(words):
 options=[a+b for a in '蓝紫粉白灰红橙青金银淡翠碧暖冷晴暗雪丰' for b in '松狐海鲸猫帆林沙竹风鸟湖云山铃石舟杏梅笋']
 rng=random.Random(802201);rng.shuffle(options)
 options=[w for w in options if w not in words];assert len(options)>=len(words)
 return dict(zip(sorted(words),options))
def retag(z,nm):
 s=z['ref']
 out=[];i=0
 while i<len(s):
  elig=[v for v in nm if s.startswith(v,i)]
  if not elig:out.append(s[i]);i+=1
  else:
   w=max(elig,key=len);out.append(nm[w]);i+=len(w)
 return dict(z,ref=''.join(out))
def fmt(v,p,c):
 return R/'training'/f'{p}.learnt.{v}.{c}.jsonl'
def summary(v,p,c):
 z=rows(fmt(v,p,c));d,gold=source(p)
 assert [r['id'] for r in d]==[r['id'] for r in z]
 w=wordlist(p)
 original=w[:];sub=[q for q in w if q not in MASK]
 if c.startswith('alias'):
  nm=rename(w);w=[nm[u] for u in w];sub=[nm[u] for u in sub];gold=[retag(y,nm) for y in gold]
 h=[r['text'] for r in z];a=counts(w,gold,h);b=counts(sub,gold,h)
 t={};matches=0
 for y,r in zip(gold,z):
  matches+=sum(q in y['ref'] for q in r['candidate'])
 print('[MEMEVAL]',v,p,c,a,'new',b['hit'],b['event'],b['fp'],'candidate hits',matches)
 return a
@torch.inference_mode()
def test(l,spec,index,v,label,mode,bs):
 path=fmt(v,label,mode)
 if path.exists():return summary(v,label,mode)
 w,refs,xs,gold,y=material('hearB',label);s,_=source(label)
 x=torch.stack([resample(t,16) for t in refs]).float().cuda()
 if mode in ['wrong','aliaswrong']:x=x[permutation(w,'salt')]
 proj(index,x,w)
 labels=rename(w) if mode.startswith('alias') else {k:k for k in w}
 tok={q:l.tok.encode(u,add_special_tokens=False) for q,u in labels.items()}
 jfile=path.with_suffix('.journal')
 done={r['id']:r for r in rows(jfile)} if jfile.exists() else {}
 prev=C/f'voice8.{label}.v51.pt'
 if prev.exists():
  z=load(prev,mmap=True);assert z['ids']==[r['id'] for r in s]
  aud=z['audios']
 else:aud=None
 order=sorted(range(len(s)),key=lambda j:len(xs[j]));tic=time.time()
 with open(jfile,'a') as f:
  for j in range(0,len(s),bs):
   ids=order[j:j+bs]
   if all(s[ix]['id'] in done for ix in ids):continue
   wav=[engine.read_audio(s[ix]['audio']) for ix in ids]
   a=[aud[i] for i in ids] if aud is not None else list(features(l.e,wav))
   h=torch.nn.utils.rnn.pad_sequence([xs[i] for i in ids],batch_first=True).cuda().float()
   m=spanmask(torch.tensor([len(xs[i]) for i in ids],device='cuda'),h.size(1))
   data=index.batch(h,m)
   cm='audio' if mode.startswith('alias') else 'script' if mode=='script' else mode
   c,p,vals=cues(data,m,mode=cm)
   ix=c.tolist();times=p.tolist();scores=vals.tolist();plans=[]
   for ii,t,vv in zip(ix,times,scores):
    plan=[(r,tok[w[i]],z) for i,r,z in zip(ii,t,vv)]
    plans.append([] if mode in ('free','base') else plan)
   l.enable(mode!='base');u=l.merge(a,plans,layout=spec['layout'])
   hyp=fromtape(l.e,wav,u)
   for p0,sel,h0,vs,ts in zip(ids,ix,hyp,scores,times):
    item=dict(id=s[p0]['id'],text=h0['hyp'],raw=h0['raw'],status=h0['status'],candidate=[] if mode in ('base','free') else [labels[w[i]] for i in sel],values=[round(a[-4]*5,3) for a in vs],t=ts)
    if item['id'] in done:continue
    done[item['id']]=item;print(json.dumps(item,ensure_ascii=False),file=f)
   f.flush()
   if j%(8*bs)==0:print('[TEST]',v,label,mode,j,round(time.time()-tic,2),torch.cuda.max_memory_allocated()//1048576)
 with open(path,'x') as f:
  for row in s:print(json.dumps(done[row['id']],ensure_ascii=False),file=f)
 return summary(v,label,mode)
if __name__=='__main__':
 torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.43)
 p=argparse.ArgumentParser();p.add_argument('v');p.add_argument('label');p.add_argument('controls',nargs='+')
 p.add_argument('--batch',type=int,default=20);p.add_argument('--report',action='store_true')
 c=p.parse_args()
 if not c.report:
  l,spec=openlearner(c.v);prefix(l.e);index=Index(Encoder(False),grids=GRIDS)
 for label in c.label.split(','):
  for ctrl in c.controls:
   if c.report:summary(c.v,label,ctrl)
   else:test(l,spec,index,c.v,label,ctrl,c.batch)
