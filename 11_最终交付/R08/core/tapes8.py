"""Fresh CTC tapes, time stamps for weak episodic training. No panel targets are used to extract features."""
from trainctc8 import *
def pathway(name,part):return C/f'h8.{name}.{part}.pt'
def geth(name,part):
 z=load(pathway(name,part),mmap=True)
 assert z['digest']==digest(D/(name+'.pt')) and z['ids']==[v['id'] for v in getpart(part)]
 return list(z['h'].split(z['lens']))
def getfit(name):
 state=load(D/(name+'.pt'));g,ix=select(state['parts'])
 assert linesha(z['id'] for z in g)==state['ids_sha']
 return state,g,ix
def fitdata(name):
 state,g,ix=getfit(name);xs=[]
 for part,sel in ix:
  a=geth(name,part);xs.extend(a[i] for i in sel)
 return g,xs
def span(y,x):
 a,b=nets.wordrange(y);s=min(len(x)-1,int(a*13/16000));end=min(len(x),max(s+1,round(b*13/16000)))
 return s,end
def cut(x,row):
 y=engine.read_audio(row['audio']);s,e=span(y,x)
 return x[s:e]
def bank8(name,also=False):
 lookup={r['ref']:i for i,r in enumerate(getpart('learn')) if r['kind']=='word'}
 d=getpart('learn');x=geth(name,'learn')
 clips={w:cut(x[lookup[w]],d[lookup[w]]) for w in sorted(MASK)}
 if also:
  p='coldref'
  for row,a in zip(getpart(p),geth(name,p),strict=True):clips[row['word']]=cut(a,row)
 return clips
@torch.no_grad()
def getctc(name,device='cuda'):
 state=load(D/(name+'.pt'))
 model=Speech(**state['cfg']);model.load_state_dict(state['net'])
 clf=nn.Linear(model.d,len(state['chars']));clf.load_state_dict(state['head'])
 return model.eval().to(device),clf.eval().to(device),state['chars']
@torch.inference_mode()
def extract(name,parts):
 model,clf,chars=getctc(name);tic=time.time()
 for part in parts:
  p=pathway(name,part)
  s=digest(D/(name+'.pt'))
  if p.exists() and load(p,mmap=True)['digest']==s:continue
  ys=[];ids=[];lens=[]
  for j,group,qpath in qchunks(part):
   u=load(qpath,mmap=True);assert u['ids']==[z['id'] for z in group]
   x=u['x'].cuda().split(u['lengths']);ids+=u['ids'];lens+=u['lengths']
   for k in range(0,len(group),96):
    xx,m=padint(x[k:k+96])
    with torch.autocast('cuda',dtype=torch.bfloat16):h=model(xx,m)
    ys.append(h[m].half().cpu())
  save(dict(h=torch.cat(ys),lens=lens,ids=ids,digest=s),p)
  print('[TAPES]',name,part,len(ids),sum(lens),round(time.time()-tic,2))
def aligner(name):
 start=time.time()
 state,g,ix=getfit(name);_,xs=fitdata(name)
 idx={c:k for k,c in enumerate(state['chars'])};w,b=[state['head'][k] for k in ('weight','bias')]
 data=[];times=[];pairs=defaultdict(list)
 for i,(z,x) in enumerate(zip(g,xs)):
  s=z['ref'];y=np.array([idx[c] for c in s])
  labels=np.zeros(len(s)*2+1,np.int64);labels[1::2]=y
  em=F.linear(x.float(),w[labels],b[labels]).numpy()
  pos=viterbi(em,y)
  data.append(pos)
  if z['kind']=='word':times.append(span(engine.read_audio(z['audio']),x));continue
  times.append(None)
  if not pos:continue
  for n in (1,2,3,4,5):
   for j in range(len(pos)-n+1):
    t=s[j:j+n]
    if not all(0x4e00<=ord(c)<=0x9fff for c in t) or pos[j+n-1]-pos[j]>min(22,n*6):continue
    pairs[t].append((i,j))
 stats=defaultdict(Counter);kept={}
 for word,seq in pairs.items():
  n=len(word)
  if len(seq)<2:continue
  stats[n]['repeat']+=1
  if len({g[i]['ref'] for i,j in seq})<2:continue
  stats[n]['diff_script']+=1
  if len({g[i]['group'] for i,j in seq if g[i]['group']})>=2:stats[n]['diff_group']+=1
  kept[word]=seq
 print('[ALIGN]',name,len(g),sum(x is not None for x in data),sum(len(x) for x in data if x),len(kept),round(time.time()-start,2))
 print('[PAIRS]',{k:dict(v) for k,v in stats.items()})
 save(dict(pos=data,times=times,pairs=kept,digest=digest(D/(name+'.pt')),ids=state['ids_sha']),C/f'a8.{name}.pt')
def anchors(name):
 v=load(C/f'a8.{name}.pt');assert v['digest']==digest(D/(name+'.pt'))
 return v
if __name__=='__main__':
 torch.set_num_threads(2)
 if sys.argv[1]=='align':aligner(sys.argv[2])
 else:extract(sys.argv[1],sys.argv[2:])

