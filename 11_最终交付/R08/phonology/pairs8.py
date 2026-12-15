"""Within-utterance contrasts in clean training only. All per-record vectors stay on the instance."""
from inventory8 import *
import math,unicodedata
import torch,numpy as np
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
from torch.nn import functional as F
sys.path.insert(0,str(R/'core'))
sys.path.insert(0,str(R/'rival/pitch8'))
from cache8 import viterbi,engine
from listener8 import Speech
from tones8 import wave
LOCK='01c67193170490947f3dd73295838f7c20647e50a2731b25784e20bbf125c392'
DATA=HERE/'private8.npz'
WORDS=['看想说试讲问玩聊听吃谈打走坐摸尝查学帮买等','妈爸哥姐弟妹奶爷姑婶叔伯婆姨舅','慢好刚偷往渐常轻悄紧早晚默深远久连快平静']
POLAR=set('是有会能要好可行想去吃看来知用喜对够敢买爱能需要愿懂行做得肯该')
SEED=803210
def hash_order(*x):
 return hashlib.sha256('|'.join([str(SEED),*map(str,x)]).encode()).digest()
def candidate(r):
 s=r['ref'];xx=unicodedata.normalize('NFKC',r['text']).lower();bag=[]
 if len(s)<6:return
 for n,op in [(2,PAIR),(3,TRIP)]:
  for m in op.finditer(s):
   a=m.group(1);i=m.start();w=s[i:i+n]
   if not interior(s,m,n) or s.count(w)!=1 or xx.count(w)!=1:continue
   if n==2:
    try:k=next(j for j,v in enumerate(WORDS) if a in v)
    except StopIteration:continue
   else:
    if m.group(2)=='一' and a in WORDS[0]:k=3
    elif m.group(2) in '不没' and a in POLAR:k=4
    else:continue
   bag.append((int(n>2),hash_order(r['id'],i),k,i,n))
 if bag:return min(bag)[2:]
def good(path,i,n):
 j=i+n-1
 dif=np.diff(path[i-1:j+2])
 if not np.all((dif>=1)&(dif<=7)):return False
 return (2<=path[j]-path[i]<=6) if n==2 else (3<=path[j]-path[i]<=10)
def match(r,p,i,n):
 s=r['ref'];xx=unicodedata.normalize('NFKC',r['text']).lower()
 def dims(j):
  return np.array([p[j+n-1]-p[j],p[j]-p[j-1],p[j+n]-p[j+n-1]],float)
 d=dims(i);options=[]
 for j in range(1,len(p)-n):
  if abs(i-j)<n or not good(p,j,n):continue
  v=s[j:j+n]
  if not re.fullmatch('[一-鿿]+',v) or v[0]==v[-1] or s[i] in v or v not in xx:continue
  if s[j-1]==v[0] or s[j+n]==v[-1]:continue
  err=np.abs(dims(j)-d)
  val=err[0]+.28*err[1:].sum()+.65*abs(j-i)/len(s)
  options.append((val,hash_order(r['id'],j),j))
 if options:return min(options)[-1]
def forced(raw,z,w,b,idx):
 y=np.array([idx[c] for c in raw])
 assert y.min()>0
 labels=np.zeros(len(y)*2+1,dtype=np.int64);labels[1::2]=y
 em=F.linear(z.float(),w[labels],b[labels]).numpy()
 return viterbi(em,y)
def peaks(t,lo,hi,n):
 # A second anchor estimated from two local RMS maxima in the outer interval.
 if n!=2:return
 a=max(2,int(math.ceil(100*lo)));b=min(len(t)-2,int(100*hi)+1)
 y=np.convolve(t[:,3],[.12,.24,.28,.24,.12],mode='same')
 cc=[j for j in range(a,b) if y[j]>y[j-1] and y[j]>=y[j+1] and y[j]>1e-4]
 pairs=[]
 for j in cc:
  for k in cc:
   if not 13<=k-j<=45:continue
   mn=min(y[j],y[k]);mx=max(y[j],y[k]);valley=y[j:k+1].min()
   if mn<.12*mx or valley>.98*mn:continue
   pairs.append((math.log(mn)+math.log(mx)-.45*valley/mn,j,k))
 if not pairs:return
 _,j,k=max(pairs)
 return np.asarray([j/100.,k/100.])
def measure(t,centers,col=0):
 if centers is None:return np.full((2,18),np.nan)
 out=[]
 for cs in centers:
  at=round(cs*100)
  if at<6 or at+6>=len(t):
   out.append(np.full(18,np.nan));continue
  a=t[at-6:at+7];x=a[:,col];good=np.flatnonzero(np.isfinite(x));pos=np.arange(0,13,2)
  f=np.full(7,np.nan)
  if len(good)>=5 and np.ptp(good)>=4:
   f=np.interp(pos,good,x[good])
  e=20*np.log10(np.maximum(a[:,3],1.e-6))
  out.append(np.r_[f,e[pos],np.median(e),len(good)/13.,np.median(a[:,2]),cs])
 return np.asarray(out)
def derive(t,p,i,n):
 j=i+n-1
 c=np.asarray([p[i],p[j]])/13.
 w=np.asarray([(p[i+1]-p[i-1])/26.,(p[j+1]-p[j-1])/26.])
 peak=peaks(t,(p[i-1]+p[i])/26.,(p[j]+p[j+1])/26.,n)
 q=[measure(t,c),measure(t,c,1),measure(t,c-.04),measure(t,c+.04),measure(t,peak)]
 return w,np.stack(q)
def blanks():
 return np.full(2,np.nan),np.full((5,2,18),np.nan)
def load(f):return torch.load(f,mmap=True,map_location='cpu',weights_only=True)
def local_head(model,x):
 # Center-only ablation in the small adapter. Upstream features still contain context.
 out=model(x[:,None,:],torch.ones((len(x),1),dtype=torch.bool))
 return out[:,0]
@torch.inference_mode()
def main():
 assert not DATA.exists() and digest(HERE/'design8.md')==LOCK
 assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and torch.get_num_threads()<=2
 tic=time.monotonic();g=raw();people={k:i for i,k in enumerate(sorted({s['group'] for s in g}))}
 scripts={k:i for i,k in enumerate(sorted({s['ref'] for s in g}))}
 assert len(people)<=93
 z=load(C/'h8.hearB.augment.pt');cfg=load(HEAR)
 assert z['digest']==HSHA and z['ids']==[r['id'] for r in g]
 h=z['h'].split(z['lens'])
 idx={c:k for k,c in enumerate(cfg['chars'])}
 w,b=[cfg['head'][k] for k in ('weight','bias')]
 m=Speech(**cfg['cfg']).eval();m.load_state_dict(cfg['net'])
 counts=defaultdict(Counter);mx=Counter();measurements=[];hidden=[];rawtap=[];infos=[];widths=[];audits=[]
 shards=[]
 for j in range(0,len(g),512):
  rows=g[j:j+512];items=[(i,candidate(r)) for i,r in enumerate(rows)]
  items=[(i,entry) for i,entry in items if entry is not None]
  if not items:continue
  f=C/f'native.augment.{j}.pt'
  shard=load(f)
  assert shard['source']=='Qwen3-ASR-1.7B' and shard['ids']==[r['id'] for r in rows] and shard['lengths']==z['lens'][j:j+len(rows)]
  q=shard['x'].split(shard['lengths']);shards.append(j)
  for offset,(k,i,n) in items:
   a=j+offset;r=rows[offset];s=r['ref'];c=counts[k];c['manuscript']+=1
   p=forced(s,h[a],w,b,idx)
   if p is None or not good(p,i,n):continue
   c['aligned']+=1
   other=match(r,p,i,n)
   y=engine.read_audio(r['audio'])
   assert np.isfinite(y).all() and abs(len(y)/16000.-r['sec'])<.001
   tr=wave(y)
   if other is not None:c['matched']+=1
   wds=[];meas=[];ht=[];st=[]
   for base in [i,other]:
    width,u=derive(tr,p,base,n) if base is not None else blanks()
    wds.append(width);meas.append(u)
    pts=[p[base],p[base+n-1]] if base is not None else [0,0]
    for x,acc in [(h[a],ht),(q[offset],st)]:
     acc.append((x[pts[0]].float()-x[pts[1]].float()).numpy())
    if base==i:
     a1,a2=pts
     gap=a2-a1
    else:othergap=pts[1]-pts[0]
   meas=np.stack(meas)
   if np.isfinite(meas[0,0,:,:7]).all():c['voiced']+=1
   if np.isfinite(meas[:,0,:,:7]).all():c['both']+=1
   if len(audits)<40:
    x=q[offset].float()/16.
    y0=m(x[None],torch.ones(1,len(x),dtype=torch.bool))[0]
    audits.append(float(F.cosine_similarity(y0,h[a].float()).mean()))
   infos.append([k,people[r['group']],ord(s[i]),scripts[s],n,gap,othergap,other is not None,
                i/len(p),other/len(p) if other is not None else -1])
   measurements.append(meas);widths.append(wds);hidden.append(ht)
   rawtap.append(np.stack([q[offset][[p[u],p[u+n-1]]].numpy() if u is not None else np.zeros((2,6144),np.int8) for u in [i,other]]))
  if j%4096==0:print('[PROGRESS]',j,len(infos),round(time.monotonic()-tic,2))
  del q,shard
 x=torch.from_numpy(np.stack(rawtap)).float()/16.
 iso=torch.cat([local_head(m,v) for v in x.reshape(-1,6144).split(256)]).reshape(*x.shape[:-1],-1)
 rawdelta=x[:,:,0]-x[:,:,1];isodelta=iso[:,:,0]-iso[:,:,1]
 hidden=np.stack(hidden).astype('f')
 arrays=dict(info=np.asarray(infos),meas=np.stack(measurements).astype('f'),width=np.stack(widths).astype('f'),
        head=hidden,center=isodelta.numpy(),taps=rawdelta.numpy().astype('f2'))
 assert arrays['meas'].shape==(len(infos),2,5,2,18)
 assert np.isfinite(arrays['head']).all() and np.isfinite(arrays['taps']).all()
 assert min(audits)>.955
 with (DATA.with_suffix('.tmp')).open('xb') as f:np.savez(f,**arrays)
 DATA.with_suffix('.tmp').replace(DATA)
 src={p.name:digest(p) for p in [HERE/'inventory8.py',Path(__file__),R/'core/cache8.py',R/'core/listener8.py',R/'rival/pitch8/tones8.py']}
 body=dict(pre=LOCK,script=src,n=len(infos),people=len(people),j=len(shards),cuts=dict(counts),primary=ASHA,head=HSHA,
    file=digest(DATA),columns=list(arrays),trials=len(audits),cos_min=min(audits),cos_mean=float(np.mean(audits)),seed=SEED)
 print('[RESULT]',body['cuts'],body['cos_mean'],round(time.monotonic()-tic,2))
 commit('scope.json',body)
if __name__=='__main__':main()

