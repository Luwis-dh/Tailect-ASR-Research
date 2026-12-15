"""Isolate allowed training demonstrations before encoding. No query or ranking data are read."""
import os,sys,time,json,hashlib,math
from pathlib import Path
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
os.umask(0o077)
import torch,numpy as np,soundfile as sf
from torch.nn import functional as F
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
D=Path(__file__).resolve().parent;R=D.parent
sys.path.insert(0,str(R/'core'))
def digest(f):
 with open(f,'rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def check():
 for name,sig in {
  'panel/augment.jsonl':'0bd34b38b7a22a9724d43f3279a258cfa0ba6730aec6b96ec2032b04e174577a',
  'models/hearB.pt':'9c73aee85c6b44f42085162a7f02aa62cdf788f470ff1955ba060b6146b381dc',
  'core/ear8.py':'bd6b7b7e366d79e834db4d5c8842b81cc6eddfdf3fb46ad4f5c7ec1cae95d699',
  'core/listener8.py':'241fc495370220b82ace4a467f94a4aaf1ac2f6f50429ba0f3fcbd01b7117277',
  'core/terms8.py':'08190f1180d1f5f1d03db8630f2991699ad140120251a84e23c0c2dee4a43bba',
  'paircheck/private_pos.npz':'65cfb53b814ce0f00cd8ec66b5825eb069cdc962bf5c19890175fc374ec4f1e3',
  'paircheck/private_plan.json':'9239418235c58d87819197d19621e62de5dc94f8263392bf2a0dab4414067b9f',
  'paircheck/protocol8.md':'64fde2b44d40a7e00e4d4ba15160cf690df722c02145f400568f0eefc2b676c3',
 }.items():assert digest(R/name)==sig,name
def sample(u):return round(u*16000/13)
def splice(x,y):
 a,m=x;b,n=y
 width=80
 assert min(m,n,len(a)-m,len(b)-n)>width
 z=np.linspace(0.,1.,2*width,dtype=np.float32)
 wav=np.r_[a[:m-width],a[m-width:m+width]*(1-z)+b[n-width:n+width]*z,b[n+width:]]
 assert len(wav)==m+len(b)-n and np.isfinite(wav).all()
 return wav
def make():
 check()
 from ear8 import engine,nets
 g=[json.loads(t) for t in (R/'panel/augment.jsonl').open(encoding='utf8')]
 assert len(g)==40670 and all(r['group'] and r['src']=='magic' and r['kind']=='general' for r in g)
 a=np.load(D/'private_pos.npz',allow_pickle=False)['p']
 info=json.loads((D/'private_plan.json').read_text())
 assert len(info)==871
 xs=[];tape=[];words=0;mix=0
 for z in info:
  n=len(z['words']);st=[]
  for i,(j,y,l,r) in enumerate(z['pos']):
   row=g[j];p=row['ref'];w=z['words'][i%n]
   assert p[y:y+len(w)]==w
   raw,rate=sf.read(row['audio'],dtype='float32',always_2d=True)
   assert rate==16000 and raw.shape[1]==1 and np.isfinite(raw).all()
   assert hashlib.sha256(str((rate,raw.shape)).encode()+raw.tobytes()).hexdigest()==row['sha']
   part=raw[sample(l):sample(r),0].copy()
   assert len(part)>1600
   boundary=sample((int(a[j,y])+int(a[j,y+1]))*.5)-sample(l)
   xs.append(part);words+=1
   st.append((part,boundary))
  if z['kind']=='lex':
   assert n==2 and len(st)==4
   for u,v in ((0,1),(1,0),(2,3),(3,2)):
    xs.append(splice(st[u],st[v]));mix+=1
 assert words==4570 and mix==1312
 for clip in xs:
  a,b=nets.wordrange(clip)
  valid=3200<=len(clip)<=160000 and not engine.silence_or_noise(clip) and b-a>=1280 and np.max(np.abs(clip))>=.001
  tape.append((len(clip),int(a),int(b),int(valid)))
 tape=np.array(tape,dtype=np.int32)
 print('[CHECK]',words,mix,'duration',np.percentile(tape[:,0],[0,10,50,90,100]),'accepted',int(tape[:,3].sum()))
 rawhash=hashlib.sha256()
 for clip in xs:rawhash.update(clip.tobytes())
 return xs,tape,rawhash.hexdigest()
@torch.inference_mode()
def run(mode):
 tic=time.monotonic()
 xs,tape,sig=make()
 print('[INPUT]',sig,len(xs),round(time.monotonic()-tic,2))
 if mode=='check':
  assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
  return
 assert mode=='gpu' and torch.cuda.is_available()
 torch.cuda.set_per_process_memory_fraction(.32)
 f=D/'private_isolated.npz'
 if f.is_file():
  saved=np.load(f,allow_pickle=False)
  assert str(saved['sig'])==sig and np.array_equal(saved['tape'],tape)
  print('[KEEP]',digest(f));return
 from ear8 import Encoder,encode8
 from listener8 import padint
 from terms8 import resample
 e=Encoder();pieces=[]
 for j in range(0,len(xs),48):
  vals=encode8(e.w,xs[j:j+48]);x,m=padint(vals)
  with torch.autocast('cuda',dtype=torch.bfloat16):h=e.hear(x,m)
  h=h.half().cpu()
  out=[]
  for k,t in enumerate(vals):
   n=len(t);y=h[k,:n];a,b=tape[j+k,1:3]
   l=min(n-1,int(a*13/16000));r=min(n,max(l+1,round(b*13/16000)))
   out.append(torch.stack((resample(y,16),resample(y[l:r],16))))
  pieces.append(torch.stack(out))
  if j%960==0:print('[PROGRESS]',j,round(time.monotonic()-tic,2),torch.cuda.max_memory_allocated()//1048576)
 u=torch.cat(pieces)
 assert u.shape==(len(tape),2,16,384) and torch.isfinite(u).all()
 trial=[]
 for j in [0,1,2,3,24,48,151,1536,3000,len(xs)-1]:
  y=e.frame(xs[j])
  trial.append(float(F.cosine_similarity(resample(y.float(),16).cpu(),u[j,0].float()).mean()))
 print('[SINGLE-COS]',min(trial),np.mean(trial))
 tmp=f.with_suffix('.partial')
 with tmp.open('xb') as s:np.savez(s,h=u.numpy(),sig=sig,tape=tape,cos=trial)
 tmp.replace(f)
 print('[OUTPUT]',f.name,digest(f),f.stat().st_size)
 print('[DONE]',round(time.monotonic()-tic,2),torch.cuda.max_memory_allocated()//1048576)
if __name__=='__main__':run(sys.argv[1])

