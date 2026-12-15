"""Make one real cropped support per designated term. Only enrollment sources, never queries."""
from tapes8 import *
import io,soundfile as sf
def charpath(h,clf,ref,idx):
 y=np.array([idx.get(c,-1) for c in ref]);lab=np.zeros(2*len(y)+1,np.int64);lab[1::2]=y
 logits=clf(h.float()).float()
 score=logits.index_select(1,torch.tensor(lab.clip(0),device=h.device)).cpu().numpy()
 if min(y)<0:score[:,lab<0]=logits[:,1:].amax(-1).cpu().numpy()[:,None]
 p=viterbi(score,y)
 return p
def bounds8(p,a,b,n):
 # Midpoint of consecutive character emissions; cap at 2.5 frames to limit neighboring material.
 u,v=p[a],p[b-1]
 start=max(0,u-2.5,(p[a-1]+u)/2 if a else 0)
 end=min(n,v+3,(p[b]+v)/2+.65 if b<len(p) else n)
 if end-start<3.4:
  mid=(start+end)/2;start=max(0,mid-1.86);end=min(n,start+3.72);start=max(0,end-3.72)
 return start,end
def assure(p,v):
 if p.exists():
  if p.read_bytes()!=v:raise ValueError('refusing to change '+str(p))
 else:
  with open(p,'xb') as f:f.write(v)
def write(p,rows):
 assure(p,''.join(json.dumps(r,sort_keys=True,ensure_ascii=False)+'\n' for r in rows).encode())
@torch.inference_mode()
def build():
 torch.set_num_threads(2)
 data=R/'panel/cut.source.jsonl'
 assert digest(data)=='d830f622f0056e3d5885b376194234cb7b7838e16d404434bb7f7b65d3425294'
 sources=rows(data);assert len(sources)==len({v['word'] for v in sources})==96
 folder=R/'seeds';folder.mkdir(mode=0o700,exist_ok=True)
 e=engine.Engine(Q);net,clf,chars=getctc('hearA');idx={c:k for k,c in enumerate(chars)}
 out=[];info=[]
 for z in sources:
  x=engine.read_audio(z['audio']);a,b=z['a'],z['b']
  assert z['ref'][a:b]==z['word'] and 0<=a<b<=len(z['ref'])
  y=encode(e.w,[x])[0];q=q8(y.cuda());xx,m=padint([q])
  with torch.autocast('cuda',dtype=torch.bfloat16):h=net(xx,m)[0]
  pos=charpath(h,clf,z['ref'],idx)
  if not pos:raise RuntimeError('alignment failed')
  u,v=bounds8(pos,a,b,len(h));left=max(0,int(u*16000/13));right=min(len(x),round(v*16000/13))
  clip=x[left:right]
  if not 3200<=len(clip)<=160000 or engine.silence_or_noise(clip) or np.max(np.abs(clip))<.001:raise RuntimeError('invalid support')
  s,t=nets.wordrange(clip)
  assert t-s>=1280
  fname=hashlib.sha256(z['id'].encode()).hexdigest()[:24]+'.wav'
  path=folder/fname
  buf=io.BytesIO();sf.write(buf,clip,16000,format='WAV',subtype='PCM_16');assure(path,buf.getvalue())
  out.append(dict(id=z['id'],audio=str(path),word=z['word']))
  info.append(dict(id=z['id'],samples=[left,right],axes=[a,b],pos=pos,frames=len(h),sec=len(clip)/16000,unseen=sum(c not in idx for c in z['ref']),sha256=digest(path),source_sha=digest(Path(z['audio'])),base=digest(D/'hearA.pt')))
 p=R/'core/cut.refs.jsonl';write(R/'core/cut.audit.jsonl',info);write(p,out)
 print('[OUTPUT]',p,len(out),'sha256',digest(p),'seconds',np.percentile([r['sec'] for r in info],[0,25,50,75,100]),'oov rows',sum(bool(r['unseen']) for r in info))
if __name__=='__main__':build()

