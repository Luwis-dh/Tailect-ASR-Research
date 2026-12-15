"""Audio-only transfer panel. Identify each registration only by its opaque id."""
from crop8 import *
HASH={'wideA':'1165bcb93600cd35959cd930073cc4854e7da22682f5b86b1c0a3d5103ebe121','wideB':'12eb26a1a1d8d4243fbbc2e605c414de483cdc85247ed1a135999d6c393f103d'}
@torch.inference_mode()
def build():
 torch.set_num_threads(2)
 folder=R/'wide';folder.mkdir(mode=0o700,exist_ok=True)
 e=engine.Engine(Q);net,clf,chars=getctc('hearA');idx={c:k for k,c in enumerate(chars)}
 model=digest(D/'hearA.pt')
 for part,v in HASH.items():
  data=R/'panel'/f'{part}.source.jsonl';assert digest(data)==v
  rs=rows(data);out=[];info=[]
  for z in rs:
   x=engine.read_audio(z['audio']);a,b=z['a'],z['b'];ref=z['ref']
   assert ref[a:b]==z['word']
   u=encode(e.w,[x])[0];q=q8(u.cuda());xx,m=padint([q])
   with torch.autocast('cuda',dtype=torch.bfloat16):h=net(xx,m)[0]
   pos=charpath(h,clf,ref,idx)
   if not pos:raise RuntimeError('alignment failed for '+z['id'])
   if ref==z['word']:left,right=0,len(x)
   else:
    l,r=bounds8(pos,a,b,len(h))
    left=max(0,int(l*16000/13));right=min(len(x),round(r*16000/13))
   y=x[left:right]
   if len(y)<3200 or len(y)>160000 or engine.silence_or_noise(y) or np.max(np.abs(y))<.001:
    raise RuntimeError('invalid support '+z['id'])
   s,t=nets.wordrange(y)
   if t-s<1280:raise RuntimeError('short active '+z['id'])
   fname=hashlib.sha256(z['id'].encode()).hexdigest()[:24]+'.wav';path=folder/fname
   buf=io.BytesIO();sf.write(buf,y,16000,format='WAV',subtype='PCM_16');assure(path,buf.getvalue())
   out.append(dict(id=z['id'],audio=str(path)))
   info.append(dict(id=z['id'],samples=[left,right],axes=[a,b],pos=pos,frames=len(h),sec=len(y)/16000,unseen=sum(c not in idx for c in ref),sha256=digest(path),source_sha=digest(Path(z['audio'])),base=model))
  p=R/'core'/f'{part}.refs.jsonl';write(R/'core'/f'{part}.audit.jsonl',info);write(p,out)
  print('[SAVE]',part,len(out),digest(p),'seconds',np.percentile([r['sec'] for r in info],[0,25,50,75,100]))
if __name__=='__main__':build()
