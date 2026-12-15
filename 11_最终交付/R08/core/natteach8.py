"""Use pre-selected NONCALL support recordings only. No query or phone transcript input.
The independent natural panel designer supplies a manifest digest before cropping.
"""
from crop8 import *
import os,sys,traceback
from banks8 import source,Teacher,make
N=R/'natural/private'
PROVIDERS={'natural':'donor.jsonl','scarce':'scarce.jsonl'}
def wave(x,left,right):
 y=x[left:right]
 if not 3200<=len(y)<=160000 or engine.silence_or_noise(y) or np.max(np.abs(y))<.001:return None
 a,b=nets.wordrange(y)
 if b-a<1280:return None
 buf=io.BytesIO();sf.write(buf,y,16000,format='WAV',subtype='PCM_16')
 return buf.getvalue()
@torch.inference_mode()
def crop(panel,sig):
 assert panel in PROVIDERS
 source_file=N/PROVIDERS[panel]
 assert digest(source_file)==sig
 data=rows(source_file)
 assert 5<=len(data)<=128 and len(data)==len({v['word'] for v in data})==len({v['id'] for v in data})
 assert all(set(t)==set(('id','word','a','b','audio','ref')) for t in data)
 folder=N/(panel+'.support');folder.mkdir(exist_ok=True,mode=0o700)
 e=engine.Engine(Q);net,clf,chars=getctc('hearA');idx={c:k for k,c in enumerate(chars)}
 model=digest(D/'hearA.pt');out=[];infos=[];bad=[]
 for z in data:
  x=engine.read_audio(z['audio']);a,b=z['a'],z['b'];ref=z['ref']
  assert 0<=a<b<=len(ref) and ref[a:b]==z['word']
  y=encode(e.w,[x])[0];q=q8(y.cuda());xx,m=padint([q])
  with torch.autocast('cuda',dtype=torch.bfloat16):h=net(xx,m)[0]
  pos=charpath(h,clf,ref,idx)
  if not pos:
   bad.append(z['id']);continue
  u,v=bounds8(pos,a,b,len(h))
  # A failed technical validation permits a fixed, small one-frame extension only.
  for margin in (0,1,2):
   left=max(0,int((u-margin)*16000/13));right=min(len(x),round((v+margin)*16000/13))
   audio=wave(x,left,right)
   if audio is not None:break
  if audio is None:
   bad.append(z['id']);continue
  p=folder/(hashlib.sha256(str(z['id']).encode()).hexdigest()[:24]+'.wav')
  assure(p,audio)
  out.append(dict(id=z['id'],word=z['word'],audio=str(p)))
  infos.append(dict(id=z['id'],samples=[left,right],margin=margin,axes=[a,b],frames=len(h),
       unseen=sum(c not in idx for c in ref),sha=digest(p),origin=digest(Path(z['audio'])),base=model))
 if bad:
  write(N/(panel+'.rejected.jsonl'),[dict(id=v) for v in bad])
  raise ValueError('alignment failure')
 write(source(panel),out);write(N/(panel+'.audit.jsonl'),infos)
 print('[NONCALL TEMPLATES]',panel,len(out),digest(source(panel)))
def work(panel,sig):
 os.umask(0o077);torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.46)
 crop(panel,sig)
 torch.cuda.empty_cache()
 make(Teacher(),panel)
if __name__=='__main__':
 try:work(*sys.argv[1:])
 except Exception as e:
  print('[ERROR]',type(e).__name__,[(Path(f.filename).name,f.lineno) for f in traceback.extract_tb(e.__traceback__)])
  sys.exit(1)

