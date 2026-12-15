"""A falsification test on the legacy padded-batch preprocessing.
Use individual STFT boundaries, exact mel-frame counts and per-utterance log scaling.
The frozen tower still operates on batches. Compare against actual one-by-one enrollment.
Only the designated 94,331 training supports are rebuilt. No questions are changed.
"""
from unitcache8 import Project,trim,torch,np,R,C,D,PCA,SUPPORT,span,resample,load,save,digest,getfit,out,outpath,anchors,synthesize,engine
from ear8 import Encoder,encode8,quantize
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import os,sys,json,shutil,hashlib,time
from pathlib import Path
from torch.nn import functional as F
STAGE=Path('/tmp/tailect-r08-refloor')
COUNT=94331
STRIDE=4096
def check_dir():
 assert STAGE.resolve()==Path('/tmp/tailect-r08-refloor') and not STAGE.is_symlink()
 STAGE.mkdir(mode=0o700,exist_ok=True)
 assert STAGE.stat().st_uid==os.getuid() and not STAGE.stat().st_mode&0o077
 if shutil.disk_usage(STAGE).free<5<<30:raise IOError('leave 5 GiB free')
def mark():
 return dict(total=COUNT,code=digest(Path(__file__)),ctc=digest(D/'hearB.pt'),pca=digest(PCA),
  crop=digest(R/'core/cropset8.py'),speech=digest(R/'core/listener8.py'),ear=digest(R/'core/ear8.py'))
def file(j):return STAGE/('block'+str(j)+'.pt')
def rebatch(p,xs):
 # The last frame is dropped separately for every file. Reflect before padding.
 hop=p.hop_length;fft=p.n_fft
 assert fft==400 and hop==160 and not p.dither
 lens=torch.as_tensor([len(x)//hop for x in xs],dtype=torch.long)
 padded=torch.nn.utils.rnn.pad_sequence([F.pad(torch.as_tensor(x,dtype=torch.float32)[None,:],(fft//2,fft//2),mode='reflect')[0] for x in xs],batch_first=True)
 spec=torch.stft(padded,fft,hop,window=torch.hann_window(fft),center=False,return_complex=True)
 x=spec[...,:-1].abs()**2
 mask=torch.arange(x.shape[-1])[None,:]<lens[:,None]
 y=(torch.as_tensor(p.mel_filters,dtype=torch.float32).T@x).clamp_min_(1.e-10).log10_()
 y.masked_fill_(~mask[:,None,:],-100.)
 y=torch.maximum(y,y.amax(dim=(1,2),keepdim=True)-8.)
 return (y+4.)/4.,mask.long()
def original(p,xs):
 z=p(xs,sampling_rate=16000,return_attention_mask=True,padding='longest',return_tensors='pt',truncation=False)
 return z.input_features,z.attention_mask
def modes(p,xs):
 x,m=original(p,xs);y,n=rebatch(p,xs)
 assert (m>=n).all()
 return {'padded':(x,m),'floor':(x,n),'independent':(y,n)}
@torch.inference_mode()
def batch(w,mel,mask):
 n=mask.sum(1);lens=((n%100+7)//8+n//100*13).tolist()
 t=w.model.thinker;z=[]
 hooks=[t.audio_tower.layers[j-1].register_forward_hook(lambda _,args,out:z.append(out[0])) for j in [8,12,16,22]]
 try:vals=t.get_audio_features(mel.cuda().bfloat16(),mask.cuda())
 finally:
  for hook in hooks:hook.remove()
 data=torch.cat(z+[vals],-1)
 assert data.shape==(sum(lens),6144)
 return quantize(data).split(lens)
@torch.inference_mode()
def derive(p,enc,xs,hidden):
 lengths=list(map(len,hidden))
 hi=p(torch.cat(list(hidden))).split(lengths)
 valid=torch.arange(max(lengths),device='cuda')[None,:]<torch.as_tensor(lengths,device='cuda')[:,None]
 data=torch.nn.utils.rnn.pad_sequence(list(hidden),batch_first=True).bfloat16()/16.
 with torch.autocast('cuda',dtype=torch.bfloat16):h=enc.hear(data,valid)
 v=torch.stack([trim(z[:n],x) for z,n,x in zip(h,lengths,xs,strict=True)]).cpu().half()
 u=torch.stack([trim(z,x) for z,x in zip(hi,xs,strict=True)]).cpu()
 assert v.dtype==torch.float16 and u.dtype==torch.int8
 return v,u
def cosine(a,b):return F.cosine_similarity(a.float().flatten(1),b.float().flatten(1)).numpy()
def describe(v):
 x=np.asarray(v)
 return dict(n=len(x),mean=float(x.mean()),min=float(x.min()),q05_50_95=np.quantile(x,[.05,.5,.95]).tolist())
def records():
 z,g,_=getfit('hearB')
 s=load(outpath('hearB',90000,817),mmap=True)
 d=load(out('hearB'),mmap=True);a=anchors('hearB')['pos']
 assert d['checksum']==s['digest']==digest(D/'hearB.pt') and len(s['plan'])+len(d['supports'])==COUNT
 @lru_cache(maxsize=40)
 def sound(f):return engine.read_audio(f)
 def fetch(i):
  if i>=len(s['plan']):return sound(g[d['supports'][i-len(s['plan'])]]['audio'])
  row=s['plan'][i];y,meta=synthesize(row,i,a[row[0]],g[row[0]],sound)
  assert meta==s['info'][i];return y
 return fetch
@torch.inference_mode()
def examine(ear,project,get):
 rng=np.random.default_rng(87420)
 z={}
 for label,a,b in [('crop',0,90000),('whole',90000,COUNT)]:
  indexes=rng.choice(np.arange(a,b),96,replace=False)
  rows={'padded':[],'floor':[],'independent':[]}
  for j in range(0,96,24):
   xs=[get(int(i)) for i in indexes[j:j+24]]
   fe=ear.w.processor.feature_extractor
   single=[original(fe,[x]) for x in xs]
   alone=[derive(project,ear,[x],encode8(ear.w,[x])) for x in xs]
   yh,yy=[torch.cat(v) for v in zip(*alone)]
   for name,(m,n) in modes(fe,xs).items():
    a0=derive(project,ear,xs,batch(ear.w,m,n))
    c,d=cosine(yh,a0[0]),cosine(yy,a0[1])
    for i,(tg,ma) in enumerate(single):
     length=tg.shape[-1];actual=int(n[i].sum())
     diff=(tg[0]-m[i,:,:length]).abs().max().item()
     change=((actual%100+7)//8+13*(actual//100))-((length%100+7)//8+13*(length//100))
     rows[name].append([actual-length,change,diff,float(c[i]),float(d[i])])
  report={}
  for k,stats in rows.items():
   freq,num,mag,ctc,unit=np.asarray(stats).T
   report[k]=dict(extra_mel=int(np.count_nonzero(freq)),different_tower=int(np.count_nonzero(num)),mel_abs_max=describe(mag),ctc_cos=describe(ctc),unit_cos=describe(unit))
   print('[MATCH]',label,k,report[k]['extra_mel'],report[k]['different_tower'],round(float(mag.max()),6),round(float(ctc.mean()),6),round(float(unit.mean()),6))
  assert report['independent']['extra_mel']==0 and report['independent']['mel_abs_max']['q05_50_95'][-1]<.0001
  z[label]=report
 return z
@torch.inference_mode()
def build(phase):
 os.umask(0o077);torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.41)
 check_dir();spec=mark();start=time.monotonic()
 e=Encoder();p=Project();get=records();report=examine(e,p,get)
 if phase=='smoke':return
 assert phase=='train'
 sums=[];total=0;new=0
 with ThreadPoolExecutor(4) as pool:
  for j in range(0,COUNT,STRIDE):
   check_dir();dst=file(j)
   if not dst.exists():
    waves=list(pool.map(get,range(j,min(COUNT,j+STRIDE))))
    pieces=[];diff=0
    for i in range(0,len(waves),56):
     xs=waves[i:i+56];m,n=rebatch(e.w.processor.feature_extractor,xs)
     old=np.array([min((len(x)+159)//160,max(map(len,xs))//160) for x in xs])
     diff+=int(np.sum(old!=n.sum(1).numpy()))
     pieces.append(derive(p,e,xs,batch(e.w,m,n)))
    h,u=[torch.cat(q) for q in zip(*pieces)]
    assert len(h)==len(u)==len(waves)
    save(dict(h=h,u=u,seq=j,spec=spec,available=diff),dst)
   v=load(dst,mmap=True);assert v['spec']==spec and v['seq']==j
   total+=len(v['u']);new+=v['available'];sums.append(digest(dst))
   print('[FLOOR]',j,total,new,round(time.monotonic()-start,1),torch.cuda.max_memory_allocated()//1048576)
 assert total==COUNT
 f=R/'logs/floorrefs8.json'
 text=json.dumps(dict(mark=spec,check=report,total=total,expected_extra_with_these_batches=new,sha256=sums),sort_keys=True,indent=1,allow_nan=False)
 if f.exists():assert json.loads(f.read_text())['sha256']==sums
 else:f.write_text(text)
 print('[TESTED]',total,digest(f))
if __name__=='__main__':build(sys.argv[1])

