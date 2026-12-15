"""Fixed, balanced CPU single-registration rerun of 80 training tuples. No GPU."""
from pccpu8 import *
from pcscore8 import ready
def frames(x):return round(x*16000/13)
def clips(g,p,r):
 result=[];cut=[]
 for j,i,l,t in r['pos']:
  wav,sr=sf.read(g[j]['audio'],dtype='float32',always_2d=True)
  assert sr==16000 and wav.shape[1]==1 and np.isfinite(wav).all()
  assert hashlib.sha256(str((sr,wav.shape)).encode()+wav.tobytes()).hexdigest()==g[j]['sha']
  result.append(wav[frames(l):frames(t),0].copy())
  cut.append(frames(.5*(p[j][i]+p[j][i+1]))-frames(l))
 if len(result)==4:
  z=np.linspace(0.,1.,160,dtype=np.float32)
  for a,b in [(0,1),(1,0),(2,3),(3,2)]:
   x,y=result[a],result[b];l,t=cut[a],cut[b]
   u=x[l-80:l+80]*(1-z)+y[t-80:t+80]*z
   result.append(np.r_[x[:l-80],u,y[t+80:]])
 return result
def prep():
 no_cuda()
 q=ready();g,_=train();p=pos()
 f=np.load(D/'private_isolated.npz',allow_pickle=False)
 assert str(f['sig'])=='ce3fb033a85949aeb93cca8f2c60807a993ec245228f28e10a810002bb3c905f'
 tape=f['tape']
 selected=set()
 for kind in ['lex','triplet']:
  for first in [False,True]:
   cand=[j for j,r in enumerate(q) if r['kind']==kind and (r['k']==0)==first]
   selected.update(sorted(cand,key=lambda x:horder('single8',x))[:20])
 assert len(selected)==80
 rawhash=hashlib.sha256()
 ids=[];waves=[];starts=[];ix=0
 for j,r in enumerate(q):
  if j in selected:starts.append(len(ids))
  for wave in clips(g,p,r):
   assert len(wave)==tape[ix,0]
   rawhash.update(wave.tobytes())
   if j in selected:
    ids.append(ix);waves.append(wave)
   ix+=1
 assert ix==5882 and len(ids)==560 and rawhash.hexdigest()==str(f['sig'])
 return waves,np.array(ids),np.array(starts),np.array(sorted(selected)),tape
def encode(m,b,p,x,t,maxwidth=0,keep=0):
 from listener8 import quantize
 from terms8 import resample
 args=dict(sampling_rate=16000,return_attention_mask=True,padding='longest',return_tensors='pt',truncation=False)
 batch=p([x,np.zeros(maxwidth,dtype=np.float32)] if maxwidth else [x],**args)
 length=batch.attention_mask.sum(1).long()[:1];n=int(length[0])
 assert n==min((len(x)+159)//160,(maxwidth or len(x))//160)
 if keep:
  assert keep<=n<=keep+1
  n=keep;length[0]=keep
 y=[]
 hooks=[m.layers[k-1].register_forward_hook(lambda _,args,out:y.append(out[0])) for k in (8,12,16,22)]
 try:last=m(batch.input_features[0,:,:n].float(),feature_lens=length).last_hidden_state
 finally:
  for hook in hooks:hook.remove()
 assert len(y)==4
 q=quantize(torch.cat(y+[last],1)).float()/16.
 assert q.shape==(n//100*13+(n%100+7)//8,6144)
 out=b(q[None],torch.ones(1,len(q),dtype=torch.bool))[0].half().float()
 start=min(len(out)-1,int(t[1]*13/16000));end=max(start+1,round(t[2]*13/16000))
 return torch.stack((resample(out,16),resample(out[start:end],16))).half(),n
@torch.inference_mode()
def run():
 no_cuda();tic=time.monotonic()
 wav,ids,starts,selected,tape=prep()
 print('[PLAN]',len(wav),len(selected),round(time.monotonic()-tic,2))
 m,b,p,sig=init()
 assert sig==json.loads((D/'cpu8.json').read_text())['encoder']
 solo=[];alternate=[];lens=[];padding=[];exact=[];widths=[]
 for k,(ix,x) in enumerate(zip(ids,wav)):
  u,n=encode(m,b,p,x,tape[ix]);solo.append(u);lens.append(n)
  if k in starts:
   j=(ix//48)*48
   width=int(tape[j:j+48,0].max())
   v,n2=encode(m,b,p,x,tape[ix],width)
   assert n<=n2<=n+1 and len(x)<=width
   fixed=v if n==n2 else encode(m,b,p,x,tape[ix],width,n)[0]
   alternate.append(fixed);padding.append(width-len(x))
   exact.append(v);widths.append(n2)
  if k%80==0:print('[CPU]',k,round(time.monotonic()-tic,2),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024)
 arr=dict(solo=torch.stack(solo).numpy(),padded=torch.stack(alternate).numpy(),ids=ids,
  starts=starts,selected=selected,lens=np.array(lens),padding=np.array(padding),
  effective=torch.stack(exact).numpy(),effective_n=np.array(widths))
 assert arr['solo'].shape==(560,2,16,384) and arr['padded'].shape==(80,2,16,384)
 assert all(np.isfinite(v).all() for v in arr.values())
 markwrite('private_single.npz',arr)
 print('[DONE]',round(time.monotonic()-tic,2),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024)
if __name__=='__main__':run()
