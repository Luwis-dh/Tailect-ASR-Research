"""CPU-only matched preprocessing interventions on the same 560 waveforms. No changed files outside this branch."""
from pcsingle8 import *
@torch.inference_mode()
def replay():
 t0=time.monotonic()
 no_cuda()
 assert digest(D/'private_single.npz')=='fa738b47db352e51cc241fea7e95c164574d220da0bbd1c2124ccffa751bf27b'
 prev=np.load(D/'private_single.npz',allow_pickle=False)
 waves,ids,starts,selected,tape=prep()
 assert np.array_equal(ids,prev['ids']) and np.array_equal(starts,prev['starts']) and np.array_equal(selected,prev['selected'])
 maxlens=np.concatenate([np.repeat(x.max(),len(x)) for x in np.array_split(tape[:,0],range(48,len(tape),48))])
 n=prev['lens'];one=prev['solo'];fixed=prev['padded'];effective=prev['effective']
 original=dict(zip(starts,range(len(starts))))
 m,b,p,sig=init()
 assert sig==json.loads((D/'cpu8.json').read_text())['encoder']
 assert len(original)==80
 out0=np.empty_like(one);out1=np.empty_like(one)
 counts=Counter()
 for j,(ix,x) in enumerate(zip(ids,waves)):
  width=int(maxlens[ix])
  if j in original:
   out0[j]=fixed[original[j]]
   out1[j]=effective[original[j]]
   counts['cached']+=1
  elif width==len(x):
   out0[j]=one[j];out1[j]=one[j]
   counts['identical']+=1
  else:
   u,n2=encode(m,b,p,x,tape[ix],width)
   assert int(n[j])<=n2<=int(n[j])+1
   v=u if int(n[j])==n2 else encode(m,b,p,x,tape[ix],width,int(n[j]))[0]
   out0[j]=v.numpy();out1[j]=u.numpy()
   counts['matched']+=1
  if j%80==0:print('[CPU]',j,round(time.monotonic()-t0,2),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024)
 assert sum(counts.values())==560 and np.isfinite(out0).all() and np.isfinite(out1).all()
 print('[SOURCES]',counts)
 markwrite('private_replay.npz',dict(fixed=out0,effective=out1,ids=ids))
 print('[DONE]',round(time.monotonic()-t0,2),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024)
if __name__=='__main__':replay()
