"""Manual second opinion, never changes any decisions or scores."""
from prefix import *
@torch.inference_mode()
def addcheck(finder,x,result,wave,ref):
 parts=[z for z in result['segments'] if any(n.get('reference_id') for n in z['notes'])]
 if not parts:return
 qs=encode(finder.w,[wave])
 if 'span' in ref:a,b=ref['span']
 else:
  energy=np.sqrt(np.mean(np.pad(wave,(0,-len(wave)%320)).reshape(-1,320)**2,axis=1))
  active=np.flatnonzero(energy>=energy.max()*.12)
  a,b=active[0]/50,(active[-1]+1)/50
 lo=min(len(qs[0])-1,round(a*13));hi=max(lo+1,min(len(qs[0]),round(b*13)))
 for j in range(0,len(parts),12):
  group=parts[j:j+12]
  waves=[x[round(z['start']*16000):round(z['end']*16000)] for z in group]
  xs=encode(finder.w,[np.pad(t,(0,max(0,4800-len(t)))) for t in waves])
  _,loc=match(qs,[(lo,hi)],xs,[])
  for z,(l,r) in zip(group,loc[:,2,0]):
   u=z['start']+float(l)/13;v=z['start']+float(r+1)/13
   notes=[n for n in z['notes'] if n.get('reference_id')]
   if any(abs(n['start']+n['end']-u-v)<2 for n in notes):continue
   a,b=round(max(z['start'],u-.48),3),round(min(z['end'],v+.48),3)
   if a<b:notes[0]['alternative']=dict(start=a,end=b)
