"""Post-opening localization stress. Evaluate robustness to user's endpoint errors."""
from detector import *
import combine
@torch.inference_mode()
def main(part):
 m,_=loadnet();net=loadmetric(1,1400)
 f=data(part+'.alternate')
 gt=np.load(D/(part+'.donor.spans.npy'))
 bg=data('bg');n=len(bg)
 y=prep(m,bg+data(part+'.inputs'))
 z=netproject(net,torch.cat(y)).split(list(map(len,y)))
 q=prep(m,f)
 def vector(a):
  return querybank(net,q,[(min(max(0,l),len(x)-1),min(len(x),max(1,r))) for (l,r),x in zip(a,f)])
 for err,a in [('true',gt),('lag',np.array([[u,u+r-l] for (l,r),x in zip(gt,f) for u in [l+2 if len(x)-r>=2 else max(0,l-2)]])),('wide',np.array([[max(0,l-2),min(len(x),r+2)] for (l,r),x in zip(gt,f)]))]:
  candidates=[a]
  for i,j in [(-2,-2),(-1,-1),(1,1),(2,2),(1,-1),(2,-2),(-1,1),(-2,2)]:
   b=a+[i,j];good=(b[:,1]-b[:,0]>=3)&(b[:,0]>=0)&(b[:,1]<=np.array(list(map(len,f))))
   candidates.append(np.where(good[:,None],b,a))
  signatures=torch.stack([vector(c) for c in candidates])
  h,_,_=spansearch(signatures.flatten(0,1)[None],z,net)
  norm=(h-h[:n].mean(0))/h[:n].std(0).clamp_min(.02)
  s=norm.reshape(len(z),len(candidates),len(f))
  for name,b in [('point',s[:,0]),('peak',s.amax(1)),('stable',s.topk(3,dim=1).values.mean(1))]:
   out=((b[n:]-b[:n].mean(0))/b[:n].std(0).clamp_min(.02)).cpu().numpy()
   np.save(D/(part+'.'+err+name+'.npy'),out)
def evaluate():
 report={}
 for err in ['true','lag','wide']:
  for k in ['point','peak','stable']:
   name=err+k
   v=np.load(D/('dev.'+name+'.npy'))
   y,_=combine.truth('dev')
   th=combine.score.recommend(y,v.astype(float))['0.01']
   u=np.load(D/('lock.'+name+'.npy')).astype(float)
   yt,_=combine.truth('lock')
   r=combine.score.ranks(yt,u);p=combine.score.basic(yt,u>=th)
   print(name,round(r['mAP'],4),round(r['microAP'],4),p['hits'],p['FP'])
   report[name]=dict(ap=r['mAP'],pooled=r['microAP'],threshold=th,**p)
 (D/'tolerance.json').write_text(json.dumps(report,indent=2))
torch.set_num_threads(2)
for part in ['dev','lock']:main(part)
evaluate()
