"""Development-only sound retrieval metrics. Historical R06/07 scripts, raw literal labels; never new R08 panels."""
from episode8 import *
from sklearn.metrics import average_precision_score
import statistics
def summary(a,y):
 assert y.ndim==2 and y.shape==a.shape
 good=y.sum(0)>0
 rank=(-a).argsort(axis=1).argsort(axis=1)[y]+1
 flat=a.ravel();gold=y.ravel();ids=(-flat).argsort(kind='stable')
 true=gold[ids].cumsum();precision=true/np.arange(1,len(true)+1)
 recall=true/max(1,gold.sum())
 ap=float(np.sum(precision[gold[ids]])/max(1,gold.sum()))
 per=[average_precision_score(y[:,j],a[:,j]) for j in np.where(good)[0]]
 scores=dict(N=len(y),words=len(per),event=int(y.sum()),hit1=int((rank<=1).sum()),hit5=int((rank<=5).sum()),ap=round(ap,4),macro=round(float(np.mean(per)),4))
 scores['p75']=int(max(np.r_[0,true[precision>=.75]]));scores['p90']=int(max(np.r_[0,true[precision>=.90]]))
 scores['bestF1']=round(float((2*precision*recall/(precision+recall+1e-9)).max()),4)
 return scores
def oldset(parts,words):
 gold=[]
 for p in parts:gold.extend(old_gold(p))
 y=np.array([[w in z['ref'] for w in words] for z in gold],bool)
 return gold,y
def values(name,parts,extra,mode='pair',saveframe=False):
 base,model=tracker(name);b=bank8(base,extra)
 words=sorted(b);keys=torch.stack([resample(b[w]) for w in words]).cuda().float()
 if mode=='pair':k=model.key(keys)
 else:k=F.normalize(keys.mean(1),dim=-1)
 train=fitdata(base)
 ids=[i for i,r in enumerate(train[0]) if r['kind'] not in ('word','yubao','phone')];random.Random(845).shuffle(ids)
 bg=[train[1][i] for i in ids[:810]]
 def compute(xs,part):
  out=[];times=[];frames=[]
  for j in range(0,len(xs),48):
   x=xs[j:j+48]
   h=nn.utils.rnn.pad_sequence(x,batch_first=True).float().cuda()
   mask=spanmask(torch.tensor(list(map(len,x)),device='cuda'),h.size(1))
   if mode=='pair':z=model.search(h)
   else:z=F.normalize(F.avg_pool1d(h.transpose(1,2),7,1,3).transpose(1,2),dim=-1)
   sim=(z@k.T).masked_fill(~mask[...,None],-1.)
   a,t=sim.max(1);out.append(a);times.append(t)
   if saveframe:frames.append(sim[mask].half().cpu())
  if saveframe:save(dict(sim=torch.cat(frames),lens=list(map(len,xs)),words=words),C/f'sim8.{name}.{part}.pt')
  return torch.cat(out),torch.cat(times)
 bgv,_=compute(bg,'bg')
 vals=[];times=[]
 for part in parts:
  v,t=compute(geth(base,part),part);vals.append(v);times.append(t)
 return words,torch.cat(vals).cpu().numpy(),torch.cat(times).cpu().numpy(),bgv.cpu().numpy()
def v51values(parts,extra=False):
 from parser7 import net
 metric=net(nets.Relate,'relate900.pt');duet=net(nets.Duet,'duet2000.pt')
 def pull(part):
  h,ofs=hidden(part);return list(h.split(np.diff(ofs).tolist()))
 a=pull('learn');g=getpart('learn')
 b={r['ref']:cut(x,r) for x,r in zip(a,g) if r['kind']=='word' and r['ref'] in MASK}
 if extra:
  for x,r in zip(pull('coldref'),getpart('coldref')):b[r['word']]=cut(x,r)
 words=sorted(b)
 key=metric(torch.stack([b[w].float().mean(0) for w in words]).cuda())
 q=duet(torch.stack([resample(b[w],7) for w in words]).float().cuda())
 ids=[i for i,r in enumerate(g) if r['kind'] not in ('word','yubao','phone') and r['ref'] not in MASK];random.Random(845).shuffle(ids)
 bg=[a[i] for i in ids[:810]]
 def compute(x):
  ans=[]
  for j in range(0,len(x),48):
   xx=x[j:j+48];h=nn.utils.rnn.pad_sequence(xx,batch_first=True).float().cuda()
   mask=spanmask(torch.tensor(list(map(len,xx)),device='cuda'),h.size(1))
   u=metric(F.avg_pool1d(h.transpose(1,2),7,1,3,count_include_pad=False).transpose(1,2))@key.T
   v=duet.scan(h)@q.T
   sim=torch.stack([u,v,(2.8*u+3*v)/5.8]).masked_fill(~mask[None,:,:,None],-1.)
   ans.append(sim.amax(2))
  return torch.cat(ans,1).cpu().numpy()
 return words,np.concatenate([compute(pull(p)) for p in parts],axis=1),compute(bg)
def printscore(part,tag,raw,bg,y):
 y=np.asarray(y)
 scores=[];adj=raw-np.quantile(bg,.98,axis=0)*.72
 for a in [raw,adj]:
  scores.append(summary(a,y))
 s=scores[0];t=scores[1]
 print('[METRIC]',part,tag,s['N'],s['event'],s['hit1'],s['hit5'],s['macro'],s['ap'],s['p75'],s['bestF1'],'adjusted',t['hit1'],t['ap'],t['p75'],t['bestF1'])
 return scores
@torch.inference_mode()
def evaluate(names):
 torch.set_num_threads(2);result={}
 for name in names:
  result[name]={}
  for label,parts,extra in [('dev',['dev','lock'],False),('cold',['cold'],True),('fresh',['fresh'],False)]:
   if name=='old':
    words,outs,bgs=v51values(parts,extra)
    zs=list(zip(['r06','r07duet','r07sound'],outs,bgs));t=None
   else:
    mode='mean' if name.startswith('mean_') else 'pair'
    words,out,t,bg=values(name.removeprefix('mean_'),parts,extra,mode)
    zs=[(name,out,bg)]
   g,y=oldset(parts,words)
   for tag,raw,bg in zs:
    result[name][label+'.'+tag]=printscore(label,tag,raw,bg,y)
    np.savez(C/f'gauge.{tag}.{label}.npz',raw=raw,bg=bg,y=y,words=words,t=t if t is not None else np.array([]))
    if extra:
     ii=[words.index(z['word']) for z in getpart('coldref')]
     pos=np.zeros_like(y);pos[:,ii]=y[:,ii]
     rt=(-raw).argsort(1).argsort(1)+1
     print('[NEW]',tag,int(pos.sum()),int((rt[pos]<=1).sum()),int((rt[pos]<=5).sum()),'pomelo ranks',rt[y[:,words.index('柚子')],words.index('柚子')].tolist())
 p=R/'logs'/('gauge_'+names[-1]+'.json')
 if not p.exists():p.write_text(json.dumps(result,indent=1))
if __name__=='__main__':evaluate(sys.argv[1:])

