"""Check locked balanced CPU single-clip rerun against the original GPU-batched reference."""
from pcbounds8 import *
from pcbase8 import stats
from pcstats8 import met
def cosine(x,y):
 assert x.shape==y.shape
 u=F.cosine_similarity(torch.from_numpy(x).float(),torch.from_numpy(y).float(),dim=-1).mean(-1).numpy()
 return dict(n=len(u),mean=float(u.mean()),minimum=float(u.min()),quantiles=stats(u),below_98=int((u<.98).sum()))
def compare(original,single):
 x=np.stack(original);y=np.stack(single)
 assert x.shape==y.shape and x.shape[1:]==(2,2)
 def summ(v):
  return {k:round(float(a.mean()),7) for k,a in met(v).items() if k in ('hit','anchor','both','reverse','tied')}
 return dict(n=len(x),queries=int(x.size),original=summ(x),cpu=summ(y),
  changed=int(((x>0)!=(y>0)).sum()),lost=int(((x>0)&(y<=0)).sum()),won=int(((x<=0)&(y>0)).sum()),mae=float(abs(x-y).mean()))
def direct(h,model,r,keys,k,wave=False):
 n=len(r['words']);out=[]
 for sp in [0,1]:
  if wave:
   assert n==2
   key=keys[4+2*sp:6+2*sp]
   if r['k']:key=key.flip(0)
  else:key=keys[[sp*n,sp*n+k]]
  j=(1-sp)*n
  pair=[r['pos'][j],r['pos'][j+k]]
  out.append(decision(h,key,pair,model)[0][0])
 return np.stack(out)
@torch.inference_mode()
def main():
 from gridapi8 import GridScorer
 plans=ready();g,_=train();h=tensor('augment',g)
 model=GridScorer(checked('rival/grid8/gridB.pt'),device='cpu',hear_sha=HSHA)
 f=D/'private_single.npz';a=np.load(f);db=D/'private_isolated.npz';b=np.load(db)
 ids=a['ids'];starts=a['starts'];chosen=a['selected'];pos=ids[starts]
 cpu=a['solo'];gpu=b['h'][ids];fixed=a['padded'];native=a['effective']
 raw=b['tape'][:,0];n,m=lens(raw)
 assert np.array_equal(n[ids],a['lens']) and np.array_equal(m[pos],a['effective_n'])
 sampling=dict(positions=len(chosen),registered=len(ids),copies=len(pos),
  n_more=int((n[pos]<m[pos]).sum()),tower_more=int((timecount(n[pos])<timecount(m[pos])).sum()),
  no_padding=int((a['padding']==0).sum()),accepted=int(b['tape'][ids,3].sum()))
 print('[SAMPLE]',sampling)
 output={}
 for mode,index in [('cut',0),('trim',1)]:
  sm=cpu[:,index];batch=gpu[:,index]
  v0=sm[starts];v1=batch[starts];v2=fixed[:,index];v3=native[:,index]
  z={'all':cosine(sm,batch),'one_batch':cosine(v0,v1),'one_fixed':cosine(v0,v2),
     'one_native':cosine(v0,v3),'fixed_batch':cosine(v2,v1),'native_batch':cosine(v3,v1)}
  delta=timecount(n[pos])<timecount(m[pos])
  for name,mask in [('tower_more',delta),('tower_same',~delta)]:
   if mask.any():
    z[name+'_one_batch']=cosine(v0[mask],v1[mask])
    z[name+'_native_batch']=cosine(v3[mask],v1[mask])
  print('[COSINE]',mode,{k:[round(w['mean'],5),round(w['minimum'],5)] for k,w in z.items()})
  data=np.load(D/f'private_{mode}.npz')
  table={(int(j),int(k)):u for j,k,u in zip(data['row'],data['comp'],data['whole'])}
  base=torch.from_numpy(batch).float();trial=torch.from_numpy(sm).float()
  periods=defaultdict(list);prior=defaultdict(list);maximum=0.
  for index8,j in enumerate(chosen):
   r=plans[j];nwords=len(r['words']);i=starts[index8]
   length=8 if nwords==2 else 6
   for tag,t,wave in ([('lex',1,False),('wave',1,True)] if nwords==2 else [('near',1,False),('far',2,False)]):
    prev=direct(h,model,r,base[i:i+length],t,wave)
    now=direct(h,model,r,trial[i:i+length],t,wave)
    q=table[j,t]
    ref=(q[:,5]-q[:,4])*(1 if not r['k'] else -1) if wave else q[:,0]
    maximum=max(maximum,float(abs(ref-prev).max()))
    for name in [tag,tag+('_last' if r['k'] else '_first')]:
     prior[name].append(prev);periods[name].append(now)
  assert maximum<.0003
  comparisons={key:compare(prior[key],periods[key]) for key in prior}
  print('[COMPARISON]',mode,{k:[t['original']['hit'],t['cpu']['hit'],t['changed']] for k,t in comparisons.items() if '_' not in k})
  output[mode]=dict(cosine=z,scores=comparisons,max_replay_error=maximum)
 files={k:digest(D/k) for k in ['pcsingle8.py','pcbounds8.py','pcsstat8.py','single8.md','singlefix8.md','private_single.npz','private_isolated.npz']}
 commit('single8.json',dict(sampling=sampling,result=output,sources=files))
if __name__=='__main__':main()
