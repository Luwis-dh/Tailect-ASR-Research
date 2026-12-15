"""After-the-fact position accounting. Use gold alignment only after reproducing locked scores."""
from pccpu8 import *
from pcscore8 import ready
def anchors_for(z,t,h):
 # Derive all character anchors, using a generic nonblank maximum when no class exists.
 from word8 import ctc_positions
 text=t['ref']
 alphabet={c:j for j,c in enumerate(z['chars'])}
 logits=F.linear(h.float(),z['head']['weight'],z['head']['bias'])
 pos=ctc_positions(text,logits,alphabet)
 return np.array(pos) if pos is not None else None,sum(c not in alphabet for c in text)
@torch.inference_mode()
def probe():
 no_cuda();ready()
 from gridapi8 import GridScorer
 data=inputplan();g,w,src,d,m=old('proxy');h=tensor('practice',g)
 full=np.load(D/'private_oldscores.npz',allow_pickle=False)['s'][:,:174]
 refs=np.load(D/'private_cpu.npz',allow_pickle=False)['h']
 model=GridScorer(checked('rival/grid8/gridB.pt'),device='cpu',hear_sha=HSHA)
 model.register(torch.from_numpy(refs).float())
 head=load(checked('models/hearB.pt'))
 info=[];worst=0.
 for i,x in enumerate(data):
  a=x['a'];b=112+i*2;c=b+1
  for j in x['valid']:
   s=model(h[j].float()).numpy()
   v=s.max(0)
   gap=float(abs(v-full[j]).max());worst=max(gap,worst)
   assert gap<.001
   o=int(np.argmax(v[:112]))
   assert o==int(np.argmax(full[j,:112]))
   t=g[j]['ref'];win=w[a];k=len(win);pos,unknown=anchors_for(head,g[j],h[j])
   chosen=[a,b,c,o]
   item=dict(row=i,who=g[j]['group'],rank=int((v[:112]>=v[a]).sum()),original=o==a,
             parallel=o!=a and w[o] in t,other=sum(q in t and q!=win for q in w),multiple=t.count(win)>1,
             aligned=pos is not None,unknown=unknown>0,unknownA=any(ch not in head['chars'] for ch in win),
             AB=v[a]>v[b],AC=v[a]>v[c],Bonly=v[a]<v[b] and v[a]>v[c],Conly=v[a]>v[b] and v[a]<v[c])
   if pos is not None:
    ix=np.arange(len(h[j]));mask=np.zeros(len(ix),bool)
    for u in range(len(t)-k+1):
     if t[u:u+k]==win:mask|=(ix>=pos[u]-2)&(ix<=pos[u+k-1]+2)
    assert mask.any()
    loc=s[mask].max(0);p=s.argmax(0)
    item.update(locA=mask[p[a]],locB=mask[p[b]],locC=mask[p[c]],locO=mask[p[o]],localFirst=loc[a]>np.delete(loc[:112],a).max(),
       localAB=loc[a]>loc[b],localAC=loc[a]>loc[c],ABsame=mask[p[b]] and mask[p[a]],ACsame=mask[p[c]] and mask[p[a]],
       nearest=abs(p[a]-p[o])<=2,nearB=abs(p[a]-p[b])<=2,nearC=abs(p[a]-p[c])<=2)
   info.append(item)
 assert len(info)==51
 def stat(rows):
  n=len(rows)
  if not rows:return dict(n=0)
  c={k:int(sum(bool(z[k]) for z in rows if k in z)) for k in set().union(*(set(t) for t in rows))-{'who','row','rank','other'}}
  c.update(n=n,other=int(sum(z['other']>0 for z in rows)),
   nWords=len({z['row'] for z in rows}),nGroups=len({z['who'] for z in rows}),
   rank2to5=sum(2<=t['rank']<=5 for t in rows),rank6to10=sum(6<=t['rank']<=10 for t in rows),
   rank11to112=sum(11<=t['rank']<=112 for t in rows))
  return c
 out={'all':stat(info)}
 for k in ['original','AB','AC','Bonly','Conly','parallel','unknownA','locA']:
  out[k]=stat([t for t in info if t.get(k)])
  out['no_'+k]=stat([t for t in info if k in t and not t[k]])
 votes=Counter(x['row'] for x in info)
 out['exposure_counts']=sorted(votes.values(),reverse=True)
 for k in ['all','no_original','no_AB','Bonly']:print('[TIME]',k,out[k])
 for k in ('original','AB','AC','Bonly','Conly','parallel'):
  assert out[k]['n']+out['no_'+k]['n']==51
 assert out['original']['n']==17 and out['AB']['n']==32 and out['AC']['n']==36
 commit('positions8.json',dict(tables=out,diff=worst,program=digest(Path(__file__)),rule=digest(D/'position8.md'),source=digest(D/'oldgrowth8.json')))
if __name__=='__main__':probe()

