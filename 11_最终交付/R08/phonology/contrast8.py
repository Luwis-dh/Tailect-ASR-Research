"""Mechanism check with an impostor from exactly the same donor acquisition group.
Read only private training caches and the same clean training inventory used in pairs8.
"""
from rotate8 import cut,run,Grid,GG,GRID,PAPER,HSHA,observed,feature,short,win,digest,load,time,HERE,commit,np,torch,json
from shifts8 import Levenshtein,nx,raw,hash_order
from cv8 import Boot
from collections import defaultdict

PRE='aae84b8e37cbb7feb08bcdd68437953c4a0d6a0341dd17f21867dbbd4312b34f'
def alternate(a,pairs,scripts,width):
 by_group=defaultdict(list)
 for t,id in enumerate(a[:,1]):by_group[id].append(t)
 # Use only ordinal references, never save row indices or text.
 def context(k):
  sentence=scripts[int(a[k,3])]
  word=chr(int(a[k,2]))*2
  assert sentence.count(word)==1
  pos=sentence.index(word)
  return sentence,word,sentence[pos-1],sentence[pos+2]
 graph=nx.Graph()
 for r,(i,j) in enumerate(pairs):
  s,f,left,right=context(j)
  for k in by_group[a[i,1]]:
   if a[k,2]==a[i,2] or a[k,3] in a[[i,j],3]:continue
   t,g,m,n=context(k)
   if g in s or f in t or left==m or right==n:continue
   if Levenshtein.normalized_similarity(s,t)>=.8 or any(s[u:u+6] in t for u in range(len(s)-5)):continue
   role=int(a[k,0]!=a[i,0])
   gap=int(abs(a[k,5]-a[i,5]))
   span=int(round(26*np.abs(width[i]-width[k]).sum()))
   tie=int.from_bytes(hash_order(r,k)[:4],'little')
   cost=role*10**25+gap*10**21+span*10**16+tie
   graph.add_edge((0,r),(1,k),weight=10**27-cost)
 edges=nx.max_weight_matching(graph,maxcardinality=True)
 choice=np.full(len(pairs),-1)
 for e in edges:
  (_,i),(_,k)=sorted(e)
  assert choice[i]==-1
  choice[i]=k
 ok=choice>=0
 assert len(set(choice[ok]))==ok.sum()
 for r in np.flatnonzero(ok):
  i,j=pairs[r];k=choice[r]
  assert a[i,1]==a[k,1]!=a[j,1] and a[i,2]==a[j,2]!=a[k,2]
 return choice
def flip(v):return torch.stack([v,torch.cat([v[8:],v[:8]])])
def summarize(a,pairs,mask,metrics):
 if not np.any(mask):return dict(n=0,pairs=0)
 rows=a[pairs[mask,0]]
 n=len(rows);N=len(set(np.flatnonzero(mask)//2))
 g=len(set(rows[:,1]));letters=len(set(rows[:,2]))
 obj=dict(n=n,pairs=N,people=g,letters=letters,measures={})
 boot=Boot(rows) if N>=40 and g>=10 else None
 for k,y in metrics.items():
  z=y[mask]
  assert z.ndim==1 and np.isfinite(z).all()
  s=boot.ratio(z) if boot else dict(estimate=short(z.mean()))
  s.update(wins=int((z>0).sum()),ties=int((z==0).sum()),fraction=short(win(z).mean()),median=short(np.median(z)))
  obj['measures'][k]=s
 return obj
@torch.inference_mode()
def main():
 begin=time.monotonic()
 assert digest(HERE/'contrast8.md')==PRE
 assert digest(HERE/'rotate8.json')=='ed078f7f7c1db0cb57a58ac3e5b1a5269032b2ee7d32b5ff88dfc4966fa8c019'
 assert digest(GG/'gridB.pt')==GRID
 assert digest(GG/'gridnet8.py')=='377d5440713a7b733929f88298c6152419ea2fc774867eabb37585dbcb3281a4'
 assert digest(HERE/'rotate8.py')=='c3661fa88749fa20d10f943933c69aa1d27f703be5b3ae13e73ea0cc5d0e045f'
 assert digest(PAPER)==json.loads((HERE/'shifts8.json').read_text())['extract']
 p=load(PAPER);idx=p['indices'].numpy()
 z0=observed();z={k:v[idx] for k,v in z0.items()};a=z['info']
 pairs=np.array([[i,j] for q in p['edges'] for i,j in (q,q[::-1])])
 assert pairs.shape==(422,2) and len(a)==458
 h=[v.float() for v in p['clips']];pts=p['points']
 scripts=sorted(set(r['ref'] for r in raw()))
 alt=alternate(a,pairs,scripts,z['width'][:,0])
 I,J=pairs.T;eligible=alt>=0
 similar=eligible&(a[I,0]==a[alt,0]);same=similar&(a[I,5]==a[alt,5])
 print('[COVERAGE]',len(pairs),eligible.sum(),similar.sum(),same.sum())
 assert not torch.cuda.is_initialized() and torch.get_num_threads()<=2
 state=load(GG/'gridB.pt');assert state['spec']['encoder']==HSHA
 model=Grid().eval();model.load_state_dict(state['net'])
 out=[]
 for t,(i,j) in enumerate(pairs):
  k=alt[t] if eligible[t] else i
  first=h[i][pts[i,1]].expand(8,-1)
  second=h[i][pts[i,2]].expand(8,-1)
  support=[cut(h[i],pts[i]),cut(h[k],pts[k]),torch.cat([first,second]),torch.cat([first,first])]
  trials=torch.stack([flip(v) for v in support])
  out.append(run(model,h[j],pts[j],trials))
 scores=np.asarray(out,dtype='d')
 def gap(s):return s[:,:,0]-s[:,:,1]
 s=scores[:,:,:,0];margin=s-scores[:,:,:,1]
 m=gap(s);c=gap(margin)
 assert np.max(np.abs(m[:,3]))<.0002
 assert int((m[:,0]>0).sum())==351 and abs(m[:,0].mean()-1.698295)<.0001
 out=dict(pre=PRE,script=digest(__file__),prior=digest(HERE/'rotate8.json'),control_max=short(np.max(np.abs(m[:,3]))),comparison={},stability={})
 for key,ok in [('all',eligible),('same_role',similar),('role_gap',same)]:
  obs=dict(correct_order=m[:,0],other_order=m[:,1],order_excess=m[:,0]-m[:,1],
      correct_local=c[:,0],other_local=c[:,1],local_excess=c[:,0]-c[:,1],
      target_difference=s[:,0,0]-s[:,1,0],local_difference=margin[:,0,0]-margin[:,1,0])
  obj=summarize(a,pairs,ok,obs)
  out['comparison'][key]=obj
  print('[SAME_GROUP]',key,obj['n'],obj['pairs'],obj['people'],obj['letters'],[v['estimate'] for v in obj['measures'].values()])
 first=dict(full_order=m[:,0],center_order=m[:,2],extra=m[:,0]-m[:,2],difference_in_original=s[:,0,0]-s[:,2,0])
 out['centers']=summarize(a,pairs,np.ones(len(pairs),bool),first)
 pitch=np.array([feature(z,np.arange(len(a)),0,j)[1]['pitch'] for j in range(5)]).T
 for epsilon in [0.,.5]:
  ok=np.abs(pitch[:,0])>epsilon
  for stage,req in [('original',[]),('alternate',[1]),('time',[2,3]),('peak',[4])]:
   for j in req:ok=ok&(pitch[:,0]*pitch[:,j]>0)
   for reverse in [True,False]:
    name=str(epsilon)+'_'+stage+('_opposite' if reverse else '_same')
    sign=(pitch[I,0]*pitch[J,0]<0)==reverse
    keep=ok[I]&ok[J]&sign
    obj=summarize(a,pairs,keep,dict(full=m[:,0],center=m[:,2]))
    out['stability'][name]=obj
    print('[STABILITY]',name,obj['pairs'],obj.get('measures',{}).get('full',{}).get('wins'))
 commit('contrast8.json',out)
 print('[DONE]',round(time.monotonic()-begin,1))
if __name__=='__main__':main()

