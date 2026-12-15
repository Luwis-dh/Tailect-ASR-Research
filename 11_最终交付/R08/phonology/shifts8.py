"""Additional probe. Keep every private input inside the approved instance."""
from pairs8 import *
from cv8 import observed,feature,AC,groups,TAGS,analyze,summary,short
import networkx as nx
from rapidfuzz.distance import Levenshtein
PLAN='5ad6fbb83a40bafc76c63180c4480c4c25051410e902ac789b37ee16e2e61594'
GRID='7524cf61df00c7accee6ef88a4ee50d9397a05fe191280a5bf2ea7c9c75a65dc'
PAPER=HERE/'positions.private.pt'
def pairgraph(rows):
 # Build the matching graph before seeing any grid scores or pitch signs.
 graph=nx.Graph();letters=defaultdict(list)
 for i,r in enumerate(rows):letters[r['focus']].append(i)
 for group in letters.values():
  for at,i in enumerate(group):
   for k in group[at+1:]:
    a=rows[i];b=rows[k]
    if a['grp']==b['grp'] or a['script']==b['script'] or a['sha']==b['sha']:continue
    s,t=a['script'],b['script'];u=a['j'];v=b['j']
    if s[u-1]==t[v-1] or s[u+2]==t[v+2]:continue
    if Levenshtein.normalized_similarity(s,t)>=.8:continue
    if any(s[j:j+6] in t for j in range(len(s)-5)):continue
    samegap=abs(a['gap']-b['gap'])
    noise=int.from_bytes(hash_order(i,k)[:4],'little')
    graph.add_edge(i,k,weight=(10-samegap)*10**14+noise)
 edges=sorted(sorted(p) for p in nx.max_weight_matching(graph,maxcardinality=True))
 assert len({j for p in edges for j in p})==len(edges)*2
 return edges,graph.number_of_edges()
def pick(g,z,h,cfg):
 idx={c:k for k,c in enumerate(cfg['chars'])}
 w,b=[cfg['head'][k] for k in ('weight','bias')]
 people={k:i for i,k in enumerate(sorted({s['group'] for s in g}))}
 scripts={k:i for i,k in enumerate(sorted({s['ref'] for s in g}))}
 a=z['info'];a0=(a[:,0]<3)&np.isfinite(z['meas'][:,:,0,:,:17]).all((1,2,3))
 idxs=np.flatnonzero(a0);lookup={int(k):j for j,k in enumerate(idxs)};seq=-1;rows=[]
 for i,g0 in enumerate(g):
  entry=candidate(g0)
  if entry is None:continue
  key,j,n=entry;s=g0['ref']
  p=forced(s,h[i],w,b,idx)
  if p is None or not good(p,j,n):continue
  seq+=1
  assert [key,people[g0['group']],ord(s[j]),scripts[s],n]==a[seq,:5].tolist()
  if seq not in lookup:continue
  assert n==2
  control=match(g0,p,j,n)
  assert control is not None
  rows.append(dict(grp=people[g0['group']],script=s,sha=g0['sha'],focus=s[j],j=j,ctl=control,
                   gap=p[j+1]-p[j],pos=p,loc=i))
 assert seq+1==len(a) and len(rows)==len(idxs)==458
 return idxs,rows
def centers(rows,z):
 modes=defaultdict(list)
 for i,r in enumerate(rows):
  p=r['pos'];used=[r['j'],r['ctl']]
  anchor=np.array([[p[b],p[b+1]] for b in used])
  assert np.array_equal(anchor,np.rint(z['meas'][i,:,0,:,17]*13).astype(int))
  for k,off in [('current',0),('left',-1),('right',1)]:modes[k].append(anchor+off)
  modes['neighbor'].append(np.array([[p[b-1],p[b+2]] for b in used]))
  alt=z['meas'][i,:,4,:,17]
  if np.isfinite(alt).all():
   pts=np.rint(alt*13).astype(int)
   if (pts[:,0]>=pts[:,1]).any():pts=anchor
  else:pts=anchor
  modes['peak'].append(pts)
 return {s:np.stack(v) for s,v in modes.items()}
def analysis(z,modes):
 # The same CTC audio features are indexed at different locations, not re-encoded.
 out={};cache=z['meas']
 for tag,n in [('ctc',0),('second_estimator',1),('minus40',2),('plus40',3),('dual_peak',4)]:
  keep=np.isfinite(cache[:,:,n,:,:17]).all((1,2,3))
  key=groups(z['info'][keep]);out[tag]=key
  for pos,arm in enumerate(['repeat','adjacent']):
   vals={}
   for which in sorted({0,n}):
    _,y=feature(z,keep,pos,which)
    vals[TAGS[which]]={k:summary(y[k]) for k in ['pitch','glide','energy']}
   key[arm]=vals
 return out
@torch.inference_mode()
def main():
 begin=time.monotonic()
 assert digest(HERE/'counter8.md')==PLAN and not PAPER.exists()
 z=observed();g=raw();d=load(C/'h8.hearB.augment.pt');cfg=load(HEAR)
 assert d['ids']==[r['id'] for r in g] and d['digest']==HSHA
 h=d['h'].split(d['lens'])
 indices,rows=pick(g,z,h,cfg)
 z={k:v[indices] for k,v in z.items()};a=z['info']
 edges,available=pairgraph(rows)
 print('[PAIRS]',len(edges),available)
 mode=centers(rows,z)
 mask=np.isfinite(z['meas'][:,:,4,:,:17]).all((1,2,3))
 change=(mode['peak']!=mode['current'])[mask].sum((0,2)).tolist()
 metadata=dict(version=PLAN,source=digest(__file__),records=digest(DATA),matches=len(edges),eligible=available,
                      peak=groups(a[mask]),shifted=change,readings=analysis(z,mode),cases={})
 # Save frame pairs and separate query clips once. Raw text and participant names not retained.
 local=[h[r['loc']].clone() for r in rows]
 endpoints=np.array([[p['pos'][p['j']-1],p['pos'][p['j']],p['pos'][p['j']+1],p['pos'][p['j']+2],p['pos'][p['ctl']],p['pos'][p['ctl']+1]] for p in rows])
 checkpoint=dict(indices=torch.tensor(indices),edges=edges,clips=local,points=torch.tensor(endpoints),source=digest(__file__),protocol=PLAN)
 top=defaultdict(list)
 for i,r in enumerate(rows):top[r['loc']//512*512].append(i)
 xs=defaultdict(dict);model=Speech(**cfg['cfg']).eval();model.load_state_dict(cfg['net'])
 aggregate=hashlib.sha256()
 for offset,has in sorted(top.items()):
  f=C/f'native.augment.{offset}.pt'
  shard=load(f)
  assert [v['id'] for v in g[offset:offset+512]]==shard['ids'] and shard['lengths']==d['lens'][offset:offset+512]
  q=shard['x'].split(shard['lengths'])
  for i in has:
   feat=q[rows[i]['loc']-offset]
   tt=np.stack([p[i] for p in mode.values()])
   assert tt.min()>=0 and tt.max()<len(feat)
   coll=feat[tt.reshape(-1)].numpy().reshape(len(mode),2,2,6144)
   aggregate.update(coll.tobytes())
   for k,name in enumerate(mode):xs[name][i]=coll[k]
  del shard,q
 checkpoint['taps']=aggregate.hexdigest()
 saved=PAPER.with_suffix('.tmp')
 torch.save(checkpoint,saved);saved.replace(PAPER)
 metadata['extract']=digest(PAPER);metadata['raw']=aggregate.hexdigest()
 print('[CACHED]',len(local),metadata['extract'],PAPER.stat().st_size,round(time.monotonic()-begin,2))
 for name,pts in mode.items():
  h0=np.stack([b[at.flatten()].float().numpy().reshape(2,2,384) for b,at in zip(local,pts)])
  q0=torch.from_numpy(np.stack([xs[name][u] for u in range(len(rows))])).float()/16.
  h1=torch.cat([local_head(model,v) for v in q0.reshape(-1,6144).split(256)]).reshape(*q0.shape[:-1],-1)
  sub=dict(z)
  sub.update(head=h0[:,:,0].astype('d')-h0[:,:,1],taps=(q0[:,:,0]-q0[:,:,1]).numpy().astype('d'),
             center=(h1[:,:,0]-h1[:,:,1]).numpy().astype('d'))
  if name=='current':
   for q in ['head','taps','center']:assert np.max(np.abs(sub[q]-z[q]))<.014
  for focus in ([False,True] if name=='current' else [name=='peak']):
   ids=mask if focus else np.ones(len(rows),bool)
   use=4 if focus else 0
   vals=analyze(sub,ids,pitch=True,rich=False,which=use)
   key=name+('_peak' if focus else '')
   fields={k:vals[k] for k in ['n','people','scripts','letters','split']}
   for label in ['repeat','adjacent']:
    fields[label]={key:{x:vals[label][key][x] if x=='order' else vals[label][key][x]['variance'] for x in ['order','pitch','glide']} for key in AC}
   metadata['cases'][key]=fields
   print('[OFFSET]',key,fields['n'],[fields['repeat'][k]['order']['estimate'] for k in AC],[fields['repeat'][k]['pitch']['estimate'] for k in AC])
 commit('shifts8.json',metadata)
 print('[DONE]',round(time.monotonic()-begin,2))
if __name__=='__main__':main()

