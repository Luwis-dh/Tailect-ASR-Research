"""Cluster summaries. Each unordered template comparison has one vote after role reversal."""
from pcbase8 import *
def avg(x):return x.mean(axis=tuple(range(1,x.ndim)))
def met(x):
 assert x.ndim==3 and x.shape[1:]==(2,2)
 return dict(margin=avg(x),hit=avg((x>0)+.5*(x==0)),both=avg((x>0).all(-1)),reverse=avg((x<0).all(-1)),
  fav=avg((x[:,:,0]>0)^(x[:,:,1]>0)),paired=avg(((x.sum(2)>0)+.5*(x.sum(2)==0))),
  tied=avg((x==0)),anchor=avg((x[:,:,0]>0)+.5*(x[:,:,0]==0)))
def boot(v,idx):
 # Cluster weights and weighted empirical means. A group count of zero excludes all incident pairs.
 rng=np.random.default_rng(SEED+911)
 x=np.asarray(idx)
 u,inv=np.unique(x,return_inverse=True)
 inv=inv.reshape(x.shape)
 if len(u)<10 or len(v)<40:return None
 m=rng.multinomial(len(u),np.full(len(u),1./len(u)),size=2000)
 w=m[:,inv]
 if w.ndim==3:w=w.prod(-1)
 w=w.astype('f8')
 n=w.sum(1)
 assert (n>0).sum()>=1900
 z=w[n>0]@v/n[n>0,None]
 return np.quantile(z,[.025,.975],axis=0).T
def summaries(labels,data,stem,speaker):
 table={}
 for name,sel in labels.items():
  if type(sel)==list:sel=np.array(sel,bool)
  n=int(sel.sum())
  if n==0:continue
  keys=sorted(data);matrix=np.stack([data[k][sel] for k in keys],1)
  assert np.isfinite(matrix).all()
  z=matrix.mean(0)
  item=dict(n=n,stems=len(set(stem[sel])),sources=len(np.unique(speaker[sel])),means={k:round(float(f),7) for k,f in zip(keys,z)})
  for p,x in [('stemCI',stem),('speakerCI',speaker)]:
   v=boot(matrix,x[sel])
   if v is not None:
    item[p]={k:np.round(q,7).tolist() for k,q in zip(keys,v)}
  table[name]=item
 return table
def meta(plan,rows,g):
 n=len(rows);lex=np.array([x['kind']=='lex' for x in rows])
 stem=np.array([x['words'][0][:x['k']]+x['words'][0][x['k']+1:] for x in rows])
 groups=np.array([[g[v['pos'][k][0]]['group'] for k in (0,len(v['words']))] for v in rows])
 long=np.array([len(x['words'][0])==3 for x in rows])
 first=np.array([x['k']==0 for x in rows])
 lexwords={w for x in plan if x['kind']=='lex' for w in x['words']}
 lexscripts={g[t[0]]['ref'] for x in plan if x['kind']=='lex' for t in x['pos']}
 def samewidth(x):
  L=len(x['words'])
  spans=np.array([r-l for j,i,l,r in x['pos']]).reshape(2,L)
  return (spans[:,1]==spans[:,0]).all()
 def bad(x):
  return not lexwords.isdisjoint(x['words']) or any(g[t[0]]['ref'] in lexscripts for t in x['pos'])
 def even(x):
  L=len(x['words'])
  spans=np.array([r-l for j,i,l,r in x['pos']]).reshape(2,L)
  return np.ptp(spans,axis=1).max()<=1
 def raw(x):
  cuts=[r-l for j,i,l,r in x['pos']];L=len(x['words'])
  return bool(abs(cuts[0]-cuts[1])==abs(cuts[0]-cuts[L-1]) and abs(cuts[L]-cuts[L+1])==abs(cuts[L]-cuts[-1]))
 aux={
 'first':first,'last':~first,'long':long,'two':~long,
 'close':np.array([min(x['sim'][0])>=.70 for x in rows]),
 'samePY':np.array([bool(x['samePY']) for x in rows]),'diffPY':np.array([not x['samePY'] for x in rows]),
 'rare':np.array([min(x['counts'][:2])<=5 for x in rows]),'exact':np.array([samewidth(x) for x in rows]),
 'seg':np.array([all(x['seg']) for x in rows]),'even':np.array([even(x) for x in rows]),
 'unshared':np.array([not bad(x) for x in rows]),
 'equalDiff':np.array([raw(x) for x in rows])}
 return lex,stem,groups,aux
def whole(plan,g,mode,compare=None):
 f=D/('private_'+mode+'.npz')
 data=np.load(f,allow_pickle=False)
 items=np.array(plan,dtype=object)[data['row']]
 lex,stem,groups,aux=meta(plan,items,g)
 baseline=data['comp']==1
 report={}
 for code,mask in [('lex',lex),('trio',~lex)]:
  sub=mask&baseline;other=mask&~baseline
  z=data['whole'][sub];orig=z[:,:,0]
  assert np.max(abs(z[:,:,3]))<1.e-4
  M=met(orig)
  M['inSpot']=avg(data['hit'][sub,:,:,0])
  M['inWide']=avg(data['hit'][sub,:,:,1])
  M['inBoth']=avg((orig>0)*data['hit'][sub,:,:,1])
  M['accept']=avg(data['valid'][sub])
  M['validBoth']=avg(data['valid'][sub].all(1))
  local=data['local'][sub,:,0]
  for k,v in met(local).items():
   if k in ('both','hit','margin'):M['local_'+k]=v
  M['locGain']=M['local_both']-M['both']
  def effect(tag,w1,w2):
   first=aux['first'][sub,None,None]
   # fixedD = set the half containing the varying character to be identical in both references.
   # fixedS = set the other half identical.
   changed=met(np.where(first,w1,w2));common=met(np.where(first,w2,w1))
   for key in ('hit','both','margin'):
    M[tag+'fixedD_'+key]=changed[key];M[tag+'fixedS_'+key]=common[key]
    M[tag+'gap_'+key]=common[key]-changed[key]
    M[tag+'drop_'+key]=M[key]-changed[key]
  effect('z_',z[:,:,1],z[:,:,2])
  if code=='lex' and mode!='inside':effect('wav_',z[:,:,4],z[:,:,5])
  if code=='trio':
   assert np.array_equal(data['row'][sub],data['row'][other])
   far=met(data['whole'][other,:,0])
   for k in ['margin','both','hit','anchor','paired']:
    M['far_'+k]=far[k];M['gap_'+k]=far[k]-M[k]
   d=data['matrix'][sub,:,0,0]-data['matrix'][other,:,0,0]
   assert abs(d).max()<3.e-4
   M['Acloser']=avg(data['matrix'][sub,:,0,1]>data['matrix'][other,:,0,1])
   M['isSameA']=avg(abs(d))
  if compare:
   before=np.load(D/('private_'+compare+'.npz'),allow_pickle=False)
   assert np.array_equal(data['row'],before['row']) and np.array_equal(data['comp'],before['comp'])
   old=met(before['whole'][sub,:,0])
   for key in ('both','hit','margin','paired'):
    M[compare+'MinusNow_'+key]=old[key]-M[key]
  for j in list(M):
   assert M[j].ndim==1
  labels={'all':np.ones(len(z),bool)}
  for k,v in aux.items():
   if code=='lex' and k in ['unshared','long','two','equalDiff']:continue
   if code=='trio' and k=='seg':continue
   labels[k]=v[sub]
  if code=='trio':
   for ls,v in [('two',~aux['long']),('three',aux['long'])]:
    for ps,u in [('first',aux['first']),('last',~aux['first'])]:labels[ls+'_'+ps]=(v&u)[sub]
  labels['valid']=data['valid'][sub].all(1)
  if labels['valid'].all():del labels['valid']
  section=summaries(labels,M,stem[sub],groups[sub])
  report[code]=section
  print('[CONTRAST]',mode,code)
  for k in ('all','first','last','seg','long','close','samePY','rare','exact','unshared'):
   if k not in section:continue
   x=section[k]
   print(k,x['n'],' '.join(f"{name}={x['means'][name]:.3f}" for name in ['hit','both','paired','local_both','z_gap_hit','wav_gap_hit','far_both','gap_anchor','insideMinusNow_both'] if name in M))
 s=dict(method=mode,plan=digest(D/'private_plan.json'),scores=digest(f),tables=report,recipe=digest(D/'statslock.sha256'))
 if compare:s['previous']=digest(D/('private_'+compare+'.npz'))
 if mode!='inside':s['feature']=digest(D/'private_isolated.npz')
 commit('metrics_'+mode+'.json',s)
def main(mode):
 from pcscore8 import ready
 plan=ready();g,_=train()
 whole(plan,g,mode,'inside' if mode!='inside' else None)
if __name__=='__main__':
 for mode in sys.argv[1:]:main(mode)

