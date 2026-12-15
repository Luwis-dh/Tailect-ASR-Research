"""Within-person lexical foils and position controls. No trained parameters and CPU only."""
from pcbase8 import *
from pcselect8 import lock,bounds
def ready():
 lock()
 for k in ['rival/grid8/gridapi8.py','rival/grid8/gridnet8.py','rival/grid8/gridB.pt']:checked(k)
 assert digest(D/'selection8.json')=='45556da846cff7047144517c1525bf09382f82f353e0e4d82222c0d8da9c6e54'
 assert digest(D/'private_plan.json')=='9239418235c58d87819197d19621e62de5dc94f8263392bf2a0dab4414067b9f'
 return json.loads((D/'private_plan.json').read_text())
def resample(a):
 return a[torch.linspace(0,len(a)-1,16).round().long()].float()
def keylist(a,b,length,raw=None):
 # Layout: original, first unified using A/B, last unified using A/B, zero-control.
 vals=[[a,b]]
 for sub in [slice(0,8 if length==2 else 5),slice(-8 if length==2 else -5,None)]:
  u,v=a.clone(),b.clone()
  v[sub]=a[sub]
  u[sub]=b[sub]
  vals.append([a,v]);vals.append([u,b])
 vals.append([a,a])
 if raw is not None:
  # Actual hybrids, u = A onset plus B offset. v = B onset plus A offset.
  assert length==2
  u,v=raw
  vals.extend([[a,u],[v,b],[a,v],[u,b]])
 return torch.stack([x for pair in vals for x in pair])
def decision(h,variants,qry,model,reverse=False):
 keys=variants.clone()
 if reverse:keys=keys.reshape(-1,2,16,384).flip(1).reshape(-1,16,384)
 xs=[h[j].float() for j,_,_,_ in qry]
 x=torch.nn.utils.rnn.pad_sequence(xs,batch_first=True)
 m=torch.arange(x.size(1))[None]<torch.tensor(list(map(len,xs)))[:,None]
 v=model.register(keys)(x,m)
 assert v.shape==(2,x.size(1),len(keys))
 val=v.masked_fill(~m[...,None],-torch.inf)
 local=[]
 hit=[]
 for k,(j,i,a,b) in enumerate(qry):
  assert 0<=a<b<=len(xs[k])
  local.append(val[k,a:b].amax(0))
  arg=int(val[k,:,k].argmax())
  hit.append([a<=arg<b,a-1.56<=arg<b+1.56])
 s=val.amax(1)
 a=torch.stack(local)
 # For each of two queries take the score of the true term minus the foil.
 def delta(t):
  diff=t[:,0::2]-t[:,1::2]
  diff[1]*=-1
  return diff.T
 u=delta(s);z=delta(a)
 return u.numpy(),z.numpy(),np.array(hit,float),s[:,:2].numpy()
def check(model,h,keys,qry,u):
 # Compare to single-query API with same references and compare complete relabeling.
 for i,v in enumerate(qry):
  x=h[v[0]].float()
  z=model.register(keys[:2])(x).amax(0)
  assert z.shape==(2,)
  assert (z-u[3][i]).abs().max()<3.e-4
 rev=decision(h,keys,qry,model,reverse=True)
 assert np.max(abs(u[0]+rev[0]))<3.e-4
 assert np.max(abs(u[1]+rev[1]))<3.e-4
def logical(z):
 # Input [speaker, step=6 or 10, row]. Average margins for duplicated origins.
 first=(z[:,1]+z[:,2])*.5;last=(z[:,3]+z[:,4])*.5
 kept=[z[:,0],first,last,z[:,5]]
 if z.shape[1]==10:kept.extend([(z[:,6]+z[:,7])*.5,(z[:,8]+z[:,9])*.5])
 else:kept.extend([z[:,0]*0,z[:,0]*0])
 return np.stack(kept,axis=1)
@torch.inference_mode()
def evaluate(mode):
 assert mode in ('inside','cut','trim')
 tic=time.monotonic()
 plans=ready();g,tr=train();p=pos();h=tensor('augment',g)
 from gridapi8 import GridScorer
 model=GridScorer(checked('rival/grid8/gridB.pt'),device='cpu',hear_sha=HSHA)
 has=mode!='inside';choice=0 if mode=='cut' else 1
 if has:
  f=np.load(D/'private_isolated.npz',allow_pickle=False)
  assert str(f['sig'])=='ce3fb033a85949aeb93cca8f2c60807a993ec245228f28e10a810002bb3c905f'
  refs=torch.from_numpy(f['h'][:,choice]).float()
  mask=f['tape'][:,3]
  assert refs.shape==(5882,16,384) and np.isfinite(refs.numpy()).all()
 out=[];ix=0;checked_count=0
 for j,z in enumerate(plans):
  n=len(z['words']);loc=z['pos'];L=len(z['words'][0])
  assert n in [2,3] and len(loc)==2*n
  need=2*n+4*(n==2)
  for slot,(row,a,l,r) in enumerate(loc):
   assert z['words'][slot%n]==g[row]['ref'][a:a+L]
   assert (l,r)==bounds(p[row],a,L)
   assert g[row]['group'] not in tr
  if has:keys=refs[ix:ix+need];good=mask[ix:ix+need]
  else:
   keys=torch.stack([resample(h[row][l:r]) for row,a,l,r in loc])
   good=np.ones(need,dtype=np.int32)
  for k in range(1,n):
   vals=[];valid=[]
   for sp in (0,1):
    a=sp*n;b=a+k;u=n-a
    raw=(keys[4+2*sp],keys[5+2*sp]) if n==2 and has else None
    v=keylist(keys[a],keys[b],L,raw)
    qs=[loc[u],loc[u+k]]
    r=decision(h,v,qs,model)
    assert abs(r[0][5]).max()<3.e-5 and abs(r[1][5]).max()<3.e-5
    if j%59==0:
     check(model,h,v,qs,r);checked_count+=1
    vals.append(r);valid.append(int(good[a] and good[b]))
   whole,local,hit,matrix=map(np.stack,zip(*vals))
   out.append((j,k,logical(whole),logical(local),hit,matrix,valid))
  ix+=need
  if j%180==0:print('[PROGRESS]',mode,j,len(out),round(time.monotonic()-tic,2))
 assert ix==5882
 d={k:np.asarray(v) for k,v in zip(['row','comp','whole','local','hit','matrix','valid'],zip(*out))}
 assert len(d['row'])==1414 and d['whole'].shape==(1414,2,6,2)
 markwrite('private_'+mode+'.npz',d)
 print('[DONE]',mode,len(out),checked_count,round(time.monotonic()-tic,2))
if __name__=='__main__':
 for a in sys.argv[1:]:evaluate(a)

