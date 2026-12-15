"""Concentration, string overlap and speaker-matched empty controls on opened internal material."""
from pchazard8 import *
from pcselect8 import clash
from scipy.optimize import linear_sum_assignment
def links(a,b):
 at={a[i:i+2] for i in range(len(a)-1)}
 bt={b[i:i+2] for i in range(len(b)-1)}
 return dict(first=a[0]==b[0],last=a[-1]==b[-1],shared=bool(set(a)&set(b)),
  two=bool(at&bt),sameLength=len(a)==len(b),
  oneChange=len(a)==len(b) and sum(x!=y for x,y in zip(a,b))==1,oneEdit=Leven.distance(a,b)==1)

def summary(records,g,w,src):
 if not records:return dict(n=0)
 tables=defaultdict(list)
 reverse={(a,b) for i,a,b in records}
 matters=Counter();base=Counter()
 for i,a,b in records:
  tables['queryGroup'].append(g[i]['group'])
  tables['wrongTeacher'].append(src[w[b]]['group'])
  tables['wrongText'].append(b)
  matters['wrongKnown']+=g[i]['group']==src[w[b]]['group']
  matters['wrongSimilar']+=clash(g[i]['ref'],src[w[b]]['ref'])
  if a<0:continue
  tables['trueText'].append(a)
  tables['trueTeacher'].append(src[w[a]]['group'])
  matters['reverse']+=(b,a) in reverse
  matters.update(links(w[a],w[b]))
  for j,v in enumerate(w):
   if j!=a:base.update(links(w[a],v))
 concentration={}
 for k,v in tables.items():
  f=Counter(v);top=max(f.values())
  concentration[k]=dict(unique=len(f),top=top,remaining=len(v)-top)
 return dict(n=len(records),groups=concentration,actual={k:int(v) for k,v in matters.items()},
   expected={k:round(v/(len(w)-1),4) for k,v in base.items()})

def match(g,h,one,empty,factor,activity,masks):
 valid=[];items=[]
 for group in sorted(set(v['group'] for v in g)):
  yes=[i for i,v in enumerate(g) if one[i] and v['group']==group]
  no=[i for i,v in enumerate(g) if empty[i] and v['group']==group]
  if not yes or not no:continue
  def length(rows):return np.array([[len(h[i]),len(g[i]['ref'])] for i in rows])
  a,b=length(yes),length(no)
  ratios=np.maximum(a[:,None,:]/b,b/a[:,None,:])
  cost=np.log(ratios).sum(2)
  if factor is not None:cost[ratios.max(2)>factor]=1.e9
  x,y=linear_sum_assignment(cost)
  for r,c in zip(x,y):
   if cost[r,c]>1.e7:continue
   valid.append([yes[r],no[c]])
   items.append(ratios[r,c])
 if not valid:return dict(n=0)
 u,v=np.asarray(valid).T
 assert len(np.unique(u))==len(np.unique(v))==len(u)
 dist=np.asarray(items)
 if factor is not None:assert dist.max()<=factor
 out=dict(n=len(u),groups=len({g[j]['group'] for j in u}),
  ratioMedian=np.round(np.median(dist,axis=0),4).tolist(),ratioMax=np.round(dist.max(0),4).tolist())
 for key,want in activity.items():
  q=want.any(1)
  a=q[u];b=q[v]
  out[key]=dict(one=int(a.sum()),empty=int(b.sum()),both=int((a&b).sum()),
    signalOnly=int((a&~b).sum()),emptyOnly=int((~a&b).sum()),
    oneFiltered=int((want[u]&masks[u]).any(1).sum()),emptyFiltered=int((want[v]&masks[v]).any(1).sum()))
 return out

@torch.inference_mode()
def review():
 no_cuda();ready()
 from gridapi8 import GridScorer
 assert digest(D/'hazard8.json')=='ab90f537862d14c475a5cdab240b7e6b35f561ff46853e4472c6690dd910e014'
 haz=json.loads((D/'hazard8.json').read_text())
 gates=haz['gates']
 g,w,src,d,sim=old('proxy');h=tensor('practice',g)
 allowed=np.array([[src[t]['group']!=v['group'] and not clash(src[t]['ref'],v['ref']) for t in w] for v in g])
 y=np.array([[t in z['ref'] for t in w] for z in g])
 one=y.sum(1)==1;empty=~y.any(1)
 a=y.argmax(1);a[~one]=-1
 stored=np.load(D/'private_oldscores.npz')['s'][:,174:]
 historical=np.load(R/'training/heard01/proxy/gridB.npz')['score']
 checks={}
 bank={v['word']:v for v in jsondata('banks/proxy.json')['config']['entries']}
 keys=torch.from_numpy(np.stack([np.frombuffer(base64.b64decode(bank[t]['sound8']),dtype='<f2').reshape(16,384) for t in w])).float()
 model=GridScorer(checked('rival/grid8/gridB.pt'),device='cpu',hear_sha=HSHA)
 model.register(keys)
 head=load(checked('models/hearB.pt'));region=np.zeros_like(y)
 acts={};out={}
 for key in ['full1','full10']:
  threshold=gates[key]['value']
  main=(stored>threshold)&~y
  acts[key]=main;gpu=(historical>threshold)&~y
  for i in np.where(one&main.any(1))[0]:
   val=model(h[i].float()).numpy()
   assert np.max(abs(stored[i]-val.max(0)))<.001
   ref=g[i]['ref'];word=w[a[i]];n=len(word)
   p,_=anchors_for(head,g[i],h[i])
   assert p is not None
   axis=np.arange(len(val));mask=np.zeros(len(axis),bool)
   for j in range(len(ref)-n+1):
    if ref[j:j+n]==word:mask|=(axis>=p[j]-2)&(axis<=p[j+n-1]+2)
   region[i]=mask[val.argmax(0)]
  checks[key]={}
  for name,sel in [('one',one),('empty',empty)]:
   d=main[sel];v=gpu[sel];keep=d&allowed[sel]
   checks[key][name]=dict(n=int(sel.sum()),candidates=int(d.size-d.shape[0]*(name=='one')),
    eligible=int((allowed[sel]&~y[sel]).sum()),alarm=int(d.any(1).sum()),filtered=int(keep.any(1).sum()),
    count=int(d.sum()),retained=int(keep.sum()),historical=int(v.any(1).sum()),
    changedRows=int((d.any(1)!=v.any(1)).sum()),changedTokens=int((d!=v).sum()))
   assert abs(d.any(1).mean()-(haz['result'][name]['alert'][key]['joint']['any'][-1] if name=='one' else haz['result'][name]['alert'][key][-1]))<1.e-6
  out[key]={}
  for name,t in [('one',one[:,None]&main),('same',one[:,None]&main&region),('other',one[:,None]&main&~region),('empty',empty[:,None]&main)]:
   vals=[(i,int(a[i]),j) for i,j in zip(*np.where(t))]
   out[key][name]=summary(vals,g,w,src)
  print('[OVERLAP]',key,out[key]['one'])
 controls={x:match(g,h,one,empty,r,acts,allowed) for x,r in [('group',None),('narrow',1.25)]}
 print('[CONTROLS]',controls)
 print('[CHECKS]',checks)
 commit('matched8.json',dict(design=digest(D/'match8.md'),program=digest(Path(__file__)),
  source=digest(D/'hazard8.json'),checks=checks,controls=controls,results=out))
if __name__=='__main__':review()
