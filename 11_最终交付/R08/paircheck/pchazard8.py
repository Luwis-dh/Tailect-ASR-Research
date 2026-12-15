"""Random order, exact subset expectation, fixed known word, timing and extra-alert risk."""
from pcposition8 import *
from pcsource8 import bridge
KS=(1,2,4,8,16,32,64,112)
def hitrate(n,offset):
 rows=[]
 for m in range(n+1):
  counts=[]
  for k in KS:
   u=k-offset
   den=math.comb(n,u)
   counts.append((den-math.comb(n-m,u))/den)
  rows.append(counts)
 x=np.array(rows,dtype='f8')
 assert np.all(x[:,1:]>=x[:,:-1]) and np.all(x[0]==0) and np.all(x[1:,-1]==1)
 assert np.allclose(x[1],(np.array(KS)-offset)/n)
 return x

def bytime(score,mask,anchor,rule):
 valid=anchor>=0;chosen=score[np.arange(len(anchor)),anchor]
 def tests(ok):
  other=ok.copy()
  other[np.arange(len(anchor)),anchor]=False
  assert np.all(valid)
  a=other&mask;b=other&~mask
  all8=rule[other.sum(1)]
  early=rule[a.sum(1)]
  late=rule[b.sum(1)]
  cross=early+late-all8
  assert np.all(cross>=-1.e-12)
  return dict(any=all8,here=early,elsewhere=late,only_here=all8-late,
     only_else=all8-early,both=cross,expected_count=other.sum(1)[:,None]*rule[1])
 return tests,chosen

def means(value,rows):
 return np.round(value[rows].mean(0),7).tolist()


def frame_label(k,g,w,q,idx):
 return dict(n=int(idx.sum()),groups=len({g[i]['group'] for i in np.flatnonzero(idx)}),
           kinds=len({w[j] for j in q[idx] if j>=0}) if k=='one' else 0)

@torch.inference_mode()
def find():
 no_cuda();ready()
 from gridapi8 import GridScorer
 g,w,src,d,sim=old('proxy');h=tensor('practice',g)
 tr,bg=train();conv=bridge(tr);seen=set(conv.values())
 back={conv[j] for j in bg}
 y=np.array([[t in r['ref'] for t in w] for r in g])
 one=y.sum(1)==1;empty=~y.any(1)
 a=y.argmax(1);a[~one]=-1
 bkg=np.load(D/'private_bg_old.npz',allow_pickle=False)
 assert digest(D/'private_bg_old.npz')=='878516a60bc502fdcfd6fbffb4410b8cf3528b2ec31119d82d2d5c8fa69476ce'
 assert not bkg['y'][:,:112].any()
 assert {conv[tr[i]['group']] for i in bkg['ids']}==back
 bgx=bkg['score'][:,:112];mx=bgx.max(1)
 gates={'full1':np.sort(mx)[-2],'full10':np.sort(mx)[-13],'single1':np.sort(bgx.ravel())[-135]}
 report_gates={k:dict(value=float(v),empty_active=int((mx>v).sum()),individual=int((bgx>v).sum())) for k,v in gates.items()}
 bank={v['word']:v for v in jsondata('banks/proxy.json')['config']['entries']}
 keys=torch.from_numpy(np.stack([np.frombuffer(base64.b64decode(bank[t]['sound8']),dtype='<f2').reshape(16,384) for t in w])).float()
 api=GridScorer(checked('rival/grid8/gridB.pt'),device='cpu',hear_sha=HSHA)
 api.register(keys)
 head=load(checked('models/hearB.pt'))
 hfile=R/'core/word8.py'
 assert digest(hfile)=='8da86689c2fe4c7b009289c22775332de9bb65656f91a7bdb161fb058056aaf2'
 arr=np.load(D/'private_oldscores.npz',allow_pickle=False)
 assert digest(D/'private_oldscores.npz')=='373869456878f2b4864f642b42fab51d0d2fdb2b9cdbb2c535e4b967e381d4df'
 prev=arr['s'][:,174:];assert prev.shape==(615,112)
 legacy=R/'training/heard01/proxy/gridB.npz'
 z=np.load(legacy,allow_pickle=False)
 assert z['qid'].tolist()==[str(x['id']) for x in g] and z['rid'].tolist()==w
 x=np.zeros_like(prev);region=np.zeros_like(prev,dtype=bool);has=np.zeros(len(g),bool);local=x.copy()
 for i,r in enumerate(g):
  value=api(h[i].float()).numpy()
  x[i]=value.max(0)
  if not one[i]:continue
  sentence=r['ref'];word=w[a[i]];n=len(word)
  positions,unknown=anchors_for(head,r,h[i])
  if positions is None:continue
  has[i]=True
  axis=np.arange(len(value));mask=np.zeros(len(axis),bool)
  for j in range(len(sentence)-n+1):
   if sentence[j:j+n]==word:mask|=(axis>=positions[j]-2)&(axis<=positions[j+n-1]+2)
  assert mask.any()
  local[i]=value[mask].max(0)
  region[i]=mask[value.argmax(0)]
 err=float(abs(x-prev).max())
 assert np.isfinite(x).all() and err<.001
 aligned=one&has
 here=aligned&region[np.arange(len(a)),a];outside=aligned&~here
 new=np.array([t['group'] not in seen for t in g])
 independent=np.array([t['group'] not in back for t in g])
 two=np.array([j>=0 and len(w[j])==2 for j in a])
 scenarios={'one':one,'near':here,'far':outside,'two':one&two,'new':one&new,
   'apart':one&independent,'empty':empty,'empty_apart':empty&independent,'empty_new':empty&new}
 rules=hitrate(111,1);blanks=hitrate(112,0)
 assert (one&empty).sum()==0 and (here|outside).sum()==aligned.sum()
 curves={}
 for key,sel in scenarios.items():
  if not sel.any():continue
  bare=key.startswith('empty')
  item=frame_label('empty' if bare else 'one',g,w,a,sel)
  if bare:
   item['alert']={k:means(blanks[(x>v).sum(1)],sel) for k,v in gates.items()}
  else:
   q=a[sel];chosen=np.arange(len(q));s=x[sel]
   pred,original=bytime(s,region[sel],q,rules)
   rank=pred(s>=original[:,None])
   previous=z['score'][sel]
   item['ties']=int(((s==original[:,None]).sum(1)>1).sum())
   def show(d):
    return {k:means(v,has[sel] if k not in ('any','expected_count') else np.ones(len(v),bool)) for k,v in d.items() if has[sel].any() or k in ('any','expected_count')}
   item['aligned']=int(has[sel].sum())
   item['rank']=show(rank)
   item['strict']=means(pred(s>original[:,None])['any'],np.ones(len(s),bool))
   item['legacy']=means(pred(previous>=previous[chosen,q,None])['any'],np.ones(len(s),bool))
   zone=local[sel]
   if has[sel].any():item['known_region']=means(pred(zone>=zone[chosen,q,None])['any'],has[sel])
   item['alert']={}
   for k,v in gates.items():
    active=original>v
    cube=pred(s>v)
    card=dict(active=int(active.sum()),joint=show(cube))
    for label,sub in [('active_extra',active),('inactive_extra',~active)]:
     if sub.any():card[label]=means(cube['any'],sub)
    item['alert'][k]=card
  curves[key]=item
  print('[CURVE]',key,item['n'],item['groups'],item['kinds'],*[item['alert'][t][-1] if bare else item['alert'][t]['joint']['any'][-1] for t in gates])
 files={'scores':D/'private_oldscores.npz','background':D/'private_bg_old.npz','legacy':legacy,'position':hfile,'program':Path(__file__),'pre':D/'hazard8.md'}
 commit('hazard8.json',dict(order=KS,source={k:digest(v) for k,v in files.items()},gates=report_gates,err=err,
   counts=dict(one=int(one.sum()),no=int(empty.sum()),many=int((~one&~empty).sum()),events=int(y.sum()),aligned=int(aligned.sum())),
   result=curves))
if __name__=='__main__':find()
