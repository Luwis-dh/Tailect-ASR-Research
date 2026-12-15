"""Decompose the short-clip single vs batched discrepancy using four fixed preprocessing paths."""
from pcsstat8 import *
from itertools import combinations
def contrast(d):
 a,b,c,e=[np.stack(d[z]) for z in 'ABCD']
 assert a.shape==b.shape==c.shape==e.shape==(40,2,2)
 table={}
 for k,v in zip('ABCD',[a,b,c,e]):
  table[k]={name:float(x.mean()) for name,x in met(v).items() if name in ('hit','both','tied','anchor')}
 s={k:np.sign(np.stack(d[k])) for k in 'ABCD'}
 def count(mask):return int(mask.sum())
 flips={k+l:count(s[k]!=s[l]) for k,l in combinations('ABCD',2)}
 diverge=s['A']!=s['D']
 same=s['A']==s['D']
 transitions=dict(ba_cd=count(diverge&(s['A']==s['B'])&(s['C']==s['D'])),ba=count(diverge&(s['A']==s['B'])),
   cd=count(diverge&(s['C']==s['D'])),new_b=count(same&(s['B']!=s['A'])),new_c=count(same&(s['C']!=s['D'])))
 return dict(n=40,questions=int(a.size),table=table,flips=flips,onDisagreement=transitions)
@torch.inference_mode()
def report():
 from gridapi8 import GridScorer
 q=ready();g,_=train();h=tensor('augment',g)
 model=GridScorer(checked('rival/grid8/gridB.pt'),device='cpu',hear_sha=HSHA)
 prev=np.load(D/'private_single.npz',allow_pickle=False)
 rerun=np.load(D/'private_replay.npz',allow_pickle=False)
 gpu=np.load(D/'private_isolated.npz',allow_pickle=False)
 assert np.array_equal(prev['ids'],rerun['ids'])
 ids=prev['ids'];ix=prev['starts'];choose=prev['selected'];raw=gpu['tape'][:,0]
 m1,m2=lens(raw);change=m1[ids]!=m2[ids]
 assert not (timecount(m1[ids])!=timecount(m2[ids])).any()
 prior=json.loads((D/'single8.json').read_text(encoding='utf8'))
 states={'A':prev['solo'],'B':rerun['fixed'],'C':rerun['effective'],'D':gpu['h'][ids]}
 assert np.array_equal(states['B'][~change],states['C'][~change])
 assert np.array_equal(states['B'][ix],prev['padded']) and np.array_equal(states['C'][ix],prev['effective'])
 subsets=dict(all=np.ones_like(change),first=np.isin(np.arange(len(ids)),ix),extra=change,same=~change)
 subsets['followup']=~subsets['first']
 result={}
 for i,mode in enumerate(['cut','trim']):
  z={k:v[:,i] for k,v in states.items()};t={k:torch.from_numpy(v).float() for k,v in z.items()}
  cos={name:{a+b:cosine(z[a][sel],z[b][sel]) for a,b in combinations('ABCD',2)} for name,sel in subsets.items()}
  print('[COS]',mode,[k+'='+str(round(v['mean'],6)) for k,v in cos['all'].items()])
  trials=defaultdict(lambda:defaultdict(list))
  for index,f in enumerate(choose):
   r=q[f];n=len(r['words']);k=ix[index];size=8 if n==2 else 6
   for tag,pos,wave in ([('lex',1,False),('wave',1,True)] if n==2 else [('near',1,False),('far',2,False)]):
    for condition,keys in t.items():trials[tag][condition].append(direct(h,model,r,keys[k:k+size],pos,wave))
  scores={k:contrast(d) for k,d in trials.items()}
  for k,v in scores.items():
   assert v['flips']['AD']==prior['result'][mode]['scores'][k]['changed']
   print('[FLIPS]',mode,k,v['flips'],v['onDisagreement'])
  result[mode]=dict(cosine=cos,scores=scores)
 files={k:digest(D/k) for k in ['pcreplay8.py','pcrstat8.py','replay8.md','private_replay.npz','single8.json','private_isolated.npz']}
 commit('replay8.json',dict(result=result,distribution={k:int(v.sum()) for k,v in subsets.items()},sources=files))
if __name__=='__main__':report()
