"""One person teaches all three. Keep A query fixed, vary B/C, check stricter duration strata."""
from pcscore8 import *
from pcstats8 import met,meta,summaries
def aslen(p,triples):
 spans=[];gaps=[];parts=[]
 for r in triples:
  n=len(r['words'][0]);k=r['k'];a=[];b=[];c=[]
  for j,i,l,t in r['pos']:
   q=p[j]
   a.append(t-l);b.append(q[i+n-1]-q[i]);c.append(q[i]+q[i+1]-2*l if k==0 else 2*t-q[i+n-1]-q[i+n-2])
  spans.extend(a);gaps.extend(b);parts.extend(c)
 return [np.array(t).reshape(len(triples),2,3) for t in [spans,gaps,parts]]
def key(v):return v.ravel()
def run(mode):
 plan=ready();g,_=train();tri=[v for v in plan if v['kind']=='triplet'];p=pos()
 lex,stem,speakers,aux=meta(plan,tri,g);w,c,x=aslen(p,tri)
 mats=np.load(D/f'private_{mode}.npz')
 rows=np.array([plan[i]['kind']=='triplet' for i in mats['row']])
 u=mats['whole'][rows&(mats['comp']==1),:,0,:]
 v=mats['whole'][rows&(mats['comp']==2),:,0,:]
 assert u.shape==v.shape==(543,2,2)
 def rate(s):return (s>0)+.5*(s==0)
 def diff(y):return abs(y[:,:,0]-y[:,:,2])-abs(y[:,:,0]-y[:,:,1])
 def equal(y):return y[:,:,1]==y[:,:,2]
 def closer(y):return rate(diff(y))
 arr=np.load(D/'private_spectrum.npz',allow_pickle=False)['dist']
 assert arr.shape==(4,2,543,2,3)
 def get(k):return rate(arr[k,1]-arr[k,0])
 mfcc=get(0)
 data={
  'widthBias':closer(w),'gapBias':closer(c),'durationBias':closer(x),
  'mfcc':mfcc[:,:,0],'shared':mfcc[:,:,1],
  'mfccMinusShared':mfcc[:,:,0]-mfcc[:,:,1],
  'mfccDelayMinusShared':get(3)[:,:,0]-get(3)[:,:,1],
  'winAB':rate(u[:,:,0]),'winAC':rate(v[:,:,0]),'gap':rate(v[:,:,0])-rate(u[:,:,0]),
  'margin':v[:,:,0]-u[:,:,0],
  'acousticPreference':rate(v[:,:,0]-u[:,:,0])}
 data={k:key(v) for k,v in data.items()}
 equalAB=diff(w)==0
 both=np.broadcast_to(equalAB.all(1,keepdims=True),equalAB.shape)
 strict=equal(w)&equal(c)
 exact=equal(w)&equal(x)
 flags={'all':np.ones(w.shape[:2],bool),'both_equalError':both,'near_tighter':diff(w)>0,
   'far_tighter':diff(w)<0,'equal_error':equalAB,'equal_width':equal(w),'equal_gap':equal(c),'equal_width_gap':strict,
   'equal_char':equal(x),'equal_width_char':exact,'all_three':strict&equal(x),
   'sameWidthABC':equal(w)&(w[:,:,0]==w[:,:,2])}
 for n,m in [('first',aux['first']),('last',aux['last']),('two',aux['two']),('strong',aux['close'])]:
  flags[n]=np.broadcast_to(m[:,None],equalAB.shape)
  flags[n+'_strict']=flags[n]&strict
 flags={k:key(v) for k,v in flags.items()}
 result=summaries(flags,data,np.repeat(stem,2),np.repeat(speakers,2,axis=0))
 for k,r in result.items():
  mask=flags[k].reshape(-1,2);r['trios']=int(mask.any(1).sum())
  if r['trios']<40:
   for t in ('stemCI','speakerCI'):r.pop(t,None)
  z=r['means']
  print('[LENGTH]',mode,k,r['n'],r['trios'],*(f'{z[n]:.4f}' for n in ['widthBias','mfccMinusShared','winAB','winAC','gap']))
 versions=['pclength8.py','length8.md','private_spectrum.npz','selection8.json',f'private_{mode}.npz']
 commit('length_'+mode+'.json',dict(mode=mode,result=result,sources={k:digest(D/k) for k in versions}))
if __name__=='__main__':
 for m in sys.argv[1:]:run(m)

