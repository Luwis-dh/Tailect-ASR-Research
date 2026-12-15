"""Both options are re-combined. Verify direct margins against the four-template identity."""
from pcscore8 import *
from pcstats8 import summaries,meta

def masks(rows,g,p):
 lex,stem,groups,aux=meta(rows,rows,g)
 assert lex.all() and len(rows)==328
 lengths=[]
 for z in rows:
  for j,i,l,r in z['pos']:
   mid=p[j][i]+p[j][i+1]
   lengths.append([mid-2*l,2*r-mid])
 lengths=np.array(lengths).reshape(328,2,2,2)
 same=(lengths[:,:,0]==lengths[:,:,1]).all(2)
 flags={'all':np.ones_like(same),'equal_parts':same,'both_equal_parts':np.broadcast_to(same.all(1,keepdims=True),same.shape)}
 for k in ('first','last','seg','close','rare'):
  a=np.broadcast_to(aux[k][:,None],same.shape)
  flags[k]=a
  if k in ('first','last'):flags[k+'_equal']=a&same
 return np.repeat(stem,2),np.repeat(groups,2,0),flags

def report(mode,arr,stem,groups,flags):
 z={k:v.ravel() for k,v in flags.items()}
 matrix={}
 for key,v in arr.items():
  assert v.shape==(328,2,2) and np.isfinite(v).all()
  d={(key+'_hit'):((v>0)+.5*(v==0)).mean(-1),(key+'_both'):(v>0).all(-1),
     key+'_reverse':(v<0).all(-1),key+'_tie':(v==0).mean(-1),key+'_margin':v.mean(-1)}
  matrix.update({a:b.ravel() for a,b in d.items()})
 if 'wave' in arr:
  matrix['loss']=matrix['base_hit']-matrix['wave_hit']
  matrix['featGap']=matrix['hidden_hit']-matrix['wave_hit']
 out=summaries(z,matrix,stem,groups)
 for k,r in out.items():
  r['pairs']=int(flags[k].any(-1).sum())
  if r['pairs']<40:
   for v in ('stemCI','speakerCI'):r.pop(v,None)
  m=r['means']
  print('[TEST]',mode,k,r['pairs'],r['n'],*[round(m[v],4) for v in ['base_hit','hidden_hit','wave_hit','wave_both'] if v in m])
 return out

def direct(mode,h,q,refs,model):
 results=[]
 for i,r in enumerate(q):
  pieces=[]
  for sp in [0,1]:
   loc=2-2*sp
   keys=refs[i,4+2*sp:6+2*sp]
   if r['k']:keys=keys.flip(0)
   d=decision(h,keys,r['pos'][loc:loc+2],model)
   pieces.append(d[0][0])
  results.append(pieces)
 return np.array(results)

@torch.inference_mode()
def run(mode):
 assert mode in ['inside','cut','trim']
 tic=time.monotonic()
 plan=ready();g,_=train();p=pos()
 q=[r for r in plan if r['kind']=='lex']
 stem,groups,flags=masks(q,g,p)
 f=D/f'private_{mode}.npz'
 buf=np.load(f,allow_pickle=False)
 keep=np.flatnonzero([plan[j]['kind']=='lex' for j in buf['row']])
 assert np.array_equal(buf['row'][keep],[i for i,x in enumerate(plan) if x['kind']=='lex'])
 scores=buf['whole'][keep]
 assert scores.shape==(328,2,6,2)
 origin=scores[:,:,0]
 sign=np.where(flags['first'],1,-1)[:,:,None]
 def exchange(i,j):
  err=np.max(np.abs(scores[:,:,i]+scores[:,:,j]-origin))
  assert err<.0001
  return (scores[:,:,j]-scores[:,:,i])*sign,float(err)
 hidden,e=exchange(1,2)
 arr={'base':origin,'hidden':hidden}
 checks={'hidden':e}
 if mode!='inside':
  from gridapi8 import GridScorer
  wave,u=exchange(4,5)
  paths=D/'private_isolated.npz'
  src=np.load(paths,allow_pickle=False)
  assert str(src['sig'])=='ce3fb033a85949aeb93cca8f2c60807a993ec245228f28e10a810002bb3c905f'
  ix=[];start=0
  for r in plan:
   n=len(r['words'])*2+4*(r['kind']=='lex')
   if r['kind']=='lex':ix.append(np.arange(start,start+n))
   start+=n
  assert start==5882
  ix=np.stack(ix);good=src['tape'][ix,3].astype(bool)
  flags['origOK']=good[:,:4].reshape(328,2,2).all(-1)
  flags['bothOK']=flags['origOK']&good[:,4:].reshape(328,2,2).all(-1)
  assert np.array_equal(flags['origOK'],buf['valid'][keep])
  refs=torch.from_numpy(src['h'][ix,int(mode=='trim')]).float()
  h=tensor('augment',g)
  scorer=GridScorer(checked('rival/grid8/gridB.pt'),device='cpu',hear_sha=HSHA)
  alt=direct(mode,h,q,refs,scorer)
  err=float(np.max(abs(alt-wave)))
  assert err<.0003
  checks.update(wave=u,direct=err,signChanged=int(((alt>0)!=(wave>0)).sum()),feature=digest(paths))
  arr['wave']=alt
 out=report(mode,arr,stem,groups,flags)
 print('[DONE]',mode,round(time.monotonic()-tic,2))
 commit('hybrid_'+mode+'.json',dict(mode=mode,program=digest(Path(__file__)),plan=digest(D/'hybrid8.md'),
  checks=checks,values=out,scores=digest(f),summary=digest(D/f'metrics_{mode}.json')))
if __name__=='__main__':
 for mode in sys.argv[1:]:run(mode)
