from common7 import *
from rival import ctcpath as ct
def arrays(p):
 z=np.load(C/(p+'.npz'));w=z['words'];ofs=z['offsets'];b=load(C/(p+'_trace.pt'))
 gold=rows((O if p!='diag' else R)/'panel'/(p+'.gold.jsonl'))
 a=np.array([[u in t['ref'] for u in w] for t in gold]);v=np.array([[u in norm((t or {}).get('hyp','')) for u in w] for t in b['obs']])
 gap=np.stack([-t['gap'].amax(0).numpy() if t and len(t['gap']) else np.full(len(b['ks']),40.) for t in b['obs']])[:,[b['ks'].index(k[0]) for k in b['token']]]
 def mx(x):return np.maximum.reduceat(x,ofs[:-1],axis=0)
 c=ct.evidence(z,ct.hidden(p,z),ct.head())
 d={f'd{i}':mx(np.load(C/(p+'_duet'+str(i)+'.npy'))) for i in [100,500,1000,1500,2000] if (C/(p+'_duet'+str(i)+'.npy')).exists()}
 return dict(w=w,a=a,v=v,gap=gap,relmx=mx((z['scores']-z['cut'])/z['sd']),**c,**d)
def meters(score,y,sel):
 yy=y[sel];order=np.argsort(-score[sel]);r=yy[order];o=np.cumsum(r);bad=np.cumsum(~r)
 return [round(float(np.mean(o[r]/(np.flatnonzero(r)+1))),4) if sum(yy) else None]+[int(r[bad<=i].sum()) for i in (0,1,5,10,25)]
def summary(b):
 a,v,gap=b['a'],b['v'],b['gap']
 sel=~v
 print('N',a.sum(),(a&sel).sum(),(v&~a).sum())
 for name,score in {**{k:b[k] for k in ('raw','d100','d500','d1000','d2000','ctc','rel','broad','mix','weak') if k in b},'LM':-gap,'LM+raw':-gap+8*b['raw'],'LM+ctc':-gap+.45*b['ctc'],'LM+weak':-gap+.45*b['weak'],'LM+duet':-gap+9*b.get('d1000',0),'LM+all':-gap+.40*b['ctc']+3*b['raw']+4*b.get('d1000',0)}.items():
  print(name,(a&sel&(score==score.max(1,keepdims=True))).sum(),meters(score,a,sel))
 for cutoff in [1,2,3,4,6,8,11,15]:
  u=sel&(gap<=cutoff)
  print('gap', cutoff,'TP/FP', (a&u).sum(),(~a&u).sum())
if __name__=='__main__':
 torch.set_num_threads(2)
 bs=[]
 for p in ['dev','lock','diag']:
  b=arrays(p);bs.append(b);np.savez(C/(p+'.audit.npz'),**b)
  if p=='lock':summary({k:np.concatenate([x[k] for x in bs]) for k in b if k!='w'})
  if p=='diag':
   gold=rows(R/'panel'/'diag.gold.jsonl');hyp=load(C/'diag_trace.pt')['obs']
   for u in ['姐姐','帽子']:
    j=b['w'].tolist().index(u)
    ix=[i for i,z in enumerate(gold) if z['word']==u and not b['v'][i,j] and u in z['cue']]
    print(u,len(ix))
    for i in ix[:22]:
     print(gold[i]['id'],gold[i]['ref'][:18],hyp[i]['hyp'][:18],[round(float(b[k][i,j]),3) for k in ['raw','relmx','d1000','ctc','gap'] if k in b])
