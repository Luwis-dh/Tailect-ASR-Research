from audit7 import *
def assemble(p):
 t=load(C/(p+'_trace.pt'));b=dict(np.load(C/(p+'.audit.npz')));idx=[t['ks'].index(k[0]) for k in t['token']]
 gap=np.vstack([np.vstack([-v['gap'].numpy()[:,idx],np.full((1,len(idx)),40.)]) if v else np.full((1,len(idx)),40.) for v in t['obs']])
 names=np.array(t['words']);b.pop('w')
 for k in [100,500,1000,1500,2000]:
  path=C/(p+'_ptr'+str(k)+'.npz')
  if not path.exists():continue
  f=np.load(path);v,ofs=f['val'],f['ofs']
  b['p'+str(k)]=np.maximum.reduceat(v,ofs[:-1],axis=0)
  for d in [3,7,12]:
   b['gp'+str(k)+'_'+str(d)]=np.maximum.reduceat(v*d-gap,ofs[:-1],axis=0)
 return b,names
def compare(b,names,show=True):
 a=b['a'];v=b['v'];sel=~v
 raw=b['raw'];d=b['d2000'];ct=b['ctc'];g=b['gap']
 criteria={'raw':raw,'duet':d,'ct':ct,'gap':-g,'combined':-g+3*raw+4*d+.35*ct}
 for i in [100,500,1000,1500,2000]:
  if 'p'+str(i) not in b:continue
  ptr=b['p'+str(i)];gp=b['gp'+str(i)+'_7']
  criteria.update({f'p{i}':ptr,f'gp{i}':gp,f'mix{i}':gp+1.5*raw+1.5*d+.15*ct})
  if i==2000:
   for k in [3,7,12]:
    gp=b['gp2000_'+str(k)]
    criteria.update({f'max{k}':gp+2*raw+2*d+.22*ct.clip(-8,0),f'div{k}':gp+(4*d+2*raw-3.3).clip(-2,1.8)+.2*ct.clip(-8,0)})
 for desc,s in criteria.items():
  print(desc,'all',meters(s,a,np.ones_like(sel))[0],'miss',meters(s,a,sel))
 if 'max7' in criteria and show:
  ids=np.argsort(-np.where(sel,criteria['max7'],-1e5).ravel())[:44]
  for i,j in zip(*np.unravel_index(ids,v.shape)):
   p='dev' if i<585 else 'lock';r=i if i<585 else i-585
   ref=rows(O/'panel'/(p+'.gold.jsonl'))[r]['ref'];out=rows(O/(p+'.V51.jsonl'))[r]['text']
   print('+' if a[i,j] else '-',names[j],ref[:18],out[:18],*[round(float(x[i,j]),2) for x in [criteria['max7'],g,b['gp2000_7'],raw,d,ct]])
if __name__=='__main__':
 torch.set_num_threads(2);b,n=assemble('dev');c,_=assemble('lock');z={k:np.vstack([b[k],c[k]]) for k in b};compare(z,n)
 d,n=assemble('diag')
 for w in ['姐姐','帽子']:
  j=n.tolist().index(w);g=rows(R/'panel'/'diag.gold.jsonl')
  xx=[i for i,t in enumerate(g) if t['word']==w and w not in t['old'] and w in t['cue']]
  if 'gp2000_7' not in d:continue
  for i in xx:print(g[i]['id'],*[round(float(d[k][i,j]),2) for k in ['gap','raw','d2000','ctc','p2000','gp2000_7']])
