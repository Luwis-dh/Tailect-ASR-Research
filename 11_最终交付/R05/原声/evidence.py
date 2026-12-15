"""Hash-only view of training examples, decisions and ranks. No source audio paths or scripts."""
from draw import *
def main():
 x=load(D/'alias.jsonl')
 labels=(D/'alias_pre.txt').read_text().splitlines()
 y=load(D/'inputs.jsonl')
 t=np.load(D.parent/'mine.speech.npy')
 loc=np.load(D.parent/'mine.speech.loc.npy')
 assert t.shape==(70,10)
 g={z['id']:z for z in load(D/'gold.jsonl') if z['q']=='q01'}
 notes=[]
 for z,l in zip(x,labels):
  i,a,b,c,p=l.split()
  assert z['id']=='A%02d'%int(i)
  notes.append(dict(id=z['id'],i=z['i'],word=z['k'],src=z['src'],sp=z['sp'],label=a,heard=p,start=round(z['start']+float(b),3),end=round(z['start']+float(c),3)))
 sp={z['sp'] for z in notes if z['label']=='y' and z['sp']}
 overlap=[z['id'] for z in g.values() if z['form'] and z['sp'] in sp]
 assert set(overlap)=={'M007','M015'}
 npairs=0;strict=[]
 for i,u in enumerate(y):
  z=g[u['id']]
  if not z['ambiguous'] and z['id'] not in ('M055','M086','M007','M015'):
   strict.append((float(t[i,0]),z['form']))
 print('strict speech AP',np.mean([(1+sum(v>b and a for v,a in strict))/(1+sum(v>b for v,a in strict)) for b,y1 in strict if y1]))
 print('strict speech H10',sum(a for v,a in sorted(strict,reverse=True)[:10]))
 save(D/'alias.audit.jsonl',notes)
 save(D/'speech.audit.jsonl',[dict(id=z['id'],scores=a.tolist(),loc=b.tolist()) for z,a,b in zip(y,t,loc)])
if __name__=='__main__':main()
