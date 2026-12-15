"""Lexical alias stress test. Secondary subgroup; does not change the main panel score."""
from score import *
def exposed():
 learned=[z for z in rows(P.parent/'learn.jsonl') if z['id'] not in (93063,98279,82597)]
 solo=json.load(open(P.parent/'solo.json'))
 alias={}
 for w in solo:
  assert sum(w in z['ref'] for z in learned)==1
  rules=SYN.get(w)
  alias[w]=dict(rules=rules,covered=sum(bool(re.search(rules,z['ref'])) for z in learned if z['ref']!=w) if rules else 0)
 return alias
def tables(part,methods):
 alias=exposed()
 g=rows(P/(part+'.gold.jsonl'))
 held={k for k,v in alias.items() if not v['covered']}
 known=set(alias)-held
 output=dict(part=part,groups={})
 for label,ws in [('not_in_aliases',held),('accepted_alias_present',known)]:
  variants={}
  for n,method in enumerate(methods):
   name,path=method.split('=',1);pred=rows(Path(path))
   hy={z['id']:norm(z['text']) for z in pred}
   assert len(pred)==len(hy)==len(g)
   stats,e=events(g,[hy[z['id']] for z in g],part,ws,True)
   if n==0:base=e
   before=np.array([int(t[2]) for t in base]);after=np.array([int(t[2]) for t in e])
   stats.update(won=int((after>before).sum()),lost=int((after<before).sum()),hash=sha(Path(path)))
   for sub,choose in [('word',lambda i,w:w),('person',lambda i,w:g[i]['group'])]:
    stats[sub]=bootstrap([choose(i,w) for i,w,_ in e],before,after,np.ones(len(e)),'micro recall')
   for sub,choose in [('magic',lambda z:z['source']=='magic'),('other',lambda z:z['source']!='magic'),('novel',lambda z:not(z.get('near_learn') or z.get('exact_train')))]:
    if sub=='novel' and part!='transfer':continue
    active=[v for i,w,v in e if choose(g[i])]
    stats[sub+'_nr']=[int(sum(active)),len(active)]
   variants[name]=stats
   print(part,label,name,stats['hit'],stats['n'],stats['macro'],stats['won'],stats['lost'],stats['magic_nr'],stats['other_nr'])
  output['groups'][label]=variants
 return output
if __name__=='__main__':
 if len(sys.argv)==1:
  marks=exposed()
  dump('accepted.json',marks)
  print([w for w,d in marks.items() if d['covered']])
 else:
  p=argparse.ArgumentParser()
  p.add_argument('part',choices=['dev','lock','general','transfer']);p.add_argument('methods',nargs='+');p.add_argument('--out',type=Path,required=True)
  a=p.parse_intermixed_args()
  r=tables(a.part,a.methods)
  with a.out.open('x') as f:json.dump(r,f,ensure_ascii=False,indent=1)
