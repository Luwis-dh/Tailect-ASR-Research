"""R07 zero-script supplementary check. Original 64 entries and all added words remain active throughout."""
from coldbuild7 import COLD,OLD
from pool7 import *
from general import NEG,DIG
import tempfile
ALT={'不认识':['不认得','不相识'],'肚子疼':['肚子痛','肚疼','肚痛'],'拉肚子':['闹肚子','腹泻']}
def supported(t,w):return w in t or any(v in t for v in ALT.get(w,[]))
def labels(g,hy,terms):
 out=[]
 for z,v in zip(g,hy,strict=True):
  t=z['ref'];pos=set(z['positive'])&terms
  out.append(dict(chars=len(t),err=L.distance(t,v),n=int(bool(pos)),nword=len(pos),targetN=int(z['target']!=None),
   literal={w for w in pos if w in v},expanded={w for w in pos if supported(v,w)},
   extra={w for w in terms if w in v and not supported(t,w)},
   extra_all14={w for w in COLD|OLD if w in v and not supported(t,w)},
   extra64={w for w in SOLO if w in v and not present(t,w,True)},
   target={z['target']} if z['target'] and z['target'] in v else set(),
   neg=int(subset(t,NEG)!=subset(v,NEG)),digits=int(subset(t,DIG)!=subset(v,DIG)),empty=int(not v)))
 return out
def table(g,b,h,ix):
 q=Counter(rows=len(ix));changes=[]
 for i in ix:
  x,y=b[i],h[i]
  for a in ['chars','err','n','nword','targetN','neg','digits','empty']:q[a]+=y[a]
  q['worse']+=y['err']>x['err'];q['better']+=y['err']<x['err']
  q['added_errors']+=max(0,y['err']-x['err']);q['reduced_errors']+=max(0,x['err']-y['err'])
  for a in ['literal','expanded','extra','extra_all14','extra64','target']:
   q[a]+=len(y[a]);q[a+'_added']+=len(y[a]-x[a]);q[a+'_lost']+=len(x[a]-y[a])
   if x[a]!=y[a]:changes.append([g[i]['id'],a,sorted(y[a]-x[a]),sorted(x[a]-y[a])])
 q=dict(q)
 if ix:q['cer']=ratio(q['err'],q['chars']);q['literal_rate']=ratio(q['literal'],q['nword']);q['expanded_rate']=ratio(q['expanded'],q['nword'])
 return q,changes
def result(part,methods):
 root=D/('cold7.sha256')
 if root.exists():
  for line in root.read_text().splitlines():
   d,p=line.split('  ',1);assert sha(Path(p))==d,p
 info=json.load(open(D/(part+'.json')))
 for n,d in info['files'].items():assert sha(D/n)==d
 g=rows(D/(part+'.gold.jsonl'));ids=[z['id'] for z in g]
 assert ids==[z['id'] for z in rows(D/(part+'.inputs.jsonl'))]
 terms=set(info['words']);out=dict(part=part,models={},files=info['files'])
 areas=dict(all=list(range(len(g))),unique=[i for i,z in enumerate(g) if z['first_script']],positive=[i for i,z in enumerate(g) if z['positive']],unseen=[i for i,z in enumerate(g) if not z['seen_learn']],unseen_positive=[i for i,z in enumerate(g) if z['positive'] and not z['seen_learn']],unrelated=[i for i,z in enumerate(g) if not z['positive']])
 for col in ['cohort','group','source','exposure','target']:
  for x in sorted(set(z[col] for z in g if z[col]!=None)):areas[col+'/'+x]=[i for i,z in enumerate(g) if z[col]==x]
 for w in sorted(terms):areas['word/'+w]=[i for i,z in enumerate(g) if w in z['positive']]
 for m in methods:
  name,path=m.split('=',1);f=Path(path)
  predictions=rows(f)
  raw={z['id']:norm(z['text']) for z in predictions}
  assert len(raw)==len(predictions)==len(g) and set(raw)==set(ids) and name not in out['models']
  hy=[raw[i] for i in ids];h=labels(g,hy,terms)
  if not out['models']:out['base']=name;base=h;orig=hy
  stats={k:table(g,base,h,ix)[0] for k,ix in areas.items()};q=stats['all']
  d=table(g,base,h,areas['all'])[1]
  per={w:dict(n=stats['word/'+w].get('nword',0),hit=stats['word/'+w].get('literal',0),extra=sum(w in x['extra'] for x in h),extra_added=sum(w in x['extra']-y['extra'] for x,y in zip(h,base)),extra_lost=sum(w in y['extra']-x['extra'] for x,y in zip(h,base))) for w in sorted(terms)}
  out['models'][name]=dict(file=sha(f),tables=stats,words=per,changes=d,changed_rows=[u for u,a,b in zip(ids,hy,orig) if a!=b])
  print(name,'L',q['literal'],q['nword'],'expanded',q['expanded'],'extra',q['extra'],q['extra_added'],q['extra_lost'],'trap',q['target'],q['targetN'],'char',q['err'],q['chars'],'+/-',q['added_errors'],q['reduced_errors'])
 return out
def test():
 for part in ['cold','coldold']:
  g=rows(D/(part+'.gold.jsonl'))
  with tempfile.TemporaryDirectory(dir=D) as d:
   ms=[]
   for k in ('empty','real','trap'):
    path=Path(d)/(k+'.jsonl')
    with path.open('x') as f:
     for z in reversed(g):
      text=z['ref'] if k=='real' else (z['target'] or '') if k=='trap' else ''
      f.write(json.dumps(dict(id=z['id'],text=text))+'\n')
    ms.append(k+'='+str(path))
   r=result(part,ms)
   a,b,c=[r['models'][k]['tables']['all'] for k in ['empty','real','trap']]
   assert a['err']==a['chars'] and a['literal']==0
   assert b['literal']==b['expanded']==b['nword'] and not b['extra'] and not b['err']
   assert c['target']==c['targetN']
if __name__=='__main__':
 if len(sys.argv)==1:test()
 else:
  p=argparse.ArgumentParser()
  p.add_argument('part',choices=['cold','coldold']);p.add_argument('methods',nargs='+');p.add_argument('--out',type=Path,required=True)
  a=p.parse_intermixed_args()
  out=result(a.part,a.methods)
  with a.out.open('x') as f:json.dump(out,f,ensure_ascii=False,indent=1,allow_nan=False)
  print('[DONE]',sha(a.out))
