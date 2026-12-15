"""Only grouped counters leave the machine. Never emit private transcript or digit strings."""
from score import *
# 对照分层，仅折叠汉字的单位数字写法，不猜测数词边界、单位、幺或谐音。
def numeric(t):
 return [x.translate(str.maketrans("零〇一二两三四五六七八九","001223456789")) for x in re.findall('['+DIG+']+',t)]
def negative(t):
 return subset(t,NEG)
def protect(methods):
 g=rows(P/'general.gold.jsonl')
 result={}
 mixed=[z['ref'] for z in g]
 refs=[numeric(t) for t in mixed]
 bias=[negative(t) for t in mixed]
 for name,spec in enumerate(methods):
  key,path=spec.split('=',1);pred=rows(Path(path))
  h={z['id']:norm(z['text']) for z in pred}
  assert len(h)==len(pred)==len(g)
  hyp=[h[z['id']] for z in g]
  ret={}
  if not name:orig=hyp
  for sub,keep in [('all',lambda z:True),('phone',lambda z:'110' in z['source']),('ordinary',lambda z:'110' not in z['source']),('other_sources',lambda z:'110' not in z['source'] and z['source']!='magic')]:
   ix=[i for i,z in enumerate(g) if keep(z)]
   for typ,fun,ref in [('digits',numeric,refs),('neg',negative,bias)]:
    ids=[i for i in ix if ref[i]]
    off=[i for i in ix if not ref[i]]
    now=[fun(hyp[i]) for i in ids];gold=[ref[i] for i in ids];old=[fun(orig[i]) for i in ids]
    ret[sub+'_'+typ]=dict(n=len(ids),changed=sum(x!=y for x,y in zip(now,old)),diff=sum(x!=z for x,z in zip(now,gold)),lost=sum(x!=z==y for x,y,z in zip(now,old,gold)),won=sum(y!=z==x for x,y,z in zip(now,old,gold)),absent=len(off),insert=sum(bool(fun(hyp[i])) for i in off),new_insert=sum(bool(fun(hyp[i])) and not fun(orig[i]) for i in off),fixed_insert=sum(bool(fun(orig[i])) and not fun(hyp[i]) for i in off))
  result[key]=ret
 return result
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('methods',nargs='+');p.add_argument('--out',type=Path,required=True)
 a=p.parse_intermixed_args()
 result=protect(a.methods)
 with a.out.open('x') as f:json.dump(result,f,indent=1)
 for k,v in result.items():print(k,[(x,z['diff'],z['n'],z['won'],z['lost'],z['new_insert']) for x,z in v.items()])
