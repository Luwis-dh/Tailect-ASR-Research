"""Model-free checks before unsealing."""
from score7 import *
import tempfile
def test():
 assert assign('妈妈和爸爸',{'父母','爸爸'},True)=={'爸爸'}
 assert assign('今年',{'今天'},True)==set()
 assert assign('我姐',{'姐姐'},True)=={'姐姐'}
 assert not assign('我姐夫',{'姐姐'},True)
 assert not assign('上学期',{'上学'},True)
 assert not assign('苹果手机',{'苹果'},True)
 assert assign('上年',{'去年'},True)=={'去年'}
 assert not assign('上年',{'去年'},False)
 for part in ('fresh','foil'):
  g=rows(D/(part+'.gold.jsonl'))
  with tempfile.TemporaryDirectory(dir=D) as t:
   ms=[]
   for k in ('empty','verbatim','bait'):
    p=Path(t)/(k+'.jsonl')
    with p.open('x') as f:
     for z in reversed(g):
      text='' if k=='empty' else z['ref'] if k=='verbatim' else (z.get('target') or '')
      f.write(json.dumps(dict(id=z['id'],text=text),ensure_ascii=False)+'\n')
    ms.append(k+'='+str(p))
   out=result7(part,ms)
   item=out['models'];a,r,b=(item[k]['scan64']['all'] for k in ('empty','verbatim','bait'))
   assert a['err']==a['chars'] and not a['extended'] and not a['literal']
   assert r['err']==0 and r['literal']==r['rawN'] and r['extended']==r['strict']==r['eligibleN'],r
   assert not r['extra'] and not r['extra_raw']
   assert b['targeted']==b['targetN'] and b['specified']==b['specifiedN']
   print(part,'ok')
if __name__=='__main__':test()
