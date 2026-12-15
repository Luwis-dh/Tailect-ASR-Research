"""Summarize graded differences. Does not include equal-text rows in either numerator or denominator."""
from pathlib import Path
import sys,json
def calculate(entries,model,subset=None):
 d=[z for z in entries if subset is None or z['cat']==subset]
 g=[(e['grade']['V51'],e['grade'][model],e['judged']) for e in d]
 ans={'n':len(g),'uncertain':[i for a,b,i in g if '?' in (a,b)]}
 for name,accepted in [('target','ABC'),('main_intent','AB'),('whole','A')]:
  rows=[(a in accepted,b in accepted,i) for a,b,i in g if '?' not in (a,b)]
  ans[name]=dict(wins=[i for a,b,i in rows if b and not a],losses=[i for a,b,i in rows if a and not b])
 return ans
if __name__=='__main__':
 entries=json.loads(Path(sys.argv[1]).read_text(encoding='utf8'))
 for model in entries[0]['grade']:
  if model=='V51':continue
  for sub in (None,'ear-d','ear-r','solo-f','solo-p','solo-d'):
   print(model,sub,calculate(entries,model,sub))
