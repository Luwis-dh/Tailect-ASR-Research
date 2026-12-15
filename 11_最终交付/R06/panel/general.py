from make import *
import soundfile as sf
import numpy as np
DIG='零〇一二两三四五六七八九十百千万亿0123456789'
NEG='不没无未非否勿别莫'
def build():
 a=rows(Path('R04/second.jsonl'))
 chosen=[r for r in a if r['src']!='magic']
 s=set()
 for rx,n in [(f'[{DIG}]',80),(f'[{NEG}]',80),('.',83)]:
  q=sorted([z for z in a if z['src']=='magic' and z['id'] not in s and re.search(rx,z['ref'])],key=lambda z:h('6control'+z['id']))[:n]
  s.update(z['id'] for z in q);chosen+=q
 assert len(chosen)==len(set(z['id'] for z in chosen))==600
 items=[];gold=[]
 for j,z in enumerate(sorted(chosen,key=lambda z:h(z['id']))):
  x=z['ref'];cw=hits(x,WORDS|SPECIAL);f=hits(x,FOIL)
  k='hard' if HARD.intersection(cw) else 'foil' if f else 'other' if cw else 'negative'
  items.append(dict(id=z['id'],audio=z['audio']))
  gold.append(dict(id=z['id'],ref=x,group=z['sp'] or h(z['id'])[:16],known=z['known'],source=z['src'],sec=z['sec'],pcm=z['pcm'],keywords=cw,foils=f,kind=k))
 lines('general.gold.jsonl',gold);lines('general.inputs.jsonl',items)
 summary=dict(n=len(chosen),sources=Counter(z['src'] for z in chosen),seconds=round(sum(z['sec'] for z in chosen),3),numbers=sum(bool(re.search('['+DIG+']',z['ref'])) for z in chosen),negation=sum(bool(re.search('['+NEG+']',z['ref'])) for z in chosen),files={p:sha(P/p) for p in ['general.gold.jsonl','general.inputs.jsonl']})
 print(summary);dump('general.json',summary)
if __name__=='__main__':build()
