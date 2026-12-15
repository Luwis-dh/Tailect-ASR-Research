"""Blind, paired, supplementary transcript review. Reviewed rows exclude phone and ambiguous auditory labels."""
from score import *
def selected(part):
 heard=[(z['index'],z['id'],z['word'],z['rough'],'ear-'+z['type']) for z in rows(P/'ear.jsonl') if z['part']==part and z['type'] in ('d','r')]
 if part=='lock':
  heard += [(z['index'],z['id'],z['word'],z['rough'],'solo-'+z['audition']) for z in rows(P/'triplets.jsonl') if z['audition']!='u']
 return sorted(heard)
def build(names):
 seed=h(''.join(sha(P.parent/f'{part}.{name}.jsonl') for part in ('lock','transfer') for name in names))
 items=[]
 for part in ('lock','transfer'):
  g=rows(P/(part+'.gold.jsonl'))
  pred={n:{z['id']:norm(z['text']) for z in rows(P.parent/f'{part}.{n}.jsonl')} for n in names}
  for i,idx,word,rough,cat in selected(part):
   z=g[i];assert z['id']==idx and '110' not in z['source'] and word in z['ref']
   text={n:pred[n][idx] for n in names}
   variants=sorted(set(text.values()),key=lambda s:h(seed+idx+s))
   if len(variants)==1:continue
   items.append(dict(part=part,i=i,id=idx,ref=z['ref'],word=word,rough=rough,cat=cat,text=variants,mapping={n:variants.index(t) for n,t in text.items()}))
 return sorted(items,key=lambda z:h(seed+'order'+z['id']))
def reveal(items,grades):
 # A target and main intent correct, B target with incidental loss, C target with serious error,
 # X target incorrect or missing, ? too ambiguous to adjudicate. Only changed pairs are comparable.
 assert len(items)==len(grades),(len(items),len(grades))
 results=[]
 for no,(z,labels) in enumerate(zip(items,grades)):
  assert len(z['text'])==len(labels) and set(labels)<=set('ABCX?'),(no+1,labels)
  results.append(dict(part=z['part'],index=z['i'],word=z['word'],cat=z['cat'],grade={n:labels[j] for n,j in z['mapping'].items()},judged=no+1))
 return results
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('names',nargs='+');p.add_argument('--ratings',type=Path);p.add_argument('--out',type=Path)
 a=p.parse_intermixed_args()
 items=build(a.names)
 if a.ratings:
  results=reveal(items,a.ratings.read_text().split())
  with a.out.open('x') as f:json.dump(results,f,ensure_ascii=False,indent=1)
  print('judgments',len(results),'sha',sha(a.out))
 else:
  for no,z in enumerate(items):
   print(str(no+1),z['word'],z['rough'],z['ref'],' / ',' | '.join(t or '空' for t in z['text']))
