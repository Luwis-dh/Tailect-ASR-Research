"""固定五条语保发音分歧，按同源 PCM 指纹核对；不传输声音和反馈。"""
from pair2 import load,save,HERE,normal
import random,hashlib,json
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run():
 folder=HERE.parents[1]/'06_实验记录'/'R03'/'blind_words'
 read=lambda p:json.loads(p.read_bytes())
 word=read(folder/'panel.json')
 panel=word['display']
 idx={c['alias']:c['pcm'] for c in read(folder/'draw.json')['cards']}
 cards={q['pcm']:q for q in load().values()}
 names={'v51':'V5.1','EC0':'EC0 · 512 步','F1':'F1 · 4000 步'}
 cand={tag:read(HERE/'predictions'/('output_'+tag+'_'+str(n)+'.json')) for tag,n in [('EC0',512),('F1',4000)]}
 fingerprint=sha(folder/'panel.json')
 key='focus_02'
 rows=[]
 sources=[]
 for alias,a,b in [('W28','EC0','F1'),('W37','v51','EC0'),('W22','v51','EC0'),('W24','v51','F1'),('W09','v51','EC0')]:
  pcm=idx[alias]
  q=cards[pcm]
  assert normal(q['ref'])==normal(word['ref'][alias])
  variants=[]
  for tag in (a,b):
   s=panel[alias][tag]
   check=cand[tag]['items'][pcm] if tag!='v51' else q['a' if q['model_a']=='V5.1' else 'b']
   assert check==s and 0<len(s)<=125
   variants.append((s,names[tag]))
  assert normal(variants[0][0])!=normal(variants[1][0])
  h=hashlib.sha256((key+pcm+fingerprint).encode()).hexdigest()
  random.Random(int(h,16)).shuffle(variants)
  (t1,n1),(t2,n2)=variants
  rows.append(dict(q,id=h[:24],a=t1,model_a=n1,b=t2,model_b=n2))
  sources.append([alias,h[:24],a,b])
 digests={k:v['weights']for k,v in cand.items()}
 save(HERE/'words_provenance.json',dict(sources=sources,weights=digests,draw=sha(folder/'draw.json'),panel=fingerprint,initial=sha(HERE/'matched.json')))
 save(HERE/'sets'/(key+'.json'),dict(key=key,name='五个土话 · 听音辨意',rows=rows,weights=sha(HERE/'words_provenance.json'),prediction=fingerprint))
 print(len(rows),sum(q['seconds'] for q in rows))
if __name__=='__main__':run()
