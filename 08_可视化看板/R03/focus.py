"""固定五条开发分歧，按同源 PCM 指纹核对；不传输声音和反馈。"""
from pair2 import load,save,HERE,normal
import random,hashlib,json
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run():
 folder=HERE.parents[1]/'06_实验记录'/'R03'/'blind_priority1'
 read=lambda p:json.loads(p.read_bytes())
 panel=read(folder/'display.json')
 idx={c['alias']:c['pcm'] for c in read(folder/'draw.json')['cards']}
 cards={q['pcm']:q for q in load().values()}
 names={'v51':'V5.1','EC0':'EC0 · 512 步','F1':'F1 · 4000 步'}
 cand={tag:read(HERE/'predictions'/('output_'+tag+'_'+str(n)+'.json')) for tag,n in [('EC0',512),('F1',4000)]}
 fingerprint=sha(folder/'display.json')
 key='focus_01'
 rows=[]
 sources=[]
 for alias,a,b in [('C17','F1','EC0'),('C19','v51','EC0'),('C01','F1','v51'),('C24','v51','F1'),('C12','v51','EC0')]:
  pcm=idx[alias]
  q=cards[pcm]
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
 save(HERE/'focus_provenance.json',dict(sources=sources,weights=digests,draw=sha(folder/'draw.json'),panel=fingerprint,initial=sha(HERE/'matched.json')))
 save(HERE/'sets'/(key+'.json'),dict(key=key,name='先听这五句 · 改口和数字',rows=rows,weights=sha(HERE/'focus_provenance.json'),prediction=fingerprint))
 print(len(rows),sum(q['seconds'] for q in rows))
if __name__=='__main__':run()
