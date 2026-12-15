from pathlib import Path
import sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D/'natural'))
from build import *
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein
import numpy as np
def prepare():
 prev=load(ROOT/'gold.jsonl')
 forbidden={z['pcm'] for z in prev}
 scripts={norm(z['ref']) for z in prev}
 block=ids(PART/'dev1.ids')|ids(PART/'used.ids')
 a=ids(AUD/'train.ids')
 train=[z for z in load_json('train') if z[0] in a]
 forbidden.update(x[3] for x in train)
 scripts.update(x[4] for x in train)
 speakers={x[5] for x in train}
 refs=[x[4] for x in train]+[norm(z['ref']) for z in prev]
 v=load_json('validation')
 audio=load(DATA/'validation.jsonl')
 rows=[];near=0
 for i,s,sec,pcm,t,sp,*_ in sorted(v,key=lambda z:sha(('second04'+str(z[0])).encode())):
  if i in block or pcm in forbidden or t in scripts or s.startswith('yubao') or len(t)<6 or not 1.1<=len(t)/sec<=7 or sec>25:continue
  if process.extractOne(t,refs,scorer=Levenshtein.normalized_similarity,score_cutoff=.80) is not None:
   near+=1;continue
  rows.append(dict(id='validation-'+str(i),audio=audio[i-1]['audio'],ref=t,events=events(t,i),src=s,pcm=pcm,sec=sec,known=sp in speakers,sp=sha(sp.encode())[:16]))
  scripts.add(t);forbidden.add(pcm)
 save(D/'second.jsonl',rows)
 print('eligible',len(rows),'near',near,Counter(z['src'] for z in rows),'events',sum(len(z['events']) for z in rows),fsha(D/'second.jsonl'))
def load_json(k):return json.load(open(AUD/(k+'_private.json')))
if __name__=='__main__':prepare()
