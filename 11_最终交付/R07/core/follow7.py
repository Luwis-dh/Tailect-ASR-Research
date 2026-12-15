"""Legacy single correct prompt vs current full bank. Evaluation uses held labels only after decoding."""
from pathlib import Path
import sys,json
R=Path('R07');O=Path('R06')
sys.path.insert(0,str(O/'panel'))
from score import norm,present
def rows(p):return list(map(json.loads,open(p)))
def read(p):return {t['id']:t for t in rows(p)}
cue=read(O/'cue.paired.jsonl');orig=read(O/'reserve.V51.jsonl')
out={}
for k,p in [('V51',O/'reserve.V51.jsonl'),('R06',O/'reserve.R06.jsonl'),('tutor',O/'reserve.tutor.jsonl'),('oracle',O/'cue.paired.jsonl'),('oracle_wrong',O/'cue.wrong.jsonl'),('R07',R/'reserve.R07.jsonl'),('wrong',R/'reserve.wrong.jsonl')]:
 pred=read(p);assert set(pred)==set(cue)
 a=[]
 for i,t in cue.items():
  if t['pos'] is None:continue
  w=t['pos']
  a.append([int(present(norm(f[i]['text']),w,True)) for f in (orig,pred)])
 m=dict(n=len(a),hit=sum(t for s,t in a),gain=sum(t>s for s,t in a),loss=sum(t<s for s,t in a))
 print(k,m);out[k]=m
(R/'oracle.json').write_text(json.dumps(out,indent=1))
