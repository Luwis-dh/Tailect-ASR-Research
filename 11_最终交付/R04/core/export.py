from pathlib import Path
import json,re
D=Path(__file__).resolve().parent
def export():
 rows=[json.load(open(p)) for p in sorted((D/'natural.results').glob('*.json'))]
 assert len(rows)==304
 for name,k in [('V51','old_hyp'),('F1','f1_hyp'),('R04','hyp'),('Vote','experiment'),('CTC','ctc')]:
  with open(D/(name+'.jsonl'),'w') as f:
   for z in rows:
    t=''.join(re.sub(r'\[[^\]]*\]','',s[k]) for s in z['segments'])
    print(json.dumps(dict(id=z['id'],text=t),ensure_ascii=False),file=f)
if __name__=='__main__':export()
