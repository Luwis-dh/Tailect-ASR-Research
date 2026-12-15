"""Describe current feedback on this machine. No notes, no transcripts, no identities."""
import sqlite3,collections,json
from pathlib import Path as P
here=P(__file__).resolve().parent
con=sqlite3.connect((here/'feedback.sqlite3').as_uri()+'?mode=ro',uri=True)
by={c['id']:'initial'for c in json.loads((here/'matched.json').read_bytes())}
for f in (here/'sets').glob('*.json'):
 for r in json.loads(f.read_bytes())['rows']:
  assert r['id'] not in by
  by[r['id']]=f.stem
counts=collections.defaultdict(collections.Counter);pcs=set()
for i,c,t,a,b,pcm in con.execute('select id,choice,tags,model_a,model_b,pcm from votes'):
 key=by[i]
 if c=='skip':
  counts[key]['skipped']+=1
  continue
 pcs.add(pcm)
 z=counts[key+('/revealed' if '已看参考' in json.loads(t) else '/unrevealed')]
 z[dict(a=a,b=b).get(c,c)]+=1
print(json.dumps(dict(unique_recordings=len(pcs),counts=counts),ensure_ascii=False))
con.close()
