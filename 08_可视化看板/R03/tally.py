"""Counts only, no transcript, identity, recording or notes. For local development only."""
import sqlite3,collections,json
from pathlib import Path as P
here=P(__file__).resolve().parent
con=sqlite3.connect((here/'feedback.sqlite3').as_uri()+'?mode=ro',uri=True)
counts=collections.defaultdict(collections.Counter)
for c,t,a,b in con.execute('select choice,tags,model_a,model_b from votes'):
 if c=='skip':
  counts['other']['skipped']+=1
  continue
 z=counts['revealed' if '已看参考' in json.loads(t) else 'unrevealed']
 z[dict(a=a,b=b).get(c,c)]+=1
print(json.dumps(counts,ensure_ascii=False))
con.close()
