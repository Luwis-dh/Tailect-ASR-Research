"""Seal challenge and confirm input separation before actual models can use it."""
from coldscore7 import *
def seal():
 test()
 old=[z for p in ('fresh','foil') for z in rows(D/(p+'.gold.jsonl'))]
 sets=[rows(D/(p+'.gold.jsonl')) for p in ('cold','coldold')]
 assert list(map(len,sets))==[250,34]
 full=old+sets[0]+sets[1]
 for field in ('pcm','id'):assert len({r[field] for r in full})==len(full)
 allref={z['ref'] for z in old}
 for z in sets[0]+sets[1]:
  t=z['ref']
  assert t not in allref and not process.extractOne(t,allref,scorer=L.normalized_similarity,score_cutoff=.8)
  assert not any(min(len(t),len(a))>=6 and (t in a or a in t) for a in allref)
 files=[D/p for p in ('lock7.sha256 cold7.py cold7.json coldbuild7.py coldscore7.py coldseal7.py cold.refs.jsonl cold.gold.jsonl cold.inputs.jsonl cold.json coldold.refs.jsonl coldold.gold.jsonl coldold.inputs.jsonl coldold.json ear7.tsv').split()]
 save7('cold7.sha256',''.join(sha(p)+'  '+str(p)+'\n' for p in files).encode())
 print('sealed',len(files),sha(D/'cold7.sha256'))
if __name__=='__main__':seal()
