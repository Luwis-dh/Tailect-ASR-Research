"""Idempotent lock. The lock is checked before opening new predictions."""
from pool7 import *
def seal():
 for n in ('acoustic7','build7','audit7','selftest7b'):
  assert (D/(n+'.rc')).read_text().strip()=='0'
 files=[D/p for p in ('pool7.py acoustic7.py lex7.py build7.py score7.py audit7.py selftest7.py hear7.py seal7.py match7.private.json fresh.inputs.jsonl fresh.gold.jsonl fresh.json foil.inputs.jsonl foil.gold.jsonl foil.json audit7.json blind7.private.jsonl blind7.key.jsonl').split()]
 files+=[Path(n) for n in ('R06/panel/score.py R06/panel/capacity.py R06/panel/make.py R06/panel/general.py R06/solo.json R06/learn.jsonl R05/panel/create.py R05/panel/senses.py R05/panel/banned.txt R06/panel/reserve.inputs.jsonl R06/census_Hat.wav.json R06/census_Sister.wav.json R05/train.ids runs/R02_audit/train.ids').split()]
 save7('lock7.sha256',''.join(sha(p)+'  '+str(p)+'\n' for p in files).encode())
 print('sealed',len(files),sha(D/'lock7.sha256'))
if __name__=='__main__':seal()
