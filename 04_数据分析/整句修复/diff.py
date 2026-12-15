from pathlib import Path
import json,sys,re,hashlib
d=Path(sys.argv[1]);chk=json.load(open('checks.json'))
m={x['audio'][6:]:x for x in map(json.loads,(d/'manifest.jsonl').open(encoding='utf-8-sig')) if x['audio'] in chk}
r={x['audio'].replace(chr(92),'/'):x for x in map(json.loads,open('E:/方言/天台/预处理/manifest.jsonl',encoding='utf-8-sig'))}
def clean(s):return ''.join(re.findall('[\u4e00-\u9fff0-9a-zA-Z]',s.split('<asr_text>')[-1]))
ids=[hashlib.sha256(x['audio'].encode()).hexdigest() for p,x in m.items() if p in r and clean(x['text'])!=clean(r[p]['text'])]
assert len(ids)==36
Path('review_ids.json').write_text(json.dumps(ids))
