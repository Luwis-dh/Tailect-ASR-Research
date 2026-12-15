"""Enroll one reference at a time. No listening to challenge queries when banks are built."""
from ear8 import *
from evidence8 import permutation
from factory8 import write_or_check
import time
B=R/'banks'
def readrows(p):return [json.loads(l) for l in open(p,encoding='utf8') if l.strip()]
def group(p):
 if p in ('core','general','phone','playback'):return 'core'
 return p
def source(b):
 if b in ('natural','scarce'):return R/'natural/private'/(b+'.refs.jsonl')
 if b=='core':return R/'panel/core.refs.jsonl'
 if b in ('cut','wideA','wideB'):return R/'core'/f'{b}.refs.jsonl'
 if b=='meaning':return R/'meaning/meaning.refs.jsonl'
 if b=='cold':return S/'panel/cold.refs.jsonl'
 if b=='proxy':return R/'sets/mine.jsonl'
 if b=='factory':return None
 raise ValueError(b)
def full(b):
 return json.load(open(B/(group(b)+'.json')))
def config(b):
 b=group(b);assert b not in ('wideA','wideB')
 z=full(b);return z['config']
def make(t,b):
 p=source(b);wide=b.startswith('wide');source_items=readrows(p) if p is not None else []
 entries=[];ids=[];tic=time.time()
 if b not in ('proxy','factory'):
  assert all(set(z)==set(('audio','id') if wide else ('audio','id','word')) for z in source_items)
 for i,z in enumerate(source_items):
  # A fixed dummy value for the R07 checksum format. Wide arrays never contain prompt lengths/labels.
  word='音' if wide else z['word']
  e=t.teach(word,engine.read_audio(z['audio']))
  entries.append(e);ids.append(z['id'])
 if not wide:assert len({e['word'] for e in entries})==len(entries)
 assert len(ids)==len(set(ids))
 obj=dict(panel=b,source=sha(p) if p else None,format=t.encoder.fmt,
          factory=sha(D/'factory8.json'),query_agnostic=True,record_ids=ids)
 if wide:obj.update(blind=entries)
 else:
  obj.update(config=dict(factory=b not in ('proxy','natural','scarce'),entries=entries,disabled=[]))
  w,items,u=readbank(obj['config'],t.encoder.fmt)
  if b in ['core','cut','meaning']:assert len(w)==64+len(entries)
  for mode in ['salt','swap']:assert len(set(permutation(w,mode)))==len(w)
  obj.update(total=len(w))
 dest=B/(b+'.json');write_or_check(dest,json.dumps(obj,ensure_ascii=False,allow_nan=False,sort_keys=True,separators=(',',':')).encode())
 print('[BANK]',b,len(entries),obj.get('total',len(entries)),sha(dest),round(time.time()-tic,2))
if __name__=='__main__':
 torch.set_num_threads(2);B.mkdir(mode=0o700,exist_ok=True)
 t=Teacher()
 for b in sys.argv[1:]:make(t,b)
