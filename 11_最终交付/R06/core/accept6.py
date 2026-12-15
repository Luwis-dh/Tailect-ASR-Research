"""Evaluate the protected entry on the same inputs. Also publish per-entry short-word diagnostics."""
from final6 import *
import gc
from bench import *
from compare6 import r3_stream,G
def allwords():
 items=[dict(id="train-"+str(v['id']),audio=v['audio'],ref=v['ref']) for v in rows(D/'learn.jsonl') if v['kind']=='word' and v['id'] not in (93063,98279,82597)]
 assert len(items)==1005 and len(set(z['ref'] for z in items))==1005
 for f,k in [('inputs','audio'),('gold','ref')]:
  n=P/f'entries.{f}.jsonl'
  t=''.join(json.dumps(dict(id=z['id'],**{k:z[k]}),ensure_ascii=False)+'\n' for z in items)
  if n.exists():assert n.read_text()==t
  else:n.write_text(t)
def run(k):
 torch.cuda.reset_peak_memory_stats()
 if k=='protected':e=r3_stream.Engine(G/'model')
 elif k=='R06':e=runtime6.Engine()
 else:
  from base6 import mid
  e=mid() if k=='mid50' else old()
 for part in (['general','transfer','lock'] if k=='protected' else ['entries']):
  evaluate(e,k,part)
  print('MEM',k,part,torch.cuda.max_memory_allocated()//1048576,torch.cuda.max_memory_reserved()//1048576)
if __name__=='__main__':
 torch.set_num_threads(2)
 if 'make' in sys.argv:allwords()
 for k in sys.argv[1:]:
  if k=='make':continue
  run(k);gc.collect();torch.cuda.empty_cache()
