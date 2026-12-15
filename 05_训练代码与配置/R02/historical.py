from probe import *
import transformers
transformers.logging.set_verbosity_error()
def run(w,tag,lang=None):
 ws=[wav("R02_slow.wav")]
 assert len(ws[0])==80000
 decode(w,ws,lang,cap=3)
 for i in range(3):
  t=time.monotonic();r=decode(w,ws,lang,cap=512,timeout=20)[0];elapsed=time.monotonic()-t
  print('[REPLAY]',json.dumps(dict(model=tag,trial=i+1,prompt=lang,elapsed=elapsed,tokens=r["tokens"],status=r["status"],length=len(r["hyp"]),raw_length=len(r["raw"]))))
if __name__=='__main__':
 for tag,p in [('V51',V),('base',B)]:
  w=load(p)
  for lang in (None,'Chinese'):run(w,tag,lang)
  del w;torch.cuda.empty_cache()
 print('[DONE]')