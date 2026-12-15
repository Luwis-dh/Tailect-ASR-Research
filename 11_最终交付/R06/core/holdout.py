from bench import *
import gc
def run(model,parts):
 torch.cuda.reset_peak_memory_stats();b=None
 if model=='mid50':
  from base6 import mid
  e=mid()
 elif model in ('V51','F1'):e=baseline(model)
 elif model in ('solo96','sham96'):
  e=old();b=Dialect(e,D/(model+'.pt')).install()
 else:
  import runtime6
  e=runtime6.Engine();b=e.branch
 for part in parts:evaluate(e,model,part,b)
 if b:b.remove()
 del e,b
if __name__=='__main__':
 torch.set_num_threads(2)
 for name in sys.argv[1:]:
  run(name,['lock','transfer'] if name.endswith('96') else ['lock','transfer','general'])
  gc.collect();torch.cuda.empty_cache()
