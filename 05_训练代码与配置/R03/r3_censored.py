"""E2 vs E0: remove ONLY the stop loss where a train manuscript exhibits possible right censoring.
The original waveform, text, normalization denominator and all other loss terms are unchanged.
A suspect prefix receives no continuation labels. No generation, pseudo-label or validation input."""
import sys,re,hashlib
from pathlib import Path as P
import r3_train as e
from r3_censor_audit import end
a=e.a
class Censored(e.Study):
 def make_data(self,args):
  assert self.name=='R02_C1' and self.arm=='ce' and args.steps==1280
  data,s=super().make_data(args)
  peer=P('runs/R03_E0/config.json')
  cfg=a.read_obj(peer)
  for k in ['parent','pointer','manifest','schedule','schedule_code','counts','units','unique','occurrences','scores','driver']:
   assert s[k]==cfg['data'][k],k
  for k,v in cfg['args'].items():
   if k!='out':assert vars(args)[k]==v,k
  self.censored={i for i,r in self.byid.items() if r[1]=='luyin' and len(r[3].strip())==20 and not end(r[3].strip())}
  assert len(self.censored)==281
  affected=[x for x in self.plan if x[1][-1] in self.censored]
  assert len(affected)==170 and all(len(x[1])==1 for x in affected)
  assert len(set(x[1][0] for x in affected))==147
  s.update(intervention='luyin_raw20_no_terminal_no_stop_loss',matched=a.sha(peer),extension=a.sha(__file__),predicate_file=a.sha('r3_censor_audit.py'),untrusted_stop=len(affected),eligible=len(self.censored),mask_hash=hashlib.sha256(a.encode(sorted(self.censored)).encode()).hexdigest())
  self.compared=False
  print('[CENSOR]',s['untrusted_stop'],s['eligible'],s['mask_hash'])
  return data,s
 def attach(self,w,rank,layers):
  weights=super().attach(w,rank,layers)
  folder=P('runs/R03_E0/checkpoints/step-00000000')
  path=folder/'adapter.safetensors'
  assert a.sha(path)==a.read_obj(folder/'checksums.json')[path.name]
  base=e.load_file(str(path),device='cpu')
  assert weights.keys()==base.keys()
  for name,v in weights.items():assert e.torch.equal(v.detach().cpu(),base[name])
  print('[INIT_IDENTICAL]',len(weights),flush=True)
  return weights
 def factors(self,rows,labels):
  weights,boundary=super().factors(rows,labels)
  assert not boundary
  j=0
  for r,y in zip(rows,labels,strict=True):
   tokens=[t for t in y if t!=-100]
   j+=len(tokens)
   assert r[0]<0 and tokens[-1]==151645 and len(tokens)>1
   if r[2][1][-1] in self.censored:weights[j-1]=0.
  assert j==len(weights)
  return weights,boundary
def check():
 test=object.__new__(Censored);test.arm='ce';test.censored={10}
 rows=[(-2,'magic',['single',[11]]),(-3,'luyin',['s',[10]]),(-1,'magic',['pair',[15,16]])]
 labels=[[-100,1,151645],[-100,20,22,31,151645],[-100,4,55,151645]]
 assert test.factors(rows,labels)==([1,1,1,1,1,0,1,1,1],[])
 assert end('测试？”') and not end('测试，')
 print('[PASS] stop-only zero weight, retained last manuscript token, intact adjacent rows')
if __name__=='__main__':
 assert __debug__
 if '--self-test' in sys.argv:check()
 else:raise SystemExit(Censored('ce','R02_C1',3505).run())
