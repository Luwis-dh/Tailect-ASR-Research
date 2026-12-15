"""Reproducible runs. Do not load any evaluation references or name files at test time, only the enrollment bank."""
from bench7 import *
import fcntl
def round7(e,method,part,config):
 if not config:config={}
 e.router.mode='swap' if method=='wrong' else 'c'
 if method=='empty':config=dict(factory=False)
 e.configure(config)
 print('mode',method,part,'active',len(e.router.words))
 run(e,part,method)
def main():
 torch.set_num_threads(2)
 kind=sys.argv[1]
 parts=sys.argv[2:]
 e=Engine()
 for p in parts:
  config=json.loads((R/(p+'.bank.json')).read_text()) if p in ['cold','coldold','field'] else {}
  if kind=='primary':
   round7(e,'R07',p,config)
   if config:round7(e,'only64',p,{})
  else:round7(e,kind,p,config)
if __name__=='__main__':main()
