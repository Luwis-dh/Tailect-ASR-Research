"""Predeclared cross-backbone check. No gradients or held-out adjustments."""
from reserve6 import *
def run(parts):
 torch.set_num_threads(2)
 e=runtime6.Engine()
 b=loadstudent(e)
 for part in parts:
  with torch.no_grad():evaluate(e,'R06T',part,b)
 print('[DONE]')
if __name__=='__main__':run(sys.argv[1:])
