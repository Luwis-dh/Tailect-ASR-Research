"""Retrospective comparison on the old panels. The primary reserve controls are separate."""
from reserve6 import *
def run(parts):
 torch.set_num_threads(2)
 e=old();b=loadstudent(e)
 for p in parts:evaluate(e,'tutor',p,b)
 print('[DONE]')
if __name__=='__main__':run(sys.argv[1:])
