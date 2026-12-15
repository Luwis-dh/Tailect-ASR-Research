"""Build a portable directory. The working copy references unchanged local V5.1.
Use cp -aL auto /path/on/other/disk/ to include the untouched model folder.
"""
from common7 import *
import inspect,shutil
from locate7 import Locator
from pointer7 import Pointer,Duet,frame7,LAY
A=R/'auto'
def code():
 A.mkdir(mode=0o700,exist_ok=True)
 files='QWEN_LICENSE engine.py fusion.py policy.json requirements.lock ctc7.pt relate900.pt'.split()
 for n in files:shutil.copyfile(O/'word_asr'/n,A/n)
 if not (A/'qwen_asr').is_dir():shutil.copytree(O/'word_asr/qwen_asr',A/'qwen_asr',ignore=shutil.ignore_patterns('__pycache__'))
 if not (A/'model').exists():(A/'model').symlink_to(G/'model',target_is_directory=True)
 src='import torch,numpy as np\nfrom torch import nn\nfrom torch.nn import functional as F\nLAY='+str(LAY)+'\n'
 for obj in (Duet,Pointer,Locator,frame7,q.wordrange,q.encode,q.Relate):src+=inspect.getsource(obj)+'\n'
 (A/'nets.py').write_text(src)
 for n in ['loc1500.pt','duet2000.pt','ptr2000.pt','parser7.py','autoword.py','lexicon7.py','factory7.json','calib7.pt']:
  if (R/n).is_file():shutil.copyfile(R/n,A/n)
if __name__=='__main__':code()
