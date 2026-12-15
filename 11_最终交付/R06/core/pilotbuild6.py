"""Bundle just the optional R06T inference classes. No further training imports."""
from pathlib import Path
import shutil
D=Path(__file__).resolve().parent
def section(file,start,end):
 text=(D/file).read_text()
 return text[text.index(start):text.index(end,text.index(start))]
dest=D/'optional'
dest.mkdir(mode=0o700,exist_ok=False)
data="""from pathlib import Path
import torch,types,json,sys
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'release'))
import runtime6
from fusion import Bridge
"""
for f,a,b in [('relate6.py','def pool','def bare'),('relate6.py','def bare','@torch.no_grad()\ndef extract'),('relate6.py','def pad','def trainnet'),('teach6.py','class Tutor','@torch.no_grad()\ndef embed'),('teach6.py','def project','@torch.no_grad()\ndef calibrate'),('teach6.py','def find','@torch.no_grad()\ndef cache'),('reserve6.py','def loadstudent','def student')]:
 data+=section(f,a,b)+'\n'
data+="""
class Engine(runtime6.Engine):
 def __init__(self):
  super().__init__()
  self.context=loadstudent(self)
  self.version='R06T'
if __name__=='__main__':
 torch.set_num_threads(2)
 e=Engine()
 out=e.transcribe(sys.argv[1])
 out.update(version=e.version,encoder_batches=e.context.calls)
 print(json.dumps(out,ensure_ascii=False,allow_nan=False))
"""
compile(data,'pilot.py','exec')
(dest/'pilot.py').write_text(data)
for f in ('solo.json','tutor64.pt','ctc7.pt','relate900.pt','tutor360.pt'):shutil.copyfile(D/f,dest/f)
# Repeat the same timing protocol in a separate process.
speed=(D/'speed.py').read_text().replace('from compare6 import *','from compare6 import *\nfrom optional.pilot import Engine')
speed=speed.replace("'R06'","'R06T'").replace("'speed.json'","'speedT.json'")
(D/'speedT.py').write_text(speed)
print('[DONE]')
