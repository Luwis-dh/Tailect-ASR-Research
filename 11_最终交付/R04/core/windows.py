import json,soundfile as sf,numpy as np
from pathlib import Path
D=Path(__file__).resolve().parent
windows=[(5758,8.204,10.104,'女儿'),(4520,4.204,5.94,'饺子'),(4533,3.588,5.488,'时候'),(4958,4.435,6.335,'手机'),(4958,.05,1.95,'苹果'),(4958,4.819,6.719,'什么'),(4916,3.742,5.642,'这个'),(3156,.204,2.104,'以后'),(2189,0,1.873,'那里'),(5631,4.281,6.181,'这样')]
def picks():
 paths={z['id']:z['audio'] for z in map(json.loads,open(D/'natural/inputs.jsonl'))}
 for i,a,b,w in windows:
  p=paths['validation-'+str(i)]
  assert '/magic/' in p
  x,s=sf.read(p)
  assert s==16000
  yield np.r_[x[int(a*s):int(b*s)],np.zeros(4800)]
