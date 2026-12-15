"""Private replay of lock full-negative high-score examples after freeze."""
from ear import *
pairs=[(120366,'妈妈'),(87442,'妈妈'),(59106,'妈妈'),(92051,'爸爸'),(87342,'妻子'),(81192,'哥哥')]
q={z['word']:z['audio'] for z in load(D/'lock.queries.jsonl')}
p={z['id']:z['audio'] for z in load(D/'lock.inputs.jsonl')}
x=[];d=[]
for i in sys.argv[1:]:
 j,w=pairs[int(i)]
 for a,b in enumerate([q[w],p[j]]):
  y=audio(b)
  if a==0:
   v=np.sqrt((np.pad(y,(0,-len(y)%160)).reshape(-1,160)**2).mean(1))
   ii=np.flatnonzero(v>max(1.e-6,np.percentile(v,99)*.08))
   y=y[max(0,ii[0]*160-3200):ii[-1]*160+3200]
  y=resample_poly(y,1,2);y=y/max(abs(y).max(),1e-4)*.85
  x.extend([y,np.zeros(3200)])
 d.append([j,w])
f=io.BytesIO();sf.write(f,np.concatenate(x),8000,format='WAV')
print(json.dumps(d,ensure_ascii=False))
print(base64.b64encode(f.getvalue()).decode())
