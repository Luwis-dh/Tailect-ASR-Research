"""Use only for private, blinded listening; no access to predictions."""
from score import *
from scipy.signal import resample_poly
import soundfile as sf,base64,io,random,sys
def select():
 q=load(D/'lock.queries.jsonl');rows=load(D/'lock.gold.jsonl')
 rng=random.Random(51127)
 cand=[z for z in q if z['word'] not in ('爷爷','爸爸','母亲','妻子')]
 sel=rng.sample(cand,24)
 tasks=[]
 for z in sel:
  w=z['word']
  group=rng.sample([r for r in rows if w in r['words']],2)
  assert group[0]['speaker']!=group[1]['speaker']
  tasks.append([w,z['id'],group[0]['id'],group[1]['id']])
 return tasks
def audio(d):
 a,sr=sf.read(d,dtype='float32')
 assert a.ndim==1 and sr==16000
 return a
def render(ids,whole=False):
 q=load(D/'lock.queries.jsonl');rows=load(D/'lock.gold.jsonl');inp=load(D/'lock.inputs.jsonl')
 g={z['id']:z for z in rows}
 path={z['id']:z['audio'] for z in q+inp}
 x=[];notes=[]
 for k in ids:
  w,i,a,b=select()[k]
  for j in (i,a,b):
   y=audio(path[j]);dur=len(y)/16000
   if j==i:
    v=np.sqrt((np.pad(y,(0,-len(y)%160)).reshape(-1,160)**2).mean(1))
    ii=np.flatnonzero(v>max(1.e-6,np.percentile(v,99)*.08))
    start=max(0,ii[0]/100-.19);end=min(dur,ii[-1]/100+.22);s=w
   else:
    t=g[j]['ref'];l=t.index(w);r=l+len(w);n=len(t)
    start=0 if whole else max(0,dur*l/n-1.3)
    end=dur if whole else min(dur,dur*r/n+1.3)
    s=t if whole else t[max(0,l-6):r+6]
   y=y[round(16000*start):round(16000*end)]
   y=resample_poly(y,1,2);y=y/max(abs(y).max(),1e-4)*.85
   x.extend([y,np.zeros(2800)])
   notes.append([k,j,round(start,2),round(end,2),s])
  x.append(np.zeros(4400))
 f=io.BytesIO();sf.write(f,np.concatenate(x),8000,format='WAV')
 print(json.dumps(notes,ensure_ascii=False))
 print(base64.b64encode(f.getvalue()).decode())
if __name__=='__main__':
 if len(sys.argv)==1:
  save(D/'ear_sample.json',select())
  print(select());print(sha(D/'ear_sample.json'))
 else:render([int(i) for i in sys.argv[1:] if i!='whole'],'whole' in sys.argv)
