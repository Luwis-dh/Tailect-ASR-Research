"""Post-freeze incremental check against existing R04B text. Lock only."""
from ear_score import *
from ear import audio,io,base64,resample_poly,sf
def check():
 rows,q,_=labels()
 m=json.loads((D/'ear_final/ear.json').read_text())['models']
 def path(name):
  p=D.parent/f"lock.{name}.{'jsonl' if name=='R04B' else 'npy'}"
  assert sha(p)==m[name]['sha256']
  return p
 hyp={z['id']:norm(z['text']) for z in load(path('R04B'))}
 x=np.array([[w['word'] in hyp[r['id']] for w in q] for r in rows])
 y=np.array([[w['word'] in r['words'] for w in q] for r in rows])
 res=dict(base=basic(y,x),methods={})
 for name in ('both','speech','text'):
  pos=np.load(path(name),allow_pickle=False).astype('float64')>=m[name]['threshold']
  loc=np.load(D.parent/f'lock.{name}.loc.npy',allow_pickle=False) if name!='text' else None
  items=[]
  for i,j in zip(*np.where(pos&~x)):
   v=dict(id=rows[i]['id'],word=q[j]['word'],present=bool(y[i,j]))
   if loc is not None:v['loc_frames']=loc[i,j].tolist()
   items.append(v)
  res['methods'][name]=dict(own=basic(y,pos),extra=basic(y,pos&~x),union=basic(y,x|pos),items=items)
 return res
def listen(specs):
 inp={r['id']:r for r in load(D/'lock.inputs.jsonl')}
 que={r['word']:r for r in load(D/'lock.queries.jsonl')}
 vals=check()['methods'];x=[];notes=[]
 for arg in specs:
  k,i=arg.split('.')
  v=vals[k]['items'][int(i)]
  for o in (que[v['word']],inp[v['id']]):
   y=audio(o['audio'])
   if o['id']!=v['id']:
    a=np.flatnonzero(np.abs(y)>.05*np.max(np.abs(y)))
    y=y[max(0,a[0]-3200):a[-1]+3200]
   elif 'loc_frames' in v:
    a,b=v['loc_frames'];y=y[max(0,round((a/13-1.2)*16000)):round(((b+1)/13+1.2)*16000)]
   y=resample_poly(y,1,2);x.extend([y/max(abs(y).max(),1e-4)*.85,np.zeros(3200)])
  notes.append(v)
 f=io.BytesIO();sf.write(f,np.concatenate(x),8000,format='WAV')
 print(json.dumps(notes,ensure_ascii=False))
 print(base64.b64encode(f.getvalue()).decode())
if __name__=='__main__':
 import sys
 if len(sys.argv)==1:
  z=check();save(D/'delta.json',z)
  for k in ['both','speech']:
   print(k,[(i,v['id'],v['word']) for i,v in enumerate(z['methods'][k]['items'])])
  print(sha(D/'delta.json'))
 else:listen(sys.argv[1:])
