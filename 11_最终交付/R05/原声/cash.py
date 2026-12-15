from draw import *
import sys,io,base64
def choose():
 a=json.load(open('runs/R02_audit/train_private.json'))
 data=load(P/'train.jsonl')
 s=set(map(int,open('runs/R02_audit/train.ids')))
 selected=set(map(int,open('R05/train.ids')))
 m={z['id']:z['blind'] for z in load(D/'m0.jsonl')}
 rr=[]
 for i,src,d,h,t,sp,*_ in a:
  if i not in s or src!='magic':continue
  k=next((k for k in ['零钱','找零','找钱'] if k in t),None)
  if not k:continue
  center=(t.index(k)+1)/len(t)*d
  start=max(0,min(d-5.,center-2.5))
  rr.append(dict(i=i,sp=sha(sp.encode())[:12],d=d,k=k,r=t,start=start,old=m.get('train-'+str(i)),audio=data[i-1]['audio'],selected=i in selected))
 random.Random(9201).shuffle(rr)
 for j,z in enumerate(rr,1):z['id']='C%02d'%j
 save(D/'cash.jsonl',rr)
 print(sha((D/'cash.jsonl').read_bytes()),len(rr),[z['old'] for z in rr if z['old']])
 assert len(rr)==27 and sum(k in z['r'] for k in ['零钱','找零','找钱'] for z in rr)==28
if __name__=='__main__':
 if sys.argv[1]=='choose':choose();sys.exit()
 rows=load(D/'cash.jsonl')
 for arg in sys.argv[1:]:
  z=rows[abs(int(arg))-1]
  x,s=sf.read(z['audio']);assert s==16000
  a=round(z['start']*s)
  if int(arg)>0:x=x[a:a+5*s]
  x=x*.82/max(.001,np.max(np.abs(x)))
  b=io.BytesIO();sf.write(b,x,s,format='WAV')
  print(base64.b64encode(b.getvalue()).decode())
