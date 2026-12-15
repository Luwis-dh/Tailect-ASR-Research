from draw import *
import sys,io,base64
if __name__=='__main__':
 for raw in sys.argv[1:]:
  i=int(raw)
  if i>=300:
   z=load(D/'m0.jsonl')[i-301];a,b=0,99
  elif i>=200:
   z=load(D/'queries.jsonl')[i-201];a,b=0,99
  elif i>=100:
   z=load(D/'extra.jsonl')[i-101];a,b=z['start'],z['end']
  else:raise ValueError(i)
  x,s=sf.read(z['audio']);assert s==16000
  x=x[round(a*s):round(b*s)]
  x=x*.84/np.max(np.abs(x))
  buf=io.BytesIO();sf.write(buf,x,16000,format='WAV')
  print(base64.b64encode(buf.getvalue()).decode())
