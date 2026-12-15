from draw import *
import sys,base64,io
def pack(items,full=False):
 xs=[]
 rows=load(D/'m0.jsonl')
 for i in items:
  z=rows[i-1]
  x,s=sf.read(z['audio']);assert s==16000
  if not full:x=x[round(z['start']*s):round(z['end']*s)]
  x=x*.84/np.max(np.abs(x))
  xs.append(x)
 return xs
if __name__=='__main__':
 for x in pack([int(i) for i in sys.argv[2:]],sys.argv[1]=='full'):
  buf=io.BytesIO();sf.write(buf,x,16000,format='WAV')
  print(base64.b64encode(buf.getvalue()).decode())
