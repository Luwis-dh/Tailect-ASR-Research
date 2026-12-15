"""Compare the enrolled word (silence trimmed) to the complete sentence at original pace."""
from score import *
from triplets import extract
import soundfile as sf
import base64,io
def pair(part,idx,word):
 assert part in ['dev','reserve']
 g=rows(P/f'{part}.gold.jsonl')
 if isinstance(idx,str):idx=next(i for i,z in enumerate(g) if z['id']==idx)
 z=g[idx];a=rows(P/f'{part}.inputs.jsonl')[idx]
 assert a['id']==z['id'] and word in z['keywords'] and '110' not in z['source']
 q=[u for u in rows(P.parent/'learn.jsonl') if u['ref']==word and u['kind']=='word']
 assert len(q)==1 and word in json.load(open(P.parent/'solo.json'))
 x,sr=sf.read(a['audio'],dtype='float32')
 assert sr==16000 and x.ndim==1
 return extract({'audio':q[0]['audio']}),x,q[0]['id'],z
def emit(part,idx,w):
 q,x,*_=pair(part,idx,w)
 pause=np.zeros(8500)
 x=x*.8/max(.04,np.max(np.abs(x)))
 y=np.concatenate([q,pause,x,pause,q])
 f=io.BytesIO();sf.write(f,y,16000,format='WAV')
 print(base64.b64encode(f.getvalue()).decode())
if __name__=='__main__':emit(sys.argv[1],int(sys.argv[2]),sys.argv[3])
