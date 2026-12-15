"""Build an offline, selected comparison for the authorized machine after evaluation."""
from make import *
import io,base64
import soundfile as sf
import numpy as np
cases={'lock':[24,29,85,95,98,209,283,311,320,580,620],'transfer':[215]}
def build(label):
 ear=rows(P/'ear.jsonl');out=[]
 for part,idx in cases.items():
  gold=rows(P/(part+'.gold.jsonl'));inp=rows(P/(part+'.inputs.jsonl'))
  preds={name:{z['id']:z['text'] for z in rows(P.parent/f'{part}.{name}.jsonl')} for name in ['V51',label]}
  for i in idx:
   z=gold[i];u=inp[i];m=next(v for v in ear if v['part']==part and v['index']==i)
   assert '110' not in z['source'] and z['id']==u['id']==m['id']
   for transcript in (z['ref'],*(preds[k][z['id']] for k in preds)):
    assert not re.search(r'[0-9〇一二两三四五六七八九零]{6,}|身份证|电话号码|住址',transcript)
   x,s=sf.read(u['audio'],dtype='float32');assert s==16000 and len(x)<=8*s
   f=io.BytesIO();sf.write(f,x,s,format='WAV')
   order=['V51',label];order=order[::-1] if int(h('6selector'+z['id']),16)%2 else order
   out.append(dict(id=z['id'],ref=z['ref'],word=m['word'],rough=m['rough'],source=z['source'],wav=base64.b64encode(f.getvalue()).decode(),text=[preds[o][z['id']] for o in order],names=['V5.1' if k=='V51' else ('R06' if k=='R06' else 'R06 · '+k) for k in order]))
 out.sort(key=lambda z:h('6ear'+z['id']))
 body=json.dumps(out,ensure_ascii=False).replace('<',r'\u003c')
 dest=P/f'audition.{label}.html'
 dest.write_text((P/'listen_template.html').read_text().replace('__PACK__',body))
 print(dest.name,len(out),dest.stat().st_size,sha(dest))
if __name__=='__main__':build(sys.argv[1])
