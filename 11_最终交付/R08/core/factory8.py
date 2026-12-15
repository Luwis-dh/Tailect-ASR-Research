"""Freeze the original 64 example recordings, preserve exact R07 feature digests."""
from ear8 import *
from cache8 import panel
from pathlib import Path
def write_or_check(p,s):
 if p.exists():assert p.read_bytes()==s
 else:
  with open(p,'xb') as f:f.write(s)
@torch.inference_mode()
def main():
 torch.set_num_threads(2)
 lookup={r['id']:r for r in panel('learn')}
 old={r['word']:r for r in json.load(open(A/'factory7.json'))}
 reg=json.load(open(S/'enrolled7.json'))
 assert len(old)==len(reg)==64
 test=Teacher();out=[];recover=0;exact=0
 for r in reg:
  e=old[r['word']];z=lookup[r['id']]
  assert e['digest']==r['digest'] and z['sha']==r['sha'] and z['ref']==r['word'] and z['kind']=='word'
  x=engine.read_audio(z['audio'])
  v=test.encoder.extend(e,x)
  assert v['span']==r['span']
  out.append(v)
  if len(out) in (1,2,8,16,32,48,64):
   trial=test.teach(v['word'],x)
   recover+=trial['digest8']==v['digest8'];exact+=trial['digest']==v['digest']
   assert v['digest8']==trial['digest8']
 print('[COMPAT]',recover,exact,version())
 p=D/'factory8.json';write_or_check(p,json.dumps(out,ensure_ascii=False,sort_keys=True).encode())
 b=Spotter(encoder=test.encoder);b.configure(dict(factory=True))
 print('[OUTPUT]',len(b.words),sha(p),next(iter(out))['fmt8'])
 sample=test.encoder.frame(x)
 a,t=b.evidence(sample)
 print('[SMOKE]',tuple(a.shape),tuple(t.shape),b.words[int(a.amax((0,1)).argmax())]==v['word'],float(a.max()))
 assert torch.isfinite(a).all() and len(b.words)==64
 b.configure(dict(factory=False,entries=[out[0]]));assert len(b.words)==1
 b.configure(dict(factory=False));assert not b.words
 print('[MEM]',torch.cuda.max_memory_allocated()//1048576)
if __name__=='__main__':main()
