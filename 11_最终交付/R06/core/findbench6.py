"""Batch cross-check using R06 pre-branch activations and 64 acoustic enrollment templates."""
from finder6 import *
from relate6 import rows,data,D,P,encode,report
@torch.inference_mode()
def run():
 torch.set_num_threads(2);e=Engine();f=Finder(e)
 e.branch.remove()
 solo=sorted(json.load(open(D/'solo.json')))
 words={z['ref']:z for z in rows(D/'learn.jsonl') if z['kind']=='word'}
 def tapes(waves):
  xs=encode(e.w,waves)
  with torch.autocast('cuda',dtype=torch.bfloat16):return f.t.hidden(torch.cat(xs).cuda()).float().split(list(map(len,xs)))
 u=[]
 for j in range(0,64,16):
  y=[read_audio(words[w]['audio']) for w in solo[j:j+16]]
  u.extend(f.make(v,x) for v,x in zip(tapes(y),y))
 u=torch.cat(u)
 out={}
 for part in ('dev','lock','transfer','general'):
  g=rows(P/(part+'.gold.jsonl'));inputs=rows(P/(part+'.inputs.jsonl'));score=[];locations=[]
  for j in range(0,len(inputs),24):
   waves=[read_audio(z['audio']) for z in inputs[j:j+24]]
   for v in tapes(waves):
    s=f.keys(v)@u.T
    a,b=s.max(0);score.append(a);locations.append((b.float()+.5)/len(v))
  a=torch.stack(score).cpu().numpy();out[part]=report(solo,g,a)
  print('[MATCH]',part,out[part])
  np.savez(D/(part+'.finder.npz'),score=a,loc=torch.stack(locations).cpu().numpy())
 with open(D/'finder.json','x') as o:json.dump(out,o,indent=1)
if __name__=='__main__':run()
