"""Re-encode the seven archival and 14 independent terms for the auxiliary CPU study.
No transcript conditioning, no gold access. Segment boundaries follow the deployed engine.
"""
from common7 import *
@torch.no_grad()
def main():
 torch.set_num_threads(2);e=orig();m=q.bare()
 for key in ['field','cold','coldold']:
  for typ in ['refs','inputs']:
   g=rows((R/'field' if key=='field' else R/'panel')/(key+'.'+typ+'.jsonl'))
   name=key+('_refs' if typ=='refs' else '')
   clips=[];pieces=[];spans=[]
   for v in g:
    x=engine.read_audio(v['audio'])
    chunks=[x[a:b] for a,b,_ in engine.bounds(x,pauses=False)]
    pieces.append(len(chunks));clips.extend(chunks)
    if typ=='refs':
     a,b=q.wordrange(x);a=int(a*13/16000);spans.append([a,max(a+1,round(b*13/16000))])
   out=[];j=0
   while j<len(clips):
    n=1 if typ=='refs' else 16
    y=q.encode(e.w,clips[j:j+n]);j+=n
    with torch.autocast('cuda',dtype=torch.bfloat16):h=m.hidden(torch.cat(y).cuda())
    out.extend(h.half().cpu().split(list(map(len,y))))
   lens=np.add.reduceat(list(map(len,out)),np.cumsum([0]+pieces[:-1]))
   z=dict(h=torch.cat(out).numpy(),offsets=np.cumsum([0]+lens),ids=np.array([v['id'] for v in g]),chunks=np.array(pieces))
   if typ=='refs':
    z.update(words=np.array([v['word'] for v in g]),spans=np.minimum(np.array(spans),lens[:,None]))
    assert (z['spans'][:,0]<z['spans'][:,1]).all()
   np.savez(C/(name+'_ctc.npz'),**z)
   print(name,z['h'].shape,len(lens),sum(pieces))
if __name__=='__main__':main()
