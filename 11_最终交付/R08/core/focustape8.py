"""Additional training targets. Use the original lesson bank; no calls or user recordings."""
from pack8 import fitdata,load,save,path8,planpath,outpath,out,digest,D,R,Encoder,Index,GRIDS,torch,spanmask
from focus8 import Focus,CHANNEL
import time,sys,os
FOLDER=R/'training/focus'
def source(i):return FOLDER/('f%05d.pt'%i)
@torch.inference_mode()
def run(n=16384):
 assert n==16384
 os.umask(0o077)
 torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.41)
 tic=time.monotonic();g,x=fitdata('hearB')
 plan=load(planpath(n))
 assert plan['spec']==digest(D/'hearB.pt')
 cropped=load(outpath('hearB',90000,817),mmap=True)['refs'];full=load(out('hearB'),mmap=True)['values']
 FOLDER.mkdir(exist_ok=True)
 e=Focus(Index(Encoder(False),GRIDS))
 spec=dict(plan=digest(planpath(n)),gate=e.rule.digest,script=digest(R/'core/focustape8.py'),
  acoustic=digest(R/'core/focus8.py'),base=digest(D/'hearB.pt'),channel=CHANNEL)
 tot=good=located=kept=mixed=0
 for j in range(0,n,128):
  f=source(j);rows=plan['rows'][j:j+128];defs=plan['context'][j//128]
  items=load(path8(n,j),mmap=True);words=items['words']
  assert [w for w,i,k in defs]==words and len(words)==128
  assert all(g[r['q']]['kind']!='phone' for r in rows)
  assert [r['id'] for r in rows]==items['ids']
  if not f.exists():
   refs=torch.stack([cropped[r] if r>=0 else full[-1-r] for w,i,r in defs])
   e.install(refs);parts=[]
   for h0 in range(0,len(rows),12):
    hv=[x[z['q']] for z in rows[h0:h0+12]]
    h=torch.nn.utils.rnn.pad_sequence(hv,batch_first=True).float().cuda()
    m=spanmask(torch.tensor(list(map(len,hv)),device='cuda'),h.size(1))
    parts.append([z.cpu() for z in e.batch(h,m)])
   save(dict(spec=spec,batch=[torch.cat(z) for z in zip(*parts)],bound=digest(path8(n,j))),f)
  z=load(f)
  assert z['spec']==spec and z['bound']==digest(path8(n,j))
  sel,t,v,val=z['batch']
  assert torch.isfinite(v).all() and torch.isfinite(val).all()
  for row,c,loc,score in zip(rows,sel.tolist(),t.tolist(),val.tolist()):
   if not row['guided']:continue
   tot+=1
   if row['label'] not in words:continue
   ix=words.index(row['label'])
   if ix not in c:continue
   good+=1;k=c.index(ix)
   if abs(loc[k]-row['t'])<=4:
    located+=1;kept+=score[k]>=0.
    cid=g[defs[ix][1]]['group'];qid=g[row['q']]['group']
    mixed+=cid is not None and cid==qid
  if j%1024==0:print('[FOCUS]',j,tot,good,located,kept,mixed,round(time.monotonic()-tic,2))
 print('[READY]',n,tot,good,located,kept,mixed,spec,round(time.monotonic()-tic,2))
if __name__=='__main__':run()

