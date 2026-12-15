"""Training-only decoder traces for studying when a spoken word is being generated."""
from common7 import *
PRE=[151644,8948,198,151645,198,151644,872,198,151669]
POST=[151670,151645,198,151644,77091,198,11528,350,5372,2143,151704]
LAYERS=[8,15,21,26]
@torch.no_grad()
def collect(e,p):
 g,x=feature(p);t=e.w.model.thinker;tok=e.w.processor.tokenizer
 path=C/(p+'.states')
 if p=='learn':
  tokens=[tok.encode(row['text'],add_special_tokens=False)+[151645] for row in g]
 else:
  tokens=[(row or {}).get('tokens',[])+[151645] for row in load(C/(p+'_trace.pt'))['obs']]
 m={k:tok.decode([k],clean_up_tokenization_spaces=False) for k in sorted(set(k for row in tokens for k in row))}
 n=sum(map(len,tokens));out=torch.empty((n,len(LAYERS),2048),dtype=torch.bfloat16)
 ans=[];t0=time.time();offset=0
 for j in range(0,len(g),18):
  xx=x[j:j+18];tails=tokens[j:j+18]
  lengths=list(map(len,xx))
  seq=[PRE+[151676]*cnt+POST+v[:-1] for cnt,v in zip(lengths,tails)]
  width=max(map(len,seq))
  ids=torch.tensor([[151643]*(width-len(v))+v for v in seq],device='cuda')
  mask=(ids!=151643).long()
  emb=t.get_input_embeddings()(ids)
  emb=emb.masked_scatter((ids==151676).unsqueeze(-1),torch.cat(xx).cuda()[:,2048:].contiguous())
  labels=torch.tensor([[-100]*(width-len(v))+v for v in tails],device='cuda')
  pos,_=t.get_rope_index(mask);sel=labels!=-100
  captures=[]
  handles=[t.model.layers[i].register_forward_hook(lambda m,a,o:captures.append(o[sel])) for i in LAYERS]
  try:outs=t.model(inputs_embeds=emb,attention_mask=mask,position_ids=pos,use_cache=False)
  finally:
   for h in handles:h.remove()
  z=torch.stack(captures,1);out[offset:offset+len(z)]=z.cpu();offset+=len(z)
  score=t.lm_head(outs[0][sel]).float()
  sc,k=score.topk(12,dim=-1)
  ans.append((sc.cpu(),k.cpu(),(sc[:,0]-score.gather(1,labels[sel][:,None]).squeeze(1)).cpu()))
  if j%900==0:print('[traces]',p,j,offset,torch.cuda.max_memory_allocated()//2**20,time.time()-t0)
 assert offset==n
 save(dict(states=out,tokens=tokens,chars=m,top=[torch.cat(z) for z in zip(*ans)]),path)
 print('done',p,n,round(time.time()-t0,2))
if __name__=='__main__':
 torch.set_num_threads(2)
 e=orig()
 for part in sys.argv[1:]:collect(e,part)
