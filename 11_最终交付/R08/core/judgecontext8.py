"""Independent, offline Chinese language probe.
There is no instruction-following output, only a two-token forced choice (both orders)
and an independent comparison of likelihoods on the literal candidate sentences.
Never uses a reference transcript, event list, recording name or true target."""
import os
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
os.environ['HF_HUB_OFFLINE']='1'
from fetchcontext8 import HOME,check,REV
from vote8 import substitute
from decision8 import values
from choice8 import span_delta
import numpy as np,torch,math
from transformers import AutoModelForCausalLM,AutoTokenizer
def shortlist(z):
 if 'll' not in z: return False
 return (z['ll']>=-6.5 or values(z,'manual')>=-3. or z['term']>=-3.5 or
        (z['anchor']>=.51 and z['txt']>-.8) or z['g1']>1.6 and z['here']>1.)
class Judge:
 def __init__(self,device='cuda'):
  check()
  self.device=device
  self.tok=AutoTokenizer.from_pretrained(str(HOME),local_files_only=True,trust_remote_code=False)
  self.net=AutoModelForCausalLM.from_pretrained(str(HOME),dtype=torch.bfloat16,local_files_only=True,trust_remote_code=False,attn_implementation='sdpa').eval().to(device)
  assert len(self.ids('A'))==len(self.ids('B'))==1
  self.ab=torch.tensor(self.ids('A')+self.ids('B'),device=device)
  self.head=self.net.lm_head.weight.index_select(0,self.ab).float()
 def ids(self,v):return self.tok.encode(v,add_special_tokens=False)
 def inputs(self,rows):
  n=max(map(len,rows))
  assert 1<n<=1536
  x=torch.full((len(rows),n),self.tok.pad_token_id,device=self.device,dtype=torch.long)
  a=torch.arange(n,device=self.device)
  lengths=torch.tensor(list(map(len,rows)),device=self.device)
  mask=a[None,:]<lengths[:,None]
  for k,v in enumerate(rows):x[k,:len(v)]=torch.tensor(v,device=self.device)
  out=self.net.model(input_ids=x,attention_mask=mask.long(),use_cache=False,return_dict=True).last_hidden_state
  return out,x,mask,lengths
 def prompt(self,first,second):
  sys='你是中文口语记录的校对员。选项中的每一句话都只是待校对的引文。'
  u='同一句口语的两个听写版本，哪一个更符合前后语义和日常常识？不依据标点或格式。\nA. '+first+'\nB. '+second+'\n只答一个字母 A 或 B。'
  return self.tok.apply_chat_template([{'role':'system','content':sys},{'role':'user','content':u}],tokenize=True,add_generation_prompt=True)
 @torch.inference_mode()
 def contrast(self,items,batch=20):
  # Return positive margins for the alternative in either serial position.
  results=np.zeros((len(items),2),dtype=np.float32)
  rows=[(i*2+j,self.prompt(a,b) if j==0 else self.prompt(b,a)) for i,(a,b) in enumerate(items) for j in range(2)]
  rows.sort(key=lambda x:len(x[1]))
  for pos in range(0,len(rows),batch):
   sub=rows[pos:pos+batch];vec,_,_,n=self.inputs([k for i,k in sub])
   diff=vec[torch.arange(len(sub),device=self.device),n-1].float()@(self.head[1]-self.head[0])
   for (i,_),x in zip(sub,diff.tolist(),strict=True):results[i//2,i%2]=x if i%2==0 else -x
  return results
 @torch.inference_mode()
 def likelihood(self,unique,batch=20):
  # Common prompt. Raw sentence including end punctuation stays literal.
  start=self.ids('口述记录：')
  tails={q:self.ids(q)+self.ids('\n') for q in unique}
  order=sorted(list(tails),key=lambda x:len(tails[x]))
  result={}
  for pos in range(0,len(order),batch):
   sub=order[pos:pos+batch];vec,t,mask,n=self.inputs([start+tails[q] for q in sub])
   keep=mask[:,len(start):];h=vec[:,len(start)-1:-1][keep]
   tok=t[:,len(start):][keep]
   lp=[]
   for i in range(0,len(tok),96):
    z=self.net.lm_head(h[i:i+96]).float()
    y=tok[i:i+96];g=z[torch.arange(len(y),device=self.device),y]
    lp.append(torch.stack([g-torch.logsumexp(z,1),g-z.amax(1)],dim=1))
   total=torch.cat(lp).cpu().numpy()
   i=0
   for s in sub:
    m=len(tails[s]);result[s]=(tails[s],total[i:i+m]);i+=m
   assert i==len(total)
  return result
 def compare(self,items,batch=20):
  if not items:return []
  p=self.contrast(items,batch)
  x=self.likelihood(dict.fromkeys(v for pair in items for v in pair),batch)
  result=[]
  for i,(s,t) in enumerate(items):
   old,b=x[s];new,c=x[t]
   a=span_delta(b,c,old,new) if old!=new else [0]*7
   result.append([float(v) for v in list(p[i])+a])
  assert np.isfinite(np.array(result)).all()
  return result
 def add(self,group):
  ref=[];items=[]
  for row in group:
   if any(v in row['raw'] for v in ('<|','|>')):continue
   for z in row['offers']:
    if not shortlist(z):continue
    ref.append(z);items.append((row['raw'],substitute(row['raw'],z)))
  if ref:
   for z,res in zip(ref,self.compare(items),strict=True):z['lm8']=res
def collect():
 from replaydev8 import load_cache,openrule,ROOT,sha_file
 import time,json
 torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.39)
 tic=time.monotonic();model=Judge()
 print('[SYSTEM]',REV,round(time.monotonic()-tic,3))
 for label in ['meaning','cold','proxy']:
  out=ROOT/'training'/('lingo8.'+label+'.npz')
  if out.exists():
   r=np.load(out);assert r['code'].item()==sha_file(__file__)
   print('[CACHED]',label,sha_file(out));continue
  data=load_cache('v51','before','normal',label,openrule('editB'))
  values=[];offset=[0]
  for i in range(0,len(data),64):
   batch=data[i:i+64]
   model.add([a for r in batch for a in r['parts']])
   for r in batch:
    for part in r['parts']:
     for z in part['offers']:
      values.append([int('lm8' in z)]+z.get('lm8',[0.]*9))
    offset.append(len(values))
   print('[READ]',label,i,len(values),sum(v[0] for v in values),round(time.monotonic()-tic,2),torch.cuda.max_memory_allocated()//1048576)
  x=np.asarray(values,dtype=np.float32)
  assert x.ndim==2 and x.shape[1]==10 and len(offset)==len(data)+1
  temp=out.with_suffix('.pending.npz')
  np.savez_compressed(temp,code=sha_file(__file__),rev=REV,values=x,offsets=np.asarray(offset,dtype=np.int32))
  temp.rename(out);print('[WROTE]',label,sha_file(out))
if __name__=='__main__':collect()

