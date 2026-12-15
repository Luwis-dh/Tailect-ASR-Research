"""Local context scoring. Given only the actual ASR hypothesis and a possible edit.
This channel is deliberately independent of all audio. There is no history across requests.
"""
from fetchbert8 import digest,SIG,HOME
from transformers import BertForMaskedLM,BertTokenizerFast
from torch.nn import functional as F
import torch,numpy as np
class Read:
 def __init__(self,device='cuda'):
  assert all(digest(HOME/k)==v for k,v in SIG.items())
  self.device=device
  self.tok=BertTokenizerFast.from_pretrained(str(HOME),local_files_only=True)
  self.m,info=BertForMaskedLM.from_pretrained(str(HOME),local_files_only=True,output_loading_info=True,
                     use_safetensors=True,attn_implementation='sdpa')
  assert not info['missing_keys'] and not info['mismatched_keys'] and not info['error_msgs'],[(k,len(v)) for k,v in info.items()]
  self.m.eval().requires_grad_(False).to(device)
  if device.startswith('cuda'):self.m.half()
  self.mask=self.tok.mask_token_id;self.start=self.tok.cls_token_id;self.end=self.tok.sep_token_id
  assert self.mask==103 and self.tok.pad_token_id==0
 def tokens(self,s):
  return self.tok.encode(s,add_special_tokens=False)
 @torch.inference_mode()
 def batched(self,items):
  # Each distinct masked string is computed only once. Reuse without answer tokens.
  bits={};probes=[]
  for j,(ids,p) in enumerate(items):
   key=tuple([self.start]+[k if i not in p else self.mask for i,k in enumerate(ids)]+[self.end])
   bits.setdefault(key,[]).extend((j,i+1,ids[i]) for i in p)
  result=[[] for _ in items];sort=sorted(bits,key=len)
  for k in range(0,len(sort),96):
   part=sort[k:k+96];width=max(map(len,part))
   ids=torch.tensor([list(k)+[0]*(width-len(k)) for k in part],device=self.device)
   y=self.m.bert(input_ids=ids,attention_mask=(ids!=0).long()).last_hidden_state
   loc=[];ri=[];idx=[];letters=[]
   for z,key in enumerate(part):
    for t,u,a in bits[key]:idx.append(t);loc.append(u);ri.append(z);letters.append(a)
   logits=self.m.cls(y[ri,loc]).float()
   p=(logits[torch.arange(len(idx),device=self.device),torch.as_tensor(letters,device=self.device)]-logits.logsumexp(-1)).tolist()
   for t,v in zip(idx,p):result[t].append(v)
  return [np.asarray(v,dtype='float64') for v in result]
 @torch.inference_mode()
 def evidence(self,text,offers):
  items=[]
  def issue(a,z):
   items.append((a,z));return len(items)-1
  def area(l,r,word):
   t=self.tokens(word);x=l+t+r;i=len(l);j=i+len(t)
   part=list(range(i,j))
   # Mask whole vs one token. Also predict unaffected neighbours next to the edit.
   unit=[issue(x,[p]) for p in part]
   left=[issue(x,[p]) for p in range(max(0,i-3),i)]
   right=[issue(x,[p]) for p in range(j,min(len(x),j+3))]
   return (unit,left,right,[issue(x,part)] if part else [],[issue(t,list(range(len(t))))] if part else [])
  defs=[]
  for z in offers:
   assert text[z['u']:z['v']]==z['old']
   a=self.tokens(text[:z['u']])[-24:];b=self.tokens(text[z['v']:])[:24]
   defs.append((area(a,b,z['word']),area(a,b,z['old'])))
  if not items:return []
  res=self.batched(items)
  def scores(x):
   def join(k):return np.concatenate([res[j] for j in x[k]]) if x[k] else np.zeros(1)
   target,left,right,whole,prior=[join(k) for k in range(5)]
   return np.array([target.sum(),target.mean(),whole.mean(),left.sum(),right.sum(),prior.mean(),whole.mean()-prior.mean()])
  out=[]
  for a,b in defs:
   l=scores(a);r=scores(b)
   out.append(np.r_[l-r,l,r].astype('float32'))
  assert np.isfinite(out).all()
  return out
if __name__=='__main__':
 import sys,time
 torch.set_num_threads(2);tic=time.monotonic()
 read=Read(sys.argv[1])
 # Artificial written contexts to verify sign conventions. These are not real speech or test data.
 examples=[('锅里先倒一点油再把菜放进去','油','柚子'),('剥开柚子皮，尝尝里面甜不甜','柚子','油'),
           ('他放暑假以后去打暑假工','暑假','水果'),('这里可以批发新鲜水果','水果','暑假'),('他说得有点快','说','')]
 for obs,term,alt in examples:
  k=obs.rindex(term)
  out=read.evidence(obs,[dict(old=term,word=alt,u=k,v=k+len(term))])
  print('[TEST]',term,alt,np.round(out[0][:7],2).tolist())
 print('[END]',round(time.monotonic()-tic,2))

