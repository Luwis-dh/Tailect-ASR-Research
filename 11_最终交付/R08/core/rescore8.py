"""Whole-sentence reranking for plausible sound matches. No autoregressive second pass."""
from word8 import Text,Alphabet
from choice8 import build,collect,unpack
from voice8 import rank,encode_targets
from evidence8 import matrix
import time,math,numpy as np,torch
def views(hyp,words,alphabet,idx,out,grids,limit=10,spell=True):
 fields,tracks=matrix(out,grids)
 aligned=Text(hyp,out['logits'],idx)
 offers,kept,tops=collect(aligned,words,fields,tracks,alphabet,max_edits=limit,spell=spell)
 return dict(raw=hyp,aligned=aligned.aligned,offers=offers,kept=kept,peaks=tops)
@torch.inference_mode()
def compute(e,records,audios,width=26):
 # Several complete hypotheses may share an audio tensor; they never share decoder state.
 group=[];items=[];cuts=[]
 for i,(rec,audio) in enumerate(zip(records,audios)):
  if not rec['offers']:continue
  y=build(rec['raw'],rec['offers'])
  t=encode_targets(e,y)
  cuts.append((i,len(items),len(y)))
  group.extend([audio]*len(y));items.extend(t)
 if not items:return records
 out=[];empty=[];k=0
 while k<len(items):
  n=min(width,len(items)-k)
  while n>1 and n*max(len(a)+len(b) for a,b in zip(group[k:k+n],items[k:k+n]))>3600:n-=1
  seq=group[k:k+n];texts=items[k:k+n]
  p=rank(e,seq,texts)
  # Remove the entire audio bracket, as in the no-audio control, and compare only context.
  from voice8 import PRE,POST
  q=rank(e,[a[:0] for a in seq],texts,[(PRE[:-1],POST[1:])]*n)
  lengths=list(map(len,texts))
  out.extend(np.split(torch.cat(p).cpu().numpy(),np.cumsum(lengths)[:-1]))
  empty.extend(np.split(torch.cat(q).cpu().numpy(),np.cumsum(lengths)[:-1]))
  k+=n
 for i,j,n in cuts:unpack(records[i]['offers'],items[j:j+n],out[j:j+n],empty[j:j+n])
 return records
