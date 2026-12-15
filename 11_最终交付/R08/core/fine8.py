"""Preserve 20 ms features for testing if short words are lost when pooling at 13 Hz.
Only two independently whitened HuBERT layers retained at full rate. No new audio is collected.
"""
from syllable8 import Syllable,EIG,nets,F,resample,torch,math
HZ=50
N=36
DIM=2*EIG
def quant(v):
 return (v*23.).round().clamp(-127,127).to(torch.int8)
def high(v):
 return quant(torch.cat([v[...,EIG:2*EIG],v[...,3*EIG:4*EIG]],-1))
def crop(v,x):
 a,b=nets.wordrange(x)
 l=min(len(v)-1,max(0,(int(a)-40)//320))
 r=max(l+1,min(len(v),math.ceil((b-40)/320)))
 return resample(v[l:r],N)
@torch.inference_mode()
def encode_both(mod,waves,sizes):
 xx=mod.raw(waves)
 ws=mod.whiten(torch.cat(xx)).split(list(map(len,xx)))
 fine=[high(t) for t in ws]
 low=[quant(F.adaptive_avg_pool1d(t.T[None],int(n))[0].T) for t,n in zip(ws,sizes,strict=True)]
 return low,fine
@torch.inference_mode()
def match(mod,x):
 return high(mod.whiten(mod.raw([x])[0]))

