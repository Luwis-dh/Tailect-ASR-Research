"""First decision probes. Separate the lexical spelling score from support evidence and sentence likelihood."""
from choice8 import *
from word8 import stripped
import re
important=re.compile(r'还没|不要|不能|没|不|甭|别|勿|莫|无|未|非|禁止|大概|左右|差不多|约|改为|改成|[0-9零一二三四五六七八九十两幺百千万亿半]+')
def risk(s):return important.findall(s)
def clean_boundary(z):
 a,b=z['old'],z['word']
 if z.get('unsafe') or risk(a)!=risk(b):return False
 if not a or not b or not a.isalnum() or not b.isalnum():return False
 if a[0].isascii() or b[0].isascii():return False
 return True
def evidence(z,kind):
 # All numerical scores are evidence indices. They are not posterior probabilities.
 g=z['g1'];a=z['a1'];b=z['b1'];c=z['c1'];p=z['prox']
 sound=clamp((g+.8)*.36,-1.5,2.1)+clamp((a-.80)*1.8,-.8,1.2)
 script=clamp((b-.74)*2.7,-.95,1.9)+clamp((c+8)*.15,0.,1.1)
 right=clamp(z['tRight']*.29,-.8,.8);sem=clamp(z['txt']*.16,-.9,.85)
 if kind=='sound':script=0.;p=0.
 if kind=='script':sound=0.
 if kind=='noctx':right=0.;sem=0.
 end=z['ll'] if kind!='prefix' else z['body']
 if kind=='base':return end
 if kind=='right':return end+right+sem
 score=end+.68*sound+.74*script+.91*p+right+sem+.6
 if kind=='soft':score+=.65*sound+.55*script
 return score
def compare(row,variant='all',threshold=0.,safe=True):
 cand=[]
 for z in row['offers']:
  if safe and not clean_boundary(z):continue
  x=evidence(z,variant)
  if x>=threshold:cand.append((x,z))
 return sorted(cand,key=lambda r:-r[0])
def substitute(raw,z):
 assert raw[z['u']:z['v']]==z['old']
 return raw[:z['u']]+z['word']+raw[z['v']:]
def preserving(hyp,raw,z):
 # Keep every original uncertainty mark. No edits on a recovered alternate, or across warning boundaries.
 if stripped(hyp).strip()!=raw.strip():return None
 chars=[];i=0
 while i<len(hyp):
  if hyp.startswith('[听不清]',i) or hyp.startswith('[不确定]',i):
   i+=5;continue
  chars.append(i);i+=1
 if z['v']>len(chars):return None
 l=chars[z['u']];r=chars[z['v']-1]+1
 if hyp[l:r]!=z['old']:return None
 new=hyp[:l]+z['word']+hyp[r:]
 return new if risk(new)==risk(hyp) else None
