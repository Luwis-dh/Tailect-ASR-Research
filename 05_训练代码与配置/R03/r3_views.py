"""Nonsilence-boundary perturbations for short utterances. No transcript inputs."""
import numpy as np
import math
SR=16000
def extent(x):
 assert x.ndim==1 and len(x) and np.isfinite(x).all()
 n=len(x);lenbox=320
 q=np.pad(x,(0,-n%lenbox)).reshape(-1,lenbox)
 vol=10*np.log10(np.maximum(1e-12,np.mean(q*q,axis=1)))
 floor=float(np.percentile(vol,12));top=float(np.percentile(vol,96))
 if len(vol)<6 or top-floor<12 or top<-58:return 0,n,False
 # Expand on both sides to retain quiet consonants. No edits to original samples.
 lim=min(top-14,max(floor+6,top-34))
 mask=np.flatnonzero(vol>=lim)
 if len(mask)<3:return 0,n,False
 i=max(0,lenbox*int(mask[0])-int(.24*SR));j=min(n,lenbox*(int(mask[-1])+1)+int(.30*SR))
 return i,j,(j-i)>=.32*SR and (n-j+i)>=.54*SR
def stats(x):
 i,j,ok=extent(x);n=len(x);coverage=(j-i)/n
 return dict(start=i/SR,stop=j/SR,original=n/SR,window=(j-i)/SR,kept=round(coverage,4),ok=bool(ok),
             short=bool(ok and n<=9*SR and j-i<=3.3*SR and coverage<.76),peak=float(np.max(np.abs(x))))
def variants(x):
 a,b,ok=extent(x)
 cropped=x[a:b] if ok else x
 # Independent full-signal phase perturbation leaves every sample intact.
 origin=np.pad(x,(int(.23*SR),int(.11*SR)))
 # Keep natural amplitude range. Normalization is a separate diagnostic.
 return {'whole':x,'shift':origin,'window':cropped,'gain':cropped*np.float32(min(5.,.75/max(.01,float(np.max(abs(cropped)))))),
    'pad':np.pad(cropped,(int(.13*SR),int(.23*SR)))}
def profile():
 from pathlib import Path as P
 import json,soundfile as sf
 from collections import defaultdict
 out=defaultdict(list)
 known=set(json.loads(P('runs/R02_mid/ids.json').read_text()))
 assert len(known)==487
 for i,line in enumerate(P('../tiantai_ready_1214/validation.jsonl').open(),1):
  if 'validation-'+str(i) not in known:continue
  x=json.loads(line)
  sig,sr=sf.read(x['audio'],dtype='float32');assert sr==SR
  from adapt import source
  out[source(x['audio'])].append(stats(sig))
 summary={}
 for k,z in out.items():
  summary[k]={'n':len(z),'short':sum(v['short'] for v in z),'ok':sum(v['ok'] for v in z),
    'medians':{f:round(float(np.median([v[f]for v in z])),4)for f in ('original','window','kept','start','peak')}}
 print('[PROFILE]',json.dumps(summary))
 P('state/R03_views_profile.json').write_text(json.dumps(summary,indent=1))
if __name__=='__main__':profile()
