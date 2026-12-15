"""Counts only inside a clean, non-call R08 training subset. No raw sentence or path outputs."""
import os,sys,hashlib,time,json,re
from pathlib import Path
from collections import Counter,defaultdict
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='2'
os.environ['CUDA_VISIBLE_DEVICES']=''
os.umask(0o077)
HERE=Path(__file__).resolve().parent
R=HERE.parent
C=Path('/dev/shm/r08')
AUG=R/'panel/augment.jsonl'
ASHA='0bd34b38b7a22a9724d43f3279a258cfa0ba6730aec6b96ec2032b04e174577a'
HEAR=R/'models/hearB.pt'
HSHA='9c73aee85c6b44f42085162a7f02aa62cdf788f470ff1955ba060b6146b381dc'
PAIR=re.compile(r'(?=([一-鿿])\1)')
TRIP=re.compile(r'(?=([一-鿿])([一-鿿])\1)')
def digest(f):
 with open(f,'rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def commit(f,d):
 body=(json.dumps(d,sort_keys=True,ensure_ascii=False,indent=1,allow_nan=False)+'\n').encode()
 p=HERE/f
 if p.is_file():assert p.read_bytes()==body
 else:
  with p.open('xb') as o:o.write(body)
 print('[OUTPUT]',f,digest(p),len(body))
def raw():
 assert digest(AUG)==ASHA and digest(HEAR)==HSHA
 data=[json.loads(row) for row in AUG.open(encoding='utf8')]
 assert all(z['group'] and z['src']=='magic' and z['kind']=='general' for z in data)
 assert len(data)==len({v['sha'] for v in data})==40670
 return data
def interior(s,m,length):
 j=m.start();a=m.group(1)
 return j>0 and j+length<len(s) and s[j-1]!=a!=s[j+length]
def inventory():
 g=raw();whole=sum(len(z['ref']) for z in g)
 out=dict(script=digest(__file__),train=ASHA,count=len(g),groups=len({r['group'] for r in g}),symbols=whole)
 for n,op,t in [(2,PAIR,'AA'),(3,TRIP,'ABA')]:
  labels=Counter();sp=defaultdict(set);rows=set();people=set();contexts=Counter();allcnt=0
  for i,r in enumerate(g):
   s=r['ref']
   for a in op.finditer(s):
    if n==3 and a.group(1)==a.group(2):continue
    allcnt+=1
    if not interior(s,a,n) or len(s)<6:continue
    w=a.group(1)
    labels[w]+=1;sp[w].add(r['group']);rows.add(i);people.add(r['group'])
    if n==3:contexts[a.group(2)]+=1
  body=dict(all=allcnt,interior=sum(labels.values()),labels=len(labels),rows=len(rows),groups=len(people),
      counts={w:[k,len(sp[w])] for w,k in labels.most_common(60) if k>=8 and len(sp[w])>=6},
      middles={w:k for w,k in contexts.most_common(12) if k>=20})
  print('[INVENTORY]',t,body)
  out[t]=body
 commit('inventory.json',out)
if __name__=='__main__':inventory()

