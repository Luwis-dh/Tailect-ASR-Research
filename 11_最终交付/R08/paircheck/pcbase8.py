"""Pairwise intervention. Whitelist the train and legacy views. No scored file access here."""
import os,time,hashlib,re,itertools,sys,json,math,unicodedata,base64
from collections import defaultdict,Counter
from pathlib import Path
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
os.umask(0o077)
import numpy as np,torch
import torch.nn.functional as F
from rapidfuzz.distance import Levenshtein as Leven
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
D=Path(__file__).resolve().parent
R=D.parent
C=Path('/dev/shm/r08')
sys.path[:0]=[str(R/'core'),str(R/'rival/grid8'),str(R/'panel')]
HSHA='9c73aee85c6b44f42085162a7f02aa62cdf788f470ff1955ba060b6146b381dc'
CHECK={
'panel/augment.jsonl':'0bd34b38b7a22a9724d43f3279a258cfa0ba6730aec6b96ec2032b04e174577a',
'models/hearB.pt':HSHA,
'models/outline8.json':'5617f5c0b02b1a708bd8015dfc80e830a85173b7e9671f21b336b69df7701ed4',
'rival/grid8/gridB.pt':'7524cf61df00c7accee6ef88a4ee50d9397a05fe191280a5bf2ea7c9c75a65dc',
'rival/grid8/gridapi8.py':'69b61eb187574ae35bdba44ac2bcbd20abf1ac47d436faa2652b61e304c4b63b',
'rival/grid8/gridnet8.py':'377d5440713a7b733929f88298c6152419ea2fc774867eabb37585dbcb3281a4',
'core/cache8.py':'7cfb7a55f1acb3ee4c776ffd7a9c53eaa7f57e569f03dc9a4c302beabf6628b8',
'panel/lex8.py':'477aeae94eff09eaae4f891713104da812e7ecb7eeeb1fb02c8ab2e3aba25e57',
'panel/lex8.bin':'e53ee93a0583d16a99d33d0ae6fbc20a96c5b9201e2920e2e56eab6f6ad5843a',
'panel/wideseg8.py':'a2288bb10474c2d064938809c9576c7728840b1557146945b22ea8ce17cf5f93',
'panel/widelex8.bin':'d0af486d34a4172d9e6dcabcd9d155e7bd7223ed2ab08d8e36c6e0b05302bc5c',
'sets/mine.jsonl':'fdf490815e1960586bd7bd7614dcf524b5861da7ac118623d8cbc5211d9b7f65',
'sets/practice.jsonl':'c14849bc9ee0dbf5ca69d538d3819a2848da28f77286e24923cb2f738f2a4a0f',
'../R07/panel/cold.refs.jsonl':'ca6c0f8abfb7858b866aba973c30106c4399c6ba9663012ce9c4c67977e7ee69',
'../R07/panel/cold.gold.jsonl':'09d2578e26fa9d6d0258149bee341bc56ad842e0ad8052311c58255a49985edb',
'banks/cold.json':'5d5ba143b85a0fe9f93daf0d5d1bef3ab29da15ff784cfdc1f0caea1ad15ff6f',
'banks/proxy.json':'75703e8598e103f4b8b29c992a7ab6d4f891374e87d6a05be304109debea92fb',
'models/factory8.json':'7bbe1dd1c8ca045c4f860a170e63330e1c073c2aabbc83caf9f54162f62319d5',
}
SEED=807716
def horder(*v):return hashlib.sha256(('|'.join(map(str,[SEED,*v]))).encode()).digest()
def digest(f):
 with open(f,'rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def checked(s):
 f=R/s
 assert digest(f)==CHECK[s],s
 return f
def load(f):
 return torch.load(f,weights_only=True,mmap=True,map_location='cpu')
def jsondata(s):return json.loads(checked(s).read_text(encoding='utf8'))
def rows(s):return [json.loads(l) for l in checked(s).open(encoding='utf8')]
def commit(name,x):
 f=D/name
 b=(json.dumps(x,sort_keys=True,indent=1,allow_nan=False,ensure_ascii=False)+'\n').encode()
 if f.exists():assert f.read_bytes()==b,name
 else:
  with f.open('xb') as f1:f1.write(b)
 print('[OUTPUT]',name,digest(f),len(b))
def train():
 g=rows('panel/augment.jsonl')
 assert len(g)==len({v['sha'] for v in g})==40670 and all(z['kind']=='general' and z['src']=='magic' and z['group'] for z in g)
 groups=sorted({v['group'] for v in g},key=horder)
 assert len(groups)==93
 return g,set(groups[:30])
def form(x):return unicodedata.normalize('NFKC',x).casefold()
def tensor(part,g):
 assert part in ('augment','practice','cold')
 f=load(C/('h8.hearB.'+part+'.pt'))
 assert f['ids']==[r['id'] for r in g] and f['digest']==HSHA
 return f['h'].split(f['lens'])
def align():
 checked('core/cache8.py')
 from cache8 import viterbi
 m=load(checked('models/hearB.pt'))
 w,b=m['head']['weight'],m['head']['bias']
 ids={ch:j for j,ch in enumerate(m['chars'])}
 def forced(text,x):
  chars=np.array([ids.get(ch,0) for ch in text])
  if len(chars)==0 or chars.min()<1:return None
  y=np.zeros(2*len(chars)+1,np.int64)
  y[1::2]=chars
  emission=F.linear(x.float(),w[y],b[y]).numpy()
  return viterbi(emission,chars)
 return forced
def pos():
 f=D/'private_pos.npz';a=np.load(f,allow_pickle=False)
 return [v[:int(k)].tolist() for v,k in zip(a['p'],a['n'])]
def sim():
 a=np.load(D/'private_proto.npz',allow_pickle=False)
 w=a['cs'].tolist()
 idx={c:k for k,c in enumerate(w)}
 rel=a['rel']
 def get(c,d,m=0):
  if c==d:return 1.
  if c not in idx or d not in idx:return None
  return float(rel[m,idx[c],idx[d]])
 return get,w,rel
def markwrite(name,arr):
 f=D/name
 if f.is_file():
  z=np.load(f,allow_pickle=False)
  assert sorted(z.files)==sorted(arr)
  for k,x in arr.items():assert np.array_equal(z[k],x)
 else:
  with f.open('xb') as s:np.savez(s,**arr)
 print('[LOCAL]',name,digest(f),f.stat().st_size)
def stats(arr):
 x=np.asarray(arr)
 return [round(float(t),5) for t in [x.mean(),x.std(),*np.percentile(x,[5,25,50,75,95])]]

