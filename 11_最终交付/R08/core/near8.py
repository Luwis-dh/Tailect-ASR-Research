"""Phonetic confusion hypotheses induced solely from clean training acoustics.
These are errors of a letter classifier. They do not assert phonemic identity.
"""
from tapes8 import *
def derive(base):
 model,clf,chars=getctc(base,'cpu')
 g,x=fitdata(base);data=anchors(base)['pos']
 n=len(chars);lut={c:i for i,c in enumerate(chars)}
 coll=torch.zeros((n,n),dtype=torch.float32);counts=torch.zeros(n)
 print('[TRAIN]',len(x),n)
 tic=time.time();hit=0
 with torch.no_grad():
  for j in range(0,len(x),380):
   ix=[i for i in range(j,min(len(x),j+380)) if data[i]]
   h=torch.cat([x[i][data[i]] for i in ix]).float()
   idx=torch.tensor([lut[c] for i in ix for c in g[i]['ref']])
   scores=clf(h);scores[:,0]=-50.
   y=scores.argmax(-1);hit+=(idx==y).sum().item()
   prob=torch.softmax(scores/1.65,-1)
   coll.index_add_(0,idx,prob)
   counts.index_add_(0,idx,torch.ones(len(h)))
   if j%(380*30)==0:print('[PROGRESS]',j,len(x),round(time.time()-tic,2))
 print('[HIT]',hit,int(counts.sum()))
 # Use a geometric association score to reduce common characters as hubs.
 p=coll/(counts[:,None]+4.)
 h=((p+p.T)*.5+.4*torch.sqrt((p*p.T).clamp_min(0)))
 h[:,0]=0;h[0,:]=0
 h.fill_diagonal_(0)
 val,ix=torch.topk(h,12,1)
 # Keep neighbors with at least three observations in the corpus.
 terms={}
 for i,c in enumerate(chars):
  if counts[i]<3:continue
  terms[c]=[[chars[j],round(float(p),5)] for p,j in zip(val[i],ix[i]) if counts[j]>=3 and p>.002 and 0x4e00<=ord(chars[j])<=0x9fff]
 item=dict(name=base,encoder=digest(D/(base+'.pt')),head='viterbi positive frame / 1.65',observed=int(counts.sum()),assoc=terms)
 path=D/(base+'_confusions.json')
 b=json.dumps(item,ensure_ascii=False,separators=(',',':')).encode()
 if path.exists():assert b==path.read_bytes()
 else:
  with open(path,'xb') as f:f.write(b)
 print('[SAVE]',len(terms),sum(map(len,terms.values())),digest(path))
 print('[EXAMPLE]',{c:terms.get(c,[])[:4] for c in '暑水假果工油柚子天明起亮太娘奶奶父亲'})
if __name__=='__main__':
 torch.set_num_threads(3)
 derive(sys.argv[1])
