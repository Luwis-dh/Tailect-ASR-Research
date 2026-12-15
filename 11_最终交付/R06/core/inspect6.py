from lexical import *
from data6 import *
@torch.no_grad()
def main():
 torch.set_num_threads(3)
 g,x=data()
 W=torch.load(D/'lex400.pt',map_location='cpu',weights_only=True)
 n=len(W['ids'])
 b=Lexical(n);b.load_state_dict(W['net'])
 plot=[]
 cache={i:torch.load(C/f'mid{i}.pt',mmap=True,weights_only=True) for i in range(0,len(g),512)}
 lookup={i:k for k,i in enumerate(W['ids'])}
 rng=random.Random(600)
 for key,select in [('words',[j for j,r in enumerate(g) if r['kind']=='word']),('other',rng.sample([j for j,r in enumerate(g) if r['kind']=='general'],240))]:
  v=[]
  for j in range(0,len(select),40):
   ii=select[j:j+40];mid=[]
   for k in ii:mid.append(cache[k//512*512][k%512])
   q=b.proj(torch.cat(mid)).float()
   a=(q@b.keys.T).reshape(len(q),n,3)
   for k,s in zip(ii,a.split([len(i) for i in mid])):
    own=lookup.get(g[k]['id'],-1)
    scores=s.amax(0)
    mask=torch.arange(n)!=own
    peak=scores.amax(-1);weak=scores.amin(-1)
    cov=scores.mean(-1)
    order=(scores[:,0]>0)
    vec=[peak[mask].max(),weak[mask].max(),cov[mask].max(),(peak-b.cut)[mask].max(),(cov-b.cut)[mask].max(),peak[own],weak[own],cov[own],(peak-b.cut)[own],(cov-b.cut)[own]]
    v.append([float(z) for z in vec])
  print(key,np.quantile(v,[.1,.5,.9],axis=0).round(3))
main()
