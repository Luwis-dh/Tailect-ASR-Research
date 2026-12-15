from train import *
from match import *
from rapidfuzz.distance import Levenshtein as L
def histories(name):
 return {int(z['id'].split('-')[1]):z['hyp'] for z in map(json.loads,open('runs/'+name+'/pred.jsonl'))}
def corpus():
 a=histories('R03_same_dev1_vcontrol_best')
 b=histories('R03_c_dev1_R03_F1_4000')
 v=items('validation')
 return [(i,norm(a[i]),norm(b[i]),v[i][1],v[i][2]) for i in a if i!=637]
def summary():
 for ep in range(1,8):
  if not (D/f'dev{ep}.json').exists():continue
  c=json.load(open(D/f'dev{ep}.json'))
  data=corpus()
  for y in [False,True]:
   q=[(a,b,c[str(i)],t) for i,a,b,t,s in data if ('yubao' in s)==y]
   print(ep,y,len(q),sum(len(z[-1]) for z in q),[(sum(L.distance(z[k],z[-1]) for z in q),sum(z[k]==z[-1] for z in q)) for k in range(3)])
   if y:print(' '.join(t+'='+h for a,b,h,t in q if h!=a))
def make():
 v=items('validation')
 dev=torch.load(D/'dev.pt',weights_only=True)
 bank=torch.load(D/'bank.pt',weights_only=True)
 mu,sd,refs,names,dur=bank
 keys=[]
 for i,x in dev.items():
  if '/vocabulary/' in v[i][0] and 'yubao' in v[i][2] and len(v[i][1])>=2:
   lo,hi=active(read(v[i][0]),len(x))
   keys.append((v[i][1],x[lo:hi]))
 r=torch.cat([fixed(unit(x,mu,sd)[None]) for t,x in keys])
 bank=(mu,sd,torch.cat([refs,r]),names+[t for t,x in keys],torch.cat([dur,torch.tensor([len(x) for t,x in keys])]))
 torch.save(bank,D/'reference.pt')
 out={}
 for i,x in dev.items():
  if i==637:continue
  out[i]=search(x,bank)
 json.dump(out,open(D/'dev_match.json','w'),ensure_ascii=False)
 for s in (.65,.7,.75,.8,.85,.9,.95):
  keep=[i for i,z in out.items() if z and z[0][1]>=s]
  print('match',s,len(keep),sum(out[i][0][0] in v[i][1] for i in keep))
 print('enrolled',[(t,out[i][0][:2]) for i in out if (t:=v[i][1]) in [k[0] for k in keys] and 'yubao' in v[i][2]])
if __name__=='__main__':
 if 'build' in sys.argv:make()
 summary()
