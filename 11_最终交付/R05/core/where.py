from detector import *
@torch.inference_mode()
def main():
 torch.set_num_threads(2)
 m,chars=loadnet();net=loadmetric(1,1400)
 f=data('lock.alternate')
 a=np.load(D/'lock.donor.spans.npy')
 bg=data('bg');n=len(bg)
 y=prep(m,bg+data('lock.inputs'))
 z=netproject(net,torch.cat(y)).split(list(map(len,y)))
 parts={k:[] for k in ['true','offset','broad','far']};use=[]
 q=prep(m,f)
 for j,((l,r),x) in enumerate(zip(a,f)):
  dur=r-l
  p=len(x)-dur if len(x)-r>l else 0
  u=l+2 if len(x)-r>=2 else max(0,l-2)
  if p+dur<=l or p>=r:use.append(j)
  parts['true'].append((l,r))
  parts['offset'].append((u,u+dur))
  parts['broad'].append((max(0,l-2),min(len(x),r+2)))
  parts['far'].append((p,p+dur))
 scores={}
 for k,t in parts.items():
  query=querybank(net,q,t)[None]
  h,_,_=spansearch(query,z,net)
  norm=(h[n:]-h[:n].mean(0))/h[:n].std(0).clamp_min(.02)
  scores[k]=norm.cpu().numpy()
 np.savez(D/'control.npz',**scores)
 import combine
 gold,_=combine.truth('lock')
 report={'disjoint':use}
 for k,v in {**scores,'cut':np.load(D/'lock.cutmetric.npy')}.items():
  rank=combine.score.ranks(gold,v)
  ap=np.array(rank['per_word_AP'])
  report[k]=[ap.mean(),ap[use].mean(),rank['microAP']]
  print(k,len(use),report[k])
 (D/'control.json').write_text(json.dumps(report,indent=2))
main()
