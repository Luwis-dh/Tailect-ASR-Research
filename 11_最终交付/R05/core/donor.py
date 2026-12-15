from localize import *
from warp import paths
@torch.inference_mode()
def isolation(m,chars,part):
 # One alternative recording in natural speech; forced alignment uses only its own text.
 rows=loadrows(P/(part+'.alternate.jsonl'))
 features=data(part+'.alternate')
 a=items('train')
 texts=[a[z['id']][1] for z in rows]
 assert all(t[z['left']:z['left']+len(z['word'])]==z['word'] for t,z in zip(texts,rows))
 lut={c:i for i,c in enumerate(chars)}
 yy=transform(m,features)
 lp=m.head(pad_sequence(yy,batch_first=True).float()).log_softmax(-1)
 lens=torch.tensor(list(map(len,yy)),device='cuda')
 yl=torch.tensor(list(map(len,texts)),device='cuda')
 lab=torch.zeros((len(rows),2*max(map(len,texts))+1),dtype=torch.long)
 for i,t in enumerate(texts):lab[i,1:len(t)*2:2]=torch.tensor([lut.get(c,1) for c in t])
 lab=lab.cuda()
 peaks=paths(lp.gather(2,lab[:,None].expand(-1,lp.shape[1],-1)),lab,lens,yl)
 bounds=[];trim=[]
 for z,t,p,x in zip(rows,texts,peaks,features):
  i=z['left'];j=i+len(z['word'])
  if p:
   lo=max(0,int(p[i][1])-2) if not i else int((p[i-1][1]+p[i][1])*.5)+1
   hi=min(len(x),int(p[j-1][1])+3) if j==len(t) else int((p[j][1]+p[j-1][1])*.5)+1
  else:lo=int(len(x)*i/len(t));hi=int(len(x)*j/len(t))+1
  bounds.append((lo,hi))
  trim.append(read(z['audio'])[int(lo/13*16000):int(hi/13*16000)])
 return features,bounds,trim
@torch.inference_mode()
def testdonor(part):
 torch.set_num_threads(2)
 m,chars=loadnet();net=tower();metric=loadmetric(1,1400)
 f,ranges,waves=isolation(m,chars,part)
 assert all(len(x)>100 for x in waves)
 np.save(D/(part+'.donor.spans.npy'),np.array(ranges))
 bg=data('bg');n=len(bg)
 y=prep(m,bg+data(part+'.inputs'))
 reg=backbone()
 trim=[]
 for j in range(0,len(waves),36):trim.extend(encode(reg,waves[j:j+36]))
 for k,xs,r in [('aligned',f,ranges),('cut',trim,[(0,len(x)) for x in trim])]:
  q=prep(m,xs)
  bank=makebank(net,q,r,[])
  s,_,loc=detect(net,bank,y)
  a=querybank(metric,q,r)[None]
  z=netproject(metric,torch.cat(y)).split(list(map(len,y)))
  h,_,l=spansearch(a,z,metric)
  for key,out in [('tower',s),('metric',h)]:
   b=(out[n:]-out[:n].mean(0))/out[:n].std(0).clamp_min(.02)
   dump(k+key,b,part)
 print('[DONE]')
if __name__=='__main__':testdonor(sys.argv[1])
