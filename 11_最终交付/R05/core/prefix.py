"""Exploratory subword verification. No transcript used for inference. Inclusive last frame."""
from detector import *
import combine,scorefreq
@torch.inference_mode()
def match(qs,spans,xs,bg):
 def norm(x):
  return F.normalize(((x.cuda().float()-mu)/sd).clamp(-4,4),dim=-1).flatten(1)
 if bg:
  c=torch.cat(bg).float().cuda()
  mu=c.mean(0);sd=c.std(0).clamp_min(.001)
 else:
  mu,sd=torch.load(D/'prefix.stats.pt',map_location='cuda',weights_only=True)
 def pool(q):
  return F.normalize(q.view(len(q),9,5,1024),dim=-1)[:,:,1:4].flatten(2)
 idx=torch.tensor([[j,l,r-1] for j,(l,r) in enumerate(spans)],device='cuda')
 q=pool(spanvec(pad_sequence([norm(x) for x in qs],batch_first=True),idx,n=9))
 span=(idx[:,2]-idx[:,1]+1).float()
 vals=[];positions=[]
 for j in range(0,len(xs),32):
  g=xs[j:j+32]
  y=pad_sequence([norm(x) for x in g],batch_first=True)
  ix,slots,n=index(list(map(len,g)),(4,5,6,7,8,9,10,11,12,14,16,19))
  s=[]
  for z in ix.split(2048):
   target=pool(spanvec(y,z,n=9))
   a=torch.einsum('bnc,qnc->bnq',target.half(),q.half()).float()/3
   s.append(torch.stack([a[:,:3].mean(1),a[:,3:6].mean(1),a[:,6:].mean(1)],1))
  a=torch.cat(s)
  pen=.055*torch.log((ix[:,2:3]-ix[:,1:2]+1)/span[None]).abs()
  methods=torch.stack([a.mean(1),a.mean(1)*.5+.5*a[:,0],a.mean(1)*.5+.5*a.amin(1),a[:,1:].mean(1)],dim=1)-pen[:,None]
  packed=y.new_full((len(g),n,4,len(q)),-4)
  packed[ix[:,0],slots]=methods
  best,k=packed.max(1)
  addr=ix[:,0].bincount(minlength=len(g))
  loc=ix[k+(addr.cumsum(0)-addr)[:,None,None],1:]
  vals.append(best.cpu());positions.append(loc.cpu())
 return torch.cat(vals).numpy(),torch.cat(positions).numpy()
@torch.inference_mode()
def main():
 torch.set_num_threads(2)
 bg=data('bg')
 out={}
 for key in ['dev','lock','cash']:
  if key=='cash':
   rows=json.load(open(D/'cashcheck.json'))
   a=items('train')
   c={z['id']:z['audio'] for z in loadrows(M/'cashinputs.jsonl')}
   waves=[read(c[z['id']] if z['id'] in c else a[int(z['id'][1:])][0]) for z in rows]
   model=backbone()
   xs=[x for j in range(0,len(waves),24) for x in encode(model,waves[j:j+24])]
   qs=[data('mine.queries')[3],xs[13]]
   span=[(26,39),(25,35)]
  else:
   qs,span,_,_=qsinfo(key);xs=data(key+'.inputs')
  s,loc=match(qs,span,bg+xs,bg)
  np.savez(D/(key+'.prefix.npz'),s=s,loc=loc)
  z=(s[len(bg):]-s[:len(bg)].mean(0))/s[:len(bg)].std(0).clip(min=.01)
  out[key]={}
  for k,name in enumerate(['full','onset','weak','suffix']):
   score=z[:,k]
   if key=='cash':
    desc={}
    for h in [0,1]:
     for i in ([13,20] if h==0 else [20]):
      rank=int((score[:,h]>=score[i,h]).sum())-int(h==1 and score[13,h]>=score[i,h])
      desc[str(h)+'_'+rows[i]['id']]=[rank,loc[len(bg)+i,k,h].tolist()]
   else:
    y,_=combine.truth(key);desc=scorefreq.ranks(y,score)
    desc={k:desc[k] for k in ['mAP','microAP']}
   out[key][name]=desc
   print(key,name,desc)
 (D/'prefix.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':
 if 'build' in sys.argv:
  c=torch.cat(data('bg')).float().cuda()
  save((c.mean(0).cpu(),c.std(0).clamp_min(.001).cpu()),D/'prefix.stats.pt')
 else:main()
