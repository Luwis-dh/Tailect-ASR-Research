"""Estimate registration peak propensity on unrelated speech. No textual rank input."""
from pcscore8 import *
from pcold8 import old
from pcselect8 import clash
def background(g,tr,plans):
 avoid={g[v[0]]['ref'] for r in plans for v in r['pos']}
 candidates=defaultdict(list);count=Counter();stats8={};tagged={}
 for label in ('proxy','cold'):
  q,w,src,d,m=old(label)
  avoid.update(t['ref'] for t in q)
  avoid.update(t['ref'] for t in src.values() if 'ref' in t)
  tagged[label]=(q,w,src)
 for j,t in enumerate(g):
  s=t['ref']
  if t['group'] in tr and 7<=len(s)<=35 and s not in avoid:candidates[t['group']].append(j)
 chosen=[];used=[]
 for group in sorted(tr,key=horder):
  for a,b in [(7,12),(13,18),(19,24),(25,35)]:
   pool=sorted(candidates[group],key=lambda x:(max(a-len(g[x]['ref']),0,len(g[x]['ref'])-b),horder(x,a)))
   for i in pool:
    s=g[i]['ref']
    if any(clash(s,t) for t in avoid) or any(clash(s,t) for t in used):continue
    count['bin' if a<=len(s)<=b else 'outside']+=1
    chosen.append(i);used.append(s);break
   else:raise RuntimeError('group too small')
 assert len(set(chosen))==120
 membership={}
 for label,(q,w,src) in tagged.items():
  who={g[j]['group'] for j in chosen}
  membership[label]=dict(query=sum(t['group'] in who for t in q),teacher=sum(t.get('group') in who for t in src.values()))
 notes=dict(n=len(chosen),unique=len(set(chosen)),sameLength=dict(count),talkers=len(tr),
   frames=stats([g[j]['sec'] for j in chosen]),hash=hashlib.sha256(','.join(map(str,chosen)).encode()).hexdigest(),
   overlap_by_key_only=membership)
 return chosen,notes
def presave(plans,h,mode):
 if mode=='old':
  vals=[];ws=[]
  for label in ['proxy','cold']:
   g,w,src,d,m=old(label)
   b=jsondata(f'banks/{label}.json')['config']
   bank={v['word']:v for v in (b['entries']+(jsondata('models/factory8.json') if b['factory'] else []))}
   for word in w:
    d=bank[word]
    vals.append(torch.from_numpy(np.frombuffer(base64.b64decode(d['sound8']),dtype='<f2').reshape(16,384).copy()).float())
    ws.append(word)
  return torch.stack(vals),ws
 vals=[];ws=[];cursor=0
 if mode!='inside':
  f=np.load(D/'private_isolated.npz',allow_pickle=False)
  assert str(f['sig'])=='ce3fb033a85949aeb93cca8f2c60807a993ec245228f28e10a810002bb3c905f'
  refs=torch.from_numpy(f['h'][:,0 if mode=='cut' else 1]).float()
 for z in plans:
  for k,(j,i,l,r) in enumerate(z['pos']):
   vals.append(resample(h[j][l:r]) if mode=='inside' else refs[cursor+k])
   ws.append(z['words'][k%len(z['words'])])
  cursor+=len(z['pos'])+4*(z['kind']=='lex')
 assert cursor==5882 and len(vals)==4570
 return torch.stack(vals),ws
@torch.inference_mode()
def infer(model,reflist,xs,mode):
 # Split at batch boundaries to reduce latency while keeping CPU-only execution.
 start=time.monotonic();net=model.net
 sort=sorted(range(len(xs)),key=lambda i:len(xs[i]))
 result=[]
 encoded=model.register(reflist)
 keys=[encoded.key_audio,encoded.key_gate]
 worst=0.
 for n in range(0,len(xs),10):
  part=[xs[k].float() for k in sort[n:n+10]]
  h=torch.nn.utils.rnn.pad_sequence(part,batch_first=True)
  mask=torch.arange(h.size(1))[None,:]<torch.tensor(list(map(len,part)))[:,None]
  q=net.search(h,mask)
  chunk=max(1,int(24000/(h.size(1)*len(h))))
  y=[]
  for j in range(0,len(reflist),chunk):
   val=net.score(q,[v[j:j+chunk] for v in keys],mask)
   y.append(val.masked_fill(~mask[:,None,:],-torch.inf).amax(-1))
  z=torch.cat(y,1).numpy()
  if n%30==0:
   from gridapi8 import GridScorer
   alt=GridScorer(checked('rival/grid8/gridB.pt'),device='cpu',hear_sha=HSHA)
   ix=[n%7,len(reflist)-1]
   u=alt.register(reflist[ix])(part[0]).amax(0).numpy()
   err=float(np.max(abs(z[0,ix]-u)));worst=max(worst,err)
   if err>=.001:raise RuntimeError('mismatch')
   print('[BACKGROUND]',mode,n,len(reflist),round(time.monotonic()-start,2))
  result.append(z)
 v=np.concatenate(result,0)[np.argsort(sort)]
 assert np.isfinite(v).all() and v.shape==(120,len(reflist))
 return v,worst
def main(modes):
 tic=time.monotonic()
 plans=ready();g,tr=train();h=tensor('augment',g);chosen,scope=background(g,tr,plans)
 print('[START]',scope,round(time.monotonic()-tic,1))
 from gridapi8 import GridScorer
 model=GridScorer(checked('rival/grid8/gridB.pt'),device='cpu',hear_sha=HSHA)
 for mode in modes:
  assert mode in ('inside','old','cut','trim')
  f=D/('private_bg_'+mode+'.npz')
  if f.is_file():
   v=np.load(f)
   assert list(v['ids'])==chosen
   print('[KEEP]',mode,digest(f));continue
  refs,ws=presave(plans,h,mode)
  yy=np.array([[w in g[j]['ref'] for w in ws] for j in chosen])
  vals,worst=infer(model,refs,[h[j] for j in chosen],mode)
  markwrite(f.name,dict(score=vals,ids=np.array(chosen),y=yy.astype(bool)))
  commit('bg_'+mode+'.json',dict(mode=mode,sha=digest(f),scope=scope,touched=int(yy.any(0).sum()),positive=int(yy.sum()),
    count=yy.size,err=worst,program=digest(Path(__file__)),design=digest(D/'bias8.md')))
 print('[DONE]',round(time.monotonic()-tic,1))
if __name__=='__main__':main(sys.argv[1:])

