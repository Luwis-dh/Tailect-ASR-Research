"""One contextual hint per recording. Text and audio enter before generation.
Not used by release. No direct alteration of the transcript or vocabulary.
"""
from reserve6 import *
import types
@torch.no_grad()
def archive():
 g,x=data()
 rng=random.Random(6510)
 ix=rng.sample([i for i,r in enumerate(g) if r['kind']=='general'],240)
 h=extract(bare(),[x[i] for i in ix])
 m=Relate().cuda();m.load_state_dict(torch.load(D/'relate900.pt',weights_only=True)['net']);m.eval()
 a,mask=pad(h)
 temp=D/'cuebg.pt'
 assert not temp.exists()
 save(m(a[mask]).cpu(),temp)
 print('[BACKGROUND]',len(ix),int(mask.sum()))
def hook(e,d):
 # Only add one word, no competition with other words. Use the same frozen scaling.
 d.remove()
 def attached(t,input_features,feature_attention_mask=None,audio_feature_lengths=None):
  d.calls+=1;parts=[]
  handles=[t.audio_tower.layers[i].register_forward_hook(lambda m,a,o:parts.append(o[0])) for i in (15,21)]
  try:y=d.orig(input_features,feature_attention_mask=feature_attention_mask,audio_feature_lengths=audio_feature_lengths)
  finally:
   for handle in handles:handle.remove()
  x=torch.cat(parts+[y],dim=-1)
  n=feature_attention_mask.sum(-1).long()
  sizes=((n%100+7)//8+n//100*13).tolist()
  with torch.autocast('cuda',dtype=torch.bfloat16):h=d.ctc.hidden(x)
  v,mask=pad(h.float().split(sizes))
  f=d.metric(v)
  keys,cut,sd=d.bank
  match=(f*keys[:,None,:]).sum(-1)
  p=torch.sigmoid(((match-cut[:,None])/sd[:,None]-.30)*2.8)
  vals=d.values[:,None,:].expand(len(v),v.size(1),-1)[mask]
  z,_=d.head(torch.cat([x.float(),vals,p[mask][:,None]],1))
  d.peak.append(float(p[mask].max()))
  return y+z.to(y.dtype)
 d.peak=[]
 d.t.get_audio_features=types.MethodType(attached,d.t)
 return d
@torch.inference_mode()
def prompt(e,x,text):
 if not (3200<=len(x)<=160000) or engine.silence_or_noise(x):raise ValueError('Reference should contain one clear word')
 if not text.isalnum() or not 1<=len(text)<=8:raise ValueError('Invalid word')
 d=loadstudent(e);d.remove()
 v=encode(e.w,[x])[0].cuda()
 with torch.autocast('cuda',dtype=torch.bfloat16):v=d.ctc.hidden(v).float()
 a,b=wordrange(x);span=(a,b)
 a=int(13*a/16000);b=max(a+1,round(b*13/16000));v=v[a:b]
 if len(v)==0:raise ValueError('No active frames')
 key=d.metric(v.mean(0,keepdim=True))
 bg=torch.load(D/'cuebg.pt',weights_only=True,map_location='cuda')
 sim=bg@key.T
 d.bank=(key,sim.quantile(.999,dim=0),sim.std(0).clamp_min(.02))
 d.values=embed(e.w.model.thinker,e.w.processor.tokenizer,[text])
 return hook(e,d),span
def test():
 sys.path.insert(0,str(P))
 from score import valid,present,norm
 g=rows(P/'reserve.gold.jsonl');inp=rows(P/'reserve.inputs.jsonl')
 words=sorted(json.load(open(D/'solo.json')))
 read=lambda name:rows(D/f'reserve.{name}.jsonl')
 v51=read('V51')
 assert [z['id'] for z in g]==[z['id'] for z in inp]==[z['id'] for z in v51]
 def choose(z):
  order=sorted(words,key=lambda w:hashlib.sha256(('onecue'+z['id']+w).encode()).hexdigest())
  pos=next((w for w in order if w in z['keywords'] and valid(z['ref'],w)),None)
  neg=next(w for w in order if not present(z['ref'],w,True))
  return pos,neg
 plan=[choose(z) for z in g]
 e=old();d=hook(e,loadstudent(e))
 keys,cut,sd=d.bank;vals=d.values
 todo=sorted(range(len(inp)),key=lambda i:len(engine.read_audio(inp[i]['audio'])))
 root=D/'cue';root.mkdir(exist_ok=True,mode=0o700)
 for mode in ['paired','absent','wrong']:
  r={}
  for j in range(0,len(todo),16):
   path=root/f'{mode}.{j}.json'
   if not path.exists():
    take=todo[j:j+16];waves=[engine.read_audio(inp[i]['audio']) for i in take]
    selected=[words.index((plan[i][0] if mode!='absent' else None) or plan[i][1]) for i in take]
    alt=[words.index(plan[i][1]) for i in take] if mode=='wrong' else selected
    d.bank=keys[alt],cut[alt],sd[alt];d.values=vals[selected]
    assert max(map(len,waves))<=480000 and not any(engine.silence_or_noise(x) for x in waves)
    result=e.recognize(waves)
    rows0=[dict(id=g[i]['id'],pos=plan[i][0],neg=plan[i][1],text=a['hyp'],status=a['status']) for i,a in zip(take,result)]
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(rows0,ensure_ascii=False));tmp.replace(path)
   r.update({z['id']:z for z in json.load(open(path))})
   if j%160==0:print(mode,j)
  assert len(r)==len(g)
  p=D/f'cue.{mode}.jsonl'
  p.write_text(''.join(json.dumps(r[z['id']],ensure_ascii=False)+'\n' for z in g))
 print('[DONE]')
if __name__=='__main__':
 torch.set_num_threads(2)
 if 'build' in sys.argv:archive()
 if 'test' in sys.argv:test()
