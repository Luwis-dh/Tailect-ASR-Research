from common7 import *
import soundfile as sf
def setup():
 a=[]
 for stem,word in [('Sister','姐姐'),('Hat','帽子')]:
  for z in json.load(open(O/f'census_{stem}.wav.json')):
   a.append(dict(id='train-'+str(z['id']),audio=z['audio'],ref=z['script'],word=word,old=z['V51'],cue=z['paired']))
 for kind,rows0 in [('inputs',[dict(id=z['id'],audio=z['audio']) for z in a]),('gold',a)]:
  (R/'panel'/('diag.'+kind+'.jsonl')).write_text(''.join(json.dumps(z,ensure_ascii=False)+'\n' for z in rows0))
@torch.no_grad()
def trace(e,part):
 inp=panel(part); words=bank()['words'];tok=e.w.processor.tokenizer
 token=[tok.encode(w,add_special_tokens=False) for w in words]
 print(dict(zip(words,token)))
 ks=sorted(set(k for row in token for k in row));ix=torch.tensor(ks,device='cuda')
 todo=sorted(range(len(inp)),key=lambda i:sf.info(inp[i]['audio']).frames)
 top=[];obs=[None]*len(inp)
 def hook(m,a,out):
  v=out[:,-1,:].float()
  top.append((v.index_select(1,ix)-v.max(1,keepdim=True).values).clamp_min(-40))
 h=e.w.model.thinker.lm_head.register_forward_hook(hook)
 for j in range(0,len(inp),16):
  ids=todo[j:j+16];x=[engine.read_audio(inp[i]['audio']) for i in ids]
  good=[i for i,y in enumerate(x) if not engine.silence_or_noise(y)]
  top.clear()
  outs=e.recognize(x,True)
  if good:
   a=torch.stack(top,1).cpu()
   for k,i in enumerate(good):
    z=outs[i];obs[ids[i]]=dict(gap=a[k,:z['tokens']],tokens=z.get('token_ids',[]),hyp=z['hyp'])
  if j%160==0:print('trace',part,j)
 h.remove()
 save(dict(obs=obs,words=words,ks=ks,token=token),C/(part+'_trace.pt'))
if __name__=='__main__':
 torch.set_num_threads(2)
 if 'diag' in sys.argv:setup();cacher(['diag'])
 e=orig()
 for p in sys.argv[1:]:trace(e,p)
