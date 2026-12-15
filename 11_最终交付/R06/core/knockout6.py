"""Post-selected diagnostics only. Each comparison has the same audio, length, precision and batch."""
from reserve6 import *
import types
METHODS=['base','all','without','solo','wrong_audio','wrong_meaning','replicate']
def run():
 torch.set_num_threads(2)
 e=old();d=loadstudent(e);orig=d.orig
 keys,cut,sd=d.bank
 words=sorted(json.load(open(D/'solo.json')))
 trials=[]
 def attached(t,input_features,feature_attention_mask=None,audio_feature_lengths=None):
  parts=[]
  handles=[t.audio_tower.layers[i].register_forward_hook(lambda m,a,o:parts.append(o[0])) for i in (15,21)]
  try:y=orig(input_features,feature_attention_mask=feature_attention_mask,audio_feature_lengths=audio_feature_lengths)
  finally:
   for h in handles:h.remove()
  x=torch.cat(parts+[y],dim=1)
  n=feature_attention_mask.sum(-1).long()
  sizes=((n%100+7)//8+n//100*13).tolist()
  assert len(sizes)==len(METHODS) and len(set(sizes))==1
  with torch.autocast('cuda',dtype=torch.bfloat16):v=d.ctc.hidden(x)
  a,mask=pad(v.float().split(sizes));features=d.metric(a[mask]).split(sizes)
  one=cut+100;one[k]=cut[k]
  leave=cut.clone();leave[k]+=100
  outputs=[]
  for method,feature in zip(METHODS,features):
   params=keys,cut,sd
   value=d.values
   if method=='without':params=keys,leave,sd
   if method in ['solo','wrong_audio','wrong_meaning']:params=keys,one,sd
   if method=='wrong_audio':params=(keys.roll(1,0),one.roll(0,0),sd.roll(1,0))
   if method=='wrong_meaning':value=value.roll(1,0)
   z,p=readout(find(feature,*params),value)
   if method=='base':p=p*0
   outputs.append(torch.cat([z,p],1))
  delta,_=d.head(torch.cat([x.float(),torch.cat(outputs)],1))
  return y+delta.to(y.dtype)
 d.t.get_audio_features=types.MethodType(attached,d.t)
 for part,label in [('reserve','reservefirst'),('dev','devtutors')]:
  inputs={z['id']:z['audio'] for z in rows(P/f'{part}.inputs.jsonl')}
  score=json.load(open(D/f'{label}.json'))['models']['tutor']['keyword']['solo']
  for direction in ['gain','loss']:
   for i,w in score[direction]:
    k=words.index(w)
    x=engine.read_audio(inputs[i])
    assert len(x)<=480000
    hy=e.recognize([x]*len(METHODS))
    z=dict(part=part,word=w,id=i,initial=direction,**{name:r['hyp'] for name,r in zip(METHODS,hy)})
    trials.append(z)
    print('[CASE]',part,i,w,direction,[(name,w in z[name]) for name in METHODS])
 with open(D/'knockout.json','x') as f:json.dump(trials,f,ensure_ascii=False,indent=1)
 print('[DONE]',len(trials))
if __name__=='__main__':run()
