"""A locality gate on the same latent word keys. All offsets stay in one recording."""
import torch,types
from lexical import WordDialect,F
class Ordered(WordDialect):
 def install(self):
  def attached(t,input_features,feature_attention_mask=None,audio_feature_lengths=None):
   self.calls+=1
   parts=[]
   handles=[t.audio_tower.layers[i].register_forward_hook(lambda m,a,o:parts.append(o[0])) for i in [15,21]]
   try:y=self.orig(input_features,feature_attention_mask=feature_attention_mask,audio_feature_lengths=audio_feature_lengths)
   finally:
    for hook in handles:hook.remove()
   x=torch.cat(parts+[y],dim=-1)
   scores=(self.net.proj(x)@self.net.keys.T).reshape(len(x),-1,3)
   n=feature_attention_mask.sum(-1).long()
   lengths=(n%100+7)//8+n//100*13
   # boundary flags from the same cumulative lengths used in the audio frontend
   ids=torch.searchsorted(lengths.cumsum(0),torch.arange(len(y),device=y.device),right=True)
   def shift(v,k):
    return v.roll(k,0).masked_fill((ids!=ids.roll(k))[:,None],-2.)
   def neighbor(v,d):
    w=shift(v,d)
    w=torch.maximum(w,shift(v,d*2))
    return torch.maximum(w,shift(w,d*2))
   left=neighbor(scores[:,:,0],1)
   right=neighbor(scores[:,:,2],-1)
   p=((left+right+scores[:,:,1]).float()/3).amax(-1,keepdim=True)
   p=torch.maximum(p,torch.maximum(neighbor(p,1),neighbor(p,-1)))
   gate=torch.sigmoid((p-getattr(self,'level',.79))*56)
   delta,_=self.net(x)
   return y+(delta.float()*gate*self.gain).to(y.dtype)
  self.t.get_audio_features=types.MethodType(attached,self.t)
  return self
if __name__=='__main__':
 from base6 import mid,D
 from bench import evaluate
 torch.set_num_threads(2)
 e=mid()
 d=Ordered(e,D/'lex400.pt').install()
 for label,threshold in [('order',.79),('loose',.64)]:
  d.level=threshold
  for part in ['short','memory','dev']:evaluate(e,label,part,d)
 print('[DONE]')
