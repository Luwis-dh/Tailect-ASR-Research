"""Which otherwise missed terms does each view add? Experiments on open material only.
Batched memory outputs test a possible change of strategy, not single-call performance.
A lexical gain may consist entirely of a fragment inside a longer edit.
"""
from pathlib import Path
from replaydev8 import load_cache,source,wordlist,normalize,rows,MASK,infer,ROOT,L,Counter,sha_file
from comdev8 import load as tagged,select
from decision8 import permitted,values,decide
from combine8 import vocal
from choice8 import clamp
import numpy as np,json,sys,os
def variants(panel):
 a=load_cache('v51','before','normal',panel,None)
 w=wordlist(panel);truth=source(panel)[1]
 outputs={};used={}
 def part(tag,items):
  assert [r['id'] for r in items]==[r['id'] for r in truth]
  responses=[infer(r,w,'manual',-.5,-.6) for r in items]
  outputs[tag]=[normalize(z[1]) for z in responses]
  used[tag]=[{k['word'] for k in z[2] if k['used']} for z in responses]
  base=[normalize(z[0]) for z in responses]
  if 'base' in outputs:assert outputs['base']==base
  else:outputs['base']=base
 part('normal',a)
 for mode in ['script','salt']:part(mode,load_cache('v51','anchor',mode,panel,None))
 for name in ['mentorQuiet','mentorReal']:
  for mode in ['normal','script','wrong','free']:
   path=ROOT/'training'/(panel+'.learnt.'+name+'.'+mode+'.jsonl')
   if not path.is_file():continue
   table=rows(path);assert [z['id'] for z in table]==[z['id'] for z in truth]
   outputs[name+'.'+mode]=[normalize(z['text']) for z in table]
 def matrix(text):return np.array([[k in v for k in w] for v in text],bool)
 masks={k:matrix(v) for k,v in outputs.items()}
 true=matrix([t['ref'] for t in truth]);base=masks['base'];reg=masks['normal']
 status={}
 other=np.array([z not in MASK for z in w]);two=np.array([len(z)==2 for z in w])&other
 for name,v in masks.items():
  gain=(~base)&v&true;loss=base&~v&true;add=(~base)&v&~true
  extra=gain&~reg;shared=gain&reg
  hidden=~v&reg&~base&true
  c=dict(hits=(v&true).sum(),missed=(~v&true).sum(),fp=(v&~true).sum(),added=add.sum(),good=gain.sum(),
          good2=(gain&two).sum(),loss=loss.sum(),loss2=(loss&two).sum(),good2types=(gain&two).any(0).sum(),
          net2=(gain&two).sum()-(loss&two).sum(),extra=extra.sum(),extra2=(extra&two).sum(),
          extra_types=extra.any(0).sum(),shared=shared.sum(),missing=hidden.sum(),missing2=(hidden&two).sum(),
          extra_fp=(add&~reg).sum(),common_fp=(add&reg).sum())
  if name in used:
   direct=matrix(used[name])
   c.update(intended=direct.sum(),intended_true=(direct&gain).sum(),nested=(gain&~direct).sum(),
            intended_fp=(direct&add).sum(),damaged=(direct&~true).any(1).sum())
  elif name.endswith('.normal'):
   d=~masks[name.replace('.normal','.free')]
   c.update(both_new=(d&gain).sum(),unexpected_both=(d&add).sum(),unique=(d&extra).sum())
  status[name]={k:int(t) for k,t in c.items()}
  print('[PART]',panel,name,*[int(status[name][k]) for k in ('good','added','loss','net2','extra','missing','extra_fp','common_fp')])
 return status
def pairing(panel,path,name,refpoint,gate='editB'):
 data,w,labels,multi=tagged(panel,__import__('forest8').openrule(gate),path,name)
 # Remove the development-only shift added by comdev8 for an older alert interface.
 for q in data:
  for a in q['parts']:
   for z in a['offers']:
    if 'll' in z:z['permitted']=permitted(z,a,w)
 def mark(z,rule):
  h=values(z,'manual')
  if rule=='manual' or 'heard' not in z:return h
  # The detector's reference point is shared across items, no per-term calibration.
  same=z['coincident'];bonus=clamp(z['heard']-refpoint+2.,-3.,3.) if same else -2.
  if rule=='confirm':return h+.25*bonus
  if rule=='extra':return h+.38*max(0.,bonus)
  if rule=='weak':return h+.22*min(0.,bonus)
  if rule=='strong':return h if bonus>=.0 else -50.
  if rule=='conflict':return h-1.5 if not same and z['heard']>=refpoint-1. else h
  if rule=='corroborate':return h+.33*max(0.,bonus) if z['rule']>-.25 else h
  if rule=='dissent':return h-.6 if bonus<-1 and z['rule']<-.5 else h
  if rule=='clear':return h if bonus>=0 or z['rule']>=0 or h>1 else -50.
  if rule=='veto':return h if bonus>=0 or z['rule']>=0 or z['here']>1.5 else -50.
  if rule=='formula':return .58*h+.42*clamp(z['rule'],-3,3)+.2*bonus
  raise ValueError(rule)
 out={}
 for style in ('manual','confirm','extra','weak','strong','conflict','corroborate','dissent','clear','veto','formula'):
  for q in data:
   for a in q['parts']:
    for z in a['offers']:
     if 'll' in z:z['decision']=mark(z,style)
  for cut in (-.5,0.):
   m=select(data,w,labels,style,cut)
   out[style+str(cut)]=dict(m)
 return dict(channel=name,point=refpoint,multi=multi,gate=gate,metrics=out)
def main(key,path,name,refpoint):
 os.umask(0o077);both={}
 for p in ['cold','proxy']:
  both[p]=dict(channels=variants(p),decision=pairing(p,path,name,float(refpoint)))
 scores={}
 for rule in both['cold']['decision']['metrics']:
  vec=[Counter(both[p]['decision']['metrics'][rule]) for p in ['cold','proxy']]
  union=Counter()
  for m in vec:union.update(m)
  out=union['good']-2*union['bad']-4*union['lost']+.4*union['types']-.25*union['delta']-.5*union['worse']
  scores[rule]=round(out,5)
  if rule.endswith('-0.5'):print('[CONSENSUS]',rule,scores[rule],*[[m[t] for t in ('good','types','gain','fp','lost','delta','worse')] for m in vec])
 assert key.isalnum()
 with (ROOT/'logs'/(key+'.json')).open('x') as f:
  json.dump(dict(groups=both,objective=scores,code=sha_file(__file__)),f,allow_nan=False,indent=1)
if __name__=='__main__':main(*sys.argv[1:])

