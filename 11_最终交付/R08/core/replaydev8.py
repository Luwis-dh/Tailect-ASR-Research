"""Re-run the decision step on cached, guarded development hypotheses.
Does not call the acoustic models or mix contexts between recordings. No R08 test panels.
"""
from daily8 import DIR,dest
from intake8 import in8,assignment,ROOT,sha_file
from trial8 import source,wordlist,counts,normalize,rows,getprev,MASK
from decision8 import decide
from judgment8 import choose
from forest8 import attach,openrule
from rapidfuzz.distance import Levenshtein as L
from collections import Counter
import numpy as np,sys,json,argparse
def methods(gate):
 for v in (1.0,1.45,2.,2.5):yield 'prior',v
 for v in (-.5,0.,.75):yield 'manual',v
 if not gate:return
 for style in ['learned','tied','union','mixed']:
  for threshold in [-1.5,-.75,0.,.5,1.,1.5,2.,3.]:yield style,threshold
def infer(r,w,style,thr,show):
 base=[];parts=[];hits=[];last=False
 for a in r['parts']:
  x=a['original']
  if style=='prior':s,events=choose(a,w,a['seconds'],a['a'],threshold=thr)
  elif style=='off':s,events=x,[]
  else:s,events=decide(a,w,a['seconds'],a['a'],style,thr,show=show)
  base.append(x);parts.append(('[不确定]' if last else '')+s+('[不确定]' if a['hard'] else ''))
  last=a['hard'];hits.extend(events)
 return ''.join(base),'\n'.join(parts),hits
def check(records,ref,w,style,thr,show=-1.2,diagnose=False):
 c=Counter();u=[]
 for r,q in zip(records,ref,strict=True):
  assert str(q['id'])==str(r['id'])
  original,current,hits=infer(r,w,style,thr,show)
  x=normalize(original);y=normalize(current);t=q['ref']
  a=L.distance(t,x);b=L.distance(t,y)
  c['e0']+=a;c['e']+=b;c['ref']+=len(t);c['exact']+=y==t
  c['modified']+=x!=y;c['better']+=a>b;c['worse']+=a<b
  c['jump']+=b-a
  seen=set(z['word'] for z in hits if z['state'] in ('待听','保持原稿'))
  c['suggestions']+=len(seen);c['useful']+=sum(o in t and o not in y for o in seen)
  c['written']+=sum(z['used'] for z in hits)
  c['inserted']+=sum(z['used'] and not z.get('alternative') for z in hits)
  for k in w:
   yes=k in t;old=k in x;new=k in y
   c['true']+=yes;c['dense']+=old and yes;c['miss']+=yes and not old
   c['hit']+=yes and new;c['fp']+=not yes and new
   c['gain']+=new and yes and not old;c['loss']+=old and yes and not new
   c['newgain']+=new and yes and not old and k not in MASK
   c['ng2']+=new and yes and not old and k not in MASK and len(k)==2
   c['newloss']+=old and yes and not new and k not in MASK
   c['fpAdded']+=new and not old and not yes
   c['fpRemoved']+=old and not new and not yes
   c['newErr']+=new and not old and not yes and k not in MASK
  if diagnose and x!=y:
   u.append(dict(delta=b-a,stage=[(z['alternative'],z['word'],int(z['word'] in t)) for z in hits if z['used']]))
 c['cer']=round(c['e']/max(1,c['ref']),6)
 c['delta']=round(c['jump']/max(1,c['ref']),6)
 return dict(c),u
def load_cache(base,tag,mode,label,gate):
 assert label in ('proxy','cold','meaning')
 p=dest(label,base,mode,tag);r=rows(p)
 assert [str(z['id']) for z in r]==[str(z['id']) for z in in8(label)]
 for v in r:
  for a in v['parts']:
   for z in a['offers']:
    # Old dev recordings retained the original interval independently in region.
    if 'll' in z and 'suffix_gain' not in z:
     z['suffix_gain']=z['right']
     z['right']=z['left']+z['region']*max(1,len(z['word']))
    assert z['right']>=z['left'] and z['right']<=a['frames']+1.1
   if gate and not gate['spec'].get('reader'):attach(gate,a)
 if gate and gate['spec'].get('reader'):
  from augment8 import recorded
  recorded(label,r,gate)
 return r
def main(z):
 f=openrule(z.gate) if z.gate else None
 report={'gate':z.gate,'modes':{}}
 which=['modified','gain','loss','newgain','ng2','fpAdded','newErr','jump','better','worse','inserted','useful','suggestions']
 print('[KEY]',*which)
 for label in z.labels:
  data=load_cache(z.base,z.tag,z.mode,label,f)
  report['modes'][label]={}
  if label=='meaning':
   stored=json.load(open(ROOT/'models/factory8.json'))+assignment(label)['entries'];w=sorted({e['word'] for e in stored})
   ref=None
  else:ref=source(label)[1];w=wordlist(label)
  if ref is not None:
   c,_=check(data,ref,w,'off',0.)
   print('[BASE]',label,c['cer'],c['hit'],c['true'],c['fp'])
   report['modes'][label]['off']=c
  for style,thr in methods(f):
   name=style+str(thr)
   if ref is not None:
    out,changes=check(data,ref,w,style,thr,diagnose=style=='mixed' and thr==0. or style=='manual' and thr==0.)
    print('[RESULT]',label,name,*[out.get(k,0) for k in which])
    if changes:print('[CHANGES]',label,name,len(changes),changes[:15])
    report['modes'][label][name]=out
   if name in z.keep:
    path=DIR/f'{z.name}.{label}.{name}.jsonl'
    with open(path,'x') as stream:
     for r in data:
      _,s,h=infer(r,w,style,thr,-1.2)
      print(json.dumps(dict(id=r['id'],text=s,hits=h,complete=all(y['status'] in ('ok','silent') for y in r['parts'])),ensure_ascii=False,allow_nan=False),file=stream)
 with open(ROOT/'logs'/(z.name+'.json'),'x') as stream:json.dump(report,stream,indent=1)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('name');p.add_argument('labels',nargs='+')
 p.add_argument('--base',default='v51');p.add_argument('--mode',default='normal');p.add_argument('--tag',default='before')
 p.add_argument('--gate');p.add_argument('--keep',nargs='*',default=[])
 main(p.parse_args())

