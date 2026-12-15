"""Compare whole-ASR changes on opened development panels, including lost old words."""
from trial8 import *
from vote8 import *
from probe8 import dest
from collections import Counter
def evaluate(q,gold,w,variant,threshold,debug=False):
 c=Counter();details=[]
 for r,v in zip(q,gold):
  assert r['id']==v['id']
  opt=compare(r,variant,threshold)
  if not opt:continue
  value,z=opt[0];u=preserving(r['original'],r['raw'],z)
  if r['status']!='ok' or not u:continue
  h=normalize(u);a=normalize(r['raw']);y=v['ref']
  edit=L.distance(y,h)-L.distance(y,a)
  yes=[t for t in w if t not in a and t in h and t in y]
  new=[t for t in w if t not in a and t in h and t not in y]
  loss=[t for t in w if t in a and t in y and t not in h]
  k=z['word'];c['updates']+=1
  c['gain']+=len(yes);c['loss']+=len(loss);c['fp']+=len(new)
  c['delta']+=edit;c['help']+=edit<0;c['hurt']+=edit>0
  c['new']+=sum(t not in MASK for t in yes);c['old']+=sum(t in MASK for t in yes)
  if debug:
   details.append((round(value,2),int(k in y),edit,z['old'],k,tuple(round(z[a],2) for a in ['ll','g1','a1','b1','ct','prox','txt','tRight'])))
 if debug:
  for t in sorted(details,reverse=True)[:36]:print('[CHANGE]',*t)
 return [c[k] for k in ['updates','gain','loss','fp','delta','help','hurt','new']]
def main():
 args=sys.argv[1:]
 modes=['base','right','all','noctx','prefix','soft','sound','script']
 th=[-2,0,1,2] if 'full' in args else [0.,1.]
 result={}
 for label in args[2:]:
  if label in ('show','full'):continue
  q=rows(dest(args[0],label,args[1]));d,a=source(label);w=wordlist(label)
  result[label]={}
  for variant in modes:
   for threshold in th:
    vals=evaluate(q,a,w,variant,threshold,variant=='all' and threshold==0. and 'show' in args)
    result[label][variant+str(threshold)]=vals
    print('[RESULT]',label,variant,threshold,' '.join(map(str,vals)))
 if 'full' in args:
  p=R/'logs'/('edits.'+'.'.join(args[:2])+'-'+args[2]+'.json')
  if not p.exists():p.write_text(json.dumps(result,indent=1))
if __name__=='__main__':main()
