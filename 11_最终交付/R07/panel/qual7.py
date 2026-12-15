"""Post-hoc, output-aware text audit. Emit short local windows only; do not overwrite the locked scorer."""
from review7 import *
from difflib import SequenceMatcher
def near(s,d,j):
 if s==d:return j
 for op,a,b,x,y in SequenceMatcher(None,s,d,autojunk=False).get_opcodes():
  if a<=j<max(b,a+1):return min(y,x+j-a)
 return len(d)-1
def selected(part):
 g,plan,hy,state,layout,source=readset(part)
 files=json.load(open(D/('review7.'+part+'.json')))['files']
 assert all(files[k]==sha(p) for k,p in layout.items())
 if (D/('post7.'+part+'.key.jsonl')).exists():fixed={z['id']:z['number'] for z in rows(D/('post7.'+part+'.key.jsonl'))}
 else:fixed={}
 a,b=state['V51'],state['R07']
 labels=[];order=0
 for i,z in enumerate(g):
  assert z['source'] in ('magic','scene','douyin','luyin','ttrjs')
  ref=z['ref'];old=hy['V51'][i];new=hy['R07'][i]
  if old==new:continue
  for event,terms in [('gain',b[i]['extended']-a[i]['extended']),('loss',a[i]['extended']-b[i]['extended']),('added',b[i]['extra']-a[i]['extra']),('removed',a[i]['extra']-b[i]['extra'])]:
   for w in sorted(terms):
    order+=1
    n=('C' if part=='fresh' else 'Q')+('%02d'%order)
    labels.append(dict(id=z['id'],number=n,cohort=z['cohort'],event=event,word=w,demo=fixed.get(z['id']),known=z['known']))
    if re.search('电话|号码|微信|身份证|地址|账号|小区|街道|联系|[零〇一二三四五六七八九幺0-9]{5}',ref+old+new):
     print(n,z['cohort'],event,w,'<skipped>');continue
    source0=ref if w in ref else new if w in new else old
    j=source0.index(w)
    def crop(s):
     i0=near(source0,s,j)
     return s[max(0,i0-7):i0+len(w)+7]
    print(n,z['cohort'],event,w,fixed.get(z['id'],'-'),crop(ref),'|',crop(old),'|',crop(new))
 lines7('qual7.'+part+'.private.jsonl',labels)
 print('N',len(labels),Counter(z['event'] for z in labels))
if __name__=='__main__':selected(sys.argv[1])
