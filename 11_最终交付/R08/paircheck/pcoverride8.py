"""Stress test on old development rows only. Never modifies prediction data."""
from pctext8 import *
from decision8 import permitted
from repair8 import rewrite
def cached(label,g):
 assert label in ('cold','proxy')
 path=R/'training/daily'/f'{label}.v51.normal.before.jsonl'
 z=[json.loads(t) for t in path.open(encoding='utf8')]
 assert [x['id'] for x in z]==[r['id'] for r in g]
 for v in z:
  for p in v['parts']:
   for y in p['offers']:
    if 'll' in y and 'suffix_gain' not in y:
     y['suffix_gain']=y['right'];y['right']=y['left']+y['region']*max(1,len(y['word']))
 return z,digest(path)
def local(row,target,w):
 options=[]
 original=''.join(p['original'] for p in row['parts'])
 if target in clean(original):return original,None,'already'
 seen=False
 for p in row['parts']:
  for e in p['offers']:
   if e['word']!=target:continue
   seen=True
   if 'll' not in e or not permitted(e,p,w):continue
   v=rewrite(p['original'],p['raw'],e)
   if v is None:continue
   out=''.join(v if y is p else y['original'] for y in row['parts'])
   assert target in clean(out)
   options.append((out,e))
 if not options:return original,None,'blocked' if seen else 'offeredNone'
 s,k=max(options,key=lambda t:t[1]['ll'])
 return original,(s,k['ll'],k['txt']),'ok'
def score(g,w,src,rows,x,result,peak,limit,cond):
 stats=Counter();positive=Counter()
 for i,t in enumerate(g):
  selected=int(x[i]);target=w[selected]
  s,offer,reason=result[i];stats[reason]+=1
  picked=offer is not None and bool({'direct':True,'txt':offer[2]>0 if offer else False,
    'll':offer[1]>0 if offer else False,'q95':peak[i]>=limit}[cond])
  ref=t['ref'];base=clean(s);heard=clean(offer[0]) if picked else base
  a=Leven.distance(base,ref);b=Leven.distance(heard,ref)
  stats['n']+=1;stats['ref']+=len(ref);stats['base']+=a;stats['delta']+=b-a
  stats['edits']+=picked;stats['better']+=b<a;stats['worse']+=b>a
  stats['writtenRight']+=picked and target in ref;stats['writtenWrong']+=picked and target not in ref
  stats['writtenRightButBodyWorse']+=picked and target in ref and b>a
  stats['truthWinner']+=target in ref;stats['eligibleRight']+=offer is not None and target in ref
  if target in ref and target not in base:stats['missWinner']+=1
  for k in w:
   gold=k in ref;prev=k in base;now=k in heard
   stats['gold']+=gold;stats['before']+=gold and prev;stats['after']+=gold and now
   stats['gain']+=gold and now and not prev;stats['loss']+=gold and prev and not now
   stats['extra']+=not gold and not prev and now;stats['removed']+=not gold and prev and not now
   if k in src:
    stats['gainCustom']+=gold and now and not prev;stats['extraCustom']+=not gold and not prev and now
 assert stats['edits']==stats['writtenRight']+stats['writtenWrong']
 assert stats['after']==stats['before']+stats['gain']-stats['loss']
 return dict(stats)
def main():
 output={};checks={}
 for label in ('proxy','cold'):
  g,w,src,d,m=old(label)
  raws,checks[label]=cached(label,g)
  output[label]={}
  for folder,version in [('heard01','gridB'),('devThin','soundThin')]:
   p=R/'training'/folder/label/(version+'.npz')
   a=np.load(p,allow_pickle=False);s=a['score']
   assert a['rid'].tolist()==w and a['qid'].tolist()==[str(r['id']) for r in g]
   ix=s.argmax(1);peak=s.max(1);ties=(s==peak[:,None]).sum(1)>1;limit=np.quantile(peak,.95)
   results=[local(row,w[int(j)],w) if not t else (''.join(o['original'] for o in row['parts']),None,'tied') for row,j,t in zip(raws,ix,ties,strict=True)]
   table={}
   for cond in ['direct','txt','ll','q95']:
    z=score(g,w,src,raws,ix,results,peak,limit,cond)
    table[cond]=z
    print('[RISK]',label,version,cond,*[z.get(k,0) for k in ['before','gold','missWinner','edits','writtenRight','writtenWrong','gain','extra','better','worse','delta']])
   output[label][version]=dict(scores=digest(p),limit=float(limit),ties=int(ties.sum()),results=table)
 code={k:digest(R/'core'/k) for k in ['repair8.py','decision8.py','vote8.py','judgment8.py']}
 commit('override8.json',dict(inputs=checks,results=output,program=digest(Path(__file__)),rules=digest(D/'override8.md'),source=code))
if __name__=='__main__':main()

