"""Old ASR opportunities only. Never export text, paths or examples."""
from pccpu8 import *
def clean(s):
 return ''.join(c.lower() for c in unicodedata.normalize('NFKC',s.replace('[不确定]','').replace('[听不清]','')) if c.isalnum())
def texts(label,g):
 assert label in ('v51','step3300','guard')
 home=R/'training'
 if label=='guard':f=home/'daily/proxy.v51.normal.before.jsonl'
 else:f=home/('proxy.'+label+'.free.none.jsonl')
 d=[json.loads(t) for t in f.open(encoding='utf8')]
 assert [r['id'] for r in d]==[r['id'] for r in g]
 out=[clean(''.join(p['original'] for p in row['parts']) if label=='guard' else row['text']) for row in d]
 return out,d,digest(f)
def run():
 plan=inputplan();g,w,src,d,m=old('proxy')
 z=np.load(D/'private_oldscores.npz',allow_pickle=False)['s'][:,:174]
 q=np.array([[v in t['ref'] for v in w] for t in g])
 subsets=defaultdict(list)
 resources={label:texts(label,g) for label in ('guard','v51','step3300')}
 for j,r in enumerate(plan):
  a=r['a'];b=112+2*j;c=b+1
  for i in r['valid']:
   hit=z[i,:112].argmax()==a
   aboveB=z[i,a]>z[i,b];aboveC=z[i,a]>z[i,c]
   row={'first':hit,'beforeB':aboveB,'beforeC':aboveC}
   for k,(txt,dig,sha8) in resources.items():
    t=txt[i];seen=w[a] in t
    info=dict(seen=seen,miss=not seen,near=not seen and r['b'] in t,far=not seen and r['c'] in t,
      wrong_bank=not seen and any(v in t and not q[i,k] for k,v in enumerate(w)),
      rescued=not seen and hit,both=seen and hit,oracle=seen or hit)
    if k=='guard':
     edits=[p for o in dig[i]['parts'] for p in o['offers'] if p['word']==w[a]]
     scored=[p for p in edits if 'll' in p]
     info.update(offered=not seen and len(edits)>0,scored=not seen and len(scored)>0,
       textpref=not seen and any(p['txt']>0 for p in scored),
       llpref=not seen and any(p['ll']>0 for p in scored),
       joint=not seen and any(p['ll']>0 and p['txt']>0 for p in scored))
    row.update({k+'_'+x:bool(y) for x,y in info.items()})
   row['guard_disagrees']=row['guard_seen']!=row['v51_seen']
   row['bothBase']=row['step3300_seen'] and row['guard_seen']
   tests={'all':True,'top':hit,'lost':not hit,'lostB':not aboveB,'Bonly':not aboveB and aboveC,'unseen':i in r['unseen'],'bank':i in r['bank']}
   for k,value in tests.items():
    if value:subsets[k].append((j,row))
 result={}
 for k,records in subsets.items():
  sums={name:sum(int(r[name]) for j,r in records) for name in records[0][1]}
  sums['n']=len(records);sums['terms']=len({j for j,r in records})
  for label in resources:assert sums['n']==sums[label+'_seen']+sums[label+'_miss']
  result[k]=sums
  print('[TEXT]',k,[sums[m] for m in ('n','first','guard_seen','guard_near','guard_far','guard_rescued','guard_offered','guard_llpref','v51_seen','step3300_seen')])
 assert result['all']['n']==51 and result['lost']['n']==34 and result['Bonly']['n']==6
 commit('text8.json',dict(tables=result,software=digest(Path(__file__)),plan=digest(D/'beforetext8.md'),original=digest(D/'oldgrowth8.json'),
   sources={label:r[2] for label,r in resources.items()}))
if __name__=='__main__':run()

