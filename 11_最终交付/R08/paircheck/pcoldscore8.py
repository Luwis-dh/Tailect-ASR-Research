"""Opened-panel full-lexicon scores fetched only after pair lock. All summaries are word or word-pair balanced."""
from pcbase8 import *
from pcold8 import old
from pcstats8 import boot
PACKS=[('heard01','r07'),('heard01','gridB'),('devThin','soundThin'),('devThin','soundBlind')]
def output(vals):
 if not len(vals):return {}
 keys=sorted(vals[0].keys())
 x=np.array([[v[k] for k in keys] for v in vals])
 assert np.isfinite(x).all()
 out=dict(n=len(vals),means=dict(zip(keys,np.round(x.mean(0),7).tolist())))
 if len(vals)>=40:
  v=boot(x,np.arange(len(vals)))
  out['naive_anchor_CI']=dict(zip(keys,np.round(v,7).tolist()))
 return out
def diagnostics(groups,q):
 return len({groups[t] for t in q})
def summarize(s,plan,lex,g):
 d=np.asarray(s,float)
 best=d.max(1);alone=(d==best[:,None]).sum(1)==1
 def score(q,j,k):
  vr=d[q,j]-d[q,k]
  return dict(win=float(np.mean((vr>0)+.5*(vr==0))),margin=float(vr.mean()),
    first=float(((d[q,j]==best[q])&alone[q]).mean()),
    foilfirst=float(((d[q,k]==best[q])&alone[q]).mean()),
    tied=float((vr==0).mean()))
 out={}
 for key in ('triples','matched','minimal'):
  tri=key!='minimal';single=[];pairs=[];both=[];limits=set();tg=[]
  for v in plan[key]:
   a,b,qa,qb=v['a'],v['b'],v['qa'],v['qb']
   if not qa or not (tri or qb):continue
   assert all(lex[a] in g[q]['ref'] and lex[b] not in g[q]['ref'] for q in qa)
   u=score(qa,a,b)
   limits.update(qa);tg.append(a)
   if tri:
    c=v['c'];qc=v['qc']
    assert all(lex[c] not in g[q]['ref'] for q in qa)
    r=score(qa,a,c)
    single.append(dict(**u,far_win=r['win'],far_first=r['foilfirst'],near_first=u['foilfirst'],gap=r['win']-u['win'],
      outrankB=float((d[qa,b]>d[qa,c]).mean()),marginGap=r['margin']-u['margin']))
   if not qb:continue
   assert all(lex[b] in g[q]['ref'] and lex[a] not in g[q]['ref'] for q in qb)
   v2=score(qb,b,a)
   limits.update(qb)
   # A strict paired success is the chance that independently drawing one query per side gives two wins.
   p0=(d[qa,a]>d[qa,b]).mean();p1=(d[qb,b]>d[qb,a]).mean()
   z0=(d[qa,a]<d[qa,b]).mean();z1=(d[qb,b]<d[qb,a]).mean()
   meta=dict(balanced=.5*(u['win']+v2['win']),first=.5*(u['first']+v2['first']),
    foilfirst=.5*(u['foilfirst']+v2['foilfirst']),both=float(p0*p1),rev=float(z0*z1),
    whole=float(p0==1 and p1==1))
   pairs.append(meta)
   if not tri and v['checked']:both.append(meta)
  bundle=dict(rows=len(limits),anchor_n=len(set(tg)),sources=diagnostics([t['group'] for t in g],limits),paired=output(pairs))
  if tri:bundle['anchor']=output(single)
  else:bundle['durationForm']=output(both)
  out[key]=bundle
 return out
def run():
 assert digest(D/'private_old.json')=='1c4885a335d30886c4d2bf9d5f5d4fecd9589f52d42f81e20350fbf75d722bac'
 assert digest(D/'oldplan8.json')=='429ed346bba2bf539799aaa666c10168d30613ebe12506acb01013801793b9f7'
 plan=json.loads((D/'private_old.json').read_text())
 table={};files={}
 for label in ['proxy','cold']:
  g,w,src,d,m=old(label)
  table[label]={}
  for folder,name in PACKS:
   p=R/'training'/folder/label/(name+'.npz')
   a=np.load(p,allow_pickle=False)
   assert a['qid'].tolist()==[str(r['id']) for r in g] and a['rid'].tolist()==w
   files[str(p.relative_to(R))]=digest(p)
   result=summarize(a['score'],plan[label],w,g)
   table[label][name]=result
   for key,m in result.items():
    z=m.get('anchor',{}).get('means',{})
    b=m['paired'].get('means',{})
    print('[TRIAL]',label,name,key,'paired',m['paired'].get('n'),b.get('both'),b.get('first'),'A',z.get('win'),z.get('far_win'),z.get('first'))
 commit('oldmetrics8.json',dict(tables=table,inputs=files,lock=digest(D/'statslock.sha256')))
if __name__=='__main__':run()

