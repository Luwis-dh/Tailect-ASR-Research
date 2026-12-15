"""Frozen development re-listening flags. No calls, no write to any model, prompt or text."""
from pcscore8 import *
from pcbias8 import presave,old
from pctext8 import clean
def count(items,choice):
 n=Counter()
 for row in items:
  true,flags=row
  flag,correct,tied=flags[choice]
  n['events']+=1;n['initial_hit']+=true;n['initial_error']+=not true
  n['flagged']+=flag;n['tie']+=tied
  n['flagged_hit']+=true and flag;n['flagged_error']+=not true and flag
  n['kept_hit']+=true and not flag;n['kept_error']+=not true and not flag
  n['wrong_alternative_hit']+=not true and correct
  n['would_spoil']+=true and flag and not tied and not correct
  n['already_both']+=true and correct
 assert n['flagged']+n['kept_hit']+n['kept_error']==n['events']
 return dict(n)
def offered(i,j,k,peaks,words,thin,hypothesis):
 same=abs(peaks[i,k]-peaks[i,j])<=2
 named=words[j] not in hypothesis[i] and words[k] in hypothesis[i]
 return [True,same,named,same and named,thin[i,k]>thin[i,j]]
def summarize(s,peaks,threshold,neighbors,g,w,src,thin,hypotheses):
 rows=defaultdict(list)
 for i,j in zip(*np.where(s>threshold)):
  flags={}
  base=neighbors[j];conditions=[offered(i,j,k,peaks,w,thin,hypotheses) for k in base]
  for m,key in enumerate(('exists','time','text','both','thin')):
   candidates=[int(k) for k,flag in zip(base,conditions) if flag[m]]
   tied=False;took=False
   if candidates:
    values=s[i,candidates]
    tied=int(np.sum(values==values.max()))!=1
    if not tied:took=w[candidates[int(values.argmax())]] in g[i]['ref']
   flags[key]=(bool(candidates),took,tied)
  actual=w[j] in g[i]['ref']
  active=sum(u in g[i]['ref'] for u in w)
  for key in ['all','one' if active==1 else 'many' if active>1 else 'empty',
              'added' if w[j] in src else 'stock']:
   rows[key].append((actual,flags))
 return {k:{rule:count(v,rule) for rule in ('exists','time','text','both','thin')} for k,v in rows.items()}

@torch.inference_mode()
def main():
 from gridapi8 import GridScorer
 ready()
 assert digest(D/'private_bg_old.npz')=='878516a60bc502fdcfd6fbffb4410b8cf3528b2ec31119d82d2d5c8fa69476ce'
 keys,names=presave(None,None,'old')
 bg=np.load(D/'private_bg_old.npz',allow_pickle=False)
 assert not bg['y'].any()
 start=0;results={}
 for label,part in [('proxy','practice'),('cold','cold')]:
  g,w,src,d,m=old(label);h=tensor(part,g)
  size=len(w)
  assert w==names[start:start+size] and len(g)==len(h)
  neighbors={j:[k for k,t in enumerate(w) if len(t)==len(u) and sum(a!=b for a,b in zip(t,u))==1] for j,u in enumerate(w)}
  assert all(j in neighbors[k] for j in neighbors for k in neighbors[j])
  orig=R/'training/daily'/f'{label}.v51.normal.before.jsonl'
  hypotheses=[json.loads(t) for t in orig.open(encoding='utf8')]
  assert [p['id'] for p in hypotheses]==[z['id'] for z in g]
  txt=[clean(''.join(p['original'] for p in u['parts'])) for u in hypotheses]
  def sound(folder,kind):
   p=R/'training'/folder/label/(kind+'.npz')
   a=np.load(p,allow_pickle=False)
   assert a['qid'].tolist()==[str(z['id']) for z in g] and a['rid'].tolist()==w
   return a['score'],digest(p)
  legacy,lh=sound('heard01','gridB')
  thin,th=sound('devThin','soundThin')
  model=GridScorer(checked('rival/grid8/gridB.pt'),device='cpu',hear_sha=HSHA)
  model.register(keys[start:start+size])
  s=[];peak=[]
  for u in h:
   v=model(u.float()).numpy()
   s.append(v.max(0));peak.append(v.argmax(0))
  s=np.stack(s);peak=np.stack(peak)
  assert np.isfinite(s).all() and s.shape==(len(g),size)
  mx=bg['score'][:,start:start+size].max(1)
  start+=size
  out=dict(n=len(g),size=size,ordered_edges=sum(map(len,neighbors.values())),with_neighbors=sum(bool(v) for v in neighbors.values()),
   legacy=lh,thin=th,text=digest(orig))
  for key,threshold in [('full1',np.sort(mx)[-2]),('full10',np.sort(mx)[-13])]:
   table=summarize(s,peak,threshold,neighbors,g,w,src,thin,txt)
   out[key]=dict(threshold=float(threshold),background=int((mx>threshold).sum()),
     changed=int(((s>threshold)!=(legacy>threshold)).sum()),tables=table)
   print('[RULE]',label,key,{k:[u[v] for v in ['initial_hit','initial_error','flagged_hit','flagged_error','wrong_alternative_hit','would_spoil']] for k,u in table.get('all',{}).items()})
  results[label]=out
 assert start==len(keys)==186
 commit('review8.json',dict(design=digest(D/'review8.md'),program=digest(Path(__file__)),training=digest(D/'bg_old.json'),results=results))
if __name__=='__main__':main()
