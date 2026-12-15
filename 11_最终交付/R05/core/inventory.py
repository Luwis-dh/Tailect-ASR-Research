from combine import *
import csv,re,senses,scorefreq
from rapidfuzz.distance import Levenshtein
ears=score.load(D/'panel/ear_labels.jsonl')
res={}
def keyonly(t,chars):return ''.join(x for x in t if x in chars)
def ap(x):return round(x,5) if x!=None else ''
with open(D/'words.csv','w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f)
 header=['分组','语保题面','单音ID','另取原句ID','原句起秒','原句止秒','题面例数','排歧后例数','旧稿命中','F1命中','B命中','声音AP','字符AP','联合AP','原句AP','剪下AP','声音前三命中','最高相似行ID','最高相似行含题面','声音提示命中','声音字面错报','联合提示命中','联合字面错报','频率组例数','频率组声音AP','频率组联合AP','原声听记非本字','句中近音听记','听记备注']
 w.writerow(header)
 for part in ['dev','lock']:
  rows,words,y,amb,c=senses.terms(part)
  q=score.load(D/'panel'/(part+'.queries.jsonl'))
  alt=score.load(D/'panel'/(part+'.alternate.jsonl'))
  spans=np.load(D/(part+'.donor.spans.npy'))
  refs=[r['ref'] for r in rows]
  h={}
  for k in ['V51','F1','R04B']:
   texts={r['id']:score.norm(r['text']) for r in score.load(D/(part+'.'+k+'.jsonl'))}
   h[k]=[texts[r['id']] for r in rows]
  sets={}
  for key,rx in [('all','.'),('negative',None),('number','[一二三四五六七八九十百千万亿两零0-9]'),('negation','[不没无未莫非勿别]'),('long',None)]:
   idx=[i for i,r in enumerate(rows) if (bool(re.search(rx,r['ref'])) if rx else (r['sec']>=10 if key=='long' else not y[i].any()))]
   a={'n':len(idx),'chars':sum(len(refs[i]) for i in idx)}
   for k,t in h.items():
    err=[Levenshtein.distance(refs[i],t[i]) for i in idx]
    old=[Levenshtein.distance(refs[i],h['V51'][i]) for i in idx]
    a[k]=dict(errors=sum(err),exact=err.count(0),blank=sum(not t[i] for i in idx),changes=sum(t[i]!=h['V51'][i] for i in idx),improve=sum(x<b for x,b in zip(err,old)),worse=sum(x>b for x,b in zip(err,old)),protected_change=sum(keyonly(t[i],'不没未别莫勿否非无零一二三四五六七八九十百千万两0123456789')!=keyonly(h['V51'][i],'不没未别莫勿否非无零一二三四五六七八九十百千万两0123456789') for i in idx))
   sets[key]=a
  res[part]=sets
  names=['speech','text','both','alignedmetric','cutmetric']
  s={k:np.load(D/(part+'.'+k+'.npy')).astype(float) for k in names}
  top=np.argsort(-s['speech'],axis=0)[:3]
  ranks={k:score.ranks(y,v)['per_word_AP'] for k,v in s.items()}
  freq='freqdev' if part=='dev' else 'freq';yf,_=truth(freq)
  sparse=[scorefreq.ranks(yf,np.load(D/(freq+'.'+k+'.npy')))['per_word_AP'] for k in ['speech','both']]
  for j,t in enumerate(words):
   hit=[sum(t in a for a,z in zip(h[k],y[:,j]) if z) for k in h]
   alarm=[]
   for k,th in [('speech',.1362571716308594),('both',1.4945154190063479)]:
    mask=s[k][:,j]>=th
    alarm.extend([sum(y[mask,j]),sum(~y[mask,j])])
   p=[z for z in ears if z['word']==t]
   w.writerow([part,t,q[j]['id'],alt[j]['id'],*np.round(spans[j]/13,4),y[:,j].sum(),c[:,j].sum(),*hit,*[ap(ranks[k][j]) for k in names],y[top[:,j],j].sum(),rows[top[0,j]]['id'],bool(y[top[0,j],j]),*alarm,yf[:,j].sum(),*[ap(a[j]) for a in sparse],p[0]['qform'] if p else '',' / '.join(z['form'] or '?' for z in p),' / '.join(z['note'] or '' for z in p)])
  print(part,y[top[0],np.arange(len(q))].sum(),np.take_along_axis(y,top,axis=0).sum(),sum(np.take_along_axis(y,top,axis=0).any(0)))
(D/'safety.json').write_text(json.dumps(res,indent=2))
