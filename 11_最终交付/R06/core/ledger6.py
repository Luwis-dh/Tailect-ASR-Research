"""Produce non-speech, per-word local records. No sentence transcripts leave the research host."""
from pathlib import Path
import sys,json,csv,re,collections
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D/'panel'))
from score import rows,norm,WORDS,HARD,SYN,P,present,valid
def get(k):return rows(D/(k+'.jsonl'))
def write(name,items):
 with open(D/name,'w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=items[0].keys());w.writeheader();w.writerows(items)
def export():
 solo=set(json.load(open(D/'solo.json')));learn={z['id']:z for z in get('learn') if z['id'] not in (82597,93063,98279)}
 wmap={z['ref']:z for z in learn.values() if z['kind']=='word'}
 assert len(wmap)==1005
 methods=['V51','mid50','R06']
 data={};items=[];totals={}
 for part in ['entries','short','memory']:
  g=get('panel/'+part+'.gold')
  models={k:get(part+'.'+k) for k in methods}
  assert all([z['id'] for z in g]==[z['id'] for z in a] for a in models.values())
  out=[]
  for j,z in enumerate(g):
   w=z['ref']
   row=dict(录音=z['id'],题面=w,实验用途={'entries':'登记原声','short':'历史开发短词','memory':'固定原声子样本'}[part],本轮单例=int(w in solo),训练词库原声=int(w in wmap))
   for k,a in models.items():
    row[k]=a[j]['text'];row[k+'对题']=int(norm(a[j]['text'])==w)
   out.append(row)
  if part!='memory':items.extend(out)
  totals[part]=dict(n=len(out),**{k:sum(z[k+'对题'] for z in out) for k in methods})
  for sub,subset in [('solo',[z for z in out if z['本轮单例']]),('multi',[z for z in out if len(z['题面'])>=2])]:
   totals[part][sub]=dict(n=len(subset),**{k:sum(z[k+'对题'] for z in subset) for k in methods})
  totals[part]['gain']=sum(not z['V51对题'] and z['R06对题'] for z in out)
  totals[part]['loss']=sum(z['V51对题'] and not z['R06对题'] for z in out)
  for z in out:
   if part=='entries':data[z['题面']]=z
 write('entries.csv',items)
 info=json.load(open(P/'accepted.json'))
 perf={part:json.load(open(D/(part+'score.json')))['models'] for part in ('lock','transfer','general')}
 outcomes=[]
 for w in sorted(WORDS|HARD):
  z=wmap.get(w,{});s=info.get(w,{})
  row=dict(普通话题面=w,语保登记编号=z.get('id'),本轮单例=int(w in solo),重点词=int(w in HARD),追踪121=int(w in WORDS),同义验收候选=SYN.get(w,''),文字子串接触=sum(w in u['ref'] for u in learn.values()),其他同义接触线索=s.get('covered'),原声V51=data.get(w,{}).get('V51'),原声R06=data.get(w,{}).get('R06'))
  for part,models in perf.items():
   label='hard' if w in HARD else 'r05'
   for key in ['V51','F1','mid50','R06','solo96','sham96']:
    stats=models.get(key,{}).get('keyword',{}).get(label,{})
    pair=stats.get('perword',{}).get(w)
    row[part+'_'+key]='/'.join(map(str,pair)) if pair else ''
   stat=models['R06']['keyword'][label]
   for k in ['gain','loss']:row[part+'_'+k]=' '.join(i for i,t in stat[k] if t==w)
  outcomes.append(row)
 write('coverage.csv',outcomes)
 totals['coverage']=len(outcomes)
 for part in ['lock','transfer','general']:
  base=perf[part];sub={}
  for k in ('V51','protected','R06','mid50','F1'):
   raw=get(part+'.'+k);a=get(part+'.V51')
   sub[k]=dict(n=len(raw),status=collections.Counter(z['status'] for z in raw),flagged=sum('[' in z['text'] for z in raw),delta=sum(norm(z['text'])!=norm(y['text']) for z,y in zip(raw,a)))
  totals[part]=sub
 print(totals['entries']);print(totals['short']);print('coverage',len(outcomes))
 with open(D/'ledger.json','w') as f:json.dump(totals,f,indent=2)
if __name__=='__main__':export()
