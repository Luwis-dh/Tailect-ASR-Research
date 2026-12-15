"""Non-text evidence for auditing material omissions and batch stalls."""
import json,hashlib,sys,collections,statistics,glob,math
from pathlib import Path as P
import R02_metrics as mt

def read(p):return json.loads(P(p).read_text())
def values(path):return list(map(json.loads,path.open()))
def report(root):
 expected=set(read(root/'ids.json')); res={'count':len(expected),'input_sha256':hashlib.sha256((root/'ids.json').read_bytes()).hexdigest(),'models':{}}
 rows={};scores={}
 for f in sorted(root.glob('*.jsonl')):
  tag=f.stem;r=values(f)
  assert len(r)==len(expected) and {x['id'] for x in r}==expected
  rows[tag]={x['id']:x for x in r}
  scores[tag]={k:mt.score(x) for k,x in rows[tag].items()}
  wall={}
  events=[];wave=[];alerts=collections.Counter()
  for x in r:
   alias=mt.alias(x['id']);timing=x['group_wall']
   wall[x['group_first']]=timing
   raw=x.get('raw','')
   warning='[' in x['hyp']
   n=mt.norm(x['ref']);h=mt.norm(x['hyp'])
   a='flagged' if warning else 'unflagged'
   alerts[a+'_n']+=1;alerts[a+'_len']+=len(n);alerts[a+'_errors']+=scores[tag][x['id']]['errors']
   row=dict(alias=alias,source=x['group'],sec=x['sec'],tokens=x['tokens'],status=x['status'],duration=round(timing,4),batch_size=x['group_size'],ref_len=len(n),out_len=len(h))
   if x['mode']=='single':wave.append(row)
   if x['status']!='ok' or not h or x['tokens']>=192 or (x['mode']=='single' and timing>=5):
    if raw:
     m=mt.ECHO.search(raw)
     if m:row['echo_span']=len(m[0])
    events.append(row)
  res['models'][tag]={'n':len(r),'counts':dict(collections.Counter(x['status'] for x in r)),
    'mode':r[0]['mode'],'elapsed_group_sum':round(sum(wall.values()),4),'groups':len(wall),
    'total_audio':round(sum(x['sec'] for x in r),4),'max_group':max(wall.values()),'slowest_single':sorted(wave,key=lambda x:-x['duration'])[:10],
    'events':events,'markers':dict(alerts)}
 ref='v51';new='release'
 matches=collections.defaultdict(collections.Counter)
 for k in expected:
  n=scores[new][k];o=scores[ref][k]
  for g in ('all',rows[new][k]['group']):
   c=matches[g];c['n']+=1
   for v in ['errors','delete','drop6','neg_miss','correction_miss','fact_miss','number_miss','insert','clause_miss','sentence_miss','approx_miss','echo']:
    c[v+('_improve' if n[v]<o[v] else '_regress' if n[v]>o[v] else '_tie')]+=1
   c['text_changed']+=mt.norm(rows[new][k]['hyp'])!=mt.norm(rows[ref][k]['hyp'])
   c['source_seen']+=rows[new][k]['in_source_train']
   c['candidate_seen']+=rows[new][k]['seen']
 res['paired']=matches
 med={}
 for k in rows:
  med[k]={}
  for g in sorted(matches):
   keys=[i for i,r in rows[k].items() if r['group']==g or g=='all']
   c=sum((collections.Counter(scores[k][i]) for i in keys),collections.Counter())
   med[k][g]=[c[q] for q in ('n','chars','errors','delete','insert','drop6','long6','neg_miss','neg_n','number_miss','number_n','fact_miss','fact_n','correction_miss','correction_n','sentence_miss','sentence_n')]
 res['source_counts']=med
 (root/'evidence.json').write_text(json.dumps(res,ensure_ascii=False,indent=1))
 print('[EVIDENCE]',root,len(expected))
if __name__=='__main__':report(P(sys.argv[1]))