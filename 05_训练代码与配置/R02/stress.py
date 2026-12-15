"""Development-only diagnostics, no test material and no transcript in logs."""
from accept import *
import os
OUT=P('runs/R02_pressure_final')
def summarize(row):
 return {k:row[k] for k in ('id','model','sec','wall','tokens','status','length','marker','cycle','cycle_chars','parts','trial') if k in row}
def cases(step,extra):
 short=roster('validation','all',step,extra)
 byid={int(v['id'].split('-')[1]):v for v in short}
 long=roster('long_validation','all',step,extra)
 assert len(long)==1
 for x in long+[byid[i] for i in [3968,637,3435,2965,4673,4095]]:
  assert '110' not in x['group'] or x['id']=='validation-3968'
  yield x
 yield dict(id='external',a='R02_slow.wav',ref='',sec=5.,group='history')
 for n,x in [('digital_zero',np.zeros(6*16000,dtype='float32')),('white',np.random.default_rng(1214).normal(0,.006,16000*5).astype('float32'))]:
  sf.write(OUT/(n+'.wav'),x,16000,subtype='FLOAT')
  yield dict(id=n,a=str(OUT/(n+'.wav')),ref='',sec=len(x)/16000,group='nonspeech')
 rng=random.Random(167)
 # Whole held-out utterances concatenated for diagnostic use only; no artificial text edits.
 eligible=[x for x in short if x['group'] in ('magic','luyin','scene') and 1.4<x['sec']<6.4 and 5<=len(metrics.norm(x['ref']))<=24]
 rng.shuffle(eligible);contrast=[v for v in eligible if metrics.CORR.search(v['ref']) or metrics.APPROX.search(v['ref'])]
 nums=[v for v in eligible if metrics.numbers(v['ref'])[1] and v not in contrast]
 other=[v for v in eligible if v not in contrast and v not in nums]
 for i in range(12):
  rows=[other[i],contrast[i],nums[i]]
  gap=(.28,1.2)[i%2]
  audio=np.concatenate([a for j,v in enumerate(rows) for a in ([np.zeros(round(gap*16000))] if j else [])+[read_audio(v['a'])]])
  dst=OUT/('mix%d.wav'%i)
  sf.write(dst,audio,16000,subtype='FLOAT')
  yield dict(id='mix%d'%i,a=str(dst),ref=''.join(r['ref'] for r in rows),inputs=[v['id'] for v in rows],phrases=[v['ref'] for v in rows],group='mix',sec=len(audio)/16000)
def main():
 OUT.mkdir(exist_ok=True)
 args=read(DEP/'MODEL.json');step=args['step'];extra=args['extra']
 rows=list(cases(step,extra));write(OUT/'design_private.json',rows)
 safe=[]
 for tag in ['v51','base','release','vguard']:
  model=make(tag,step,extra)
  runbatch(model,[rows[6]])
  full=OUT/(tag+'.jsonl')
  if full.exists():
   records=list(map(json.loads,full.open()))
   if records and records[-1]['id']==rows[-1]['id']:
    safe.extend(map(summarize,records));continue
   raise RuntimeError('partial_stress_record')
  with full.open('x') as f:
   for x in rows:
    n=3 if x['id'] in ('validation-3968','external') else 1
    for trial in range(n):
     t=time.monotonic()
     if isinstance(model,Engine):
      y=model.transcribe(x['a'])
      res=dict(hyp=y['text'],tokens=sum(r['tokens'] for r in y['segments']),pieces=y['segments'],status=next((r['status'] for r in y['segments'] if r['status']!='ok'),'ok'))
     else:res=runbatch(model,[x])[0]
     dt=time.monotonic()-t
     rep=re.search(r'(.{1,24}?)\1{4,}',res.get('raw',res['hyp']))
     record=dict(**res,id=x['id'],sec=x['sec'],wall=dt,model=tag,trial=trial+1,length=len(metrics.norm(res['hyp'])),marker='[' in res['hyp'],cycle=len(rep[0])//len(rep[1]) if rep else 0,cycle_chars=len(rep[1]) if rep else 0,parts=len(res.get('pieces',[0])))
     if 'phrases' in x:
      # Best substring similarity: counts only near-literal anchor recovery, not human meaning.
      from rapidfuzz import fuzz
      record['anchors']=[round(fuzz.partial_ratio(metrics.norm(r),metrics.norm(res['hyp']))/100,4) for r in x['phrases']]
     print(json.dumps(record,ensure_ascii=False),file=f,flush=True)
     brief=summarize(record);safe.append(brief)
     if trial==0 and x['group']!='mix':print('[STRESS]',brief)
  del model;torch.cuda.empty_cache()
 for row in safe:
  if row['id'].startswith('mix'):
   v=next(x for x in map(json.loads,(OUT/(row['model']+'.jsonl')).open()) if x['id']==row['id'])
   row['anchors']=v['anchors']
 write(OUT/'safe.json',safe)
 print('[DONE]',len(safe))
if __name__=='__main__':main()