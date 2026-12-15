from pathlib import Path as P
import random,json,collections,re
d=P('runs/R02_audit')
report=json.loads((d/'dev.json').read_text())
assert not any(report['shared_pcm'].values()) and report['train']['n']==129270
for split in ('train','validation'):
 a=json.loads((d/(split+'_private.json')).read_text());random.Random(1214).shuffle(a)
 ids=[];groups=collections.Counter();dupes=collections.Counter();drop=collections.Counter()
 for i,k,sec,h,t,sp,fl,sr,ch,tag in a:
  if split=='validation':
   if groups[k]>={'magic':176,'audio/110_audio':72}.get(k,32):continue
  else:
   if not t or not tag or sec<.45 or sec>30 or len(t)/sec>8.6 or (len(t)/sec<.88 and not k.startswith('yubao')):
    drop['rate_or_duration']+=1;continue
   if dupes[t]>=6:
    drop['cap6']+=1;continue
   dupes[t]+=1
  ids.append(i);groups[k]+=1
 (d/(split+'.ids')).write_text('\n'.join(map(str,sorted(ids)))+'\n')
 print('[SELECT]',split,len(ids),dict(groups),dict(drop))