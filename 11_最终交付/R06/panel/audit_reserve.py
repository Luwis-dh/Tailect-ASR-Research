"""Post-build independent leakage audit. Read no predictions. Keep only aggregated checks."""
from capacity import *
import soundfile as sf
def audit():
 meta,g,sp,r06,four,extra,old,r05,r03=setup()
 block=r06|four|extra|old|r05|r03
 excluded={meta[i][4] for i in block}
 pcm={meta[i][3] for i in block}
 # R04 also scored a separate historical long_train file with a different index space.
 # Only compare the already published panel's normalized metadata, never add it to candidates.
 xtra=[z for z in rows(Path('R04/natural/gold.jsonl')) if z['id'].startswith('long_train-')]
 text_old={norm(z['ref']) for z in xtra}
 pcm_old={z['pcm'] for z in xtra}
 excluded=list(excluded)
 gold=rows(P/'reserve.gold.jsonl');audio=rows(P/'reserve.inputs.jsonl')
 stats=Counter()
 msp={g[i] for i in r06}
 prev={g[i] for i in four}
 for z,a in zip(gold,audio,strict=True):
  t=z['ref'];i=key(z['id'])
  assert a['id']==z['id'] and meta[i][4]==t
  x,s=sf.read(a['audio'],dtype='float32',always_2d=True)
  assert s==16000 and x.shape[1]==1 and hashlib.sha256(str((s,x.shape)).encode()+x.tobytes()).hexdigest()==z['pcm']
  stats['row']+=1;stats['chars']+=len(t);stats['id_in_block']+=i in block
  stats['known']+=z['known'];stats['unseen_learn']+=g[i] not in msp
  stats['group_in_old_panel']+=g[i] in prev
  stats['old_pcm']+=z['pcm'] in pcm
  stats['old_near80']+=bool(process.extractOne(t,excluded,scorer=L.normalized_similarity,score_cutoff=.8))
  stats['old_long_pcm']+=z['pcm'] in pcm_old
  stats['old_long_equal']+=t in text_old
  stats['old_long_near80']+=bool(process.extractOne(t,text_old,scorer=L.normalized_similarity,score_cutoff=.8))
  stats['old_long_contains6']+=any(min(len(t),len(v))>=6 and (t in v or v in t) for v in text_old)
  stats['inside_near80']+=any(w['id']!=z['id'] and L.normalized_similarity(t,w['ref'])>=.8 for w in gold)
  stats['inside_contains6']+=any(w['id']!=z['id'] and min(len(t),len(w['ref']))>=6 and (t in w['ref'] or w['ref'] in t) for w in gold)
  stats['other_short']+=int(z['cohort']=='other_solo' and (z['sec']<4 or len(t)<12))
 print(stats)
 dump('reserve_audit.json',dict(stats))
 print('[DONE]',sha(P/'reserve_audit.json'))
if __name__=='__main__':audit()
