"""Combine *co-located* acoustic evidence with protected edits.
No forced selection among the words. A missing demonstration is an explicit zero-evidence condition.
"""
from decision8 import decide,permitted,values
from choice8 import clamp
from word8 import boundsec
from vote8 import risk
import math
def mark(row,words,scores,where):
 assert len(scores)==len(where)==len(words)
 lookup=dict(zip(words,zip(scores,where),strict=True))
 row['alerts']=[dict(word=w,t=float(t),value=float(s)) for w,(s,t) in lookup.items() if s>=-4.]
 for z in row['offers']+row['kept']:
  s,t=lookup[z['word']]
  d=abs(z['loc']-t)
  ok=z['left']-2.5<=t<=z['right']+2.5 and d<=7.5
  z.update(heard=float(s),coincident=bool(ok),delay=float(d))
def vocal(z):
 if 'heard' not in z:return 0.
 # A strong acoustic match far away cannot authorize a replacement at this location.
 return clamp(z['heard']+1.5,-3.,3.) if z['coincident'] else -2.25
def grade(z,style):
 hand=values(z,'manual')
 if style=='manual':return hand
 edit=clamp(z['rule'],-5,4)
 word=clamp(z['term'],-4,4)
 v=vocal(z)
 if style=='linear':return .43*hand+.40*edit+.17*word
 if style=='coherent':return hand+.35*v+.19*word
 if style=='confirm':return .43*hand+.40*edit+.17*word+.30*v
 if style=='acoustic':
  if v<.15:return -50.
  return .49*hand+.33*edit+.18*word+.35*v
 if style=='guard':
  if hand<-.5 and edit<-.7:return -50.
  return hand+.27*min(word,.7)+.19*clamp(edit,-3.,.7)+.17*v
 if style=='sentence':
  # BERT likelihood of the whole masked span and change to its two flanks.
  t=z['mlm'];context=.44*clamp(t[2],-3.,3.)+.14*clamp(t[3]+t[4],-7.,7.)
  return .60*hand+.26*edit+.14*word+.17*v+.35*context
 if style in {'learned','mixed','tied','union'}:return values(z,style)
 if style=='review':return -50.
 raise ValueError(style)
def assign(row,style):
 for z in row['offers']:
  if 'll' not in z:continue
  z['decision']=grade(z,style)
  assert math.isfinite(z['decision'])
def infer(row,words,duration,offset,options):
 assign(row,options['style'])
 text,hits=decide(row,words,duration,offset,'chosen',options['threshold'],options['alert'],options['show'])
 for x in hits:
  if row.get('replay') or x['source']=='只按登记音':continue
  # Explanations describe evidence for the actual displayed region, never the best region elsewhere.
  series=row['kept'] if x['state']=='原稿已有' else row['offers']
  matches=[z for z in series if z['word']==x['word'] and boundsec(z['left'],z['right'],duration,offset)==(x['start'],x['end'])]
  if not matches:continue
  z=max(matches,key=lambda a:a.get('decision',-100.))
  if 'heard' not in z:continue
  q=z['heard']
  check='相似声峰在别处' if not z['coincident'] else '登记音达到提示线' if q>=options['alert'] else '登记音未到提示线'
  detail=check+'（检音分 %.2f）'%q
  if 'mlm' in z:detail+='，遮住整词后的文意差 %.1f'%z['mlm'][2]
  x['reason']+='。'+detail
 return text,hits

