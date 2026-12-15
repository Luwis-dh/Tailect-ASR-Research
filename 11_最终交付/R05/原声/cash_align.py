"""Original blind labels stay sealed. Correct clipping from waveform and isolated playback before model review."""
from draw import *
p=D/'cashgold.jsonl'
assert sha(p.read_bytes())=='1aeac9d6d9cdcf8ab3752078250f2249755ad18d69540f01ec58ca4697822c37'
r=load(p)
for z in r:
 if z['id']=='C14':
  assert z['span']==[2.3,3.09]
  z['v1_tail_only']=z['span']
  z['span']=[1.91,2.70]
  z['cut_note']='原估偏后，独立切开确认只剩票及静音。按波形与原音复切校正。'
 if z['id']=='C21':
  z['cut_note']='找在前，切出听近 se-da-piao，第二音偏弱，语义需保留找零动作。'
 if z['id']=='C12':
  z['cut_note']='复听前文，完整为找灵。'
 if z['id']=='C23':
  z['cut_note']='全句有三次零钱，均近灵日，用于数字钱包。'
out=D/'cashgold.v2.jsonl'
save(out,r)
print(sha(out.read_bytes()))
