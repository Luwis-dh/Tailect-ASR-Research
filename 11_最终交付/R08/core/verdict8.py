"""Bound the *additional* time-local lexical preference by context.
The acoustic memory is active only for the second, sentence-level comparison.
No word-specific overrides and no candidate is added on the basis of its spelling alone.
"""
from second8 import grade as alternate
from choice8 import clamp
from decision8 import values
ALL=('assist','assistWide','assistVote','assistSoft','assistPeak')
def preclude(z):
 # A large loss on the following context and on the entire text-only sentence.
 return z['txt']< -4. and z['tRight']< -3.
def verdict(z,style):
 assert style in ALL
 h=values(z,'manual')
 if preclude(z):return -50.
 if 'second' not in z:return h
 assert len(z['second'])==1
 mode=next(iter(z['second']))
 k=alternate(z,'credit',mode)
 if style=='assist':return k
 if style=='assistSoft':return alternate(z,'soft',mode)
 if style=='assistWide':return .65*alternate(z,'soft',mode)+.35*k
 if style=='assistVote':
  if z['rule']<-.5 and z['here']<1.5:
   return min(k,h)
  return k
 if style=='assistPeak':
  if z['rule']<0 and z['here']<1.5 and ('heard' not in z or not z['coincident'] or z['heard']<z['reference']-2.):
   return min(k,h)
  return k
 raise ValueError('unknown assist rule')
def inform(z):
 if preclude(z):return '后文和整句文字都强烈反对改词'
 if 'second' not in z:return ''
 v=next(iter(z['second'].values()))
 bg='有同位置提示' if v[7] and v[8]<=4 else '无同位置提示'
 return '再读整句差 %.1f，%s'%(v[0],bg)

