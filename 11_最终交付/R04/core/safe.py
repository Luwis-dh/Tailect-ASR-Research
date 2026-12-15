from listen import *
from collections import Counter
from rapidfuzz.distance import Levenshtein as L
from vote import PROTECTED
# R04-B. Never merge partial spans from conflicting sentences.
def choose(a,b,c,hits):
 if not a or not b or a==b or Counter(x for x in a if x in PROTECTED)!=Counter(x for x in b if x in PROTECTED):return False
 if L.distance(a,b)>max(3,.30*len(a)):return False
 def evidence(x,y):
  return {w for w,(p,k) in hits.items() if w in x and w not in y and (p>=.9 or p>=.65 and w in c)}
 add=evidence(b,a);lose=evidence(a,b)
 if not add or lose:return False
 if L.distance(c,b)>L.distance(c,a):return False
 return True
class Safe(Reader):
 def combine(self,raw,other,c,seq,hits,candidates,dur,ok,w):
  a=norm(raw);b=norm(other)
  select=ok and choose(a,b,c,hits)
  text=('[候选待核]'+other) if select else raw
  notes=[]
  # Only scan for near-replays on a short request. No acoustic substitution inside long speech.
  if dur<=6 and ok:
   acoustic=scan(w,self.db)
   t,s,i,j=acoustic[0]
   if len(t)>=2 and s>=.95 and s-acoustic[1][1]>=.05:
    src='语保开发录音' if t in self.bank[3][998:] else '语保训练录音'
    notes.append(note(t,max(0,i/50-.32),min(dur,j/50+.32),src+' · 频谱检索','疑似登记原声，不能证明能识别新读法。近音仅为听记。',True,s))
    lo,hi=active(w,100000)
    if lo/13>=i/50-.24 and hi/13<=j/50+.24 and len(a)<=5 and t not in a and not (t=='娶妻子' and '讨老婆' in a):
     text='[候选待核]'+t
  for t,(p,k) in sorted(hits.items(),key=lambda z:-z[1][0]):
   if any(n['target']==t for n in notes):continue
   if t in a and (t in c or p>=.85) or t in b and (p>=.9 or p>=.65 and t in c):
    reason='译稿与词级模型相符。' if t in a and t in b else '两稿有分歧，需连同周围语句核听。'
    notes.append(note(t,max(0,k/13-.95),min(dur,k/13+.95),'词级检测 · 估计位置',reason+' 同词多次出现仅标一处，位置可能偏移。'))
  for t in INFO:
   if t in norm(text) and not any(q['target']==t for q in notes):
    notes.append(note(t,0,dur,'仅据译文 · 整段','文字命中，未确认说话人用的是哪种发音。'))
  return dict(hyp=text,old_hyp=raw,f1_hyp=other,notes=notes,complete=ok,status='ok' if ok else 'partial')
if __name__=='__main__':
 start=time.time()
 x=read(sys.argv[1])
 if len(x)>1800*16000:raise ValueError('超过30分钟')
 reader=Safe()
 result=run(reader,x)
 result.update(version='R04-B',elapsed=time.time()-start,peak_mib=torch.cuda.max_memory_allocated()//2**20)
 Path(sys.argv[2]).write_text(json.dumps(result,ensure_ascii=False),encoding='utf8')
