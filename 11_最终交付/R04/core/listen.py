from match import *
from train import load,decode
from spot import loadspot
from vote import dictionary,votes
from sound import scan,pack
import itertools
INFO={
'继母':('近“老基娘”','父亲再婚后的妻子，注意与老母鸡区分'),
'零钱':('近“细钞票”','零散的小额钱款，与挣钱、省钱不同'),
'娶妻子':('近“讨…卡”','讨老婆，动作是娶妻'),
'妻子':('近“nia-ka”','配偶称谓，不能单凭末尾判断有无娶的动作'),
'公公':('近“老易”','亲属称谓，具体关系须靠上下文'),
'柚子':('近“lö”','水果，孤音也可能指别的事物'),
'尼姑':('近“倒姑娘”','出家的女子，需与姑姑、姑娘区分'),
'什么':('近“so-guo”','疑问词，各地读法可能不同'),
'天亮':('天亮','可能指破晓，亦有指明天的天台话例句'),
'明天':('明天','次日，听音与天亮接近，注意上下文'),
'晓得':('晓得','知道，要连同前面的否定一起听'),
'蛮好':('蛮好','挺好'),
'钞票':('钞票','钱，具体指现金还是泛指钱要结合上下文'),
'明朝':('明朝','可能是朝代，勿直接改作明天'),
'旧年':('旧年','有表示去年的天台话例句'),
'落雨':('落雨','下雨'),
'讨老婆':('讨老婆','娶妻子'),
'青麻糍':('青麻糍','食物名，需核对本地称呼'),
'天台':('天台','可能是县名，也可能是建筑物的一部分')}
def note(t,a,b,src,reason,form=False,score=None):
 w,m=INFO.get(t,(t,t+'（普通话候选）'))
 z=dict(word=w if form else t,meaning=m,source=src,reason=reason,start=round(a,3),end=round(b,3),target=t)
 if score is not None:z.update(score=score)
 return z
class Reader:
 def __init__(self):
  self.a=old();self.b=engine.Engine()
  self.net,self.chars=load('ep7.pt')
  self.spot,self.words=loadspot()
  self.bank=torch.load(D/'reference.pt',weights_only=True)
  self.lex=dictionary()
  self.db=pack(torch.load(D/'sounds.pt',weights_only=True))
  torch.set_num_threads(1)
 @torch.inference_mode()
 def infer(self,waves):
  start=time.perf_counter()
  aa=self.a.recognize(waves);t1=time.perf_counter()
  bb=self.b.recognize(waves);t2=time.perf_counter()
  xx=features(self.a.w,waves)
  out=[]
  for x,w,a,b in zip(xx,waves,aa,bb):
   dur=len(w)/16000
   raw=a['hyp'];other=b['hyp']
   ok=all(z['status'] in ('silent','ok') for z in (a,b))
   if a['status']=='silent':
    out.append(dict(hyp=raw,old_hyp=raw,f1_hyp=other,notes=[],complete=ok,experiment=raw,ctc='',status='silent'));continue
   seq=decode(self.net,self.chars,x)
   c=''.join(t for t,_,_ in seq)
   logits,idx=self.spot(x[None].float())[0].max(0)
   hits={self.words[i]:(round(p,4),k) for i,(p,k) in enumerate(zip(logits.sigmoid().tolist(),idx.tolist())) if p>.45}
   candidates=search(x.cpu(),self.bank)
   out.append(self.combine(raw,other,c,seq,hits,candidates,dur,ok,w))
  return out,[t1-start,t2-t1,time.perf_counter()-t2]
 def combine(self,raw,other,c,seq,hits,candidates,dur,ok,w):
  a=norm(raw);b=norm(other)
  notes=[]
  text=raw
  exp,changes=votes(raw,other,c)
  acoustic=scan(w,self.db)
  t,s,i,j=acoustic[0]
  if len(t)>=2 and s>=.95 and s-acoustic[1][1]>=.05:
   src='语保开发录音' if t in self.bank[3][998:] else '语保训练录音'
   notes.append(note(t,max(0,i/50-.32),min(dur,j/50+.32),src+' · 频谱检索','疑似登记原声或近似复现。近音仅作听记，未核实本字。',True,s))
   lo,hi=active(w,100000)
   if lo/13>=i/50-.24 and hi/13<=j/50+.24 and len(a)<=5 and dur<=6 and ok and t not in a and not (t=='娶妻子' and '讨老婆' in a):
    text='[候选待核]'+t
  blocked=set('自己 他们 我们 你们 怎么 什么 这样 那样 那么 这么 现在 里面 今天 为什么 时候 多少'.split())
  chosen={t for t,(p,k) in hits.items() if p>=.75 and t in b and t not in a and t not in blocked}
  alt,edits=votes(raw,other,other,chosen) if chosen and ok else (raw,[])
  if len(edits)!=1 or not any(t in norm(alt) for t in chosen) or any(len(q)>3 for e in edits for q in e):alt=raw
  if text==raw and alt!=raw:text='[候选待核]'+alt
  for t,(p,k) in sorted(hits.items(),key=lambda z:-z[1][0]):
   if any(q['target']==t for q in notes):continue
   if (t in a and (t in c or p>=.85)) or (t in chosen and t in norm(alt)) or (p>=.97 and t in c and t in b):
    reason='原稿与辅助听辨相符，仍需结合前后文。' if t in a else '与旧稿有分歧，请核听。'
    notes.append(note(t,max(0,k/13-.95),min(dur,k/13+.95),'词级检测 · 估计位置',reason))
  for t in INFO:
   if t in a and not any(q['target']==t for q in notes):
    notes.append(note(t,0,dur,'仅据译文 · 整段','文字命中，未确认说话人用的是哪种发音。'))
  return dict(hyp=text,old_hyp=raw,f1_hyp=other,notes=notes,complete=ok,experiment=exp,ctc=c,status='ok' if ok else 'partial',hits=hits,seq=seq,top=candidates,acoustic=acoustic)
def assemble(parts):
 for z in parts:
  for q in z['notes']:
   for k in ('start','end'):q[k]=round(q[k]+z['start'],3)
 return dict(text='\n'.join(z['hyp'] for z in parts),complete=all(z['complete'] for z in parts),segments=parts)
def run(reader,x,private=True):
 parts=[];cost=np.zeros(3)
 for a,b,edge in engine.bounds(x,pauses=False):
  r,t=reader.infer([x[a:b]])
  cost+=t
  z=r[0]
  if private:
   for key in ('hits','seq','top','ctc','experiment','acoustic'):z.pop(key,None)
  if edge:z['hyp']+='[切分处待核]'
  parts.append(dict(**z,start=a/16000,end=b/16000))
 return dict(**assemble(parts),cost=cost.tolist())
if __name__=='__main__':
 start=time.time()
 x=read(sys.argv[1])
 if len(x)>1800*16000:raise ValueError('超过30分钟')
 reader=Reader()
 result=run(reader,x)
 result.update(elapsed=time.time()-start,peak_mib=torch.cuda.max_memory_allocated()//2**20)
 Path(sys.argv[2]).write_text(json.dumps(result,ensure_ascii=False),encoding='utf8')
