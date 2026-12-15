from feat import *
import difflib
PROTECTED=set("无不没别未莫勿否非零一二三四五六七八九十百千万两0123456789元分斤岁年号月日点我你他她它们")
def votes(a,b,c,words=None):
 # Matching offsets in independent decodes. Keep old punctuation and warnings.
 ta=norm(a);tb=norm(b);tc=norm(c)
 pos=[i for i,z in enumerate(re.sub(r'\[.*?\]',lambda m:' '*len(m[0]),a)) if z.isalnum()]
 if len(pos)!=len(ta):return a,[]
 def edits(x):
  return {(i,j,x[k:l]) for tag,i,j,k,l in difflib.SequenceMatcher(None,ta,x,autojunk=False).get_opcodes() if tag!='equal'}
 changes=[]
 for i,j,s in sorted(edits(tb)&edits(tc),reverse=True):
  if not s or len(s)>5 or j-i>5 or PROTECTED.intersection(ta[i:j]+s):continue
  if words is not None and not any(w in (ta[max(0,i-3):i]+s+ta[j:j+3]) and w not in ta and w in tb and w in tc for w in words):continue
  start=pos[i] if i<len(pos) else len(a.rstrip('。！？,.，'))
  end=pos[j-1]+1 if j>i else start
  if end-start!=j-i:continue
  changes.append([ta[i:j],s])
  a=a[:start]+s+a[end:]
 return a,changes
def dictionary():
 words={t for t in torch.load(D/'reference.pt',weights_only=True)[3] if 2<=len(t)<=6}
 words.update('晓得 蛮好 糍粑 天台 始丰 赤城 坦头 三合 钞票 挣钱 赚钱 讨老婆 老婆 丈夫 老公 孩子 小孩 爸爸 奶奶 妈妈 爷爷 落雨 旧年 明朝 今朝 手机 上学'.split())
 return words
def analyze(ep):
 from dev import corpus,L
 c=json.load(open(D/f'dev{ep}.json'))
 data=corpus()
 for words in (None,dictionary()):
  q=[]
  for i,a,b,t,s in data:
   if 'yubao' in s:continue
   z,m=votes(a,b,c[str(i)],words)
   if m:q.append((i,m,L.distance(a,t)-L.distance(z,t)))
  print(ep,'lex' if words else 'any',len(q),sum(e>0 for i,m,e in q),sum(e<0 for i,m,e in q),sum(e for i,m,e in q))
  if words:print([(i,e) for i,m,e in q][:20])
if __name__=='__main__':
 for ep in range(1,8):
  if (D/f'dev{ep}.json').exists():analyze(ep)
