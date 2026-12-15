"""Reference-only sensitivity. Exclude ambiguous pairs, not entire sentences. Never inspect predictions until lock freeze."""
from score import *
# Parentheses denote matched contexts, not automatically recognized substitutes.
DROP={
 '上学':'上学期|上学习|上学历','太阳':'太阳穴','女儿':'女儿国','苹果':'苹果机|苹果手机|苹果公司|苹果系统',
 '手指':'手指甲','母亲':'父母亲','爷爷':'毛爷爷','爸爸':'小爸爸','筷子':'筷子兄弟','蜘蛛':'蜘蛛侠|红蜘蛛|蜘蛛纸牌',
 '萝卜':'胡萝卜','难过':'难过美人关','垃圾':'垃圾食品|这么垃圾','出去':'退出去|投出去','进去':'吃进去|糖进去|加进去|包进去',
 '对面':'面对面|对面ad|对面直接','父母':'父母字','生气':'生气很强',
 '姐姐':'小姐姐','妹妹':'小妹妹','农民':'农民工','朋友':'朋友圈|女朋友|男朋友|小朋友','油条':'老油条','热水':'热水器|热水袋',
 '石头':'石头记|石头悬着','肚子':'拉肚子|跑肚子','锤子':'暴雪锤子|磨锤子|好个锤子|锤子的总','味道':'菲的味道','玉米':'玉米油|玉米面','男人':'男人味','豆腐':'豆腐皮'}
ALIAS={
 '妻子':'老婆|媳妇|太太','丈夫':'老公','父母':'爸妈|爹妈|父亲和母亲|妈妈和爸爸|爸爸和妈妈','父亲':'爸爸|他爸|我爸|老爸','爸爸':'父亲|他爸|我爸|老爸',
 '母亲':'妈妈|他妈|我妈|老妈','妈妈':'母亲|他妈|我妈|老妈','爷爷':'祖父','小孩':'孩子|儿童','师傅':'师父','男孩':'男生','女孩':'女生','难过':'伤心','高兴':'开心',
 '什么时候':'啥时候|何时','干什么':'干嘛|干啥|做什么','做饭':'烧饭|煮饭','厕所':'卫生间|洗手间','漂亮':'好看|美丽','便宜':'实惠','西红柿':'番茄','自行车':'单车|脚踏车','打架':'打人','衣服':'衣裳','饺子':'水饺','开玩笑':'说笑','昨天':'昨日','今天':'今日','明天':'明日','打工':'务工','鸡蛋':'鸡子'}
# Exclude non-equivalents from generic phrases. Do not cross-credit two accepted terms within one utterance.
ALIAS.pop('打架')
def terms(part):
 r=load(D/f'{part}.gold.jsonl');w=[z['word'] for z in load(D/f'{part}.queries.jsonl')]
 y=np.array([[k in z['words'] for k in w] for z in r])
 amb=np.array([[bool(k in DROP and re.search(DROP[k],z['ref'])) for k in w] for z in r])
 clean=y&~amb
 return r,w,y,amb,clean
def summarize():
 res={}
 for g in ['dev','lock','freqdev','freq']:
  r,w,y,amb,c=terms(g)
  assert (amb<=y).all()
  res[g]=dict(n=int(y.sum()),clean=int(c.sum()),active=int(c.any(0).sum()),excluded={k:int(amb[:,i].sum()) for i,k in enumerate(w) if amb[:,i].any()})
 res['scorer']=sha(Path(__file__))
 save(D/'senses.json',res)
 print(res)
def evaluate(part,out,methods):
 assert sha(Path(__file__))==json.load(open(D/'senses.json'))['scorer']
 h=json.load(open(D/('frequency/hashes.json' if part.startswith('freq') else 'hashes.json')))
 for s in ('queries','gold','inputs'):
  p=D/f'{part}.{s}.jsonl';assert h[p.name]==sha(p)
 r,w,y,amb,c=terms(part);active=c.sum(0)>0
 results={}
 for m in methods:
  name,fn=m.split('=',1);p,sep,t=fn.partition('@');p=Path(p)
  if p.suffix=='.npy':
   s=np.load(p,allow_pickle=False).astype(np.float64);assert s.shape==y.shape and np.isfinite(s).all() and sep
   x=s>=float(t)
  else:
   pred=load(p);text={int(z['id']):norm(z['text']) for z in pred};assert len(text)==len(r)==len(pred)
   x=np.zeros_like(c)
   for i,z in enumerate(r):
    u=text[z['id']];used=set()
    for mode in ('literal','synonym'):
     for j in np.where(c[i])[0]:
      if x[i,j]:continue
      key=w[j];pat=key if mode=='literal' else ALIAS.get(key)
      if not pat:continue
      for found in re.finditer(pat,u):
       a,b=found.span()
       if found[0]=='祖父' and a and u[a-1]=='外':continue
       if found[0]=='孩子' and a and u[a-1] in '男女':continue
       if used.isdisjoint(range(a,b)):x[i,j]=True;used.update(range(a,b));break
  results[name]=dict(hash=sha(p),hit=int((c&x).sum()),events=int(c.sum()),active=int(active.sum()),macro=float(((c&x).sum(0)[active]/c.sum(0)[active]).mean()),excluded=int(amb.sum()),ambiguous_hits=int((amb&x).sum()) if p.suffix=='.npy' else None)
 out.mkdir(parents=True,exist_ok=False);save(out/'summary.json',results);print(results)
if __name__=='__main__':
 import sys
 if len(sys.argv)==1:summarize()
 else:
  p=argparse.ArgumentParser();p.add_argument('part',choices=['dev','lock','freq','freqdev']);p.add_argument('--out',type=Path,required=True);p.add_argument('methods',nargs='+')
  a=p.parse_intermixed_args();evaluate(a.part,a.out,a.methods)
