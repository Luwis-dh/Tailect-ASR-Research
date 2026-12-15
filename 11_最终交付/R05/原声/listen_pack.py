"""Make a single brief montage for the authorized listener. No source files, captions or names exported."""
from draw import *
import sys
CASES=[
 ('q01',68,0,1.44,'这里是一种配偶称呼，题稿用“老婆”。','能否听到近“娘卡”的连续两音？'),
 ('q01',45,1.9,4.42,'亲属卡，随后还提银行。末尾很像刚才的声音。','如只听末两音，有没有可能把卡片叫成妻子？'),
 ('q01',20,0,2.64,'“就是他老婆的。”译法接近“妻子”。','句子里的这一段是称呼还是动作？'),
 ('q02',19,0,2.1,'参考写“我爷爷吗”，末尾近“老易”。语保例音题面为公公。','光听声音能确定具体是哪一位吗？'),
 ('q02',76,.37,3.54,'这段带普通话读法，参考写“老姨”，后面说喜欢打牌。','亲属关系靠哪一段话判断？'),
 ('q03',80,0,1.4,'参考写“奶奶带孙”。语保题面为“婆婆”。','两种称谓在你的地方如何区分？'),
 ('q03',13,0,2.6,'“你老娘过世”，与语保“婆婆”近音，关系可能不同。','这是称呼谁？'),
 ('q04',38,0,3.18,'题稿是“赚钱是吗”，起头听感近 ze。','与孤词比较，第一个音能分清吗？'),
 ('q04',69,.2,3.55,'要备零钱、带药，这段零钱近“灵日”，语保孤词近“细钞票”。','同一个意思也可能换一种说法。'),
 ('q04',74,0,1.44,'题稿写“挣钱”，第一个音近 tsa，后接钞票。','这里是钱的种类还是动作？')]
def main():
 samples={z['blind']:z for z in load(D/'m0.jsonl')}
 q={z['id']:z for z in load(D/'queries.jsonl')}
 parts=[];bounds={};n=0
 def put(k,p,a,b):
  nonlocal n
  x,s=sf.read(p)
  assert s==16000
  x=x[round(a*s):round(b*s)]
  if not len(x):raise ValueError(k)
  x=x*.84/np.max(np.abs(x))
  bounds[k]=[n/s,(n+len(x))/s]
  n+=len(x)+6400;parts.extend((x,np.zeros(6400)))
 for j,(a,b) in enumerate([(1.16,2.75),(1.01,2.61),(1.13,2.83),(1.51,3.64)],1):
  k='q%02d'%j;put(k,q[k]['audio'],a,b)
 for k,m,a,b,_,_ in CASES:
  z=samples['M%03d'%m]
  assert z['src'] in ('magic','douyin','ttrjs')
  put('M%03d'%m,z['audio'],a,b)
 p=D/'audition.wav';sf.write(p,np.concatenate(parts),16000)
 (D/'bounds.json').write_text(json.dumps(dict(windows=bounds,hash=sha(p.read_bytes())),ensure_ascii=False))
 print('seconds',n/16000,sha(p.read_bytes()),sha((D/'bounds.json').read_bytes()))
if __name__=='__main__':main()
