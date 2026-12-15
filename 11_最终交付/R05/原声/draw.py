"""R05 lexical sound audit, no model output. Run on the authorized host from bound root."""
from pathlib import Path
import json,hashlib,random,re,collections,math,os
import numpy as np,soundfile as sf
D=Path(__file__).resolve().parent
P=Path('/root/autodl-tmp/tiantai_ready_1214')
def sha(b):return hashlib.sha256(b).hexdigest()
def save(p,x):p.write_text(''.join(json.dumps(a,ensure_ascii=False)+'\n' for a in x))
def load(p):return list(map(json.loads,p.read_text().splitlines()))
def select():
 assert not (D/'m0.jsonl').exists()
 train=set(map(int,open('runs/R02_audit/train.ids')))
 rows=[]
 for split in ('train','validation'):
  dat=load(P/(split+'.jsonl'))
  for i,s,d,h,t,sp,*_ in json.load(open('runs/R02_audit/'+split+'_private.json')):
   if split=='train' and i not in train or s not in ('magic','douyin','luyin','ttrjs') or not 1<=d<=23:continue
   if re.search(r'(\d{4,}|电话|地址|报警|银行卡|身份证|住址|联系|号码|微信号|密码|一一零|警察|手机号码|具体位置|派出所)',t):continue
   if split=='validation' and i in {5916,2627,655,2189,5951} or split=='train' and i==121013:continue
   rows.append(dict(id=split+'-'+str(i),audio=dat[i-1]['audio'],src=s,sec=d,pcm=h,ref=t,sp=sha(sp.encode())[:12] if s=='magic' else None))
 def clean(t):return re.sub('^(我|他|你|她|那|啊|然后|就是|嗯|跟|一起|的)+','',t)
 taken=set();scripts=set();spk=set();out=[]
 def grab(k,n,cond=lambda z:True):
  cand=[z for z in rows if z['id'] not in taken and k in z['ref'] and cond(z)]
  def priority(z):
   t=z['ref']
   return (z['sp']!=None and z['sp'] in spk,t.index(k)>4,z['sec']>8,z['src']=='magic',len(t),sha((k+z['id']).encode()))
  count=0
  for z in sorted(cand,key=priority):
   t=z['ref']
   if clean(t) in scripts or any(min(len(clean(t)),len(u))>4 and (u in clean(t) or clean(t) in u) for u in scripts):continue
   x,sr=sf.read(z['audio'],dtype='float32')
   if sr!=16000 or x.ndim!=1 or max(abs(x))<.005:continue
   # Fixed four-second listening crop. Subsequent inspection of the original full utterance is separate.
   center=(t.index(k)+len(k)/2)/len(t)*z['sec']
   start=round(max(0,min(z['sec']-4,center-2)),4)
   z=dict(**z,k=k,start=start,end=min(z['sec'],start+4))
   out.append(z)
   taken.add(z['id']);scripts.add(clean(t));spk.add(z['sp']);count+=1
   if count>=n:break
  print(k,count)
 grab('零钱',8,lambda z: not re.search('理财|零钱通|微信|余额|支付|账户|限额|银行|存入|金额|转入|基金',z['ref']))
 grab('零钱',3)
 for k,n in [('钞票',4),('挣钱',2),('赚钱',3),('省钱',2),('公公',3),('老姨',1),('爷爷',9),('老爷',2),('外公',2),('婆婆',5),('老娘',2),('奶奶',8),('外婆',2),('母亲',3),('妈妈',2),('姥姥',2),('妻子',6),('老婆',7),('媳妇',5),('娶了',3),('女人',2),('姑姑',2),('姑娘',2),('女儿',2),('老母',2)]:
  grab(k,n)
 random.Random(517).shuffle(out)
 for j,z in enumerate(out):z['blind']='M%03d'%(j+1)
 print('N',len(out),'speakers',len(spk-{None}),collections.Counter(z['src'] for z in out))
 save(D/'m0.jsonl',out)
 print(sha((D/'m0.jsonl').read_bytes()))
if __name__=='__main__':select()
