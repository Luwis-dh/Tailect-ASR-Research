from draw import *
import io,sys,base64
def choose():
 data=load(P/'train.jsonl')
 ids=set(map(int,open('R05/train.ids')))
 rows=[]
 for i,s,d,h,t,sp,*_ in json.load(open('runs/R02_audit/train_private.json')):
  if i not in ids or s not in ('magic','douyin','yubao_sentence'):continue
  k=next((w for w in ('老婆','媳妇','姑娘','姑姑','女儿','女人','妈妈','妻子','小姐') if w in t),None)
  if k is None or re.search(r'(\d{4,}|电话|地址|报警|银行卡|身份证|住址|联系|号码|微信号|密码|一一零|警察|手机号码|具体位置|派出所)',t):continue
  center=(t.index(k)+len(k)/2)/len(t)*d
  a=round(max(0,min(d-3.4,center-1.7)),4)
  rows.append(dict(i=i,d=d,k=k,ref=t,sp=sha(sp.encode())[:12] if s=='magic' else None,src=s,audio=data[i-1]['audio'],start=a,end=min(d,a+3.4)))
 rng=random.Random(903)
 marked=[z for z in rows if z['k'] in ('老婆','媳妇')]
 out=marked+rng.sample([z for z in rows if z not in marked],10)
 rng.shuffle(out)
 for i,z in enumerate(out,1):z['id']='A%02d'%i
 save(D/'alias.jsonl',out);print('N',len(out),sha((D/'alias.jsonl').read_bytes()))
def main():
 if sys.argv[1]=='choose':return choose()
 rows=load(D/'alias.jsonl')
 for ix in sys.argv[1:]:
  z=rows[int(ix)-401]
  x,s=sf.read(z['audio']);assert s==16000
  x=x[round(z['start']*s):round(z['end']*s)]
  x=x*.82/max(.001,np.max(np.abs(x)))
  buf=io.BytesIO();sf.write(buf,x,16000,format='WAV')
  print(base64.b64encode(buf.getvalue()).decode())
if __name__=='__main__':main()
