from score import *
from triplets import specs
# 1-to-1 phrase comparison after blind listening. f=close, p=part, d=different, u=unclear.
DATA="""休息 xie-ge-hi d:hieu-se d:hieu-se
做饭 siau-ve p:zo-ve p:zo-ve
名字 ming-zi f:ming-zi
味道 mi-dao p:vi-dao p:vi-dao
外面 ngae-mi或ngae-dao f:ngae-mi
天气 thi-ku p:thi-chi
太阳 nie-dau d:thai-ya f:nie-dau
头发 tau-fa p:tau-bat f:tau-fa
学校 ho-dao f:ho-dao f:ho-dao
容易 ao-sao d:yong-yi d:yong-yi
小孩 xiao-la-ning p:xiao-ning f:xiao-la-ning
师傅 lao-si-dou p:lao-dou d:si-wu
干什么 zo-yu-go p:zo-nia p:zo-ng-ya
打工 zo-me-kng d:da-gong d:da-gong
明天 ti-nia d:ming-ti d:ming-ti
水果 sui-gu f:sui-gu u:mo-go对应处不清
爸爸 ba p:ba-ba p:ba-ba
生日 sha-ni f:sha-ni f:sha-ni
生气 khi f:khi p:sha-khi
眼睛 nge-jing f:nge-jing f:nge-jing
筷子 zi p:zi-na
肚子 tiao-du f:tiao-du f:tiao-du
背后 bei-eo f:bei-eo f:bei-eo"""
def build():
 out=[]
 for s,g in zip(DATA.splitlines(),specs(),strict=True):
  w,q,*forms=s.split()
  assert w==g[0]['word']
  for j,(v,z) in enumerate(zip(forms,g[1:],strict=True)):
   typ,sound=v.split(':')
   out.append(dict(word=w,id=z['id'],query=g[0]['id'],qform=q,rough=sound,audition=typ,source='other' if j==0 else 'magic',index=z['index']))
 lines('triplets.jsonl',out)
 print(len(out),Counter(x['audition'] for x in out),sha(P/'triplets.jsonl'))
def check(methods):
 g=rows(P/'triplets.jsonl')
 result={}
 for method in methods:
  name,path=method.split('=',1)
  hyp={z['id']:norm(z['text']) for z in rows(Path(path))}
  a={}
  for typ in ['all','f','p','d','u','f+other','f+magic']:
   include=lambda z:typ=='all' or typ==z['audition'] or typ==z['audition']+'+'+z['source']
   group=[z for z in g if include(z)]
   events=[z['index'] for z in group if present(hyp[z['id']],z['word'],True)]
   a[typ]=dict(n=len(group),tp=len(events),hits=events)
  result[name]=a
  print(name,{k:(v['tp'],v['n']) for k,v in a.items()})
 return result
if __name__=='__main__':
 if len(sys.argv)<2:build()
 else:
  p=argparse.ArgumentParser()
  p.add_argument('methods',nargs='+');p.add_argument('--out',type=Path,required=True)
  a=p.parse_intermixed_args()
  r=check(a.methods)
  with a.out.open('x') as f:json.dump(r,f,ensure_ascii=False,indent=1)
