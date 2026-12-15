"""Combine word-level summaries locally. No example audio, text, or user entries."""
import json,csv
from pathlib import Path
D=Path(__file__).resolve().parents[1];T=D/'实测'
def load(n):return json.loads((T/n).read_text(encoding='utf-8'))
def frac(x,k,n):return str(x.get(k,0))+'/'+str(x.get(n,0)) if x.get(n,0) else ''
def add(a,d,keys):
 for key,label in keys:a[label]=d.get(key,0)
def main():
 earlier={x['普通话题面']:x for x in csv.DictReader((D.parent/'R06/实测/coverage.csv').open(encoding='utf-8-sig'))}
 sources={x['word']:x for x in load('enrolled7.json')}
 updates=load('table7.json')
 raw={name:{v['word']:v for v in vec} for name,vec in updates.items()}
 panels={p:load(p+'.brief.json') for p in ['fresh','foil','reserve','cold','coldold']}
 hist=load('historical.json')
 output=[]
 for w,e in sources.items():
  old=earlier[w]
  assert int(old['语保登记编号'])==e['id']
  a=dict(登记写法=w,原声编号=e['id'],同义候选=old['同义验收候选'],其他同义线索=old['其他同义接触线索'],有效起点秒=e['span'][0],有效终点秒=e['span'][1],单遍原声=raw['empty'][w]['text'],R07原声=raw['default'][w]['text'])
  for part,name in [('fresh','新句'),('foil','干扰'),('reserve','旧句')]:
   for k,m in panels[part].items():
    v=m['words'][w]
    if part!='foil':a[name+'_'+k]=frac(v,'extended','eligibleN')
    if k=='R07':
     a[name+'_新增命中']=v.get('extended_added',0);a[name+'_丢失']=v.get('extended_lost',0);a[name+'_新增额外词']=v.get('extra_added',0)
     a[name+'_额外词']=v.get('extra',0)
    if part=='foil':a[name+'定向_'+k]=frac(v,'targeted','targetN')
  sub=hist.get(w+'positive',{})
  for k in ['V51','paired','empty','R07','swap']:a['旧两词专项_'+k]=frac(sub,k,'n')
  a['提示']='旧材料复核，主组无该词' if sub else '新句按扩展表，需核听同义与实体'
  a['原声校验']=e['sha']
  output.append(a)
 assert len(output)==64
 def table(n,v):
  with (T/n).open('w',encoding='utf-8-sig',newline='') as f:
   x=csv.DictWriter(f,fieldnames=list(v[0]));x.writeheader();x.writerows(v)
 table('出厂64词.csv',output)
 out=[]
 for p in ['cold','coldold']:
  names=panels[p]['R07']['words']
  for w in sorted(names):
   a=dict(登记写法=w,分组=p,单遍原声=raw['empty'][w]['text'],复合词库原声=raw['taught'][w]['text'])
   for k,m in panels[p].items():
    t=m['words'][w];a[k+'_字面']=frac(t,'hit','n');a[k+'_其他句多写']=t['extra']
   out.append(a)
 table('冷启动与旧题14词.csv',out)
 print(len(output),len(out))
if __name__=='__main__':main()
