"""Render aggregate results into the local landing page only. No audio path or prediction fields."""
from pathlib import Path as P
from html import escape as h
import datetime,json,os,re,sys
HERE=P(__file__).resolve().parent
lab=HERE.parents[1]/'06_实验记录'/'R03'
def read(name):return json.loads((lab/name).read_bytes())
rows=[]
def push(title,cols,t,note):
 def tr(tag,r):
  return '<tr>'+''.join('<'+tag+'>'+h(str(v))+'</'+tag+'>' for v in r)+'</tr>'
 rows.append('<article><h2>'+h(title)+'</h2><table><thead>'+tr('th',cols)+'</thead><tbody>'+''.join(tr('td',v)for v in t)+'</tbody></table><small>'+h(note)+'</small></article>')
def main():
 names={'v51':'V5.1','base':'原始千问','release':'R02','r02':'R02','vguard':'V5.1 加保护'}
 d=read('R01_retention.json')
 actual=lab/'R02_retention.json'
 if actual.exists():d=read(actual.name)
 t=[]
 for model in ['v51','vguard','release','base']+sorted(k for k in d['models'] if k not in names):
  assert model in names or re.fullmatch('R03_[A-Za-z0-9_]{1,16}',model)
  q=d['models'][model];metrics=q['metrics']
  v=[names.get(model,model.replace('R03_',''))]
  for key in ('solo_support','end_to_end.mid','end_to_end.pause','end_to_end.twice','end_to_end.edge'):
   metric=metrics['ref.'+key]
   assert metric['n']==24
   v.append(int(metric['sum']))
  t.append(v)
 dev=[]
 for tag in ('E0','E1','F0','E2','E3','E4','F1','EP0','EP1','EP2','E5','E6'):
  path=lab/(tag+'_dev.json')
  if not path.exists():continue
  q=read(path.name)['models']
  if not dev:
   dev.extend((names[k],q[k]['overall'])for k in ('v51','r02','base'))
  dev.append((tag,q['new']['overall']))
 if dev:
  metrics=[]
  for tag,z in dev:
   c=z['counts'];assert c['n']==487
   metrics.append([tag]+[int(c[k]) for k in ('delete','insert','drop6','neg_miss','neg_extra','number_miss','number_extra','failed')])
  push('完整开发录音 · 487 条',['系统','删除字','插入字','连删 ≥6','漏否定','多否定','漏数字','多数字','异常'],metrics,'均为自动对稿计数，越低越好。连删按录音计，否定和数字按出现次数计。原稿与实际说法可能不同。')
 push('同一段声音放在不同位置 · 每项 24 组',['系统','单独说','句中','长停顿','至少两遍','边界试验'],t,'数值越大，保住参考线索的组数越多。用完整开发录音拼接，按近似文字匹配，无法据此判断自然对话译对率。边界试验有 9 组实际跨过切点。')
 x=read('X01_search.json')
 pts=[]
 for k,name in [('baseline','R02 原输出'),('beam1','束搜索第一条'),('selected','按声学和文本重排'),('oracle','事后按稿挑选')]:
  c=x['models'][k]['counts']
  pts.append([name]+[int(c[s]) for s in ('errors','delete','insert','drop6')])
 push('多候选搜索 · 48 段开发音频',['方法','总字差','删除字','插入字','连删 ≥6'],pts,'重排累计用时为原输出的 %.2f 倍。事后按稿挑选只展示候选里还有多少改进空间，无法在实际使用时得到。'%x['total_over_baseline'])
 if (lab/'N01_numbers.json').exists():
  num=read('N01_numbers.json')
  w=[]
  for key in ('v51','base','r02','R03_E0_1280','R03_E1_1280','R03_F0_1280'):
   z=num['models'][key];v=z['all']['pairs']
   assert z['all']['n']==20 and sum(z['status'].values())==160
   w.append([names.get(key,key.replace('R03_','').replace('_1280',''))]+[int(v[t+'_both_ok_exact']) for t in ('solo','order','repeat','silence')]+[int(v['order_both_ok_units_exact']),int(z['status'].get('cap',0))])
  push('数字与先后关系 · 20 对',['系统','分开说','交换顺序','真实重复','中间留白','顺序和单位','触顶次数'],w,'每对都换两个方向，两个方向的数值和次序全部匹配才算一对。最后一列是每版 160 次批量请求里碰到生成上限的次数。使用完整开发音频拼接，未覆盖自然改口。推理配置也有差异。')
 if (lab/'N02_spikes.json').exists():
  num=read('N02_spikes.json')
  v=[]
  for tag,z in num['models'].items():
   assert re.fullmatch('[a-zA-Z0-9_@]+',tag)
   a=z['attempts']
   v.append([names.get(tag,tag),len(a),round(max(x['elapsed'] for x in a),2),sum(x['elapsed']>=2 for x in a),sum(x['first']['status']!='ok' for x in a)])
  push('特定重复组合 · 单请求复测',['系统','请求次数','最慢（秒）','≥2 秒','异常返回'],v,'专门重跑出现过上限的两组和各自对照，含重复调用。统计常驻首轮实际耗时。不能用来估计自然录音中慢例的比例。')
 stamp=datetime.datetime.now().strftime('%m-%d %H:%M')
 title='查看本轮实测对比　·　'+('开发录音、' if dev else '')+'位置与重复、数字、搜索　'+stamp
 text=(HERE/'shell.html').read_text(encoding='utf8').replace('{{body}}',''.join(rows)).replace('{{title}}',h(title))
 f=HERE/'index.html';tmp=f.with_suffix('.part')
 tmp.write_text(text,encoding='utf8');os.replace(tmp,f)
 print('[PUBLISHED]',stamp,len(rows))
if __name__=='__main__':main()
