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
 dev=[];details=[]
 for tag in ('E0','E1','F0','E2','E3','E4','F1','EP0','EP1','EP2','E5','EC0','EC1','E6','F2'):
  path=lab/(tag+'_dev.json')
  if not path.exists():continue
  q=read(path.name)['models']
  if not dev:
   dev.extend((names[k],q[k]['overall'])for k in ('v51','r02','base'))
  dev.append((tag,q['new']['overall']))
  if not details:
   details.extend((names[k],q[k]['subsets'])for k in ('v51','r02','base'))
  details.append((tag,q['new']['subsets']))
 for fname,labels in [('Controls_dev.json',{'new':'V5.1 同流程','bcontrol':'原始千问同流程'}),('RServe_dev.json',{'new':'F0 新流程'})]:
  if (lab/fname).is_file():
   q=read(fname)['models']
   for k,desc in labels.items():
    if k not in q:continue
    dev.append((desc,q[k]['overall']))
    details.append((desc,q[k]['subsets']))
 if dev:
  metrics=[]
  for tag,z in dev:
   c=z['counts'];assert c['n']==487
   metrics.append([tag]+[int(c[k]) for k in ('errors','delete','insert','drop6','neg_miss','neg_extra','number_miss','number_extra','failed')])
  push('完整开发录音 · 487 条',['系统','总字差','删除字','插入字','连删 ≥6','漏否定','多否定','漏数字','多数字','异常'],metrics,'均为自动对稿计数，越低越好。连删按录音计，否定和数字按出现次数计。原稿与实际说法可能不同。')
  labels={'magic':'组织朗读','luyin':'录音稿','audio/110_audio':'通话','yubao_sentence':'语保句','scene':'情景','douyin':'短视频','ttrjs':'节目'}
  fields=[('source/'+k,label)for k,label in labels.items()if 'source/'+k in details[0][1]]
  tbl=[]
  for tag,v in details:
   vals=[]
   for k,_ in fields:
    c=v[k]['counts']
    assert c['n']==details[0][1][k]['counts']['n']
    vals.append('%.1f / %d'%(100*c['errors']/max(c['chars'],1),c['delete']))
   tbl.append([tag]+vals)
  push('各来源表现 · 字差率 % / 删除字数',['系统']+[v+' '+str(details[0][1][k]['counts']['n'])+' 条'for k,v in fields],tbl,'分来源核对原稿。录音稿有部分参考疑似被截短，译出真实下半句可能增加字差。语保句和情景仅表示数据来源。')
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
 if (lab/'N03_spikes.json').exists():
  v=[]
  for tag,z in read('N03_spikes.json')['models'].items():
   assert re.fullmatch('[a-zA-Z0-9_@]+',tag)
   for how,m in [('旧',num['models'][tag]),('新',z)]:
    a=[x for x in m['attempts'] if x['key']=='n015_aba']
    assert len(a)==3
    v.append([tag.split('@')[0]+' · '+how,' / '.join('%.2f'%x['elapsed'] for x in a),sum(x['first']['exact'] for x in a),sum(x['first']['all_units_and_values_exact'] for x in a)])
  push('一次复读故障 · 相同录音重复测三次',['版本','每次耗时（秒）','四个数顺序正确','连单位也正确'],v,'13.86 秒开发组合。新流程提前发现复读后，沿静音分段重新听完，计时已含复听。三次测量都来自同一个例子。')
 tbl=[]
 for name in ('r02','E2','E3','EC0','EC1'):
  if not (lab/('St_'+name+'.json')).is_file():continue
  src=read('St_'+name+'.json')
  def z(k,m='changed'):return int(src['paired'][k]['all'][m])
  assert int(src['paired']['shift_to_p235']['all']['n'])==447
  tbl.append([names.get(name,name),z('whole_to_repeat'),z('whole_to_repack'),z('shift_to_p235'),z('shift_to_p235','d4plus'),z('shift_to_p235','critical_changed'),z('shift_to_p235','better'),z('shift_to_p235','worse')])
 if tbl:
  push('同一句话挪动 5 毫秒 · 447 条',['版本','原样重跑变动','重新组批变动','挪动后变动','差至少四字','关键线索变','对稿更好','对稿更差'],tbl,'前留白从 230 到 235 毫秒，同时后留白从 110 到 105 毫秒，原声完整、时长相同。关键线索包括否定、数字、改口和约数等自动判断。文字变动不一定改变原意。')
 if (lab/'N05_numbers.json').exists():
  num=read('N05_numbers.json')
  tbl=[]
  for key,name in [('vcontrol','V5.1'),('bcontrol','原始千问'),('R03_E3_1280','E3'),('R03_E4_4000','E4'),('R03_F1_4000','F1')]:
   z=num['models'][key];v=z['all']['pairs']
   assert z['all']['n']==20 and sum(z['status'].values())==160
   tbl.append([name]+[int(v[t+'_both_ok_exact'])for t in ('solo','order','repeat','silence')]+[int(v['order_both_ok_units_exact']),len(z['first_stop'])])
  push('相同推理保护 · 数字与先后关系 · 20 对',['版本','分开说','交换顺序','真实重复','中间留白','顺序和单位','首轮触发保护'],tbl,'与上方早期数字试验使用同一组开发录音。各版现在共用同一推理流程。前五列要求交换次序的两个方向同时匹配。最后一列单列每版 160 次里首轮触发保护的请求，最终都已返回。')
 if (lab/'R03_retention.json').is_file():
  vals=[]
  for k,x in read('R03_retention.json')['models'].items():
   assert re.fullmatch('[A-Za-z0-9_]+',k)
   z=x['metrics'];t=[{'vcontrol':'V5.1','bcontrol':'原始千问'}.get(k,k.replace('R03_',''))]
   for w in ('solo_support','end_to_end.mid','end_to_end.pause','end_to_end.twice','end_to_end.edge'):
    metric=z['ref.'+w]
    assert metric['n']==24;t.append(int(metric['sum']))
   vals.append(t)
  push('相同推理保护 · 位置与保留 · 24 组',['版本','单独说','句中','长停顿','至少两遍','边界试验'],vals,'数字为同组自动文字线索保留数。使用完整录音拼接而成，不能直接推断自然对话。')
 for file in ('N06_numbers.json','N08_numbers.json'):
  if not (lab/file).exists():continue
  trial=read(file)
  tbl=[]
  for key,z in trial['models'].items():
   assert re.fullmatch('[a-zA-Z0-9_@]+',key)
   v=z['all']['pairs']
   assert z['all']['n']==20 and sum(z['status'].values())==160
   tbl.append([key.replace('R03_','')]+[int(v[t+'_both_ok_exact'])for t in ('solo','order','repeat','silence')]+[int(v['order_both_ok_units_exact']),len(z['first_stop'])])
  push(file[:3]+' · 数字与先后关系 · 20 对',['版本','分开说','交换顺序','真实重复','留空','顺序含单位','首轮中止数'],tbl,'同组开发压力材料重用，各列按两种顺序都通过计。首轮中止另计次数，复查后可能恢复。')
 for file in ('R04_retention.json','R05_retention.json'):
  if not (lab/file).exists():continue
  trial=read(file)
  tbl=[]
  for key,z in trial['models'].items():
   assert re.fullmatch('[a-zA-Z0-9_@]+',key)
   v=z['metrics']
   tbl.append([key.replace('R03_','')]+[int(v['ref.'+t]['sum'])for t in ('solo_support','end_to_end.mid','end_to_end.pause','end_to_end.twice','end_to_end.edge')])
  push(file[:3]+' · 位置与重复 · 24 组',['版本','单说','句中','停顿','真实重复','边界'],tbl,'由完整开发录音组合，按参考字面自动判定。每轮重复同组，不合并样本量。')
 for filename in ('N07_spikes.json','N09_spikes.json'):
  if not (lab/filename).exists():continue
  tbl=[]
  for tag,z in read(filename)['models'].items():
   assert re.fullmatch('[a-zA-Z0-9_@]+',tag)
   q=z['attempts']
   assert len(q)==20
   row=[{'vcontrol':'V5.1 同流程','base':'原始千问','v51':'V5.1','r02':'R02'}.get(tag,tag.split('@')[0])]
   for hkey in ('n014_aba','n015_aba'):
    trials=[v for v in q if v['key']==hkey]
    assert len(trials)==3
    row.extend([' / '.join('%.2f'%v['elapsed']for v in trials),str(sum(v['first']['all_units_and_values_exact']for v in trials))+'/3'])
   row.extend([sum(any(t.get('first_stop') for t in v['trace'])for v in q),sum(v['first']['status']!='ok' for v in q)])
   tbl.append(row)
  push(filename[:3]+' · 两个已知困难组合，各三次单条',['系统','13.02 秒 · 等待秒数','含单位全对','13.86 秒 · 等待秒数','含单位全对','20 次中首轮中止','最终非正常'],tbl,'含自动复查，常驻模型。两组使用完整开发录音组合，同一条重复测量，不代表自然长录音或现场概率。')
 for rn in (1,2,3):
  f='Single'+str(rn)+'.json'
  if not (lab/f).exists():continue
  tbl=[]
  for tag,z in read(f)['systems'].items():
   assert tag in ('EC0','E3','E5','F1','F2') and z['n']==487
   tbl.append([tag]+['%.3f'%z[key] for key in ('median','p95','p99','maximum')]+[z[k]for k in ('over5','first_stop','check_incomplete')])
  push('同录音轮换单请求 · 第 '+str(rn)+' 轮',['系统','中位秒','P95','P99','最慢秒','至少 5 秒','首轮中止','复核未完'],tbl,'每版 487 次，模型常驻显存，计入复听。单版部署需要的资源与此不同。')
 prefix=[]
 tailrows=rows[:]
 rows.clear()
 terms={'vcontrol':'V5.1 同流程','bcontrol':'原始千问同流程','r02':'R02','base':'原始千问','v51':'V5.1'}
 for scope,label,expect in [('lock','最终确认 · 原验证留出',4284),('dev2','选型 · 原验证留出',1428)]:
  d=lab/('blind_'+scope)
  if not (d/'complete.json').is_file():continue
  assert (d/'heard_summary.json').is_file() and (d/'report.json').is_file()
  view=json.loads((d/'slices.json').read_bytes())
  summary=json.loads((d/'complete.json').read_bytes())
  table=[];time_rows=[]
  if scope=='lock':
   freeze=json.loads((d/'R03_frozen.json').read_bytes())
   name,step=freeze['manifest']['new']['spec']
   assert re.fullmatch('R03_[EF][A-Za-z0-9]+',name) and str(step).isdigit()
   terms['new']=name[4:]+' · '+str(step)
  assert view['batch']['n']==expect
  for tag in view['inputs']['tags']:
   assert re.fullmatch('[A-Za-z0-9_]+',tag)
   c=view['batch']['models'][tag]['counts']
   nums=[c[k] for k in ('errors','delete','insert','drop6','neg_miss','number_miss','fact_miss')]
   table.append([terms.get(tag,tag)]+nums+[summary['batch'][tag]['counts']['incomplete']])
   v=view['timing']['single'][tag]['all']
   time_rows.append([terms.get(tag,tag),v['n'],v['measured']]+['未知' if v['seconds'][k] is None else '%.3f'%v['seconds'][k]for k in ('p50','p95','p99','max')]+[summary['single'][tag]['counts']['incomplete']])
  if scope=='lock':
   assert name=='R03_F1' and int(step)==4000 and {x[0]:x[2] for x in table}.items()>={('F1 · 4000',3412),('V5.1',3568),('原始千问',4209)}
   push('保留旧版，F1 作为第二稿',['本轮观察','结果','使用建议'],[
    ['确认集 4,284 条','对稿少删 156 字，删字率差 −0.204 个百分点，95% 区间 −0.349 至 −0.059','朗读占稿字 93.4%。七来源等权后反向 +0.749 个百分点，区间跨零'],
    ['至少连续漏六字','新旧各 12 条，双方各有 4 条单边长删','即使没有提示，也要核对否定、单位和改口'],
    ['短土话 53 条','V5.1 删 5 字，F1 删 9 字，全组仅 72 稿字','两版都可能错，试听时可以选都不准或跳过'],
    ['异常慢例 4.8 秒','开发单条旧版 11.967 秒触顶，旧权重加保护 0.788 秒，F1 0.347 秒','确认的 108 条单请求里，F1 最慢 1.825 秒，反慢于旧版 1.284 秒'],
    ['33.18 秒长验证','F1 已加载时 1.966 秒，冷启动 19.530 秒','前 17.54 秒内部复听冲突。完成后仍需回听']
   ],'稿面统计包含自动复查，无法代替天台话母语者听核。模型听辨只在 34 条中的 1 条给出不同判断，没有证明语义全面改善。')
   assert read('ED01.json')['long']['alerts']==2 and read('GC01.json')['runtime_pass']
   assert read('Delay.json')['models']['F1']['repeat']['delay']['scores']['units']==17
   push('实际使用 · 耗时包含哪些环节',['使用情形','实测','需要留意'],[
     ['F1 常驻 · 108 次','中位 0.251 秒，P99 1.733 秒，最慢 2.083 秒','坏文件后的第一条需重载，16.325 秒'],
     ['双稿 · 33.18 秒长验证','顺序冷启动合计 37.426 秒','两版对开头 17.54 秒均有内部冲突，已进入回听清单'],
     ['F1 · 多段拼合','约 153 至 181 秒输入，约 15 至 16 秒处理','末段、短插话和数值仍有丢失'],
     ['合成真重复 · 32 组','F1 数值连单位全对 13 组，延迟停止实验 17 组','仅在机械重放上有改善，未更改交付阈值']
   ],'交付清单已校验。听辨入口的「交付实听 · 五句分歧」共约 29 秒，可随时跳过。反馈只在本机保存。')
  push(label+' · '+str(expect)+' 条',['系统','总字差','删除','插入','长删条数','漏否定','漏数值','漏带单位','未完整'],table,'长删指连续删除至少六字，标记和稿件都可能有偏差。未完整按可见片段复算，覆盖复听未完成。历史模型是否见过这些材料未知。')
  push(label+' · 单请求秒数',['系统','条数','有计时','中位','P95','P99','最慢','未完整'],time_rows,'同一批另测单请求。含录音读取及模型内部复听，不含权重加载与外部监督进程。')
 if (lab/'Six1.json').exists():
  t=[]
  for k,z in read('Six1.json')['systems'].items():
   assert k in {'vcontrol','base','v51','F1','EC0','E3'}
   t.append([terms.get(k,k)]+['%.3f'%z[q]for q in ('median','p95','p99','maximum')]+[z['over5'],z['check_incomplete']])
  push('六版逐条轮换 · 含文件读取',['系统','中位秒','P95','P99','最慢秒','至少 5 秒','复核未完'],t,'487 条已使用开发录音，各版在同一卡上轮换顺序，模型已加载。')
 rows.extend(tailrows)
 stamp=datetime.datetime.now().strftime('%m-%d %H:%M')
 title='R03 确认结果　·　保留 V5.1，F1 供对照　·　展开查看　'+stamp+' 更新'
 text=(HERE/'shell.html').read_text(encoding='utf8').replace('{{body}}',''.join(rows)).replace('{{title}}',h(title))
 text=text.replace('href="/listen">试听原音并对比　→','href="/listen#z_live5">试听五句分歧　→').replace('有空时听一条，比较两份普通话译文。可以跳过。','比较旧权重保护版和 F1 的真实译文。听一条就好，可以跳过。')
 f=HERE/'index.html';tmp=f.with_suffix('.part')
 tmp.write_text(text,encoding='utf8');os.replace(tmp,f)
 print('[PUBLISHED]',stamp,len(rows))
if __name__=='__main__':main()
