import html,json,os,sys,time,subprocess,shutil,threading
from pathlib import Path as P
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
os.environ['TZ']='Asia/Shanghai';time.tzset()
S=P('state')
stages='环境检查 数据核查 基线 试验 正式训练 评估 交付'.split()
def read(p,default=None):
 try:return json.loads(P(p).read_text())
 except:return default or {}
def rows(path):
 if not path.exists():return []
 out=[]
 for line in path.read_text().splitlines():
  try:out.append(json.loads(line))
  except:pass
 return out
def stamp(t):return time.strftime('%m-%d %H:%M:%S',time.localtime(t))
def fmt(t):return '%02d:%02d:%02d'%(t//3600,t//60%60,t%60)
def e(t):return html.escape(str(t))
def log(p,d):
 with p.open('a') as f: print(json.dumps(d,ensure_ascii=False),file=f)
def monitor():
 while True:
  try:
   gpu,mem=map(int,subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used','--format=csv,noheader,nounits'],timeout=6).decode().strip().split(','))
   log(S/'device.jsonl',dict(ts=time.time(),gpu=gpu,mem=mem,disk=round(shutil.disk_usage('.').free/2**30,2)))
  except Exception:pass
  time.sleep(12)
def plot(data,key,title):
 vals=[x[key] for x in data if isinstance(x.get(key),(int,float))]
 if not vals:return '<article>'+title+'<p>待采集</p></article>'
 a,b=min(vals),max(vals);n=len(vals)
 points=' '.join('%.2f,%.2f'%(3+274*i/max(n-1,1),62-54*(v-a)/(b-a or 1)) for i,v in enumerate(vals) if i%max(1,n//400)==0 or i==n-1)
 return '<article>%s　<b>%.4g</b><svg viewBox="0 0 280 70"><polyline fill="none" stroke="#008573" stroke-width="2" points="%s"/></svg><small>%.3g 至 %.3g · %s 次</small></article>'%(title,vals[-1],points,a,b,n)
def snapshot():
 now=time.time();c=read(S/'phase.json');device=rows(S/'device.jsonl');g=device[-1] if device else {}
 metrics=rows(P('runs')/c.get('run','none')/'metrics.jsonl');m=metrics[-1] if metrics else {}
 h=read(S/'progress.json')
 if h.get('run')!=c.get('run'):h={}
 if m.get('ts',0)>h.get('ts',0):h=m
 last=max(h.get('ts',0),c['ts'])
 status=h.get('status',c['status'])
 if c.get('pidfile'):
  try:
   pid=int(P(c['pidfile']).read_text().strip())
   if P('/proc/%d'%pid).exists():
    last=now
    if now-P(c['watch']).stat().st_mtime>360:status='等待 · 日志未更新'
   else:status='等待 · 进程退出，待核查'
  except:pass
 if (now-last>100 and status in ['运行','评估']) or now-g.get('ts',0)>75:status='状态过期'
 done,total=h.get('step',0),h.get('total',0)
 progress='%s / %s'%(done,total) if total else ('已完成 %s'%done if done else c['count'])
 eta=h.get('eta')
 if eta==None and len(metrics)>=3:
  r=metrics[-30:][0]
  if done>r['step']:eta=(total-done)*(last-r['ts'])/(done-r['step'])
 eta=fmt(max(0,int(eta))) if eta!=None else '采集中'
 head='''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="refresh" content="15"><title>天台话识别 · R01</title>
<style>body{font:15px/1.65 system-ui,"Microsoft Yahei";color:#102f42;background:#eef4f6;margin:auto;max-width:1120px;padding:3%}header{background:#0b3443;border-radius:18px;padding:22px 28px;color:white}h1{font-size:26px;margin:6px 0}h2{font-size:19px;margin:26px 0 10px}b{color:#007466}header b{color:#62e5cc}strong{color:#ffbb7a}small{opacity:.78}article,.panel{padding:14px 18px;border-radius:12px;background:white;overflow:auto}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(245px,1fr));gap:10px}table{border-collapse:collapse;white-space:nowrap;width:100%;text-align:left;font-size:14px}td,th{padding:8px;border-bottom:1px solid #e5eef1}svg{width:100%;display:block}nav{padding:16px 0 0;color:#617785}nav b{border-bottom:3px solid}</style>'''
 page=head+'<header>天台话识别与普通话转译　 /　 R01　 ·　只读　 ·　15 秒刷新<h1>'+e(stages[c['stage']])+'　'+('<b>' if status in ['运行','评估','完成'] else '<strong>')+e(status)+'</b></strong></h1>'+e(c['task'])+'　 ·　'+e(progress)+'<br>下一步　'+e(c['next'])+'<br>阻塞与异常　'+e(h.get('issue') or c['issue'])+'<p><small>累计 '+fmt(int(now-c['start']))+'　 本阶段预计剩余 '+eta+'　 任务心跳 '+stamp(last)+'　 采集 '+stamp(g.get('ts',0))+'</small></p></header>'
 page+='<nav>'+'　 →　 '.join(('<b>'+s+'</b>' if c['stage']==i else s) for i,s in enumerate(stages))+'</nav>'
 page+='<h2>模型对比</h2><div class="panel"><table><tr><th>版本</th>'+''.join('<th>'+s+'</th>' for s in ['信息遗漏 ↓','整句遗漏 ↓','误译 ↓','无依据新增 ↓','土话准确 ↑','来源 / 样本数 / 时间'])+'</tr>'
 for r in c.get('compare',[['原版 V5.1'],['当前'],['验证最优'],['相对原版变化']]):
  page+='<tr>'+''.join('<td>'+e(v)+'</td>' for v in r+['待评估']*(7-len(r)))+'</tr>'
 page+='</table>'+e(c.get('summary','尚无经核实的语义真值，自动诊断单独列出。'))+'</div>'
 page+='<h2>训练与资源　<small>磁盘可用 %s GiB　最近检查点 %s</small></h2><div class="grid">'%(g.get('disk','—'),e(next((q['checkpoint'] for q in reversed(metrics) if q.get('checkpoint')),'暂无')))
 for k,title in zip('loss val_loss lr sps gpu mem'.split(),['训练损失','验证损失','学习率','吞吐 · 样本/秒','GPU · %','显存 · MiB']):
  page+=plot(device if k in ['gpu','mem'] else metrics,k,title)
 page+='</div><h2>协作与记录</h2><div class="panel">'+ '<br>'.join(map(e,c['team']))+'<hr>'
 for a in reversed(rows(S/'events.jsonl')[-15:]):page+=stamp(a['ts'])+'　'+e(a['task'])+'<br>'
 return (page+'</div></html>').encode()
class Web(BaseHTTPRequestHandler):
 def do_GET(self):
  if self.path!='/':return self.send_error(404)
  body=snapshot();self.send_response(200);self.send_header('Content-Type','text/html; charset=utf-8');self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
 def log_message(self,*args):pass
if __name__=='__main__':
 if sys.argv[1:]:
  d=read(sys.argv[1]);d.update(ts=time.time())
  d['start']=read(S/'phase.json').get('start',P('state/setup.pid').stat().st_mtime)
  p=S/'phase.tmp';p.write_text(json.dumps(d,ensure_ascii=False));p.replace(S/'phase.json');log(S/'events.jsonl',d)
 else:
  server=ThreadingHTTPServer(('127.0.0.1',6006),Web)
  threading.Thread(target=monitor,daemon=True).start();server.serve_forever()