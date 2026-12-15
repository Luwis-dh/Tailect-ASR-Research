"""Single-file offline board. Only aggregate tables and pre-rendered histories. No links, external scripts or audio."""
import json,re,html,datetime,hashlib,sys,urllib.request
from pathlib import Path as P
HERE=P(__file__).resolve().parent
def digest(b):return hashlib.sha256(b).hexdigest()
def read_origin(port):
 u='http://127.0.0.1:%d/'%port
 client=urllib.request.build_opener(urllib.request.ProxyHandler({}))
 with client.open(u,timeout=10)as resp:
  assert resp.url==u and resp.status==200
  return resp.read().decode('utf8')
def main(tag):
 assert __debug__ and re.fullmatch('[A-Za-z0-9_]+',tag)
 status=read_origin(6006)
 home=read_origin(6016)
 assert 'content="15"' in status and 'R03' in status and '<svg' in status
 assert 'setInterval(sync,15000)' in home and 'id="content"' in home
 docs=home.split('<div id="content">',1)[1].split('</div></details>',1)[0]
 assert '<article>'in docs and '<table>' in docs
 now=datetime.datetime.now().astimezone().isoformat(timespec='seconds')
 frozen=status.replace('<meta http-equiv="refresh" content="15">','').replace('15 秒刷新','静态归档')
 css="""<style>.r3snap{padding:18px 22px;margin:0 auto 18px;background:#f5f9fb;color:#153e43;font:16px/1.7 'Microsoft YaHei',sans-serif}.r3snap article{overflow-x:auto;margin-bottom:26px}.r3snap small{color:#344e53}.r3snap table{width:100%;white-space:nowrap;border-collapse:collapse}.r3snap td,.r3snap th{padding:7px 12px;text-align:right;border-bottom:1px solid #cbdbdf}.r3snap td:first-child,.r3snap th:first-child{text-align:left}.r3snap thead{background:#174c55;color:white}.r3snap summary{cursor:pointer;font-weight:600;color:#07574b}</style>"""
 frozen=frozen.replace('</style>','</style>'+css+'<section class="r3snap"><strong>天台话听译 R03　离线快照</strong>　'+html.escape(now)+'<br>资源、作业、连接和运行时间为保存当时状态。此页不发请求，不存放录音或投票。</section>',1)
 frozen=frozen.replace('</html>','<section class="r3snap"><h2>实测对照和开发证据</h2>'+docs+'</section></html>')
 assert not re.search(r'<(?:script|iframe|audio|video|form|input|button|img|link)\b|\b(?:href|src)=|(?:https?:)?//127\.0\.0|http-equiv=|url\s*\(|<meta[^>]*refresh|/root/|@gmail|\.wav|\b1[3-9][0-9]{9}\b',frozen,re.I)
 body=frozen.encode()
 f=HERE/('R03_'+tag+'_离线摘要.html')
 with f.open('xb')as g:g.write(body)
 info=dict(time=now,bytes=len(body),file=f.name,sha256=digest(f.read_bytes()),tables=docs.count('<table>'),plots=status.count('<svg'),server=digest(status.encode()),aggregate=digest(home.encode()))
 with f.with_suffix('.json').open('x',encoding='utf8')as g:json.dump(info,g,ensure_ascii=False,indent=2)
 print('[OFFLINE]',info['bytes'],info['sha256'],info['tables'],info['plots'])
if __name__=='__main__':main(sys.argv[1])
