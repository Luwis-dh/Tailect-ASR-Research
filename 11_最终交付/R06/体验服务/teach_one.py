"""Personal on-demand experiment. Uses the same private project transport as compare.py."""
import sys,os,re,json,tempfile,base64,datetime,secrets,html,webbrowser
from pathlib import Path
from compare import decode,ad,HOST,BASE,ARCHIVE,sha,UserError
def run(support,word,question,progress=print,context=False):
 if not word.isalnum() or len(word)>8:raise ValueError('标准写法需为 1 到 8 个汉字或字母、数字，不含标点。')
 with tempfile.TemporaryDirectory(prefix='teach6-') as tmp:
  d=Path(tmp);x=d/'support.wav';y=d/'query.wav'
  progress('在本机检查两段声音')
  if not .2<=decode(Path(support),x)<=10:raise ValueError('词音总长应在 0.2 到 10 秒。')
  if not .1<=decode(Path(question),y)<=180:raise ValueError('请用 0.1 到 180 秒的测试音频。')
  import time
  for n in range(3):
   try:
    target=ad('run','hostname && pwd').strip().splitlines()
    break
   except UserError:
    if n==2:raise UserError('尚未发送录音，项目连接检查失败。请核对实例状态。')
    progress('未发送录音，正在重试项目连接');time.sleep(2+n)
  if target!=[HOST.encode(),BASE.encode()]:raise UserError('项目实例不匹配。')
  uid=secrets.token_hex(16);q='R06/io/learn_'+uid
  print('远端本次临时目录',q,flush=True)
  cmd=f"""set -eo pipefail
umask 077
test "$(hostname)" = "{HOST}"
test "$(pwd)" = "{BASE}"
source env.sh
d={q}
mkdir -- "$d"
clean_wordtrial() {{
 for name in support.wav query.wav output.json private.pt; do unlink "$d/$name" 2>/dev/null || :; done
 rmdir -- "$d" || echo UNCLEAN
}}
trap clean_wordtrial EXIT
"""
  for a in [x,y]:
   v=a.read_bytes()
   cmd+=f"""base64 -d > "$d/{a.name}" <<'PAYLOAD6'
{base64.encodebytes(v).decode()}PAYLOAD6
echo '{sha(v)}  {q}/{a.name}' | sha256sum -c - >/dev/null
"""
  runner='prompttrial6' if context else 'wordtrial6'
  cmd+=f"""echo R06STAGE gpu
python -B R06/{runner}.py "$d" '{base64.b64encode(word.encode()).decode()}' </dev/null >/dev/null || {{ echo R06FAIL gpu; exit 1; }}
echo RESULT6 $(sha256sum "$d/output.json" | cut -c1-64)
base64 -w 0 "$d/output.json"
echo
echo END6
"""
  f=d/'transport.sh';f.write_bytes(cmd.encode('ascii'))
  progress('上传两段声音至当前项目 AutoDL 实例')
  reply=ad('script',f.as_posix(),stage=lambda s:progress('排队或训练中，原版模型保持不变'))
  m=re.search(rb'RESULT6 ([a-f0-9]{64})\s+([A-Za-z0-9+/=]+)\s+END6',reply)
  if not m or b'UNCLEAN' in reply:raise UserError('回传或远端清理异常，请检查窗口里的临时目录。')
  z=base64.b64decode(m[2],validate=True)
  if sha(z)!=m[1].decode():raise UserError('回传校验未通过。')
  r=json.loads(z)
  if 'rejected' in r:raise UserError('未登记。请只录一遍清楚的词音，有效发音 0.2 到 1.25 秒。模型提示 '+r['rejected'])
  blob=base64.b64decode(r.pop('blob',''),validate=True)
  if (not context and sha(blob)!=r['sha']) or bool(r.get('context'))!=context or r['word']!=word:raise UserError('结果与请求不符。')
  r.update(support_sha=sha(x.read_bytes()),test_sha=sha(y.read_bytes()))
  dest=ARCHIVE/'试教'/((datetime.datetime.now().strftime('%Y%m%d_%H%M%S_'))+uid[:8])
  dest.mkdir(parents=True,exist_ok=False)
  if blob:(dest/'extra.pt').write_bytes(blob)
  for v in (x,y):(dest/v.name).write_bytes(v.read_bytes())
  (dest/'trial.json').write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf-8')
  render(dest,r)
  return dest/'回听.html'
def render(dest,r):
 esc=html.escape;word=esc(r['word'])
 a,b=r['train']['crop_samples'];backs=[r['original'],r['registered']]
 if len(backs[0]['segments'])!=len(backs[1]['segments']):raise ValueError('分段不一致')
 parts=[]
 if r.get('context'):
  old='V5.1 单遍'
  note='用一条参考声音和指定词义临时引导解码。未更新底座权重。即使没说该词，仍可能被错误诱导。'
 else:
  old='原版 R06'
  note='为这次测试训练了 24 步，增量文件 extra.pt 保存在同目录。'
 for x,y in zip(*(v['segments'] for v in backs)):
  t,u=x['start'],x['end']
  parts.append(f"""<section><button onclick="clip({float(t)},{float(u)})">▶ {t:.1f} 至 {u:.1f} 秒</button>
  <details><summary>核对试教前后</summary><div class="two"><div><small>{old}</small><p>{esc(x['hyp'])}</p></div>
  <div><small>本次试教</small><p>{esc(y['hyp'])}</p></div></div></details></section>""")
 result='逐字相同' if backs[0]['text']==backs[1]['text'] else '两稿有差异'
 if not all(z['complete'] for z in backs):result+=' · 存在未完成的片段'
 identical='注意，两份录音相同，只能检验原声记忆。' if r['support_sha']==r['test_sha'] else ''
 page=f"""<!doctype html><html lang=zh-CN><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1"><title>试教 · {word}</title>
<style>body{{background:#eef4f1;color:#182f33;max-width:830px;margin:4vh auto;padding:16px;font:17px/1.7 'Microsoft YaHei',sans-serif}}section,header{{background:white;border:1px solid #d4e2dd;border-radius:16px;padding:20px 24px;margin-bottom:16px}}.two{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,285px),1fr));gap:16px}}small,summary{{color:#176861;font-weight:600}}button{{border:0;background:#144943;color:white;padding:9px 14px;border-radius:8px;font:inherit}}summary,button{{cursor:pointer}}audio{{width:100%}}p{{margin:6px 0 14px;overflow-wrap:anywhere}}h1{{margin:4px 0}}details{{margin-top:12px}}</style>
<small>天台话 · R06 单词试教</small><h1>{word} ｜ {result}</h1>
<p>{identical}先听录音，再揭晓两版。请留意意思、否定和目标词前后的词有没有一起变对。</p>
<header><div class=two><div><small>唯一词音 · 选用 {a/16000:.2f} 至 {b/16000:.2f} 秒</small><audio controls src="support.wav"></audio></div><div><small>测试录音</small><audio id=q controls src="query.wav"></audio></div></div></header>
{''.join(parts)}
<p>{note}原版和正式对比台保持原样。后端共 {float(r['elapsed']):.1f} 秒。录音和两版全文保存在本机同一目录，请勿转发。</p>
<script>const p=document.querySelector('#q');let end=Infinity;function clip(a,b){{p.currentTime=a;end=b;p.play()}}p.ontimeupdate=()=>{{if(p.currentTime>=end){{p.pause();end=Infinity}}}}</script></html>"""
 (dest/'回听.html').write_text(page,encoding='utf-8')
def gui():
 import tkinter as tk
 from tkinter import filedialog,messagebox,ttk
 import threading,queue
 root=tk.Tk();root.title('天台话 · R06 单词试教');root.geometry('700x545');root.minsize(660,530);root.configure(bg='#eff5f2')
 style=ttk.Style();style.configure('TButton',font=('Microsoft YaHei',10),padding=7)
 def label(t,size=10):tk.Label(root,text=t,font=('Microsoft YaHei',size),bg='#eff5f2',fg='#144943',justify='left',anchor='w').pack(fill='x',padx=24,pady=5)
 label('教一个词，再换一句试听',17)
 label('仅使用已获许可的录音。开始后会把词音、标准写法和测试录音传到项目 AutoDL。\n结果和声音留在本机，不改正式模型。')
 mode=tk.IntVar(value=1)
 for choice,text in [(1,'句中试教 · 单遍 V5.1 临时读取词音和词义，适合测试新句'),(0,'原声注册 · 在 R06 上单独训练 6,144 个参数，适合复测短词')]:
  tk.Radiobutton(root,variable=mode,value=choice,text=text,bg='#eff5f2',fg='#144943',font=('Microsoft YaHei',10)).pack(anchor='w',padx=24,pady=3)
 values=[tk.StringVar() for i in range(3)]
 def choose(v):
  a=filedialog.askopenfilename(title='选择音频')
  if a:v.set(a)
 for i,t in enumerate(['录一遍词音','标准写法','换一句测试']):
  bar=tk.Frame(root,bg='#eff5f2');bar.pack(fill='x',padx=24,pady=6)
  tk.Label(bar,text=t,width=12,anchor='w',bg='#eff5f2',font=('Microsoft YaHei',10)).pack(side='left')
  tk.Entry(bar,textvariable=values[i],font=('Microsoft YaHei',11),relief='flat').pack(side='left',expand=True,fill='x',ipady=6)
  if i!=1:ttk.Button(bar,text='选择文件',command=lambda j=i:choose(values[j])).pack(side='left',padx=(8,0))
 label('词音总长 0.2 到 10 秒，发音本身 0.2 到 1.25 秒。测试最长 3 分钟。')
 q=queue.Queue();status=tk.StringVar(value='建议使用另一位天台人的新句子。')
 def start():
  args=[v.get().strip() for v in values];use_context=bool(mode.get())
  if not all(args):messagebox.showwarning('未填完整','请选好两份录音并输入词义。');return
  def job():
   try:q.put(('done',run(*args,progress=lambda s:q.put(('msg',s)),context=use_context)))
   except Exception as exc:q.put(('error',str(exc)))
  go.state(['disabled']);threading.Thread(target=job).start()
 def poll():
  while not q.empty():
   k,z=q.get()
   if k=='msg':status.set(z);continue
   go.state(['!disabled'])
   if k=='error':status.set('未完成，正式模型保持原样。');messagebox.showerror('试教未完成',z)
   else:status.set('已完成，回听页保存在本机的 R06 试教目录。');webbrowser.open(z.as_uri())
  root.after(200,poll)
 go=ttk.Button(root,text='上传试教并生成回听页',command=start);go.pack(pady=10)
 tk.Label(root,textvariable=status,bg='#eff5f2',fg='#176861',font=('Microsoft YaHei',10)).pack()
 poll();root.mainloop()
if __name__=='__main__':
 if len(sys.argv)==5 and sys.argv[1]=='--context':print(run(*sys.argv[2:],context=True))
 elif len(sys.argv)==4:print(run(*sys.argv[1:]))
 else:gui()
