"""Synthetic audio only. No upload or backend."""
from pathlib import Path
import tempfile,wave,json
import listen
from unittest.mock import patch
from contextlib import ExitStack
from playwright.sync_api import sync_playwright
def fake(wav,**kw):
 assert kw['span']==[1.2,1.9]
 return json.dumps(dict(complete=True,text='测试',segments=[dict(start=0,end=1,hyp='测试',notes=[])])).encode()
def tone(p,n):
 with wave.open(str(p),'wb') as f:
  f.setparams((1,2,16000,0,'NONE','NONE'));f.writeframes(b'\x50\x00'*16000*n)
with tempfile.TemporaryDirectory() as t,patch.object(listen,'exchange',fake):
 d=Path(t);q=d/'q.wav';a=d/'a.wav';tone(a,2);tone(q,30)
 for span in (None,[1,2,3],[2,1],[-1,1],[0,11],[30,31],[float('nan'),1]):
  try:listen.process(a,d,q,'新词','',span)
  except ValueError:pass
  else:raise AssertionError(span)
 u=listen.process(a,d,q,'新词','',[1.2,1.9])
 assert json.loads((u.parent/'word.json').read_text('utf8'))['span']==[1.2,1.9]
 with ExitStack() as stack:
  stack.enter_context(patch('tkinter.Tk'))
  stack.enter_context(patch('tkinter.messagebox.askokcancel',return_value=True))
  entry=stack.enter_context(patch('tkinter.messagebox.askyesnocancel',side_effect=[True,True,False,None]))
  files=stack.enter_context(patch('tkinter.filedialog.askopenfilename',side_effect=list(map(str,[a,q,a,u.parent/'reference.wav',a,a]))))
  fields=stack.enter_context(patch('tkinter.simpledialog.askstring',side_effect=['','0 11','1.2，1.9','新词','','1.2 1.9','新词','近音']))
  warning=stack.enter_context(patch('tkinter.messagebox.showwarning'))
  assert listen.pick()==(a,q,'新词','',[1.2,1.9])
  assert warning.call_count==2
  assert listen.pick()==(a,u.parent/'reference.wav','新词','近音',[1.2,1.9])
  assert fields.call_args_list[5].kwargs['initialvalue']=='1.2 1.9'
  assert listen.pick()==(a,None,'','',None)
  assert listen.pick() is None
 tone(q,31)
 try:listen.process(a,d,q,'新词','',[1.2,1.9])
 except ValueError:pass
 else:raise AssertionError('over 30 s')
 with sync_playwright() as p:
  b=p.chromium.launch(channel='msedge',headless=True);page=b.new_page()
  page.set_default_timeout(5000);page.goto(u.as_uri())
  page.locator('#blind').uncheck()
  assert '独立整句登记' in page.locator('#refform').inner_text()
  audio=page.locator('#referenceplayer audio')
  page.get_by_text('▶ 登记词音').click()
  page.wait_for_timeout(1200)
  assert audio.evaluate('e=>e.paused&&e.currentTime>=1.9&&e.currentTime<2.1')
  page.get_by_text('▶ 参考整句').click();page.wait_for_timeout(400)
  assert audio.evaluate('e=>!e.paused&&e.currentTime>0.1&&e.currentTime<1.2')
  b.close()
 print('SPAN PASS')
