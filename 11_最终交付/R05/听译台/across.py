"""在本机 R05 历史中汇总同一份参考词的线索。只读取原始归档。"""
import argparse
from datetime import datetime
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import secrets
import sys
from urllib.parse import quote
import webbrowser
from listen import ARCHIVE


def checksum(path):
    h=sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def number(v):
    return type(v) in (int,float) and math.isfinite(v)


def read_meta(folder):
    path=folder/'record.json'
    if path.resolve().parent!=folder or path.stat().st_size>1000000:
        raise ValueError('记录不在原目录或体积异常')
    m=json.loads(path.read_bytes())
    if not isinstance(m,dict):raise ValueError('记录格式异常')
    r=m.get('reference')
    if not r:return None
    if not isinstance(r,dict) or not re.fullmatch('[0-9a-f]{64}',str(r.get('sha256',''))):
        raise ValueError('参考指纹缺失')
    span=r.get('span')
    if not number(r.get('seconds')) or r['seconds']<=0:
        raise ValueError('参考时长无效')
    if span is not None and not (isinstance(span,list) and len(span)==2 and all(map(number,span)) and 0<=span[0]<span[1]<=r['seconds']):
        raise ValueError('参考范围无效')
    return m


def key(m):
    r=m['reference']
    return r['sha256'],r.get('span')


def inventory(root):
    valid={};broken=[]
    for folder in sorted(root.iterdir(),reverse=True):
        if not folder.is_dir() or folder.resolve()!=folder or not (folder/'record.json').is_file():continue
        try:
            m=read_meta(folder)
            if m:valid[folder]=m
        except (OSError,ValueError,TypeError,OverflowError):broken.append(folder.name)
    return valid,broken


def verify(folder,m):
    names={'reference.wav':m['reference']['sha256'],'audio.wav':m['audio_sha256'],'result.json':m['result_sha256']}
    for name,digest in names.items():
        path=folder/name
        if path.resolve().parent!=folder or checksum(path)!=digest:
            raise ValueError('文件指纹与记录不一致')
    result=json.loads((folder/'result.json').read_bytes())
    if not isinstance(result,dict) or type(result.get('complete'))!=bool or not isinstance(result.get('segments'),list):
        raise ValueError('识别结果结构无效')
    if not number(m.get('seconds')) or m['seconds']<=0:raise ValueError('时长无效')
    return result


def link(folder,name):
    return '../'+quote(folder.name,safe='')+'/'+quote(name,safe='')


def gather(root,selected):
    folders,skipped=inventory(root)
    if selected not in folders:
        raise ValueError('请选择本机 R05 历史目录中含有自选词的原报告。')
    first=folders[selected];target=key(first)
    groups={};runs=[];invalid=0
    for folder,m in folders.items():
        if key(m)!=target:continue
        try:result=verify(folder,m)
        except (KeyError,TypeError,ValueError,OSError,OverflowError) as e:
            if folder==selected:raise ValueError('所选报告的音频、结果缺失或校验失败。') from e
            skipped.append(folder.name)
            continue
        r=m['reference']
        report=folder/'回听.html'
        run=dict(batch=folder.name,name=str(m.get('name',folder.name)),version=str(result.get('version','未标版本')),
                 meaning=str(r.get('meaning','')),form=str(r.get('form','')),complete=result['complete'],
                 audio=link(folder,'audio.wav'),url=link(folder,'回听.html') if report.is_file() and report.resolve().parent==folder else None,
                 same=m['audio_sha256']==target[0],count=0,seconds=m['seconds'])
        idx=len(runs);runs.append(run)
        for segment in result['segments']:
            if not isinstance(segment,dict) or not isinstance(segment.get('notes',[]),list):
                invalid+=1;continue
            for note in segment.get('notes',[]):
                if not isinstance(note,dict) or note.get('reference_id') in ('',None):continue
                a,b,s=[note.get(k) for k in ('start','end','score')]
                if not all(map(number,(a,b,s))) or not 0<=a<b<=m['seconds']+.001:
                    invalid+=1;continue
                flag=note.get('manual_only')
                hit=None if type(flag)!=bool else not flag
                threshold=note.get('threshold')
                v=dict(run=idx,start=a,end=b,score=s,hit=hit,source=str(note.get('source','')),
                       threshold=threshold if number(threshold) else None)
                marker=(m['audio_sha256'],a,b)
                groups.setdefault(marker,[]).append(v)
                run['count']+=1
    ranked=[sorted(g,key=lambda a:(-a['score'],a['run'])) for g in groups.values()]
    ranked.sort(key=lambda g:(-g[0]['score'],g[0]['run'],g[0]['start']))
    return dict(ref=link(selected,'reference.wav'),digest=target[0],span=target[1],
                selected=selected.name,meaning=str(first['reference'].get('meaning','')),
                form=str(first['reference'].get('form','')),groups=ranked,runs=runs,skipped=skipped,invalid=invalid,
                unique_audio=len({m['audio_sha256'] for f,m in folders.items() if key(m)==target and f.name not in skipped}))


def render(root,selected):
    root=Path(root).resolve()
    selected=Path(selected).resolve(strict=True)
    if selected.is_file():selected=selected.parent
    data=gather(root,selected)
    template=Path(__file__).with_name('across.html').read_text('utf-8')
    raw=json.dumps(data,ensure_ascii=False,allow_nan=False).replace('<','\\u003c')
    out=root/'跨录音找词'
    if out.resolve().parent!=root or out.is_symlink():raise ValueError('汇总目录位置异常')
    out.mkdir(exist_ok=True)
    file=out/(datetime.now().strftime('%Y%m%d_%H%M%S_')+secrets.token_hex(3)+'.html')
    with file.open('x',encoding='utf-8') as f:f.write(template.replace('/*HISTORY*/',raw))
    return file


def pick(root):
    import tkinter as tk
    from tkinter import ttk
    history,_=inventory(root)
    if not history:raise ValueError('没有找到含自选词的 R05 历史。请先在听译台登记一个词并完成识别。')
    folders=list(history)
    ui=tk.Tk();ui.title('天台话 R05 · 跨录音找词')
    ui.geometry('840x430');ui.minsize(600,310)
    ttk.Label(ui,text='选一份自选词报告。仅在本机按相同参考原声和相同登记位置查找，双击即可汇总。',padding=12).pack(anchor='w')
    body=ttk.Frame(ui,padding=(12,0));body.pack(fill='both',expand=True)
    table=ttk.Treeview(body,columns=('word','span','file','batch'),show='headings',selectmode='browse')
    for name,label,w in zip(table['columns'],['登记词义','参考方式','待查录音','归档批次'],[150,125,290,195]):
        table.heading(name,text=label);table.column(name,width=w,minwidth=90)
    scroll=ttk.Scrollbar(body,command=table.yview)
    table.configure(yscrollcommand=scroll.set);scroll.pack(side='right',fill='y');table.pack(fill='both',expand=True)
    for i,(folder,m) in enumerate(history.items()):
        r=m['reference'];span=r.get('span')
        table.insert('', 'end',iid=str(i),values=(r.get('meaning',''),'孤词' if span is None else f'{span[0]}–{span[1]} 秒',m.get('name',''),folder.name))
    table.selection_set('0')
    chosen=[]
    def done(event=None):
        if table.selection():chosen.append(folders[int(table.selection()[0])]);ui.destroy()
    table.bind('<Double-1>',done);ui.bind('<Return>',done)
    ttk.Button(ui,text='汇总同一参考词',command=done).pack(pady=12)
    ui.mainloop()
    return chosen[0] if chosen else None


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('report',nargs='?',type=Path,help='原始报告目录或其中的回听.html')
    p.add_argument('--archive',type=Path,default=ARCHIVE)
    p.add_argument('--no-open',action='store_true')
    args=p.parse_args()
    root=args.archive.resolve()
    if not root.is_dir():raise ValueError('尚无 R05 听译历史。')
    selection=args.report or pick(root)
    if selection:
        path=render(root,selection)
        print('已生成本机汇总页',path)
        if not args.no_open:
            if os.name=='nt':os.startfile(path)
            else:webbrowser.open(path.as_uri())


if __name__=='__main__':
    try:main()
    except Exception as exc:
        print('汇总失败。'+str(exc),file=sys.stderr)
        sys.exit(1)
