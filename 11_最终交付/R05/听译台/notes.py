"""选择本机导出的听记，合并为供人工审核的 JSONL。不会读音频或联网。"""
import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import re
import secrets
from listen import ARCHIVE,sha


def collect(files):
    seen=set()
    for path in files:
        if path.stat().st_size>16_000_000:
            raise ValueError(f"{path.name} 过大，请选择听译台导出的笔记。")
        blob=path.read_bytes()
        data=json.loads(blob)
        meta=data["meta"]
        if data.get("version")!=1 or not re.fullmatch("[a-f0-9]{64}",meta["audio_sha256"]):
            raise ValueError(f"{path.name} 格式不符。")
        for item in data["items"]:
            a,b=item["start"],item["end"]
            if not 0<=a<b<=meta["seconds"]+.1 or not math.isfinite(b):
                raise ValueError(f"{path.name} 时间不正确。")
            clean={k:item[k].strip() for k in ["heard","correction","dialect","meaning","before"]
                   if isinstance(item.get(k),str) and item[k].strip()}
            if not clean:continue
            row=dict(run=meta["run"],scope=meta.get("scope","user"),
                     audio_sha256=meta["audio_sha256"],result_sha256=meta["result_sha256"],
                     start=a,end=b,hyp=item.get("hyp",""),seen=item.get("seen","未知"),
                     **clean)
            if isinstance(meta.get("reference"),dict):
                row["reference"]={k:meta["reference"][k] for k in ("sha256","meaning","form","seconds","span") if k in meta["reference"]}
            key=json.dumps(row,sort_keys=True,ensure_ascii=False,allow_nan=False)
            if key in seen:continue
            seen.add(key)
            row.update(notes_sha256=sha(blob),status="待复核，未授权训练")
            yield row


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files",nargs="*",type=Path)
    paths=parser.parse_args().files
    if not paths:
        import tkinter as tk
        from tkinter import filedialog
        root=tk.Tk()
        root.withdraw()
        paths=[Path(p) for p in filedialog.askopenfilenames(title="选择一个或多个听译台导出的笔记",
                                                        filetypes=[("笔记","*.json")])]
        root.destroy()
    if not paths:return
    records=list(collect(paths))
    if not records:
        print("没有文字笔记。")
        return
    dest=ARCHIVE/'词义听记'
    dest.mkdir(parents=True,exist_ok=True)
    out=dest/(datetime.now().strftime("%Y%m%d_%H%M%S_")+secrets.token_hex(3)+'.jsonl')
    with out.open("x",encoding="utf8") as f:
        for row in records:
            f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")
    print(f"已在本机汇总 {len(records)} 条听记，保留冲突供核对。\n{out}")


if __name__=="__main__":main()
