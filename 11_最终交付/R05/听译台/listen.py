"""天台话听译台。只把经过本机解码的单声道 WAV 发给原项目绑定的实例。"""
import argparse
import base64
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
import tempfile
import time
import wave
import webbrowser

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
HOST = "autodl-container-d9d74196c3-fc583f1c"
BASE = "/root/autodl-tmp/tt_asr_R01"
AD = PROJECT / "09_运行状态与恢复" / "ad.ps1"
ARCHIVE = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "Tailect" / "R05"
MAX_SEC = 1800
MAX_REF = 10
MIN_REF = 0.2
MAX_SENTENCE = 30


def sha(data):
    return hashlib.sha256(data).hexdigest()


def ad(*args, timeout=45):
    p = subprocess.run(["pwsh", "-NoProfile", "-NonInteractive", "-File", str(AD), *args],
                       capture_output=True, timeout=timeout, cwd=PROJECT)
    if p.returncode:
        errors = re.findall(rb'^R05FAIL [A-Za-z0-9_-]+', p.stdout, re.M)
        stage = errors[-1].decode() if errors else '连接或脚本'
        raise RuntimeError(f"远端处理失败（{stage}，退出码 {p.returncode}）。请检查实例、连接及部署。")
    return p.stdout


def decode(path, dest):
    path = Path(path).resolve(strict=True)
    if not path.is_file() or path == dest:
        raise ValueError("请选择可读的本机录音。")
    p = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-xerror", "-nostdin", "-n",
                        "-protocol_whitelist", "file", "-format_whitelist",
                        "wav,flac,ogg,mp3,aac,amr,asf,mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,aiff",
                        "-i", str(path), "-map", "0:a:0", "-map_metadata", "-1",
                        "-t", str(MAX_SEC + 1), "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
                        str(dest)], timeout=300, capture_output=True)
    if p.returncode:
        raise ValueError("解码失败。请选有效的 WAV、FLAC、MP3 或 M4A 等音频，并检查本机磁盘。")
    with wave.open(str(dest)) as f:
        seconds = f.getnframes() / f.getframerate()
    if not 0 < seconds <= MAX_SEC:
        raise ValueError("仅支持非空且不超过 30 分钟的录音。长文件请先按停顿分段。")
    return seconds


def reference_info(meaning, form, span):
    info=dict(meaning=meaning,form=form)
    if span is not None:
        info["span"]=list(span)
    return info


def exchange(wav, *, probe=False, reference=None, meaning="", form="",span=None):
    if ad("run", "hostname && pwd").decode("ascii").splitlines() != [HOST, BASE]:
        raise RuntimeError("实例或工作目录已改变，未发送录音。")
    nonce = secrets.token_hex(16)
    private = "R05/io/listen_" + nonce
    data = wav.read_bytes()
    uploads = {"input.wav":data}
    extra = ""
    if reference is not None:
        uploads["reference.wav"]=reference.read_bytes()
        uploads["word.json"]=json.dumps(reference_info(meaning,form,span),ensure_ascii=False,allow_nan=False).encode("utf-8")
        extra=" $d/reference.wav $d/word.json"
    task = ("cp -- $d/input.wav $d/output.json" if probe else
            "python R05/listen.py $d/input.wav $d/output.json"+extra+" </dev/null >/dev/null")
    # An ASCII-only framed response travels on the same channel. No remote application
    # files are installed or changed. Clean only this request's files.
    begin = f"""set -eo pipefail
umask 077
stage=identity
trap 'echo R05FAIL $stage' ERR
test "$(hostname)" = "{HOST}"
test "$(pwd)" = "{BASE}"
source env.sh
stage=request
d={private}
mkdir -- "$d"
clean_request() {{
    unlink "$d/input.wav" 2>/dev/null || :
    unlink "$d/reference.wav" 2>/dev/null || :
    unlink "$d/word.json" 2>/dev/null || :
    unlink "$d/output.json" 2>/dev/null || :
    rmdir -- "$d" || echo R05UNCLEAN
}}
trap clean_request EXIT
stage=upload
"""
    end = f"""stage=inference
{task} || test "$?" = 2
stage=result
test -s "$d/output.json"
echo "R05RESULT $(sha256sum "$d/output.json" | cut -c1-64)"
base64 -w 0 "$d/output.json"
echo
echo R05DONE
"""
    print(f"本次临时目录 {private}", flush=True)
    with tempfile.TemporaryDirectory(prefix="tailect-") as tmp:
        script = Path(tmp) / "exchange.sh"
        with script.open("wb") as f:
            f.write(begin.encode("ascii"))
            for key,content in uploads.items():
                f.write(f"""base64 -d > "$d/{key}" <<'END_BINARY'\n""".encode("ascii"))
                for k in range(0,len(content),49152):
                    f.write(base64.b64encode(content[k:k+49152])+b"\n")
                f.write(f"END_BINARY\necho '{sha(content)}  {private}/{key}' | sha256sum -c - >/dev/null\n".encode("ascii"))
            f.write(end.encode("ascii"))
        out = ad("script", script.as_posix(), timeout=7200)
    if b"R05UNCLEAN" in out:
        print(f"请核查远端临时目录 {private}，清理未完成。", file=sys.stderr)
    m = re.search(rb'^R05RESULT ([a-f0-9]{64})\r?\n([A-Za-z0-9+/=]+)\r?\nR05DONE\r?$', out, re.M)
    if not m:
        raise RuntimeError("结果传输不完整，未采用。")
    body = base64.b64decode(m[2], validate=True)
    if sha(body) != m[1].decode():
        raise RuntimeError("结果指纹不一致，未采用。")
    return body


def render(folder):
    raw = (folder / "result.json").read_bytes()
    data = json.loads(raw)
    meta = json.loads((folder / "record.json").read_bytes())
    if meta.get("result_sha256") != sha(raw):
        raise ValueError("结果指纹不一致，请确认录音与结果未被修改。")
    wav = folder / "audio.wav"
    if meta["audio_sha256"] != sha(wav.read_bytes()):
        raise ValueError("录音指纹不一致，无法与结果配对。")
    if meta.get("reference") and meta["reference"]["sha256"]!=sha((folder/"reference.wav").read_bytes()):
        raise ValueError("本次新词参考音频发生变化，请核对原件。")
    if type(data.get("complete")) is not bool or not isinstance(data.get("segments"),list):
        raise ValueError("无可用分段或处理状态无效。")
    if data["complete"] and not data["segments"]:
        raise ValueError("没有生成分段，请检查远端识别结果。")
    for s in data["segments"]:
        a, b = s["start"], s["end"]
        if not 0 <= a < b <= meta["seconds"] + .1 or not isinstance(s["hyp"], str):
            raise ValueError("分段或时间格式无效。")
    body = json.dumps([meta, data], ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    page = (HERE / "review.html").read_text("utf-8").replace("/*RESULT_DATA*/", body)
    target = folder / "回听.html"
    target.write_text(page, encoding="utf-8")
    return target


def process(path, archive=ARCHIVE, reference=None, meaning="", form="", span=None):
    path=Path(path)
    meaning,form=meaning.strip(),form.strip()
    if (meaning or form or span is not None) and not reference:
        raise ValueError("填写新词时须同时指定一份短录音。")
    if reference and not meaning:
        raise ValueError("新词至少要有普通话释义。")
    if len(meaning)>80 or len(form)>80:
        raise ValueError("释义和近音各不超过80字。")
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    folder = archive / f"{stamp}_{secrets.token_hex(4)}"
    archive.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=archive) as tmp:
        tmp = Path(tmp)
        wav = tmp / "audio.wav"
        seconds = decode(path, wav)
        ref=None
        if reference:
            ref=tmp/"reference.wav"
            length=decode(Path(reference),ref)
            if length>MAX_SENTENCE:
                raise ValueError("参考录音总长不能超过30秒。")
            if span is None and length>MAX_REF:
                raise ValueError("超过10秒须按整句登记，请指定该词的起止秒数。")
            if span is None and length<MIN_REF:
                raise ValueError("单独的词录音至少需要0.2秒。")
            if span is not None:
                if len(span)!=2 or not 0<=span[0]<span[1]<=length:
                    raise ValueError(f"词音起止秒数须依次增大，且在 0 和 {length:.4f} 秒之间。")
                if span[1]-span[0]>MAX_REF+1e-8:
                    raise ValueError("目标词的起止跨度最多10秒。")
                print(f"按独立整句登记，第 {span[0]:g}–{span[1]:g} 秒为目标词，不启用孤词模式。")
            with wave.open(str(ref)) as stream:
                from array import array
                pcm=array("h",stream.readframes(stream.getnframes()))
            region=pcm if span is None else pcm[round(span[0]*16000):round(span[1]*16000)]
            if max(map(abs,region),default=0)<5:
                raise ValueError("新词录音没有明显声音，请检查。")
            print(f"随本次录音上传一份 {length:.2f} 秒参考和词义，仅用于本次检索。",flush=True)
        print(f"音频 {seconds:.2f} 秒。正在核验实例并识别，请保留窗口。", flush=True)
        start = time.monotonic()
        raw = exchange(wav,reference=ref,meaning=meaning,form=form,span=span)
        meta = dict(audio_sha256=sha(wav.read_bytes()), seconds=seconds, result_sha256=sha(raw),
                    name=path.name, run=folder.name, elapsed=round(time.monotonic()-start, 2))
        if ref is not None:
            info=reference_info(meaning,form,span)
            meta["reference"]=dict(sha256=sha(ref.read_bytes()),seconds=length,**info)
            (tmp/"word.json").write_text(json.dumps(info,ensure_ascii=False),"utf-8")
            if meta['reference']['sha256']==meta['audio_sha256']:
                meta["same_recording"]=True
        (tmp/"record.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), "utf-8")
        (tmp/"result.json").write_bytes(raw)
        tmp.rename(folder)
    print(f"已保存至 {folder}", flush=True)
    return render(folder)


def pick():
    import tkinter as tk
    from tkinter import filedialog, messagebox, simpledialog
    root = tk.Tk()
    root.withdraw()
    if not messagebox.askokcancel("天台话听译台  R05",
        "下一步选择一份获准上传到项目 AutoDL 的录音（≤30 分钟）。\n"
        "可另外选择一条新词录音，并提供释义或近音。确认后将转换好的音频和随附词义发送至原项目实例，副本和结果保存在本机。\n\n"
        "历史记录可在下方目录打开回听.html，无需重传。\n" + str(ARCHIVE)):
        return
    kinds=[("录音", "*.wav *.flac *.mp3 *.m4a *.aac *.ogg *.amr *.webm *.wma *.aiff"), ("全部文件", "*.*")]
    source = filedialog.askopenfilename(title="选择要听译的整段录音",filetypes=kinds)
    if not source:return
    choice=messagebox.askyesnocancel("本次是否额外寻找一个新词？",
        "是　再选一条新词原声（孤词0.2至10秒，整句≤30秒），填写意思。\n否　直接上传整段录音，用内置词表听译。\n取消　不上传。")
    if choice is None:return
    ref=None;meaning=form="";span=None
    if choice:
        p=filedialog.askopenfilename(title="选择一条新词参考音频，或旧报告中的 reference.wav",filetypes=kinds)
        if not p:return
        ref=Path(p)
        preset=""
        if ref.name=="reference.wav" and (ref.parent/"word.json").is_file():
            try:
                old=json.loads((ref.parent/"word.json").read_text("utf-8"))
                meaning,form=str(old.get("meaning",""))[:80],str(old.get("form",""))[:80]
                if isinstance(old.get("span"),list):
                    preset=" ".join(map(str,old["span"]))
            except (OSError,ValueError,AttributeError):pass
        with tempfile.TemporaryDirectory() as td:
            length=decode(ref,Path(td)/"check.wav")
        if length>MAX_SENTENCE:
            raise ValueError("参考录音总长不能超过30秒。")
        while True:
            value=simpledialog.askstring("登记方式和词音位置",
                f"参考共 {length:.4f} 秒。孤词（0.2至10秒）留空。\n"
                "整句（≤30秒）填词在参考中的起止秒，例 1.2 1.9。跨度≤10秒。\n"
                "填入后会用独立整句登记检索，不用孤词模式。\n"
                "超过10秒必须填写。整句将随词义上传。",initialvalue=preset,parent=root)
            if value is None:return
            if not value.strip() and length<=MAX_REF:break
            try:
                a,b=map(float,re.split(r"[,，\s]+",value.strip()))
                if 0<=a<b<=length and b-a<=MAX_REF+1e-8:
                    span=[a,b]
                    break
            except ValueError:pass
            preset=value
            messagebox.showwarning("请检查位置","请按先后顺序填写两个秒数，跨度不超过10秒，且不要超出参考录音。",parent=root)
        meaning=simpledialog.askstring("这句话里要找什么？","填写新词的普通话意思。尽量写成一个短词，如“零钱”。",initialvalue=meaning,parent=root)
        if not meaning or not meaning.strip():return
        form=simpledialog.askstring("可选的近音听记","可以留空。例：近“细钞票”。确认后上传。",initialvalue=form,parent=root)
        if form is None:return
    root.destroy()
    return Path(source),ref,meaning,form,span


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", nargs="?", type=Path)
    p.add_argument("--reference", type=Path, help="单条天台话录音，孤词0.2至10秒，整句最长30秒")
    p.add_argument("--span", nargs=2,type=float,metavar=("起秒","止秒"),help="指定目标词在参考整句中的位置，改用独立整句登记")
    p.add_argument("--meaning",default="",help="新词普通话释义")
    p.add_argument("--form",default="",help="可选近音听记")
    p.add_argument("--no-open", action="store_true", help="完成后不启动浏览器")
    p.add_argument("--archive", type=Path, default=ARCHIVE)
    p.add_argument("--render", type=Path, help="仅从已保存的结果目录离线重新生成回听页")
    args = p.parse_args()
    if args.render:
        page = render(args.render.resolve())
    else:
        if args.input:
            files=(args.input,args.reference,args.meaning,args.form,args.span)
        else:
            files=pick()
        if not files:return
        path,ref,meaning,form,span=files
        page = process(path, args.archive.resolve(),ref,meaning,form,span)
    print(page)
    if not args.no_open:
        if os.name=="nt":
            os.startfile(page)
        else:
            webbrowser.open(page.as_uri())


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"听译未完成。{e}", file=sys.stderr)
        sys.exit(1)
