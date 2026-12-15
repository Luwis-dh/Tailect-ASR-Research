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
ARCHIVE = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "Tailect" / "R04"
MAX_SEC = 1800


def sha(data):
    return hashlib.sha256(data).hexdigest()


def ad(*args, timeout=45):
    p = subprocess.run(["pwsh", "-NoProfile", "-NonInteractive", "-File", str(AD), *args],
                       capture_output=True, timeout=timeout, cwd=PROJECT)
    if p.returncode:
        errors = re.findall(rb'^R04FAIL [A-Za-z0-9_-]+', p.stdout, re.M)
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


def exchange(wav, *, probe=False):
    if ad("run", "hostname && pwd").decode("ascii").splitlines() != [HOST, BASE]:
        raise RuntimeError("实例或工作目录已改变，未发送录音。")
    nonce = secrets.token_hex(16)
    private = "R04/io/listen_" + nonce
    data = wav.read_bytes()
    task = ("cp -- $d/input.wav $d/output.json" if probe else
            "python R04/safe.py $d/input.wav $d/output.json </dev/null >/dev/null")
    # An ASCII-only framed response travels on the same channel. No remote application
    # files are installed or changed. Cleanup is confined to this request's two files.
    begin = f"""set -eo pipefail
umask 077
stage=identity
trap 'echo R04FAIL $stage' ERR
test "$(hostname)" = "{HOST}"
test "$(pwd)" = "{BASE}"
source env.sh
stage=request
d={private}
mkdir -- "$d"
clean_request() {{
    unlink "$d/input.wav" 2>/dev/null || :
    unlink "$d/output.json" 2>/dev/null || :
    rmdir -- "$d" || echo R04UNCLEAN
}}
trap clean_request EXIT
stage=upload
base64 -d > "$d/input.wav" <<'ENDWAV'
"""
    end = f"""ENDWAV
echo '{sha(data)}  {private}/input.wav' | sha256sum -c - >/dev/null
stage=inference
{task} || test "$?" = 2
stage=result
test -s "$d/output.json"
echo "R04RESULT $(sha256sum "$d/output.json" | cut -c1-64)"
base64 -w 0 "$d/output.json"
echo
echo R04DONE
"""
    print(f"本次临时目录 {private}", flush=True)
    with tempfile.TemporaryDirectory(prefix="tailect-") as tmp:
        script = Path(tmp) / "exchange.sh"
        with script.open("wb") as f:
            f.write(begin.encode("ascii"))
            # Divisible by three so the chunks have no intermediate padding.
            for k in range(0, len(data), 49152):
                f.write(base64.b64encode(data[k:k+49152]) + b"\n")
            f.write(end.encode("ascii"))
        out = ad("script", script.as_posix(), timeout=7200)
    if b"R04UNCLEAN" in out:
        print(f"请核查远端临时目录 {private}，清理未完成。", file=sys.stderr)
    m = re.search(rb'^R04RESULT ([a-f0-9]{64})\r?\n([A-Za-z0-9+/=]+)\r?\nR04DONE\r?$', out, re.M)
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


def process(path, archive=ARCHIVE):
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    folder = archive / f"{stamp}_{secrets.token_hex(4)}"
    archive.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=archive) as tmp:
        tmp = Path(tmp)
        wav = tmp / "audio.wav"
        seconds = decode(path, wav)
        print(f"音频 {seconds:.2f} 秒。正在核验实例并识别，请保留窗口。", flush=True)
        start = time.monotonic()
        raw = exchange(wav)
        meta = dict(audio_sha256=sha(wav.read_bytes()), seconds=seconds, result_sha256=sha(raw),
                    name=path.name, run=folder.name, elapsed=round(time.monotonic()-start, 2))
        (tmp/"record.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), "utf-8")
        (tmp/"result.json").write_bytes(raw)
        tmp.rename(folder)
    print(f"已保存至 {folder}", flush=True)
    return render(folder)


def pick():
    import tkinter as tk
    from tkinter import filedialog, messagebox
    root = tk.Tk()
    root.withdraw()
    if not messagebox.askokcancel("天台话听译台  R04",
        "下一步选择一份获准上传到项目 AutoDL 的录音（≤30 分钟）。\n"
        "仅上传转换后的单声道音频，回听副本和结果保存在本机。\n\n"
        "历史记录可在下方目录打开回听.html，无需重传。\n" + str(ARCHIVE)):
        return
    value = filedialog.askopenfilename(title="选择录音，确认选择后开始上传听译",
        filetypes=[("录音", "*.wav *.flac *.mp3 *.m4a *.aac *.ogg *.amr *.webm *.wma *.aiff"), ("全部文件", "*.*")])
    root.destroy()
    return Path(value) if value else None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", nargs="?", type=Path)
    p.add_argument("--no-open", action="store_true", help="完成后不启动浏览器")
    p.add_argument("--archive", type=Path, default=ARCHIVE)
    p.add_argument("--render", type=Path, help="仅从已保存的结果目录离线重新生成回听页")
    args = p.parse_args()
    if args.render:
        page = render(args.render.resolve())
    else:
        path = args.input or pick()
        if not path:
            return
        page = process(path, args.archive.resolve())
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
