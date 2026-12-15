"""Transfer this experiment's local Python source only. Existing project ad.ps1 script route."""
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory
from hashlib import sha256
import re,sys,base64,tarfile,io

ROOT=Path(__file__).resolve().parents[4]
HERE=Path(__file__).resolve().parent
paths=sys.argv[1:]
assert paths and all(re.fullmatch(r'[a-zA-Z0-9_]+\.(py|sh)',f) and (HERE/f).is_file() for f in paths)
buf=io.BytesIO()
work=["set -euo pipefail","umask 077",'test "$(hostname)" = autodl-container-d9d74196c3-fc583f1c','test "$(pwd)" = /root/autodl-tmp/tt_asr_R01','cd R08/rival','test "$(pwd -P)" = /root/autodl-tmp/tt_asr_R01/R08/rival','test ! -L pitch8','mkdir -p pitch8','cd pitch8','test "$(pwd -P)" = /root/autodl-tmp/tt_asr_R01/R08/rival/pitch8']
with tarfile.open(fileobj=buf,mode='w:gz') as z:
    for f in paths:
        assert not (HERE/f).is_symlink()
        member=z.gettarinfo(str(HERE/f),arcname=f)
        member.mode=0o600
        with (HERE/f).open('rb') as inp:z.addfile(member,inp)
raw=buf.getvalue()
assert len(raw)<100000
work.append("printf '%s' '"+base64.b64encode(raw).decode()+"' | base64 -d | tar xzf -")
for f in paths:work.append("echo '"+sha256((HERE/f).read_bytes()).hexdigest()+"  "+f+"' | sha256sum -c -")
with TemporaryDirectory(dir=HERE) as d:
    p=Path(d)/'ad8.sh'
    p.write_bytes(('\n'.join(work)+'\n').encode('ascii'))
    run(['pwsh','-NoProfile','-File',str(ROOT/'09_运行状态与恢复'/'ad.ps1'),'script',p.as_posix()],check=True,cwd=ROOT)
