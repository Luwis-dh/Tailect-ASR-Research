"""Extract non-sensitive wall-clock, allocation and integrity records from the two dedicated logs."""
from pathlib import Path
from datetime import datetime
import re,hashlib
from summarize8 import BASE,sha,emit

def run():
    logs=BASE.parent/'logs'
    records={}
    for name,source,output in [('precision1','mechanism8.py','mechanism.json'),('precision2','projection8.py','projection.json')]:
        stem=logs/name
        b=stem.with_suffix('.log').read_bytes()
        txt=b.decode('utf8')
        assert stem.with_suffix('.rc').read_text().strip()=='0'
        assert ('[START] '+name+' R08/precision/'+source) in txt and '[EXIT] 0' in txt
        t0,t1=[datetime.strptime(s,'%Y-%m-%d %H:%M:%S %z') for s in re.findall(r'^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d [+-]\d{4}$',txt,re.M)]
        calls,active,mib=re.findall(r'^\[DONE\] (\d+) calls ([0-9.]+) s (\d+) MiB$',txt,re.M)[0]
        h=sha(output)
        assert ('[OUTPUT] '+output+' '+str((BASE/output).stat().st_size)+' '+h) in txt
        records[name]=dict(queued=t0.isoformat(),finished=t1.isoformat(),including_queue_s=int((t1-t0).total_seconds()),
             calls=int(calls),process_s=float(active),peak_allocated_MiB=int(mib),exit=0,
             log_sha256=hashlib.sha256(b).hexdigest(),program_sha256=sha(source),result_sha256=h)
    emit('jobs.json',dict(jobs=records,code=sha('job_audit8.py')))
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run Python without -O')
    run()
