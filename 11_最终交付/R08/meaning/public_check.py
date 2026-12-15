"""Recheck only public text. No remote audio, videos, credentials or uploads.
All network work completes before opening local inventory. Prints aggregate checks only.
"""
import csv, json, hashlib, re, sys, unicodedata
from pathlib import Path
from collections import defaultdict
import requests

HERE=Path(__file__).resolve().parent
HF="kalbin/yubao_videos"
POINT="浙江_台州_天台"
VERSION="ac75365f229a33bd955be1a4fd602f1b4431cab4"
REV="3d578d3332e167d297ab8a08ae28254936fec125"
BASE="https://raw.githubusercontent.com/osfans/MCPDict/"+REV+"/tools/tables/output/"
KW="柚 油 暑假 水果 零钱 奶奶 婆婆 钞票 钱 帽子 明天 今天".split()
NOTES="0008 0010 0023 0025 0033 0035 0036 0039 0044 0050".split()
def ensure(a,why):
    if not a:raise ValueError(why)

def sha(b):return hashlib.sha256(b).hexdigest()

def fetch(url,params=None):
    with requests.get(url,params=params,timeout=(8,25),allow_redirects=False,stream=True) as r:
        r.raise_for_status()
        ensure(r.status_code==200 and r.headers.get("Content-Type","").split(";")[0] in ("application/json","text/plain"),"expected public text")
        b=b""
        for c in r.iter_content(32768):
            b+=c
            ensure(len(b)<300000,"unexpected response length")
        return b

def public_only():
    info=json.loads(fetch("https://huggingface.co/api/datasets/"+HF))
    ensure(not info.get("gated") and not info.get("private") and info["sha"]==VERSION,"public release changed")
    batch=json.loads(fetch("https://datasets-server.huggingface.co/filter",dict(dataset=HF,config="default",
                      split="train",where='"site"=\''+POINT+"'",length=100)))
    ensure(batch["num_rows_total"]==50 and not batch["partial"],"site size changed")
    records=sorted((item["row"] for item in batch["rows"]),key=lambda a:a["utterance_id"])
    ensure(len(records)==50,"missing entries")
    projection=[]
    for j,r in enumerate(records,1):
        ensure(r["site"]==POINT and r["utterance_id"]=="08529mb01yf%04d"%j,"wrong site")
        fields={k:r[k] for k in ("transcript","ipa","translation","utterance_id","site")}
        ensure(all(v.strip() for v in fields.values()),"missing text field")
        projection.append(fields)
    h=sha(json.dumps(projection,ensure_ascii=False,separators=(",",":")).encode())
    ensure(h=="932d247ae5e583d29f2912ca77640dfa48256c910b5da23bf5213ebc3efb1bae","site metadata changed")
    source={}
    for place in ("天台","天台東鄉"):
        table=fetch(BASE+place+".tsv")
        hits=defaultdict(list)
        for i,s in enumerate(table.decode('utf-8-sig').splitlines(),1):
            head=s.split("\t",1)[0]
            if head in set("柚油帽猫暑假水果頭"):hits[head].append(i)
        source[place]=dict(sha256=sha(table),lines=hits)
    detail={k:[r["utterance_id"][-4:] for r in projection if k in r["transcript"] or k in r["translation"]] for k in KW}
    meta=dict(hf_revision=VERSION,site=POINT,count=len(projection),site_fields_digest=h,
              hf_card_license_field=info["cardData"].get("license"),keyword_rows=detail,
              dictionary_revision=REV,lookups=source)
    return projection,meta

def local_only(projection,meta):
    # No network access in this function. No model outputs are used.
    def norm(s):return re.sub(r"[\W_]+","",unicodedata.normalize("NFKC",s.lower()))
    hist=defaultdict(list)
    with (HERE.parents[1]/"R04/词证/语保逐条证据.csv").open(encoding="utf-8-sig") as f:
        for l in f:
            if not l.startswith(("sentence,train-","sentence,validation-")):continue
            a=next(csv.reader([l]))
            hist[norm(a[4])].append(a[1])
    meta.update(local_allowed_rows=sum(map(len,hist.values())),local_prompt_types=len(hist))
    for field in ("transcript","translation"):
        keys={norm(z[field]) for z in projection}
        meta[field+"_same_types"]=len(set(hist)&keys)
    meta["sample_local_ids"]={z["utterance_id"][-4:]:sorted(hist.get(norm(z["translation"]),[]))
                              for z in projection if z["utterance_id"][-4:] in NOTES}
    return meta

def main():
    rows,meta=public_only()
    result=local_only(rows,meta)
    out=json.dumps(result,ensure_ascii=False,sort_keys=True,indent=2)+"\n"
    f=HERE/"public_check.json"
    if f.exists():
        ensure(f.read_text(encoding="utf-8")==out,"metadata differs, review without changing the old rubric")
        print("Verified historical metadata audit",result["count"],result["translation_same_types"],result["transcript_same_types"])
    elif "--first" in sys.argv:
        with f.open('x',encoding='utf-8',newline="\n") as stream:stream.write(out)
    else:print(out)

if __name__=="__main__":main()

