"""Resolve the approved historical evidence on the bound host. Run from the project root.
Does not infer, read a new evaluation panel, or touch the old test split.
"""
from collections import Counter, defaultdict
from pathlib import Path
import json, argparse, hashlib, os, re, unicodedata

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
DATA=ROOT.parent/"tiantai_ready_1214"
PERMIT=ROOT/"runs/R02_audit/train.ids"
REAL={"magic","scene","luyin","douyin","ttrjs"}
SAFE=REAL|{"yubao_sentence","yubao_vocabulary","yubao_word"}
EXCLUDE={93063,98279,82597}
TRAIN_HASH="f7f17b8dbd9d6bde56fce9294465f64a1a40738e2ba361c5a174c7566771b66b"
PERMIT_HASH="0e1e6944b1f43d0d339120bf07cdd98d461dec66ccdf91815b502d0ce018f188"

def check(test,msg):
    if not test:raise ValueError(msg)

def sha(b):return hashlib.sha256(b).hexdigest()

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""):h.update(block)
    return h.hexdigest()

def norm(t):
    return re.sub(r"[\W_]+","",unicodedata.normalize("NFKC",t.lower()))

def dump(x):
    return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":"))

def rows(p):
    with p.open(encoding='utf-8-sig') as f:
        for s in f:yield json.loads(s)

def source(path):
    parts=set(Path(path).parts)
    if any("110_audio" in x or x.lower()=="test" for x in parts):
        return None
    src=parts&SAFE
    return next(iter(src)) if len(src)==1 else None

def validate(files):
    for name,h in files.items():
        check(digest(HERE/name)==h,"locked file mismatch: "+name)

def oldkeys(data):
    for part in ("fresh","foil"):
        keys={r["record"].split(":")[1]:r for r in data if r["record"].startswith(part+":")}
        if not keys:continue
        for z in rows(ROOT/"R07/panel"/(part+".gold.jsonl")):
            if z["id"] not in keys:continue
            r=keys.pop(z["id"])
            i=z["origin"]
            check(z["source"]==r["src"] and z["source"] in REAL and i>0,"R07 source mismatch")
            check("p"+sha(("7U"+str(i)).encode())[:20]==z["id"],"R07 origin mismatch")
            r["past_id"]=z["id"]
            r["record"]="train-"+str(i) if i<1000000 else "validation-"+str(i-1000000)
            r["expected_pcm"]=z["pcm"]
        check(not keys,"missing R07 records")
    # No stale or double counting of the same recording.
    check(len({r["record"] for r in data})==len(data),"duplicate record across groups, check before inference")
    if not any("crop" in c for r in data for c in r["checks"]):return
    orig={z["id"]:(z["i"],z["start"],z["end"]) for z in rows(ROOT/"R05/mine/alias.jsonl")}
    for r in data:
        for c in r["checks"]:
            if "crop" not in c:continue
            i,offset,end=orig[c["tag"]]
            check(r["record"]=="train-"+str(i),"alias ID changed")
            check(0<=c["crop"][0]<c["crop"][1]<=end-offset+.002,"crop out of range")
            c["span"]=[round(offset+x,5) for x in c["crop"]]
            c["time_source"]="R05.alias_cut_after_review"

def collect(data,bank,approved):
    import soundfile as sf
    check(digest(DATA/"train.jsonl")==TRAIN_HASH,"train set mismatch")
    field={}
    expected={r["record"]:r["src"] for r in data}
    expected.update({r["id"]:"vocab" for r in bank})
    check(len(expected)==len(data)+len(bank),"query and reference ID overlap")
    for split in ("train","validation"):
        with (DATA/(split+".jsonl")).open("rb") as f:
            for i,line in enumerate(f,1):
                ident=split+"-"+str(i)
                if ident not in expected:continue
                check(split=="validation" or i in approved,"not on allowlist: "+ident)
                check(b"110_audio" not in line,"restricted source: "+ident)
                a=json.loads(line)
                path=a['audio']
                src=source(path)
                e=expected[ident]
                check(src and (src==e or (e=="other" and src in REAL) or
                               (e=="vocab" and src.startswith("yubao") and
                                Path(path).parent.name in ("vocabulary","word"))),
                      "source not as expected: "+ident+" "+str(e)+" vs "+str(src))
                x,sr=sf.read(path,dtype="float32",always_2d=True)
                check(sr==16000 and x.shape[1]==1,"bad audio geometry")
                pcm=sha(str((sr,x.shape)).encode()+x.tobytes())
                ref=norm(a["text"].split("<asr_text>")[-1])
                check(ref,"empty annotation: "+ident)
                field[ident]=dict(record=ident,src=src,ref=ref,audio=path,pcm=pcm,sec=len(x)/sr)
    check(set(expected)==set(field),"missing old audio")
    for r in data:
        a=field[r["record"]]
        check(a["pcm"]==r.get("expected_pcm",a["pcm"]),"query PCM mismatch")
        for c in r["checks"]:
            if c["span"]:
                check(0<=c["span"][0]<c["span"][1],"bad old span")
                if c["span"][1]>a["sec"]+.001:
                    c["old_span"]=c["span"]
                    c["span"]=None
                    c["time_source"]="old_time_outside_audio"
    for r in bank:
        a=field[r["id"]]
        check(a["pcm"]==r["pcm"] and a["ref"]==norm(r["word"]),"vocabulary mismatch: "+r["id"])
    return field

def training(bank,approved):
    # All 55,801 IDs and PCM hashes. Read text or path only for allowlisted sources.
    fids={int(z["id"].split("-")[1]) for z in bank if z["role"]=="factory"}
    check(len(fids)==64,"factory vocabulary mismatch")
    keep={}
    removed=set()
    skipped=set()
    for tag,name,n in [("base","R06/learn.jsonl",15131),("augment","R08/panel/augment.jsonl",40670)]:
        before=len(keep)
        with (ROOT/name).open('rb') as f:
            for line in f:
                i=int(re.search(rb'"id"\s*:\s*(\d+)',line)[1])
                h=re.search(rb'"sha"\s*:\s*"([a-f0-9]{64})"',line)[1].decode()
                if tag=="base" and i in EXCLUDE:skipped.add(i);continue
                if tag=="base" and i in fids:removed.add(i);continue
                ident="train-"+str(i)
                check(i in approved and ident not in keep,"duplicate or unapproved train ID")
                item=dict(record=ident,source=tag,pcm=h)
                src=re.search(rb'"src"\s*:\s*"([a-zA-Z0-9_]+)"',line)
                if b"110_audio" not in line and (not src or src[1].decode() in SAFE):
                    path=re.search(rb'"audio"\s*:\s*("(?:\\.|[^"\\])*")',line)
                    if path is not None:
                        audio=json.loads(path[1])
                        if source(audio) in SAFE:
                            ref=re.search(rb'"ref"\s*:\s*("(?:\\.|[^"\\])*")',line)
                            if ref is not None:item.update(audio=audio,ref=norm(json.loads(ref[1])))
                keep[ident]=item
        check(len(keep)-before==n,"expected "+str(n)+" in "+name)
    check(removed==fids and skipped==EXCLUDE and len(keep)==55801,"training recipe mismatch")
    return keep

def speaker_keys(items):
    # Union only explicit aliases of the MagicData directory labels.
    links={}
    def root(k):
        links.setdefault(k,k)
        while links[k]!=k:
            links[k]=links[links[k]]
            k=links[k]
        return k
    for a in items:
        a["speaker"]=None
        if not a.get('audio') or source(a['audio'])!='magic':continue
        m=re.fullmatch(r"MagicData_CLAM_(S[0-9]+)(?:-(.+))?",Path(a['audio']).parent.name)
        if not m:continue
        k=root(m[1])
        if m[2]:
            alt=root("alias/"+m[2])
            links[max(k,alt)]=min(k,alt)
        a["speaker"]=m[1]
    for a in items:
        if a["speaker"]:a["speaker"]=sha(("R08-legacy-speaker/"+root(a["speaker"])).encode())[:16]

def audit(data,bank,field,train):
    from rapidfuzz import process
    from rapidfuzz.distance import Levenshtein
    speaker_keys(list(field.values())+list(train.values()))
    seen=Counter(z["speaker"] for z in train.values() if z["speaker"])
    scripts=defaultdict(list)
    samples=defaultdict(list)
    for z in train.values():
        samples[z["pcm"]].append(z["record"])
        if z.get("ref"):scripts[z["ref"]].append(z["record"])
    pool=list(scripts)
    head=defaultdict(list)
    for s in pool:
        if len(s)>=6:
            for j in range(len(s)-5):head[s[j:j+6]].append(s)
    shared=defaultdict(list)
    texts=defaultdict(list)
    for r in data:
        a=field[r["record"]]
        shared[a["pcm"]].append(r["record"])
        texts[a["ref"]].append(r["record"])
    examples={r["pcm"]:r["word"] for r in bank}
    overlap=[]
    for name,a in field.items():
        h=a["pcm"]
        script=a["ref"]
        sess=a["speaker"]
        meta=dict(id_seen=name in train,pcm_seen=sorted(samples.get(h,[])),script_seen=sorted(scripts.get(script,[])),
                  speaker_seen=None if not sess else bool(seen[sess]),speaker=sess,script=sha(("r08t/"+script).encode())[:20],
                  similar=[],embedded=[],same_pcm_here=sorted(set(shared.get(h,[]))-{name}),
                  same_script_here=sorted(set(texts.get(script,[]))-{name}))
        if len(script)>=4:
            near=process.extract(script,pool,scorer=Levenshtein.normalized_similarity,score_cutoff=.8,limit=None)
            for s,v,_ in near:
                if s!=script and len(s)>=4:
                    meta["similar"].extend([k,round(v,5)] for k in scripts[s])
        if len(script)>=6:
            possible={s for j in range(len(script)-5) for s in head.get(script[j:j+6],[])}
            meta["embedded"]=sorted(k for s in possible if s!=script and (s in script or script in s) for k in scripts[s])
        if name in train:check(h==train[name]["pcm"],"training PCM changed: "+name)
        a["overlap"]=meta
        support=examples.get(h)
        if name in {z["record"] for z in data}:check(not support,"query PCM used as a reference")
        overlap.append(dict(record=name,word=support or "",source=a["src"],sec=round(a["sec"],6),**meta))
    for r in data:
        a=field[r["record"]]
        r.update(source=a["src"],sec=a["sec"],pcm=a["pcm"],overlap=a["overlap"])
    return overlap

def summarize(records):
    f=["id_seen","pcm_seen","script_seen","similar","embedded","speaker_seen","same_pcm_here","same_script_here"]
    return dict(n=len(records),audio_s=round(sum(r["sec"] for r in records),3),
                by_source=dict(Counter(r["source"] for r in records)),speaker_unknown=sum(r["speaker_seen"] is None for r in records),
                labeled_groups=len(set(r["speaker"] for r in records if r["speaker"])),
                unique_texts=len(set(r["script"] for r in records)),
                any_train_match=sum(any(r[k] for k in f[:5]) for r in records),
                **{k:sum(bool(r[k]) for r in records) for k in f})

def bundle(data,bank,field,train):
    overlap=audit(data,bank,field,train)
    seen=set()
    for r in data:
        r["duplicate_pcm"]=r["pcm"] in seen
        seen.add(r["pcm"])
    stats=dict(
      queries=summarize([a for a in overlap if not a["word"]]),
      factory=summarize([a for a in overlap if a["word"] and a["word"] in {z["word"] for z in bank if z["role"]=="factory"}]),
      additional=summarize([a for a in overlap if a["word"] and a["word"] in {z["word"] for z in bank if z["role"]=="add"}]),
      old_spans_out_of_range=[c["tag"] for r in data for c in r["checks"] if "old_span" in c],
      span_count=sum(bool(c["span"]) for r in data for c in r["checks"]),
      training_rows=len(train),rows_for_text=sum(bool(t.get("ref")) for t in train.values()),
      rows_for_voice=sum(bool(t.get("speaker")) for t in train.values()),
      checks=sum(len(r["checks"]) for r in data),pcm_unique=len(seen))
    files={}
    def serialized(name, records):
        files[name]="".join(dump(r)+"\n" for r in records)
    serialized("meaning.refs.jsonl",[dict(id=r['id'],word=r['word'],audio=field[r["id"]]['audio'])
                                     for r in bank if r["role"]=="add"])
    serialized("meaning.inputs.jsonl",[dict(id=r['id'],audio=field[r["record"]]['audio']) for r in data])
    serialized("meaning.gold.jsonl",data)
    serialized("meaning.overlap.jsonl",overlap)
    stats["files"]={n:sha(v.encode()) for n,v in files.items()}
    return stats,files

def write(out,files):
    out.mkdir(parents=True,exist_ok=True)
    for name,s in files.items():
        p=out/name
        if p.exists():check(p.read_bytes()==s.encode(),"different existing output "+name)
    for name,s in files.items():
        p=out/name
        if not p.exists():
            with p.open("x",encoding="utf-8",newline="\n") as f:f.write(s)

def main():
    os.umask(0o077)
    check(Path.cwd().resolve()==ROOT,"run from bound root")
    parser=argparse.ArgumentParser()
    parser.add_argument("--run",default="",help="new optional directory below meaning")
    args=parser.parse_args()
    check(re.fullmatch(r"(?:[a-zA-Z0-9_][a-zA-Z0-9_-]*)?",args.run),"bad run directory")
    check(digest(PERMIT)==PERMIT_HASH,"R02 training permissions changed")
    approved=set(map(int,PERMIT.read_text().split()))
    hashes={name:h for h,name in [x.split("  ",1) for x in (HERE/"prepare.sha256").read_text().splitlines()]}
    check({"prepare.py","catalog.jsonl","bank.jsonl"}==set(hashes),"invalid precommit")
    validate(hashes)
    data=list(rows(HERE/"catalog.jsonl"))
    bank=list(rows(HERE/"bank.jsonl"))
    oldkeys(data)
    print("historical index resolved",len(data),len(bank),flush=True)
    field=collect(data,bank,approved)
    print("approved PCM verified",len(field),flush=True)
    train=training(bank,approved)
    print("training metadata selected",len(train),flush=True)
    stats,files=bundle(data,bank,field,train)
    stats["sources"]={str(p):digest(ROOT/p) for p in ["R06/learn.jsonl","R08/panel/augment.jsonl",
                       "../tiantai_ready_1214/train.jsonl","../tiantai_ready_1214/validation.jsonl",
                       "runs/R02_audit/train.ids","R08/meaning/prepare.sha256"]}
    files["meaning.summary.json"]=json.dumps(stats,ensure_ascii=False,sort_keys=True,indent=2)+"\n"
    write(HERE/args.run,files)
    print(dump(stats))

if __name__=="__main__":
    main()

