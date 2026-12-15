"""CPU only. Train allowlist support audit, no model, no audio reads, no individual outputs.

Execute from the project root. --selfcheck uses only synthetic in-memory scripts.
Default output: runs/R03_order/support.json. All groups are aggregate counts.
"""
from __future__ import annotations
import argparse
import bisect
from collections import Counter, defaultdict
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import time
import unicodedata

ROOT=Path("/root/autodl-tmp")
TRAIN=ROOT/"tiantai_ready_1214/train.jsonl"
TRAIN_SHA="f7f17b8dbd9d6bde56fce9294465f64a1a40738e2ba361c5a174c7566771b66b"
ALLOW_SHA="97b52e82d7115cf6f258309c6d1c9f3bd7ac49bf5f3a5cf6bd1e612ab5e4842e"
QUERY_SOURCES=("yubao_sentence","scene","magic")
TAG="language Tiantai<asr_text>"
START=time.monotonic()


def check(ok,reason):
    if not ok:raise ValueError(reason)


def ram_mib():
    if os.name!="posix":return None
    import resource
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024 if sys.platform=="linux" else 1024**2),1)


def log(stage,**kw):
    print("[ORDER]",stage,json.dumps(dict(seconds=round(time.monotonic()-START,1),peak_MiB=ram_mib(),**kw),
                                  sort_keys=True,allow_nan=False),flush=True)


def train_metadata(path):
    """Incrementally decode one JSON array member at a time, retaining no whole file."""
    decoder=json.JSONDecoder()
    with path.open("r",encoding="utf-8") as fh:
        buf=fh.read(1<<20);pos=0
        check(buf.startswith("["),"metadata_start")
        pos=1
        while True:
            while pos<len(buf) and buf[pos] in " \t\r\n,":pos+=1
            if len(buf)-pos<32768:
                buf=buf[pos:]+fh.read(1<<20);pos=0
                while pos<len(buf) and buf[pos] in " \t\r\n,":pos+=1
            check(pos<len(buf),"short_metadata")
            if buf[pos]=="]":return
            while True:
                try:
                    item,end=decoder.raw_decode(buf,pos)
                    break
                except json.JSONDecodeError:
                    tail=fh.read(1<<20)
                    check(bool(tail) and len(buf)-pos<8<<20,"bad_metadata")
                    buf=buf[pos:]+tail;pos=0
            pos=end
            yield item


def normalize(s):
    return "".join(c for c in unicodedata.normalize("NFKC",s.casefold()) if c.isalnum())


def script(s):
    """Normalized alphanumerics and remaining lengths of contiguous Han runs (max 5)."""
    text=unicodedata.normalize("NFKC",s.casefold())
    widths=bytearray();run=0
    for c in reversed(text):
        run=min(5,run+1) if "\u4e00"<=c<="\u9fff" else 0
        if c.isalnum():widths.append(run)
    widths.reverse()
    return normalize(s),bytes(widths)


def speaker(raw,idx):
    key=str(raw or "").strip()
    low=key.casefold()
    if not key or low in {"unknown","none","null","nan","未知","无","unk","-"} or "unknown" in low:
        return 0
    return idx.setdefault(key,len(idx)+1)


def prior_membership(ids,durations,lineage):
    # Same shuffled duration blocks as R02 adapt.sample_at(...,offset=0,size=3600*32).
    order=sorted(ids);random.Random(1214).shuffle(order)
    by_len=defaultdict(list)
    for i in order:by_len[int(durations[i]*1.6)].append(i)
    blocks=[];tail=[]
    for b in by_len.values():
        m=len(b)//32*32
        blocks.extend(b[i:i+32] for i in range(0,m,32))
        tail.extend(b[m:])
    blocks.extend(tail[i:i+32] for i in range(0,len(tail),32))
    random.Random(1214+89).shuffle(blocks)
    j=set([k for b in blocks for k in b][:115200])
    check(len(lineage)==15360 and all(len(v) in (1,3) for v in lineage),"c1_shape")
    c={i for v in lineage for i in v[:2]}
    check(len(j)==115200 and len(c)==17761 and len(j|c)==116656 and (j|c)<=ids,"exposure_mismatch")
    return j|c


def read_inputs(r02):
    folder=r02/"runs/R02_audit"
    raw_ids=[int(t) for t in (folder/"train.ids").read_text().split()]
    check(raw_ids==sorted(set(raw_ids)) and
          hashlib.sha256(json.dumps(raw_ids).encode()).hexdigest()==ALLOW_SHA,"allowlist_signature")
    ids=set(raw_ids)
    times={};meta={};people={}
    for line,item in enumerate(train_metadata(folder/"train_private.json"),1):
        if line not in ids:continue
        check(item[0]==line and float(item[2])>0,"training_metadata_index")
        times[line]=float(item[2])
        if item[1] in QUERY_SOURCES:
            meta[line]=(item[1],speaker(item[5],people))
    check(line==129270 and times.keys()==ids,"metadata_count")
    prior=prior_membership(ids,times,json.loads((r02/"runs/R02_C1/lineage.json").read_text()))
    log("membership",allowed=len(ids),r02_unique=len(prior))
    magic=[];queries=[]
    h=hashlib.sha256()
    with TRAIN.open("rb") as f:
        for n,line in enumerate(f,1):
            h.update(line)
            if n not in meta:continue
            item=json.loads(line)
            k,person=meta[n]
            check(k in Path(item["audio"]).parts and item["text"].startswith(TAG),"source_or_label")
            text,width=script(item["text"][len(TAG):])
            if 1<=len(text)<=5:
                queries.append((k,text,person,n in prior))
            if k=="magic" and person and text:
                magic.append((text,width,person,times[n],n in prior))
    check(n==129270 and h.hexdigest()==TRAIN_SHA,"training_manifest_signature")
    summary=dict(allowed=len(ids),r02_unique=len(prior),not_seen=len(ids-prior),
                 known_magic_rows=len(magic),known_magic_speakers=len({r[2] for r in magic}),
                 training_sha=TRAIN_SHA,allowlist_sha=ALLOW_SHA)
    return magic,queries,summary


class Doc:
    __slots__=("text","width","voices","mask")
    def __init__(self,text,width):
        self.text=text;self.width=width;self.voices={};self.mask=0
    def add(self,width,who,duration):
        if width!=self.width:
            # A supported substring must stay inside a Han run across all retained readings.
            self.width=bytes(min(a,b) for a,b in zip(self.width,width))
        self.voices.setdefault(who,[]).append(duration)
        self.mask|=1<<who
    def parts(self,n):
        s=self.text
        for i in range(2,len(s)-n-1):
            if self.width[i]<n:continue
            k=s[i:i+n]
            # Count overlapping repeats as repeats as well.
            if s.find(k)==i and s.find(k,i+1)<0:yield i,k


def group_docs(rows,prior_only):
    documents={};donors=defaultdict(list)
    for text,width,who,sec,seen in rows:
        if prior_only and not seen:continue
        donors[who].append((sec,text))
        if len(text)<8:continue
        if text not in documents:documents[text]=Doc(text,width)
        documents[text].add(width,who,sec)
    for v in donors.values():v.sort()
    return list(documents.values()),donors


def donor_count(entries,dur,a,b=None):
    """Count distinct matched other scripts, capped at 3, in an inclusive time band."""
    seen=set()
    lo=bisect.bisect_left(entries,(dur*.8,))
    for j in range(lo,len(entries)):
        t,s=entries[j]
        if t>dur*1.25:break
        if a in s or (b and b in s):continue
        seen.add(s)
        if len(seen)>=3:return 3
    return len(seen)


def controls(doc,donors,a,b=None):
    one=three=0
    for who,durations in doc.voices.items():
        n=max(donor_count(donors[who],d,a,b) for d in durations)
        if n:one|=1<<who
        if n>=3:three|=1<<who
    return one,three


class Support:
    """Track exactly which single-speaker removals would break the C requirements."""
    __slots__=("docs","voices","solo","contexts")
    def __init__(self):
        self.docs=0;self.voices=0;self.solo={};self.contexts={}
    def add(self,mask,context):
        self.docs+=1;self.voices|=mask
        if mask.bit_count()==1:self.solo[mask]=self.solo.get(mask,0)+1
        self.contexts[context]=self.contexts.get(context,0)|mask
    def critical(self):
        speakers=self.voices.bit_count()
        if self.docs<3 or speakers<3 or len(self.contexts)<2:return None
        remove=self.voices if speakers==3 else 0
        for mask,count in self.solo.items():
            if self.docs-count<3:remove|=mask
        only=Counter(m for m in self.contexts.values() if m.bit_count()==1)
        for mask,count in only.items():
            if len(self.contexts)-count<2:remove|=mask
        return remove


def count_c(docs,n,bits=23):
    # Only a prefilter. Collisions can create false positives here but never in final C.
    slots=bytearray(1<<bits);mask=len(slots)-1
    for doc in docs:
        for _,key in doc.parts(n):
            k=hash(key)&mask
            if slots[k]<3:slots[k]+=1
    candidates={}
    for doc in docs:
        s=doc.text
        for i,key in doc.parts(n):
            if slots[hash(key)&mask]<3:continue
            if key not in candidates:candidates[key]=Support()
            candidates[key].add(doc.mask,s[i-2:i]+s[i+n:i+n+2])
    del slots
    out={}
    for name,stat in candidates.items():
        critical=stat.critical()
        if critical is not None:out[name]=critical
    return out


def add_d(mapping,word,voice_mask):
    if voice_mask.bit_count()<2:return False
    # If >=3 speakers support a document, any single one can be removed.
    must_keep=voice_mask if voice_mask.bit_count()==2 else 0
    mapping[word]=mapping.get(word,must_keep)&must_keep
    return True


def count_d(multi,donors,n,C):
    D={};D3={};num=num3=0
    for doc in multi:
        d=d3=False
        for _,key in doc.parts(n):
            if key not in C:continue
            one,three=controls(doc,donors,key)
            d|=add_d(D,key,one)
            d3|=add_d(D3,key,three)
        num+=int(d);num3+=int(d3)
    for m in (D,D3):
        for k in m:m[k]|=C[k]
    return D,D3,num,num3


def choose_pair(doc,D):
    # One pair per normalized script. Selection never uses the results of donor matching.
    picks=[(x,t) for n in range(1,6) for x,t in doc.parts(n) if t in D]
    if len(picks)<2:return None
    seed=hashlib.sha256(("R03-order|"+doc.text).encode()).digest()[:8]
    random.Random(int.from_bytes(seed,"big")).shuffle(picks)
    for j,(x,a) in enumerate(picks):
        for y,b in picks[j+1:]:
            if y>=x+len(a)+2:return a,b
            if x>=y+len(b)+2:return b,a
    return None


def pairs(multi,donors,D):
    counts={k:[0,0,0] for k in ("any","both_controls","both_three_controls")}
    for doc in multi:
        pair=choose_pair(doc,D)
        if not pair:continue
        one,three=controls(doc,donors,*pair)
        for name,m in (("any",doc.mask),("both_controls",one),("both_three_controls",three)):
            if m.bit_count()<2:continue
            counts[name][0]+=1
            counts[name][1]|=m
            counts[name][2]+=m.bit_count()
    return {k:dict(docs=n,distinct_speakers=m.bit_count(),speaker_doc_pairs=f) for k,(n,m,f) in counts.items()}


def coverage(queries,wordset=None):
    sel=[q for q in queries if wordset is None or q[1] in wordset]
    voices=[q for q in sel if q[2]]
    cross=[q for q in voices if wordset is None or not wordset[q[1]] & (1<<q[2])]
    def distinct(z):return len({q[1] for q in z})
    unseen=[q for q in sel if not q[3]]
    return dict(audio=len(sel),unique=distinct(sel),r02_unseen_audio=len(unseen),
                unique_with_r02_unseen_audio=distinct(unseen),
                unique_no_r02_reading_in_group=distinct(sel)-distinct(q for q in sel if q[3]),
                unknown_speaker_audio=len(sel)-len(voices),known_speaker_audio=len(voices),
                after_query_speaker_removal_audio=len(cross),after_query_speaker_removal_unique=distinct(cross))


def profile(magic,queries,prior_only=False,quiet=False,bits=23):
    docs,donors=group_docs(magic,prior_only)
    multi=[d for d in docs if d.mask.bit_count()>=2]
    full_C={};full_D={};full_D3={};tiers={}
    name="r02_context" if prior_only else "all_context"
    if not quiet:log(name,docs=len(docs),multi=len(multi))
    for n in range(1,6):
        C=count_c(docs,n,bits)
        D,D3,n_docs,n_docs3=count_d(multi,donors,n,C)
        tiers[str(n)]=dict(C=len(C),D=len(D),D3=len(D3),D_docs=n_docs,D3_docs=n_docs3)
        full_C.update(C);full_D.update(D);full_D3.update(D3)
        if not quiet:log(name,width=n,**tiers[str(n)])
        del C,D,D3
    # Query labels play no role in C/D or the fixed order pairs.
    order=pairs(multi,donors,full_D)
    nested={}
    for k in QUERY_SOURCES:
        q=[r for r in queries if r[0]==k]
        nested[k]={level:coverage(q,vocab) for level,vocab in
                   [("all",None),("C",full_C),("D",full_D),("D3",full_D3)]}
    return dict(long_scripts=len(docs),multi_speaker_scripts=len(multi),by_length=tiers,
                n_C=len(full_C),n_D=len(full_D),n_D3=len(full_D3),order=order,short_queries=nested)


def selfcheck():
    # Artificial speaker numbers. No use of manifests, audio, caches, credentials or external services.
    def row(text,who,seen=True,seconds=4.0):
        t,width=script(text)
        return t,width,who,seconds,seen
    a="甲乙商店丙丁花朵戊己"
    b="庚辛商店壬癸花朵子丑"
    c="寅卯商店辰巳花朵午未"
    d="申酉商店戌亥花朵天地"
    rows=[row(a,1),row(a,2),row(b,3),row(c,4),row(d,5,False)]
    for who in [1,2]:
        rows.extend([row(t,who) for t in ["河流","木头","水果"]])
    queries=[("magic","商店",1,True),("magic","商店",3,False),("scene","花朵",0,False)]
    # Force near-total hash collisions and require invariant exact counts.
    result=profile(rows,queries,quiet=True,bits=1)
    check(result==profile(rows,queries,quiet=True,bits=10),"hash_collision")
    check(result["order"]["both_three_controls"]["docs"]==1,"paired_control")
    q=result["short_queries"]["magic"]["D"]
    check((q["audio"],q["unique"],q["r02_unseen_audio"],q["after_query_speaker_removal_audio"])==
          (2,1,1,1),"cross_speaker_removal")
    old=profile(rows,queries,prior_only=True,quiet=True,bits=1)
    check(old["short_queries"]["magic"]["D"]["after_query_speaker_removal_audio"]==0,
          "three_document_requirement")
    check(result["short_queries"]["scene"]["D"]["unknown_speaker_audio"]==1,"unknown_speaker")
    doc=group_docs([row("甲乙商，店丙丁花朵戊己",1)],False)[0][0]
    check("商店" not in dict(doc.parts(2)).values(),"punctuation")
    repeated=group_docs([row("甲乙商店商店丙丁花朵",1)],False)[0][0]
    check("商店" not in dict(repeated.parts(2)).values(),"duplicate")
    check(donor_count([(3.1,"甲"),(3.2,"乙"),(3.5,"乙"),(4.9,"禁"),(5.,"丙"),(5.1,"丁")],
                      4.,"禁")==2,"duration_band_or_dedup")
    stat=Support()
    for m,ctx in [(2,"a"),(2,"a"),(4,"b"),(8,"b"),(16,"b")]:stat.add(m,ctx)
    check(stat.critical()==2,"context_counterfactual")
    print("[PASS] synthetic support, donor matching, exposure, exclusions, anonymous output")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--r02",type=Path,default=ROOT/"tt_asr_R01")
    p.add_argument("--selfcheck",action="store_true")
    args=p.parse_args()
    if args.selfcheck:return selfcheck()
    os.umask(0o077)
    folder=Path("runs/R03_order")
    check(folder.resolve().is_relative_to(ROOT) and not folder.is_symlink(),"wrong_output_root")
    magic,queries,meta=read_inputs(args.r02)
    log("approved",known_magic_rows=len(magic),queries=len(queries))
    folder.mkdir(exist_ok=True,parents=True)
    result=dict(schema=1,inputs=meta,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                definition="1-5 Han chars; >=8-char magic, distinct normalized contexts, known speakers; "
                           "C >=3 docs, >=3 speakers, >=2 environments; D and D3 require >=2 readers "
                           "with >=1 or >=3 distinct matching donor scripts each, duration ratio [0.8,1.25].")
    for name,flag in [("all_context",False),("r02_context",True)]:
        result[name]=profile(magic,queries,prior_only=flag)
        gc.collect()
        log(name+"_complete",order=result[name]["order"])
    result["peak_MiB"]=ram_mib()
    result["elapsed_seconds"]=round(time.monotonic()-START,2)
    tmp=folder/"support.json.tmp"
    with tmp.open("w",encoding="utf-8") as f:
        json.dump(result,f,sort_keys=True,indent=2,allow_nan=False)
        f.flush();os.fsync(f.fileno())
    os.replace(tmp,folder/"support.json")
    log("done")


if __name__=="__main__":main()
