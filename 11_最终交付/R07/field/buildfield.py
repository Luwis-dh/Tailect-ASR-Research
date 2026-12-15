"""Construct an old-data audit panel independent of ASR outputs. No evaluations are used in sampling."""
from fielddata import *
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein
# Explicit R05 blinded auditory spans in full recordings, copied from R05/mine/gold.jsonl.
REFS=[("零钱","q04",None),("爷爷","M048","q05"),("奶奶","q06",None),
      ("妻子","M020","q01"),("婆婆","M067","q03"),("公公","q02",None),("糍粑","Nvalidation-1922",None)]
SAFETY=r"\d{4,}|电话|地址|报警|银行卡|身份证|住址|联系|号码|微信号|密码|一一零|警察|手机号码|具体位置|派出所|[零〇一二三四五六七八九]{7}"
TRIGGER=r"爷爷|祖父|奶奶|祖母|老婆|妻子|媳妇|太太|婆婆|公公|零钱|找零|找钱|糍粑|糯米糍"
RELATED=r"亲属卡|挣钱|省钱|赚钱|钞票|老姨|老娘|姑姑|姑娘|儿媳|亲家|外公|外婆|奶娘|母鸡|老母|老爷|糯米|年糕|粽子|外祖|舅舅|奶粉"
WORDS=[w for w,_,_ in REFS]
def make():
    src=inventory()
    g=learn()
    audit=json.loads((HERE/"overlap.json").read_text())
    assert audit["learn"]==digest("R06/learn.jsonl") and audit["inventory"]==sorted(src)
    seen={z["sha"] for z in g}
    seen_ids={str(z["id"]) for z in g}
    seen_audio={z["audio"] for z in g}
    seen_sessions={parent(z["audio"]) for z in g}-{None}
    seen_scripts={norm(z["ref"]) for z in g}
    def disjoint(z):
        return (z["pcm"] not in seen and z["audio"] not in seen_audio and
                not (z["record"].startswith("train-") and z["record"][6:] in seen_ids)
                and z["pcm"] not in audit["train"] and z["ref"] not in seen_scripts)
    bytag={t:r for r in src.values() for t in r["origins"]}
    notes={}
    for z in rows(M/"gold.jsonl"):notes[(z["id"],z["q"])]=z
    cash={z["id"]:z for z in rows(M/"cashgold.v2.jsonl")}
    aliases={z["id"]:z for z in rows(M/"alias.audit.jsonl")}
    refs=[];evidence=[];blocked=set();avoid=set();qscript=set()
    for j,(word,tag,q) in enumerate(REFS,1):
        z=bytag[tag]
        assert disjoint(z) and not re.search(SAFETY,z["ref"])
        blocked.add(z["pcm"]);blocked.update(audit["internal"].get(z["pcm"],[]))
        qscript.add(z["ref"])
        if z["group"]:avoid.add(z["group"])
        rid=f"FR{j:02d}"
        if q:
            n=notes[(tag,q)]
            assert n["joint"] and n["qtitle"]==word and not n["ambiguous"]
            a,b=n["span"]
            x,h=wave(z["audio"])
            assert h==z["pcm"] and 0<=a<b<=len(x)/16000
            y=x[round(a*16000):round(b*16000)]
            assert len(y)>4000 and np.max(np.abs(y))>.005
            f=HERE/f"{rid}.wav"
            if not f.exists():sf.write(f,y,16000,subtype="FLOAT")
            assert np.array_equal(wave(f)[0],y)
            path=str(f)
        else:
            assert z["ref"]==word
            path=z["audio"];a,b=0,z["sec"]
        refs.append(dict(id=rid,word=word,audio=path))
        evidence.append(dict(id=rid,word=word,origin=tag,source=z["src"],seconds=round(b-a,4),
                full_utterance=q is None,span=[a,b],sha256=digest(path),same_magic_session_as_R06=z["group"] in seen_sessions,
                r06_contains_title=sum(word in r["ref"] for r in g),r06_isolated_title=sum(word==r["ref"] for r in g)))
    used=Counter()
    def include(z):
        if not disjoint(z):return "train_overlap"
        if z["pcm"] in blocked or z["ref"] in qscript:return "reference_or_script"
        if z["group"] and z["group"] in avoid:return "same_reference_session"
        if re.search(SAFETY,z["ref"]) or "110" in z["src"]:return "restricted"
        if z["sec"]>45:return "over45"
        return "eligible"
    pools=defaultdict(list)
    for z in src.values():
        status=include(z);used[status]+=1
        if status!="eligible":continue
        t=z["ref"]
        if re.search(TRIGGER,t):k="target_related"
        elif z["sec"]>30:k="full_long_control"
        elif z["src"] in ("douyin","luyin","scene","ttrjs"):k="other_natural"
        elif re.search(RELATED,t):k="confusable"
        else:k="other"
        pools[k].append(z)
    chosen=[]
    for k,quota in [("target_related",999),("full_long_control",3),("other_natural",999),("confusable",999),("other",10)]:
        candidates=sorted(pools[k],key=lambda v:key(v["pcm"]))
        count=min(quota,len(candidates),max(0,178-len(chosen)))
        if k=="target_related":assert count==len(candidates)
        chosen.extend([dict(z,selection=k) for z in candidates[:count]])
    chosen.sort(key=lambda v:key("order"+v["pcm"]))
    assert len(chosen)==len(set(r["audio"] for r in chosen))==len(set(r["pcm"] for r in chosen))
    script_count=Counter(r["ref"] for r in chosen)
    groups=Counter(r["group"] for r in chosen if r["group"])
    out=[];inputs=[]
    for i,z in enumerate(chosen,1):
        ident=f"FI{i:03d}"
        t=z["ref"];orig=z["origins"]
        target=[];amb=[];form=[];context=[]
        # Conservative meaning evaluation. References alone do not establish a surface pronunciation.
        if re.search(r"(?<!毛)(?<!老)爷爷|(?<!外)祖父",t):target.append("爷爷")
        if re.search(r"(?<!老)(?<!太)奶奶|(?<!外)祖母",t):target.append("奶奶")
        if re.search(r"老婆(?!婆)|妻子|(?<!儿)(?<!孙)媳妇|(?<!老)太太",t):target.append("妻子")
        if "糍粑" in t:target.append("糍粑")
        if "糯米糍" in t:amb.append("糍粑")
        if "婆婆" in t:amb.append("婆婆")
        if "公公" in t:amb.append("公公")
        if "毛爷爷" in t or "老爷爷" in t:context.append("grandpa_nonfamily")
        if "老奶奶" in t or "太奶奶" in t:context.append("grandma_extended")
        if "老婆婆" in t:context.append("elder_not_wife")
        if re.search("亲属卡",t):context.append("card_not_wife")
        if re.search("山阳公",t):context.append("title_not_father_in_law")
        if re.search(r"挣钱|赚钱|省钱|钞票",t):context.append("money_related")
        if "零钱" in t and not any(a in cash for a in orig):amb.append("零钱")
        if any(a in ("M003","M007","M022","A36") for a in orig):amb.append("妻子")
        if "M044" in orig:amb.append("爷爷")
        for tag in orig:
            if tag in cash:
                c=cash[tag];context.append(c["type"])
                if c["type"]=="cash":target.append("零钱")
                if c["joint"]:form.append("零钱")
                if c["uncertain"]:context.append("audio_uncertain")
            if tag in aliases:
                a=aliases[tag]
                if a["label"]=="y" and "妻子" in target:form.append("妻子")
                if a["label"]=="?":amb.append("妻子")
            for word,_,q in REFS:
                if not q or (tag,q) not in notes:continue
                note=notes[(tag,q)]
                if note["joint"] and not note["ambiguous"]:form.append(word)
            if (tag,"q02") in notes and notes[(tag,"q02")]["form"] and notes[(tag,"q05")]["semantic"]:
                context.append("grandpa_near_inlaw")
        # Same wording in another speaker's recording is allowed but marked, never counted as a new script.
        similar=process.extractOne(t,seen_scripts,scorer=Levenshtein.normalized_similarity)[1]
        assert similar<1.
        targets=sorted(set(target)-set(amb))
        inputs.append(dict(id=ident,audio=z["audio"]))
        out.append(dict(id=ident,ref=t,source=z["src"],record=z["record"],sec=z["sec"],sha=z["pcm"],
            origins=orig,selection=z["selection"],target=targets,ambiguous=sorted(set(amb)),form=sorted(set(form)),
            context=sorted(set(context)),script=key(t),same_script_count=script_count[t],
            known_session=bool(z["group"]),group=z["group"],same_session_R06=z["group"] in seen_sessions,
            same_session_panel=groups[z["group"]]>1,nearest_R06_script=round(float(similar),5)))
    assert len(out)==len(inputs)
    summary=dict(total=len(out),sec=round(sum(z["sec"] for z in out),2),max_sec=max(z["sec"] for z in out),
        sources=Counter(z["source"] for z in out),long=sum(z["sec"]>30 for z in out),
        long_positive=sum(z["sec"]>30 and bool(z["target"]) for z in out),
        words=Counter(w for z in out for w in z["target"]),forms=Counter(w for z in out for w in z["form"]),
        ambiguous=Counter(w for z in out for w in z["ambiguous"]),contexts=Counter(w for z in out for w in z["context"]),
        selection=Counter(z["selection"] for z in out),any_positive=sum(bool(z["target"]) for z in out),
        origin_counts=Counter(a[0] for z in out for a in z["origins"]),
        candidate_status=used,old_origin_overlap=sum(len(z["origins"])>1 for z in out),
        distinct_scripts=len(script_count),distinct_known_sessions=len(groups),same_session_R06=sum(z["same_session_R06"] for z in out),
        unknown_session=sum(not z["known_session"] for z in out),near_R06=sum(z["nearest_R06_script"]>=.8 for z in out),
        exact_train_pcm=len(set(src)&seen),extra_anchor_overlap=len(set(audit["train"])-seen),
        exact_anchor_in_inventory=len(audit["internal"]),references=evidence)
    print(json.dumps(summary,ensure_ascii=False))
    return refs,inputs,out,summary
if __name__=="__main__":
    refs,inputs,out,summary=make()
    lines("field.refs.jsonl",refs)
    lines("field.inputs.jsonl",inputs)
    lines("field.gold.jsonl",out)
    jdump("summary.json",summary)
