"""Post-hoc error audit, no fitting. Aggregate only, no waveforms or sentences exported."""
from registerscore7 import *
from cumulative7 import read_ends

def run():
    sealed()
    assert {p:sha(L/f"register-{p}.npz") for p in PARTS}==json.loads((L/"register7.predictions.json").read_text())
    part="cold"
    a=dict(np.load(L/"register-cold.npz",allow_pickle=False))
    ids=a["ids"].tolist();words=a["words"].tolist()
    y,negative,trap,hy=truth(part,ids,words)
    gold=reads("R07/panel/cold.gold.jsonl")
    hyp={r["id"]:norm(r["text"]) for r in reads("R07/cold.R07.jsonl")}
    m=Memory()
    enrollments=read_ends("cold",True)
    supports_,keys,_,_=enroll(enrollments,m)
    old=torch.load("R06/tutor64.pt",weights_only=True,map_location="cpu")
    bank=words+[w for w in old["words"] if w not in words]
    tape=read_ends("cold")
    assert ids==tape["ids"].tolist() and words==enrollments["words"].tolist()
    i=words.index("柚子")
    neg=negative[:,i]
    oil=np.array(["油" in r["ref"] for r in gold])&neg
    out=dict(bank_size=len(bank),added=len(words),n=int(y[:,i].sum()),absent=int(neg.sum()),oil_reference=int(oil.sum()),
             negatives_with_oil_in_asr=int(sum(v and "油" in hyp[k] for k,v in zip(ids,neg))),traps=int(trap[:,i].sum()),
             in_ctc={c:c in m.matcher.clf[0] for c in "柚油子"},proxy=m.matcher.anonymous[i],
             actual_code=m.matcher.spellings[i],cases=[])
    for j in np.nonzero(y[:,i]&~hy["R07"][:,i])[0]:
        if "油" not in hyp[ids[j]]:continue
        lo,hi=tape["offsets"][j:j+2]
        h=torch.from_numpy(tape["h"][lo:hi].astype(np.float32))
        x=F.avg_pool1d(h.T[None],7,stride=1,padding=3,count_include_pad=False)[0].T
        all_sim=m.project(x)@keys.T
        s=all_sim.max(0)
        np.testing.assert_allclose(s[i],a["raw"][j,i],atol=1e-5)
        def top(v,vocab):
            return [[vocab[k],round(float(v[k]),5)] for k in np.argsort(-v)[:3]]
        peak=all_sim[all_sim[:,i].argmax()]
        d=dict(id=ids[j],rank74=int((s>s[i]).sum()+1),raw_nearest_all=top(s,bank),same_frame_rank=int((peak>peak[i]).sum()+1),
            same_frame_best=top(peak,bank),ranking={})
        for name in ("raw","anonymous","blind","joint","plain","guard"):
            v=a[name];score=v[j,i]
            c=v[:,i]>=score
            d["ranking"][name]=dict(score=round(float(score),5),rank=int(1+(v[j]>score).sum()),top=top(v[j],words),
                other_absent_at_least=int((neg&c).sum()),trap_at_least=int((trap[:,i]&c).sum()),true_oil_at_least=int((oil&c).sum()))
        out["cases"].append(d)
    out["compulsory_first"]={}
    for tag in ("raw","joint","blind","guard"):
        v=a[tag]
        k=v.argmax(1)
        ix=np.arange(len(ids))
        misses=y&~hy["R07"];absent=negative&~hy["R07"]
        out["compulsory_first"][tag]=dict(true=int(y[ix,k].sum()),misses=int(misses[ix,k].sum()),new_fp=int(absent[ix,k].sum()),
            traps=int(trap[ix,k].sum()),higher_scoring_absent_than_best_miss=int(((v>v[misses].max())&absent).sum()))
    with (L/"pomelo.results.json").open("x") as f:json.dump(out,f,indent=1,ensure_ascii=False)
    print(json.dumps(out,ensure_ascii=False))
if __name__=="__main__":run()
