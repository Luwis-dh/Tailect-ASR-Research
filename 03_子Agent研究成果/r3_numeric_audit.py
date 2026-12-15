"""R01 development-only post hoc diagnostic. Only anonymous totals to stdout.
Run beside the original two metric modules. No corpus or blind files are opened.
python -B r3_numeric_audit.py --run runs/<R01-folder> > runs/R03_audit/numeric.json
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

PLAN = "f7c426a0da93417ad69a88c29cf8f44c7b4969f4e59d7a21e7038be67cfffa70"
IDS = "5290fba0bbd5fe210391e39492738666172ceaa3229a28798ecd1fe83ce9e8ae"
SCRIPT = "a3e855c7cbbc23f0b1ccbb32ac4c16e8656983abd969ba4b269f1a7942021690"
METRIC = "2c10c0fc6669aeb26a4d2e1280464436da67dd586f0023fe4d798a303d7b558c"
PRED = {
    "base":"702e7a36ca7b56e11b9a1b975a1690bfc71a545008d65090f0c2da822916802d",
    "release":"b8053dbe0ce311ee29ee0d102240397354e65ff38dc7d3e143ba852b70863a0d",
    "v51":"e9b4308221c9394e8d173d7f460a2f437c903d540395578265a8785e8d1708cc",
    "vguard":"7fe10a89d2bb241cee874ac431a221b3d598476d4cae4a087f38b14240cd3abc",
}


def check(val):
    if not val:
        raise ValueError


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(root, name, expected=None):
    file = root / name
    check(file.is_file() and not file.is_symlink())
    raw = file.read_bytes()
    if expected:
        check(hashlib.sha256(raw).hexdigest() == expected)
    return json.loads(raw)


def num(s):
    return met.numbers(s)[0]


def full(seq, found):
    return met.lcs_size(seq, found) == len(seq)


def pair_counts(plan, refs, pred, table):
    d = Counter()
    for p in plan["pairs"]:
        case = p["case"]
        l, m, n, r = [p[k] for k in "LMNR"]
        clean = table[case]["pair.support"] == 1
        d["pairs"] += 1
        d["support_pairs"] += int(clean)
        d["pairs_ref_side_numbers"] += int(bool(num(refs[l])+num(refs[r])))
        d["pairs_solo_side_numbers"] += int(bool(num(pred[l]["hyp"])+num(pred[r]["hyp"])))
        d["pairs_two_exact_solos"] += int(all(num(refs[k]) == num(pred[k]["hyp"]) for k in (m,n)))
        check(num(refs[m]) and num(refs[n]) and not set(num(refs[m])) & set(num(refs[n])))
        masks = []
        for mode, a, b in (("mn",m,n),("nm",n,m)):
            job = case + "_" + mode
            check([x[0] for x in plan["jobs"][job]["spans"]] == [l,a,b,r])
            hyp = pred[job]["hyp"]
            left, right = num(refs[a]), num(refs[b])
            want, rev = left+right, right+left
            got, units = met.numbers(hyp)
            expected_units = met.numbers(refs[a])[1] + met.numbers(refs[b])[1]
            segmented = num(refs[l])+want+num(refs[r])
            fused = num("".join(refs[k] for k in (l,a,b,r)))
            projected = [v for v in got if v in set(want)]
            missing = sum((Counter(want)-Counter(got)).values())
            extra = sum((Counter(got)-Counter(want)).values())
            ordered, backward = full(want,got), full(rev,got)
            d["directions"] += 1
            d["not_ok"] += int(pred[job]["status"] != "ok")
            d["raw_exact_"+mode] += int(got == want)
            d["central_exact"] += int(got == want)
            d["segmented_full_ref_exact"] += int(got == segmented)
            d["perfect_fused_ref_would_fail_raw"] += int(fused != want)
            d["boundary_changes_fused_vs_segmented_ref"] += int(fused != segmented)
            d["projected_to_target_values_exact"] += int(projected == want)
            d["central_numbers_needed"] += len(want)
            d["central_numbers_missing_multiset"] += missing
            d["noncentral_or_extra_occurrences"] += extra
            d["both_solos_as_subsequences"] += int(full(left,got) and full(right,got))
            d["exclusive_opposite_order"] += int(backward and not ordered)
            d["ambiguous_both_orders"] += int(ordered and backward)
            d["same_bag_wrong_order"] += int(not missing and not extra and got != want)
            d["exact_opposite_order"] += int(got == rev)
            d["with_unit_targets"] += int(bool(expected_units))
            d["unit_targets_subsequence"] += int(bool(expected_units) and full(expected_units,units))
            d["ordered_values_but_unit_mismatch"] += int(ordered and not full(expected_units,units))
            d["support_directions"] += int(clean)
            d["support_ordered"] += int(clean and ordered)
            # Disjoint partition of directions under the frozen lexical parser.
            bucket = ("exact" if got == want else "ordered_with_extras" if ordered
                      else "missing_and_extra" if missing and extra else "missing_only" if missing
                      else "complete_bag_bad_order")
            d["partition_"+bucket] += 1
            masks.append((got == want,ordered,got == segmented,got == rev,got))
        x,y = masks
        check(int(x[0] and y[0]) == table[case]["pair.numeric_raw_both"])
        d["pair_both_exact"] += int(x[0] and y[0])
        d["pair_one_exact"] += int(x[0] != y[0])
        d["pair_both_ordered"] += int(x[1] and y[1])
        d["pair_both_segmented_ref"] += int(x[2] and y[2])
        d["pair_both_reversed_exact"] += int(x[3] and y[3])
        d["pair_same_output_numbers"] += int(x[4] == y[4])
        d["pair_same_nonempty_output_numbers"] += int(x[4] == y[4] and bool(x[4]))
    for cat in ("exact","ordered_with_extras","missing_and_extra","missing_only","complete_bag_bad_order"):
        d["partition_"+cat] += 0
    check(sum(v for k,v in d.items() if k.startswith("partition_")) == d["directions"] == 6)
    return dict(d)


def repeats(plan, refs, pred, table, basis):
    rows = {}
    for g in plan["triples"]:
        c = g["case"]
        d = Counter()
        labels = {k: met.norm(refs[g[k]] if basis == "ref" else
                              (pred[g[k]]["hyp"] if pred[g[k]]["status"] == "ok" else ""))
                  for k in "LMR"}
        eligible = bool(table[c][basis+".solo_support"])
        d["n"] = 1
        d["solo_supported"] = int(eligible)
        quant = {}
        ok = True
        for mode in ("mid","twice","zero"):
            job = c + "_" + mode
            hyp = met.norm(pred[job]["hyp"])
            matcher, _ = ret.matching(labels,hyp)
            hits = [matcher("M"*i) for i in (1,2,3)]
            if hits[0] is None:
                check(not eligible)
                d[mode+"_ineligible"] += 1
                continue
            check(hits[0] >= hits[1] >= hits[2])
            count = sum(hits)
            quant[mode] = count
            ok = ok and pred[job]["status"] == "ok"
            expected = 2 if mode == "twice" else 1
            if eligible:
                check(table[c][basis+".hit."+mode] == int(count>=expected))
            d[mode+"_not_ok"] = int(pred[job]["status"] != "ok")
            for i in range(4):
                d[mode+"_"+str(i)+("_or_more" if i==3 else "")] = int(count==i)
            if mode == "twice":
                literal = hyp.count(labels["M"])
                d["literal_twice_exactly_two"] = int(literal == 2)
                d["literal_twice_three_or_more"] = int(literal >= 3)
                d["twice_at_least_two_with_flanks_in_order"] = int(matcher("LMMR") == 1)
        if eligible:
            orig = quant["mid"]==1 and quant["twice"]>=2 and quant["zero"]==0
            check(int(orig) == table[c][basis+".count_correct"])
            d["original_count_correct"] = int(orig)
            d["matched_zero_one_two_all_ok"] = int(ok and orig and quant["twice"]==2)
        rows[c] = d
    return rows


def total(rows, keys):
    return {k:sum(rows[c][k] for c in keys) for k in sorted({k for c in keys for k in rows[c]})}


def audit(root):
    check(not root.is_symlink())
    binding = read(root,"binding.json")
    check(binding["scope"]=={"scope":"dev","id_digest":IDS} and binding["plan"]==PLAN)
    check(binding["script"]==SCRIPT and binding["metrics"]==METRIC)
    summary = read(root,"summary.json")
    check(summary["binding"]==binding and all(summary["prediction_sha256"][k]==v for k,v in PRED.items()))
    plan = read(root,"plan_private.json")
    check(ret.digest(plan)==PLAN and len(plan["jobs"])==246 and len(plan["triples"])==24)
    refs = {k:v["ref"] for k,v in plan["clips"].items()}
    results, allrows = {}, {}
    for tag,h in PRED.items():
        pred = read(root,tag+"_private.json",h)
        check(pred.keys()==plan["jobs"].keys())
        table,_ = ret.evaluate(plan,pred)
        check(ret.aggregate(table) == summary["models"][tag]["metrics"])
        results[tag] = {"numbers":pair_counts(plan,refs,pred,table)}
        allrows[tag] = {}
        for basis in ("ref","self"):
            rows = repeats(plan,refs,pred,table,basis)
            allrows[tag][basis] = rows
            results[tag][basis] = {"all":total(rows,rows),
                "supported":total(rows,[c for c,d in rows.items() if d["solo_supported"]])}
    for basis in ("ref","self"):
        for other in ("v51","vguard","base"):
            subsets = [allrows[k][basis] for k in ("release",other)]
            keys = [c for c in subsets[0] if all(s[c]["solo_supported"] for s in subsets)]
            for tag,rows in zip(("release",other),subsets):
                results[tag][basis]["common_release_"+other] = total(rows,keys)
    return {"protocol":"R01_posthoc_numeric_v1","plan_sha256":PLAN,"source_sha256":sha(__file__),
            "original_metrics_reproduced":True,"models":results}


def selftest():
    check(num("三点四点")==num("三斤四元") and num("三四")!=num("三")+num("四"))
    check(num("一")==[] and num("1")==["1"])
    labels = {"L":"天气不错","M":"快来吃饭","R":"起风回家"}
    for j in range(4):
        fn,_ = ret.matching(labels,labels["L"]+labels["M"]*j+labels["R"])
        check(sum(fn("M"*i) for i in (1,2,3))==j)
    return {"synthetic_smoke":True}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--run",type=Path)
    group.add_argument("--self-test",action="store_true")
    args=parser.parse_args()
    try:
        import r3_retention as ret
        met=ret.met
        check(sha(ret.__file__)==SCRIPT and sha(met.__file__)==METRIC)
        result=selftest() if args.self_test else audit(args.run)
        print(json.dumps(result,sort_keys=True,allow_nan=False))
    except Exception as exc:
        print("audit failed:",type(exc).__name__,file=sys.stderr)
        sys.exit(1)
