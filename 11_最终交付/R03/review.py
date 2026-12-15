"""Offline two-pass report with within-system conflicts and boundary alerts."""
import json
import sys
import review_pair as pair


def supplement(result):
    reasons = {}
    for r in result["review"]:
        reasons.setdefault((r["start"],r["end"]),[]).extend(r["reasons"])
    # Return no speculative additions to the transcripts. Long pauses can split
    # contradictory statements even when both systems agree on a primary text.
    for key, name in pair.NAMES.items():
        z=result[key]
        for segment in z["segments"][:z["returned_segments"] or 0]:
            period=(segment["start"],segment["end"])
            for field, warning in (("critical_conflict","整段与停顿复听的关键信息有冲突"),
                                   ("review_conflict","复听得到不同说法"),
                                   ("recovered","首轮未完成，改用分段重听"),
                                   ("used_parts","采用分段结果，需核对衔接"),
                                   ("boundary_start","片头有截断风险"),("boundary_end","片尾有截断风险")):
                if segment.get(field):
                    reasons.setdefault(period,[]).append(f"{name} {warning}")
    result["review"]=[dict(start=a,end=b,reasons=list(dict.fromkeys(r)))
                       for (a,b),r in sorted(reasons.items(),key=lambda item:-1 if item[0][0] is None else item[0][0])]
    return result


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    argv=sys.argv[1:] if argv is None else argv
    p=pair._Parser(description=pair.NOTICE, allow_abbrev=False)
    p.add_argument("audio",help="本机可读的录音")
    p.add_argument("--json",action="store_true",help="输出两份完整的监督结果及分歧时间范围")
    try:
        args=p.parse_args(argv)
    except ValueError:
        raw=pair.review(None)
        structured="--json" in argv
    else:
        raw=pair.review(args.audio)
        structured=args.json
    result=supplement(raw)
    print(json.dumps(result,ensure_ascii=False,allow_nan=False) if structured else pair.render(result))
    return 0 if result["complete"] else 2


if __name__=="__main__":
    raise SystemExit(main())
