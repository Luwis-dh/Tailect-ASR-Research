"""Adversarial example construction, without recorded speech or model results.
All locations and values are synthetic. No project data or other tools required.
"""
from pathlib import Path
import json
import random
from collections import Counter

import check8 as c

HERE = Path(__file__).resolve().parent
N = 320
SEED = 820243
# The symbol pools are design variables, not a pronunciation guide.
ALPHABET = "日月山川花雨风雪行车铁水春夏秋冬蓝绿衣村早晚茶碗米面菜草牛羊鱼猫树叶"
OTHER = "甲乙丙丁戊己庚辛壬癸子丑寅卯辰巳午未申酉戌亥"


def measure(mode, count=N):
    r = random.Random(SEED)
    result = Counter(rows=count, any_flag=0, any_either_direction=0, planted_span=0,
                     same_both_directions=0, both_directions_planted=0)
    for _ in range(count):
        s = r.randrange(6, 24)
        base = "".join(r.choices(ALPHABET, k=46))
        # Return *alignment positions* of the affected interval, not phonetic boundaries.
        which = "gap"
        width = 6
        if mode == "no_change":
            width = 0
        if mode == "barely_short":
            width = 5
        if mode == "one_character_alphabet":
            base = base[:s - 2] + "甲" * 10 + base[s + 8:]
        if mode == "two_character_alphabet":
            base = "".join(r.choices(ALPHABET[:2], k=46))
        if mode == "unique":
            base = base[:s] + OTHER[:6] + base[s + 6:]
        insert = ""
        if mode == "interleaved":
            width = 10
            insert = base[s + 3] + base[s + 6]
        if mode == "three_characters_between":
            width = 13
            base = base[:s] + OTHER[:13] + base[s + 13:]
            insert = base[s + 5:s + 8]
        if mode == "invented":
            which = "addition"
            insert = OTHER[:width]
            width = 0
        if mode == "replacement":
            which = "rewrite"
            width = 8
            insert = OTHER[:width]
        if mode == "mixed":
            which = "burst"
            width = 10
            insert = OTHER[:5]
        if mode == "with_other_edits":
            insert = ""
        hyp = base[:s] + insert + base[s + width:]
        if mode == "with_other_edits":
            hyp = hyp[:s - 1] + "甲乙" + hyp[s + 1:]
        forward, reverse = [
            {z for z in c.find(base, hyp, rev) if z.lane == which} for rev in (False, True)
        ]
        exact = lambda z: (z.a, z.b, z.c, z.d) == (s, s + width, s, s + len(insert))
        result["any_flag"] += bool(forward)
        result["any_either_direction"] += bool(forward or reverse)
        result["planted_span"] += any(map(exact, forward))
        result["same_both_directions"] += bool(forward & reverse)
        result["both_directions_planted"] += any(map(exact, forward & reverse))
    return dict(result)


def probe():
    series = ("no_change", "barely_short", "unique", "common", "two_character_alphabet",
              "one_character_alphabet", "interleaved", "three_characters_between",
              "with_other_edits", "invented", "replacement", "mixed")
    signals = {k: measure(k) for k in series}
    assert signals["unique"]["both_directions_planted"] == N
    assert signals["no_change"]["any_either_direction"] == 0
    assert signals["barely_short"]["any_either_direction"] == 0
    assert signals["one_character_alphabet"]["any_flag"] == N
    assert signals["one_character_alphabet"]["both_directions_planted"] == 0
    assert signals["three_characters_between"]["any_either_direction"] == 0
    return dict(synthetic_only=True, seed=SEED, trials=N * len(series), signals=signals,
                code=c.sha(Path(c.__file__).read_bytes()), construction=c.sha(Path(__file__).read_bytes()))


if __name__ == "__main__":
    result = probe()
    c.publish(HERE / "pressure8.json", c.encode(result))
    print("[SYNTHETIC_CONTINUITY]", result["trials"], c.sha(c.encode(result)))

