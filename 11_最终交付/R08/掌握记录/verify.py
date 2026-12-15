"""只用授权旧词表和明确虚构的增量。临时目录在退出时回收。绝不读取正式增量或实际个人听记。"""
from __future__ import annotations

import argparse
import csv
import json
import re
import tempfile
from copy import deepcopy
from pathlib import Path

import build

FAKE = "虚构核查甲"
NEW = "虚构核查乙"
OUTSIDE = "虚构手记丙"
UNUSED = "虚构保密字段仅供测试"
HIST_SHA = "24ff86585b35fc6367c40bee072e0997d3056c4eff3c50506f87d93c4386c83a"


def fake_scores():
    return {
        "schema": "r08.words.1",
        "rows": [
            {
                "word": FAKE, "panel": "core", "support": "lexical", "n": 5, "total": 15,
                "V51": {"hit": 1, "fp": 1}, "R06": {"hit": 2, "fp": 1},
                "R07": {"hit": 3, "fp": 0}, "R08": {"hit": 4, "fp": 1},
                "sound": {"hit": 3, "fp": 2},
                "strata": {
                    "different_held": {"n": 3, "V51": 1, "R06": 1, "R07": 2, "R08": 2, "sound": 2},
                    "same_id": {"n": 1, "R08": 1, "sound": 1},
                    "unverified": {"n": 1, "R08": 1, "sound": 0},
                    "fresh": {"n": 1, "R08": 1, "sound": None},
                },
                "evidence": "完全虚构的分层样例，无实际新声新稿证据。",
                "note": "仅模拟渲染。题面命中不能代替理解。",
            },
            {
                "word": FAKE, "panel": "cut", "support": "crop", "n": 2, "total": 7,
                "V51": None, "R08": {"hit": 0, "fp": 0}, "sound": {"hit": 1, "fp": 2},
                "strata": {"different_held": {"n": 0, "R08": 0}, "fresh": None},
            },
            {
                "word": NEW, "panel": "general", "bank": "factory", "support": "factory", "n": 0,
                "R08": {"hit": 0, "fp": 1}, "sound": None,
                "note": "</script><script>window.fakeInjection=true</script>",
                "evidence": "=虚构的专项说明",
            },
        ],
    }


def fake_desk():
    # 模拟对比台导出的完整结构。姓名、原话和自由备注都以虚构标记代替，页面不显示这些列。
    first = {
        "run": "20200101_120000_ffffffffffff", "name": UNUSED, "created": "2020-01-01", "index": 0,
        "start": 0.0, "end": 1.0, "vote": "R08 更准", "person": "换人", "scene": "自然对话",
        "heard": "说了这个词", "meaning": "意思正确", "word": OUTSIDE, "edit": UNUSED,
        "dialect": UNUSED, "same": True, "pcm_sha256": "f" * 64, "personal_id": None, "factory": False,
    }
    second = {**first, "index": 1, "start": 1.0, "end": 2.0, "heard": "近音异义", "meaning": "误添"}
    return {"rows": [first, second], "missing": 1}


def expect_bad(fn):
    try:
        fn()
    except (ValueError, FileExistsError):
        return
    raise AssertionError("应拒绝的输入得到了处理")


def checks(tmp):
    history = tmp / "历史"
    counts = build.generate([], history)
    assert counts == {
        "headingCount": 1955, "surveyRows": 2170, "inventoryRows": 115, "copyPairs": 11,
        "vocabulary": 1135, "characters": 976, "sentences": 48, "reviewedWords": 87,
        "listenableWords": 33, "evaluatedWords": 0, "newWords": 0, "panelRows": 0,
    }
    assert build.verify(history) == counts
    meta = json.loads((history / "校验.json").read_bytes())
    assert build.sha_value(meta["history"]) == HIST_SHA
    assert not meta["increments"]
    raw = (history / "掌握记录.json").read_bytes()
    assert not re.search(rb"test-\d+", raw)
    terms = {t["word"]: t for t in json.loads(raw)["terms"]}
    assert len(terms) == 1955
    assert all(w not in terms for w in (FAKE, NEW, OUTSIDE))
    assert all("tests" not in t for t in terms.values())
    assert sum("r06" in t for t in terms.values()) == 144
    assert sum("r07" in t for t in terms.values()) == 78
    assert sum(bool(t.get("meaning", {}).get("nearFoil")) for t in terms.values()) == 3
    assert sum(not t.get("survey") for t in terms.values()) == 16
    assert sum(len(t.get("survey", [])) > 1 for t in terms.values()) == 231
    assert sum(len(t.get("meaning", {}).get("listen", [])) for t in terms.values()) == 69
    assert sum(t.get("meaning", {}).get("all", 0) for t in terms.values()) == 440
    assert terms["棚"]["survey"][0]["kind"] == "单字题"
    assert {o["kind"] for o in terms["花"]["survey"]} == {"单字题", "词题"}
    assert "survey" not in terms["麻糍"]
    for t in terms.values():
        for o in t.get("survey", []):
            if o.get("inventory"):
                assert set(o) == {"title", "kind", "inventory"}
    old = [h for t in terms.values() for h in t.get("history", [])]
    assert len(old) == 444
    for label, n, r7 in (("新句", 2034, 1808), ("定向干扰", 982, 10), ("新增", 50, 35)):
        block = [z for z in old if z["panel"] == label]
        assert (sum(z.get("n", 0) for z in block), sum(z.get("R07", 0) for z in block)) == (n, r7)
    before = {p.name: build.digest(p.read_bytes()) for p in history.iterdir()}
    expect_bad(lambda: build.generate([], history))
    repeat = tmp / "历史复算"
    build.generate([], repeat)
    assert before == {p.name: build.digest(p.read_bytes()) for p in repeat.iterdir()}
    assert before == {p.name: build.digest(p.read_bytes()) for p in history.iterdir()}
    (repeat / "词条.csv").write_bytes(b"deliberately altered only in a temporary test copy")
    expect_bad(lambda: build.verify(repeat))
    simulated = tmp / "虚构增量.json"
    simulated.write_text(build.compact(fake_scores()), encoding="utf-8-sig")
    mock = tmp / "纯模拟"
    stats = build.generate([simulated], mock)
    assert (stats["headingCount"], stats["newWords"], stats["evaluatedWords"], stats["panelRows"]) == (1957, 1, 2, 3)
    assert build.verify(mock) == stats
    with (mock / "评测.csv").open(encoding="utf-8-sig", newline="") as f:
        extra = list(csv.DictReader(f))
    assert len(extra) == 8
    assert any(z["word"] == NEW and z["evidence"].startswith("'=") for z in extra)
    assert any(z["stratum"] == "fresh" and z["sound_hit"] == "" and z["R08_hit"] == "1" for z in extra)
    assert any(z["panel"] == "cut" and z["R08_hit"] == "0" and z["V51_hit"] == "" for z in extra)
    assert all(not z["R08_fp"] for z in extra if z["stratum"] != "全部")
    assert build.verify(history) == counts and FAKE.encode() not in (history / "index.html").read_bytes()
    expect_bad(lambda: build.assemble([simulated, simulated]))
    sample = fake_scores()["rows"][0]
    for change in (
        {"n": -1}, {"n": True}, {"n": 3.5}, {"total": 2}, {"word": " "}, {"support": ""},
        {"panel": "phone"}, {"panel": "电话"}, {"unexpected": "原文"}, {"word": "x\ny"},
        {"R08": {"hit": 6}}, {"sound": {"hit": 2, "fp": 11}}, {"R06": {"fp": -1}},
        {"strata": {"same_id": {"n": 1, "R08": 2}}},
        {"strata": {"same_id": {"n": 4, "R08": 1}}},
        {"strata": {"全部": {"n": 5}}}, {"strata": {"phone": {"n": 2}}},
    ):
        expect_bad(lambda: build.summary_row({**deepcopy(sample), **change}, "虚构"))
    assert build.summary_row({"word": NEW, "n": 0, "panel": "虚构自定义", "support": "虚构"}, "空组")["bank"] == "new"
    private = tmp / "虚构的个人导出.json"
    private.write_text(build.compact(fake_desk()), encoding="utf-8")
    expect_bad(lambda: build.read_extra(private))
    malformed = tmp / "虚构重复键.json"
    malformed.write_text('{"schema":"r08.words.1","schema":"x","rows":[]}', encoding="utf-8")
    expect_bad(lambda: build.read_extra(malformed))
    return history, mock, private


def browser_checks(history, mock, private):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="msedge", headless=True)
        ctx = browser.new_context(offline=True, viewport={"width": 1380, "height": 860}, accept_downloads=True)
        page = ctx.new_page()
        errors, network = [], []
        page.set_default_timeout(4500)
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("console", lambda message: errors.append(message.text) if message.type == "error" else None)
        page.on("request", lambda req: network.append(req.url) if not req.url.startswith(("file:", "blob:", "data:")) else None)
        page.on("dialog", lambda event: event.accept())

        def load(folder):
            page.goto((folder / "index.html").as_uri(), wait_until="load")
            assert page.locator("#body h2").count() == 1
            assert page.locator("#page").inner_text().startswith("1 / ")

        def article():
            return page.locator("#body").inner_text()

        def query(q):
            page.fill("#query", q)

        def import_file(selector, src):
            page.set_input_files(selector, src)
            page.wait_for_function("document.getElementById('message').textContent.length>0")

        def no_overflow():
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth+1")

        load(history)
        assert page.locator("#found").inner_text() == "1,955 个题面"
        assert page.is_hidden("#panel")
        page.click("#next")
        assert page.inner_text("#page") == "2 / 109"
        page.click("#prev")
        query("柚子")
        assert "2 / 4" in article() and "旧审" in article()
        query("油")
        assert page.inner_text("#body h2") == "油" and "单字题" in article()
        query("花")
        assert page.locator("#body .tile").count() == 2 and "单字题" in article() and "词题" in article()
        query("H13")
        assert page.inner_text("#body h2") == "水果"
        page.click("#listenOpen")
        assert "H13" in page.inner_text("#listenCurrent")
        assert "先听再对照.cmd" in page.inner_text("#paths") and "只看意思来辨音.cmd" in page.inner_text("#paths")
        page.click("#listening [data-close]")
        page.click("#reset")
        page.select_option("#source", "duplicate")
        assert page.inner_text("#found") == "11 个题面"
        assert "增益副本" in article()
        page.click("#reset")
        page.select_option("#source", "outside")
        assert page.inner_text("#found") == "16 个题面"
        page.click("#reset")
        page.select_option("#condition", "oldFoil")
        assert page.inner_text("#found") == "3 个题面"
        page.click("#reset")
        page.click('[data-id="local"]')
        assert page.inner_text("#found") == "33 个题面"
        page.click("#reset")
        query(OUTSIDE)
        assert page.inner_text("#found") == "0 个题面"
        page.click("#notesOpen")
        import_file("#deskFile", private)
        assert "已载入 2 条" in page.inner_text("#message") and "不同音频 1 份" in page.inner_text("#noteCount")
        page.click("#showPersonal")
        assert "2 条" in article() and "涉及 1 份不同音频" in article() and "近音异义" in article()
        assert UNUSED not in page.content() and "f" * 64 not in page.content()
        page.click("#notesOpen")
        bad_desk = fake_desk()
        bad_desk["rows"][1]["index"] = 0
        import_file("#deskFile", {"name": "虚构重复.json", "mimeType": "application/json",
                                  "buffer": build.compact(bad_desk).encode()})
        assert "已有内容已保留" in page.inner_text("#message") and "对比台 2 条" in page.inner_text("#noteCount")
        page.fill("#manualWord", NEW)
        page.select_option("#f_person", "换人")
        page.select_option("#f_scene", "新句")
        page.select_option("#f_heard", "近音异义")
        page.click("#manual button[type=submit]")
        assert "手记 1 条" in page.inner_text("#noteCount")
        with page.expect_download() as event:
            page.click("#exportManual")
        downloaded = event.value
        raw = downloaded.path().read_bytes()
        saved = json.loads(raw)
        assert saved["schema"] == "r08.notes.1" and len(saved["rows"]) == 1
        assert saved["rows"][0]["word"] == NEW and OUTSIDE.encode() not in raw
        assert b"sha256" not in raw and b"run" not in raw and UNUSED.encode() not in raw
        page.click("#clearManual")
        page.click("#clearDesk")
        page.click("#personal [data-close]")
        page.click("#notesOpen")
        import_file("#manualFile", {"name": "虚构手记.json", "mimeType": "application/json", "buffer": raw})
        page.click("#showPersonal")
        assert page.inner_text("#found") == "1 个题面" and NEW in article()
        page.reload()
        assert OUTSIDE not in page.content() and NEW not in page.content()
        assert page.evaluate("localStorage.length+sessionStorage.length") == 0

        load(mock)
        assert page.evaluate("window.fakeInjection === undefined")
        query(FAKE)
        assert "4 / 5" in article() and "1 / 10" in article() and "自动剪词" in article()
        page.click('[data-id="fresh"]')
        assert "新声新稿" in article() and "自动剪词" not in article()
        page.select_option("#panel", "cut")
        assert page.inner_text("#found") == "0 个题面"
        page.click("#reset")
        page.select_option("#condition", "soundmore")
        assert page.inner_text("#found") == "1 个题面" and "自动剪词" in article()
        page.click("#reset")
        query(NEW)
        assert "本组没有正例" in article() and "1 次" in article() and "<script>" in article()
        assert "undefined" not in article()
        page.click("#reset")
        page.set_viewport_size({"width": 390, "height": 844})
        query(FAKE)
        no_overflow()
        page.click("#list .result")
        no_overflow()
        assert page.is_visible("#detail") and page.is_hidden("aside") and "换组留人" in article()
        assert page.evaluate("Array.from(document.querySelectorAll('.sheet')).every(x=>x.scrollWidth<=x.clientWidth+1)")
        page.click("#back")
        assert page.is_visible("aside") and page.is_hidden("#detail")
        page.set_viewport_size({"width": 320, "height": 610})
        no_overflow()
        page.click("#notesOpen")
        no_overflow()
        page.click("#personal [data-close]")
        page.set_viewport_size({"width": 1180, "height": 720})
        no_overflow()
        page.click("#helpOpen")
        assert "分层" in page.inner_text("#help")
        page.click("#help [data-close]")
        assert not errors, errors
        assert not network, network
        print("离线浏览器核查通过。Edge", browser.version, "无外部请求。")
        ctx.close()
        browser.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--browser", action="store_true", help="用本机 Edge 与 Python Playwright 验证交互")
    a = p.parse_args()
    with tempfile.TemporaryDirectory(prefix=".纯模拟验收-", dir=build.HERE) as temp:
        history, mock, private = checks(Path(temp))
        print("历史清点、逐词计数、缺值、去重、拒绝覆盖与纯模拟增量核查通过。")
        if a.browser:
            browser_checks(history, mock, private)


if __name__ == "__main__":
    main()
