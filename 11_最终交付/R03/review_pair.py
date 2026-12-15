"""Offline listening aid for the Linux R03 installation. Python 3.10+.

python -B review_pair.py /local/audio.wav [--json]
Exit 0 means both runs finished on matching timelines. It says nothing about
accuracy. Exit 2 means at least one run, input or timeline check failed.
Only the comparisons use normalization. No candidate is edited or selected.
"""
import argparse
from difflib import SequenceMatcher
import json
import math
import os
from pathlib import Path
import re
import selectors
import signal
import stat
import subprocess
import sys
import time
import unicodedata


HERE = Path(__file__).resolve().parent
NAMES = {'guard51': 'guard51（Tailect v5.1 权重，R03 流程）',
         'r03': 'R03 F1（4000 步）'}
NOTICE = ('仅供对照回听，不选稿、不合并。两版都可能漏识或多识。'
          '两版一致或没有提示，也不能确认正确。时间范围按整段标记。')

# Features are deliberately conservative. Literal 一 in 一下、一样、一起 etc.
# and the decoder's generic [不确定] are particularly noisy review triggers.
_DIGIT = str.maketrans('零〇幺一二两三四五六七八九', '0011223456789')
_SCALE = {'十': 10, '百': 100, '千': 1000, '万': 10000, '亿': 100000000}
_NUM = r'[0-9零〇幺一二两三四五六七八九十百千万亿]+'
_NUMBER = re.compile(_NUM + r'(?:[.点][0-9零〇一二三四五六七八九]+)?')
_UNIT = re.compile(
    r'公斤|千克|公里|千米|厘米|公分|毫米|平方米|平方|毫升|毫克|小时|钟头|'
    r'分钟|秒钟|块钱|元钱|点钟|个月|星期|礼拜|kg|km|cm|mm|ml|'
    r'[元块角毛分钱斤两克吨米里升度岁年月份日号周天晚夜点时秒刻%成折个口人位'
    r'只条张辆台件套间本瓶箱袋包碗杯头次趟遍回步层楼路班站家户名支根枚串把倍]'
)
_ALIASES = dict(公斤='千克', kg='千克', 公里='千米', km='千米', 公分='厘米',
                cm='厘米', mm='毫米', ml='毫升', 钟头='小时', 秒钟='秒',
                块钱='元', 元钱='元', 块='元', 毛='角', 点钟='点', 时='点', 礼拜='星期')
_CHANGE = re.compile(
    r'不对(?:不对)?|说错(?:了)?|讲错(?:了)?|说反了|口误|更正|纠正|'
    r'改(?:成|为|到|口)|换成|应该是|我是说|重新说|重说|不是(?=.{1,20}?(?:而是|[，,]是))|'
    r'(?<=[，,。…])不(?=[，,。…])'
)
_NEG = re.compile(
    r'还没(?:有)?|没(?:有)?|不能|不可以|不要|不会|不是|不|甭|勿|'
    r'(?<![特分区鉴差告个性离类识])别(?![人处的家])|莫(?!名)|未(?!来)|'
    r'无(?![论锡所谓])|(?<!除)非(?![常得])|否认|拒绝'
)
_APPROX = re.compile(r'大概|大约|差不多|约莫|大致|将近|至少|至多|不到|超过|'
                     r'约(?=[0-9一半几])|(?<=[0-9年月日天时点分秒半斤元钱块米里岁个钟号kgm])(?:左右|上下|前后)')


def _value(match):
    """Canonicalize common numeral spellings for comparison, never for display."""
    raw = match[0]
    if raw == '一' and len(match.string) > 1:
        return raw
    front, dot, fraction = raw.replace('点', '.').partition('.')
    front = front.translate(_DIGIT)
    if front.isdigit():
        return front + dot + fraction.translate(_DIGIT)
    total = section = 0
    digits = ''
    for ch in front:
        if ch.isdigit():
            digits += ch
            continue
        if len(digits) > 15:
            return raw
        factor = _SCALE[ch]
        section += int(digits or '1') * factor if factor < 10000 else int(digits or '0')
        if factor >= 10000:
            total += (section or 1) * factor
            section = 0
        digits = ''
    if len(digits) > 15:
        return raw
    # Leave ambiguous shorthand such as 二百三 distinct from 二百零三.
    if len(digits) == 1 and front[-2] in '百千万亿':
        return front
    return str(total + section + int(digits or '0')) + dot + fraction.translate(_DIGIT)


def _normalize(text):
    s = unicodedata.normalize('NFKC', text).lower()
    s = re.sub(r'\s+|\[(?:不确定|听不清)\]', '', s)
    # Protect compound units before parsing Chinese number scales.
    s = s.replace('千克', '公斤').replace('千米', '公里')
    s = re.sub(r'百分之(' + _NUMBER.pattern + r')', r'\1%', s)
    s = re.sub(r'(?<=\d),(?=\d{3}(?:\D|$))', '', s)
    s = re.sub(r'(?<!\d)([01]?\d|2[0-3]):([0-5]\d)(?!\d)',
               lambda m: f'{int(m[1])}点{int(m[2])}分', s)
    # A 点 before an explicit minute count is a time separator.
    s = re.sub(r'点(?=' + _NUM + r'分)', '时', s)
    s = _NUMBER.sub(_value, s).replace('点半', '点30分')
    s = re.sub(r'(?<=[时点])0(?=\d分)', '', s)
    s = re.sub(r'([0-9]+|一)(斤|公斤|千克|米|小时|天|年|个月)半',
               lambda m: ('1' if m[1] == '一' else m[1]) + '.5' + m[2], s)
    return re.sub(r'半个?(?=小时|斤|公斤|千克|米|天|年)', '0.5', s)


def _quantities(s):
    numbers, modifiers = [], []
    for m in re.finditer(r'\d+(?:\.\d+)?|一|半', s):
        tail = s[m.end():m.end()+8]
        mod = tail[:1] if tail.startswith(('来', '多', '余')) else ''
        unit = _UNIT.match(tail[len(mod):])
        before = s[max(0, m.start()-1):m.start()]
        if not unit and m[0] in ('一', '半') and before not in ('第', '期', '周', '拜', '之'):
            continue
        u = unit[0] if unit else ''
        if u and tail[len(mod)+len(u):].startswith('多'):
            mod = '多'
        numbers.append(('1' if m[0] == '一' else m[0], _ALIASES.get(u, u)))
        if mod:
            modifiers.append((len(numbers), mod))
    return numbers, modifiers


def _features(s):
    numbers, modifiers = _quantities(s)
    rough = ['约' if v in ('大概', '大约', '差不多', '约莫', '大致', '左右', '上下', '前后')
             else v for v in _APPROX.findall(s)]
    changes = ['改' if v.startswith('改') else v for v in _CHANGE.findall(s)]
    # 差不多、不到 and 不对 are already accounted for.
    neg = _NEG.findall(_APPROX.sub(' ', s).replace('不对', ' '))
    neg = [v.replace('没有', '没').replace('不可以', '不能') for v in neg]
    return (neg, changes, numbers, (rough, modifiers))


def _plain(s):
    return ''.join(c for c in s if c.isalnum())


def _moved_negation(x, y):
    # The same number of negatives can reverse two otherwise identical clauses.
    left, right = _plain(x), _plain(y)
    if left == right or not _NEG.search(left) or not _NEG.search(right):
        return False
    return (_NEG.sub('', left) == _NEG.sub('', right)
            and _NEG.sub('|', left) != _NEG.sub('|', right))


def _gap(a, b):
    """Require an actual run of extra characters, not ordinary substitutions."""
    x, y = sorted((_plain(a), _plain(b)), key=lambda t: (len(t), t))
    if not x:
        return bool(y)
    if len(y) - len(x) < 3:
        return False
    # The normal call is on a single <= 25 s segment. Bound diff work on
    # unusually long whole transcripts passed to the public flags() helper.
    if len(y) > 3000:
        return len(y) - len(x) >= max(10, len(y) // 5)
    long = a if len(_plain(a)) == len(y) else b
    clauses = {_plain(c) for c in re.split(r'[。！？，,.!?；;…]', long)}
    for op, i, j, k, l in SequenceMatcher(None, x, y, autojunk=False).get_opcodes():
        if op not in ('insert', 'replace') or l-k - (j-i) < 3:
            continue
        extra = y[k:l]
        if re.fullmatch(r'(?:[嗯呃哦啊哎呀吧呢嘛哈啦]|那个|这个|就是)+', extra):
            continue
        if (op == 'insert' and (len(extra) >= 4 or extra in clauses)
                or l-k - (j-i) >= 7 and (j-i <= 2 or len(y) >= 2*len(x))):
            return True
    return False


def flags(a: str, b: str) -> list[str]:
    """Return listening cues for two transcripts. No model or audio is needed."""
    x, y = _normalize(a), _normalize(b)
    if x == y:
        return []
    if not _plain(x) or not _plain(y):
        return ['一版无可辨文字，核查漏识或多识'] if _plain(x) or _plain(y) else []
    labels = ('否定表达不同', '改口或更正不同', '数字或单位不同', '约数或范围不同')
    left, right = _features(x), _features(y)
    reasons = [label for label, a_item, b_item in zip(labels, left, right) if a_item != b_item]
    if left[0] and left[0] == right[0] and _moved_negation(x, y):
        reasons.append('否定位置不同')
    if _gap(x, y):
        reasons.append('疑有整句或连续内容漏识或多识')
    return reasons


# Both launchers use the same supervised transcribe.py protocol. Neither
# supervisor shares a model, CUDA context or Python interpreter with this file.
_EPS = .0002
_IDLE = 165  # load (90) + read (45) + a segment (20) and shutdown margin
_LIMIT = 3600  # absolute wall-clock seconds per model, even with noisy stderr


def _identity(path):
    st = path.stat()
    if not stat.S_ISREG(st.st_mode):
        raise ValueError('input')
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _local(raw):
    if (not isinstance(raw, str) or not raw or '://' in raw or '\0' in raw
            or raw.startswith(('//', '\\\\'))):
        raise ValueError('input')
    raw.encode('utf-8')
    path = Path(raw).resolve(strict=True)
    return path, _identity(path)


def _drain(process, data):
    # Drain both pipes so diagnostics cannot block a worker. Never echo or
    # persist stderr, which may include file names and native library messages.
    end = time.monotonic() + _LIMIT
    with selectors.DefaultSelector() as streams:
        streams.register(process.stdout, selectors.EVENT_READ)
        streams.register(process.stderr, selectors.EVENT_READ)
        while streams.get_map():
            remaining = end - time.monotonic()
            if remaining <= 0:
                raise TimeoutError
            ready = streams.select(min(remaining, _IDLE))
            if not ready:
                raise TimeoutError
            for key, _ in ready:
                chunk = os.read(key.fd, 65536)
                if not chunk:
                    streams.unregister(key.fileobj)
                elif key.fileobj is process.stdout:
                    data.extend(chunk)
                    if len(data) > 64 * 1024 * 1024:
                        raise ValueError('size')
    # Inspect status without reaping the group leader. Until wait() below,
    # this PID cannot be reused by a different process group.
    end = min(end, time.monotonic() + 5)
    while time.monotonic() < end:
        event = os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOWAIT | os.WNOHANG)
        if event is not None:
            return event.si_code == os.CLD_EXITED and event.si_status in (0, 2)
        time.sleep(.025)
    raise TimeoutError


def _launch(script, audio):
    if not sys.platform.startswith('linux'):
        return b'', None, '需在 Linux 交付环境运行', True
    try:
        proc = subprocess.Popen([str(script), str(audio), '--json'], cwd=script.parent,
                                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, start_new_session=True)
    except OSError:
        return b'', None, '启动失败', True
    data = bytearray()
    fault = None
    cleaned = True
    cleanup_needed = True
    try:
        cleanup_needed = not _drain(proc, data)
        if cleanup_needed:
            fault = '监督入口异常退出'
    except ChildProcessError:
        # The PID is no longer reserved for this child. Do not signal it.
        cleanup_needed = cleaned = False
    except (TimeoutError, subprocess.TimeoutExpired):
        fault = '外层监督超时'
    except (OSError, ValueError):
        fault = '读取监督结果失败'
    finally:
        # The CLI spawns its own worker. A dead CLI can otherwise leave that
        # worker occupying VRAM. Only signal the new private process group.
        if cleanup_needed and proc.returncode is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except OSError:
                cleaned = False
        proc.stdout.close()
        proc.stderr.close()
        try:
            proc.wait(timeout=4)
        except (OSError, subprocess.TimeoutExpired):
            cleaned = False
    if not cleaned:
        fault = '无法确认子进程退出'
    return data, proc.returncode, fault, cleaned


def _require(ok):
    if not ok:
        raise ValueError('protocol')


def _unique(items):
    obj = dict(items)
    _require(len(obj) == len(items))
    return obj


def _time(value):
    _require(type(value) in (int, float) and math.isfinite(value) and value >= 0)
    return value


def _interval(row, cursor):
    start, end = _time(row['start']), _time(row['end'])
    _require(abs(start - cursor) <= _EPS and 0 < end - start <= 30 + _EPS)
    return end


def _decode(raw):
    obj = json.loads(raw.decode('utf-8'), object_pairs_hook=_unique)
    _require(isinstance(obj, dict))
    json.dumps(obj, ensure_ascii=False, allow_nan=False).encode('utf-8')
    rows, n, total = obj['segments'], obj['returned_segments'], obj['total_segments']
    error, failed = obj['error'], obj['failed_segment']
    remaining, later = obj['unattempted_segments'], obj['unattempted_start']
    _require(type(n) is int and n >= 0 and type(obj['complete']) is bool)
    _require(error is None or isinstance(error, str) and error.isidentifier())
    _require(isinstance(rows, list) and len(rows) == n + int(bool(error)))
    _require(all(isinstance(r, dict) and isinstance(r['hyp'], str)
                 and r['hyp'].strip() and isinstance(r['status'], str) for r in rows))
    _require(obj['text'] == '\n'.join(r['hyp'] for r in rows))
    issues = []
    cursor = 0.
    for i, row in enumerate(rows[:n]):
        cursor = _interval(row, cursor)
        why = row['status']
        content = bool(_plain(row['hyp'].replace('[不确定]', '').replace('[听不清]', '')))
        if why == 'ok' and (row.get('empty') or not content):
            why = 'empty'
        elif why == 'silent' and content:
            why = 'unexpected_speech'
        elif why in ('ok', 'silent'):
            if not row.get('check_incomplete'):
                continue
            why = 'check_incomplete'
        issues.append(dict(index=i, start=row['start'], end=cursor, reason=why))
    if total is None:
        _require(error and not n and failed is None and remaining is None)
    else:
        _require(type(total) is int and total > 0 and type(remaining) is int
                 and remaining >= 0 and total == n + int(failed is not None) + remaining)
    if error:
        # The CLI appends a stop marker after the usable prefix. This row is
        # retained verbatim but may never take part in a transcript comparison.
        stop = rows[-1]
        _require(stop['status'] in ('timeout', 'error'))
        a = b = None
        if failed is not None:
            _require(failed['index'] == n)
            b = _interval(failed, cursor)
            a = failed['start']
        _require((stop['start'], stop['end']) == (a, b))
        if remaining != 0 and obj['error_stage'] != 'input':
            _require(abs(_time(later) - (b if failed else cursor)) <= _EPS)
        else:
            _require(later is None)
        issues.append(dict(index=n if failed else None, start=a if failed else later,
                           end=b, reason=error))
    else:
        _require(total == n and failed is None and later is None and remaining == 0)
    _require(issues == obj['issues'] and obj['complete'] == (not issues))
    return obj


def _missing(name, fault, code=None, skipped=False):
    return dict(name=NAMES[name], complete=False, protocol_ok=False, exit_code=code,
                fault=fault, text=None, segments=[], issues=[], failed_segment=None,
                returned_segments=None, total_segments=None, unattempted_segments=None,
                unattempted_start=0. if skipped else None)


def _candidate(name, raw, code, fault):
    try:
        obj = _decode(raw)
    except (TypeError, KeyError, IndexError, ValueError, OverflowError, RecursionError):
        return _missing(name, fault or '无有效监督结果或分段边界异常', code,
                        skipped=code is None and fault in ('启动失败', '需在 Linux 交付环境运行'))
    if code != (0 if obj['complete'] else 2):
        fault = fault or '退出状态与监督结果不符'
    obj.update(name=NAMES[name], protocol_ok=not fault, exit_code=code, fault=fault,
               complete=obj['complete'] and not fault)
    return obj


def _matches(left, right):
    if (not left['protocol_ok'] or not right['protocol_ok']
            or left['total_segments'] is None or left['total_segments'] != right['total_segments']):
        return False
    def timeline(obj):
        return obj['segments'][:obj['returned_segments']] + (
            [obj['failed_segment']] if obj['failed_segment'] else [])
    return all(abs(x[t] - y[t]) <= _EPS for x, y in zip(timeline(left), timeline(right))
               for t in ('start', 'end'))


def _report(guard51, r03):
    matched = _matches(guard51, r03)
    cues = {}

    def add(a, b, *why):
        cues.setdefault((a, b), []).extend(why)

    skip = set()
    for obj in (guard51, r03):
        label = obj['name']
        if obj['fault']:
            add(None, None, f"{label} {obj['fault']}，无法可靠对照")
        for issue in obj['issues']:
            skip.add(issue['index'])
            why = {'repeat': '重复停止', 'cap': '达到长度上限', 'timeout': '处理超时',
                   'empty': '未识别出文字', 'partial': '只返回部分内容',
                   'unexpected_speech': '静音段出现文字',
                   'check_incomplete': '停顿复核未结束'}.get(issue['reason'], issue['reason'])
            add(issue['start'], issue['end'], f'{label} 未完成（{why}）')
        if obj['unattempted_start'] is not None:
            add(obj['unattempted_start'], None, f'{label} 此后未尝试')
    if matched:
        for i in range(min(guard51['returned_segments'], r03['returned_segments'])):
            a, b = guard51['segments'][i], r03['segments'][i]
            if i in skip:
                continue
            reasons = flags(a['hyp'], b['hyp'])
            if reasons:
                add(a['start'], a['end'], *reasons)
    elif all(o['protocol_ok'] and o['total_segments'] for o in (guard51, r03)):
        add(None, None, '两版分段数量或时间边界不同，已停止逐段对照')
    review = [dict(start=a, end=b, reasons=why) for (a, b), why in cues.items()]
    review.sort(key=lambda v: -1 if v['start'] is None else v['start'])
    return dict(complete=matched and guard51['complete'] and r03['complete'],
                guard51=guard51, r03=r03, review=review, notice=NOTICE)


def review(audio):
    try:
        path, stamp = _local(audio)
    except (OSError, ValueError, RuntimeError):
        return _report(*(_missing(k, '请提供有效的本地音频文件', skipped=True) for k in NAMES))
    sides = []
    blocked = None
    for name, script in (('guard51', HERE/'guard51'/'run.sh'), ('r03', HERE/'run.sh')):
        if not blocked:
            try:
                if _identity(path) != stamp:
                    blocked = '输入文件已变化'
            except OSError:
                blocked = '输入文件已不可用'
        if blocked:
            sides.append(_missing(name, blocked, skipped=True))
            continue
        data, code, error, cleaned = _launch(script, path)
        try:
            if _identity(path) != stamp:
                blocked = '输入文件已变化'
        except OSError:
            blocked = '输入文件已不可用'
        sides.append(_candidate(name, data, code, blocked or error))
        if not cleaned:
            blocked = '前一版退出未确认，已跳过'
    return _report(*sides)


def _range(start, end):
    if start is None:
        return '范围未知'
    return f'{start:.4f} 秒起' if end is None else f'{start:.4f}–{end:.4f} 秒'


def render(result):
    lines = [NOTICE]
    for key in NAMES:
        obj = result[key]
        state = '处理完成' if obj['complete'] else '未完成'
        lines.append(f"\n【{obj['name']} · {state}】")
        if obj['fault']:
            lines.append(obj['fault'])
        lines.append(obj['text'] if obj['text'] is not None else '（没有可验证的返回稿）')
        n, start = obj['unattempted_segments'], obj['unattempted_start']
        if start is not None:
            lines.append(f"未尝试范围从 {start:.4f} 秒起（{str(n)+' 段' if n else '段数未知'}）")
        elif n is None:
            lines.append('未尝试范围未知')
        elif not obj['complete']:
            lines.append(f'未尝试 {n} 段')
    lines.append('\n【重点回听】')
    for row in result['review']:
        lines.append(_range(row['start'], row['end']) + '  ' + '，'.join(row['reasons']))
    if not result['review']:
        lines.append('未发现规则覆盖的重点分歧。')
    return '\n'.join(lines)


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError('arguments')


def main(argv=None):
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='backslashreplace')
    args = sys.argv[1:] if argv is None else argv
    p = _Parser(description=NOTICE, allow_abbrev=False)
    p.add_argument('audio', help='同机本地音频路径')
    p.add_argument('--json', action='store_true', help='输出两版监督结果、退出状态和回听清单')
    try:
        options = p.parse_args(args)
    except ValueError:
        options = argparse.Namespace(audio=None, json='--json' in args)
    result = review(options.audio)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False) if options.json else render(result))
    return 0 if result['complete'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
