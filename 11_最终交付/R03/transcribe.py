"""One-shot local ASR and the supervision protocol shared by session.py."""
import argparse
import contextlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import queue
import sys
import threading
import time

LOAD_LIMIT, READ_LIMIT, SEGMENT_LIMIT = 90, 45, 20
STOP = '[听不清]（处理未完成，剩余音频未识别）'


def local_file(path):
    if not isinstance(path, (str, os.PathLike)):
        raise TypeError('audio')
    raw = os.fspath(path)
    if not isinstance(raw, str) or not raw or '\0' in raw or raw.startswith(('//', '\\\\')) or '://' in raw:
        raise ValueError('audio')
    raw.encode('utf-8')
    p = Path(raw).resolve(strict=True)
    if not p.is_file():
        raise ValueError('audio')
    return str(p)


def packet(result):
    return json.dumps(result, ensure_ascii=False, allow_nan=False)


def utf8_output():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8', errors='backslashreplace')


def worker_logs():
    # Native libraries can write to file descriptor 1, bypassing redirect_stdout.
    if mp.parent_process() is not None:
        with contextlib.suppress(OSError, AttributeError, ValueError):
            os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    return contextlib.redirect_stdout(sys.stderr)


def worker(out, path):
    try:
        with worker_logs():
            from r3_stream import Engine
            asr = Engine()
            out.send(('loaded',))
            asr.transcribe(path, callback=lambda *v: out.send(v))
            out.send(('done',))
    except Exception as exc:
        with contextlib.suppress(OSError, EOFError):
            out.send(('error', type(exc).__name__))
    finally:
        out.close()


class Failure(RuntimeError):
    """Only class names and fixed error codes may cross the public boundary."""


def reason(exc, cli=False):
    if isinstance(exc, Failure):
        return exc.args[0]
    if cli and isinstance(exc, TimeoutError):
        return 'timeout'
    if cli and isinstance(exc, EOFError):
        return 'worker_exit'
    return type(exc).__name__


class Inbox:
    """Time complete messages, not just the first bytes of a pipe frame."""
    def __init__(self, pipe):
        self.messages = queue.Queue()
        self.reader = threading.Thread(target=self._pump, args=(pipe,), daemon=True)
        self.reader.start()

    def _pump(self, pipe):
        try:
            while True:
                self.messages.put(pipe.recv())
        except Exception as exc:
            self.messages.put(exc)

    def receive(self, seconds):
        try:
            item = self.messages.get(timeout=max(0., seconds))
        except queue.Empty:
            raise TimeoutError('worker') from None
        if isinstance(item, Exception):
            raise item
        if not isinstance(item, tuple) or not item:
            raise ValueError('message')
        if item[0] == 'error':
            if len(item) != 2 or not isinstance(item[1], str) or not item[1].isidentifier():
                raise ValueError('error code')
            raise Failure(item[1])
        return item


def reap(task, pipe, inbox, force):
    """No close handshake with a stalled worker. Keep cleanup bounded."""
    if task is not None and task.pid is not None:
        if force and task.is_alive():
            with contextlib.suppress(OSError):
                task.terminate()
        task.join(2)
        if task.is_alive():
            with contextlib.suppress(OSError):
                task.kill()
            task.join(1)
    if pipe is not None:
        with contextlib.suppress(OSError):
            pipe.close()
    if inbox is not None:
        inbox.reader.join(.05)


def timestamp(x):
    if type(x) not in (float, int) or not math.isfinite(x) or x < 0:
        raise ValueError('timestamp')
    return x


def has_content(hyp):
    return any(c.isalnum() for c in hyp.replace('[听不清]', '').replace('[不确定]', ''))


class Request:
    """Maintain a contiguous, validated prefix even after a worker failure."""
    def __init__(self, stage='input'):
        self.start = time.monotonic()
        self.stage = stage
        self.rows = []
        self.total = self.active = None
        self.cursor = 0.

    def receive(self, inbox, read_limit=READ_LIMIT, segment_limit=SEGMENT_LIMIT, progress=False):
        self.stage = 'read'
        wait = read_limit
        while True:
            item = inbox.receive(wait)
            if item == ('done',):
                if self.total is None or self.active or len(self.rows) != self.total:
                    raise ValueError('early completion')
                return
            if item[0] == 'begin':
                _, i, n, a, b = item
                if (self.active or type(n) is not int or type(i) is not int or
                        i != len(self.rows) or not 0 <= i < n or self.total not in (None, n)
                        or abs(timestamp(a) - self.cursor) > .0002 or timestamp(b) <= a):
                    raise ValueError('segment order')
                self.active, self.total, self.stage = (a, b), n, 'segment'
                if progress:
                    with contextlib.suppress(OSError):
                        print('片段 %d/%d   %.2f–%.2f s' % (i + 1, n, a, b), file=sys.stderr, flush=True)
            elif item[0] == 'result' and self.active:
                _, row = item
                if not isinstance(row, dict) or not isinstance(row.get('status'), str) or not isinstance(row.get('hyp'), str):
                    raise ValueError('result')
                row = row.copy()
                for field, stamp in zip(('start', 'end'), self.active):
                    if abs(timestamp(row.setdefault(field, round(stamp, 4))) - stamp) > .0002:
                        raise ValueError('segment bounds')
                if row['end'] <= row['start']:
                    raise ValueError('empty interval')
                if not row['hyp'].strip():
                    row['hyp'] = '[听不清]'
                packet(row).encode('utf-8')  # reject NaN or a malformed row before accepting it
                self.rows.append(row)
                self.cursor, self.active = self.active[1], None
                self.stage = 'finish' if len(self.rows) == self.total else 'next_segment'
            else:
                raise ValueError('message order')
            wait = segment_limit

    def result(self, error=None, loaded=None):
        rows = list(self.rows)
        issues = []
        failed = None
        remaining = None
        unattempted = None
        n = len(rows)
        if self.total is not None:
            remaining = self.total - n - int(bool(self.active))
        for i, row in enumerate(rows):
            status = row['status']
            if status not in ('ok', 'silent'):
                why = status
            elif status == 'ok' and (row.get('empty') or not has_content(row['hyp'])):
                why = 'empty'
            elif status == 'silent' and has_content(row['hyp']):
                why = 'unexpected_speech'
            elif row.get('check_incomplete'):
                why = 'check_incomplete'
            else:
                continue
            issues.append(dict(index=i, start=row['start'], end=row['end'], reason=why))
        if error:
            if self.active:
                a, b = self.active
                failed = dict(index=n, start=a, end=b)
            else:
                a, b = None, None
            if self.stage != 'input' and remaining != 0:
                unattempted = b if self.active else self.cursor
            start = a if self.active else unattempted
            issues.append(dict(index=n if self.active else None, start=start, end=b, reason=error))
            unfinished = STOP if self.active or remaining != 0 else '[听不清]（未收到处理完成确认）'
            if self.stage == 'input':
                unfinished = '[听不清]'
            rows.append(dict(status='timeout' if error in ('timeout', 'TimeoutError') else 'error',
                             start=a, end=b, hyp=unfinished))
        review = None
        if any(r.get('check_incomplete') for r in self.rows):
            review = False
        elif any(r.get('pause_check') for r in self.rows):
            review = True
        return dict(text='\n'.join(r['hyp'] for r in rows), segments=rows,
                    complete=not issues and n > 0 and n == self.total and not self.active,
                    unclear_segments=sum('[' in r['hyp'] for r in rows), error=error,
                    elapsed=round(time.monotonic() - self.start, 4),
                    load_seconds=round(loaded, 4) if loaded is not None else None,
                    error_stage=self.stage if error else None, issues=issues, review_complete=review,
                    total_segments=self.total, returned_segments=n, failed_segment=failed,
                    first_incomplete_start=issues[0]['start'] if issues else None,
                    unattempted_start=unattempted, unattempted_segments=remaining)


def supervise(path, worker_fn=worker, load_limit=LOAD_LIMIT, segment_limit=SEGMENT_LIMIT, read_limit=READ_LIMIT):
    req = Request()
    task = rx = tx = inbox = loaded = error = None
    try:
        if worker_fn is worker:
            path = local_file(path)
        req.stage = 'load'
        ctx = mp.get_context('spawn')
        rx, tx = ctx.Pipe(duplex=False)
        task = ctx.Process(target=worker_fn, args=(tx, path), daemon=True)
        task.start()
        tx.close()
        inbox = Inbox(rx)
        if inbox.receive(load_limit - (time.monotonic() - req.start)) != ('loaded',):
            raise ValueError('startup')
        loaded = time.monotonic() - req.start
        req.receive(inbox, read_limit, segment_limit, progress=True)
    except Exception as exc:
        error = reason(exc, cli=True)
    finally:
        if tx is not None:
            tx.close()
        reap(task, rx, inbox, force=error is not None)
    return req.result(error, loaded)


class Parser(argparse.ArgumentParser):
    def error(self, message):
        if '--json' in sys.argv[1:]:
            print(packet(Request().result('ValueError')), flush=True)
            self.exit(2, '请提供一个本地音频文件。可用 --help 查看参数。\n')
        super().error(message)


def main():
    utf8_output()
    p = Parser(description='天台话音频转普通话。片段进度写入 stderr。', allow_abbrev=False)
    p.add_argument('audio', nargs='?')
    p.add_argument('--json', action='store_true', help='含起止秒数、耗时与停止原因')
    args = p.parse_args()
    result = supervise(args.audio)
    print(packet(result) if args.json else result['text'], flush=True)
    if not result['complete']:
        print('识别未完整结束。' + str(result['error'] or '检查各段状态和复核提示'), file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
