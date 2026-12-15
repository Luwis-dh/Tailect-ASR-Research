"""Offline, synthetic regression tests. No model or audio is loaded."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import threading
import time
import unittest
from unittest.mock import patch

import session
import transcribe as cli


HERE = Path(__file__).resolve()
GOOD = '三点……不对，四点左右。'
HEAD = [('begin', 0, 3, 0., 2.), ('result', dict(status='ok', hyp=GOOD))]
SECOND = ('begin', 1, 3, 2., 4.)


def hanging_worker(out, path):
    out.send(('loaded',))
    for msg in [*HEAD, SECOND]:
        out.send(msg)
    time.sleep(8)


def error_worker(out, path):
    out.send(('loaded',))
    for msg in HEAD:
        out.send(msg)
    out.close()


def fake_service(pipe):
    pipe.send(('ready',))
    while True:
        path = pipe.recv()
        if path is None:
            break
        if Path(path).name == 'session.py':
            for msg in [*HEAD, SECOND]:
                pipe.send(msg)
            pipe.close()
            return
        pipe.send(('begin', 0, 1, 0., 1.))
        pipe.send(('result', dict(status='ok', hyp=GOOD)))
        pipe.send(('done',))
    pipe.close()


def bad_start(pipe):
    pipe.send(('error', 'ImportError'))
    pipe.close()


class Events:
    def __init__(self, messages):
        self.messages = iter(messages)
        self.waits = []

    def receive(self, seconds):
        self.waits.append(seconds)
        msg = next(self.messages)
        if isinstance(msg, BaseException):
            raise msg
        return msg


def simulate(*messages):
    events = Events(messages)
    req = cli.Request()
    try:
        req.receive(events)
        obj = req.result()
    except (OSError, ValueError, EOFError) as exc:
        obj = req.result(cli.reason(exc))
    return obj, events.waits


def one(status, hyp, **extra):
    return simulate(('begin', 0, 1, 0., 3.),
                    ('result', dict(status=status, hyp=hyp, **extra)), ('done',))[0]


class Checks(unittest.TestCase):
    def valid(self, result):
        self.assertEqual(json.loads(cli.packet(result)), result)
        self.assertEqual(result['text'], '\n'.join(r['hyp'] for r in result['segments']))
        self.assertIs(type(result['complete']), bool)

    def prefix(self, result):
        self.valid(result)
        self.assertFalse(result['complete'])
        self.assertIn(GOOD, result['text'])
        self.assertEqual(result['returned_segments'], 1)
        self.assertEqual(result['first_incomplete_start'], 2.)
        self.assertEqual(result['segments'][0]['start'], 0.)
        self.assertEqual(result['segments'][0]['end'], 2.)

    def test_silence_content_and_review(self):
        self.assertTrue(one('silent', '[听不清]', empty=True)['complete'])
        self.assertFalse(one('silent', '误报')['complete'])
        self.assertTrue(one('ok', GOOD)['complete'])
        for row in (one('ok', ''), one('ok', ' [不确定][听不清] 。'),
                    one('empty', '[听不清]'), one('partial', '[听不清]甲'),
                    one('repeat', '三三三'), one('timeout', '甲')):
            self.valid(row)
            self.assertFalse(row['complete'])
            self.assertEqual(row['first_incomplete_start'], 0.)
            self.assertEqual(row['unattempted_segments'], 0)
        check = one('ok', '[不确定]甲', pause_check=2, check_incomplete=True)
        self.assertFalse(check['complete'])
        self.assertIs(check['review_complete'], False)
        self.assertEqual(check['issues'][0]['reason'], 'check_incomplete')
        marked = one('ok', '[不确定]明天去', pause_check=2, critical_conflict=True,
                     alternate_review='明天不去')
        self.assertTrue(marked['complete'])
        self.assertTrue(marked['review_complete'])
        self.assertEqual(marked['segments'][0]['alternate_review'], '明天不去')

    @unittest.skipUnless(importlib.util.find_spec('r3_stream'), 'requires bundled review code')
    def test_pause_engine_without_weights(self):
        import numpy as np
        from r3_stream import Engine

        def run(wave, outputs):
            events = []
            model = object.__new__(Engine)
            model.cfg = {'pauses': True}
            stack = iter(outputs)

            def batch(signals, diagnostic=False):
                rows = []
                for _ in signals:
                    status, hyp = next(stack)
                    rows.append(dict(status=status, hyp=hyp, tokens=2, empty=hyp == '[听不清]'))
                return rows

            model.batch = batch
            model.transcribe(wave, callback=lambda *msg: events.append(msg))
            out, _ = simulate(*events, ('done',))
            self.valid(out)
            return out

        tone = .1 * np.sin(2 * np.pi * 280 * np.arange(48000) / 16000)
        x = np.r_[np.zeros(7 * 16000), tone]
        result = run(x, [('ok', '[听不清]'), ('ok', '后面还有一句')])
        self.assertTrue(result['complete'])
        self.assertIn('后面还有一句', result['text'])
        self.assertEqual(result['segments'][0]['whole_hyp'], '[听不清]')
        y = np.r_[tone, np.zeros(16000), tone]
        conflict = run(y, [('ok', '明天去买东西'), ('ok', '明天不去'), ('ok', '买东西')])
        self.assertTrue(conflict['complete'])
        self.assertIn('[不确定]', conflict['text'])
        self.assertIn('不去', conflict['segments'][0]['alternate_review'])
        partial = run(y, [('ok', '[听不清]'), ('timeout', '甲'), ('ok', '乙')])
        self.assertFalse(partial['complete'])
        self.assertFalse(partial['review_complete'])
        self.assertIn('乙', partial['text'])
        self.assertEqual(partial['segments'][0]['status'], 'partial')

    def test_soft_stop_continues(self):
        out, waits = simulate(*HEAD, SECOND, ('result', dict(status='cap', hyp='甲[听不清]')),
                              ('begin', 2, 3, 4., 6.), ('result', dict(status='ok', hyp='乙')), ('done',))
        self.valid(out)
        self.assertEqual(waits, [45] + [20] * 6)
        self.assertEqual(cli.LOAD_LIMIT, 90)
        self.assertFalse(out['complete'])
        self.assertTrue(out['text'].endswith('乙'))
        self.assertIsNone(out['unattempted_start'])
        self.assertEqual(out['first_incomplete_start'], 2.)

    def test_breaks_and_invalid_messages(self):
        for exc in (TimeoutError(), OSError(), EOFError(), BrokenPipeError()):
            out, _ = simulate(*HEAD, SECOND, exc)
            self.prefix(out)
            self.assertEqual(out['unattempted_start'], 4.)
            self.assertEqual(out['unattempted_segments'], 1)
            self.assertEqual(out['failed_segment'], dict(index=1, start=2., end=4.))
            self.assertEqual(out['error_stage'], 'segment')
        for msg in (('done',), ('begin', 2, 3, 2., 4.), ('begin', 1, 3, 2.5, 4.)):
            out, _ = simulate(*HEAD, msg)
            self.prefix(out)
            self.assertEqual(out['unattempted_start'], 2.)
            self.assertEqual(out['unattempted_segments'], 2)
        for bad in (dict(hyp='乙', status='ok', elapsed=float('nan')), dict(hyp='丙', status='ok', end=5.)):
            out, _ = simulate(*HEAD, SECOND, ('result', bad))
            self.prefix(out)
        out, _ = simulate(('begin', 0, 1, 0., 2.), HEAD[1], EOFError())
        self.assertFalse(out['complete'])
        self.assertIn(GOOD, out['text'])
        self.assertEqual(out['error_stage'], 'finish')
        self.assertIsNone(out['unattempted_start'])
        out, _ = simulate(TimeoutError())
        self.assertEqual(out['unattempted_start'], 0.)
        self.assertEqual(out['error_stage'], 'read')

    def test_missing_input_json(self):
        stub = session.Session()
        for raw in (b'\xff', b'{', b'[]', b'{"audio":false}', b'{"audio":"a","audio":"b"}',
                    b'{"audio":"u\\u0000v"}', b'{"audio":NaN}', b'{}', b'{"audio":"."}',
                    b'{"audio":"https://invalid.local/a.wav"}',
                    json.dumps(dict(audio=str(HERE / 'absent.wav')))):
            result = session.respond(stub, raw)
            self.valid(result)
            self.assertFalse(result['complete'])
            self.assertEqual(result['error_stage'], 'input')
            self.assertIsNone(stub.proc)
        out = io.StringIO()
        with patch.object(sys, 'argv', ['transcribe.py', str(HERE / 'absent.wav'), '--json']), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(cli.main(), 2)
        result = json.loads(out.getvalue())
        self.valid(result)
        self.assertEqual(result['error_stage'], 'input')
        self.assertNotIn('absent.wav', out.getvalue())
        out = io.StringIO()
        with patch.object(sys, 'argv', ['transcribe.py', 'x', 'y', '--json']), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as exc:
                cli.main()
        self.assertEqual(exc.exception.code, 2)
        self.assertFalse(json.loads(out.getvalue())['complete'])

    def test_stalled_pipe_frame(self):
        gate = threading.Event()

        class Stalled:
            def recv(self):
                gate.wait(1)
                raise OSError()

        inbox = cli.Inbox(Stalled())
        try:
            with self.assertRaises(TimeoutError):
                inbox.receive(.02)
        finally:
            gate.set()
            inbox.reader.join(1)
        with self.assertRaises(OSError):
            inbox.receive(1)

    def test_cli_spawn_and_termination(self):
        with contextlib.redirect_stderr(io.StringIO()):
            result = cli.supervise('fake', hanging_worker, load_limit=15, segment_limit=.3)
            other = cli.supervise('fake', error_worker, load_limit=15, segment_limit=.5)
        self.prefix(result)
        self.assertEqual(result['error'], 'timeout')
        self.assertEqual(result['unattempted_start'], 4.)
        self.prefix(other)
        self.assertEqual(other['error'], 'worker_exit')
        self.assertEqual(other['unattempted_start'], 2.)

    def test_startup_json_and_restart(self):
        out = io.StringIO()
        with patch.object(session, 'serve', bad_start), contextlib.redirect_stdout(out):
            self.assertEqual(session.main(), 2)
        obj = json.loads(out.getvalue())
        self.valid(obj)
        self.assertFalse(obj['complete'])
        self.assertEqual(obj['error'], 'ImportError')
        self.assertEqual(obj['error_stage'], 'load')
        with patch.object(session, 'serve', fake_service), session.Session() as s:
            a = session.respond(s, json.dumps(dict(audio=str(HERE))))
            self.assertTrue(a['complete'])
            err = s.transcribe(HERE.with_name('session.py'))
            self.prefix(err)
            self.assertEqual(err['unattempted_start'], 4.)
            self.assertIsNone(s.proc)
            b = s.transcribe(HERE)
            self.valid(b)
            self.assertTrue(b['complete'])
            self.assertEqual(a['text'], b['text'])
            self.assertEqual(a['text'], GOOD)


if __name__ == '__main__':
    unittest.main(verbosity=2)
