"""Synthetic protocol and cue tests. Does not open audio or start a process."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import Mock, patch


APP = Path(__file__).resolve().parents[2] / '11_最终交付' / 'R03'
sys.path.insert(0, str(APP))
import review_pair as pair
import transcribe


def packet(*parts, stage=None):
    """Use the public Request serializer as an independent protocol fixture."""
    r = transcribe.Request()
    for i, part in enumerate(parts):
        row = dict(status='ok', hyp=part) if isinstance(part, str) else part.copy()
        r.rows.append(dict(start=i*2., end=i*2.+2., **row))
        r.cursor += 2.
    r.total = len(parts)
    if stage:
        r.stage = stage
        if stage == 'segment':
            r.total += 2
            r.active = r.cursor, r.cursor + 2.
        elif stage == 'next_segment':
            r.total += 1
        elif stage in ('load', 'input', 'read'):
            r.total = None
    return r.result('timeout' if stage else None)


def returned(obj, code=None, fault=None, cleaned=True):
    if code is None:
        code = 0 if obj['complete'] else 2
    return transcribe.packet(obj).encode('utf-8'), code, fault, cleaned


def simulate(a, b):
    with patch.object(pair, '_launch', side_effect=[returned(a), returned(b)]):
        return pair.review(str(APP / 'review_pair.py'))


class Cues(unittest.TestCase):
    def test_quiet(self):
        for a, b in [
            ('', '   '), ('[听不清]', '[不确定]。'), ('明天去。', '明天去。'),
            ('[不确定]明天去。', '明天去'), ('帮我拿一下', '帮我拿下'),
            ('天色很好', '天气很好'), ('我出去一会儿', '我出去会儿'),
            ('特别高兴', '挺高兴'), ('别人说的', '人家说的'),
            ('二十斤', '20斤'), ('两公斤', '２千克'), ('三点半', '03:30'),
            ('一百二十三块钱', '123元'), ('三点零五分', '3:05'),
            ('二零二六年', '2026年'), ('三点五公里', '3.5km'),
            ('一斤半', '1.5斤'), ('百分之五十', '50%'),
            ('大约三斤', '3斤左右'), ('我没去', '我没有去'),
        ]:
            with self.subTest(a=a, b=b):
                self.assertEqual(pair.flags(a, b), [])

    def test_reasons_symmetric(self):
        for a, b, why in [
            ('我去', '我不去', '否定'), ('我能去', '我不能去', '否定'),
            ('我不去，他去', '我去，他不去', '否定位置'),
            ('收到', '没收到', '否定'), ('不对，往左', '往左', '改口'),
            ('中午改到晚上', '中午到晚上', '改口'),
            ('周一去', '周二去', '数字'), ('三斤', '三公斤', '单位'),
            ('一斤半', '一斤', '数字'), ('三点半', '三点', '数字'),
            ('三点左右', '三点', '约数'), ('二十多个', '20个', '约数'),
            ('明天再说。带伞来。', '明天再说。', '整句'),
            ('去店里买些水果回来', '去店里回来', '连续'),
            ('', '回来', '无可辨文字'), ('[听不清]', '回来', '无可辨文字'),
        ]:
            with self.subTest(a=a, b=b):
                self.assertIn(why, ''.join(pair.flags(a, b)))
                self.assertEqual(pair.flags(a, b), pair.flags(b, a))


class Protocol(unittest.TestCase):
    def test_order_identity_full_text_and_cli(self):
        a, b = packet('开头', '三点……不对，四点左右'), packet('开头', '三点')
        path = str(APP / 'review_pair.py')
        with patch.object(pair, '_launch', side_effect=[returned(a), returned(b)]) as launch, \
                contextlib.redirect_stdout(io.StringIO()) as out, \
                contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(pair.main([path, '--json']), 0)
        self.assertEqual(err.getvalue(), '')
        self.assertNotIn(path, out.getvalue())
        obj = json.loads(out.getvalue())
        self.assertEqual([c.args for c in launch.call_args_list],
                         [(APP/'guard51'/'run.sh', Path(path)), (APP/'run.sh', Path(path))])
        self.assertTrue(obj['complete'])
        self.assertEqual(obj['guard51']['text'], a['text'])
        self.assertEqual(obj['r03']['text'], b['text'])
        self.assertNotIn('text', obj)
        cue, = obj['review']
        self.assertEqual((cue['start'], cue['end']), (2., 4.))
        self.assertIn('改口', ''.join(cue['reasons']))
        display = pair.render(obj)
        for value in (a['text'], b['text'], *pair.NAMES.values(), '不能确认正确', '2.0000–4.0000'):
            self.assertIn(value, display)

    def test_same_and_silence(self):
        silent = dict(status='silent', empty=True, hyp='[听不清]')
        obj = simulate(packet('同文', silent), packet('[不确定]同文', silent))
        self.assertTrue(obj['complete'])
        self.assertEqual(obj['review'], [])
        obj = simulate(packet(silent), packet('后面还在说话'))
        self.assertIn('无可辨文字', pair.render(obj))

    def test_partial_retains_progress_and_prefix(self):
        a = packet('我去', stage='segment')
        b = packet('我不去', '今天下雨', '还得走路')
        obj = simulate(a, b)
        self.assertFalse(obj['complete'])
        self.assertEqual(obj['guard51']['unattempted_start'], 4.)
        self.assertEqual(obj['guard51']['unattempted_segments'], 1)
        self.assertEqual(obj['guard51']['failed_segment'], a['failed_segment'])
        self.assertEqual(obj['guard51']['text'], a['text'])
        self.assertEqual(obj['r03']['text'], b['text'])
        self.assertEqual([(c['start'], c['end']) for c in obj['review']],
                         [(0., 2.), (2., 4.), (4., None)])
        self.assertIn('否定', pair.render(obj))
        self.assertNotIn('漏识或多识', str(obj['review']))

    def test_stops_at_each_stage(self):
        for phase in ('input', 'load', 'read', 'next_segment', 'finish'):
            with self.subTest(phase=phase):
                prefix = ['前段'] if phase in ('next_segment', 'finish') else []
                partial = packet(*prefix, stage=phase)
                obj = simulate(packet('前段'), partial)
                self.assertFalse(obj['complete'])
                self.assertTrue(obj['r03']['protocol_ok'])
                self.assertEqual(obj['r03']['text'], partial['text'])
                self.assertEqual(obj['r03']['unattempted_start'], partial['unattempted_start'])

    def test_soft_failure_not_speech(self):
        for bad in (dict(status='repeat', hyp='重复[听不清]'), dict(status='cap', hyp='三点'),
                    dict(status='ok', check_incomplete=True, hyp='三点'),
                    dict(status='ok', empty=True, hyp='[听不清]'),
                    dict(status='empty', hyp='[听不清]'), dict(status='timeout', hyp='[听不清]')):
            obj = simulate(packet(bad, '结尾'), packet('今天这里有很多人', '结尾'))
            self.assertFalse(obj['complete'])
            self.assertEqual(obj['guard51']['unattempted_segments'], 0)
            self.assertIn('未完成', str(obj['review']))
            self.assertNotIn('漏识或多识', str(obj['review']))

    def test_protocol_rejects_bad_boundaries_and_text(self):
        good = packet('保留', '全文')
        for change in (dict(start=True), dict(end=0.), dict(start=.2),
                       dict(end=2.5), dict(hyp='其他'), dict(status='timeout')):
            a = packet('甲', '乙')
            a['segments'][0].update(change)
            obj = simulate(a, good)
            self.assertFalse(obj['guard51']['protocol_ok'])
            self.assertIsNone(obj['guard51']['text'])
            self.assertEqual(obj['r03']['text'], good['text'])
        a = packet('甲', '乙')
        a['segments'][0]['end'] = a['segments'][1]['start'] = 1.5
        obj = simulate(a, good)
        self.assertTrue(obj['guard51']['protocol_ok'])
        self.assertFalse(obj['complete'])
        self.assertIn('停止逐段对照', pair.render(obj))

    def test_exit_and_invalid_json(self):
        good = packet('完整的一版')
        for failure in ((b'{"x":1,"x":2}', 2, None, True), (b'\xff', 0, None, True),
                        returned(packet('另一版'), code=8), (b'', -9, '外层监督超时', True)):
            with patch.object(pair, '_launch', side_effect=[failure, returned(good)]):
                obj = pair.review(str(APP / 'review_pair.py'))
            self.assertFalse(obj['complete'])
            self.assertFalse(obj['guard51']['protocol_ok'])
            self.assertEqual(obj['r03']['text'], good['text'])
            self.assertNotIn('无可辨文字', str(obj['review']))

    def test_block_second_on_change_or_unreaped_worker(self):
        for changed in (True, False):
            with patch.object(pair, '_identity', side_effect=[1, 1, 2 if changed else 1]), \
                    patch.object(pair, '_launch', return_value=returned(packet('第一版'), cleaned=changed,
                                 fault=None if changed else '退出未确认')) as run:
                obj = pair.review(str(APP / 'review_pair.py'))
            self.assertEqual(run.call_count, 1)
            self.assertFalse(obj['complete'])
            self.assertEqual(obj['r03']['unattempted_start'], 0.)

    def test_malformed_cli_never_leaks_arguments(self):
        for args in ([], ['//remote/private'], ['https://private'], ['--private'], ['a', 'private']):
            with patch.object(pair, '_launch') as run, \
                    contextlib.redirect_stdout(io.StringIO()) as out, \
                    contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(pair.main(args + ['--json']), 2)
            run.assert_not_called()
            self.assertFalse(json.loads(out.getvalue())['complete'])
            self.assertEqual(err.getvalue(), '')
            self.assertNotIn('private', out.getvalue())

    def test_supervisor_timeout_bounded_cleanup(self):
        proc = Mock(pid=12345, returncode=None)
        proc.wait.side_effect = subprocess.TimeoutExpired('hidden', 4)
        with patch.object(pair.sys, 'platform', 'linux'), \
                patch.object(pair.subprocess, 'Popen', return_value=proc) as opened, \
                patch.object(pair, '_drain', side_effect=TimeoutError), \
                patch.object(pair.os, 'killpg', create=True) as kill, \
                patch.object(pair.signal, 'SIGKILL', 9, create=True):
            data, code, fault, cleaned = pair._launch(APP/'run.sh', APP/'review_pair.py')
        self.assertFalse(cleaned)
        self.assertIsNone(code)
        self.assertFalse(data)
        self.assertIn('退出', fault)
        self.assertTrue(opened.call_args.kwargs['start_new_session'])
        self.assertEqual(opened.call_args.args[0][-1], '--json')
        kill.assert_called_once_with(12345, 9)
        proc.wait.assert_called_once_with(timeout=4)

    def test_signals_only_before_reaping_abnormal_group(self):
        for status, exception, signal_needed in ((0, None, False), (2, None, False),
                                                (9, None, True), (9, ChildProcessError, False)):
            proc = Mock(pid=12345, returncode=None)
            events = []
            proc.wait.side_effect = lambda timeout: events.append('reap')
            event = Mock(si_code=1 if status in (0, 2) else 2, si_status=status)
            with patch.object(pair.sys, 'platform', 'linux'), \
                    patch.object(pair.subprocess, 'Popen', return_value=proc), \
                    patch.object(pair.selectors, 'DefaultSelector') as selector, \
                    patch.object(pair.signal, 'SIGKILL', 9, create=True), \
                    patch.multiple(pair.os, P_PID=1, WEXITED=2, WNOHANG=4, WNOWAIT=8,
                                   CLD_EXITED=1, waitid=Mock(return_value=event, side_effect=exception),
                                   killpg=Mock(side_effect=lambda pid, sig: events.append('signal')),
                                   create=True):
                selector.return_value.__enter__.return_value.get_map.return_value = {}
                _, _, fault, cleaned = pair._launch(APP/'run.sh', APP/'review_pair.py')
                pair.os.waitid.assert_called_once_with(1, 12345, 14)
            self.assertEqual(events, ['signal', 'reap'] if signal_needed else ['reap'])
            self.assertEqual(bool(fault), status == 9)
            self.assertEqual(cleaned, exception is None)

    def test_idle_pipe_and_diagnostic_isolation(self):
        proc, data = Mock(), bytearray()
        with patch.object(pair.selectors, 'DefaultSelector') as selector, \
                patch.object(pair.os, 'read', side_effect=[b'private', b'json']):
            streams = selector.return_value.__enter__.return_value
            streams.get_map.return_value = {1: True}
            streams.select.side_effect = [[(Mock(fileobj=proc.stderr), 1),
                                           (Mock(fileobj=proc.stdout), 1)], []]
            with self.assertRaises(TimeoutError):
                pair._drain(proc, data)
            self.assertEqual(data, b'json')
            self.assertEqual(streams.select.call_args.args[0], pair._IDLE)


if __name__ == '__main__':
    unittest.main(verbosity=2)
