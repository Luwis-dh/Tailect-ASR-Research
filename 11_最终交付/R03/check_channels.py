"""Optional local-only phase check and lossless per-channel decoded sample export."""
import argparse
from contextlib import ExitStack, contextmanager
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import shutil
import stat
import sys
import tempfile

import numpy as np
import soundfile as sf


class Problem(Exception):
    """Only fixed messages are shown by the CLI."""


def require(condition, message):
    if not condition:
        raise Problem(message)


def local(raw):
    raw = os.fspath(raw)
    p = Path(raw)
    # No URI scheme, device name, stdin, UNC, shell pipe or traversal.
    allowed = (raw and raw != "-" and "://" not in raw and not raw.startswith(("//", "\\"))
               and not any(ord(c) < 32 or c in ":|" for c in raw[len(p.drive):])
               and ".." not in p.parts and p.name)
    if os.name != "nt":
        allowed = allowed and "\\" not in raw
    else:
        allowed = (allowed and (not p.drive or (p.is_absolute() and len(p.drive) == 2))
                   and not any(os.path.isreserved(x) if hasattr(os.path, "isreserved")
                               else Path(x).is_reserved() for x in p.parts if x != p.anchor))
    require(allowed, "仅接受本机普通文件和目录，请使用不含上级跳转的路径。")
    p = p.absolute()
    if os.name == "nt":
        require(ctypes.windll.kernel32.GetDriveTypeW(p.anchor) in (2, 3, 6),
                "不支持网络盘或未知设备。")
    return p


def inspect_path(p, directory):
    info = p.lstat()
    require(not stat.S_ISLNK(info.st_mode) and not (getattr(info, "st_file_attributes", 0) & 1024),
            "不接受链接或重解析点。")
    require((stat.S_ISDIR if directory else stat.S_ISREG)(info.st_mode),
            "需要普通文件及已存在的父目录。")
    return info


@contextmanager
def parent(p):
    if os.name == "nt":
        for item in reversed(p.parents):
            inspect_path(item, True)
        yield None
        return
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open("/", flags)
    try:
        for part in p.parent.parts[1:]:
            nxt = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = nxt
        yield fd
    finally:
        os.close(fd)


@contextmanager
def audio_file(path, directory, *, encoding=None, rate=0):
    flags = getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    if encoding:
        flags |= os.O_CREAT | os.O_EXCL | os.O_RDWR
    else:
        # O_NONBLOCK prevents a FIFO substituted during open from stalling.
        flags |= os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
        if directory is None:
            inspect_path(path, False)
        else:
            require(stat.S_ISREG(os.stat(path.name, dir_fd=directory, follow_symlinks=False).st_mode),
                    "输入必须是本机普通音频文件。")
    fd = os.open(path if directory is None else path.name, flags, 0o600, dir_fd=directory)
    try:
        before = os.fstat(fd)
        require(stat.S_ISREG(before.st_mode), "仅支持普通文件。")
        options = (dict(mode="w", samplerate=rate, channels=1, subtype="DOUBLE", format=encoding)
                   if encoding else dict(mode="r"))
        with sf.SoundFile(fd, closefd=False, **options) as f:
            yield f
        if encoding:
            os.fsync(fd)
        else:
            after = os.fstat(fd)
            require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns),
                    "检查期间录音发生变化，结果作废。")
    finally:
        os.close(fd)


def publish(dfd, stage, destination):
    if os.name == "nt":
        os.rename(stage, destination)  # no replacement on Windows
    else:
        # RENAME_NOREPLACE prevents replacing even an empty directory in a race.
        rename = getattr(ctypes.CDLL(None, use_errno=True), "renameat2", None)
        require(sys.platform.startswith("linux") and rename is not None,
                "该系统缺少安全发布功能，未导出。")
        rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        rename.restype = ctypes.c_int
        result = rename(dfd, os.fsencode(stage.name), dfd, os.fsencode(destination.name), 1)
        require(result == 0, "目标已存在或文件系统不支持安全发布，未导出。")


@contextmanager
def staging(destination, minimum):
    with parent(destination) as dfd:
        arg = destination if dfd is None else destination.name
        try:
            os.stat(arg, dir_fd=dfd, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            raise Problem("导出目录必须全新，即使空目录也不会覆盖。")
        if dfd is None:
            free = shutil.disk_usage(destination.parent).free
        else:
            space = os.fstatvfs(dfd)
            free = space.f_bavail * space.f_frsize
        require(free >= minimum, "可用空间不足，未导出。")
        stage = destination.with_name(".channels-" + secrets.token_hex(16))
        stage_arg = stage if dfd is None else stage.name
        os.mkdir(stage_arg, 0o700, dir_fd=dfd)
        finished = False
        sfd = None
        files = []
        try:
            if dfd is not None:
                sfd = os.open(stage.name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=dfd)
            yield stage, sfd, files
            if sfd is not None:
                os.fsync(sfd)
            publish(dfd, stage, destination)
            finished = True
        finally:
            if not finished:
                for path in files:
                    try:
                        os.unlink(path if sfd is None else path.name, dir_fd=sfd)
                    except FileNotFoundError:
                        pass
            if sfd is not None:
                os.close(sfd)
            if not finished:
                os.rmdir(stage_arg, dir_fd=dfd)


def moments(block):
    # Entries 0..C-1 are channels. The last is the arithmetic mono mix.
    means = block.mean(axis=0)
    mix = block.mean(axis=1)
    mean = mix.mean()
    return (len(block), np.append(means, mean),
            np.append(((block - means) ** 2).sum(axis=0), ((mix - mean) ** 2).sum()))


def join(a, b):
    if a is None:
        return b
    n, mean, m2 = a
    k, other, more = b
    delta = other - mean
    return n+k, mean + delta*(k/(n+k)), m2 + more + delta**2*(n*k/(n+k))


def phase(values):
    n, means, m2 = values
    channels = len(means)-1
    energy = float(m2[:-1].sum())
    active = energy > n*channels*1.e-10
    # One active channel or independent channels have an expected ratio near 1.
    ratio = channels * math.sqrt(m2[-1]/energy) if active else None
    return active, bool(active and channels > 1 and ratio < .35)


class Monitor:
    def __init__(self, rate):
        self.rate = rate
        self.frames = 0
        self.previous = self.total = None
        self.current = None
        self.sections = []
        self.count = self.affected = 0

    def add(self, x):
        require(np.isfinite(x).all() and np.abs(x).max() <= np.finfo(np.float32).max,
                "音频包含无效或超范围数值。")
        chunk = moments(x)
        start = self.frames
        self.frames += len(x)
        if self.previous is not None:
            start -= self.previous[0]
            self.observe(join(self.previous, chunk), start)
        self.total = join(self.total, chunk)
        self.previous = chunk

    def observe(self, values, start):
        if not phase(values)[1]:
            return
        if self.current is not None and start <= self.current[1]:
            self.current[1] = self.frames
        else:
            self.finish_interval()
            self.current = [start, self.frames]

    def finish_interval(self):
        if self.current is not None:
            self.count += 1
            self.affected += self.current[1] - self.current[0]
            if len(self.sections) < 32:
                self.sections.append([round(i/self.rate, 4) for i in self.current])
            self.current = None

    def result(self, exported):
        require(self.frames > 0, "录音为空。")
        if self.total[0] == self.previous[0]:
            self.observe(self.total, 0)
        self.finish_interval()
        n, means, m2 = self.total
        channels = len(means)-1
        active, global_risk = phase(self.total)
        # Reproduce the engine's global comparison in float64, including offsets.
        all_variance = np.mean(m2[:-1])/n + np.var(means[:-1])
        fallback = channels > 1 and m2[-1]/n < .12**2 * all_variance
        return dict(channels=channels, sample_rate=self.rate, frames=self.frames,
                    seconds=round(n/self.rate, 4), above_floor=active,
                    whole_cancellation=global_risk, estimated_single_track=bool(fallback),
                    intervals=self.count, windows_seconds=round(self.affected/self.rate, 4),
                    first_intervals_seconds=self.sections,
                    omitted_intervals=self.count-len(self.sections),
                    exported_channels=channels if exported else 0)

def raw_channel(x):
    return np.ascontiguousarray(x, dtype="<f8").tobytes()


def analyze(source, outputs):
    hop = max(1, round(source.samplerate * .05))
    monitor = Monitor(source.samplerate)
    expected = [hashlib.sha256() for _ in outputs]
    while True:
        x = source.read(hop, dtype="float64", always_2d=True)
        if not len(x):
            break
        monitor.add(x)
        for i, output in enumerate(outputs):
            output.write(x[:, i])
            expected[i].update(raw_channel(x[:, i]))
    require(monitor.frames == len(source), "读取到的帧数与文件信息不符。")
    return monitor.result(bool(outputs)), expected


def verify(path, folder, data, expected):
    with audio_file(path, folder) as f:
        require((f.subtype, f.samplerate, f.channels, len(f)) ==
                ("DOUBLE", data["sample_rate"], 1, data["frames"]), "分轨格式校验失败。")
        got = hashlib.sha256()
        while True:
            block = f.read(65536, dtype="float64")
            if not len(block):
                break
            got.update(raw_channel(block))
        require(got.digest() == expected.digest(), "分轨样本校验失败，未发布。")


def check(raw, split=None):
    path = local(raw)
    destination = local(split) if split is not None else None
    with ExitStack() as opened:
        folder = opened.enter_context(parent(path))
        source = opened.enter_context(audio_file(path, folder))
        rate, channels, frames = source.samplerate, source.channels, len(source)
        require(frames > 0 and 1 <= channels <= 32 and 1000 <= rate <= 384000,
                "录音为空，或声道数、采样率超出检查范围。")
        if destination is None:
            return analyze(source, [])[0]
        require(channels > 1, "单声道录音无需分轨。")
        encoding = "RF64" if frames*8 >= 2**32-2**20 else "WAV"
        require(sf.check_format(encoding, "DOUBLE"), "当前音频库不支持所需的无损格式。")
        with staging(destination, channels*(frames*8 + 65536) + 1024**2) as (stage, sfd, files):
            with ExitStack() as writers:
                outputs = []
                for i in range(channels):
                    target = stage / ("channel_%02d.wav" % (i+1))
                    files.append(target)
                    outputs.append(writers.enter_context(audio_file(target, sfd, encoding=encoding, rate=rate)))
                result, hashes = analyze(source, outputs)
            opened.close()  # reject source mutation before publishing
            for p, expected in zip(files, hashes):
                verify(p, sfd, result, expected)
    return result


def describe(data):
    print("声道 %d，采样率 %d Hz，时长 %.4f 秒。" %
          (data["channels"], data["sample_rate"], data["seconds"]))
    if data["channels"] == 1:
        print("单声道文件，无从判断此前混音是否损失声音。")
    elif data["whole_cancellation"]:
        print("全段平均混音有明显相消风险。建议分轨回听。")
    if data["estimated_single_track"]:
        print("原程序可能仅采用一轨，其他声道独有内容可能遗漏。")
    if not data["above_floor"]:
        print("全段变化很弱，静音或低电平无法作为无相消的证据。")
    if data["intervals"]:
        print("局部疑似相消共 %d 处。下列为混音风险窗口，按原声各轨复听。" % data["intervals"])
        for start, end in data["first_intervals_seconds"]:
            print("%.4f – %.4f 秒" % (start, end))
        if data["omitted_intervals"]:
            print("另有 %d 处未列出。" % data["omitted_intervals"])
    elif data["channels"] > 1 and data["above_floor"]:
        print("局部窗口未触发。较短、部分相消或不同声道的独有语音仍需核对。")
    if data["exported_channels"]:
        print("已校验并导出 %d 轨，请分别听译并按原时间核对。" % data["exported_channels"])


def self_test():
    def test(ok):
        if not ok:
            raise AssertionError()

    def reject(func, *args):
        try:
            func(*args)
        except (Problem, OSError, ValueError, sf.LibsndfileError):
            return
        raise AssertionError()

    for invalid in ("-", "https://invalid/x", "x://invalid", "file:///input", "//host/share", r"\\host\share",
                    "|cat", "../x", "pipe:0", "x" + "\0"):
        reject(local, invalid)
    with tempfile.TemporaryDirectory(prefix=".channels-test-", dir=".") as tmp:
        root = Path(tmp).absolute()
        target = root / "new"
        rate = 16000
        a = .2*np.sin(2*math.pi*440*np.arange(rate*6)/rate)
        b = a.copy()
        b[rate*3:] *= -1

        def fixture(name, samples, subtype="DOUBLE"):
            p = root / (name+".wav")
            sf.write(p, samples, rate, subtype=subtype)
            return p

        p = fixture("half", np.column_stack((a, b)))
        before = hashlib.sha256(p.read_bytes()).digest()
        names = set(root.iterdir())
        r = check(p)
        test(set(root.iterdir()) == names)
        test(r["first_intervals_seconds"] == [[3., 6.]] and not r["estimated_single_track"])
        r = check(p, target)
        test(r["exported_channels"] == 2)
        reject(check, p, target)
        reject(check, p, p)
        test(hashlib.sha256(p.read_bytes()).digest() == before)
        for i, expected in enumerate((a, b), start=1):
            decoded, sr = sf.read(target/("channel_%02d.wav" % i))
            test(sr == rate and np.array_equal(expected, decoded))
        full = check(fixture("opposite", np.column_stack((a, -a)), "PCM_24"))
        test(full["whole_cancellation"] and full["estimated_single_track"])
        silent = check(fixture("quiet", np.zeros((1234, 2))))
        test(not silent["above_floor"] and not silent["intervals"])
        same = check(fixture("stereo", np.column_stack((a, a))))
        test(not same["whole_cancellation"] and not same["intervals"])
        left = check(fixture("left", np.column_stack((a, a*0))))
        test(not left["whole_cancellation"] and not left["intervals"])
        mono = fixture("mono", a[:73])
        test(check(mono)["channels"] == 1)
        reject(check, mono, root/"invalid")
        many = np.tile(np.concatenate((np.column_stack((a[:3200], -a[:3200])),
                                        np.column_stack((a[:3200], a[:3200])))), (35, 1))
        flagged = check(fixture("many", many))
        test(flagged["intervals"] == 35 and flagged["omitted_intervals"] == 3)
        reject(check, root)
        reject(check, root/"missing")
        if os.name != "nt":
            os.mkfifo(root / "fifo")
            reject(check, root/"fifo")
            (root/"link").symlink_to(p)
            reject(check, root/"link")
            (root/"dirlink").symlink_to(target, target_is_directory=True)
            reject(check, p, root/"dirlink"/"bad")
        empty = root / "empty"
        empty.mkdir()
        reject(check, p, empty)
        test(not list(empty.iterdir()))
        bad = fixture("nan", np.full((800, 2), np.nan))
        again = set(root.iterdir())
        reject(check, bad, root/"aborted")
        reject(try_space, root/"nospace")
        reject(try_io_failure, root/"failed")
        test(set(root.iterdir()) == again)
        raced = root/"raced"
        reject(try_race, raced)
        test(raced.is_dir() and not list(raced.iterdir()) and set(root.iterdir()) == again | {raced})
        test("half" not in json.dumps(r))
    print("[PASS] local phase, partial cancellation, silence, intervals, split, rollback, paths")


def try_space(destination):
    with staging(destination, 2**100):
        raise AssertionError()


def try_race(destination):
    with staging(destination, 1) as (stage, sfd, files):
        p = stage/"channel_01.wav"
        files.append(p)
        with audio_file(p, sfd, encoding="WAV", rate=16000) as f:
            f.write(np.zeros(200))
        destination.mkdir()


def try_io_failure(destination):
    with staging(destination, 1) as (stage, sfd, files):
        p = stage/"channel_01.wav"
        files.append(p)
        with audio_file(p, sfd, encoding="WAV", rate=16000) as f:
            f.write(np.zeros(200))
            raise OSError()


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise Problem("参数无效，请用 --help 查看。")


def main():
    parser = Parser(prog="check_channels.py", allow_abbrev=False, description="本机音频声道相消检查，默认只读。")
    parser.add_argument("audio", nargs="?", help="本机普通音频文件")
    parser.add_argument("--split-to", metavar="DIR", help="可选，分轨至全新目录")
    parser.add_argument("--json", action="store_true", help="以 JSON 显示检查结果")
    parser.add_argument("--self-test", action="store_true", help="仅用临时合成录音自检")
    a = parser.parse_args()
    if a.self_test:
        require(a.audio is None and a.split_to is None and not a.json, "自检不接受其他参数。")
        self_test()
        return
    require(a.audio is not None, "请提供音频文件。")
    data = check(a.audio, a.split_to)
    if a.json:
        print(json.dumps(data, ensure_ascii=False, allow_nan=False))
    else:
        describe(data)


if __name__ == "__main__":
    try:
        main()
    except Problem as err:
        print(str(err), file=sys.stderr)
        raise SystemExit(2)
    except KeyboardInterrupt:
        print("已中断，未完成的检查不可采用。", file=sys.stderr)
        raise SystemExit(130)
    except Exception:
        print("检查未完成，请检查输入格式、权限、文件系统和剩余空间。", file=sys.stderr)
        raise SystemExit(2)

