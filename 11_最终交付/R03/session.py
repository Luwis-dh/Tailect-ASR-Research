"""Supervised local ASR. stdin/stdout JSON lines, one request at a time."""
import contextlib
import json
import multiprocessing as mp
import sys
import time

from transcribe import LOAD_LIMIT, Inbox, Request, local_file, packet, reap, reason, utf8_output, worker_logs


def serve(pipe):
    try:
        with worker_logs():
            from r3_stream import Engine
            engine = Engine()
            pipe.send(('ready',))
            while True:
                path = pipe.recv()
                if path is None:
                    break
                engine.transcribe(path, callback=lambda *msg: pipe.send(msg))
                pipe.send(('done',))
    except (EOFError, BrokenPipeError):
        pass
    except Exception as exc:
        with contextlib.suppress(OSError, EOFError):
            pipe.send(('error', type(exc).__name__))
    finally:
        pipe.close()


class Session:
    """For a single local caller. A failed worker is discarded before the next request."""
    def __init__(self):
        self.proc = self.pipe = self.inbox = None
        self.loaded = 0.

    def start(self):
        if self.proc and self.proc.is_alive():
            return
        self.close()
        t = time.monotonic()
        self.loaded = 0.
        child = None
        try:
            ctx = mp.get_context('spawn')
            self.pipe, child = ctx.Pipe()
            self.proc = ctx.Process(target=serve, args=(child,), daemon=True)
            self.proc.start()
            child.close()
            self.inbox = Inbox(self.pipe)
            if self.inbox.receive(LOAD_LIMIT - (time.monotonic() - t)) != ('ready',):
                raise ValueError('startup')
            self.loaded = time.monotonic() - t
        except BaseException:
            self.close(force=True)
            raise
        finally:
            if child is not None:
                child.close()

    def close(self, force=False):
        if not force and self.proc and self.proc.pid is not None and self.proc.is_alive():
            with contextlib.suppress(OSError, EOFError):
                self.pipe.send(None)
            self.proc.join(.5)
        reap(self.proc, self.pipe, self.inbox, force=True)
        self.proc = self.pipe = self.inbox = None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *args):
        self.close()

    def transcribe(self, path):
        req = Request()
        error = loaded = None
        try:
            path = local_file(path)
            req.stage = 'load'
            self.start()
            loaded = self.loaded
            req.start = time.monotonic()  # session elapsed excludes cold load
            req.stage = 'send'
            self.pipe.send(path)
            req.receive(self.inbox)
        except Exception as exc:
            error = reason(exc)
            if req.stage != 'input':
                self.close(force=True)
        except BaseException:
            self.close(force=True)
            raise
        return req.result(error, loaded)


def unique_keys(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError('duplicate JSON key')
    return obj


def invalid_constant(_):
    raise ValueError('JSON constant')


def respond(session, line):
    req = Request()
    try:
        if isinstance(line, bytes):
            line = line.decode('utf-8')
        obj = json.loads(line, object_pairs_hook=unique_keys, parse_constant=invalid_constant)
        if not isinstance(obj, dict) or not isinstance(obj.get('audio'), str):
            raise TypeError('audio')
        return session.transcribe(obj['audio'])
    except Exception as exc:
        return req.result(reason(exc))


def main():
    utf8_output()
    session = Session()
    startup = Request('load')
    try:
        try:
            session.start()
        except Exception as exc:
            print(packet(startup.result(reason(exc))), flush=True)
            return 2
        print('ready %.3f s' % session.loaded, file=sys.stderr, flush=True)
        for line in getattr(sys.stdin, 'buffer', sys.stdin):
            print(packet(respond(session, line)), flush=True)
    finally:
        session.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
