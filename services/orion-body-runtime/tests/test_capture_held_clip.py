"""Hold-to-talk capture. No ALSA, no tty.

Enter starts, Enter stops. A terminal does not report key release, so a
blocking read(1) cannot see a release. Stop returns before arecord starts.
A clip that is not a RIFF wav is None, and arecord's stderr is kept.
"""
from app.cli import _capture_loop, finish_arecord


class _Proc:
    def __init__(self, stdout: bytes, stderr: bytes = b"", returncode: int = 0):
        self._stdout = stdout
        self._stderr = stderr
        self.returncode = returncode
        self.killed = False

    def terminate(self):
        self.returncode = self.returncode if self.returncode is not None else -15

    def kill(self):
        self.killed = True

    def communicate(self, timeout=None):
        return self._stdout, self._stderr


def test_stop_before_enter_never_starts_arecord():
    spawned = []

    def _read():
        return ""

    def _spawn():
        spawned.append(1)
        return _Proc(b"")

    assert _capture_loop(30, stop_check=lambda: True, read_key=_read, spawn=_spawn, clock=lambda: 0) is None
    assert spawned == []


def test_second_enter_returns_the_wav():
    keys = iter(["\n", "\n"])
    wav = b"RIFF" + b"\x00" * 120

    def _read():
        return next(keys)

    out = _capture_loop(
        30,
        stop_check=lambda: False,
        read_key=_read,
        spawn=lambda: _Proc(wav),
        clock=lambda: 0,
    )
    assert out is not None
    import base64
    assert base64.b64decode(out).startswith(b"RIFF")


def test_no_soundcards_is_not_a_silent_clip(capsys):
    proc = _Proc(b"", stderr=b"arecord: no soundcards found", returncode=1)
    assert finish_arecord(proc) is None
    assert "no soundcards found" in capsys.readouterr().err


def test_short_bytes_are_not_a_wav():
    proc = _Proc(b"RIFF", returncode=0)
    assert finish_arecord(proc) is None
