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


def test_the_end_of_her_speech_is_the_second_enter_not_the_end_of_arecord(monkeypatch):
    from app import cli

    now = [100.0]

    class _SlowToEnd(_Proc):
        def communicate(self, timeout=None):
            now[0] += 1.5    # arecord hands over its bytes
            return super().communicate(timeout)

    monkeypatch.setattr(cli.time, "monotonic", lambda: now[0])
    keys = iter(["\n", "\n"])
    assert _capture_loop(30, stop_check=lambda: False, read_key=lambda: next(keys),
                         spawn=lambda: _SlowToEnd(b"RIFF" + b"\x00" * 120), clock=lambda: 0)
    assert cli.LAST_CAPTURE_ENDED == 100.0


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


# --------------------------------------------------------------------------
# review round 2 (PR #5093): the capture path must check its card number the
# same way the play path does. ORION_BODY_AUDIO_MIC used to default to a bare
# plughw:1,0 with no /proc/asound check and no stamp -- after a replug that
# number can name the Pi jack or an HDMI device with no microphone, and every
# turn would fail as silence nobody could trace.
# --------------------------------------------------------------------------


def _fake_asound_capture(tmp_path):
    c1 = tmp_path / "card1"
    c1.mkdir()
    (c1 / "stream0").write_text(
        "C920 (USB Audio) at usb-0000:01:00.0-1.2, Full Speed USB\nCapture:\n"
    )
    c4 = tmp_path / "card4"
    c4.mkdir()
    (c4 / "stream0").write_text(
        "Jieli USB Audio at usb-0000:01:00.0-1.4, Full Speed USB\nPlayback:\n"
    )
    return tmp_path


def test_resolve_capture_card_accepts_a_real_capture_card(tmp_path):
    from app.cli import _resolve_capture_card

    root = _fake_asound_capture(tmp_path)
    got = _resolve_capture_card("1", {"ORION_BODY_PROC_ASOUND": str(root)})
    assert got.startswith("card1 (C920")


def test_resolve_capture_card_refuses_playback_only_or_absent(tmp_path):
    from app.cli import _resolve_capture_card

    root = _fake_asound_capture(tmp_path)
    # card 4 is playback-only (the speaker): it cannot capture.
    try:
        _resolve_capture_card("4", {"ORION_BODY_PROC_ASOUND": str(root)})
        assert False, "a playback-only card must not pass as the mic"
    except RuntimeError as exc:
        assert "not a USB capture card" in str(exc)
    try:
        _resolve_capture_card("9", {"ORION_BODY_PROC_ASOUND": str(root)})
        assert False, "an absent card must not pass"
    except RuntimeError as exc:
        assert "capture cards seen" in str(exc)


def test_spawn_arecord_refuses_unset_or_moved_mic(monkeypatch, tmp_path):
    """The old code: mic = env.get(..., "plughw:1,0") and Popen. Unset or
    moved must raise before arecord starts -- a turn against a dead mic is a
    failed turn, not silence."""
    from app.cli import _spawn_arecord

    monkeypatch.delenv("ORION_BODY_AUDIO_MIC", raising=False)
    monkeypatch.setenv("ORION_BODY_PROC_ASOUND", str(tmp_path / "gone"))
    try:
        _spawn_arecord()
        assert False, "an unset mic must refuse"
    except RuntimeError as exc:
        assert "unset" in str(exc)

    root = _fake_asound_capture(tmp_path)
    monkeypatch.setenv("ORION_BODY_PROC_ASOUND", str(root))
    monkeypatch.setenv("ORION_BODY_AUDIO_MIC", "4")  # the speaker, not the mic
    try:
        _spawn_arecord()
        assert False, "a moved mic number must refuse"
    except RuntimeError as exc:
        assert "not a USB capture card" in str(exc)


def test_spawn_arecord_stamps_the_device_it_opens(monkeypatch, tmp_path, capsys):
    """Every clip's origin is stamped: the resolved device string is printed
    once per spawn (the Pi log carries it; Hub rows carry the play side)."""
    from app.cli import _spawn_arecord

    root = _fake_asound_capture(tmp_path)
    monkeypatch.setenv("ORION_BODY_PROC_ASOUND", str(root))
    monkeypatch.setenv("ORION_BODY_AUDIO_MIC", "1")

    opened = {}

    def _fake_popen(args, **kw):
        opened["args"] = list(args)

        class _P:
            pass

        return _P()

    monkeypatch.setattr("subprocess.Popen", _fake_popen)
    _spawn_arecord()
    assert opened["args"][:2] == ["arecord", "-q"]
    assert "plughw:1,0" in opened["args"]
    err = capsys.readouterr().err
    assert "capture device: card1 (C920" in err


# --------------------------------------------------------------------------
# review round 3 (PR #5093) Q5: the value FORMAT of ORION_BODY_AUDIO_MIC
# changed meaning this PR (plughw string -> bare card number). A Hermes .env
# that still carries the old format must fail with a message that names the
# fix, not one that reads like a moved card.
# --------------------------------------------------------------------------


def test_old_plughw_format_names_the_fix_in_the_error(tmp_path):
    from app.cli import _resolve_capture_card

    root = _fake_asound_capture(tmp_path)
    for bad in ("plughw:1,0", "hw:1,0"):
        try:
            _resolve_capture_card(bad, {"ORION_BODY_PROC_ASOUND": str(root)})
            assert False, f"{bad!r} must refuse"
        except RuntimeError as exc:
            msg = str(exc)
            assert "CARD NUMBER" in msg, msg
            assert "not a plughw string" in msg, msg


def test_spawn_arecord_stashes_the_device_for_the_upload(monkeypatch, tmp_path):
    """Round 3 (Q4): the resolved string must survive _spawn_arecord's stderr
    so the clip upload can carry it to Hub."""
    import app.cli as cli
    from app.cli import _spawn_arecord

    root = _fake_asound_capture(tmp_path)
    monkeypatch.setenv("ORION_BODY_PROC_ASOUND", str(root))
    monkeypatch.setenv("ORION_BODY_AUDIO_MIC", "1")
    monkeypatch.setattr("subprocess.Popen", lambda args, **kw: object())

    cli.LAST_CAPTURE_DEVICE = None
    _spawn_arecord()
    assert cli.LAST_CAPTURE_DEVICE is not None
    assert cli.LAST_CAPTURE_DEVICE.startswith("card1 (C920")
    assert cli._capture_meta() == {"capture_device": cli.LAST_CAPTURE_DEVICE}


def test_capture_meta_is_none_before_any_capture():
    """No capture has run: no meta, so the upload keeps its old shape."""
    import app.cli as cli

    cli.LAST_CAPTURE_DEVICE = None
    assert cli._capture_meta() is None
