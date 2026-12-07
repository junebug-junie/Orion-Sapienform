from app import cli


def test_iter_lines_streams_before_deadline(monkeypatch):
    """Finite listen must yield lines as they arrive (not only at the end)."""
    chunks = [b"mode=stop left=0\n", b"mode=pi left=1\n"]

    def fake_select(r, w, x, timeout):
        if chunks:
            return ([0], [], [])
        return ([], [], [])

    def fake_read(fd: int, n: int) -> bytes:
        if not chunks:
            return b""
        return chunks.pop(0)

    monkeypatch.setattr(cli.select, "select", fake_select)
    monkeypatch.setattr(cli.os, "read", fake_read)

    got = list(cli.iter_lines(0, seconds=0.2))
    assert got == ["mode=stop left=0", "mode=pi left=1"]


def test_iter_lines_seconds_zero_yields_immediately(monkeypatch):
    """--seconds 0 must yield each line as parsed, not buffer forever."""
    chunks = [b"mode=stop steer=0\n"]
    idle_polls = {"n": 0}

    def fake_select(r, w, x, timeout):
        if chunks:
            return ([0], [], [])
        idle_polls["n"] += 1
        if idle_polls["n"] > 3:
            raise TimeoutError("stop infinite listen in test")
        return ([], [], [])

    def fake_read(fd: int, n: int) -> bytes:
        if not chunks:
            return b""
        return chunks.pop(0)

    monkeypatch.setattr(cli.select, "select", fake_select)
    monkeypatch.setattr(cli.os, "read", fake_read)

    gen = cli.iter_lines(0, seconds=0)
    assert next(gen) == "mode=stop steer=0"
    try:
        next(gen)
        raise AssertionError("expected TimeoutError to end infinite listen")
    except TimeoutError:
        pass


def test_cmd_listen_prints_opened_then_stream(monkeypatch, capsys):
    lines = ["mode=stop left=0 right=0"]

    def fake_open_port(path: str, baud: int) -> int:
        return 42

    def fake_iter(fd: int, seconds: float, on_idle=None):
        assert fd == 42
        assert seconds == 0
        assert on_idle is not None
        yield from lines

    monkeypatch.setattr(cli, "open_port", fake_open_port)
    monkeypatch.setattr(cli, "iter_lines", fake_iter)
    monkeypatch.setattr(cli.termios, "tcflush", lambda *a, **k: None)
    monkeypatch.setattr(cli.os, "close", lambda fd: None)

    code = cli.main(["listen", "--seconds", "0"])
    assert code == 0
    out = capsys.readouterr().out
    assert "body-runtime listen opened port=/dev/ttyUSB0" in out
    assert "mode=stop left=0 right=0" in out
    assert out.index("opened") < out.index("mode=stop")


def test_empty_read_raises_link_down(monkeypatch):
    monkeypatch.setattr(cli.select, "select", lambda *a, **k: ([0], [], []))
    monkeypatch.setattr(cli.os, "read", lambda fd, n: b"")
    try:
        next(cli.iter_lines(0, seconds=1))
    except cli.SerialLinkDown as exc:
        assert "empty read" in str(exc)
    else:
        raise AssertionError("empty serial read must not look like a quiet port")


def test_cmd_listen_missing_port_no_opened_line(monkeypatch, capsys):
    def boom(path: str, baud: int) -> int:
        raise SystemExit(f"serial missing: {path}")

    monkeypatch.setattr(cli, "open_port", boom)
    try:
        cli.main(["listen", "--seconds", "0"])
    except SystemExit as exc:
        assert "serial missing" in str(exc)
    out = capsys.readouterr().out
    assert "opened" not in out
