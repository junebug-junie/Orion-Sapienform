from __future__ import annotations

import io
import stat
import sys
import tarfile

import pytest

from orion.dig import __main__ as dig


@pytest.fixture
def fake_git(tmp_path, monkeypatch):
    """A git whose archive has more padding after the end mark than a pipe holds."""
    def make(body: str):
        exe = tmp_path / "bin" / "git"
        exe.parent.mkdir(exist_ok=True)
        exe.write_text(f"#!{sys.executable}\n{body}")
        exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
        monkeypatch.setenv("PATH", str(exe.parent), prepend=":")
    (tmp_path / "past").mkdir()
    monkeypatch.setattr(dig, "past_dir", lambda: tmp_path / "past")
    monkeypatch.setattr(dig, "repo", lambda: tmp_path)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        info = tarfile.TarInfo("a.txt")
        info.size = 2
        tar.addfile(info, io.BytesIO(b"hi"))
    (tmp_path / "a.tar").write_bytes(buf.getvalue() + b"\0" * 1_000_000)
    make(f"import sys; sys.stdout.buffer.write(open({str(tmp_path / 'a.tar')!r}, 'rb').read())")
    return make


def test_padding_after_the_end_of_the_archive_does_not_hang_the_export(fake_git, tmp_path):
    dig._export("0" * 40, tmp_path / "past" / "day", {"x": 1})
    assert (tmp_path / "past" / "day" / "a.txt").read_text() == "hi"


def test_a_git_that_never_ends_is_a_plain_error(fake_git, tmp_path, monkeypatch):
    fake_git("import time; time.sleep(60)")
    monkeypatch.setattr(dig, "EXPORT_TIMEOUT_SEC", 0.5)
    with pytest.raises(dig.DigError, match="export of"):
        dig._export("0" * 40, tmp_path / "past" / "day", {})
    assert list((tmp_path / "past").iterdir()) == []
