"""terminal.bridge against a real tmux server: input reaches the session, output comes
back, and closing the bridge detaches without ending the session."""

from __future__ import annotations

import asyncio
import shutil
import subprocess
import tempfile
import uuid

import pytest

from orion.dev_universe import terminal

pytestmark = pytest.mark.skipif(shutil.which("tmux") is None, reason="tmux not installed")


@pytest.fixture(autouse=True)
def private_tmux_dir(monkeypatch):
    """Test tmux servers get their own socket folder. In the real one (/tmp/tmux-<uid>)
    they left dead cc-test-* sockets that the map and the SSH login check then scan.
    A short /tmp path, because a tmux socket path must fit in about 100 bytes."""
    d = tempfile.mkdtemp(prefix="du-tmux-", dir="/tmp")
    monkeypatch.setenv("TMUX_TMPDIR", d)
    yield d
    shutil.rmtree(d, ignore_errors=True)


def test_bridge_round_trip_and_detach_keeps_session():
    name = f"cc-test-{uuid.uuid4().hex[:6]}"
    subprocess.run(["tmux", "-L", name, "-f", "/dev/null", "new-session", "-d", "-s", name, "-x", "80", "-y", "24",
                    "--", "cat"], check=True)
    try:
        async def go():
            inbox: asyncio.Queue = asyncio.Queue()
            seen = bytearray()

            async def send(data: bytes):
                seen.extend(data)

            async def receive():
                while True:
                    item = await inbox.get()
                    if item is None:
                        return
                    yield item

            task = asyncio.create_task(terminal.bridge(name, send, receive, rows=24, cols=80))
            await asyncio.sleep(1.0)
            await inbox.put(b'\x00{"resize": [30, 100]}')
            await inbox.put(b'\x00{"resize": ["a", 1]}')  # malformed control: ignored, not fatal
            await inbox.put(b'\x00{"resize": [1e999, 1]}')
            await inbox.put('{"resize": [1, 1]}')  # typed text that looks like JSON is still typed
            await inbox.put("hello-from-browser\r")

            async def wait_for(marker: bytes) -> bytes:
                for _ in range(80):
                    if marker in seen:
                        break
                    await asyncio.sleep(0.1)
                return bytes(seen)

            before_paste = await wait_for(b"hello-from-browser")
            # tmux sends screen redraws, not a byte stream, so earlier text can scroll away;
            # what matters is that a big paste does not wedge the bridge.
            await inbox.put("x" * 200_000 + "\r")
            await inbox.put("after-paste\r")
            after_paste = await wait_for(b"after-paste")
            await inbox.put(None)  # the tab closed
            await asyncio.wait_for(task, timeout=10)
            return before_paste, after_paste

        before_paste, after_paste = asyncio.run(go())
        assert b"hello-from-browser" in before_paste
        assert b'{"resize": [1, 1]}' in before_paste
        assert b"after-paste" in after_paste
        alive = subprocess.run(["tmux", "-L", name, "has-session"], capture_output=True)
        assert alive.returncode == 0, "closing the browser tab must not end the Claude session"
    finally:
        subprocess.run(["tmux", "-L", name, "kill-server"], capture_output=True)


def test_bridge_refuses_other_names():
    async def go():
        async def send(_):
            pass

        async def receive():
            if False:
                yield b""
        await terminal.bridge("bash", send, receive)
    with pytest.raises(ValueError):
        asyncio.run(go())


def test_parse_control_rejects_malformed():
    assert terminal.parse_control(b'\x00{"resize": [30, 100]}') == (30, 100)
    for bad in (b"\x00{}", b"\x00not json", b'\x00{"resize": ["a", 1]}', b'\x00{"resize": [1e999, 1]}',
                b'\x00{"resize": [1, 2, 3]}', b"\x00\xff"):
        assert terminal.parse_control(bad) is None, bad


def test_claude_tmux_conf_turns_the_prefix_off_in_real_tmux():
    """No prefix key: Ctrl+B reaches Claude, and an attached browser cannot reach
    new-window or the command prompt through tmux."""
    from pathlib import Path
    conf = Path(__file__).resolve().parents[3] / "scripts" / "claude_tmux.conf"
    name = f"cc-conf-{uuid.uuid4().hex[:6]}"
    subprocess.run(["tmux", "-L", name, "-f", str(conf), "new-session", "-d", "-s", name, "--", "cat"], check=True)
    try:
        show = lambda opt: subprocess.run(["tmux", "-L", name, "show", "-gv", opt], capture_output=True, text=True).stdout.strip()
        assert show("prefix") == "None" and show("prefix2") == "None"
        keys = subprocess.run(["tmux", "-L", name, "list-keys", "-T", "prefix"], capture_output=True, text=True).stdout
        assert keys.strip() == ""
        assert show("escape-time") == "10"
    finally:
        subprocess.run(["tmux", "-L", name, "kill-server"], capture_output=True)
