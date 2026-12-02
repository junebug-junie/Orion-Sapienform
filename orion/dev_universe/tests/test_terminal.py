"""terminal.bridge against a real tmux server: input reaches the session, output comes
back, and closing the bridge detaches without ending the session."""

from __future__ import annotations

import asyncio
import shutil
import subprocess
import uuid

import pytest

from orion.dev_universe import terminal

pytestmark = pytest.mark.skipif(shutil.which("tmux") is None, reason="tmux not installed")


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
            await inbox.put('{"resize": [30, 100]}')
            await inbox.put("hello-from-browser\r")
            for _ in range(50):
                if b"hello-from-browser" in seen:
                    break
                await asyncio.sleep(0.1)
            await inbox.put(None)  # the tab closed
            await asyncio.wait_for(task, timeout=10)
            return bytes(seen)

        seen = asyncio.run(go())
        assert b"hello-from-browser" in seen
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
