"""Bridge one browser websocket to ``tmux -L <cc-name> attach`` under a pseudo-terminal.

Closing the tab detaches; the Claude session keeps running in tmux. Only cc-* tmux
servers (scripts/claude_tmux.bash) can be attached. Their config turns the tmux prefix
key off, so a browser cannot open a plain shell window through tmux either.

Protocol: text frames are keystrokes, always. A binary frame starting with NUL is a
control message (JSON, e.g. {"resize": [rows, cols]}), so typed or pasted text can never
be mistaken for one. Other binary frames are keystrokes too.
"""

from __future__ import annotations

import asyncio
import errno
import fcntl
import json
import math
import os
import signal
import struct
import termios
from typing import Awaitable, Callable

from orion.dev_universe.live import TMUX_NAME_RE


# Output frames queued for a slow browser before the pty stops being read (back-pressure).
OUT_QUEUE_HIGH = 256
OUT_QUEUE_LOW = 32


def set_winsize(fd: int, rows: int, cols: int) -> None:
    rows = max(5, min(int(rows), 500))
    cols = max(20, min(int(cols), 1000))
    fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))


def parse_control(frame: bytes) -> tuple[int, int] | None:
    """(rows, cols) from a NUL-prefixed resize frame, or None for anything malformed."""
    try:
        msg = json.loads(frame[1:].decode())
        rows, cols = msg["resize"]
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (rows, cols)):
            return None
        return int(rows), int(cols)
    except (ValueError, KeyError, TypeError, UnicodeDecodeError):
        return None


def _make_controlling_tty() -> None:  # runs in the child after setsid()
    fcntl.ioctl(0, termios.TIOCSCTTY, 0)


async def bridge(name: str, send: Callable[[bytes], Awaitable[None]], receive, *, rows: int = 40, cols: int = 120,
                 tmux_bin: str = "tmux") -> int | None:
    """send(bytes) pushes terminal output; receive() yields client messages:
    bytes or str input, or JSON text {"resize": [rows, cols]}. Returns the client's exit code."""
    if not TMUX_NAME_RE.match(name):
        raise ValueError(f"not a Claude tmux session name: {name!r}")
    master, slave = os.openpty()
    try:
        set_winsize(master, rows, cols)
        env = {k: v for k, v in os.environ.items() if k not in ("TMUX", "TMUX_PANE")}
        env["TERM"] = "xterm-256color"
        proc = await asyncio.create_subprocess_exec(
            tmux_bin, "-L", name, "attach-session",
            stdin=slave, stdout=slave, stderr=slave, env=env,
            start_new_session=True, preexec_fn=_make_controlling_tty,
        )
    except BaseException:
        os.close(master)
        os.close(slave)
        raise
    os.close(slave)
    os.set_blocking(master, False)
    loop = asyncio.get_running_loop()
    out_q: asyncio.Queue[bytes | None] = asyncio.Queue()
    reading = True

    def readable() -> None:
        nonlocal reading
        try:
            data = os.read(master, 65536)
        except BlockingIOError:
            return
        except OSError:
            data = b""
        if not data:
            loop.remove_reader(master)
            reading = False
            out_q.put_nowait(None)
            return
        out_q.put_nowait(data)
        if out_q.qsize() >= OUT_QUEUE_HIGH:  # the browser is slow: stop reading until it catches up
            loop.remove_reader(master)
            reading = False

    loop.add_reader(master, readable)

    async def pump_out() -> None:
        nonlocal reading
        while True:
            data = await out_q.get()
            if data is None:
                return
            await send(data)
            if not reading and out_q.qsize() <= OUT_QUEUE_LOW and proc.returncode is None:
                reading = True
                loop.add_reader(master, readable)

    async def write_all(data: bytes) -> None:
        view = memoryview(data)
        while view:
            try:
                n = os.write(master, view)
                view = view[n:]
            except BlockingIOError:
                await asyncio.sleep(0.01)
            except OSError as exc:
                if exc.errno == errno.EIO:  # the tmux client is gone
                    return
                raise

    async def pump_in() -> None:
        async for msg in receive():
            if isinstance(msg, (bytes, bytearray)) and msg[:1] == b"\x00":
                size = parse_control(bytes(msg))
                if size:
                    set_winsize(master, *size)
                continue
            await write_all(msg.encode() if isinstance(msg, str) else bytes(msg))

    out_task = asyncio.create_task(pump_out())
    in_task = asyncio.create_task(pump_in())
    try:
        await asyncio.wait({out_task, in_task}, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for t in (out_task, in_task):
            t.cancel()
        try:
            loop.remove_reader(master)
        except (ValueError, OSError):
            pass
        if proc.returncode is None:
            # SIGHUP to the tmux client = the window closed: tmux detaches it, the session lives on.
            try:
                proc.send_signal(signal.SIGHUP)
            except ProcessLookupError:
                pass
        try:
            await asyncio.wait_for(proc.wait(), timeout=5)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
        os.close(master)
    return proc.returncode
