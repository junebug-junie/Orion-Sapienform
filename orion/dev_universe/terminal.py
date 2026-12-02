"""Bridge one browser websocket to ``tmux -L <cc-name> attach`` under a pseudo-terminal.

Closing the tab detaches; the Claude session keeps running in tmux. Only cc-* tmux
servers (scripts/claude_tmux.bash) can be attached, never an arbitrary command.
"""

from __future__ import annotations

import asyncio
import fcntl
import json
import os
import signal
import struct
import termios
from typing import Awaitable, Callable

from orion.dev_universe.live import TMUX_NAME_RE


def set_winsize(fd: int, rows: int, cols: int) -> None:
    rows = max(5, min(int(rows), 500))
    cols = max(20, min(int(cols), 1000))
    fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))


def _make_controlling_tty() -> None:  # runs in the child after setsid()
    fcntl.ioctl(0, termios.TIOCSCTTY, 0)


async def bridge(name: str, send: Callable[[bytes], Awaitable[None]], receive, *, rows: int = 40, cols: int = 120,
                 tmux_bin: str = "tmux") -> int | None:
    """send(bytes) pushes terminal output; receive() yields client messages:
    bytes or str input, or JSON text {"resize": [rows, cols]}. Returns the client's exit code."""
    if not TMUX_NAME_RE.match(name):
        raise ValueError(f"not a Claude tmux session name: {name!r}")
    master, slave = os.openpty()
    set_winsize(master, rows, cols)
    env = {k: v for k, v in os.environ.items() if k not in ("TMUX", "TMUX_PANE")}
    env["TERM"] = "xterm-256color"
    proc = await asyncio.create_subprocess_exec(
        tmux_bin, "-L", name, "attach-session",
        stdin=slave, stdout=slave, stderr=slave, env=env,
        start_new_session=True, preexec_fn=_make_controlling_tty,
    )
    os.close(slave)
    loop = asyncio.get_running_loop()
    out_q: asyncio.Queue[bytes | None] = asyncio.Queue()

    def readable() -> None:
        try:
            data = os.read(master, 65536)
        except OSError:
            data = b""
        if not data:
            loop.remove_reader(master)
            out_q.put_nowait(None)
        else:
            out_q.put_nowait(data)

    loop.add_reader(master, readable)

    async def pump_out() -> None:
        while True:
            data = await out_q.get()
            if data is None:
                return
            await send(data)

    async def pump_in() -> None:
        async for msg in receive():
            if isinstance(msg, str):
                if msg.startswith("{"):
                    try:
                        ctl = json.loads(msg)
                    except ValueError:
                        ctl = None
                    if isinstance(ctl, dict) and isinstance(ctl.get("resize"), list) and len(ctl["resize"]) == 2:
                        set_winsize(master, *ctl["resize"])
                        continue
                msg = msg.encode()
            os.write(master, msg)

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
