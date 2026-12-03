"""Terminal smoke on loopback, no browser and no live Claude session needed.

Starts this checkout's serve.py on 127.0.0.1 with a throwaway state folder, and a
throwaway cc-* tmux server running `cat`. Then it checks, against the real processes:
wrong key refused; pairing; a v1 snapshot built from the real transcripts; attach shows
the screen and typed input; a second browser sees the same screen; deleting the key
closes both terminals with 4001 within seconds; the old cookie is refused; the attach
log names both browsers and says why each detached. It never touches the live server's
state folder (~/.orion/dev-universe) or any real Claude tmux session.

    python orion/dev_universe/evals/terminal_loopback_smoke.py
"""

from __future__ import annotations

import asyncio
import json
import re
import secrets
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import aiohttp

REPO = Path(__file__).resolve().parents[3]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def _screen_until(ws, needle: bytes, timeout: float = 15.0) -> bytes:
    buf, end = b"", time.time() + timeout
    while time.time() < end:
        msg = await asyncio.wait_for(ws.receive(), timeout=end - time.time())
        assert msg.type == aiohttp.WSMsgType.BINARY, (msg.type, msg.data)
        buf += msg.data
        if needle in buf:
            return buf
    raise AssertionError(f"{needle!r} never appeared on the terminal")


async def _closed(ws) -> int | None:
    while True:
        msg = await asyncio.wait_for(ws.receive(), timeout=10)
        if msg.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSING, aiohttp.WSMsgType.CLOSED):
            return ws.close_code


async def _check(base: str, state: Path, name: str) -> dict:
    out: dict = {}
    key = (state / "key").read_text().strip()
    async with aiohttp.ClientSession(cookie_jar=aiohttp.CookieJar(unsafe=True)) as s:
        assert (await s.get(f"{base}/pair?key=wrong", allow_redirects=False)).status == 403
        assert (await s.get(f"{base}/pair?key={key}", allow_redirects=False)).status == 302
        snap = await (await s.get(f"{base}/snapshot.json")).json()
        assert snap["schema"] == "orion.dev_universe.snapshot.v1", snap.get("schema")
        assert "repo" in snap and "overlap_baseline" in snap and "open_issues" not in snap["prime"]
        assert all("cost_usd" not in x for x in snap["sessions"])
        out["snapshot"] = {"schema": snap["schema"], "sessions": len(snap["sessions"]),
                           "repo_status": snap["repo"]["status"], "transcripts": snap["sources"]["transcripts"]}
        html = await (await s.get(f"{base}/term?s={name}")).text()
        token = re.search(r'name="term-token" content="([^"]+)"', html).group(1)
        url = f"{base.replace('http', 'ws', 1)}/term/ws?s={name}&t={token}&rows=30&cols=100"
        one = await s.ws_connect(url, headers={"Origin": base, "User-Agent": "smoke-one"})
        await _screen_until(one, b"LOOPBACK-SMOKE-SCREEN")
        await one.send_str("typed-by-smoke\r")
        await _screen_until(one, b"typed-by-smoke")
        two = await s.ws_connect(url, headers={"Origin": base, "User-Agent": "smoke-two"})
        await _screen_until(two, b"typed-by-smoke")
        t0 = time.time()
        (state / "key").unlink()
        codes = [await _closed(one), await _closed(two)]
        out["rotation"] = {"close_codes": codes, "seconds": round(time.time() - t0, 2)}
        assert codes == [4001, 4001], codes
        assert (await s.get(f"{base}/term?s={name}")).status == 403
        assert (await (await s.get(f"{base}/live.json")).json())["paired"] is False
    for _ in range(50):
        log = [json.loads(x) for x in (state / "attach.jsonl").read_text().splitlines()]
        if sum(e["event"] == "detach" for e in log) == 2:
            break
        await asyncio.sleep(0.1)
    out["attach_log"] = [{k: e.get(k) for k in ("event", "user_agent", "others_attached", "reason")} for e in log]
    assert [(e["event"], e.get("user_agent"), e.get("others_attached")) for e in log[:2]] == [
        ("attach", "smoke-one", 0), ("attach", "smoke-two", 1)]
    assert [e.get("reason") for e in log[2:]] == ["key_rotated", "key_rotated"]
    return out


def _tmux_socket(name: str) -> Path | None:
    try:
        out = subprocess.run(["tmux", "-L", name, "display-message", "-p", "#{socket_path}"],
                             capture_output=True, text=True, timeout=5).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return None
    return Path(out) if out else None


def main() -> int:
    name = f"cc-smoke-{secrets.token_hex(3)}"
    port = _free_port()
    with tempfile.TemporaryDirectory() as tmp:
        state = Path(tmp) / "state"
        log_path = Path(tmp) / "server.log"
        server = None
        sock = None
        try:
            subprocess.run(["tmux", "-L", name, "-f", "/dev/null", "new-session", "-d", "-s", "main",
                            "bash -c 'echo LOOPBACK-SMOKE-SCREEN; exec cat'"], check=True)
            sock = _tmux_socket(name)
            with open(log_path, "wb") as log:
                server = subprocess.Popen([sys.executable, "-m", "orion.dev_universe.serve", "--host", "127.0.0.1",
                                           "--port", str(port), "--state-dir", str(state)], cwd=REPO,
                                          stdout=log, stderr=subprocess.STDOUT)
            for _ in range(100):
                try:
                    socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
                    break
                except OSError:
                    time.sleep(0.1)
            out = asyncio.run(_check(f"http://127.0.0.1:{port}", state, name))
        except BaseException:
            if log_path.exists():
                print("--- serve.py output ---\n" + log_path.read_text(errors="replace")[-4000:], file=sys.stderr)
            raise
        finally:
            if server is not None:
                server.terminate()
                try:
                    server.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()
            subprocess.run(["tmux", "-L", name, "kill-server"], capture_output=True)
            if sock is not None:
                sock.unlink(missing_ok=True)  # kill-server leaves the socket file behind
    print(json.dumps({"ok": True, **out}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
