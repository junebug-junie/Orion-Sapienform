"""Tiny Redis PUBLISH for PhysicalBodyState. No redis package.

The body image stays small. This speaks just enough of the Redis wire
protocol to PUBLISH one message. TLS (``rediss``) is refused rather than
pretended. A down bus returns False; the listen loop keeps running.
"""

from __future__ import annotations

import socket
from urllib.parse import unquote, urlparse

PHYSICAL_BODY_STATE_CHANNEL = "orion:physical_body:state"


def _bulk(text: str) -> bytes:
    raw = text.encode("utf-8")
    return b"$%d\r\n" % len(raw) + raw + b"\r\n"


def _command(*parts: str) -> bytes:
    return b"*%d\r\n" % len(parts) + b"".join(_bulk(part) for part in parts)


def _read_line(sock: socket.socket) -> bytes:
    buf = b""
    while b"\r\n" not in buf:
        chunk = sock.recv(1)
        if not chunk:
            break
        buf += chunk
        if len(buf) > 4096:
            break
    return buf


def publish_message(url: str, channel: str, message: str, *, timeout_s: float = 0.4) -> bool:
    """PUBLISH ``message`` to ``channel``. False on any failure. Never raises."""

    if not url or not channel:
        return False
    try:
        parsed = urlparse(url)
    except ValueError:
        return False
    if parsed.scheme != "redis":
        return False
    host = parsed.hostname or ""
    if not host:
        return False
    port = parsed.port or 6379
    db = 0
    if parsed.path and parsed.path != "/":
        try:
            db = int(parsed.path.strip("/"))
        except ValueError:
            return False
    password = unquote(parsed.password) if parsed.password else ""
    try:
        sock = socket.create_connection((host, port), timeout=timeout_s)
    except OSError:
        return False
    try:
        sock.settimeout(timeout_s)
        if password:
            sock.sendall(_command("AUTH", password))
            reply = _read_line(sock)
            if not reply.startswith(b"+"):
                return False
        if db:
            sock.sendall(_command("SELECT", str(db)))
            reply = _read_line(sock)
            if not reply.startswith(b"+"):
                return False
        sock.sendall(_command("PUBLISH", channel, message))
        reply = _read_line(sock)
        return reply.startswith(b":")
    except OSError:
        return False
    finally:
        try:
            sock.close()
        except OSError:
            pass
