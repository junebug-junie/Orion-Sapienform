"""Serial line contract for firmware/orion-body-uno.

v2 (firmware orion_body_uno_v2, proto=2) is the live contract: every motion
command names the Uno boot session, a strictly increasing sequence number, and
a command id. v1.x telemetry is still parsed so the runtime can report an
un-reflashed Uno honestly, but the runtime never sends motion to a proto-1 Uno.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional, Union

MAX_SPEED = 120
DEFAULT_TTL_MS = 200
MAX_TTL_MS = 1000
# Firmware loop is two pulseIn(25ms) + delay(20) ~ 70ms+; shorter TTLs can expire unread.
MIN_TTL_MS = 100
CMD_ID_RE = re.compile(r"^[0-9A-Za-z_-]{1,16}$")

# v1.x telemetry (no session / seq).
TELEMETRY_V1_RE = re.compile(
    r"^mode=(?P<mode>rc|pi|stop)\s+"
    r"steer=(?P<steer>-?\d+)\s+"
    r"throttle=(?P<throttle>-?\d+)\s+"
    r"left=(?P<left>-?\d+)\s+"
    r"right=(?P<right>-?\d+)\s*$"
)
TELEMETRY_V2_RE = re.compile(
    r"^t mode=(?P<mode>rc|pi|stop|estop) steer=(?P<steer>-?\d+) throttle=(?P<throttle>-?\d+) "
    r"left=(?P<left>-?\d+) right=(?P<right>-?\d+) seq=(?P<seq>\d+) session=(?P<session>[0-9a-f]{8}) "
    r"fault=(?P<fault>\d+) estop=(?P<estop>nf|ok|latched) up=(?P<up>\d+)\s*$"
)
BOOT_RE = re.compile(
    r"^boot orion-body-uno (?P<version>\S+)"
    r"(?: proto=(?P<proto>\d+) session=(?P<session>[0-9a-f]{8}) reset=(?P<reset>\w+))?\s*$"
)
HELLO_RE = re.compile(
    r"^hello proto=(?P<proto>\d+) fw=(?P<fw>\S+) session=(?P<session>[0-9a-f]{8}) "
    r"last_seq=(?P<last_seq>\d+) fault=(?P<fault>\d+) estop=(?P<estop>nf|ok|latched)\s*$"
)
ACK_RE = re.compile(
    r"^ack m (?P<seq>\d+) (?P<cmd_id>\S+) (?P<left>-?\d+) (?P<right>-?\d+) (?P<ttl>\d+)\s*$"
)
NAK_RE = re.compile(r"^nak m (?P<seq>-?\d+) (?P<cmd_id>\S+) (?P<reason>\w+)\s*$")
# v1.2 ack, kept so legacy lines are recognised in logs.
OK_M_V1_RE = re.compile(r"^ok m (?P<left>-?\d+) (?P<right>-?\d+) (?P<ttl>\d+)\s*$")


@dataclass(frozen=True)
class Telemetry:
    mode: str
    steer: int
    throttle: int
    left: int
    right: int
    proto: int = 1
    seq: Optional[int] = None
    session: Optional[str] = None
    fault: int = 0
    estop: str = "nf"
    up_ms: Optional[int] = None


@dataclass(frozen=True)
class BootBanner:
    version: str
    proto: int = 1
    session: Optional[str] = None
    reset: Optional[str] = None


@dataclass(frozen=True)
class HelloReply:
    proto: int
    fw: str
    session: str
    last_seq: int
    fault: int
    estop: str


@dataclass(frozen=True)
class MotorAck:
    left: int
    right: int
    ttl_ms: int
    seq: Optional[int] = None
    cmd_id: Optional[str] = None


@dataclass(frozen=True)
class MotorNak:
    seq: int
    cmd_id: str
    reason: str


Parsed = Union[Telemetry, BootBanner, HelloReply, MotorAck, MotorNak, str, None]


def parse_line(line: str) -> Parsed:
    text = (line or "").strip()
    if not text:
        return None
    m = TELEMETRY_V2_RE.match(text)
    if m:
        return Telemetry(
            mode=m["mode"], steer=int(m["steer"]), throttle=int(m["throttle"]),
            left=int(m["left"]), right=int(m["right"]), proto=2, seq=int(m["seq"]),
            session=m["session"], fault=int(m["fault"]), estop=m["estop"], up_ms=int(m["up"]),
        )
    m = TELEMETRY_V1_RE.match(text)
    if m:
        return Telemetry(
            mode=m["mode"], steer=int(m["steer"]), throttle=int(m["throttle"]),
            left=int(m["left"]), right=int(m["right"]),
        )
    m = BOOT_RE.match(text)
    if m:
        return BootBanner(
            version=m["version"], proto=int(m["proto"] or 1), session=m["session"], reset=m["reset"]
        )
    m = HELLO_RE.match(text)
    if m:
        return HelloReply(
            proto=int(m["proto"]), fw=m["fw"], session=m["session"], last_seq=int(m["last_seq"]),
            fault=int(m["fault"]), estop=m["estop"],
        )
    m = ACK_RE.match(text)
    if m:
        return MotorAck(
            left=int(m["left"]), right=int(m["right"]), ttl_ms=int(m["ttl"]),
            seq=int(m["seq"]), cmd_id=m["cmd_id"],
        )
    m = NAK_RE.match(text)
    if m:
        return MotorNak(seq=int(m["seq"]), cmd_id=m["cmd_id"], reason=m["reason"])
    m = OK_M_V1_RE.match(text)
    if m:
        return MotorAck(left=int(m["left"]), right=int(m["right"]), ttl_ms=int(m["ttl"]))
    if text == "ok stop":
        return "ok_stop"
    if text.startswith("err "):
        return text
    return None


def format_stop() -> bytes:
    return b"stop\n"


def format_hello() -> bytes:
    return b"hello\n"


def check_motor(left: int, right: int, ttl_ms: int) -> None:
    """Range check shared by gate and formatter. Raises ValueError (no silent clamp)."""
    if not (-MAX_SPEED <= int(left) <= MAX_SPEED and -MAX_SPEED <= int(right) <= MAX_SPEED):
        raise ValueError(f"motor speed out of range [{-MAX_SPEED}, {MAX_SPEED}]: {left} {right}")
    if not (MIN_TTL_MS <= int(ttl_ms) <= MAX_TTL_MS):
        raise ValueError(f"ttl_ms out of range [{MIN_TTL_MS}, {MAX_TTL_MS}]: {ttl_ms}")


def format_motor_v2(session: str, seq: int, cmd_id: str, left: int, right: int, ttl_ms: int) -> bytes:
    check_motor(left, right, ttl_ms)
    if not re.fullmatch(r"[0-9a-f]{8}", session or ""):
        raise ValueError(f"bad session {session!r}")
    if int(seq) <= 0:
        raise ValueError("seq must be positive")
    if not CMD_ID_RE.match(cmd_id or ""):
        raise ValueError(f"bad cmd_id {cmd_id!r}")
    return f"m {session} {int(seq)} {cmd_id} {int(left)} {int(right)} {int(ttl_ms)}\n".encode("ascii")
