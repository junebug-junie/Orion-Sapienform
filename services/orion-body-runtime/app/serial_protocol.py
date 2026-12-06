"""Serial line contract for firmware/orion-body-uno v1.x."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

TELEMETRY_RE = re.compile(
    r"^mode=(?P<mode>rc|pi|stop)\s+"
    r"steer=(?P<steer>-?\d+)\s+"
    r"throttle=(?P<throttle>-?\d+)\s+"
    r"left=(?P<left>-?\d+)\s+"
    r"right=(?P<right>-?\d+)\s*$"
)

BOOT_RE = re.compile(r"^boot orion-body-uno (?P<version>\S+)\s*$")
OK_M_RE = re.compile(r"^ok m (?P<left>-?\d+) (?P<right>-?\d+) (?P<ttl>\d+)\s*$")
MAX_SPEED = 120
DEFAULT_TTL_MS = 200
MAX_TTL_MS = 1000
MIN_TTL_MS = 20


@dataclass(frozen=True)
class Telemetry:
    mode: str
    steer: int
    throttle: int
    left: int
    right: int


@dataclass(frozen=True)
class BootBanner:
    version: str


@dataclass(frozen=True)
class MotorAck:
    left: int
    right: int
    ttl_ms: int


def parse_line(line: str) -> Optional[object]:
    text = (line or "").strip()
    if not text:
        return None
    m = TELEMETRY_RE.match(text)
    if m:
        return Telemetry(
            mode=m.group("mode"),
            steer=int(m.group("steer")),
            throttle=int(m.group("throttle")),
            left=int(m.group("left")),
            right=int(m.group("right")),
        )
    m = BOOT_RE.match(text)
    if m:
        return BootBanner(version=m.group("version"))
    m = OK_M_RE.match(text)
    if m:
        return MotorAck(
            left=int(m.group("left")),
            right=int(m.group("right")),
            ttl_ms=int(m.group("ttl")),
        )
    if text == "ok stop":
        return "ok_stop"
    if text.startswith("err "):
        return text
    return None


def format_stop() -> bytes:
    return b"stop\n"


def format_motor(left: int, right: int, ttl_ms: int = DEFAULT_TTL_MS) -> bytes:
    left_i = max(-MAX_SPEED, min(MAX_SPEED, int(left)))
    right_i = max(-MAX_SPEED, min(MAX_SPEED, int(right)))
    ttl_i = int(ttl_ms)
    if ttl_i < MIN_TTL_MS:
        ttl_i = MIN_TTL_MS
    if ttl_i > MAX_TTL_MS:
        ttl_i = MAX_TTL_MS
    return f"m {left_i} {right_i} {ttl_i}\n".encode("ascii")
