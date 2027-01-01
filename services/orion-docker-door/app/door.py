"""Orion's Docker door: a filtering proxy in front of the real Docker socket.

Orion's turns may look (every GET/HEAD) and may ``docker exec`` into an organ, but may not change
containers (create, start, stop, restart, remove, build, pull, ...), and may not exec into a
container that leads back to the host (see ``host_reach``). Every request is appended to a JSONL
record on the host. Design: docs/superpowers/specs/2026-11-24-orion-safe-autonomy-in-place-design.md.

Stdlib only. The safety rule, from the 2026-11-24 code review: parse strictly, read the whole
request before deciding, one request per connection, always close, and refuse anything the door
cannot fully read.

- The head must use CRLF only (no bare LF, no stray CR, no folded lines), HTTP/1.0 or 1.1, a plain
  upper-case method and token header names. Docker's own parser accepts a bare LF, so a lenient
  parse here would let one checked request hide a second, unchecked one.
- The body is read in full before forwarding (``Content-Length`` only, at most 1 MB; no
  ``Transfer-Encoding``, no ``Expect``). The door forwards exactly head + body, always with
  ``Connection: close``. Nothing else the client sends reaches the daemon, except after a
  non-detached exec start, where Docker hijacks the connection and later bytes are that exec's stdin.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import posixpath
import re
import socket
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional
from urllib.parse import quote, unquote

logger = logging.getLogger("orion.docker_door")

MAX_HEADER_BYTES = 64 * 1024
MAX_BODY_BYTES = 1024 * 1024
HEAD_TIMEOUT_SEC = 10.0
BODY_TIMEOUT_SEC = 30.0
DAEMON_TIMEOUT_SEC = 10.0
ALLOWED_VERSIONS = frozenset({"HTTP/1.0", "HTTP/1.1"})
# Exact sources that are the host itself. Docker's own data root (DockerRootDir, read from the
# daemon) is handled separately: everything under it except named volumes' data.
HOST_ROOT_SOURCES = frozenset({"/", "/run", "/var/run"})
# Any bind of these, or of anything under them, reaches the host.
HOST_PATH_PREFIXES = ("/proc", "/sys", "/dev", "/etc", "/root")
# A writable bind under these lets an exec plant code or state the host runs or trusts (the
# primary checkout's orion/ package is imported by host scripts after every git pull).
HOST_WRITE_PREFIXES = ("/mnt/scripts", "/home", "/usr", "/boot", "/opt", "/var", "/lib", "/lib64",
                       "/bin", "/sbin", "/srv", "/mnt/storage-warm/orion-record")
# /mnt/orion-fcc stays out until Juniper decides the newly visible writable binds
# (issue #4441 + issue #4440). Swing B still creates projects there; the gate does not
# police that path yet.
# Plain data folders under /run that organs share read-only; any other bind under /run or
# /var/run may be a socket by another name (D-Bus, containerd's folder) and is refused.
RUN_ALLOWED = ("/run/orion-audio", "/run/orion-sensors")
DEFAULT_DOCKER_ROOT = "/var/lib/docker"
NAMESPACE_KEYS = ("NetworkMode", "PidMode", "IpcMode")
RUNTIME_SOCKET_NAMES = frozenset({"docker.sock", "containerd.sock"})
# Capabilities that do not lead back to the host. The door holds LINUX_IMMUTABLE only to set
# the kernel append-only flag on the record (safe-sandbox spec, Orion review round 3). Filter
# these out before building a cap_add: reason so the wall is not listed as host-reaching for
# sealing its own files. Compare without a CAP_ prefix (compose and inspect disagree on it).
NON_HOST_CAPS = frozenset({"LINUX_IMMUTABLE"})
REFUSE_CHANGE = "Orion's Docker door: changing containers is off (Juniper, 2026-11-24)."
REFUSE_HOST = "Orion's Docker door: exec into a container that leads back to the host is off."
REFUSE_COPY = "Orion's Docker door: copying files out of a container that leads back to the host is off."
REFUSE_CALLER = "Orion's Docker door: this caller is not allowed."
REFUSE_LOOK_ONLY = "Orion's Docker door: this caller may only look."
REFUSE_LOOK_ONLY_UNRESOLVED = (
    "Orion's Docker door: look-only callers could not be resolved, so this look is refused."
)
# durable-runs needs docker info and docker ps. Other GETs (inspect, logs) stay closed.
LOOK_ONLY_PATHS = frozenset({"/info", "/containers/json"})
# The body-lens ticker inspects this name to prove the running door is look-only.
LOOK_ONLY_PROBE_PATH = "/containers/orion-body-lens-look-only-probe/json"
REFUSE_RECORD = "Orion's Docker door: could not write the record, so nothing passes."
REFUSE_NO_EXEC = ("Orion's Docker door: exec into this container is off (DOCKER_DOOR_NO_EXEC). "
                  "Read Postgres over TCP as orion_readonly instead (dig does).")
# Linux inode flag ioctls (linux/fs.h). The kernel reads and writes an int through the pointer.
FS_IOC_GETFLAGS = 0x80086601
FS_IOC_SETFLAGS = 0x40086602
FS_APPEND_FL = 0x00000020

_METHOD = re.compile(r"^[A-Z]{1,16}$")
_TOKEN = re.compile(r"^[!#$%&'*+.^_`|~0-9A-Za-z-]+$")
_TARGET = re.compile(r"^/[\x21-\x7e]*$")
_LENGTH = re.compile(r"^[0-9]{1,9}$")
_REF = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,254}$")
_VERSION_PREFIX = re.compile(r"^/v\d+(?:\.\d+)*(/.*)$")
_EXEC_CREATE = re.compile(r"^/containers/([^/]+)/exec$")
_EXEC_RUN = re.compile(r"^/exec/([^/]+)/(start|resize)$")
# Reads a container's files, which includes its binds: host files. Checked like an exec.
_COPY_OUT = re.compile(r"^/containers/([^/]+)/(archive|export)$")
_IMAGE_SAVE = re.compile(r"^/images/(?:[^/]+/)*get$")


class BadRequest(ValueError):
    """The door cannot read this request exactly, so it refuses it."""


def normalize_path(target: str) -> str:
    """Request target -> decoded API path, without the query string and the /vX.YZ prefix.

    Docker decodes the path once before routing, so the door decodes once too. A path that still
    holds ``%`` after that (double encoding), a control byte, an empty segment or a ``.``/``..``
    segment is refused: Docker's CLI never sends one.
    """
    raw = target.split("?", 1)[0]
    try:
        path = unquote(raw, errors="strict")
    except UnicodeDecodeError as exc:
        raise BadRequest("path_encoding") from exc
    if "%" in path or any(ord(ch) < 0x21 or ord(ch) == 0x7F for ch in path):
        raise BadRequest("path_encoding")
    if path != "/" and any(seg in ("", ".", "..") for seg in path.split("/")[1:]):
        raise BadRequest("path_segments")
    m = _VERSION_PREFIX.match(path)
    return m.group(1) if m else path


@dataclass(frozen=True)
class Route:
    """What a request asks for, before any container lookup."""

    kind: str  # "look" | "copy_out" | "exec_create" | "exec_run" | "change"
    ref: str = ""  # container ref (copy_out, exec_create) or exec id (exec_run)
    action: str = ""  # exec_run only: "start" | "resize"


def classify(method: str, path: str) -> Route:
    if "attach" in path.split("/"):  # attach (incl. GET .../attach/ws) writes to a main process
        return Route("change")
    if method in ("GET", "HEAD"):
        m = _COPY_OUT.match(path)
        if m:
            return Route("copy_out", m.group(1))
        if _IMAGE_SAVE.match(path):  # docker save: whole image filesystems
            return Route("change")
        return Route("look")
    if method == "POST":
        m = _EXEC_CREATE.match(path)
        if m:
            return Route("exec_create", m.group(1))
        m = _EXEC_RUN.match(path)
        if m:
            return Route("exec_run", m.group(1), m.group(2))
    return Route("change")


def _runtime_socket(path: str) -> bool:
    name = path.rsplit("/", 1)[-1]
    if name in RUNTIME_SOCKET_NAMES:
        return True
    return name.endswith(".sock") and any(path.startswith(p + "/") for p in ("/run", "/var/run"))


def _under(path: str, prefix: str) -> bool:
    return path == prefix or path.startswith(prefix.rstrip("/") + "/")


def host_reach(inspect: dict[str, Any], docker_root: str = DEFAULT_DOCKER_ROOT) -> Optional[str]:
    """Why this container leads back to the host, or None. Input: GET /containers/{id}/json.

    ``container:<x>`` namespace modes are checked by ``Door.target_reach`` (it inspects x).
    """
    host = inspect.get("HostConfig") or {}
    if host.get("Privileged"):
        return "privileged"
    for key, label in (("PidMode", "pid_host"), ("NetworkMode", "network_host"),
                       ("IpcMode", "ipc_host"), ("UsernsMode", "userns_host"),
                       ("UTSMode", "uts_host"), ("CgroupnsMode", "cgroupns_host")):
        if str(host.get(key) or "") == "host":
            return label
    reaching_caps = [
        str(c) for c in (host.get("CapAdd") or [])
        if str(c).upper().removeprefix("CAP_") not in NON_HOST_CAPS
    ]
    if reaching_caps:
        return "cap_add:" + ",".join(reaching_caps)
    if host.get("Devices"):
        return "devices"
    if host.get("DeviceCgroupRules"):
        return "device_cgroup_rules"
    for opt in host.get("SecurityOpt") or []:
        if "unconfined" in str(opt):
            return f"security_opt:{opt}"
    root = posixpath.normpath(docker_root or DEFAULT_DOCKER_ROOT)
    for mount in inspect.get("Mounts") or []:
        src = posixpath.normpath(str(mount["Source"])) if mount.get("Source") else ""
        dst = posixpath.normpath(str(mount.get("Destination") or "/"))
        if dst.rsplit("/", 1)[-1] in RUNTIME_SOCKET_NAMES:
            return f"socket:{src or dst}"
        if not src:
            continue
        if src in HOST_ROOT_SOURCES:
            return f"mount:{src}"
        if any(_under(src, p) for p in HOST_PATH_PREFIXES):
            return f"mount:{src}"
        if _under(src, root) and not _under(src, root + "/volumes"):
            return f"docker_root:{src}"
        if _runtime_socket(src):
            return f"socket:{src}"
        if any(_under(src, p) for p in ("/run", "/var/run")) and not any(_under(src, p) for p in RUN_ALLOWED):
            return f"run:{src}"
        if (mount.get("RW") and not _under(src, root + "/volumes")
                and any(_under(src, p) for p in HOST_WRITE_PREFIXES)):
            return f"writable:{src}"
    return None


@dataclass
class Request:
    method: str
    target: str
    version: str
    headers: list[tuple[str, str]]

    def values(self, name: str) -> list[str]:
        name = name.lower()
        return [value for key, value in self.headers if key.lower() == name]

    def header(self, name: str) -> str:
        found = self.values(name)
        return found[0] if found else ""


def parse_head(head: bytes) -> Request:
    """Strict parse of a head that ends with CRLF CRLF. Raises BadRequest on anything loose."""
    if not head.endswith(b"\r\n\r\n"):
        raise BadRequest("head_end")
    lines = head[:-4].split(b"\r\n")
    for line in lines:
        if any(b < 0x20 and b != 0x09 or b == 0x7F for b in line):  # bare LF, stray CR, NUL, ...
            raise BadRequest("control_byte")
    parts = lines[0].decode("latin-1").split(" ")
    if len(parts) != 3:
        raise BadRequest("request_line")
    method, target, version = parts
    if not _METHOD.match(method) or not _TARGET.match(target) or version not in ALLOWED_VERSIONS:
        raise BadRequest("request_line")
    headers: list[tuple[str, str]] = []
    for raw in lines[1:]:
        line = raw.decode("latin-1")
        if not line or line[0] in " \t":
            raise BadRequest("folded_header")
        key, sep, value = line.partition(":")
        if not sep or not _TOKEN.match(key):
            raise BadRequest("header_name")
        headers.append((key, value.strip(" \t")))
    return Request(method, target, version, headers)


def body_length(req: Request) -> Optional[int]:
    """The body length the door will read, or None when there is no Content-Length."""
    if req.values("transfer-encoding"):
        raise BadRequest("transfer_encoding")
    if req.values("expect"):
        raise BadRequest("expect")
    found = req.values("content-length")
    if not found:
        return None
    if len(found) > 1 or not _LENGTH.match(found[0]):
        raise BadRequest("content_length")
    length = int(found[0])
    if length > MAX_BODY_BYTES:
        raise BadRequest("body_too_large")
    return length


def rebuild_head(req: Request) -> bytes:
    """Same request line and headers, always with Connection: close.

    ``Upgrade`` is kept: Docker decides on a hijack from the exec start body and the ``Upgrade``
    header alone, and a hijacked stream no longer reads HTTP, so ``close`` never breaks it.
    """
    out = [f"{req.method} {req.target} {req.version}"]
    for key, value in req.headers:
        if key.lower() in ("connection", "keep-alive", "proxy-connection"):
            continue
        out.append(f"{key}: {value}")
    out.append("Connection: close")
    return ("\r\n".join(out) + "\r\n\r\n").encode("latin-1")


def refusal(message: str, status: str = "403 Forbidden") -> bytes:
    body = json.dumps({"message": message}).encode()
    return (f"HTTP/1.1 {status}\r\nContent-Type: application/json\r\n".encode()
            + f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode() + body)


def set_append_only(fd: int) -> bool:
    """Set the kernel append-only flag (``chattr +a``) on an open file. True when it is set.

    Needs CAP_LINUX_IMMUTABLE (the door's compose adds only that capability). With the flag set
    the file can be appended to, but not truncated, rewritten, renamed or deleted, even by root,
    until a process with that capability clears it. The governor mounts the folder read-only and
    has no such capability.
    """
    import fcntl
    import struct

    try:
        flags = struct.unpack("i", fcntl.ioctl(fd, FS_IOC_GETFLAGS, struct.pack("i", 0)))[0]
        if flags & FS_APPEND_FL:
            return True
        fcntl.ioctl(fd, FS_IOC_SETFLAGS, struct.pack("i", flags | FS_APPEND_FL))
        # Read it back: a filesystem without the flag can accept the call and keep nothing.
        after = struct.unpack("i", fcntl.ioctl(fd, FS_IOC_GETFLAGS, struct.pack("i", 0)))[0]
        if not after & FS_APPEND_FL:
            logger.error("DOCKER_DOOR append_only_not_kept (record stays writable by root)")
            return False
        return True
    except OSError as exc:
        logger.error("DOCKER_DOOR append_only_failed error=%r (record stays writable by root)", exc)
        return False


def read_append_only(path: Path) -> Optional[bool]:
    """True/False when the kernel flag can be read; None when the file is missing or unreadable."""
    import fcntl
    import struct

    if not path.is_file():
        return None
    try:
        with path.open("rb") as fh:
            flags = struct.unpack("i", fcntl.ioctl(fh.fileno(), FS_IOC_GETFLAGS, struct.pack("i", 0)))[0]
        return bool(flags & FS_APPEND_FL)
    except OSError:
        return False


_SECRET_RE = re.compile(
    r"(?i)(password|passwd|pwd|secret|token|api[_-]?key|dsn)\s*[=:]\s*([^\s\"']+)"
)
_URL_USERINFO_RE = re.compile(r"(?i)(postgres(?:ql)?|mysql|mongodb|redis|amqp)://([^:/@]+):([^@/]+)@")


def redact_exec_cmd(cmd: Any) -> Any:
    """Light redaction so DSNs/passwords in argv do not land verbatim in the audit copy."""
    if isinstance(cmd, list):
        return [redact_exec_cmd(part) for part in cmd]
    if not isinstance(cmd, str):
        return cmd
    text = _URL_USERINFO_RE.sub(r"\1://\2:***@", cmd)
    return _SECRET_RE.sub(r"\1=***", text)


def read_steps_status(folder: Path) -> dict[str, Any]:
    path = folder / ".steps_status.json"
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def health_body(*, failed_writes: int, append_only: Optional[bool], bus: str,
                failed_since: Optional[str] = None,
                steps: Optional[dict[str, Any]] = None,
                record_writes: int = 0,
                bus_publishes: int = 0) -> bytes:
    # append_only False (seal failed / flag missing on an existing file) is unhealthy.
    # None means "no file yet" and does not fail the probe by itself.
    ok = failed_writes == 0 and bus != "down" and append_only is not False
    payload: dict[str, Any] = {
        "ok": ok,
        "failed_writes": failed_writes,
        "append_only": append_only,
        "bus": bus,
        "record_writes": record_writes,
        "bus_publishes": bus_publishes,
    }
    if failed_since:
        payload["failed_since"] = failed_since
    if steps:
        payload["steps"] = steps
    body = json.dumps(payload, sort_keys=True).encode()
    # 503 when unhealthy so compose/guardian probes fail without parsing (body still carries detail).
    status = b"HTTP/1.1 200 OK\r\n" if ok else b"HTTP/1.1 503 Service Unavailable\r\n"
    return (status + b"Content-Type: application/json\r\n"
            + f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode() + body)


class Record:
    """Append-only JSONL, one file per UTC day. A line is written and flushed per request.

    Each day's file gets the kernel append-only flag the first time this process writes it
    (``set_append_only``); ``seal_existing`` does the same for older days at start.
    """

    def __init__(self, folder: Path, prefix: str = "docker",
                 seal: Callable[[int], bool] = set_append_only) -> None:
        self.folder, self.prefix, self.seal = folder, prefix, seal
        self.folder.mkdir(parents=True, exist_ok=True)
        self._sealed: set[str] = set()
        self._seal_failed: set[str] = set()  # tried once and failed: not retried per request

    def path_for(self, when: datetime) -> Path:
        return self.folder / f"{self.prefix}-{when:%Y-%m-%d}.jsonl"

    def seal_existing(self) -> int:
        """Set the append-only flag on every day file already in the folder. Returns how many."""
        done = 0
        for path in sorted(self.folder.glob(f"{self.prefix}-*.jsonl")):
            with path.open("a", encoding="utf-8") as fh:
                if self.seal(fh.fileno()):
                    self._sealed.add(path.name)
                    done += 1
        return done

    def write(self, entry: dict[str, Any]) -> None:
        now = datetime.now(timezone.utc)
        line = json.dumps({"ts": now.isoformat(), **entry}, sort_keys=True) + "\n"
        path = self.path_for(now)
        with path.open("a", encoding="utf-8") as fh:
            if path.name not in self._sealed and path.name not in self._seal_failed:
                (self._sealed if self.seal(fh.fileno()) else self._seal_failed).add(path.name)
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())


async def docker_http_json(socket_path: str, path: str, timeout: float = 5.0) -> Any:
    """GET JSON from the real daemon (HTTP/1.0). Returns dict/list, or None on non-200/bad JSON.

    Used by the door and by the D3 census (``/containers/json`` is a list).
    """
    reader, writer = await asyncio.wait_for(asyncio.open_unix_connection(socket_path), timeout)
    try:
        writer.write(f"GET {path} HTTP/1.0\r\nHost: docker\r\n\r\n".encode())
        await writer.drain()
        raw = await asyncio.wait_for(reader.read(), timeout)
    finally:
        writer.close()
    head, _, body = raw.partition(b"\r\n\r\n")
    status = head.split(b" ", 2)[1:2]
    if status != [b"200"]:
        return None
    try:
        return json.loads(body)
    except ValueError:
        return None


async def docker_get_json(socket_path: str, path: str, timeout: float = 5.0) -> Optional[dict[str, Any]]:
    """GET a JSON object from the real daemon. Lists return None (use ``docker_http_json``)."""
    data = await docker_http_json(socket_path, path, timeout=timeout)
    return data if isinstance(data, dict) else None


def _exec_spec(body: bytes) -> Optional[dict[str, Any]]:
    """The exec body with keys lower-cased, as Go's JSON decoder matches them.

    Go matches field names without case and the last match wins, so ``"privileged": true`` is
    privileged to Docker. Two keys that differ only in case are refused as unreadable.
    """
    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, value in items:
            low = key.lower()
            if low in out:
                raise ValueError(f"duplicate key {key!r}")
            out[low] = value
        return out

    try:
        spec = json.loads(body, object_pairs_hook=pairs)
    except (ValueError, RecursionError):
        return None
    return spec if isinstance(spec, dict) else None


def _streams_stdin(route: Route, body: bytes) -> bool:
    """Only a non-detached exec start hijacks the connection; its later bytes are the exec's stdin."""
    if route.kind != "exec_run" or route.action != "start":
        return False
    spec = _exec_spec(body) if body else {}
    return not (spec or {}).get("detach")


@dataclass
class Door:
    socket_path: str
    record: Record
    allowed_callers: tuple[str, ...]  # DNS names; empty = any caller (tests only)
    # Callers that may GET/HEAD (look) and nothing else. durable-runs reads docker ps this way.
    look_only_callers: tuple[str, ...] = ()
    # Container names no exec (and no copy-out) may enter, whatever host_reach says.
    # DOCKER_DOOR_NO_EXEC; orion-athena-sql-db trusts local logins, so an exec there is the
    # Postgres superuser with no password (spec 2026-12-03, A1).
    no_exec: tuple[str, ...] = ()
    _caller_ips: set[str] = field(default_factory=set)
    _caller_names: dict[str, str] = field(default_factory=dict)
    _caller_ips_at: float = 0.0
    _look_only_ips: set[str] = field(default_factory=set)
    _look_only_names: dict[str, str] = field(default_factory=dict)
    _look_only_ips_at: float = 0.0
    _look_only_resolve_ok: bool = True
    get_json: Callable[[str, str], Awaitable[Optional[dict[str, Any]]]] = docker_get_json
    head_timeout: float = HEAD_TIMEOUT_SEC
    body_timeout: float = BODY_TIMEOUT_SEC
    _docker_root: Optional[str] = None
    # A2: failed record writes stay loud (issue #4328). Publish hooks are injectable for tests.
    failed_writes: int = 0
    failed_since: Optional[datetime] = None
    record_writes: int = 0
    bus_publishes: int = 0
    # Minus infinity, not 0: monotonic time counts from boot, so 0 hid faults in a host's first minute.
    _fault_published_at: float = float("-inf")
    # asyncio keeps only weak references to tasks. Once a caller closes its stdin, this is the only
    # thing that keeps its running `docker exec -i` from being garbage collected.
    _live: set[asyncio.Task] = field(default_factory=set)
    docker_call_channel: str = "orion:record:docker_call"
    door_fault_channel: str = "orion:record:door_fault"
    publish: Optional[Callable[[str, str, dict[str, Any], Optional[str]], bool]] = None
    bus_status: Callable[[], str] = field(default=lambda: "unknown")

    async def _resolve_names(self, names: tuple[str, ...]) -> tuple[dict[str, str], bool]:
        """Map each resolved IPv4 address to the caller name. The flag is False if any name failed."""
        loop = asyncio.get_running_loop()
        found: dict[str, str] = {}
        ok = True
        for name in names:
            try:
                infos = await asyncio.wait_for(loop.getaddrinfo(name, None, family=socket.AF_INET), 5)
            except (OSError, asyncio.TimeoutError):
                ok = False
                continue
            for info in infos:
                found[info[4][0]] = name
        return found, ok

    async def caller_allowed(self, ip: str) -> bool:
        if not self.allowed_callers:
            return True
        if time.monotonic() - self._caller_ips_at > 30 or ip not in self._caller_ips:
            names, _ok = await self._resolve_names(self.allowed_callers)
            self._caller_names, self._caller_ips = names, set(names)
            self._caller_ips_at = time.monotonic()
        return ip in self._caller_ips

    async def look_only_state(self, ip: str) -> str:
        """``look_only``, ``full``, or ``unresolved``. Unresolved fails closed."""
        if not self.look_only_callers:
            return "full"
        stale = time.monotonic() - self._look_only_ips_at > 30
        if stale or (ip not in self._look_only_ips and self._look_only_resolve_ok):
            names, ok = await self._resolve_names(self.look_only_callers)
            self._look_only_names, self._look_only_ips = names, set(names)
            self._look_only_resolve_ok = ok
            self._look_only_ips_at = time.monotonic()
        if ip in self._look_only_ips:
            return "look_only"
        if not self._look_only_resolve_ok:
            # A look-only DNS miss must not strip inspect from a known full caller
            # such as the harness governor. A caller whose allowed name is also a
            # look-only name stays unresolved, so a failed durable-runs lookup
            # cannot fall through to full look rights.
            if await self._known_full_caller(ip):
                return "full"
            return "unresolved"
        return "full"

    async def _known_full_caller(self, ip: str) -> bool:
        """True when the allow list resolved this IP to a name that is not look-only."""
        if not self.allowed_callers:
            return False
        await self.caller_allowed(ip)
        name = self._caller_names.get(ip) or ""
        return bool(name) and name not in self.look_only_callers

    async def caller_is_look_only(self, ip: str) -> bool:
        return await self.look_only_state(ip) == "look_only"

    async def caller_name(self, ip: str) -> str:
        """Resolved container name for the record, or empty when the name is unknown."""
        if self.allowed_callers:
            await self.caller_allowed(ip)
        if self.look_only_callers:
            await self.look_only_state(ip)
        return self._caller_names.get(ip) or self._look_only_names.get(ip) or ""

    async def docker_root(self) -> Optional[str]:
        """The daemon's DockerRootDir (here /mnt/docker, not /var/lib/docker), read once."""
        if self._docker_root is None:
            info = await self.get_json(self.socket_path, "/info")
            root = str((info or {}).get("DockerRootDir") or "")
            if not root:
                return None
            self._docker_root = root
        return self._docker_root

    async def target_reach(self, container_ref: str, depth: int = 3) -> tuple[str, Optional[str]]:
        """(container name, reason it leads to the host or None). Unknown container -> refuse."""
        if not _REF.match(container_ref):
            return container_ref, "bad_ref"
        data = await self.get_json(self.socket_path, f"/containers/{quote(container_ref)}/json")
        if data is None:
            return container_ref, "inspect_failed"
        name = str(data.get("Name") or container_ref).lstrip("/")
        root = await self.docker_root()
        if root is None:
            return name, "info_failed"
        mounts = []
        for mount in data.get("Mounts") or []:
            # A local volume made with o=bind,device=<host path> is a bind by another name.
            if mount.get("Type") == "volume" and mount.get("Name"):
                vol = await self.get_json(self.socket_path, f"/volumes/{quote(str(mount['Name']))}")
                if vol is None:
                    return name, "volume_inspect_failed"
                opts = vol.get("Options") or {}
                if "bind" in str(opts.get("o") or "").split(",") and opts.get("device"):
                    mount = {**mount, "Source": str(opts["device"])}
            mounts.append(mount)
        why = host_reach({**data, "Mounts": mounts}, root)
        if why is not None:
            return name, why
        host = data.get("HostConfig") or {}
        for key in NAMESPACE_KEYS:
            mode = str(host.get(key) or "")
            if mode.startswith("container:"):
                if depth <= 0:
                    return name, f"shares_{key}:too_deep"
                other, other_why = await self.target_reach(mode.split(":", 1)[1], depth - 1)
                if other_why is None and self._no_exec(other):
                    other_why = "no_exec"
                if other_why is not None:
                    return name, f"shares_{key}:{other_why}"
        return name, None

    async def decide(self, route: Route, body: bytes, has_length: bool) -> tuple[bool, str, dict[str, Any]]:
        """(allow, reason, extra record fields)."""
        if route.kind == "look":
            return True, "look", {}
        if route.kind == "copy_out":
            name, why = await self.target_reach(route.ref)
            if why is None and self._no_exec(name):
                why = "no_exec"
            return (why is None), (why or "copy_out"), {"container": name}
        if route.kind == "exec_create":
            spec = _exec_spec(body) if has_length else None
            if spec is None:
                return False, "exec_body_unreadable", {}
            extra: dict[str, Any] = {"exec_cmd": spec.get("cmd"), "exec_user": spec.get("user") or ""}
            if spec.get("privileged"):
                return False, "exec_privileged", extra
            name, why = await self.target_reach(route.ref)
            extra["container"] = name
            if why is None and self._no_exec(name):
                why = "no_exec"
            return (why is None), (why or "exec"), extra
        if route.kind == "exec_run":
            if not _REF.match(route.ref):
                return False, "bad_ref", {}
            info = await self.get_json(self.socket_path, f"/exec/{quote(route.ref)}/json")
            if info is None:
                return False, "exec_inspect_failed", {}
            if (info.get("ProcessConfig") or {}).get("privileged"):
                return False, "exec_privileged", {}
            container = str(info.get("ContainerID") or "")
            if not container:
                return False, "exec_inspect_failed", {}
            name, why = await self.target_reach(container)
            if why is None and self._no_exec(name):
                why = "no_exec"
            return (why is None), (why or "exec"), {"container": name}
        return False, "change", {}

    def _no_exec(self, name: str) -> bool:
        return name.lstrip("/") in self.no_exec

    def _note_write_failure(self) -> None:
        self.failed_writes += 1
        if self.failed_since is None:
            self.failed_since = datetime.now(timezone.utc)
        self._maybe_publish_fault()

    def _maybe_publish_fault(self) -> None:
        if self.failed_writes <= 0 or self.publish is None:
            return
        now = time.monotonic()
        if now - self._fault_published_at < 60:
            return
        since = self.failed_since or datetime.now(timezone.utc)
        ok = self.publish(
            self.door_fault_channel,
            "docker.door.fault.v1",
            {"schema_version": "docker.door.fault.v1",
             "failed_writes": self.failed_writes,
             "since": since.isoformat()},
            None,
        )
        if ok:
            self._fault_published_at = now

    def _publish_call(self, entry: dict[str, Any]) -> None:
        if self.publish is None:
            return
        decision = entry.get("decision")
        if decision not in ("allow", "refuse"):
            logger.error("DOCKER_DOOR skip_bus_mirror reason=bad_decision decision=%r", decision)
            return
        payload = {
            "schema_version": "docker.door.call.v1",
            "call_id": entry.get("call_id") or "",
            "ts": entry.get("ts") or datetime.now(timezone.utc).isoformat(),
            "method": entry.get("method") or "",
            "path": entry.get("path") or "",
            "target": entry.get("container") or "",
            "exec_cmd": entry.get("exec_cmd"),
            "exec_user": entry.get("exec_user") or "",
            "decision": decision,
            "reason": entry.get("reason") or "",
            "caller": entry.get("caller_name") or entry.get("caller_ip") or "",
            "claimed_turn": entry.get("claimed_turn") or "",
        }
        if not payload["call_id"]:
            import uuid
            payload["call_id"] = str(uuid.uuid4())
        # Redact only the bus/Postgres mirror — host JSONL stays verbatim for audit + tripwires.
        if payload.get("exec_cmd") is not None:
            payload["exec_cmd"] = redact_exec_cmd(payload.get("exec_cmd"))
        ok = self.publish(
            self.docker_call_channel,
            "docker.door.call.v1",
            payload,
            payload["claimed_turn"] or None,
        )
        if ok:
            self.bus_publishes += 1

    async def _write_record(self, entry: dict[str, Any]) -> bool:
        import uuid
        # call_id lives on the host JSONL too so Postgres can join (not invent a mirror-only key).
        if not entry.get("call_id"):
            entry = {**entry, "call_id": str(uuid.uuid4())}
        if "ts" not in entry:
            entry = {**entry, "ts": datetime.now(timezone.utc).isoformat()}
        try:
            await asyncio.to_thread(self.record.write, entry)  # fsync stays off the event loop
            self.record_writes += 1
            # Bus mirror is best-effort and must not add Redis latency to the Docker path.
            asyncio.create_task(asyncio.to_thread(self._publish_call, entry))
            return True
        except (OSError, ValueError, TypeError) as exc:
            logger.error("DOCKER_DOOR record_write_failed error=%r entry=%r", exc, entry)
            self._note_write_failure()
            return False

    def health_response(self) -> bytes:
        today = self.record.path_for(datetime.now(timezone.utc))
        append = None
        if today.name in self.record._sealed:
            append = True
        elif today.name in self.record._seal_failed:
            append = False
        else:
            append = read_append_only(today)
        steps = read_steps_status(self.record.folder)
        return health_body(
            failed_writes=self.failed_writes,
            append_only=append,
            bus=self.bus_status(),
            failed_since=self.failed_since.isoformat() if self.failed_since else None,
            steps=steps,
            record_writes=self.record_writes,
            bus_publishes=self.bus_publishes,
        )

    async def _send(self, client_w: asyncio.StreamWriter, data: bytes) -> None:
        client_w.write(data)
        with contextlib.suppress(OSError, asyncio.TimeoutError):
            await asyncio.wait_for(client_w.drain(), self.head_timeout)

    async def _refuse(self, client_w: asyncio.StreamWriter, entry: dict[str, Any], message: str,
                      status: str = "403 Forbidden") -> None:
        # Issue #4328: the refusal is always sent, even when the record write fails.
        await self._write_record({**entry, "decision": "refuse"})
        await self._send(client_w, refusal(message, status))

    async def handle(self, client_r: asyncio.StreamReader, client_w: asyncio.StreamWriter) -> None:
        writers = [client_w]
        task = asyncio.current_task()
        if task is not None:
            self._live.add(task)
        try:
            await self._handle(client_r, client_w, writers)
        except Exception:  # noqa: BLE001 -- one bad connection must never stop the door
            logger.exception("DOCKER_DOOR handler_error")
        finally:
            self._live.discard(task)
            for writer in writers:
                with contextlib.suppress(Exception):
                    writer.close()

    async def _handle(self, client_r: asyncio.StreamReader, client_w: asyncio.StreamWriter,
                      writers: list[asyncio.StreamWriter]) -> None:
        peer = client_w.get_extra_info("peername") or ("?", 0)
        entry: dict[str, Any] = {"caller_ip": str(peer[0])}
        name = await self.caller_name(str(peer[0]))
        if name:
            entry["caller_name"] = name
        # Parse the head before the caller fence so /_door/health is reachable from loopback
        # (tripwires) without writing refuse rows into the audit record.
        try:
            head = await asyncio.wait_for(client_r.readuntil(b"\r\n\r\n"), self.head_timeout)
            if len(head) > MAX_HEADER_BYTES:
                raise BadRequest("head_too_large")
            req = parse_head(head)
            entry.update(method=req.method, path=req.target)
            claimed = (req.header("X-Orion-Turn") or "").strip()
            if claimed:
                entry["claimed_turn"] = claimed
            raw_path = req.target.split("?", 1)[0]
            if req.method in ("GET", "HEAD") and raw_path == "/_door/health":
                await self._send(client_w, self.health_response())
                return
            if not await self.caller_allowed(str(peer[0])):
                await self._refuse(client_w, {**entry, "reason": "caller"}, REFUSE_CALLER)
                return
            path = normalize_path(req.target)
            entry["path"] = path
            length = body_length(req)
            body = b""
            if length:
                body = await asyncio.wait_for(client_r.readexactly(length), self.body_timeout)
        except (asyncio.IncompleteReadError, asyncio.TimeoutError, ConnectionError):
            return  # client gone or too slow; nothing was forwarded (a door probe lands here too)
        except asyncio.LimitOverrunError:
            await self._refuse(client_w, {**entry, "reason": "bad_request:head_too_large"},
                               "Orion's Docker door: request head too large.", "400 Bad Request")
            return
        except BadRequest as exc:
            await self._refuse(client_w, {**entry, "reason": f"bad_request:{exc}"},
                               f"Orion's Docker door: cannot read this request exactly ({exc}).",
                               "400 Bad Request")
            return
        route = classify(req.method, path)
        look_state = await self.look_only_state(str(peer[0]))
        if look_state == "unresolved" and (route.kind != "look" or path not in LOOK_ONLY_PATHS):
            await self._refuse(
                client_w, {**entry, "reason": "look_only_unresolved"}, REFUSE_LOOK_ONLY_UNRESOLVED)
            return
        if look_state == "look_only" and (route.kind != "look" or path not in LOOK_ONLY_PATHS):
            reason = "look_only_probe" if path == LOOK_ONLY_PROBE_PATH else "look_only"
            await self._refuse(client_w, {**entry, "reason": reason}, REFUSE_LOOK_ONLY)
            return
        try:
            allow, reason, extra = await asyncio.wait_for(
                self.decide(route, body, length is not None), DAEMON_TIMEOUT_SEC)
        except (OSError, asyncio.TimeoutError) as exc:
            allow, reason, extra = False, f"daemon_error:{type(exc).__name__}", {}
        entry.update(extra)
        entry["reason"] = reason
        if not allow:
            message = {"copy_out": REFUSE_COPY, "exec_create": REFUSE_HOST, "exec_run": REFUSE_HOST}.get(
                route.kind, REFUSE_CHANGE)
            if reason.startswith("daemon_error") or reason.endswith(("_failed", "_unreadable")) or reason == "bad_ref":
                message = f"Orion's Docker door: could not check the target ({reason})."
            elif reason == "exec_privileged":
                message = "Orion's Docker door: a privileged exec is off."
            elif reason == "no_exec":
                message = REFUSE_NO_EXEC
            await self._refuse(client_w, entry, message)
            return
        if not await self._write_record({**entry, "decision": "allow"}):
            await self._send(client_w, refusal(REFUSE_RECORD, "503 Service Unavailable"))
            return
        try:
            up_r, up_w = await asyncio.wait_for(asyncio.open_unix_connection(self.socket_path),
                                                DAEMON_TIMEOUT_SEC)
        except (OSError, asyncio.TimeoutError):
            await self._send(client_w, refusal("Orion's Docker door: the daemon did not answer.",
                                               "502 Bad Gateway"))
            return
        writers.append(up_w)
        up_w.write(rebuild_head(req) + body)
        await up_w.drain()
        down = asyncio.ensure_future(_pipe(up_r, client_w))
        if _streams_stdin(route, body):
            # The exec's output ending ends the session, even if stdin stays open.
            side = asyncio.ensure_future(_pipe(client_r, up_w))
            waits = {down}
        else:
            # Nothing more goes upstream; watch for the client leaving, as dockerd itself does,
            # so an abandoned `logs -f` or `events` does not hold the daemon connection open.
            side = asyncio.ensure_future(_drain_until_eof(client_r))
            waits = {down, side}
        try:
            await asyncio.wait(waits, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in (down, side):
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task


async def _drain_until_eof(src: asyncio.StreamReader) -> None:
    """Read and drop whatever the client still sends; return when it closes."""
    with contextlib.suppress(ConnectionError, OSError):
        while await src.read(65536):
            pass


async def _pipe(src: asyncio.StreamReader, dst: asyncio.StreamWriter) -> None:
    try:
        while True:
            chunk = await src.read(65536)
            if not chunk:
                break
            dst.write(chunk)
            await dst.drain()
    except (ConnectionError, OSError):
        pass
    finally:
        with contextlib.suppress(OSError, RuntimeError):
            if dst.can_write_eof():
                dst.write_eof()


async def serve(door: Door, host: str, port: int) -> None:
    server = await asyncio.start_server(door.handle, host, port, limit=MAX_HEADER_BYTES)
    async with server:
        await server.serve_forever()


def parse_names(raw: str) -> tuple[str, ...]:
    return tuple(c.strip().lstrip("/") for c in raw.split(",") if c.strip())


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    callers = tuple(c.strip() for c in os.environ.get("DOCKER_DOOR_ALLOWED_CALLERS", "").split(",") if c.strip())
    if not callers:
        raise SystemExit("DOCKER_DOOR_ALLOWED_CALLERS is empty: refusing to serve every container on the network")
    record = Record(Path(os.environ.get("DOCKER_DOOR_RECORD_DIR", "/record")))
    logger.info("DOCKER_DOOR sealed_existing files=%d", record.seal_existing())
    from app import bus_pub

    bus_pub.configure(os.environ.get("ORION_BUS_URL", ""))
    bus_pub.ping()
    door = Door(
        socket_path=os.environ.get("DOCKER_DOOR_SOCKET", "/var/run/docker.sock"),
        record=record,
        allowed_callers=callers,
        look_only_callers=tuple(c.strip() for c in os.environ.get("DOCKER_DOOR_LOOK_ONLY_CALLERS", "").split(",") if c.strip()),
        no_exec=parse_names(os.environ.get("DOCKER_DOOR_NO_EXEC", "")),
        publish=bus_pub.publish,
        bus_status=bus_pub.bus_status,
        docker_call_channel=os.environ.get("DOCKER_DOOR_CALL_CHANNEL", "orion:record:docker_call"),
        door_fault_channel=os.environ.get("DOCKER_DOOR_FAULT_CHANNEL", "orion:record:door_fault"),
    )

    async def _run() -> None:
        async def _bus_ping() -> None:
            while True:
                await asyncio.to_thread(bus_pub.ping)
                await asyncio.sleep(30)

        asyncio.create_task(_bus_ping())
        await serve(door, "0.0.0.0", int(os.environ.get("DOCKER_DOOR_PORT", "2375")))

    asyncio.run(_run())


if __name__ == "__main__":
    main()
