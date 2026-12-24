#!/usr/bin/env python3
"""Open, watch and close a gated GPU debug lane (orion/gpu_pool/debug_lane.py).

An open lane takes one GPU role out of Orion's work, so a test engine can run there. Opening needs the key in the
pool's .env, lasts a limited time, and shows on Hub's GPU panel until the normal model is back. This script does not
start or stop any engine. Guide: services/orion-gpu-pool/README.md, "Debug lanes".

    .venv/bin/python scripts/gpu_debug_lane.py init-key
    .venv/bin/python scripts/gpu_debug_lane.py open agent-deep --minutes 240 --backend lapilli --purpose "Tinfield tasks"
    .venv/bin/python scripts/gpu_debug_lane.py run agent-deep -- python my_eval.py
    .venv/bin/python scripts/gpu_debug_lane.py status
    .venv/bin/python scripts/gpu_debug_lane.py close agent-deep

Exit: 0 done, 1 refused, 2 the pool did not answer. ``run`` ends as its command does.
"""
from __future__ import annotations

import argparse
import asyncio
import os
import re
import secrets
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef  # noqa: E402
from orion.gpu_pool.debug_lane import KEY_ENV, ROLE_ENV, key_ready, open_proof  # noqa: E402
from orion.gpu_pool.placement import fetch_pool_state  # noqa: E402
from orion.schemas.gpu_pool import (  # noqa: E402
    GPU_POOL_CONTROL_KIND, GPU_POOL_CONTROL_REPLY_PREFIX, GPU_POOL_CONTROL_REQUEST_CHANNEL, GpuPoolControlReplyV1,
    GpuPoolControlV1, GpuPoolDebugOpenV1,
)

SOURCE = "operator:gpu-debug-lane"
OK, REFUSED, NO_ANSWER = 0, 1, 2


def pool_env_file() -> Path:
    """The live pool's .env: in the primary checkout, whichever worktree this runs from."""
    git_dir = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=REPO,
                             capture_output=True, text=True, check=True).stdout.strip()
    return Path(git_dir).parent / "services" / "orion-gpu-pool" / ".env"


def env_value(path: Path, name: str) -> str | None:
    """The value docker compose would use: the last line that sets it."""
    found = re.findall(rf"^{re.escape(name)}=(.*)$", path.read_text(), re.M) if path.is_file() else []
    return found[-1].strip().strip("\"'") or None if found else None


def init_key(path: Path) -> int:
    if not path.is_file():
        print(f"REFUSED: {path} does not exist")
        return REFUSED
    if env_value(path, KEY_ENV):
        print(f"REFUSED: {path} already has a key. Empty the {KEY_ENV} line first to make a new one.")
        return REFUSED
    line, text = f"{KEY_ENV}={secrets.token_hex(32)}", path.read_text()
    text, n = re.subn(rf"^{KEY_ENV}=.*$", line, text, flags=re.M)
    if not n:
        text = f"{text.rstrip(chr(10))}\n{line}\n"
    # Written beside it and moved into place, readable by the owner only: the file now holds a secret.
    tmp = path.with_name(f".env.{uuid.uuid4().hex}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w") as out:
            out.write(text)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    print(f"A new key is in {path}. The pool uses it from the next time its container is created, which is a deploy.")
    return OK


def build_open(key: str, *, role: str, actor: str, purpose: str, minutes: int, backend: str | None,
               now: datetime | None = None) -> GpuPoolControlV1:
    signed = {"role": role, "purpose": purpose, "minutes": minutes, "backend": backend,
              "signed_at": now or datetime.now(timezone.utc), "nonce": uuid.uuid4().hex}
    return GpuPoolControlV1(verb="debug_open", actor=actor,
                            debug=GpuPoolDebugOpenV1(**signed, proof=open_proof(key, actor=actor, **signed)))


async def control(bus: Any, ctl: GpuPoolControlV1, timeout_sec: float) -> GpuPoolControlReplyV1 | None:
    reply = f"{GPU_POOL_CONTROL_REPLY_PREFIX}{uuid.uuid4().hex}"
    env = BaseEnvelope(kind=GPU_POOL_CONTROL_KIND, source=ServiceRef(name=SOURCE), correlation_id=uuid.uuid4(),
                       reply_to=reply, payload=ctl.model_dump(mode="json"))
    try:
        raw = await bus.rpc_request(GPU_POOL_CONTROL_REQUEST_CHANNEL, env, reply_channel=reply, timeout_sec=timeout_sec)
    except (asyncio.TimeoutError, TimeoutError):
        return None
    decoded = bus.codec.decode(raw["data"])
    return GpuPoolControlReplyV1.model_validate(decoded.envelope.payload) if decoded.ok else None


def describe(s: dict[str, Any]) -> str:
    if s["state"] == "open":
        return (f"{s['role']}: OPEN until {s['expires_at']} by {s['actor']}: {s['purpose']}"
                + (f" (test engine: {s['backend']})" if s.get("backend") else ""))
    return (f"{s['role']}: closed ({s['close_reason']}, by {s['closed_by']}), and still out of Orion's work until it serves "
            f"{'a confirmed model' if s.get('accepted') else s.get('normal_profile')} again")


async def sessions(bus: Any, timeout_sec: float) -> dict[str, dict[str, Any]] | None:
    """role -> session, or None when the pool did not answer or is too old to know debug lanes."""
    state = await fetch_pool_state(bus, source=SOURCE, timeout_sec=timeout_sec)
    return None if state is None else (state.get("shed") or {}).get("debug_sessions")


async def act(bus: Any, args: argparse.Namespace, key: str | None) -> int:
    """open, close and status, and run's check that its lane is open."""
    if args.action in ("open", "close"):
        if args.action == "open":
            ctl = build_open(key or "", role=args.role, actor=args.actor, purpose=args.purpose, minutes=args.minutes,
                             backend=args.backend)
        else:
            ctl = GpuPoolControlV1(verb="debug_close", role=args.role, actor=args.actor,
                                   accept_loaded=True if args.accept_loaded else None)
        reply = await control(bus, ctl, args.timeout_sec)
        if reply is None:
            print("NO ANSWER from the pool. Check with: status")
            return NO_ANSWER
        if not reply.ok:
            print(f"REFUSED: {reply.reason}")
            return REFUSED
        print(f"{reply.reason}. {describe(reply.detail)}")
        if args.action == "open":
            print("Work already running there gets up to 10 minutes to finish. Change the engine only after that.")
        return OK
    found = await sessions(bus, args.timeout_sec)
    if found is None:
        print("NO ANSWER: the pool did not reply, or it runs a version without debug lanes.")
        return NO_ANSWER
    if args.action == "run":
        if (found.get(args.role) or {}).get("state") == "open":
            return OK
        print(f"REFUSED: no debug session is open on {args.role}. Open one first.", file=sys.stderr)
        return REFUSED
    print("\n".join(describe(s) for s in found.values()) or "No debug lane is open.")
    return OK


async def with_bus(url: str, args: argparse.Namespace, key: str | None) -> int:
    from orion.core.bus.async_service import OrionBusAsync

    bus = OrionBusAsync(url=url)
    await bus.connect()
    try:
        return await act(bus, args, key)
    finally:
        await bus.close()


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--actor", default=os.environ.get("USER") or "operator-shell")
    ap.add_argument("--timeout-sec", type=float, default=15.0)
    ap.add_argument("--env-file", type=Path, help="the pool's .env (default: the primary checkout's)")
    sub = ap.add_subparsers(dest="action", required=True)
    sub.add_parser("init-key", help="write a new key into the pool's .env; never prints it")
    sub.add_parser("status", help="which lanes are out of Orion's work")
    p = sub.add_parser("open", help="open a lane, or extend your own")
    p.add_argument("role")
    p.add_argument("--minutes", type=int, required=True)
    p.add_argument("--purpose", required=True, help="shown on Hub while the lane is open")
    p.add_argument("--backend", choices=("llamacpp", "vllm", "strata", "lapilli"),
                   help="the test engine's kind, when it is not the lane's own")
    p = sub.add_parser("close", help="end the session")
    p.add_argument("role")
    p.add_argument("--accept-loaded", action="store_true",
                   help="after it ended: give the lane back with the model that is loaded now, whatever it is")
    p = sub.add_parser("run", help="run a command with the key in its environment only")
    p.add_argument("role")
    p.add_argument("cmd", nargs=argparse.REMAINDER, help="-- command and its arguments")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    env_file = args.env_file or pool_env_file()
    if args.action == "init-key":
        return init_key(env_file)
    key = os.environ.get(KEY_ENV) or env_value(env_file, KEY_ENV)
    if args.action in ("open", "run") and not key_ready(key):
        print(f"REFUSED: no key in {env_file}. Make one with: init-key")
        return REFUSED
    url = os.environ.get("ORION_BUS_URL") or env_value(env_file, "ORION_BUS_URL")
    if not url:
        print(f"REFUSED: ORION_BUS_URL is not set, here or in {env_file}")
        return REFUSED
    cmd = [] if args.action != "run" else args.cmd[1:] if args.cmd[:1] == ["--"] else args.cmd
    if args.action == "run" and not cmd:
        print("REFUSED: give the command after --")
        return REFUSED
    code = asyncio.run(with_bus(url, args, key))
    if args.action != "run" or code != OK:
        return code
    os.execvpe(cmd[0], cmd, {**os.environ, "ORION_BUS_URL": url, KEY_ENV: key, ROLE_ENV: args.role})


if __name__ == "__main__":
    sys.exit(main())
