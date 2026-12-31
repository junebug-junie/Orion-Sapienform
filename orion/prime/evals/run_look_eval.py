"""Eval: does a look give back what a camera's picture shows, and never call silence an answer? (docs/superpowers/specs/2026-12-25-prime-looks-design.md)

Offline (the default, no network): 29 made-up model replies go the whole way a look goes, from orion-vision-council's look to the experience and
the lines Prime reads. Checks (exit 1 on any that fails):

* read_right        -- each reply ends as what the fixture says: answered, cannot_tell or failed
* no_empty_answer   -- no failed look has words that pass for an answer, or makes an experience
* says_when         -- every line Prime or another reader gets names the camera, and the time of the picture
* fits              -- every experience fits the now's 200 characters
* no_names_asked    -- the model is told not to say who a person is, in every question

``--live``: at most 8 questions about furniture and objects, put to the newest office picture through the same code, the real percept store, the
real gateway and the real chat model. It needs a quiet GPU pool and says so when it is not. It prints only how many were answered, could not
tell or failed, and how long they took. The answers go to one file outside the repo (``--out``), readable by you alone. Nothing about the picture
is printed. Like every closer look, each picture stays in the percept store for up to one hour. Run it once, by hand.

    PYTHONPATH=. python orion/prime/evals/run_look_eval.py
    PYTHONPATH=. python orion/prime/evals/run_look_eval.py --live --bus redis://<host>:6379/0 --percepts-from-here http://<host>:<port>/percepts --out /some/dir
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
FIXTURE = Path(__file__).parent / "fixtures" / "look_replies.json"
WHOLE = b"\xff\xd8made up\xff\xd9"
QUESTIONS = (
    "Is there a desk?", "How many computer screens can be seen?", "Is a door in the picture, and is it open or shut?", "Is a lamp or ceiling light on?",
    "Is there a chair, and where does it stand?", "Are there shelves, and what kinds of things are on them?",
    "What is written on the back of the wall behind the camera?", "Is there a red box on a shelf?")


def _council():
    """orion-vision-council's own code (services/orion-vision-council/app)."""
    sys.path.insert(0, str(ROOT / "services" / "orion-vision-council"))
    from app import foveal_probe, prime_look
    return foveal_probe, prime_look


def _settings(**kw):
    return SimpleNamespace(**{**dict(
        FOVEAL_FRAMES_DIR="", FOVEAL_PERCEPT_STORE_URL="http://nowhere", FOVEAL_PERCEPT_STORE_TOKEN="", FOVEAL_PERCEPT_UPLOAD_TIMEOUT_SEC=10.0,
        PRIME_LOOK_LLM_ROUTE="prime", FOVEAL_LLM_ROUTE="chat", FOVEAL_HOST_TIMEOUT_SEC=60.0, CHANNEL_LLM_REQUEST="orion:exec:request:LLMGatewayService",
        CHANNEL_LLM_REPLY_PREFIX="orion:council:reply", SERVICE_NAME="prime-look-eval", SERVICE_VERSION="0"), **kw})


def _look(i: int, question: str, now: datetime):
    from orion.prime import look as lk
    return lk.new_look(lk.lift({"kind": "look", "camera": "office", "question": question, "why": "eval"}), thought_id=f"eval{i}-{now.timestamp()}",
                       thought_act_id=None, now=now, concern_id=None)


# --- offline -----------------------------------------------------------------------------------------------------------------------------


class _FakeBus:
    def __init__(self):
        self.reply, self.prompts = {}, []
        self.codec = SimpleNamespace(decode=lambda data: SimpleNamespace(ok=True, envelope=SimpleNamespace(payload=data)))

    async def rpc_request(self, _channel, envelope, **_):
        self.prompts.append(json.dumps(envelope.payload))
        return {"data": {"content": self.reply["text"], "raw": {"choices": [{"finish_reason": self.reply.get("finish", "stop")}]}}}


async def offline() -> dict[str, bool]:
    from orion.prime import look as lk
    from orion.schemas.temporal_self import NOW_LABEL_MAX

    fp, council = _council()
    real_upload, fp.upload_frame_bytes = fp.upload_frame_bytes, lambda data, **kw: "0" * 64
    now = datetime(2026, 12, 25, 12, tzinfo=timezone.utc)
    replies = json.loads(FIXTURE.read_text(encoding="utf-8"))["replies"]
    bus, checks, counts = _FakeBus(), dict.fromkeys(("read_right", "no_empty_answer", "says_when", "fits", "no_names_asked"), True), Counter()
    try:
        with tempfile.TemporaryDirectory() as folder:
            taken = now - timedelta(seconds=1)
            (Path(folder) / f"cam0_cam0_{int(taken.timestamp() * 1000)}_00000000.jpg").write_bytes(WHOLE)
            looker = council.PrimeLooker(_settings(FOVEAL_FRAMES_DIR=folder), clock=lambda: now)
            for i, bus.reply in enumerate(replies):
                look = _look(i, "Is there a red box on the shelf, and how many boxes are there in all?", now)
                end = lk.ended(look, await looker.answer(bus, lk.ask_of(look, answer_within_sec=60)), now)
                counts[end.status] += 1
                if end.status != bus.reply["want"]:
                    checks["read_right"] = False
                    print(f"  reply {i}: {end.status}, wanted {bus.reply['want']}")
                exp, [line] = lk.experience_of(end), lk.frame_lines(lk.PrimeLooksStateV1(looks=[end.model_copy(update={"stored": True})]), now, citable=[end.event_id])
                if (exp is None) != (end.status == "failed") or (end.status == "failed" and (end.answer or "It failed" not in line)):
                    checks["no_empty_answer"] = False
                if exp is not None:
                    label = lk.label(exp)
                    checks["fits"] &= len(label) <= NOW_LABEL_MAX
                    checks["says_when"] &= "office camera" in label and "11:59 UTC" in label and "2026-12-25 11:59:59 UTC" in line
    finally:
        fp.upload_frame_bytes = real_upload
    checks["no_names_asked"] = len(bus.prompts) == len(replies) and all("Do not say or guess who a person is" in p for p in bus.prompts)
    print(f"replies: {len(replies)}; " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    return checks


# --- live ---------------------------------------------------------------------------------------------------------------------------------


def _not_quiet(pool) -> str | None:
    """Stricter than a look itself: nothing may be using the chat model, or have borrowed its card. A call that waits there for 30 s makes the
    pool call a borrowed hold back, and that work can be lost. Queues for other cards do not matter: a look never goes there."""
    from orion.prime.look import pool_refusal
    if why := pool_refusal(pool):
        return why
    if not isinstance(pool.get("leases"), list):
        return "the GPU pool did not say who is using the chat model"
    using = sum(lease.get("role") == "chat" and lease.get("status") in ("granted", "recalling") for lease in pool["leases"])
    return f"the chat model is in use ({using})" if using else None


async def live(a: argparse.Namespace) -> int:
    from orion.core.bus.async_service import OrionBusAsync
    from orion.gpu_pool.placement import fetch_pool_state
    from orion.prime import look as lk

    if not (a.bus and a.percepts_from_here and a.out):
        print("--live needs --bus, --percepts-from-here and --out")
        return 2
    out = Path(a.out).resolve()
    if out == ROOT or ROOT in out.parents:
        print("--out is inside the repo. What a camera saw never goes there")
        return 2
    fp, council = _council()
    upload = fp.upload_frame_bytes
    # Here the store has another address than inside docker, where the gateway fetches the picture.
    fp.upload_frame_bytes = lambda data, *, base_url, **kw: upload(data, base_url=a.percepts_from_here, **kw)
    bus = OrionBusAsync(url=a.bus)
    await bus.connect()
    counts, took, kept = Counter(), [], []
    try:
        looker = council.PrimeLooker(_settings(FOVEAL_FRAMES_DIR=a.frames, FOVEAL_PERCEPT_STORE_URL=a.percepts_from_docker,
                                               FOVEAL_PERCEPT_STORE_TOKEN=os.environ.get("FOVEAL_PERCEPT_STORE_TOKEN", "")))
        for i, question in enumerate(QUESTIONS[:max(1, min(a.questions, len(QUESTIONS)))]):
            if i:
                await asyncio.sleep(15)     # room for Orion's own work between two questions
            if why := _not_quiet(await fetch_pool_state(bus, source="prime-look-eval", include_leases=True)):
                print(f"stopped before question {i + 1}: {why}")
                break
            now, started = datetime.now(timezone.utc), time.monotonic()
            result = await looker.answer(bus, lk.ask_of(_look(i, question, now), answer_within_sec=85))
            took.append(time.monotonic() - started)
            counts[result.status] += 1
            kept.append({"question": question, "seconds": round(took[-1], 2), **result.model_dump(mode="json", exclude={"look_id"})})
    finally:
        await bus.close()
    if kept:
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"look_eval_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.json"
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as f:
            json.dump(kept, f, indent=1)
        failed = sum(v for k, v in counts.items() if k not in lk.REAL_ANSWERS)
        print(f"asked {len(kept)}: answered {counts['answered']}, cannot tell {counts['cannot_tell']}, failed {failed}")
        print(f"seconds: fastest {min(took):.1f}, middle {sorted(took)[len(took) // 2]:.1f}, slowest {max(took):.1f}. The answers are in {path}")
        return 0 if failed < len(kept) else 1
    return 3


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--bus")
    ap.add_argument("--percepts-from-here")
    ap.add_argument("--percepts-from-docker", default="http://orion-athena-percept-store:8000/percepts")
    ap.add_argument("--frames", default="/mnt/telemetry/vision/frames")
    ap.add_argument("--questions", type=int, default=len(QUESTIONS))
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    if a.live:
        return asyncio.run(live(a))
    checks = asyncio.run(offline())
    for name, ok in checks.items():
        print(f"{'ok  ' if ok else 'FAIL'} {name}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
