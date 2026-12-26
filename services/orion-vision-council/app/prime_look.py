"""One question Prime asked a camera, answered from the newest picture (rules in orion/prime/look.py; POST /looks/prime in app/main.py).

The closer look the council already has (app/foveal_probe.py), with three differences:

* The picture must be whole, at most MAX_PICTURE_AGE_SEC old, and not dated in the future. Otherwise the answer is ``no_picture`` and no model is asked.
* It runs on the route Prime's own thoughts use (PRIME_LOOK_LLM_ROUTE, pool priority system), not on Juniper's ``chat`` route, and waits only
  a short time for a seat. A full lane or a pool that sheds is a ``failed`` with the reason, and it is not tried again.
* It does not take the council's own turn at the gateway (``_llm_semaphore``): a look that waits for a seat must not hold up what the
  cameras see all day. One look at a time instead.

Nothing is written here. The picture is handed to the percept store, as for every closer look, which deletes it by its own time limit
(PERCEPT_RETENTION_SECONDS, one hour). The question and the answer are not logged.
"""

from __future__ import annotations

import asyncio
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from loguru import logger

from orion.dig.look import Frame, LookError, is_complete_jpeg, newest_frames
from orion.prime.look import CAMERAS, MAX_PICTURE_AGE_SEC, MAX_PICTURE_AHEAD_SEC, model_prompt, read_reply, unknown
from orion.schemas.prime_look import REASON_CAP, PrimeLookAskV1, PrimeLookResultV1

from . import foveal_probe as fp
from .llm_reply import completion_finish_reason

HOP_SEC = 5.0                   # answered this long before orion-cortex-exec stops waiting
SEAT_WAIT_SEC = 20.0
MAX_TOKENS = 220
CANDIDATES = 3                  # the newest picture can be half written; the one before it is half a second older


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def newest_picture(frames_dir: str, stream_id: str, now: datetime) -> tuple[Optional[Frame], bytes, str]:
    """(the picture, its bytes, "") or (None, b"", why there is none that can be called now)."""
    try:
        frames = newest_frames(Path(frames_dir), stream_id, limit=sys.maxsize)
    except LookError:
        return None, b"", "the folder with the pictures could not be read"
    if not frames:
        return None, b"", "there is no picture from this camera"
    frames = [f for f in frames if (f.taken_at - now).total_seconds() <= MAX_PICTURE_AHEAD_SEC][:CANDIDATES]
    if not frames:
        return None, b"", "every picture from this camera has a time in the future"
    age = (now - frames[0].taken_at).total_seconds()
    if age > MAX_PICTURE_AGE_SEC:
        return None, b"", f"the newest picture is {age / 60:.0f} minutes old" if age >= 120 else f"the newest picture is {age:.0f} seconds old"
    for frame in frames:
        if (now - frame.taken_at).total_seconds() > MAX_PICTURE_AGE_SEC:
            break
        try:
            data = frame.path.read_bytes()
        except OSError:                 # swept between the listing and the read
            continue
        if is_complete_jpeg(data):
            return frame, data, ""
    return None, b"", "the newest pictures were not whole"


class PrimeLooker:
    def __init__(self, settings: Any, *, clock: Callable[[], datetime] = _utcnow) -> None:
        self.s, self.clock = settings, clock
        self._busy = False

    async def answer(self, bus: Any, ask: PrimeLookAskV1) -> PrimeLookResultV1:
        """Never raises. The result says what became of it."""
        if self._busy:
            return self._ended(ask, "refused", "another look is under way")
        self._busy = True
        try:
            # The whole look, not only the model's part of it: what holds the answer up must not matter to who waits for it.
            result = await asyncio.wait_for(self._look(bus, ask), timeout=max(1.0, ask.answer_within_sec - HOP_SEC))
        except (TimeoutError, asyncio.TimeoutError):
            result = unknown(ask.look_id, "the model did not answer in time")
        except (fp.FovealNotConfiguredError, fp.PerceptUploadError, fp.FovealReplyDecodeError) as exc:
            result = self._ended(ask, "failed", f"{type(exc).__name__}: {exc}")
        except fp.FovealTaskFailedError as exc:
            result = self._ended(ask, "failed", "the model said nothing" if exc.error_code == "empty_response" else f"no answer from the model: {exc.detail}")
        except Exception as exc:  # noqa: BLE001 -- Prime is told, and the service goes on
            logger.warning(f"[COUNCIL] prime_look_crashed look={ask.look_id} err={type(exc).__name__}")
            result = self._ended(ask, "failed", f"{type(exc).__name__}: {exc}")
        finally:
            self._busy = False
        logger.info(f"[COUNCIL] prime_look look={ask.look_id} camera={ask.camera} status={result.status}")
        return result

    @staticmethod
    def _ended(ask: PrimeLookAskV1, status: str, reason: str) -> PrimeLookResultV1:
        return PrimeLookResultV1(look_id=ask.look_id, status=status, reason=" ".join(reason.split())[:REASON_CAP])

    async def _look(self, bus: Any, ask: PrimeLookAskV1) -> PrimeLookResultV1:
        started = time.monotonic()
        stream_id = CAMERAS.get(ask.camera)
        if stream_id is None:
            return self._ended(ask, "refused", f"there is no camera {ask.camera!r} that can be asked")
        if bus is None:
            return self._ended(ask, "failed", "orion-vision-council is still starting")
        if not self.s.FOVEAL_PERCEPT_STORE_URL or not self.s.PRIME_LOOK_LLM_ROUTE:
            raise fp.FovealNotConfiguredError("FOVEAL_PERCEPT_STORE_URL or PRIME_LOOK_LLM_ROUTE is unset")
        frame, data, why = await asyncio.to_thread(newest_picture, self.s.FOVEAL_FRAMES_DIR, stream_id, self.clock())
        if frame is None:
            return self._ended(ask, "no_picture", why)
        sha256 = await asyncio.to_thread(fp.upload_frame_bytes, data, base_url=self.s.FOVEAL_PERCEPT_STORE_URL,
                                         token=self.s.FOVEAL_PERCEPT_STORE_TOKEN or None, timeout_sec=self.s.FOVEAL_PERCEPT_UPLOAD_TIMEOUT_SEC)
        left = max(1.0, ask.answer_within_sec - HOP_SEC - (time.monotonic() - started))
        text, payload = await fp.ask_gateway(
            bus, self.s, sha256=sha256, frame_bytes_len=len(data), llm_route=self.s.PRIME_LOOK_LLM_ROUTE, timeout_sec=left,
            question=model_prompt(ask.question, camera=ask.camera, picture_at=frame.taken_at),
            options={"max_tokens": MAX_TOKENS, "temperature": 0.1, "purpose": "prime_look", "skip_spark_candidate_publish": True,
                     "chat_template_kwargs": {"enable_thinking": False}, "gateway_pool_wait_sec": min(SEAT_WAIT_SEC, left / 2)})
        said = read_reply(text, finish_reason=completion_finish_reason(payload))
        if said.status == "failed":
            return self._ended(ask, "failed", said.words)
        return PrimeLookResultV1(look_id=ask.look_id, status=said.status, answer=said.words, picture_at=frame.taken_at)


__all__ = ["PrimeLooker", "newest_picture"]
