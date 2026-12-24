"""Tell Juniper when a chat message ended with no reply (issue #5699).

A message handed to a durable run can lose its answer: the run fails, or Hub died before it was submitted. Once a minute
this marks those messages (``orion/hub/chat_turn_path.py`` ``mark_unanswered``) and tells her in Hub's attention panel.

First it looks for replies that exist and are only missing from the table: one she was shown whose save was lost, or one the
run ended with while no page was open. Those are saved (``durable_chat_delivery.save_lost_reply``), and she is not told that
there is no reply while that is being tried.

It does not answer by itself. She may not want the answer any more, and an old question answered late can land in the
middle of another conversation.

A notice that fails is sent again on the next pass. One that timed out may have arrived, so she can see it twice;
losing it would leave the silence this exists to end.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Mapping, Optional

from orion.hub.chat_turn_path import mark_told, mark_unanswered, replies_to_save, unanswered_to_tell
from scripts import durable_chat_delivery

logger = logging.getLogger("orion-hub.unanswered_chat")

POLL_SEC = 60.0
QUOTE_MAX_CHARS = 200
# A lost reply is sent to the table again after 1, 2, 4, 8 and 16 minutes, then given up: every send also reaches the other
# listeners on the chat channel.
SAVE_TRIES = 6
SAVE_RETRY_SEC = 60.0


def unanswered_notice(row: Mapping[str, Any]) -> str:
    said = " ".join(str(row.get("message") or "").split())
    if len(said) > QUOTE_MAX_CHARS:
        said = said[:QUOTE_MAX_CHARS].rstrip() + "..."
    which = f'"{said}"' if said else f"one sent {row['claimed_at']:%Y-%m-%d %H:%M} UTC"
    # "Saved", not "answered": a reply can reach her screen and still be lost on the way to the table.
    return (f"No reply was saved for this chat message: {which}. Send it again if you still want one. "
            f"({row['unanswered_reason']})")


class UnansweredChatLoop:
    def __init__(self, pool: Any, notify: Any, *, bus: Any, runs: Any, poll_sec: float = POLL_SEC) -> None:
        self._pool, self._notify, self._poll_sec = pool, notify, poll_sec
        self._bus, self._runs = bus, runs
        # message id -> (tries so far, when the next one is due)
        self._saves: dict[str, tuple[int, float]] = {}
        self._task: Optional[asyncio.Task] = None

    async def _save_lost_replies(self) -> list[str]:
        """Returns the messages whose reply may still reach the table."""
        rows = {str(row["chat_correlation_id"]): row for row in await replies_to_save(self._pool)}
        self._saves = {message_id: tried for message_id, tried in self._saves.items() if message_id in rows}
        saving = []
        for message_id, row in rows.items():
            tries, due = self._saves.get(message_id, (0, 0.0))
            if due == float("inf"):    # given up
                continue
            if time.monotonic() >= due:
                if tries == SAVE_TRIES:
                    logger.error("chat_reply_not_saved id=%s tries=%s", message_id, tries)
                    self._saves[message_id] = (tries, float("inf"))
                    continue
                try:
                    if not await durable_chat_delivery.save_lost_reply(row, bus=self._bus, pool=self._pool, runs=self._runs):
                        continue
                    logger.warning("chat_reply_saved_again id=%s try=%s", message_id, tries + 1)
                except Exception:  # noqa: BLE001 -- tried again later
                    logger.warning("chat_reply_save_failed id=%s try=%s", message_id, tries + 1, exc_info=True)
                self._saves[message_id] = (tries + 1, time.monotonic() + SAVE_RETRY_SEC * 2 ** tries)
            saving.append(message_id)
        return saving

    async def run_once(self) -> int:
        """One pass. Returns how many messages Juniper was told about."""
        for row in await mark_unanswered(self._pool, saving=await self._save_lost_replies()):
            logger.warning("chat_message_unanswered id=%s reason=%s", row["chat_correlation_id"], row["unanswered_reason"])
        told = 0
        for row in await unanswered_to_tell(self._pool):
            message_id = row["chat_correlation_id"]
            sent = await asyncio.to_thread(
                self._notify.attention_request, unanswered_notice(row), severity="warning",
                context={"source_service": "orion-hub", "reason": "chat_message_unanswered",
                         "chat_correlation_id": message_id, "session_id": row["session_id"]})
            if not sent.ok:
                logger.warning("chat_message_unanswered_notice_failed id=%s detail=%s", message_id, sent.detail)
                continue
            await mark_told(self._pool, chat_correlation_id=message_id)
            told += 1
        return told

    async def _loop(self) -> None:
        while True:
            try:
                await self.run_once()
            except Exception:  # noqa: BLE001 -- the next pass tries again
                logger.warning("unanswered_chat_pass_failed", exc_info=True)
            await asyncio.sleep(self._poll_sec)

    async def start(self) -> None:
        self._task = asyncio.create_task(self._loop(), name="unanswered-chat")

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None
