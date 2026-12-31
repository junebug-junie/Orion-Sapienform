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
from dataclasses import dataclass
from typing import Any, Mapping, Optional

from orion.hub.chat_turn_path import mark_told, mark_unanswered, replies_to_save, unanswered_to_tell
from scripts import durable_chat_delivery
from scripts.autopilot_lines import autopilot_lines

logger = logging.getLogger("orion-hub.unanswered_chat")

POLL_SEC = 60.0
QUOTE_MAX_CHARS = 200
# A lost reply is sent to the table again after 1, 2, 4, 8 and 16 minutes. When the sixth try has not landed after two more
# minutes, she is told that no reply was saved. After that it is tried once an hour, until the run ended a day ago
# (``chat_turn_path.SAVE_AGAIN_MAX_AGE_SEC``). Not more often: every send also reaches the other listeners on the chat channel.
SAVE_TRIES = 6
SAVE_RETRY_SEC = 60.0
SAVE_LANDS_SEC = 120.0
SAVE_SLOW_SEC = 3600.0
# orion-durable-runs could not be asked for the reply: nothing was sent, so it is no try. This long it holds the notice back.
UNREAD_MAX_SEC = 33 * 60.0


def unanswered_notice(row: Mapping[str, Any]) -> str:
    said = " ".join(str(row.get("message") or "").split())
    if len(said) > QUOTE_MAX_CHARS:
        said = said[:QUOTE_MAX_CHARS].rstrip() + "..."
    which = f'"{said}"' if said else f"one sent {row['claimed_at']:%Y-%m-%d %H:%M} UTC"
    # "Saved", not "answered": a reply can reach her screen and still be lost on the way to the table.
    return (f"No reply was saved for this chat message: {which}. Send it again if you still want one. "
            f"({row['unanswered_reason']})")


@dataclass
class _Save:
    """One reply that is missing from the table, and what was done about it."""

    tries: int = 0
    due: float = 0.0
    unread_since: Optional[float] = None
    # The notice waits for this reply no longer. It is still tried.
    given_up: bool = False


class UnansweredChatLoop:
    def __init__(self, pool: Any, notify: Any, *, bus: Any, runs: Any, poll_sec: float = POLL_SEC) -> None:
        self._pool, self._notify, self._poll_sec = pool, notify, poll_sec
        self._bus, self._runs = bus, runs
        self._saves: dict[str, _Save] = {}    # by message id
        self._task: Optional[asyncio.Task] = None

    async def _save_lost_replies(self) -> list[str]:
        """Returns the messages whose reply may still reach the table soon: she is not told yet that there is none."""
        rows = {str(row["chat_correlation_id"]): row for row in await replies_to_save(self._pool)}
        self._saves = {message_id: self._saves.get(message_id) or _Save() for message_id in rows}
        for message_id, save in self._saves.items():
            if time.monotonic() < save.due:
                continue
            if save.tries == SAVE_TRIES and not save.given_up:
                self._give_up(message_id, save)
                save.due = time.monotonic() + SAVE_SLOW_SEC
                continue
            await self._try_to_save(message_id, save, rows[message_id])
        return [message_id for message_id, save in self._saves.items() if not save.given_up]

    async def _try_to_save(self, message_id: str, save: _Save, row: Mapping[str, Any]) -> None:
        try:
            found = await durable_chat_delivery.save_lost_reply(row, bus=self._bus, pool=self._pool, runs=self._runs)
        except durable_chat_delivery.RunUnreadable as exc:
            now = time.monotonic()
            save.unread_since = now if save.unread_since is None else save.unread_since
            logger.warning("chat_reply_unread id=%s err=%s", message_id, exc)
            if now - save.unread_since >= UNREAD_MAX_SEC and not save.given_up:
                self._give_up(message_id, save)
            save.due = now + (SAVE_SLOW_SEC if save.given_up else SAVE_RETRY_SEC)
            return
        except Exception:  # noqa: BLE001 -- tried again later
            logger.warning("chat_reply_save_failed id=%s try=%s", message_id, save.tries + 1, exc_info=True)
        else:
            if not found:    # the run is over, so there will be none
                save.given_up, save.due = True, float("inf")
                return
            logger.warning("chat_reply_saved_again id=%s try=%s", message_id, save.tries + 1)
        save.tries, save.unread_since = save.tries + 1, None
        if save.given_up:
            wait = SAVE_SLOW_SEC
        else:
            wait = SAVE_LANDS_SEC if save.tries == SAVE_TRIES else SAVE_RETRY_SEC * 2 ** (save.tries - 1)
        save.due = time.monotonic() + wait

    @staticmethod
    def _give_up(message_id: str, save: _Save) -> None:
        save.given_up = True
        logger.error("chat_reply_not_saved id=%s tries=%s", message_id, save.tries)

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
        await autopilot_lines.sweep()    # after the marks above: a line of a message without a reply is closed with them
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
