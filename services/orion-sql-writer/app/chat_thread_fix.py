"""Saves one ``recollect fix`` of Orion's: the new thread, if there is one, and every move, in one transaction.

All of it is saved, or none. The same event twice adds nothing. The text of a fix is chat (the quote, the title, Orion's reason), so an
error from here says what was refused and never what was said: ``FixRefused`` is safe to log, and the errors it replaces are not.
"""
from __future__ import annotations

from typing import Any

from pydantic import ValidationError
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from app.db import get_session, remove_session
from orion.memory.threads.store import LOCK_SQL, insert_sql, params
from orion.schemas.chat_thread import ChatThreadV1, ThreadFixV1, ThreadMoveV1

KIND = "chat.thread.fix.v1"      # on orion:dig:recollect
TABLE = "chat_thread_move"

INSERT_THREAD = text(insert_sql(ChatThreadV1, named=True))
INSERT_MOVE = text(insert_sql(ThreadMoveV1, named=True))


class FixRefused(ValueError):
    pass


def _read(payload: dict) -> ThreadFixV1:
    """``ThreadFixV1`` itself refuses a row that is not Orion's, or not of this fix."""
    try:
        return ThreadFixV1.model_validate(payload)
    except ValidationError as exc:      # its own text quotes the value it refused
        said = "; ".join(f"{'.'.join(map(str, e['loc'])) or 'fix'}: {e['msg']}" for e in exc.errors(include_input=False, include_url=False, include_context=False))
    raise FixRefused(f"not a fix: {said[:600]}")


def write(payload: dict) -> bool:
    """True when saved, False when this fix was saved before. Anything else raises, and nothing is saved."""
    fix = _read(payload)
    sess = get_session()
    try:
        sess.execute(text(LOCK_SQL))      # before the first insert, so that moves are numbered in the order they are committed
        if fix.new_thread is not None:
            sess.execute(INSERT_THREAD, params(fix.new_thread, text=True))
        new = sum(sess.execute(INSERT_MOVE, params(m, text=True)).rowcount for m in fix.moves)
        if new not in (0, len(fix.moves)):
            raise FixRefused(f"{len(fix.moves) - new} of its {len(fix.moves)} moves are already there under another fix")
        sess.commit()
        return bool(new)
    except SQLAlchemyError as exc:      # its own text holds the whole row
        sess.rollback()
        orig = getattr(exc, "orig", None)
        rule = getattr(getattr(orig, "diag", None), "constraint_name", None)
        failed = type(orig or exc).__name__ + (f" on {rule}" if rule else "")
    except Exception:
        sess.rollback()
        raise
    finally:
        sess.close()
        remove_session()
    raise FixRefused(f"the database did not take it: {failed}")      # outside the except: the first error is not carried along


def without_words(payload: Any) -> dict[str, Any]:
    """What may be kept of a fix that was not saved: which rows, and none of the text. Orion was told that it was not saved."""
    payload = payload if isinstance(payload, dict) else {}
    moves = [m for m in payload.get("moves") or [] if isinstance(m, dict)] if isinstance(payload.get("moves"), list) else []
    return {"fix_id": str(payload.get("fix_id"))[:64], "moves": [{k: str(m.get(k))[:64] for k in ("move_id", "kind", "thread_id")} for m in moves],
            "words": "left out"}
