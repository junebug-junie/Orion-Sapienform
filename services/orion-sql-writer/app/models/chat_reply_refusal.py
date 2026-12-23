from sqlalchemy import CheckConstraint, Column, DateTime, Integer, String
from sqlalchemy.sql import func

from app.db import Base


class ChatReplyRefusalSQL(Base):
    """A reply that was not saved because another reply was saved for its message (issue #5699).

    Written by ``worker.py::_record_refusal``. One row per turn: its two or three chat events are refused one by one.
    The words are not here; harness_turn_trace keeps them under ``turn_id``."""

    __tablename__ = "chat_reply_refusal"
    # As in the migration, so the table is the same whichever makes it first.
    __table_args__ = (CheckConstraint("reason in ('another_writer_saved', 'later_attempt_saved')",
                                      name="chat_reply_refusal_reason_check"),)

    turn_id = Column(String, primary_key=True)
    chat_correlation_id = Column(String, nullable=False, index=True)
    run_id = Column(String, nullable=True)          # NULL: live chat
    attempt = Column(Integer, nullable=True)
    saved_run_id = Column(String, nullable=True)    # NULL: live chat
    saved_attempt = Column(Integer, nullable=True)
    reason = Column(String, nullable=False)
    refused_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
