"""The chat-row merge's JSON columns bind Python None as SQL NULL.

coalesce treats the JSON value null as a real value. A missing client_meta or
spark_meta must be SQL NULL or the message's object can never land. This checks
the mapper flag, not a database. The Postgres test is test_chat_history_client_meta_pg.py.
"""
from __future__ import annotations

from app.models.aitown_chat_history_log import AitownChatHistoryLogSQL
from app.models.chat_history_log import ChatHistoryLogSQL

_MODELS = (ChatHistoryLogSQL, AitownChatHistoryLogSQL)
_JSON_COLUMNS = ("client_meta", "spark_meta")


def test_chat_row_json_columns_bind_none_as_sql_null() -> None:
    for model in _MODELS:
        for name in _JSON_COLUMNS:
            col = model.__table__.columns[name]
            assert col.type.__class__.__name__ == "JSONB"
            assert getattr(col.type, "none_as_null", False) is True, (
                f"{model.__tablename__}.{name} would store Python None as JSON null"
            )
