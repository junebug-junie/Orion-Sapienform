from sqlalchemy import Boolean, Column, Float, Integer, String, Text, DateTime
from sqlalchemy.sql import func
from sqlalchemy.dialects.postgresql import JSONB
from app.db import Base

class ChatHistoryLogSQL(Base):
    __tablename__ = "chat_history_log"

    id = Column(String, primary_key=True)
    correlation_id = Column(String, index=True, nullable=True)
    source = Column(String)
    prompt = Column(Text)
    response = Column(Text)
    user_id = Column(String, nullable=True)
    # The identity that produced `response` -- the served model-card name
    # (e.g. "qwen-36-instruct", "claude-sonnet-5") for an LLM turn, or a
    # human-readable responder name (e.g. "Claude") when that's all a
    # producer has. `user_id` stays the prompt-side identity untouched; this
    # is additive so every existing reader of user_id is unaffected. Only
    # ever set on assistant-authored rows -- see
    # orion-sql-writer/app/worker.py::_ensure_chat_history_from_message and
    # orion-hub/scripts/chat_history.py::build_chat_turn_envelope.
    response_identity = Column(String, nullable=True)
    session_id = Column(String, nullable=True)
    # Same binding as client_meta. build_chat_turn_envelope turns an empty dict into
    # Python None (`merged_spark_meta or None`). Without none_as_null that None is
    # the JSON value null, and coalesce keeps it. Live Hub turns send a non-empty
    # dict, so this column has no JSON null today. tests/test_chat_history_json_null_sql_shape.py.
    spark_meta = Column(JSONB(none_as_null=True), nullable=True)
    memory_status = Column(String, index=True, nullable=True)
    memory_tier = Column(String, index=True, nullable=True)
    memory_reason = Column(String, nullable=True)
    thought_process = Column(Text, nullable=True)
    # none_as_null: a turn event with no client_meta must store SQL NULL. The JSON value null is a value to
    # coalesce(), so the turn's empty field blocked (turn first) or erased (turn last) the message events' real
    # client_meta on every Hub row (issue #5233 check 6). tests/test_chat_history_client_meta_pg.py.
    client_meta = Column(JSONB(none_as_null=True), nullable=True)
    # Issue #5034 (explore-talk spec): on a car-session turn row, how the
    # spoken line entered -- car_clock / car_voice / typed (see explore_talk.TURN_ORIGINS).
    # NULL for lanes that do not stamp and for every row written before this
    # column existed. Added by manual_migration_explore_talk_v1.sql.
    turn_origin = Column(String, nullable=True)
    llm_uncertainty_source = Column(String, nullable=True)
    llm_mean_logprob = Column(Float, nullable=True)
    llm_min_logprob = Column(Float, nullable=True)
    llm_mean_top1_margin = Column(Float, nullable=True)
    llm_low_margin_token_count = Column(Integer, nullable=True)
    llm_low_logprob_token_count = Column(Integer, nullable=True)
    llm_unstable_span_count = Column(Integer, nullable=True)
    llm_uncertainty_available = Column(Boolean, nullable=True)
    created_at = Column(DateTime, server_default=func.now())
