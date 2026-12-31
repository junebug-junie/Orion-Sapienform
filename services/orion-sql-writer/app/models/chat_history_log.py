from sqlalchemy import Boolean, Column, Float, Integer, String, Text, DateTime
from sqlalchemy.orm import deferred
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
    # none_as_null, same reason as client_meta below. model_dump() emits None when a turn omits
    # spark_meta, and coalesce() keeps a JSON null, so a later fill could never land. Callers send a
    # dict today. The flag is what stops a later caller from opening that hole.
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
    # Who spoke `prompt`, how we know, through which door (orion/schemas/said.py). NULL: not recorded.
    # manual_migration_chat_history_speaker_v1.sql. The AI Town mirror has none of the three.
    # Deferred: a read of the whole row must not fail before that file is applied (worker.py::_row_speaker).
    speaker = deferred(Column(String, nullable=True))
    speaker_basis = deferred(Column(String, nullable=True))
    door = deferred(Column(String, nullable=True))
    # Which durable run wrote `response`, and on which attempt. NULL: live chat, or a row older than these
    # columns (manual_migration_chat_turn_path_v1.sql). worker.py::_reply_verdict reads them (issue #5683).
    reply_run_id = Column(String, nullable=True)
    reply_attempt = Column(Integer, nullable=True)
    # The attempt whose text is saved: harness_turn_trace.correlation_id (issue #5655). NULL: live chat wrote it.
    reply_turn_id = Column(String, nullable=True)
    llm_uncertainty_source = Column(String, nullable=True)
    llm_mean_logprob = Column(Float, nullable=True)
    llm_min_logprob = Column(Float, nullable=True)
    llm_mean_top1_margin = Column(Float, nullable=True)
    llm_low_margin_token_count = Column(Integer, nullable=True)
    llm_low_logprob_token_count = Column(Integer, nullable=True)
    llm_unstable_span_count = Column(Integer, nullable=True)
    llm_uncertainty_available = Column(Boolean, nullable=True)
    created_at = Column(DateTime, server_default=func.now())
