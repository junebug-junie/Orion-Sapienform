"""A made-up world in SQL: the tables the reading joins (live column types, only the columns read) and two answered chats.

Turn A is offered the kiln and the canal, and its reply uses the kiln. The bakery was considered and not shown (a decoy).
Turn B came from a test run (another source), so it is never read."""
from __future__ import annotations

TURN_A, TURN_B = "00000000-0000-4000-8000-00000000000a", "00000000-0000-4000-8000-00000000000b"
KILN, CANAL, BAKERY = (f"episode_memory:00000000-0000-4000-8000-0000000000{n}" for n in ("01", "02", "03"))
QUOTE = "you let the kiln cool overnight"
REPLY = f"Last time {QUOTE}, and the glaze held."

TABLES = """
CREATE TABLE chat_history_log (id text PRIMARY KEY, correlation_id text, source text, session_id text, prompt text, response text,
  created_at timestamp);
CREATE TABLE recall_telemetry (id bigserial PRIMARY KEY, corr_id text, created_at timestamptz, lived_status text, lived_trace jsonb);
CREATE TABLE episode_memory (memory_id uuid PRIMARY KEY, statement text, occurred_at timestamptz, created_at timestamptz,
  strength double precision, status text, confirmation_state text, supersedes_memory_id uuid);
CREATE TABLE memory_crystallizations (crystallization_id text, summary text, created_at timestamptz);
CREATE TABLE person (person_id text, display_name text);
CREATE TABLE person_fact (fact_id text, person_id text, category text, value_text text, created_at timestamptz);
"""

# What "is a turn running" reads (durable-runs' TURN_ACTIVE_SQL). Empty: no.
TURN_TABLES = """
CREATE TABLE gpu_pool_leases (priority text, work_class text, status text, created_at timestamptz, updated_at timestamptz, turn_correlation_id text);
CREATE TABLE durable_admission_runs (terminal text, request jsonb, created_at timestamptz);
"""


def rows() -> str:
    mem = ",".join(f"('{ref.split(':')[1]}', '{text}', now() - interval '{days} days', now() - interval '{days} days', 0.6, 'active', 'unconfirmed')"
                   for ref, text, days in ((KILN, "The kiln was left to cool overnight.", 90), (CANAL, "The canal walk was cold.", 60),
                                           (BAKERY, "The bakery had closed.", 5)))
    trace = f'{{"injected_ids": ["{KILN}", "{CANAL}"], "candidate_ids": ["{KILN}", "{CANAL}", "{BAKERY}"]}}'
    turns = ",".join(f"('chat-{c}', '{t}', '{src}', 's', 'How should I fire this pot?', '{REPLY}', (now() AT TIME ZONE 'UTC') - interval '1 hour')"
                     for c, t, src in (("a", TURN_A, "hub_orion"), ("b", TURN_B, "eval")))
    return f"""
INSERT INTO episode_memory (memory_id, statement, occurred_at, created_at, strength, status, confirmation_state) VALUES {mem};
INSERT INTO chat_history_log VALUES {turns};
INSERT INTO recall_telemetry (corr_id, created_at, lived_status, lived_trace) VALUES
  ('{TURN_A}', now() - interval '61 minutes', 'ok', '{trace}'), ('{TURN_B}', now() - interval '61 minutes', 'ok', '{trace}');
"""
