"""The gate's emails about Orion's pursuits: one when a pursuit opens, and one for each question it asks Juniper
(docs/superpowers/specs/2026-12-25-orion-pursuit-design.md, Emails; the send and its rules are scripts/prime_gate.py).

No act passes here and nobody calls it. orion-durable-runs stored the pursuit or the step already, so the gate's own minute reads what is
stored and writes one row and one pending email for each that has none. A Hub restart in between loses nothing and sends nothing twice: the
row's id is the pursuit's or the step's own id. There is no thought behind it, so ``thought_id`` stays empty, and no run to follow, so the row
ends as it is written. ``started_at`` stays empty and the words stand in ``question``, because the view prime_gate_daily counts Prime's acts and
Prime's messages by ``started_at`` and ``to_juniper``."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from orion.prime import gate
from orion.schemas.prime_gate import PURSUIT, PURSUIT_ASK

THERE_SQL = "SELECT to_regclass('public.orion_pursuit') IS NOT NULL AND to_regclass('public.orion_pursuit_step') IS NOT NULL"
# As far back as an email may still go out: one that Hub missed for longer is not news any more.
WRITE_SQL = f"""
WITH told AS (
  SELECT p.pursuit_id AS gate_id, p.opening_act_id AS act_id, '{PURSUIT}' AS kind, 'Orion opened a pursuit' AS reason, p.why AS why,
         NULL::text AS question, p.words AS about, p.pursuit_id AS pursuit_id, p.opened_at AS at
    FROM orion_pursuit p WHERE p.opened_at > $1
  UNION ALL
  SELECT s.step_id, s.act_id, '{PURSUIT_ASK}', 'a question to Juniper, on the trail of a pursuit', s.because, s.words, p.words, p.pursuit_id, s.at
    FROM orion_pursuit_step s JOIN orion_pursuit p USING (pursuit_id) WHERE s.kind = 'ask' AND s.at > $1
), new AS (
  INSERT INTO prime_gate_event (gate_id, actor, act_id, kind, state, reason, why, question, concern_name, event_ref, decided_at, ended_at)
  SELECT gate_id, 'orion', act_id, kind, 'done', reason, why, question, about, 'pursuit:' || pursuit_id, at, $2 FROM told
  ON CONFLICT (gate_id) DO NOTHING RETURNING gate_id
)
INSERT INTO prime_gate_email (gate_id, step, status, created_at) SELECT gate_id, 'message', 'pending', $2 FROM new RETURNING gate_id
"""


async def write_rows(conn: Any, now: datetime) -> list[str]:
    """The ids of the emails that are due now. Before the pursuits' migration there is nothing to read."""
    if not await conn.fetchval(THERE_SQL):
        return []
    return [r["gate_id"] for r in await conn.fetch(WRITE_SQL, now - gate.TRY_FOR, now)]


__all__ = ["write_rows"]
