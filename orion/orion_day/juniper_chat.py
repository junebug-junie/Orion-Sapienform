"""The chats between Juniper and Orion, as the day letter and the "Who am I now?" story both read them.

Kept apart from gather.py so that a reader of this one query does not load everything the letter needs.
"""
from __future__ import annotations

from orion.schemas.said import words_are_junipers_sql

# Juniper's turns and Orion's unsolicited messages to her. created_at is UTC with no zone.
# Only rows that are hers: Hub chat sources, or a NULL source sent from her browser (client_meta has
# an origin; live 07-31..09-28). Not an agent's rpc ping (source 'hub') nor a Collapse Mirror block.
# Not a game line either (game company patch 3, client_meta.source 'retro_commentary'): a line is said to whoever
# holds the controller, often not her, and a 4-hour sitting can hold 30 of them; the sitting reaches the letter as
# its play arc. A guest's chat-box turn (source 'retro_guest') never matches the source list.
# Nor somebody else's turn. A talk at the car is the exception: Orion was in it, so it is told, and both readers name who
# spoke from the three said columns (orion/regulation/chat_asker.py), never Juniper unless the words are known to be hers.
JUNIPER_CHAT_SOURCES = ["hub_orion", "hub_ws", "hub_http"]
JUNIPER_CHAT_SQL = f"""
SELECT id, correlation_id, created_at, prompt, response,
       COALESCE((client_meta->>'unsolicited')::boolean, false) AS unsolicited,
       speaker, speaker_basis, door, client_meta->'carried' AS carried
FROM chat_history_log
WHERE created_at >= ($1::timestamptz AT TIME ZONE 'UTC') AND created_at < ($2::timestamptz AT TIME ZONE 'UTC')
  AND (
    (COALESCE((client_meta->>'unsolicited')::boolean, false)
     AND COALESCE(client_meta->>'source', '') <> 'retro_commentary')
    OR (COALESCE(prompt, '') <> '' AND (source = ANY($3::text[])
                                        OR (source IS NULL AND client_meta ? 'origin'))
        AND ({words_are_junipers_sql()} OR door = 'car'))
  )
ORDER BY created_at, id
"""
