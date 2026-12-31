-- ORION-MIGRATION-REQUIRED-BY: orion-hub, orion-durable-runs
-- One row per line that Orion's small model said beside a chat turn, on autopilot (the quick ack and the mutters).
-- Design: docs/superpowers/specs/2026-12-30-quick-ack-repair-design.md. It replaces client_meta.quick_ack on the chat row.
--
-- Why a table of its own: the line is said before the turn has a chat row, and a turn that dies never gets one. The row is
-- written when the line is said, and changed when its turn ends and when the line is settled.
--
-- An ack that did not come (or came when the turn was over) is a row without words and with the reason.
--
-- Single writer: services/orion-hub/scripts/autopilot_lines.py, as orion_hub (config/integration/postgres_table_writers.yaml).
-- Readers: Hub's next turn in the same thread, and Orion's timeline (services/orion-durable-runs/app/temporal_self_sources.py),
-- which copies no words.
--
-- Joins: message_id = chat_history_log.correlation_id = chat_turn_path.chat_correlation_id, when there is such a row.
create table if not exists chat_autopilot_line (
    -- 'ack:<message_id>', so one message has one ack also when Hub starts again. A mutter has an id of its own.
    line_id text primary key,
    message_id text not null,
    session_id text,
    kind text not null check (kind in ('ack', 'mutter')),
    line text,
    -- Why there are no words: too_slow, empty, failed, no_bus, turn_over.
    miss_reason text,
    said_at timestamptz not null,
    -- NULL while the turn runs. 'dropped': the page went away before the message got a turn. 'declined': Orion said no.
    -- 'deferred': Orion put it off.
    turn_end text check (turn_end in ('answered', 'stopped', 'failed', 'declined', 'deferred', 'dropped')),
    -- When the turn ended. Hub's own clock when Hub saw it, else the time of the row that says it (saved reply, chat_turn_path).
    ended_at timestamptz,
    -- true: nobody saw this end and no row says it. Hub looked for one, found none, and wrote 'failed'. ended_at is then the
    -- time of that conclusion, not of the end.
    end_inferred boolean not null default false,
    -- The message whose reply answered this one. Another id than message_id when it was read by a turn that already ran.
    answered_in text,
    -- Acks with words only. 'reply': the judge says that the reply settled it. 'open': the judge says that something of it still
    -- stands. 'unseen': the reply was written without knowing of the line. 'unknown': answered, and no judge said. The next
    -- three: a later turn was told of it and answered. 'told_later': the judge says that this reply settled it. 'told_open': the
    -- judge says that it did not. 'told_unknown': no judge said. After 'unknown', 'told_open' and 'told_unknown' the line comes
    -- back while tellings < 2.
    settled text check (settled in ('reply', 'open', 'unseen', 'unknown', 'told_later', 'told_open', 'told_unknown')),
    -- The later message whose turn was told of this line, and when. Empty again when that turn dies, or when its reply is not
    -- known to have settled the line and one more turn may be told.
    told_in text,
    told_at timestamptz,
    -- Every later message whose turn was told of it, the last one last. A turn that dies stays in it: its reply can still be saved.
    told_turns text[] not null default '{}',
    -- Those of them whose reply came, in the order in which they were counted.
    told_answered text[] not null default '{}',
    -- The replies in tellings that were saved late: the line was already back, or with another turn. The line's own message_id is
    -- here when it was its own reply, that nobody checked.
    told_late text[] not null default '{}',
    -- How many delivered replies were written after being told of it. At 2 it never comes back. Late ones can take it over 2, because
    -- the next turn was told before they landed. tellings - cardinality(told_late) is never over 2: if it is, the rule broke. When the line comes
    -- back after 'unknown', its own reply counts as the first: that turn knew of the line.
    tellings smallint not null default 0,
    created_at timestamptz not null default now(),
    check ((line is null) <> (miss_reason is null)),
    check (kind = 'ack' or line is not null)
);

create index if not exists idx_chat_autopilot_line_message on chat_autopilot_line (message_id);
create index if not exists idx_chat_autopilot_line_session on chat_autopilot_line (session_id, said_at);
create index if not exists idx_chat_autopilot_line_said_at on chat_autopilot_line (said_at desc);
create index if not exists idx_chat_autopilot_line_ended_at on chat_autopilot_line (ended_at);
create index if not exists idx_chat_autopilot_line_running on chat_autopilot_line (said_at) where turn_end is null;
create index if not exists idx_chat_autopilot_line_told_in on chat_autopilot_line (told_in) where told_in is not null;
