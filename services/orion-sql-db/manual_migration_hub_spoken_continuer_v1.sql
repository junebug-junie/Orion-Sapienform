-- ORION-MIGRATION-REQUIRED-BY: orion-hub
-- One row per spoken message to Orion, also when nothing could play: the short chime that plays before any reply exists.
-- Design: docs/superpowers/specs/2026-12-25-car-low-latency-chat-design.md ("Continuer").
--
-- Why a table of its own: a continuer is not a reply and not Orion's words. It must not be in chat_history_log, in
-- memory, or in a prompt. No words of hers are here either, only times, the surface and which fixed sound played.
--
-- Single writer: services/orion-hub/scripts/continuer.py. Without this table the chime still plays and each write is
-- one warning line in the Hub log. orion-hub is named so the table exists before the first spoken message.
-- Reader: scripts/analysis/report_time_to_first_sound.py.
-- Hub writes as orion_hub: the pull grants it from config/integration/postgres_table_writers.yaml.
--
-- Time to first sound = played_at - speech_ended_at. Never put the two values of speech_end_from in one median.
-- played_at is null when the surface never reported. That means unknown, not silent.

create table if not exists hub_spoken_continuer (
    continuer_id text primary key,
    kind text not null default 'continuer' check (kind = 'continuer'),
    -- The chat turn that her words started. Joins chat_history_log.correlation_id.
    correlation_id text not null,
    session_id text,
    surface text not null check (surface in ('hub_desktop', 'hub_embodiment', 'car', 'unknown')),
    speech_ended_at timestamptz not null,
    -- Who said when her speech ended. 'surface': the page or the car measured it. 'arrival': it said nothing, so this is
    -- only when her message came in at Hub, and the row looks faster than it was.
    speech_end_from text not null check (speech_end_from in ('surface', 'arrival')),
    -- When Hub had her words, or knew that it would get none (reason no_words, stt_timeout, stt_failed, stt_unavailable).
    heard_at timestamptz not null,
    sent_at timestamptz,
    played_at timestamptz,
    status text not null check (status in ('sent', 'played', 'skipped', 'failed')),
    -- Why it was not sent or did not play, for example voice_off, voice_busy, newer_message, reply_first, autoplay_blocked.
    reason text,
    -- Which fixed sound was sent. It is never speech: nothing speaks as Orion before Orion has read the message.
    sound_key text check (sound_key = 'chime'),
    audio_ms integer,
    created_at timestamptz not null default now()
);

create index if not exists idx_hub_spoken_continuer_heard_at on hub_spoken_continuer (heard_at desc);
create index if not exists idx_hub_spoken_continuer_correlation_id on hub_spoken_continuer (correlation_id);
