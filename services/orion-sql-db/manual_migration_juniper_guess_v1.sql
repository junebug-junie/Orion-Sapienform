-- ORION-MIGRATION-REQUIRED-BY: orion-hub
-- Orion learns Juniper by guessing (docs/superpowers/specs/2026-12-29-orion-learns-juniper-by-guessing-design.md).
-- One row per card, made when Orion guesses, when Juniper corrects Orion, or when she takes an answer back.
-- Writer: orion-hub. Her answer itself stays in orion_ask; her words here are only `correction`.
-- Orion reads it through orion_scope.juniper_guess, a separate file: this auto-apply list takes no GRANT and no VIEW.
-- Rollback, in this order. Another order fails, or holds every GitHub write and every consult Hub sends to Claude:
--   1. the code: Hub and the harness governor go back to a version that does not read orion_scope.juniper_card_words;
--   2. the views: DROP VIEW orion_scope.juniper_guess, orion_scope.juniper_card_words;
--   3. the tables: DROP TABLE juniper_guess, juniper_taken_back_mark, juniper_taken_back_question, juniper_taken_back_key,
--      juniper_taken_back_ask_day;
--      (this erases the guesses and her corrections; and words she took back are then no longer kept off GitHub)
CREATE TABLE IF NOT EXISTS juniper_guess (
    ask_id text PRIMARY KEY,
    guess text,
    because text,
    rests_on text,
    written_at timestamptz,       -- when the run wrote it, by its own note
    made_at timestamptz,          -- when the card was made
    guess_route text,
    guess_model text,             -- the weights the run's own record names; empty = not certain which model made the guess
    guess_run_sec double precision,   -- how long that run took, and its steps, when its record says so. The stranger has no run:
    guess_run_steps integer,          -- so a win for Orion can come from the work, and not only from knowing her
    stranger_guess text,
    stranger_route text,
    stranger_model text,          -- the weights the gateway named in its reply
    stranger_sec double precision,    -- the one call that made the guess kept here, waiting for a GPU included
    stranger_missing_reason text,
    stranger_at timestamptz,
    left_is text CHECK (left_is IN ('orion', 'stranger')),
    pick text CHECK (pick IN ('orion', 'stranger', 'both', 'neither', 'skip')),
    picked_at timestamptz,
    -- Had Orion's guess been in something she could read before her tap? Copied words only. Set when she taps one of the two.
    seen_before_tap text CHECK (seen_before_tap IN ('yes', 'no', 'not_checked')),
    seen_sources jsonb,           -- how many texts of each kind that check read. Counts, no words
    seen_tried_at timestamptz,    -- the last time that check was tried and could not be made
    tap_removed boolean NOT NULL DEFAULT false,   -- "Forget this" took a tap on one of the two away with the rest. Not which one.
    took text,
    took_voice text NOT NULL DEFAULT 'orion_thought' CHECK (took_voice = 'orion_thought'),
    took_run_id text,
    took_at timestamptz,
    correction text,
    corrected_at timestamptz,
    earlier_corrections text[] NOT NULL DEFAULT '{}',   -- the ones a later correction replaced; only the privacy filter reads them
    news_run_id text,
    news_claimed_at timestamptz,
    news_shown_at timestamptz,
    forgotten_at timestamptz,
    CONSTRAINT juniper_guess_forgotten_chk CHECK (
        forgotten_at IS NULL OR (guess IS NULL AND because IS NULL AND rests_on IS NULL AND stranger_guess IS NULL
                                 AND took IS NULL AND correction IS NULL AND earlier_corrections = '{}'
                                 AND pick IS NULL AND picked_at IS NULL))
);

-- One-way marks of what she took back with "Forget this", for the privacy filter (orion/memory/mesh_edge.py). A mark is SHA-256
-- over the key and the SHA-256 of one run of her words. No column says which card it came from, or when. (A database admin could still
-- match the rows' internal transaction number with the card's own row, until one of them is rewritten.)
CREATE TABLE IF NOT EXISTS juniper_taken_back_mark (
    mark bytea PRIMARY KEY CHECK (octet_length(mark) = 32)
);
-- One row, made by the first Forget. The key is drawn in here from the server's strong random source and is never sent out.
-- Without it every mark is useless, and the filter then holds every write.
CREATE TABLE IF NOT EXISTS juniper_taken_back_key (
    only_one boolean PRIMARY KEY DEFAULT true CHECK (only_one),
    key bytea NOT NULL DEFAULT sha256(uuid_send(gen_random_uuid()) || uuid_send(gen_random_uuid())) CHECK (octet_length(key) = 32)
);
-- One-way marks of the questions she took back, so Hub does not ask one again. A mark is over ALL the words of the question together,
-- or all but one, never over one word alone. Read by Hub only (services/orion-hub/scripts/taken_back.py).
CREATE TABLE IF NOT EXISTS juniper_taken_back_question (
    mark bytea PRIMARY KEY CHECK (octet_length(mark) = 32)
);
-- How often the marks were asked, by day (UTC). Counts only. The daily limit is read from here, so a restart of Hub does not reset it.
CREATE TABLE IF NOT EXISTS juniper_taken_back_ask_day (
    day date NOT NULL,
    caller text NOT NULL,          -- 'hub': Hub's own checks. 'docker': the harness governor, or another container on the same machine
    asks integer NOT NULL DEFAULT 0,
    runs bigint NOT NULL DEFAULT 0,        -- runs of 6, 7 or 8 words in the texts asked about
    held integer NOT NULL DEFAULT 0,
    refused integer NOT NULL DEFAULT 0,    -- asked past the daily limit, and not answered
    PRIMARY KEY (day, caller)
);
