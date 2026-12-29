-- ORION-MIGRATION-REQUIRED-BY: orion-hub
-- Orion learns Juniper by guessing (docs/superpowers/specs/2026-12-29-orion-learns-juniper-by-guessing-design.md).
-- One row per card, made when Orion guesses, when Juniper corrects Orion, or when she takes an answer back.
-- Writer: orion-hub. Her answer itself stays in orion_ask; her words here are only `correction`.
-- Orion reads it through orion_scope.juniper_guess, a separate file: this auto-apply list takes no GRANT and no VIEW.
-- Rollback, in this order. Another order fails, or holds every GitHub write and every consult Hub sends to Claude:
--   1. the code: Hub and the harness governor go back to a version that does not read orion_scope.juniper_card_words;
--   2. the views: DROP VIEW orion_scope.juniper_guess, orion_scope.juniper_card_words;
--   3. the table: DROP TABLE juniper_guess;   (this erases the guesses and her corrections)
CREATE TABLE IF NOT EXISTS juniper_guess (
    ask_id text PRIMARY KEY,
    guess text,
    because text,
    rests_on text,
    made_at timestamptz,
    stranger_guess text,
    stranger_route text,
    stranger_missing_reason text,
    stranger_at timestamptz,
    left_is text CHECK (left_is IN ('orion', 'stranger')),
    pick text CHECK (pick IN ('orion', 'stranger', 'both', 'neither', 'skip')),
    picked_at timestamptz,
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
                                 AND took IS NULL AND correction IS NULL AND earlier_corrections = '{}'))
);
