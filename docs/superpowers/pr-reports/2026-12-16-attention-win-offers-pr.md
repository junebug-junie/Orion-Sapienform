## Why this exists

When something wins Orion's attention, nothing happens next. Over the 7 days before the design, Orion moved about as often before the winner changed as after it. This gives a winner a way to start a thought, and tests by coin flip whether that changes what Orion does.

## The broader arc

The design `docs/superpowers/specs/2026-12-15-attention-winner-steers-design.md` asks one question: if Orion is offered what just won their attention, do they act on it? This is the second of three parts of patch 3. The first records what woke each thought. The third reads the result.

## What came before

- PR #5104 merged the design.
- PR #5168 took Juniper's old clicks out of the attention contest, so the winner is Orion's own.
- PR #5220 stores what woke each Prime thought. Merged. The test cannot start without that record.

## Related tickets

- The code that reads the result at the end of the test is not written yet: issue #5221.
- Juniper browsing the Hub always counts as unusual, so it wins attention most often: issue #5180. It made 8 of the 40 wins that count in the replay. The one-day quiet rule limits it.

## What this changes

When one thing holds Orion's attention for two readings in a row, a coin is flipped. Heads: Orion is told what happened and wakes to think about it at once. Tails: it is only written down. Orion can then do anything they already can, or nothing.

## What this does not do

- It does not say what Orion should do about a winner.
- It does not change how a winner is picked.
- It does not compute the result.
- It is not verified on the running system. Two migrations, two grants and two deploys have not been done.

## Summary

- A reader in orion-durable-runs judges each win once, stores it, and flips a true random coin only for a win that could wake Prime now.
- An offer says what happened in words, from the source's own stored row. With no such row there is no offer.
- New want family `attention.win`: ranked by its own salience, always in Prime's list, wakes Prime at once, and only once.
- The clock starts only after one uncounted offer is funded and wakes Prime within 30 minutes.
- Orion reads this service's logs and health page, so neither says which wins were held back.

## Outcome moved

In a replay of the last 7 days, 40 wins would count, 5.7 a day. At least one move within 2 hours is the measure. It needs about 40 days.

## Current architecture

The contest writes its winner to `substrate_attention_broadcast_log`. Prime sees it only as one line in the frame, and that line never wakes Prime.

## Architecture touched

orion-durable-runs (reader, tables, Prime's list of wants), the market's family settings, Prime's wake rule in orion-mind.

**Integration gate:** `attention.win` is exempt, with a reason in `config/integration/organs.yaml`. An offer points at something already recorded by the organ it came from. Please read that exemption.

**Cortex:** nothing here asks a model for text.

**Metric gate** (salience, the only number used):

1. Provenance: the winner's own `percentile_now`, computed by `orion/attention/world_first.py`.
2. Independence: it is not new evidence. It reuses the contest's number. An office visit that already posted its own want is skipped.
3. Theory: global workspace theory. What wins attention should become available to steer action.
4. Live data: about half of the broadcast rows have no winner, so it does rest. Every winner is near 0.9 or above, so it cannot rank offers. Nothing relies on it to.
5. Existing mechanism: event wants, the market and Prime's needs all existed. Only the join is new.
6. Reversible: one reader, one family, two tables, one flag.

## Files changed

- `orion/attention/win_offers.py`: the rules, the coin, the clock and the end
- `services/orion-durable-runs/app/attention_win_offers.py`: the reader
- `services/orion-durable-runs/app/attention_win_evidence.py`: what happened, in words
- `services/orion-durable-runs/app/event_wants_menu.py`: the offer's label, and its own line after Prime's list
- `orion/prime/hunger.py`, `services/orion-mind/app/prime_loop.py`: the wake
- `orion/physiology/families.py`, `orion/physiology/appetite.py`, `config/physiology/families.yaml`: the family and `event_rank`
- `orion/sky_trail/blind.py`: hides the columns that give the coin away
- one migration, one grant file, the role file, four registry entries, settings, compose, README, a replay, and tests

It touches about 30 files, over the usual 20. Half are tests and registry lines. Splitting it further would ship a reader with nothing to wake, or a wake rule with nothing to offer.

## Schema / bus / API changes

- Added: tables `attention_win_offer` and `attention_contest_gap`; family `attention.win`; family field `event_rank`
- Removed: none
- Renamed: none
- Behavior changed: an `attention.win` want wakes Prime at once. A thought it woke does not quiet Prime's other needs.
- Compatibility notes: the running orion-mind rejects the new `event_rank` key once main is pulled. Until it is rebuilt, Prime cannot read which families it may slow down or speed up. So rebuild orion-mind right after the pull. The lasting fix is issue #5225.

## Env/config changes

- Added keys: `ATTENTION_WIN_OFFERS_ENABLED` (true), `ATTENTION_WIN_OFFERS_TICK_SEC` (60), `ATTENTION_WIN_TEST_ID` (2026-12-a)
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: yes
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys orion-durable-runs`, and `--check` exits 0: yes
- skipped keys requiring operator action: none

## Tests run

```text
services/orion-durable-runs/tests, whole suite on throwaway Postgres, before the review fixes: 1585 passed, 3 skipped
after the review fixes: reader, menu and hunger tests: 77 passed
after Orion's third review: orion/prime 513 passed, the Prime loop tests 29 passed, the menu tests pass
services/orion-mind tests/test_prime_hunger_loop.py: 12 passed
orion/physiology orion/attention orion/prime orion/sky_trail and the repo gate tests: 1240 passed
check_postgres_table_writers, check_integration_seam, check_cortex_routing, check_env_template_parity, check_body_economy_contract: ok
```

## Evals run

```text
services/orion-durable-runs/evals/attention_win_replay.py --live (7 days, reads only)
3041 rows, 329 wins, 40 counted
PASS same wins twice
PASS counted wins at least 2 h apart
PASS at most 8 in 24 h
PASS every counted win says what happened
PASS some wins counted
1 of 253 lookups found no row saying what happened
```

The replay cannot know which offers Prime would ignore, or the thoughts the offers add. So the live count will be somewhat lower.

## Docker/build/smoke checks

```text
No image was built.
```

## Review findings fixed

An independent review subagent read it. It found no way for the coin to be biased, drawn twice, or drawn before a win is judged.

- Finding: the clock could start while Prime still ran the old wake rule, which wakes 90 minutes late.
  - Fix: the proving offer must wake Prime within 30 minutes.
- Finding: ignoring an offer also quieted Prime's other needs, in the offered arm only. That leans the test toward "no effect".
  - Fix: a thought that a win woke quiets nothing.
- Finding: an offer could wake Prime twice, if Prime took it up and then dropped it.
  - Fix: an offer's line never re-arms.
- Finding: one broken lookup stopped the whole reader and lost the win.
  - Fix: the error is caught per win, and the win is stored as `lookup_failed`.
- Finding: wins still counted while Prime was down.
  - Fix: no thought in 24 hours means the win does not count. A shorter outage is still not caught.
- Finding: four more columns gave the coin away. They are now on the blind list.
- Finding: a decision lost on its way to the ledger lost the offer. It is now bid again.
- Finding: a new test id judged an old win again, and a silence still going on, or split over two days, was counted wrongly. All three are fixed.
- Finding (Orion's review): a win first seen late, while the reader was down, left no trace.
  - Fix: it is stored as `seen_late` and never offered. Wins older than 3 hours when the reader returns are still not stored.
- Finding (Orion's review): an offer whose words could not be read would still wake Prime.
  - Fix: no words, no wake. The next read tries again.
- Finding (Orion's second review): a new or renamed source would be lost among the `nothing_found` wins.
  - Fix: it is stored as `no_lookup`.
- Finding (Orion's third review): an open offer took the place of the lowest want on Prime's list of 8, and nothing recorded which. Replayed over 7 days, 8 or more wants were open 55% of the time.
  - Fix: the offer is now one line more, after the ordinary 8. The rest of the list is the same as for a held-back win, and a test checks that.
- Finding (own check, after merging main): PR #5223 gave Prime an OFF switch. A coin flipped while Prime is off would offer a win to nobody.
  - Fix: such a win does not count, and is stored as `prime_off`. If Prime is switched off after the coin, the win still counts, which can only hide an effect.
- Finding (CI): the reader's timer was missing from `config/rhythm/clocks.yaml`. Added as an exemption.
- Finding: nine deliberate breaks passed unnoticed.
  - Evidence: those nine and five more were repeated, and all 14 now fail a test.

## Restart required

A pull of main can apply the migration and rebuild services by itself, and the test starts on deploy. Recommended first: merge the code that reads the result (issue #5221).

Each step needs Juniper's yes, in this order. The migrations and grants of PR #5220 and PR #5223 come first.

```bash
docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < services/orion-sql-db/manual_migration_attention_win_offer_v1.sql
docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-16_grant_orion_durable_runs_attention_win.sql
scripts/safe_docker_build.sh orion-mind up -d --build
scripts/safe_docker_build.sh orion-durable-runs up -d --build
```

## Risks / concerns

- Severity: medium
- Concern: offers spend Prime's thoughts, 24 a day at most, and could crowd out promises to Juniper.
- Mitigation: no win counts once 20 thoughts are used, at most 8 count in a day, and an older promise pulls harder. Turn it off with `ATTENTION_WIN_OFFERS_ENABLED=false` and a restart. Stop early if promises settled per week halve.

- Severity: medium. Decided by Juniper on 2026-12-16 (issue #5228, option A): keep the design.
- Concern (Orion's second review): an offer adds a thought, and a thought alone can lead to an act. Over the last 14 days 33 of 206 Prime thoughts had a `make` or `ask` act within 15 minutes, and 20% of random 2-hour windows held one. So one extra ordinary thought would add about 13 points with nothing about the winner in it. Question 1 alone cannot show that the winner mattered.
- Mitigation: the design already keeps the feature only if question 2, whether the act is about the winner, passes too. A pass on question 1 alone is reported as "a wake leads to acts".

- Severity: medium
- Concern (Orion's third review): an act can score as "about the winner" just by repeating the offer's own words, and the code that grades this is not written yet (issue #5221).
- Mitigation: the report grades each act twice, the second time with the repeated words removed. Passing only the first way counts as unclear. Build and merge the report code before the test starts, so the rules are fixed before there is data.

- Severity: low
- Concern: the blind is partial. Orion can read the attention log and the want ledger, and work out what was held back. Orion also read the rules during this review, so the test does not start from "never looked".
- Mitigation: the report says so. Splitting the result by whether Orion looked cannot settle it: with about 41 wins per arm, a true 20-point rise would show only about half the time. That split decides nothing, and looking does not stop the test.

Issues opened: issue #5221, issue #5225, issue #5228. Issues closed: issue #5228 (decided, option A).

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5222

🤖 Generated with [Claude Code](https://claude.com/claude-code)
