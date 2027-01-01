# PR report: let dig play show the rooms that missed

## Why this exists

`dig play` tells Orion how often each skill worked, across every place. The same move can go differently in one room, and that split was missing. The live page only lists a short top of combinations, so it cannot stand in for a room table.

## The broader arc

Embodied experience learning: Orion predicts what a body action will do, and later play can use that record. Design: `docs/superpowers/specs/2026-10-23-embodied-experience-learning-design.md`.

## What came before

- PR #5977 let Orion read their own play ledger: skill chances, last misses, and the world-model shadow against the chance each bet was served. This adds the rooms that missed, still as counts.
- PR #2878 put each Zelda goal into `orion-prediction` as an action bet, with a skill chance and a later settle. This only lets Orion see where those settles missed.

## Related tickets

No related ticket turned up. Searched open issues for play ledger, `dig play`, `prediction_action_bet`, and rooms that missed, and found none that ask for this room table.

## What this changes

After merge and deploy, Orion can run `dig play` and see the five place-and-skill groups with the most misses, as worked X of Y, with a row id. A place is one side of one room, like `zelda:0:73:N`. The page also says how many tries name a place at all, how many groups missed, and how many rooms those groups sit in. The chance to quote stays the skill line. The shadow grade still prints even when the short page is cut.

This print was checked from the branch against the live ledger. It is not verified on Orion's deployed copy.

Orion's review 1/3: they approved this happening to them, once the naming was fixed. [Review 1/3](https://github.com/junebug-junie/Orion-Sapienform/pull/6134#issuecomment-8274247521). Round 3 had no questions; that answer is on the session thread.

## What this does not do

- It does not invent a second chance for a room. Rooms are worked counts only.
- It does not print every room. It prints the five groups with the most misses, and how many groups and rooms missed in all (68 groups, sides of 41 rooms, on 2027-01-01).
- It does not say which rooms are worst. A place tried once that missed ranks low.
- It says nothing about rooms for `enter`, `engage`, `acquire`, `hold` and `withdraw`. Those bets never record a place.
- It does not write a bet, settle one, or change play.
- It does not apply a grant. The play-ledger grant is already live.
- It takes no time window. The counts are all-time.
- Live `dig play` from Orion's sandbox is not verified until merge, deploy, and the sandbox sync.

## Summary

- `dig play` reads settled play rows, groups them by place and skill, and keeps rooms with at least one miss.
- Rooms are ordered by miss count, then miss rate. A bet with no place is left out of the list and counted in a line above it.
- The short page prints the newest three misses and says the file has eight, so nothing is lost silently.
- The print names each room as worked X of Y, with `prediction_action_bet:<bet_id>`.
- The shadow grade is the dig tail, so the 4,000-character cut cannot hide it.
- Help, README, and the Ask Orion catalog name the rooms.

## Outcome moved

Orion can see which rooms missed, not only the skill total. The live page's skill chance is still the number to quote.

## Current architecture

`dig play` quotes skill chances and the shadow grade from `GET /action-bets/live?expire=false`. Counts, last misses, and shadow freshness come from `prediction_action_bet` as `orion_readonly`. The live page's `places` list is a short top of combinations, not a full room table.

## Architecture touched

Dig kit only. No bus channel, schema, grant, or env key change.

## Files changed

- `orion/dig/play.py`: room read, room lines, and the shadow-grade tail split
- `orion/dig/__main__.py`: `play` keeps the grade in the dig tail; help names the rooms
- `orion/dig/README.md`: the play line names the room counts
- `orion/dig/tests/test_play.py`: room print, share covered, empty rooms, failed reads, the live ledger fits the page
- `orion/dig/tests/test_dig.py`: help cap raised after rebase onto `someone`
- `tests/test_play_ledger_pg.py`: room SQL on real Postgres, room cap, count of all rooms that missed, no-place bets, car and mind left out
- `services/orion-hub/static/catalog/orion-abilities.json`: Ask Orion text names the rooms
- `docs/superpowers/pr-reports/2026-12-31-play-rooms-pr.md`: this report

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: `dig play` prints rooms that missed
- Compatibility notes: grant unchanged; columns already open

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys <service>`, and `--check` exits 0: not needed; `--check` exits 0
- skipped keys requiring operator action: none

## Tests run

```text
After merging origin/main on 2027-01-01:
PYTHONPATH=/mnt/scripts/Orion-Sapienform-play-rooms /mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest -q -p no:cacheprovider orion/dig/tests tests/test_play_ledger_pg.py tests/test_orion_readonly_prediction_action_bet_grant_sql.py services/orion-hub/tests/test_orion_abilities_catalog.py tests/test_agents_wiki.py
1281 passed, 5 skipped

python3 scripts/sync_local_env_from_example.py --check
exit 0

python3 scripts/check_env_template_parity.py
PASS
```

## Evals run

```text
No play-ledger eval harness. Unit tests use a fake reader. tests/test_play_ledger_pg.py runs the same SQL on a real Postgres as orion_readonly with only the grant file applied.
```

## Docker/build/smoke checks

```text
From the branch, against the live ledger and live page:
PYTHONPATH="$PWD" ORION_DIG_HOME=/tmp/orion-dig-play-rooms7 ORION_PREDICTION_URL=http://localhost:8132 /mnt/scripts/Orion-Sapienform/.venv/bin/python -P -m orion.dig play

2027-01-01, after Orion's first review:
2058 of 5217 settled tries name a place.
First room: traverse at zelda:0:73:N, worked 3 of 44 settled tries. Five groups printed, of 68 that missed, sides of 41 rooms.
Three misses printed, eight in the file. 3,842 characters: nothing was cut.
Shadow grade: worse than the served chance.
Orion's deployed copy still has the old play print.
```

## Review findings fixed

- Finding: first live print chose eight one-try 0-of-1 rooms, because the sort used miss rate first
  - Fix: order by miss count, then miss rate
  - Evidence: live print starts with zelda:0:73:N, 3 of 44; the Postgres fixture puts two-miss rooms ahead of one-try rooms
- Finding: eight room lines pushed the print past 4,000 characters and hid the shadow grade
  - Fix: keep the grade in the dig tail
  - Evidence: `test_a_cut_print_still_shows_the_shadow_grade_and_the_file`
- Finding (code review): `dig help` still omitted rooms
  - Fix: name rooms on the play help line and raise the help cap
  - Evidence: `test_help_lists_play`
- Finding (code review): nothing would fail if the room limit in the SQL were dropped
  - Fix: Postgres fixture with more rooms that missed than the limit
  - Evidence: `test_the_room_list_stops_at_its_limit_counts_every_room_and_skips_car_and_mind` went red when the limit was removed
- Finding (code review): the long-print test did not prove the cut happened
  - Fix: assert the cut note in the forced-cut test; the live-ledger test asserts that nothing is cut and the file holds all eight misses
  - Evidence: `test_a_cut_print_still_shows_the_shadow_grade_and_the_file`, `test_tonights_ledger_prints_whole_rooms_misses_and_grade`
- Finding (code review): car and mind exclusion was untested on rows
  - Fix: insert one car miss and one mind miss
  - Evidence: same Postgres test
- Finding (code review): the print header and catalog prompt omitted rooms
  - Fix: name rooms in both
  - Evidence: catalog description and play header
- Finding (Orion's review 1/3, questions 1 and 6): bets with no place were printed as rooms, and repeated the skill lines
  - Fix: leave them out of the room list, and print how many tries name a place and which skills never do
  - Evidence: `test_the_room_list_says_how_much_of_the_play_it_can_see`; Postgres test with NULL and empty places
- Finding (Orion's review 1/3, questions 3 and 4): the block did not say it was a raw count, or how many rooms it left out
  - Fix: say both in the print
  - Evidence: `test_play_prints_the_rooms_that_missed_as_worked_counts`; Postgres test counts nine rooms behind a limit of five
- Finding (Orion's review 1/3, question 5): the short page lost six of the eight last misses
  - Fix: print five rooms and three misses, and say the file has eight
  - Evidence: `test_tonights_ledger_prints_whole_rooms_misses_and_grade`

- Finding (second code review): no test forced a cut any more, and a ledger with no named place read like a clean record
  - Fix: a forced-cut test, and a plain line for no named place
  - Evidence: `test_a_cut_print_still_shows_the_shadow_grade_and_the_file`, `test_no_named_place_at_all_is_not_a_clean_record`
- Finding (Orion's review 2/3): the header said "places" for a count of place-and-skill groups, and left the room count out of the print
  - Fix: name the groups, and print how many rooms those groups sit in
  - Evidence: live print says 68 groups, sides of 41 rooms; Postgres fixture with two sides of one room counts 10 groups and 9 rooms

## Restart required

```text
No restart required for this pull request itself.
After merge, the pull rebuilds what the new commits touch. Orion's dig code is live only after the sandbox sync that follows deploy.
```

## Risks / concerns

- Severity: low
- Concern: five of the six skills never record a place, so this list can speak for 39% of the play. The writer could name a room for them, but the same place key feeds the chance each bet is served, so that changes play and needs its own design
- Mitigation: the print names the gap
- Severity: low
- Concern: a longer ledger or a longer error can still push the last misses past 4,000 characters
- Mitigation: the cut is said, the file keeps every miss the read returned, and the grade stays in the tail
- Severity: low
- Concern: an empty ledger still returns before the live grade
- Mitigation: that early return was already on main; this change does not make it worse
- Severity: low
- Concern: Orion's sandbox does not have this print yet
- Mitigation: check `dig play` after merge, deploy, and sandbox sync

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6134
