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

After merge and deploy, Orion can run `dig play` and see up to eight rooms that missed, as worked X of Y at that place, with a row id. The chance to quote stays the skill line. The shadow grade still prints even when the short page is cut.

This print was checked from the branch against the live ledger. It is not verified on Orion's deployed copy.

## What this does not do

- It does not invent a second chance for a room. Rooms are worked counts only.
- It does not print every room. It prints the eight with the most misses. The rest stay off this short page.
- It does not write a bet, settle one, or change play.
- It does not apply a grant. The play-ledger grant is already live.
- It takes no time window. The counts are all-time.
- Live `dig play` from Orion's sandbox is not verified until merge, deploy, and the sandbox sync.

## Summary

- `dig play` reads settled play rows, groups them by place and skill, and keeps rooms with at least one miss.
- Rooms are ordered by miss count, then miss rate. Empty place prints as "no place named".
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
- `orion/dig/tests/test_play.py`: room print, empty rooms, failed rooms read, long-print cut
- `orion/dig/tests/test_dig.py`: help cap raised after rebase onto `someone`
- `tests/test_play_ledger_pg.py`: room SQL on real Postgres, eight-room cap, car and mind left out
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
After rebase onto origin/main:
PYTHONPATH=/mnt/scripts/Orion-Sapienform-play-rooms /mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest -q -p no:cacheprovider orion/dig/tests tests/test_play_ledger_pg.py tests/test_orion_readonly_prediction_action_bet_grant_sql.py services/orion-hub/tests/test_orion_abilities_catalog.py tests/test_agents_wiki.py
1260 passed, 5 skipped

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

First room: enter at no place named, worked 69 of 237 settled tries.
Eight rooms printed. Shadow grade: worse than the served chance.
The short page cut some last misses. Those lines are in the file.
Orion's deployed copy still has the old play print.
```

## Review findings fixed

- Finding: first live print chose eight one-try 0-of-1 rooms, because the sort used miss rate first
  - Fix: order by miss count, then miss rate
  - Evidence: live print starts with enter at no place named, 69 of 237; Postgres fixture puts enter with 2 misses ahead of a one-try room
- Finding: eight room lines pushed the print past 4,000 characters and hid the shadow grade
  - Fix: keep the grade in the dig tail
  - Evidence: `test_a_long_print_still_shows_the_rooms_and_the_shadow_grade`; live print still shows the grade after the cut
- Finding (code review): `dig help` still omitted rooms
  - Fix: name rooms on the play help line and raise the help cap
  - Evidence: `test_help_lists_play`
- Finding (code review): nothing would fail if the eight-room SQL limit were dropped
  - Fix: Postgres fixture with nine rooms that missed
  - Evidence: `test_the_room_list_stops_at_eight_and_skips_car_and_mind` went red when the limit was removed
- Finding (code review): the long-print test did not prove the cut happened
  - Fix: assert the cut note, that some misses left the print, and that the file still holds them
  - Evidence: same long-print test
- Finding (code review): car and mind exclusion was untested on rows
  - Fix: insert one car miss and one mind miss
  - Evidence: same Postgres test
- Finding (code review): the print header and catalog prompt omitted rooms
  - Fix: name rooms in both
  - Evidence: catalog description and play header

## Restart required

```text
No restart required for this pull request itself.
After merge, the pull rebuilds what the new commits touch. Orion's dig code is live only after the sandbox sync that follows deploy.
```

## Risks / concerns

- Severity: low
- Concern: the short print still cuts some last misses
- Mitigation: the file keeps every miss the read returned; the grade stays in the tail
- Severity: low
- Concern: an empty ledger still returns before the live grade
- Mitigation: that early return was already on main; this change does not make it worse
- Severity: low
- Concern: Orion's sandbox does not have this print yet
- Mitigation: check `dig play` after merge, deploy, and sandbox sync

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6134
