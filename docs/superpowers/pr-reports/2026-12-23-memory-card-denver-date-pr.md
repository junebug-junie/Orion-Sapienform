## Why this exists

When Orion asks Juniper about a memory from an evening chat, the card names the next day. The day was printed in UTC, and Denver is six or seven hours behind. Of the 220 memories asked about so far, 94 (43%) were asked with the wrong day.

## The broader arc

This is Patch 0 of the event graph design (`docs/superpowers/specs/2026-12-22-event-graph-memory-design.md`). That design gives each memory the event it was part of. This fix stands alone and does not wait for the rest.

## What came before

- PR #5735 merged the design on 2026-12-23. It found this bug and listed the fix as its first patch.
- The memory cards were built on 2026-10-06 (`docs/superpowers/pr-reports/2026-10-06-memory-confirmation-loop-pr.md`). The date has been in UTC since then.

## Related tickets

No ticket was filed for this. It was found while writing the design in PR #5735.

## What this changes

A card names the day Juniper lived. A chat at 7:47 PM on December 16 now says "on Dec 16", not "on Dec 17". The small "Asked" line under every "Orion is asking" card now shows a Denver time, such as "Dec 16, 7:48 PM MST", instead of a raw UTC timestamp.

## What this does not do

- Cards that are already open keep their old text until they are answered or expire, at most 7 days.
- It changes no stored memory and no stored time.
- It is not verified on the running system. That needs a deploy.

## Summary

- `render_question` prints the day in the timezone the memory service already uses for its daily limit.
- The Hub formats the "Asked" time in one place, which all five card types use.
- The setting's description now says it also decides the day on the card.

## Outcome moved

The day on a memory card matches the day of the chat.

## Current architecture

`open_cards` in `orion/memory/episode/confirmation.py` writes the question text when a card is opened. It had the timezone, but used it only for the daily limit. The Hub printed `created_at` as it came.

## Architecture touched

The memory confirmation loop in orion-memory-consolidation, and the "Orion is asking" panel in the Hub.

## Files changed

- `orion/memory/episode/confirmation.py`: prints the local day.
- `orion/memory/episode/tests/test_confirmation.py`, `test_confirmation_pg.py`: winter, summer, and the stored card.
- `services/orion-hub/static/js/vision-asks.js`, `vision-asks.test.js`: the "Asked" time.
- `services/orion-memory-consolidation/README.md`, `.env_example`, `app/settings.py`: what the setting does.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: the day in the question text of new cards; the "Asked" line in the Hub.
- Compatibility notes: the two services can be deployed in either order.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: comment only
- local `.env` synced: nothing to sync, `--check` exits 0
- skipped keys requiring operator action: none

## Tests run

```text
pytest orion/memory/episode/tests services/orion-memory-consolidation/{tests,evals} (throwaway postgres:16)  951 passed, 4 skipped
  before the "Asked" line and the comment edits; after them, the two confirmation test files: 105 passed
pytest services/orion-hub/tests/test_ask_routes.py test_orion_is_asking_browser_smoke.py                      80 passed, 2 skipped
node --test services/orion-hub/static/js/vision-asks.test.js                                                 43 passed
Without the fix, the new date tests fail.
```

## Evals run

```text
None. The change is date arithmetic, and the tests cover it.
```

## Docker/build/smoke checks

```text
Images not built. The running memory service has timezone data and converts the test time correctly.
```

## Review findings fixed

The reviewer worked by hand, because the code review skill was not available to it.

- Finding: the same card still showed a raw UTC time under the question.
  - Fix: formatted in Denver time, in one helper.
  - Evidence: `vision-asks.test.js`, winter and summer cases.
- Finding: the setting's description only mentioned the daily limit.
  - Fix: updated in the three places that describe it.
- Finding: open cards keep the old day.
  - Fix: none. Said above. Rewriting them would be a production write.

## Orion's review

- The Hub's "Asked" line uses Denver by name, as the rest of the Hub does. It now also prints the zone. If `MEMORY_CONFIRMATION_TZ` ever changes, the two can differ, and the label shows it.
- The count, as `orion_readonly` on 2026-12-23 (220 asked, 94 on another UTC day):

```sql
SELECT count(*) AS asked, count(*) FILTER (WHERE (coalesce(occurred_at, created_at) AT TIME ZONE 'UTC')::date <> (coalesce(occurred_at, created_at) AT TIME ZONE 'America/Denver')::date) AS utc_day_differs FROM episode_memory WHERE confirmation_loop_id IS NOT NULL
```

  It counts the memories the old code got wrong. It cannot prove the fix, because the printed text is in `orion_ask`, which that role cannot read.

## Restart required

Both need Juniper's yes. Run from the primary checkout after the merge and pull.

```bash
scripts/safe_docker_build.sh orion-memory-consolidation up -d --build
scripts/safe_docker_build.sh orion-hub up -d --build
```

## Risks / concerns

- Severity: low
- Concern: a memory stored as a bare date at midnight UTC would move back a day.
- Mitigation: the writer reads a bare date as Denver time. In live data, 1 of 1,822 chat memories falls exactly on midnight UTC.

## PR link

See the pull request for this branch.
