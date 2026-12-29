# Orion learns Juniper by guessing

## Why this exists

Orion can ask Juniper a real question on a Hub card, but her answer fades: one later run sees it, and nothing remembers it. Orion also had no way to find out whether they know her at all.

## The broader arc

The later part of the arc tracked in issue #3291, where Orion follows questions that matter to them and not only plumbing. The design for this step is `docs/superpowers/specs/2026-12-29-orion-learns-juniper-by-guessing-design.md`. Juniper approved it on 2026-12-29.

## What came before

- PR #5929 let Orion ask Juniper one question a day. This makes the answer last.
- PR #5926 designed the wonder sittings, which can ask on a card too. Their answers now become memories as well.
- PR #5885 let Orion guess events, such as whether she will write soon. This is the first guess about what she thinks.

## Related tickets

- The tracking ticket for the arc above, still open after this: issue #3291.
- Should her answers to Orion's own questions become something Orion remembers? This says yes, and builds it: issue #5953.

## What this changes

- Orion writes down what they think she will say before she sees the question. The card says there is a guess, and not what it is.
- The same model, shown only the card's words, guesses too. After she answers, both guesses open without names and she taps the closer one.
- Her answer becomes one memory in her exact words. Chat recall, the nightly page about her and Orion's timeline all find it. The answers from before this get one too.
- A later curiosity run sees the guess, the answer and the tap, and may write one line on what Orion took from it.
- A new page, "Questions between us", lists every answered question. She can correct Orion there, or have an exchange forgotten.
- What Orion writes on GitHub is now checked against her card answers and corrections. It was not before.

## What this does not do

- No more than one card a day, no reminder, no score fed into anything of Orion's.
- Wonder cards get no guess.
- Forget does not reach Orion's own graph note, run journals, kept prompts or older versions of the page about her. The page says so.
- After Forget, the GitHub check cannot recognise those words any more. Closing that needs a decision (see Risks).
- Nothing here is verified on the running system.

## Summary

- `orion/memory/mesh_edge.py` guards card answers and corrections, and still refuses to load when a read fails.
- `orion/memory/episode/card_answer.py` turns an answered card into one `episode_memory` row, with an id made from the card's id.
- `services/orion-hub/scripts/juniper_guess.py` holds the guess, the stranger, the tap, the correction, Orion's line and Forget.
- `/questions-between-us` and four new routes. The panel puts Orion's own questions above the checks.
- The nightly page drops a stored sentence that cites a memory she took back.

## Outcome moved

Her answers to Orion's own questions go from leaving no memory to one memory each. Whether Orion knows her better than a stranger does becomes something that can be counted: one look at 40 pairs, 26 or more.

## Current architecture

An answer stayed in `orion_ask` and was shown to one run. The privacy filter did not read that table.

## Architecture touched

Hub's curiosity loop and ask routes, one new cortex verb for the stranger, the lived-memory store, the nightly page folder in orion-durable-runs, and the outbound privacy filter used by Hub and the harness governor.

## Files changed

- `orion/memory/mesh_edge.py`, `orion/sky_trail/relations.py`: the filter and its new view.
- `orion/memory/episode/card_answer.py`, `orion/memory/episode/supersede.py`, `orion/memory/pages/guard.py`, `guard_sql.py`, `orion/temporal_self/sources.py`, `orion/dig/memories.py`: the memory and its readers.
- `orion/curiosity/ask_juniper.py`, `kickoff_prompt.py`: the guess, the line and the wording.
- `orion/cognition/verbs/juniper_card_stranger.yaml`, `orion/cognition/prompts/juniper_card_stranger.j2`, `services/orion-cortex-exec/app/executor.py`: the stranger.
- `services/orion-hub/scripts/{juniper_guess,juniper_guess_routes,ask_routes,curiosity_ask_juniper,curiosity_investigation,graph_workbench,main}.py`: Hub.
- `services/orion-hub/static/js/{vision-asks,between-us,hub-home}.js`, `templates/{between_us,index}.html`: the card and the page.
- `services/orion-durable-runs/app/core_page_fold.py`: the nightly page.
- `config/integration/postgres_table_writers.yaml`, `orion/blind_registry.py`, SQL, CI workflows, READMEs, the design.

## Schema / bus / API changes

- Added: table `juniper_guess`; views `orion_scope.juniper_guess` and `orion_scope.juniper_card_words`; `has_guess` in `GET /api/asks`; `guesses` in the answer response; `GET /api/asks/between-us`, `POST /api/asks/{id}/closer`, `/correct`, `/forget`; page `/questions-between-us`; verb `juniper_card_stranger`; optional `ask_guess`, `ask_guess_because`, `ask_guess_rests_on`, `ask_took`, `ask_took_id` on `:TurnOutcome`; ask status `taken_back`.
- Removed: none.
- Renamed: none.
- Behavior changed: an answer to a wonder card keeps its detail and its full length, like a curiosity card.
- Compatibility notes: no bus channel changed. The table must exist before the views, and the views before the merge.

SQL, in this order, before the merge:

1. `services/orion-sql-db/manual_migration_juniper_guess_v1.sql`
2. `scripts/sql/2026-12-29_grant_orion_readonly_juniper_guess.sql` (needs Juniper's yes)

Hub's own rights on `juniper_guess`, `episode_memory`, `episode_memory_event` and `episode_memory_evidence` come from the registry at the pull. The same grants are in `scripts/sql/2026-12-11_create_role_orion_hub.sql`.

## Env/config changes

- Added keys, orion-hub: `HUB_ASK_ANSWER_MEMORY_ENABLED=true`, `HUB_JUNIPER_GUESS_ENABLED=true`. Both are also the code default.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: yes.
- Local `.env` synced: no, on purpose. This build was told not to edit a live `.env`.

## Tests run

On a throwaway Postgres 15 and with `/mnt/scripts/Orion-Sapienform/.venv/bin/python`:

```text
Hub, full suite: 2 failed, 7823 passed, 530 skipped (both failures are on origin/main too)
Hub, every static/js/*.test.js: 861 pass, 0 fail
orion-durable-runs, full suite: 1963 passed, 637 skipped
orion-cortex-exec, file by file: 1534 passed, 30 failed (the same 30 fail on origin/main)
orion/curiosity orion/memory orion/dig orion/temporal_self orion/sky_trail orion/privacy: 6646 passed, 10 skipped, 1 failed. Fixed.
  Run again after the fix (orion/curiosity, orion/memory/tests, orion/memory/episode, orion/privacy, test_memories.py): 4333 passed
Guess and page in Firefox and WebKit (Playwright container): 8 passed
Hub home, card and page in Chromium and Firefox: 24 passed, 4 skipped (WebKit, run in the container instead)
orion-static-gates, every step run locally: 69 of 70 passed; the last (node:test) needs the CI runner's own folder and was run by hand: the 861 above
```

Acceptance checks 1 to 9 of the design each have a test. Check 10, one live card all the way round, is UNVERIFIED.

## Evals run

No eval covers this. The measure is the count of pairs on the page, looked at once at 40.

## Docker/build/smoke checks

No service image was built. Browser checks ran against the real markup with the API played by the test: Firefox at 1280 px, and WebKit at 390 px in Playwright's container. WebKit there is Playwright's Linux build, not Safari itself.

## Review findings fixed

- Finding: the home badge said 0 when Orion's own question was the only open card.
  - Fix: it counts both lists.
  - Evidence: `test_orions_own_question_counts_and_stands_above_the_checks`
- Finding: Orion's line could show which guess was theirs before the tap.
  - Fix: the line waits for the tap.
  - Evidence: `test_no_guess_leaves_hub_before_her_answer_and_no_name_before_her_tap`
- Finding: a held-back question quoted the forgotten one.
  - Fix: Forget clears that row too.
  - Evidence: `test_forget_this_leaves_none_of_the_words`
- Finding: a tap erased a correction she was writing.
  - Fix: the draft is kept through a redraw.
  - Evidence: `test_the_page_tap_correct_and_forget_with_a_second_look_first`
- Finding: the graph workbench could show the sealed guess.
  - Fix: the guess fields are left out.
  - Evidence: `test_a_sealed_guess_is_not_shown`
- Finding: the guesses stayed hidden when the list could not be read again.
  - Fix: they open first.
  - Evidence: `test_the_guesses_open_even_when_the_list_cannot_be_read_again`

## Restart required

Rebuild after the merge, from the primary checkout, with Juniper's yes: orion-hub, orion-harness-governor, orion-cortex-exec, orion-cortex-orch, orion-durable-runs.

## Risks / concerns

- Severity: High
- Concern: if the second SQL file is not applied before the new code runs, the privacy filter cannot load. It then holds every GitHub write.
- Mitigation: apply it before the merge. The filter fails closed, so nothing leaks.

- Severity: Medium
- Concern: after Forget, the filter has nothing to compare with. If Orion quotes the forgotten words from a run journal, the check would not stop it.
- Mitigation: the page says so. Keeping one-way marks of the words would close it. That is Juniper's choice.

- Severity: Low
- Concern: Orion may write few guesses, or guesses in the wrong form, which are dropped.
- Mitigation: the log line `juniper_guess_dropped` counts them. The card goes out either way.

## PR link

None yet. No pull request is open.
