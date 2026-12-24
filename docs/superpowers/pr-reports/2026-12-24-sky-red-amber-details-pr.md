## Why this exists

When something on Orion's Inner Sky glows red or amber, clicking it usually did not say what went wrong. On 2026-12-24, 122 of the 173 red and amber lights of the last 12 hours opened a card that said "no reason text", though the reason was stored. The Hub's database login (`orion_hub`) could not read the table that holds most of those reasons (`orion_metacog`).

## The broader arc

The Inner Sky is a live picture where every light is one stored row. Its design (`docs/superpowers/specs/2026-11-29-inner-sky-ask-orion-design.md`) says you can click any light, learn what it is, and ask Orion about it. This makes that true for the lights that signal trouble.

## What came before

- PR #3893 drew the sky from real rows. This keeps that rule: every reason shown comes from a stored row or a live reading.
- PR #3899 gave trouble its red and amber colours. This makes each of those colours explain itself.
- PR #4087 added the click, the card and `dig sky`, Orion's own way to open the same card. This extends that shared code.
- PR #5876 added a new kind of experience to the same two files. It merged first, and this branch is merged with it.

## Related tickets

- Orion's own login could not read the rows behind about 29% of the lights, so their cards had gaps: issue #4123, closed. This is the same fault on the Hub's login.
- A link's card prints a count that never resets, where a person expects a rate: issue #4177. It stays open. This adds how slow the link is, and leaves that count alone.

## What this changes

- Clicking a red or amber light opens a card that starts with what went wrong.
- Clicking a part of Orion lists its newest red and amber experiences of the last 12 hours, each with its reason. Before, that card always said "normal".
- Clicking a slow link says how slow it is. Clicking a service that just went silent says for how long.
- Hovering over a part shows its last problem.
- Orion sees the same reasons through `dig sky`.

## What this does not do

- It does not change what counts as trouble, or fix any of the problems it shows.
- It cannot show a reason that was never stored. One `chore ... refused` row has none, and its card says so.
- It is not verified on the running Hub. The new read rights arrive only after the merge.

## Summary

- `orion_hub` gets read-only access to 13 more tables that experiences come from.
- A part's card reports its recent trouble, and always includes its newest red one.
- A bare number, or the reason a refused question was asked, is no longer shown as the reason for trouble.
- A slow link is drawn amber, to match its card.
- A card that could not read a row says so, and does not claim that nothing was stored.

## Outcome moved

Red and amber cards that open with a reason. Before: 51 of 173 on the live Hub's login. After: 51 of 51 live rows checked, read as `orion_readonly`. The same count as `orion_hub` is UNVERIFIED until the grants land.

## Current architecture

`orion/sky_trail` turns the id of a light into a card. The Hub calls it as `orion_hub`, and `dig sky` calls it as `orion_readonly`. The two logins had different read rights. The old eval ran as `postgres`, which can read everything, so it hid the fault.

## Architecture touched

The shared resolver, the Hub's Inner Sky routes and page, the table registry, and the `orion_hub` role file.

## Files changed

- `orion/sky_trail/hops.py`: picks the right words as the reason for each kind of row
- `orion/sky_trail/resolve.py`: the trouble list for a part, and the reasons for links and services
- `orion/sky_trail/tests/`: a test for each case, and one that fails if the Hub's login lacks a source table
- `config/integration/postgres_table_writers.yaml`, `scripts/sql/2026-12-11_create_role_orion_hub.sql`: the 13 read grants
- `services/orion-hub/scripts/inner_sky_routes.py`, `static/inner-sky.html`, `static/js/inner-sky.js`, `static/js/inner-sky-core.js`: hover text, amber links, and why a light was drawn that way
- `services/orion-hub/evals/run_sky_dossier_eval.py`: fails when the Hub's login cannot read a reason
- `services/orion-hub/tests/`, `static/js/inner-sky-core.test.js`, `README.md`: tests and docs for the above

## Schema / bus / API changes

- Added: read-only grants for `orion_hub` on 13 tables. `integration_measure` is left out, because Orion reads it by named columns only.
- Removed: none
- Renamed: none
- Behavior changed: cards for parts, links and services can now be red or amber with a reason
- Compatibility notes: no table or bus channel changes

## Env/config changes

None.

## Tests run

After merging `main` on 2026-12-24:

```text
orion/sky_trail/tests, test_inner_sky_page.py, test_d1_swing4_role_sql.py and the related registry tests: 179 passed
services/orion-hub/tests/test_inner_sky_routes.py: 44 passed
node --test inner-sky-core.test.js: 19 passed
```

## Evals run

```text
Before the merge with main, live rows read as orion_readonly: 51 of 51 red and amber cards had a reason.
run_sky_dossier_eval.py as orion_hub: not run. It needs the grants, which arrive after the merge.
```

## Docker/build/smoke checks

```text
Before the merge with main, Chromium on the real page with live data: hover, click a part, open one of its problems. All worked.
Firefox and Safari: not run.
```

## Review findings fixed

- Finding: a refused question showed why it was asked, not why it was refused.
  - Fix: its card now opens with the refusal.
  - Evidence: `test_a_refused_question_says_why_it_was_refused_not_why_it_was_asked`
- Finding: a reading that was meant to fall and rose said only "it did not happen".
  - Fix: the card says which way it was meant to go, and the before and after values.
  - Evidence: `test_a_claim_that_did_not_hold_says_what_was_expected`
- Finding: a link or service that recovered before the click gave no reason for its colour.
  - Fix: the card says why it was drawn that way.
  - Evidence: `inner-sky-core.test.js`
- Finding: a row that could not be read was reported as "no reason stored".
  - Fix: the card names the read that failed.
  - Evidence: `test_an_organ_whose_reason_could_not_be_read_says_so`
- Finding: a deferred painting's row was looked up by the wrong id.
  - Fix: it is found by `attempt_id`.
  - Evidence: `test_a_deferred_painting_finds_its_row_by_attempt_id`

## Restart required

After the merge, and only with Juniper's yes to the deploy: the pull on athena applies the grants (`scripts/apply_service_grants.py`) and rebuilds `orion-hub`. Then, with the Hub's login:

```bash
PYTHONPATH=. python services/orion-hub/evals/run_sky_dossier_eval.py
```

## Risks / concerns

- Severity: low
- Concern: the Hub can read 13 more tables.
- Mitigation: the grants are SELECT only, and the filter that hides experiment arms still covers every card.
