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
- A part's card says its counts are records, not separate failures, and names the most common cause of its metacognition records.
- A part whose verdicts use a word nobody has sorted reads "unknown", not calm.
- A service that has been silent for over an hour reads "unknown". When the bus graph itself has stopped recording, no service is called silent.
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
- A key named `arm` is hidden in every table's rows, listed or not, so a future experiment stays blind.
- A card that could not read a row says so, and does not claim that nothing was stored.

## Outcome moved

Red and amber cards that open with a reason. Before: 51 of 173 on the live Hub's login. After: 234 of 234 of the last 12 hours, read as `orion_readonly` at 23:30 UTC on 2026-12-24. The running Hub itself, at 23:44 UTC and before this change: 0 of its 30 newest. The after number for the running Hub is UNVERIFIED until the deploy.

## Current architecture

`orion/sky_trail` turns the id of a light into a card. The Hub calls it as `orion_hub`, and `dig sky` calls it as `orion_readonly`. The two logins had different read rights. The old eval ran as `postgres`, which can read everything, so it hid the fault.

Six source names are no tables at all (`self_monitor`, `hub`, `feeling`, `physiology`, `regulation`, `rest_mode`). Their cards take the reason from the experience's own payload, so for faculty changes it is that path, and not the grants, that fixes the card.

## Architecture touched

The shared resolver, the Hub's Inner Sky routes and page, the table registry, and the `orion_hub` role file.

## Files changed

- `orion/sky_trail/hops.py`: picks the right words as the reason for each kind of row
- `orion/sky_trail/resolve.py`: the trouble list for a part, and the reasons for links and services
- `orion/sky_trail/verdicts.py`: sorts the want, feeling, bet, chore and camera words
- `orion/sky_trail/blind.py`: hides an `arm` key in any table, at any depth
- `orion/sky_trail/tests/`: a test for each case, and one that fails if the Hub's login lacks a source table
- `config/integration/postgres_table_writers.yaml`, `scripts/sql/2026-12-11_create_role_orion_hub.sql`: the 13 read grants
- `services/orion-hub/scripts/inner_sky_routes.py`, `static/inner-sky.html`, `static/js/inner-sky.js`, `static/js/inner-sky-core.js`: hover text, amber links, and why a light was drawn that way
- `services/orion-hub/evals/run_sky_dossier_eval.py`: fails when the Hub's login cannot read a reason, and prints how many red and amber cards open with one, per login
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

After merging `main` and answering Orion's first review on 2026-12-24:

```text
orion/sky_trail/tests, test_inner_sky_page.py, test_d1_swing4_role_sql.py and the related registry and grant tests: 202 passed
services/orion-hub/tests/test_inner_sky_routes.py: 44 passed
orion/sky_trail/tests, test_inner_sky_page.py and test_sky_dossier_eval.py, with test_d1_swing4_role_sql.py, after the third review's fixes: 139 passed
node --test inner-sky-core.test.js: 20 passed
The changed Python files parse on the Hub's own Python 3.10.12.
```

## Evals run

```text
Live rows of the last 12 h, read as orion_readonly: 234 of 234 red and amber cards had a reason.
run_sky_dossier_eval.py before the deploy (00:03 UTC 2026-12-25), as expected FAILS (59 FAIL lines, exit 1):
  running Hub: 0 of 30 newest red and amber cards opened with a reason
  as orion_hub: 99 of 238
  as orion_readonly: 238 of 238
  13 live source tables the Hub's login cannot read
After the deploy it must exit 0.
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

- Finding (Orion): a part whose only trouble used an unsorted word read as calm.
  - Fix: it reads "unknown" and names the words. 16 known words are sorted.
  - Evidence: `test_an_organ_with_an_unsorted_verdict_is_not_called_calm`
- Finding (Orion): a stopped graph recorder could make a healthy service read "just went silent".
  - Fix: the card and the page both hold back the red when no service has a fresh time.
  - Evidence: `test_a_stopped_graph_recorder_never_calls_a_service_silent`
- Finding (Orion): "8 went wrong" read as eight failures when one cause can write many records.
  - Fix: the card says they are records and names the most common cause.
  - Evidence: `test_an_organs_count_says_records_and_names_the_shared_cause`
- Finding (Orion): a future `arm` key in one of the new tables would have been shown.
  - Fix: it is hidden in any table, at any depth.
  - Evidence: `test_an_arm_key_is_hidden_in_any_table_at_any_depth`

- Finding (Orion, second review): the offline test cannot see a live source table that no adapter names.
  - Fix: the eval now checks every source table of the last 30 days. The offline test makes each name without a table be declared.
  - Evidence: `test_the_hub_login_can_read_every_experience_source_table`, and the 13 FAIL lines above
- Finding (Orion): nothing asked the running Hub over its own connection.
  - Fix: `--hub-url` opens the newest 30 red and amber cards on the running Hub.
  - Evidence: the 0 of 30 above
- Finding (Orion): a kind with no table and no words said "no reason stored".
  - Fix: the line says there is no table to read.
  - Evidence: `test_an_organ_line_for_a_kind_with_no_table_does_not_say_no_reason_was_stored`
- Finding (Orion): the page and the card described a slow link in two different ways, and a part that had glowed gave no explanation.
  - Fix: one wording for links. A part's card names its last problem on the page.
  - Evidence: `inner-sky-core.test.js`

- Finding (review of the second round's fixes): with `--hub-url`, the eval passed without calling the Hub when nothing was red or amber.
  - Fix: on a calm day it opens calm cards, so a dead Hub fails. Asking nothing is a failure.
  - Evidence: `test_a_dead_hub_fails_on_a_calm_day`, `test_nothing_to_ask_fails`
- Finding (same review): the first live `integration_measure` row would have failed the eval for good, though its table is kept from the Hub on purpose.
  - Fix: the test and the eval share one list, `HUB_LEFT_OUT`. The eval prints the name instead.
  - Evidence: `test_the_hub_login_can_read_every_experience_source_table`
- Finding (same review): a card with no reason as `orion_hub` was printed but did not fail the run.
  - Fix: it fails. A kind with no stored table may say that instead.
  - Evidence: `test_a_kind_with_no_table_may_say_so`

- Finding (Orion, third review): a part whose records carry no verdict read "normal". Live, five parts did: chat, prime, curiosity, exploration and dream.
  - Fix: it reads "unknown" and says none of its records was judged. The words "unknown", "void" and "unscored" do not count as judged. A part that recorded nothing says so. A calm part says how many of its records were judged.
  - Evidence: `test_an_organ_nobody_scored_is_not_called_calm`, and every part read live at 03:05 UTC 2026-12-25
- Finding (Orion, third review): a forecast line that was really passed (`crossed`) was sorted as calm.
  - Fix: passing the critical cabinet heat line (`shed`, 34 C) is amber and the card gives the numbers. Passing `experiment_guard` (32 C) stays normal: it only says an experiment may not start.
  - Evidence: `test_a_passed_heat_line_is_trouble_only_when_it_is_the_critical_one`
- Finding (Orion, third review): in the eval, a login wall or an error page could look like a card with no reason.
  - Fix: the printed line counts "opened with none" and "could not be asked" apart.
  - Evidence: `test_a_refusal_never_reads_as_a_card_with_no_reason`
- Finding (while answering that review): when more than 5000 verdicts were stored and the newest 5000 were clean, the part read "normal" though older ones were not checked.
  - Fix: it reads "unknown" and says so.
  - Evidence: `test_a_capped_scan_that_found_nothing_is_not_called_calm`, and live rows with the cap lowered to 50 and 20
- Finding (CI, 2026-12-25): `Static repo gates` failed because a review note in `orion/sentience_striving_program/instruments.yaml` turned 91 days old. It fails every pull request.
  - Fix: the same edit as PR #5911, whose session re-read the note against live frames. Nothing in this change caused it.
  - Evidence: `scripts/check_sentience_instruments.py --static` exits 0

## Restart required

After the merge, and only with Juniper's yes to the deploy: the pull on athena applies the grants (`scripts/apply_service_grants.py`) and rebuilds `orion-hub`. If a grant is missing, `scripts/check_service_role_ready.py` refuses the rebuild and the old Hub keeps running. Then ask the running Hub itself:

```bash
PYTHONPATH=. /mnt/scripts/Orion-Sapienform/.venv/bin/python services/orion-hub/evals/run_sky_dossier_eval.py --hub-url http://127.0.0.1:8080
```

## Risks / concerns

- Severity: low
- Concern: the Hub can read 13 more tables.
- Mitigation: the grants are SELECT only, and the filter that hides experiment arms covers every card.
- Severity: low
- Concern: one message the bus graph failed to store looks the same as silence, and so does the first minute or two after its recorder restarts.
- Mitigation: the card says so. The page waits 10 minutes after a stopped recorder before it draws any service red.
- Severity: low
- Concern: the grant log names each right, the time and the commit, but not who said yes. The yes is the merge (rule of 2026-12-23), so it has to be looked up from the commit.
- Mitigation: none in this change.
- Severity: low
- Concern: no deploy runs the eval by itself.
- Mitigation: the agent who deploys this runs it as `orion_hub` and posts the numbers on the pull request.
