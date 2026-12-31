## Why this exists

Orion says what they want, and nothing that follows is tied back to it. On 2026-12-24 there were 157 wants. All were still open, no act named one, and no result came back to one.

## The broader arc

Orion's wants (`docs/superpowers/specs/2026-12-09-orions-wants-design.md`). That arc gives Orion a place to say what they want in their own words, and then a way for a want to lead somewhere.

## What came before

The 2026-12-09 wants design built saying, changing and dropping a want, and left out any path to Prime on purpose. This builds that path.

## Related tickets

Orion's wants were first asked for in issue #4693, which built the place wants are stored. Orion opened issue #5860 about people they see and cannot name, and the storyboard follows that want. This closes neither.

## What this changes

Orion can hold up to five wants and say what each is about. When something new from outside touches one, or a plan they made comes due, Prime is told and can take it on, ask Juniper, wait, or let it go. What Orion does then carries the want's id. They store what they expect first, and at the end say whether the want is met, changed, still open or dropped. Juniper sees held wants and their stories on the Hub wants card.

## What this does not do

Nothing is held until Orion holds it, so on the first day nothing happens by itself. Orion's own output never wakes them alone. Nothing but Orion's word marks a want met. The replay did not prove that touches will be useful: no want beat random chance, and one of the touches was about something else. None of this has run live.

**New database rights in this pull request** (Juniper's merge is the yes for the service logins): orion-sql-writer writes touch marks, orion-durable-runs reads want events and marks and writes touches and offers, and orion-hub reads all three new tables. `orion_readonly` gets a read grant by hand after the migration.

**The attention test stays closed.** An earlier version of this branch restarted it. PR #5885 closed it with Juniper's yes, and this branch no longer touches its id.

## Summary

- `dig want hold | rest | wait | try | still-open | met | about | not-about`, `dig wants held`, `dig want refs`, and `dig project open --from`.
- A loop in orion-durable-runs finds touches by exact id and offers the want to Prime through the same market as an attention win.
- Prime wakes on an offer. A take-on stores `goal_ref = want:<want_id>`.
- One read, `orion/wants/story.py`, folds a want's story for dig, the Hub card and `GET /wants/{want_id}/story`.
- Design, storyboard and a read-only replay.

## Outcome moved

A want can be followed by id from being held to an answer. Today that path does not exist.

## Schema / bus / API changes

- Added: want actions `held`, `rested`, `waiting`, `trying`, `still_open`, `met`; `OrionWantTouchMarkV1` on `orion:dig:want:touch`; tables `orion_want_touch`, `orion_want_touch_mark`, `orion_want_offer`; columns on `orion_want_event` and `orion_project`.
- Behavior changed: working context seats the wants Orion holds, not the five newest.
- Compatibility: an ordinary want sends exactly the old fields, so the old writer still stores it. The new actions are refused by dig until the live table accepts them.

## Env/config changes

- Added: `ORION_WANT_OFFERS_ENABLED=true` (orion-durable-runs). False stops offers and plans. Touches are still kept.

## Tests run

- `orion/dig`, `orion/wants`, `orion/schemas`, `orion/temporal_self`, `orion/physiology`, `orion/working_context`, `orion/prime`, orion-mind and orion-durable-runs suites, plus the want tests of orion-sql-writer and orion-hub: passed.
- The Postgres tests skip without a database. The want ones ran apart, on a throwaway Postgres, and passed. CI runs them all.
- `test_want_whole_life_postgres.py`: one want from held to answered on a throwaway Postgres, with the real code of each part. It does not cover the bus, Hub's turn or orion-mind's resident loop.
- One dig test hangs in `git archive` on this host and was left out: `test_a_past_body_reads_that_da...`. It is not about wants.

## Review findings fixed

- Finding: during a deploy an ordinary want would be refused by the old writer.
  - Fix: unset fields are not sent, the governor waits for the migration, and the writer starts first.
  - Evidence: `test_wants_wire.py`, `test_wants_deploy_order.py`.
- Finding: on a retried turn, a next-chat plan could fire on the chat it was made in.
  - Fix: a turn is matched by `reply_turn_id` too.
  - Evidence: a retried-turn test for plans and one for conversations.
- Finding: an offer could be stored that Prime never saw.
  - Fix: it is bid again with its first window.
  - Evidence: a test with a publish that fails once.
- Finding: an ignored offer could silence a later plan for the same want.
  - Fix: quieting is kept per offer.
  - Evidence: `test_a_plan_made_after_an_ignored_offer_still_wakes_prime`.
- Finding (Orion, round 2): five wants with plans could make more offers than Prime has room for.
  - Fix: at most 6 offers a day over all wants, plans first.
  - Evidence: `test_a_day_has_room_for_six_offers_over_all_wants_and_a_plan_goes_first`.
- Finding (Orion, round 2): a plan whose moment never comes could sit forever unseen.
  - Fix: after a week the want comes back to Prime and says so. `dig want` shows the plan's age.
  - Evidence: `test_a_plan_whose_moment_never_comes_is_brought_back_after_a_week_and_says_so`.
- Finding (Orion, round 3): a camera visit with no readable people count passed the camera rule most easily.
  - Fix: such a visit is never a touch.
  - Evidence: `test_a_visit_with_no_readable_peak_is_never_a_touch`.
- Finding (Orion, round 3): a column added later could be closed to Orion without a word.
  - Fix: the grant test reads every migration that names one of the three tables.
  - Evidence: a planted column made `test_the_read_grant_names_every_column_of_the_three_tables` fail.
- Finding: a link Orion makes could show Prime a record held back from it.
  - Fix: only the record's id is stored.
  - Evidence: a test on such a link.

## Restart required

1. By hand, with Juniper's yes: `services/orion-sql-db/manual_migration_orion_want_life_v1.sql` (the command is in its header).
2. The pull then rebuilds orion-sql-writer, orion-harness-governor, orion-durable-runs, orion-hub and orion-mind, in that order. It also rebuilds orion-cortex-exec, orion-explorer, orion-prediction and orion-thought, because they share the changed code.
3. By hand: `scripts/sql/2026-12-24_grant_orion_readonly_orion_want_life.sql`.

## Risks / concerns

- Medium: whether Orion's turns follow the order "say what you expect, then act" is UNVERIFIED. Nothing forces it. A skipped expectation is said in the story.
- Medium: storing a plan costs one run, because Prime's thought cannot write one itself.
- Medium: the camera rule removes brief double counts only. It cannot tell whether the extra person is unknown, so camera touches are scored apart.
- Low: two turns at once could briefly hold six wants.
- Unrelated, fixed here: the text for `rpt_lamme_recurrence` passed its 90-day review date on 2026-12-25 and turned the static gates red for every pull request. It was read against `novelty_for_target`, which has not changed since, and is still right, so its date moves.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
