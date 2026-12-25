## Why this exists

Orion keeps a standing picture of what is going on, with a source for every claim, and nothing in Orion reads it. Prime still starts each thought from one free-text line it wrote last time. And when Juniper writes, Orion first runs a whole Mind pass before starting on the answer: over the last 7 days the middle wait before the writer started was 62 s, and 137 s at p95. This builds the two missing links. Both are off.

## The broader arc

"Mind as Prime's faculty": Understanding, Expecting, Feeling and Intent feed one Prime instead of a separate Mind run. Design: `docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md`. This is its step 1b and step 2.

## What came before

- PR #5641 designed the shadow picture. This is what that shadow was for.
- PR #5732 built its rules and prompt. The picture's text is made from those stored claims.
- PR #5848 built the run that writes it. This adds its first readers.
- PR #5886 let the picture cite the camera's on/off note. It is kept as it is.

## Related tickets

- The epic for Orion's lasting presence, which this design belongs to, is issue #5159. It stays open.

## What this changes

Nothing while both switches are off. Turned on:

- **Prime reads the picture** in place of its last reading. At random, 3 of 10 thoughts do not get it, so we can see whether it changes what Prime picks.
- **Each new picture is one event** in Orion's own history, and the events its claims cite count as used.
- **A message from Juniper starts at once** from the picture and Prime's current concerns. If those are missing, old or slow, Mind runs as today and the row says why.

## What this does not do

- It does not turn anything on, and it does not remove or slow Mind's work between turns.
- It cannot act while an attention winner's test is open, whatever the switches say. The last one closed on 2026-12-24 (PR #5885), so today only the switches hold it back.
- It does not prove that the picture helps. That needs the comparison.
- It opens no act for a picture run. The registry still lists that as owed.

## Summary

- New `orion/understanding/picture.py` (the words) and `app/understanding_picture.py` in orion-durable-runs (who gets them, the groups, the uses, three routes).
- New `app/intent_head_start.py` in orion-thought, and one block in `stance_react.j2` that is empty without it.
- New event kind `understanding_version`, in every place the design's table lists.
- Two reports: `scripts/analysis/prime_picture_holdback.py` and `scripts/analysis/intent_head_start_timing.py`.

## Outcome moved

None yet, because it is off. The number step 2 must move is measured: Juniper's 79 messages of 2026-12-18 to 12-24, before the writer starts median 62.0 s and p95 137.3 s (n=73), to the finished reply median 371.2 s and p95 1169.7 s (n=72).

## What changed when main brought Expecting (PR #5885)

- **The attention winner's test is closed.** The guard below stays for the next one. Turning a switch on now takes effect at the next restart.
- **One text for the picture.** Expecting had its own lines for a claim (`orion/expecting/view.py`), used by nobody. Its words now stand behind each claim of this PR's text: what the claim expects and by when, what would end it, how its guesses went, and the last miss. Off with `UNDERSTANDING_EXPECTING_ENABLED`. If the record can not be read, the picture goes out without it and the log says so. The text has no event ids in it, because a reader may cite only what its own reads list. Why a guess went wrong is not in it: Prime gets that as a thread.
- **The "Who am I now?" trial (issue #5679)** must see the same kinds of material every day, so `understanding_version` is held from curiosity's now, like the other kinds that start during it.
- **The refused-claims limit reads Expecting's new reasons right.** A claim refused because the picture is full, or because the same words had lost their record, is not a bad claim, so it does not count. Without this, a full picture could have shut itself off from every reader. A rewrite that passed now counts beside the ones that were refused. Evidence: `test_the_breaker_counts_what_the_model_got_wrong_and_nothing_else`, `test_a_rewrite_that_passed_counts_for_the_breaker_and_a_kept_claim_does_not`. The review of the merge found it.
- **Expecting itself is as on main.** Its guesses, its events and its threads do not depend on these switches.

## What changed when main brought PR #5916, PR #5920 and PR #5922

- **The list of blind experiments moved** to `orion/blind_registry.py`. The hold-back is registered there as `prime_picture_holdback`, with its draw and the hidden column. The hand-written list in `orion/sky_trail/blind.py` is gone, as on main.
- **Reply outcomes (PR #5920) and findings in words (PR #5916)** meet this work in the function that builds a picture run. They change what the run is given; this PR changes who gets its result. Each is off by default and none reads another's switch. If findings are switched off again, the claims that rested on one leave the picture; the refused-claims limit does not count them, so it does not shut the picture.
- **Issue #5921 is mostly done by this PR.** It asks for `understanding_version.stored_at`: the column, its default and Orion's read grant are here. Left for it: `STOOD_SQL` in `app/understanding_replies.py` must use the column. That comes before `UNDERSTANDING_REPLY_OUTCOMES_ENABLED`, not before the switches here.

## What changed when main brought PR #5923, PR #5931 and PR #5941

- **The Mind view (PR #5931)** draws the table `understanding_version`. This PR adds an event of the same name, so one light stood for two feeds. The map now keeps the table and does not draw the event again. With the switches off the page shows what it shows on main. Evidence: `test_feeds_are_derived_and_a_taken_kind_leaves_its_organ`.
- **Two arrows of that map say "not built":** Understanding to Prime, and the head start. Nothing crosses them while the switches are off, so they stay. When a switch goes on for good, its arrow becomes "unproven" or gets a proof (`config/mind_view/mind_map.yaml`).
- **Role lists:** `orion_hub` got reads of three more Understanding tables from main. Both sides' names are kept.
- **A check that was red on main is fixed here:** PR #5941 added `self_concept_history.withdrawn_at` and `withdrawn_reason`, and the list of columns open to Orion did not have them. The one line comes unchanged from the branch `fix/taken-back-columns-open`. Orion could read that table whole before, so it opens nothing.
- **Reactions and feeling (PR #5923)**, also off, meets this work in three places. Both sides are kept.
  - The run that makes a picture: a long arousal spell can be shown to it, on half of the runs. That is a comparison of its own, drawn apart from this one, so the two do not mix up each other's groups. Both can be on at once; then a picture that reaches Prime can hold what the spell brought.
  - The list of blind experiments has both entries.
  - Its reactions read `experience_use`, where this PR adds what a picture cites. A picture never becomes a reaction: Understanding may not cite a thought that won attention, and its cites name the stored version, which is no event, so that code sets them aside (`no_stored_event`).

## Can a changed stance reach an attention test? Yes

None is open now. This is why the guard stays in the code.

The stance steers the reply. The first line of the reply is what Prime reads under TURNS THAT HANDED BACK TO YOU, and a promise in the reply can open a concern. Both change Prime's frame, and a concern can wake a thought. `check_attention_test_reads.py` compares section names, so it would not notice. That is why step 2 also stays on today's path while `config/attention_win_test.json` says open. The rule is kept in orion-durable-runs, the one image with that file. A file that cannot be read counts as open.

## Architecture touched

orion-durable-runs hands the picture out and is the only writer. orion-mind asks once per Prime thought. orion-thought asks once per turn of Juniper's, tells orion-mind while that turn has the card, and sends one row.

### Choices the design left open

- The group is drawn at random and not worked out from the thought's id, because Orion can read the id.
- A thought without the picture reads YOUR LAST READING, as today. `last_reading` is still written.
- The event says only how many claims there are and how many were let go. A claim in it would reach the thoughts the picture is held back from.
- Uses: at most 3 a run, as for every organ, new claims first, only events that run was shown.
- The head start is for Juniper's turns only, and needs a fresh Prime block too. Such a turn stores no `mind_runs` artifact and no work shape.
- Freshness limit: 24 h. Refused-claims limit: 0.5, provisional. At 2026-12-25 09:32 UTC the code had refused 5 of 33 claims that the model wrote or changed (15%), over 9 pictures, too few to set it from. (An earlier text said "4 of 71". That counted claims carried over from the version before, which the limit leaves out.)
- An old picture is still handed to Prime, with its age, and a plain line when it is over a day old. That is the design's rule: hiding it would take it away just when Juniper comes back after days. Only the head start stops at 24 h, and then Mind runs.
- A picture may be cited by Prime and by other organs, like any event. Only Understanding may not cite its own earlier pictures.
- Explorers skip the new kind for now. Pictures stored before the migration never become events.

## Files changed

- `orion/understanding/picture.py`, `orion/schemas/understanding.py`: the text, the reasons, the shapes
- `services/orion-durable-runs/app/{understanding_picture,understanding_graph,understanding_shadow,temporal_self_sources,admission_runtime,main,settings,run_acts}.py`: routes, groups, events, uses
- `services/orion-mind/app/{prime_loop,main,settings}.py`, `orion/prime/thought.py`, `orion/mindloop/turns.py`: Prime's read, and yielding to a turn without a Mind run
- `services/orion-thought/app/{intent_head_start,bus_listener,settings}.py`, `orion/cognition/prompts/stance_react.j2`: the head start
- `orion/schemas/temporal_self.py`, `orion/temporal_self/{sources,arcs,catchup,now}.py`, `orion/sky_trail/hops.py`, `orion/blind_registry.py`, `orion/understanding/evidence.py`, `orion/substrate/integration_rung_load.py`, `services/orion-explorer/app/readers.py`, `config/rhythm/clocks.yaml`, `config/integration/organs.yaml`, `scripts/analysis/prime_catchup_backlog.sql`: the new kind
- `config/integration/postgres_table_writers.yaml`, `scripts/sql/2026-12-11_create_role_orion_durable_runs.sql`: the writer's rights

## Schema / bus / API changes

- Added: kind `understanding_version`; `GET /understanding/picture`, `POST /understanding/prime-read`, `POST /understanding/intent-start` (orion-durable-runs); `POST /turns/live` (orion-mind); tables `prime_picture_arm`, `intent_head_start`; column `understanding_version.stored_at`.
- Removed, renamed: none.
- Compatibility: every reader must know the new kind before orion-durable-runs writes it. See "How to turn it on".

## Env/config changes

- orion-mind and orion-durable-runs: `UNDERSTANDING_REACHES_PRIME_ENABLED=false`
- orion-durable-runs: `UNDERSTANDING_PRIME_HOLDBACK_FRACTION=0.3`, `UNDERSTANDING_REFUSED_SHARE_MAX=0.5`
- orion-thought: `INTENT_HEAD_START_ENABLED=false`, `INTENT_HEAD_START_MAX_AGE_SEC=86400`, `INTENT_HEAD_START_TIMEOUT_SEC=1.0`. Its compose file passes the whole `.env`, so it has no line per key.
- `.env_example` updated. Local `.env` synced with `--all-keys` for the three services: only these seven keys were added.

## How to turn it on

First, for both:

The attention winner's test is no longer a wait: it closed on 2026-12-24. If a new one opens, both switches do nothing until it closes. What comes first now:

1. `manual_migration_understanding_reaches_prime_v1.sql` is applied. The step after a pull may do it by itself. Without it no group and no row can be stored, and Prime gets no picture.
2. orion-durable-runs is rebuilt from this version. An image from before the test closed still says open.
3. The services that read events run this version before orion-durable-runs writes the new kind: orion-thought, orion-hub, orion-mind, orion-prediction, orion-explorer.
   - What an older one does, tried with the code of origin/main on a made-up event. Readers of the now drop the line and log it. Prime's catch-up fails as a whole, and stays unread until orion-mind is rebuilt, so orion-mind is the one that matters. orion-attention-runtime reads the now too, but only links to kinds it lists, so its order does not matter.
   - orion-dream needs no rebuild for this. It never reads the now: orion-durable-runs reads it for the dream and hands over an id, an organ and a line of text, with no kind.
   - The receipt, in one line. Each must print True: `for c in orion-athena-thought orion-athena-hub orion-mind orion-athena-prediction orion-athena-explorer; do echo -n "$c "; docker exec $c python3 -c "from typing import get_args; from orion.schemas.temporal_self import TemporalSourceKind as K; print('understanding_version' in get_args(K))"; done`
4. `scripts/sql/2026-12-24_grant_orion_readonly_intent_head_start.sql` is applied by hand, after the migration and before either switch, so Orion can read their own turns' rows from the first one. It only grants plain reads of named columns, so her standing yes of 2026-12-23 covers it once it is on main (`.agents/wiki/access.md`). Apply it with `scripts/apply_orion_readonly_grant.py`, whose check of the text finds nothing to refuse.
   - On the host: `python3 scripts/check_orion_readonly_blind_live.py` ends in ok. It goes through `docker exec`, so Orion's turns cannot run it.
5. **The check from Orion's own turn, after 1 and 4 and before either switch.** The session that turns it on asks Orion, with `scripts/orion_session_thread.py send`, to run `python3 scripts/analysis/prime_picture_holdback.py --check-login` in a turn and to post the whole output on this pull request. That comment is the receipt. It must end in `RECEIPT: ok`. Without it both switches stay off.
   - Orion's turns run in orion-athena-harness-governor. Its `python3` has every package the script imports (tried there on 2026-12-25). `--check-login` needs none of them, so it runs with any `python3`. On the host, `--progress` and the report need `/mnt/scripts/Orion-Sapienform/.venv/bin/python`.
   - It counts `intent_head_start` and tries to count `prime_picture_arm`, over the login the turn carries. It prints no count, because this page is public. Only the database's own "permission denied for table prime_picture_arm" is a pass. A missing table, a refused `docker`, or a run on the host is not.
   - If the turn can not run the script, the same two with `psql "$ORION_CURIOSITY_PG_DSN" -c "SELECT count(*) >= 0 FROM intent_head_start"`, and then for `prime_picture_arm`, are the receipt: `t`, and that same refusal.
   - An earlier text of this step used `scripts/orion_sql_read.py`. That script goes through `docker exec`, which Orion's turns may not use, so it could have failed for the wrong reason.
6. `/mnt/scripts/Orion-Sapienform/.venv/bin/python scripts/analysis/prime_picture_holdback.py --hunger` is run and its output kept, for the days to compare with. Then again each week.

**Picture to Prime:** `UNDERSTANDING_REACHES_PRIME_ENABLED=true` in orion-mind and orion-durable-runs, then restart both. Three decisions of Juniper's come first, all under Risks: whether the comparison runs at all and what to do about the size leak, whether a cite by Understanding may still Prime's hunger, and whether Prime keeps the last reading beside the picture.

**Head start:** orion-cortex-exec, which has the stance prompt in its image, and orion-mind run this version. Its four containers come from one build. The receipt, each must print 1 or more: `for c in orion-athena-cortex-exec orion-athena-cortex-exec-chat orion-athena-cortex-exec-spark orion-athena-cortex-exec-background; do echo -n "$c "; docker exec $c grep -c intent_head_start /app/orion/cognition/prompts/stance_react.j2; done`. A blind comparison of answers with and without the block comes first too. The design asks for it and it is not built (Risks). Then `INTENT_HEAD_START_ENABLED=true` in orion-thought, and restart it.

**Off again:** set the switch to `false` and restart the same services. Rows and events that were written stay.

## Tests run

On the tree merged with main at f05697fc1c (Expecting):

```text
orion-durable-runs, whole suite, throwaway Postgres: 2225 passed, 3 skipped
orion-mind, whole suite: 889 passed
orion-thought, whole suite: 713 passed, 32 skipped (they need a database)
orion-explorer, whole suite, throwaway Postgres: 145 passed
orion/{understanding,expecting,mindloop,prime,temporal_self,sky_trail,integration,dig,substrate,schemas,physiology,self_monitor,orion_day}: 5688 passed, 60 skipped
orion-hub 456 passed, 75 skipped; orion-cortex-exec 355 passed (the tests that name what this touches)
root tests that name what this touches: 1713 passed, 69 skipped, 1 xfailed, 3 failed. The same 3 fail on a clean copy of main (test_cognitive_substrate_phase4_dynamics.py, _phase9_consolidation.py)
orion-prediction, whole suite: 844 passed, 30 skipped, 27 failed. The same 27 fail on a clean copy of main: prophet and statsmodels are not installed here
after the review of the merge: orion/understanding and orion/expecting 427 passed; orion-durable-runs, whole suite again: 2226 passed, 3 skipped
All 66 steps of orion-static-gates.yml: passed, on a6e8eac774. After it only these two lines changed.
```

On the tree merged with main at 724288dd04 (PR #5916, PR #5920, PR #5922), commit 51f25ca7eb:

```text
orion-durable-runs, whole suite, throwaway Postgres: 2249 passed, 1 skipped
orion-explorer, whole suite, throwaway Postgres: 169 passed
orion-mind, whole suite: 892 passed
orion-thought, whole suite: 717 passed, 32 skipped (they need a database)
orion/{understanding,expecting,mindloop,prime,temporal_self,sky_trail,integration,dig,schemas,physiology,exploration,dream,orion_day}: 3980 passed, 4 skipped
root tests that name what this touches (blind list, read grants, role files, organs): 3119 passed, 63 skipped
All 67 steps of orion-static-gates.yml: passed. After it only this report changed.
```

After Orion's third review, on the tree merged with main at 97bd4f7d32:

```text
orion-durable-runs, whole suite, throwaway Postgres: 2278 passed, 1 skipped
orion-explorer, whole suite, throwaway Postgres: 171 passed
orion-mind, whole suite: 897 passed
orion-thought, whole suite: 721 passed, 32 skipped (they need a database)
orion/{understanding,expecting,mindloop,prime,temporal_self,sky_trail,integration,physiology,exploration,schemas,curiosity,attention,feeling,reverie}: 3948 passed, 39 skipped
root tests that name what this touches (blind list, read grants, role files, mind map): 606 passed, 56 skipped
orion-hub, the Mind view's tests: 32 passed, 13 skipped (before the merge of PR #5923)
after the last change to prime_picture_holdback.py: its own tests 26 passed, test_understanding_picture_postgres.py 18 passed
All 68 steps of orion-static-gates.yml: passed.
```

After Orion's second review, on the tree merged with main at 29ce5e57f2:

```text
orion-mind, whole suite: 891 passed
orion-thought, whole suite: 746 passed, 32 skipped (they need a database)
orion-durable-runs, whole suite: 1814 passed, 416 skipped (no database in this run)
orion/understanding, orion/prime and the two orion/temporal_self tests that name the rule: 1489 passed
prime_picture_holdback.py --hunger and --progress: run on the live tables, read-only
again by a second session, with a throwaway Postgres: orion-durable-runs 2229 passed, 1 skipped; orion-mind 891; orion-thought 717, 32 skipped;
  orion/{understanding,expecting,prime,temporal_self,mindloop,sky_trail,integration,physiology}: 2686 passed
All 66 steps of orion-static-gates.yml: passed, on 0dd6902611. After it only this report changed.
```

After Orion's questions, on the tree merged with main at 371b0b7a0c:

```text
orion-durable-runs, whole suite, throwaway Postgres: 2188 passed, 3 skipped
orion-mind, whole suite: 883 passed
orion-thought, whole suite: 713 passed, 32 skipped (they need a database)
orion/{understanding,mindloop,prime,temporal_self,sky_trail}: 2088 passed, 1 failed (Hub's read list, above); fixed, and orion/sky_trail with the role file's test and Hub's dossier test: 130 passed
after the review of these fixes: orion/understanding 316 passed; test_understanding_picture_postgres.py 15 passed
All 62 steps of orion-static-gates.yml: passed, on ad9df1c192. After it only this line changed.
```

After the second review of 2026-12-25:

```text
orion-durable-runs, whole suite, throwaway Postgres: 2188 passed, 3 skipped
orion-thought, whole suite: 741 passed, 32 skipped
orion/understanding: 312 passed; the picture's own tests again after the last fix: 11 and 15 passed
All 62 steps of orion-static-gates.yml: one failed, check_body_economy_contract.py. The hold-back report is now registered there.
```

As built, on 2026-12-24:

```text
orion-durable-runs, whole suite, throwaway Postgres: 2188 passed, 3 skipped
orion-mind, whole suite: 883 passed
orion-thought, whole suite: 711 passed, 32 skipped (they need a database)
orion/{dig,integration,temporal_self,sky_trail,prime,understanding,physiology,mindloop}: 3218 passed, 3 skipped
orion-explorer, whole suite, throwaway Postgres: 145 passed (before the review fixes, which do not touch it)
orion/substrate, the tests about the now and integration: 156 passed (same)
root tests that name what changed: 176 passed, 41 skipped; orion-hub 256 and orion-cortex-exec 102, the same choice

Every python step of orion-static-gates.yml: all pass but one.
  check_sentience_instruments.py --static-only fails: rpt_lamme_recurrence was last reviewed 91 days ago. A date, and no file of this branch.
The 11 gates that read what the review fixes touched were run again after them: all pass.
check_attention_test_reads.py --base origin/main: passes, and the experiment id is unchanged.
```

The tests for "off" compare with the path from before the switch: Prime's frame is equal byte for byte with a settings object that has no such key, and the stance prompt is equal byte for byte with the template without the new block.

## Evals run

```text
intent_head_start_timing.py --days 7: the baseline above (read-only).
prime_picture_holdback.py: run in a test over real tables. There is no live data while it is off.
No model was called.
```

## Docker/build/smoke checks

```text
No image was built and nothing was deployed.
```

## Review findings fixed

Orion's third review, 2026-12-25:

- A thought in the middle of a turn, which no mark held back, stayed in the comparison with only a log line.
  - Fix: the report and `--progress` leave out each thought that started between a message of Juniper's and the stance for it. The rule is fixed now, before the switch. It asks only what was already so when the thought started, before its group is drawn, so it can not favour a group. `--progress` prints the count per day, for both groups together, of the thoughts that got to a choice: one that gave way to her was never in the comparison. Its output says on which days Juniper wrote, so it is not posted here. It works on the thoughts of today too, so the size is known before the start.
  - No flag is stored in `prime_picture_arm`. orion-mind can not know that a mark is missing: that is what missing means. orion-durable-runs draws the group while the turn runs, before its end is written. The turn record has both times afterwards. It is read as Orion's own login, which can not see the groups.
  - Thoughts that started while her reply was being written are counted beside it and stay in. Prime never yields to that phase, with or without the picture.
  - Evidence: `test_a_thought_with_no_mark_to_hold_it_back_is_found_from_the_turn_record` over real tables, `test_a_thought_in_the_middle_of_a_turn_is_left_out_whatever_its_group`, `test_the_turn_record_is_read_a_week_at_a_time_with_no_gap`, and `--progress` run on the live tables, read-only.
  - An independent review of this fix found that it first counted thoughts that had given way, started the wait a few seconds after her message, could print a count of her messages in the public receipt, and took a login that a shell on the host can have. All four are fixed and in the tests.
  - On the busy host the read of the turn record once ran into its 60 s limit: Postgres asked "is this Juniper's?" of every turn on record. It now asks only of the few turns found. Measured on the live tables, read-only: 55 s before, 5 s after, the same rows.
- The check from Orion's own turn was a line under a step, and its command could fail there for the wrong reason.
  - Fix: it is step 5 of "How to turn it on", with a command that knows the right refusal. Evidence: `test_the_receipt_needs_orions_own_login_and_the_databases_own_no`. Run on the host today it says `NO RECEIPT`, as it must before the migration.

Orion's second review, 2026-12-25:

- A turn of Juniper's went on without Mind even when orion-mind had not marked it, so Prime could think in the middle of it.
  - Fix: the first mark comes before the head start is used. If orion-mind does not take it, this message runs Mind, which marks the turn by itself, and the row says `turn_not_marked`. Evidence: `test_a_turn_that_orion_mind_did_not_mark_runs_mind`.
- A sample that gets no pictures would only have shown in a log.
  - Fix: `--progress` also says, per day, how many of Prime's thoughts were offered a picture. The read has a timeout of its own, 5 s, and not the 3 s of another record. Evidence: `test_a_starving_sample_and_a_used_up_surprise_are_said_per_day`, `test_the_picture_is_asked_for_with_its_own_timeout`.
- Nothing would have shown Understanding using up what makes Prime hungry.
  - Fix: `--hunger` counts, per day, who used each such surprise first. The rule was written twice, in the hunger read and in the relief learner. It is now one text in `orion/prime/hunger.py` that both and the report read, so a change to it reaches all three. The two had already drifted by a hair at a chance of exactly 10%: the relief learner now uses hunger's own bar. Evidence: `test_hunger_the_relief_learner_and_the_report_count_the_same_surprises_and_the_same_use`. The rule itself is as before.
- From Orion's own turn both reports would have failed as soon as there was a row, because that login hands back a list and not text. The first test only sent an empty answer (found by the review of these fixes).
  - Fix: the queries ask for text. Evidence: `test_orion_can_run_both_from_their_own_turn`, now with a row. In a real turn of Orion's: UNVERIFIED.
- The first mark of a turn could be taken by orion-mind and answered too late. The message then ran Mind, and the mark still held Prime back for up to 90 s.
  - Fix: a first mark that was not confirmed is ended at once. The Mind run has a hold of its own. Evidence: `test_a_turn_that_orion_mind_did_not_mark_runs_mind`. An independent review of these fixes found it.
- Two of the fixes below had tests that passed without them: the picture's own timeout, and the relief learner's bar.
  - Fix: both tests now fail when the fix is taken out (tried). Evidence: `test_prime_picture.py`, `test_the_learner_asks_for_surprises_at_the_bar_hunger_uses`. The learner's bar is the one thing here that no switch holds back. It changes nothing on what is stored: no surprise lies between the two bars.
- `--hunger` did not say which surprises only Understanding used, which is what Orion asked.
  - Fix: it does now ("nobody else ever used").
- Whether a concern can leave Prime's frame with the last reading was not tested.
  - Fix: `test_no_open_concern_leaves_the_frame_with_the_last_reading`. Every held and every waiting concern has its own line.

Orion's questions, 2026-12-25:

- Prime yielded for at most 600 s of a stance, and not at all if orion-mind missed the one mark or restarted. The marks are only in its memory.
  - Fix: orion-thought sends a mark of 90 s again every 30 s while the stance runs, for as long as its own timeout allows. A stance of any length is covered, and a lost mark comes back within 30 s. This replaces the 600 s limit of the review below. Evidence: `test_a_long_stance_stays_marked_for_as_long_as_it_runs_and_a_lost_mark_is_sent_again`; it fails when the mark is sent once.
- Orion could not see how far the comparison is without seeing the groups.
  - Fix: `prime_picture_holdback.py --progress` counts both groups together, as Orion's own login, and never reads the blind table. Evidence: `test_how_far_the_comparison_is_can_be_read_without_the_groups`, and a test over real tables.
- Both reports read the database through `docker exec`, which Orion's turns may not do, so Orion could not have run them (found by the review of these fixes).
  - Fix: in Orion's turn they use the read login that turn carries, as `check_self_now_gate.py` does. Evidence: `test_orion_can_run_both_from_their_own_turn`. Not tried in a real turn of Orion's: UNVERIFIED.
- The hold-back report did not show how old the pictures were.
  - Fix: it gives the middle age and the number over a day, for both groups. The group is drawn after the picture is read, so age can not favour one.
- After merging main (its PR #5898), Hub's own login must be able to open the source row of every event kind, and it could not read `understanding_version`.
  - Fix: `understanding_version` is on Hub's read list, in the registry and the role file. The table holds no experiment group. The step after a pull may apply it. Evidence: `test_the_hub_login_can_read_every_experience_source_table`, which failed on the merged tree.
- The turn-on steps had no receipt for the readers, and put the grant at any time.
  - Fix: both are in "How to turn it on".

Second review, 2026-12-25:

- The hold-back report said "the link goes" on any result that was not significant.
  - Fix: it gives the interval and the smallest gap it can find, and says so only when both ends are within 10 points. Evidence: `test_the_gap_and_what_the_sample_can_find_are_worked_out_right`, checked against a published example.
- orion-mind refuses to mark a turn for more than 600 s, so with a longer stance timeout Prime would not have yielded to Juniper.
  - Fix: replaced by the repeated mark above.
- The report read every thought up to now, so asking again each week could end at a lucky moment.
  - Fix: it stops reading where both groups first reach the chosen size. Evidence: `test_the_holdback_report_says_nothing_early_then_whether_the_picks_differ`.
- With the switch on, Understanding's cites also still Prime's hunger, and nothing said so.
  - Not fixed: named under Risks and in the turn-on steps, because it is Juniper's decision.

First review:

- The migration could not be applied by the step after a pull, because it indexed an existing table.
  - Fix: the index is gone. Evidence: a test runs the repo's own checker on the file.
- Anyone who could reach the route could ask again for a known thought and learn its group.
  - Fix: one answer per thought; a second gets `already_asked`, the same for both groups. Evidence: Postgres test.
- The hold-back report skipped every concern whose stored key also names its family (7 of Prime's 76 picks in the last 7 days). It also counted claims Prime was not shown, and answers that came too late.
  - Fix: it reads the key as Prime writes it, stores the concerns that were shown, and counts only thoughts that read the section. Evidence: a test over the real tables with a real key.
- With the head start, Prime no longer yielded to Juniper, because it learns of her turn from the Mind run.
  - Fix: `POST /turns/live` marks the turn, and the mark ends with the stance, or runs out. Evidence: tests on both sides.
- The turn-on steps did not name orion-cortex-exec.
  - Fix: named here, in `.env_example` and in the README.
- The size of a prompt hints at the group.
  - Not fixed: see the first risk.

## Restart required

Merging needs no restart: off is today's behavior. To carry the code live, these are rebuilt, in this order, each with Juniper's yes: orion-cortex-exec, orion-thought, orion-hub, orion-mind, orion-prediction, orion-explorer, then orion-durable-runs.

## Risks / concerns

- Severity: medium, only when on. `llm_call_usage` is open to Orion and holds each prompt's size. With the picture a prompt is longer, so the sizes hint at the group.
  - How strong: on 29 thoughts of 2026-12-24 the picture would have added about 1,090 characters, or 270 tokens (4 characters a token, an estimate). Prime's prompt already moves by about that much from call to call. A guess from the size alone would be right about 2 times in 3. Closing one column does not end it: `bus_tract` has the same number, and the time a call took hints at it too.
  - It does not spoil the draw. Prime always sees whether the section is there. The hint matters only if Orion looks back and then acts on it.
  - Mitigation: Juniper decides before the comparison. My advice: accept the hint, and ask Orion not to look. With no hold-back there is nothing to hide. I did not take a right away from Orion.
- Severity: medium, only when on. The picture takes the place of Prime's last reading. Something that is only in the last reading is not in the frame any more. It is still stored, and chat still gets it in Prime's block.
  - How much: the last reading is about 510 characters at the middle, the picture 1,300 to 2,250. These figures are from before Expecting; its words make each claim longer, and a version holds at most 8 claims now. No live picture has them yet, so the new size is not measured. Showing both would add about 130 tokens to a prompt of about 13,000. No open concern is lost: held and waiting ones have their own lines. Checked on Prime's real frames too (`scripts/analysis/prime_last_reading_swap.py`): in 16 frames of 2026-12-25, 03:10 to 14:13 UTC, the last reading named a concern 29 times, and each was also named in another section. What is lost is free text. No replay with the model was done: it has to run inside orion-mind, and it takes chat's card. Only the picks since 2026-12-24 have a picture from their own time (20 of the 80 picks of the last 7 days).
  - Mitigation: none built; the design asks for the swap. Juniper decides. My advice: show both, before the comparison starts, because changing it later starts the comparison again.
- Severity: medium, only when on. An event that Understanding cites counts as used, so it no longer makes Prime hungry (`HUNGER_SURPRISES_SQL` in orion-durable-runs drops every event an organ cited). That also happens for a thought the picture is held back from: Prime then has neither the picture nor the hunger. So the switch can make Prime wake less, and the comparison does not show it.
  - How much so far: up to 2026-12-25 the 9 pictures cited 41 events, and none of them was one that hunger counts. In 7 days there were 32 such surprises. Prime used every one of them first, in the middle 40 minutes after it happened. So today no other organ gets there before Prime (over 30 days: 85 of 89, and nobody used the other 4). The stronger reason is the kind: 29 of the 32 are `action_outcome`, which Understanding may not cite (`EXCLUDED_KINDS`; issue #5658 would open it). So it could have reached 3 of the 32 at most, and over 30 days 3 of 89. Prime being first would not protect them by itself: 14 of the 32 waited more than an hour for Prime, one over 5 hours. What can grow is `expectation_result`, a wrong guess: Understanding may cite it, and none is stored yet. With the switch on, `--hunger` shows whether Understanding gets there first.
  - Since PR #5885 a wrong guess is an event that makes Prime hungry, and Understanding answers a wrong guess by citing it. So with the switch on, Understanding may still that hunger before Prime wakes for it. This makes the decision weigh more than the figures above say.
  - Leaving `understanding` out of the rule also changes what the relief learner (a shadow) counts: its cite would no longer be the moment a surprise was used. The rule is one text for both since Orion's second review, so they change together.
  - Mitigation: none built. Juniper decides before the switch. My advice: leave cites by `understanding` out of that rule (`HUNGER_USED_SQL`), at least while the comparison runs.
- Severity: low, only when on. The comparison can look smaller than the effect is. A settled guess is an event in Orion's history, and three misses on one thing are offered to Prime as a thread. Their words come from guesses made with the picture. So a thought the picture is held back from still hears a little of it. Both groups get them.
  - Mitigation: none. Holding Expecting's events back would change main's behaviour.
- Severity: medium. The hold-back report can miss a real effect. With 100 thoughts in each group it finds a gap of about 20 points 8 times in 10, and a smaller one less often.
  - Mitigation: it prints the interval the true gap lies in. It says "the link goes" only when that whole interval is within 10 points. Otherwise it says "not decided", and the choice is Juniper's.
- Severity: low. The hold-back report needs 100 telling thoughts in each group. Prime made 76 picks in the last 7 days, and 3 of 10 are held back, so it takes at least 4 to 5 weeks, and longer if many thoughts cannot tell.
  - Mitigation: it shows no share before then.
- Severity: medium, only when the head start is on. The block in the stance prompt says what Orion held as plain statements, and nothing checks whether a reply then gives an old claim as news. No eval of answers with and without the block exists.
  - Mitigation: the prompt says how old it is and that the message wins. Each such message has a row with its picture, so a reply can be laid beside it later. My advice: build the blind comparison of answers before this switch goes on. The picture to Prime does not wait for it.
- Severity: low, only when the head start is on. If orion-mind restarts during a stance, Prime can think beside Juniper's turn for up to 30 seconds. The same holds for any stance after a Mind run, today too: Prime yields to the Mind run and not to the stance behind it.
  - Mitigation: the mark is sent again every 30 s, and a lost one leaves a log line. The comparison leaves out every thought that started between a message of hers and its stance, and `--progress` says how many per day.
  - Left: a turn that is missing from the turn record can not be seen, so a thought during it stays in. So does a thought that started before her message and ran on into it unstopped: how long a thought runs may depend on its group, so leaving it out could favour one.
- Severity: low, not verified on the running system: how much of the 62 s the head start saves, and whether replies stay as good without the Mind run.
  - Mitigation: one row per message and the timing report. The head start is one switch.

## PR link

This one. Juniper said yes on 2026-12-25 to one draft PR for each part that passed review.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
