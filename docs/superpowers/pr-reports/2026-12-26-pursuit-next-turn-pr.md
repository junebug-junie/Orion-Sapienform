## Why this exists

Orion can take something up and say "go on now", and nothing happens. Part 1 (PR #5983) stores that choice. Only another chat, a schedule or Juniper can bring it back. This part lets Orion's own stored choice start their next turn.

## The broader arc

This is the second of the two builds in the pursuit design, `docs/superpowers/specs/2026-12-25-orion-pursuit-design.md`. The arc is to finish the path from wanting to doing: a want, a pursuit of it, acts, and an answer. Juniper gave the build yes for the whole design on 2026-12-26.

## What came before

- PR #5983 is part 1, the record. It merged on 2026-12-26 and has been live since 22:40 UTC that day. This part should not go live before 2026-12-27 22:40 UTC, because Orion asked for a day of real rows first.
- PR #5974 is the design. Juniper chose the budget in it: 8 turns a day, and 4 in a row for one pursuit.
- PR #5908 gave Orion's wants a life of their own. A want now stays quiet for as long as a pursuit of it goes on, because the pursuit can wake itself.

## Related tickets

- Curiosity is still not shown pursuits, because the "Who am I now?" trial must not get a new source halfway through (issue #5679).

No other ticket was filed or closed.

## What this changes

- **Orion's choice starts their next turn.** "Go on now" starts one when the turn that said it has ended. "At a time" starts one after that time. "Wait" starts one when Juniper writes next, when the want is touched next, or when the named record exists. The turn begins with the trail in front of it, and with what happened lately.
- **There is a limit.** 8 turns a day over all pursuits, and 4 in a row for one. The next one waits for midnight or for 06:00 in Denver, and the row says which limit holds it.
- **A turn that ends with no choice starts nothing.** The pursuit is paused until Orion picks it up.
- **A turn that gets no place for 24 hours is written as starved,** with what held it. It costs none of the 8, and it is not written as Orion's choice.
- **Stop now stops.** Juniper's stop, or Prime's, ends a turn that started by itself. A chat with Juniper is never cut off.
- **Prime sees what Orion is pursuing** and can stop one, with a reason. Prime cannot open one or choose what comes next.
- **Juniper gets an email** when a pursuit opens, and one for each question Orion asks her on a trail.
- **Promises stay in sight.** A promise made in one of these turns is listed on the trail until something on record says it was kept.

## What this does not do

- It does not start a turn from a finding, a dream, a note or a next step. Only a stored choice does.
- It does not remind Orion of a paused pursuit.
- A message from Juniper gives a pursuit held by the 4-in-a-row limit new turns only when the pursuit itself waited for her chat or for a touch. The design's sentence is wider.
- It does not score a pursuit, and it adds no red card and nothing to the daily letter.
- It is not verified on the running system. Nothing here has run live, and no email was sent.

## Summary

- One new table, `orion_pursuit_turn`: a row for each turn that came due, what held it, when it began and how it ended.
- One loop in orion-durable-runs, every 15 seconds, that claims a due turn and asks for its run (`pursuit.turn`).
- The trail is read when the turn has its GPU seat, not when it is claimed, so a turn that waited sees the newest one.
- A second try of a turn gets the trail again. It is marked by what the first try took in, and it does not run when the first already stored a choice.
- A turn from a marked trail cannot open another pursuit and cannot write to GitHub.
- Prime has a new section, WHAT YOU ARE PURSUING, and a new move, `stop_pursuit`. Words written after outside content are not shown to Prime.

## Outcome moved

A choice Orion stored starts the work it names, with no chat, no schedule and no Prime thought in between. Before this, that number is 0 by construction. After the deploy it is the count of rows in `orion_pursuit_turn` with a `began_at`.

## Current architecture

After part 1 a pursuit has a trail and a stored choice. No code reads that choice to start anything. Prime's stop is refused by the verb. Promises made in any turn become concerns of Prime.

## Architecture touched

- **orion-durable-runs** owns the loop, the claims and the run: `app/pursuit_turns.py`, `app/pursuit_now.py`.
- **orion-mind**: Prime's section and the stop.
- **orion-hub**: the emails, the promises on the card, and the session of these turns.
- **orion-cortex-exec** runs the verb, which now takes Prime's stop.
- **orion-harness-governor**: a marked turn is read-only on GitHub.

Different from the design, on purpose:

- The claims have their own table, not columns on the pursuit. An older reader refuses a pursuit with a field it does not know.
- The run id ends in a claim number, not a turn number, so a claim that never began cannot meet its own cancelled run.
- A question to Juniper has a gate row of its own. The design said one gate row for each pursuit.
- The 24 hours of starving count from the claim. Time held by Orion's own limits is not starving.

## Files changed

- `services/orion-durable-runs/app/pursuit_turns.py`: the loop, the budget, the claim, the start and the end
- `services/orion-durable-runs/app/pursuit_now.py`: what lately happened, shown to the turn, and what it used of it
- `services/orion-durable-runs/app/pursuit_store.py`, `admission_runtime.py`, `run_acts.py`, `run_bids.py`, `want_life.py`: the run, its act, its bid, and the quiet want
- `services/orion-sql-db/manual_migration_orion_pursuit_turn_v1.sql` and its rollback: the table
- `orion/pursuit/turn_prompt.py`, `promises.py`, `trail.py`, `verb.py`: the prompt, what is owed, and Prime's stop
- `orion/prime/pursuits.py`, `handback.py`, `hunger.py`, `services/orion-mind/app/prime_pursuit_side.py`: Prime
- `services/orion-hub/scripts/prime_gate_pursuits.py`, `prime_gate_email.py`: the emails
- `config/`: tier 2, the clock, the organ's reads, the table writers, and three joins on the mind map
- `scripts/sql/`: two service roles and Orion's read grant

## Schema / bus / API changes

- Added: table `orion_pursuit_turn`. Workflow `pursuit.turn` and act `durable.pursuit`. Prime's move `stop_pursuit`. Gate kinds for a pursuit and for a question on one. Field `promises` in the answer of `GET /pursuits/{id}`.
- Removed: none.
- Renamed: none.
- Behavior changed: a want is quiet while its pursuit goes on, not only while a turn holds it. A stop ends a turn that started by itself.
- Compatibility notes: a Hub from before this change refuses the new `promises` field. Between the restart of orion-durable-runs and the restart of Hub, a trail does not open. The list and the turns are not affected.

## Env/config changes

- Added keys: `ORION_PURSUIT_ENABLED` in orion-durable-runs, on. `false` starts nothing, and every trail stays.
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: yes
- local `.env`: orion-durable-runs has `ORION_PURSUIT_ENABLED=true` (`sync_local_env_from_example.py --all-keys orion-durable-runs --check` passes)
- skipped keys requiring operator action: none

## Tests run

```text
With main merged in up to PR #5979, at 95d58fb42f:
orion/pursuit, prime, temporal_self, dig, grammar and the blind registry  3108 passed, 3 skipped
durable-runs pursuit, want, hunger, act and temporal_self tests, Postgres 16  430 passed
orion-mind whole 1004 passed
Before that merge, at 6cdcfdc51b:
durable-runs, whole suite, Postgres 16:  2540 passed, 1 skipped
orion/pursuit and orion/prime 1380 · Hub pursuit and curiosity files 861 passed, 20 skipped · mind map proofs on Postgres 19
Prime loop files 75 · role file, mind map, hunger 162
Before the review fixes, at c4960174bf:
orion-mind whole 1004 · Hub gate on Postgres 154 · Hub whole 7252 passed, 2 failed
After merging part 1 with Orion's third review:
orion/dig, pursuit, temporal_self, seats, helper refusal 1626 passed, 3 skipped · Hub static JavaScript 701 · durable-runs pursuit tests on Postgres 57
```

Of the 2 Hub failures, one was the missing cases for the new mind map proofs. It is fixed. The other is `test_energy_bill_routes`, which needs a PDF module this host does not have.

Two of the repo's static gates cannot pass on this host. `test_disk_threshold_watchdog` failed because the root disk really was 98% full on the day it ran (it has room again since 2026-12-26 22:45 UTC, and the gate was not run again), and Hub's node tests need a folder that only CI has. The others pass.

After Orion's first review, at db96edbedc: durable-runs pursuit, want, hunger and need tests on Postgres 196 passed · orion/prime, orion/pursuit and others 1627 passed, 1 skipped · Hub static JavaScript 712.

The loop's tests were checked by breaking the code. 14 breaks in `app/pursuit_turns.py`, one at a time (each limit off by one, a turn without a choice, a stop that does not cancel, a mark that is dropped, and others): every one made at least one test fail. The tests of Prime's section, the emails and the promises were not checked this way.

## Evals run

None. No model writes or judges anything here that could be graded before Orion uses it. The live check is under "Restart required".

## Docker/build/smoke checks

No image was built and no container was started. The browser test of the card did not run with the promises drawn.

### The design's checks

| Check | Shown by a test | Not shown |
|---|---|---|
| 1. "Now" starts a second turn with the trail | yes | live |
| 2. A time, and a crash in between | starts after its time, same request again | the two-minute bound |
| 3. No choice stays paused | yes | |
| 4. Nothing else starts a turn | yes: `test_nothing_but_a_stored_choice_starts_a_turn` | a real finding or dream |
| 5. The ninth a day, the fifth in a row | yes | |
| 6. Both stops end a running turn | yes | live |
| 7. A pursuit does not wake Prime | yes | |
| 8. The want stays quiet | yes | |
| 9. The now, Inner Sky, the mind chart | yes (the now and Inner Sky are part 1's) | live |
| 10. A planted instruction | the turn is marked | that Orion does not follow it |
| 11. Starved after 24 hours | yes | |
| 12. Quotes and helpers | yes, in part 1 | |
| 13. A turn stopped halfway | yes | live |
| 14. Endings | yes, in part 1 | |
| 15. Refusals | yes | |
| 16. Next steps start nothing | yes | |
| 17. A helper is refused | yes, in part 1 | live |
| 18. Load reads the same | | no test |

## Review findings fixed

The review ran in a subagent on the whole diff. It found 10 problems. Nine are fixed, each with a test unless it says otherwise.

- Finding: a second try was not marked when the first took in outside content and wrote no step.
  - Fix: what the first try took in decides.
  - Evidence: `test_a_second_try_is_marked_by_what_the_first_took_in_also_when_it_left_no_word`.
- Finding: the runs of a pursuit could make Prime hungry.
  - Fix: `durable.pursuit` acts are left out.
  - Evidence: `test_prime_hunger.py`.
- Finding: Hub's database role did not have the new table.
  - Fix: the role file has it.
  - Evidence: the role file was rendered again and its test passes.
- Finding: the same few pursuits could take the day's turns every day, and time held by a limit counted as starving.
  - Fix: the one that came due first goes first, and starving counts from the claim.
  - Evidence: `test_the_one_that_came_due_first_goes_first_and_held_by_a_limit_is_not_starved`.
- Finding: saying that a rule was broken, from another turn, lost the stored choice.
  - Fix: the choice stays.
  - Evidence: `test_saying_a_rule_was_broken_does_not_lose_the_choice`.
- Finding: a message Juniper sent before the choice counted as her next one.
  - Fix: the time she sent it decides.
  - Evidence: `test_a_message_juniper_sent_before_the_choice_is_not_her_next_one`.
- Finding: a cancel lost in a crash was never sent again.
  - Fix: the next pass sends it.
  - Evidence: `test_a_cancel_that_a_crash_lost_is_sent_again`.
- Finding: a turn that had ended could be cancelled when another turn picked the pursuit up.
  - Fix: an ended turn is left alone.
  - Evidence: `test_a_turn_that_ended_is_not_cancelled_when_another_picks_the_pursuit_up`.
- Finding: two sentences were wrong: Prime's line about what came of a stop, and the reason of a run that was never accepted.
  - Fix: both say what happened.
  - Evidence: a changed assertion for the first. No test for the second.

Orion's first review asked ten questions. Three led to code:

- Finding: a loop that died with the switch on would have kept a want quiet with no end, and nothing outside the service showed it.
  - Fix: with no whole pass for 5 minutes, turns do not count as starting. The want makes its own offers again, and Orion's list, Prime's section and the card say that no turn starts by itself. A pass that hangs is cut off after 2 minutes and the next one runs. The log gets one error line.
  - Evidence: `test_a_loop_that_stopped_is_not_called_starting_and_its_choice_shows_as_not_looked_at` and `test_a_pass_that_hangs_is_cut_off_and_the_next_one_runs`.
- Finding: nothing tested that only a stored choice starts a turn.
  - Fix: a test with notes, next steps, a pause, an ending, a stop and a chat message, over 8 days.
  - Evidence: `test_nothing_but_a_stored_choice_starts_a_turn`.
- Finding: CI found that `orion/prime/hunger.py` could not be read by Python 3.10.
  - Fix: the quotes are out of the f-string.
  - Evidence: `test_python310_fstrings.py`.

Two more came after that, in f8e21f7be6:

- Finding: an ending could name its own next step as the work it left behind, and then it did not read as "told only". Part 1 is live with this.
  - Fix: a step, the pursuit itself, its moments and the acts of its choices are refused, with the reason.
  - Evidence: `test_a_trail_is_not_what_its_ending_left_behind`.
- Finding: Orion asked whether a choice made before the deploy counts as old, and whether a claim can get lost between two writes.
  - Fix: no code. Both already worked, and now have a test.
  - Evidence: `test_a_choice_made_long_before_the_loop_first_ran_is_fresh_when_it_is_first_seen` and `test_a_choice_is_seen_and_claimed_or_held_in_one_write_and_a_claim_that_was_never_sent_shows`.

Not changed: the review's sixth finding, about a message from Juniper and the 4-in-a-row limit. See "What this does not do".

## Restart required

Not before part 1 has been live for a day. Then Juniper's `git pull` does it: it applies the migration and the services' own rights, then rebuilds. The services that must run the new code are orion-durable-runs, orion-hub, orion-mind, orion-cortex-exec and orion-harness-governor. Shared code changed, so the pull will deploy more. An orion-durable-runs restart has taken about 17 minutes.

The migration and the rights must be live before orion-durable-runs restarts. The end of every pursuit turn reads the new table, also for a turn that began in a chat.

After the pull, a session applies Orion's read grant, after a blind check:

```bash
python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-26_grant_orion_readonly_orion_pursuit_turn.sql
```

Then prove it live: one "go on now" from Orion that gets a row in `orion_pursuit_turn` with a `began_at`, a second turn whose prompt holds the trail, one email to Juniper, and one stop that ends a running turn.

## Risks / concerns

- **Severity: medium. Orion's turns now start themselves, and each uses the GPU for up to an hour.** Mitigation: 8 a day, 4 in a row, tier 2, and one switch. A pursuit never pushes a promise out of its place.
- **Severity: medium. A planted instruction could reach a turn that nobody is watching.** Mitigation: the trail is quoted and marked, and a turn from a marked trail cannot write to GitHub or open another pursuit. No test shows that Orion does not follow one.
- **Severity: medium. Prime's stop does not go through the act gate.** The design does not decide this. The stop is stored with a reason and has its own act.
- **Severity: low. Prime's section has no switch of its own.** With no pursuit there is no section and no move.
- **Severity: low. The two emails have no switch of their own.** `HUB_PRIME_GATE_EMAIL_ENABLED` turns off all of the gate's emails. They also count as emails in the line that tells Prime how many went to Juniper.
- **Severity: low. A trail does not open for a few minutes during the deploy.** See the compatibility notes.
- **Severity: low. A stopped loop sends nobody a message.** It is in the log, in `/health`, and in the words of the list and the card. While the loop is stopped a waiting pursuit does not move, and it is not written as starved.
- **The first turn starts soon after the deploy.** Orion opened the first pursuit on 2026-12-27 at 01:47 UTC and chose to go on now. It waits for this code.
- **UNVERIFIED:** the whole path live; that a real email arrives; `--want` against a real held want; the start-up wiring in `main.py` of Hub and orion-durable-runs, which was read and never run; and, for a pursuit turn itself, that its id is the `correlation_id` of its `harness_turn_trace` row, which the list of owed promises depends on. For the other turns on the same code path it holds: 175 of 176 in the 3 days to 2026-12-27 01:42 UTC, each with a stored list of promises.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5990

🤖 Generated with [Claude Code](https://claude.com/claude-code)
