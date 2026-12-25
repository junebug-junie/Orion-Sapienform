## Why this exists

Orion keeps asking Juniper things like "Is this the exterminator?" about a neighbor in a T-shirt. She answers no and writes why, for example "this guy is in street clothes and not a uniform". Orion saved those reasons and never used them.

## The broader arc

The design "Your clues as evidence in who-is-this guesses" (`docs/superpowers/specs/2026-11-24-walkway-clue-evidence-design.md`). It wants the reasons Juniper gives to count when Orion guesses who somebody is.

## What came before

- PR #3300 stopped Orion from guessing a child's name for a grown-up. This works the same way and sits beside it.
- PR #3862 did the same for somebody with a stroller or a dog. This follows its rules: it can drop a question and never picks a name.
- PR #3902 tested jackets, hair and shorts and found nothing usable. This tests a clue that one did not, and it works.

## Related tickets

- The request to use Juniper's written reasons when Orion guesses who somebody is (issue #3768, closed). This is its second working clue.
- When a clue drops a question, only a log line says so (issue #3904, closed). That is also true here.

## What this changes

- Orion no longer asks "Is this the exterminator?" about somebody in street clothes, or "Is this a neighbor?" about somebody in a uniform.
- Orion learns who wears a uniform from each person's own album. There is no list to keep.

## What this does not do

- It never names anybody, and it cannot tell one uniform from another. A delivery person can still be taken for the mail carrier.
- It removes about 1 in 12 of the wrong questions Juniper has answered. Most wrong questions stay.
- It is not free: it will also drop about 2 in 100 right questions.
- It does nothing on the office camera, or where too few people are known.
- It is not verified on the running system. It needs a deploy.

## Summary

- `orion/vision/uniform_read.py`: a stored body vector read against "work uniform" and "street clothes". Text vectors are committed, no model is loaded.
- `vision_person_model.uniform_against`: compares a group with the album days of other people of the same kind on that camera.
- A question is dropped. A "probably X" becomes a question.
- The nightly check now reports the rule beside its own counts (`metrics.uniform_veto`): results with it on, each person's median, which unnamed groups it speaks against and why, and its cost on new album days.
- `VISION_PERSON_UNIFORM_VETO_ENABLED=true`; false is the old behavior.
- A replay with a strict pass mark, and the measured results in the design page.

## Outcome moved

Replay on 404 answered cards (118 yes, 286 no): 23 dropped, all "no", 0 "yes" lost. By luck: 0.0003. The stroller and dog rule drops 0 of the same 404 today.
The 404 are the answered "Is this X?" cards. "Are these the same person?" cards are not in it.

| Dropped, all "no" | Every album day | Only days before the card |
|---|---|---|
| Asked about a uniform wearer, group in street clothes | 11 (10 about one person, 1 about another) | 11 (9 and 2) |
| Asked about somebody in street clothes, group in a uniform | 12 (six people, 1 to 3 each) | 12 (six people, 1 to 4 each) |

Second measure, harder: the nightly check guesses each of 405 groups Juniper named as if unnamed. The rule drops 12 guesses: 9 wrong and 3 right.

After Orion's third review (own days count from 5): on 416 cards, 23 dropped with every album day and 22 with only days before the card. All "no".

## Current architecture

`attribute()` in `orion-sql-writer` picks one guess per unnamed camera group. The age rule and the stroller and dog rule can remove it.

## Architecture touched

`orion-sql-writer` person model only. No bus channel, table or schema.

## Files changed

- `orion/vision/uniform_read.py`, `uniform_text_vectors.json`, `scripts/generate_uniform_text_vectors.py`: the read
- `services/orion-sql-writer/app/vision_person_model.py`: the rule and its place in the cycle
- `services/orion-sql-writer/app/settings.py`, `app/vision_individuals_loop.py`, `.env_example`, `README.md`: the switch and docs
- `services/orion-sql-writer/evals/run_uniform_veto_replay_eval.py` and its test: the replay
- `services/orion-sql-writer/evals/run_person_recognition_eval.py`: the nightly check reports the rule
- `docs/superpowers/specs/2026-11-24-walkway-clue-evidence-design.md`: results
- Tests beside each

## Schema / bus / API changes

- Added: log line `person_uniform_veto`; cycle counts `person_uniform_judged` (guesses the rule could speak about), `person_uniform_unread`, `person_uniform_vetoes`, `person_uniform_veto_dropped`, `person_uniform_veto_error`; key `uniform_veto` in the `metrics` of a `vision_person_model_eval` row
- Removed: none
- Renamed: none
- Behavior changed: some unsure guesses are not written, and some accepts become unsure
- Compatibility notes: none

## Env/config changes

- Added keys: `VISION_PERSON_UNIFORM_VETO_ENABLED=true` (orion-sql-writer)
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: yes
- local `.env` synced: yes
- skipped keys requiring operator action: none

## Tests run

```text
tests/test_vision_person_model.py with a throwaway Postgres: 121 passed, 0 skipped
orion/vision/tests/test_uniform_read.py, tests/test_no_personal_terms.py, evals/test_uniform_veto_replay_eval.py: 14 passed
Before the review fixes, 7 deliberate breaks of the rule: each turned at least one test red
After Orion's review, 14 deliberate breaks of the new reporting: each turned a test red
```

## Evals run

```text
PYTHONPATH=. python services/orion-sql-writer/evals/run_uniform_veto_replay_eval.py   (live database, read-only)  exit 0
PYTHONPATH=. python services/orion-sql-writer/evals/run_person_recognition_eval.py --live ...   (read-only, no --write)  exit 1
  2 wrong accepts, the same with the rule off and on, again on 2026-12-25 with the last changes (405 groups). The check first failed on 2026-12-24 (1 wrong accept), before this change ran.
  The new cost measure, tried on album days since 2026-12-01: held against the right person on 5 of 273, "ok".
Rerun the replay after Juniper's first labelling sitting (PR #5913, merged), because her answers there join the albums this rule reads.
```

## Docker/build/smoke checks

```text
Text vectors generated in the orion-vision-host image, without network.
No service image was built. Cost on live data: 0.15 s to read and 0.7 s to decide, in a pass that scores for 13 to 24 s.
```

## Review findings fixed

- Finding: a failed query in the new step could lose the whole cycle.
  - Fix: the query is in a savepoint and only runs when needed.
  - Evidence: the live-cycle test now breaks the SQL and the guesses still land.
- Finding: one uniform wearer sits near the cut-off, and a few odd days would reverse the rule for them.
  - Fix: a gap between the two kinds where nothing is claimed.
  - Evidence: `test_uniform_against_claims_nothing_about_somebody_between_the_two_kinds`
- Finding: an accept that two rules speak against was dropped, not weakened.
  - Fix: decided from the band before either rule. Two people accepted stays a question, so it is dropped, and the README says so.
  - Evidence: `test_uniform_veto_beside_two_accepts_and_beside_the_clue_veto`
- Finding: the replay did not use the live album, and its pass mark was too easy.
  - Fix: it uses `load_album`, and needs 10 drops, at most 2% of yes answers lost, and a result luck does not explain.
  - Evidence: `evals/test_uniform_veto_replay_eval.py`
- Finding: the nightly check does not apply this rule.
  - Fix: after Orion's review it reports the rule beside its own counts. Its pass mark is unchanged.
  - Evidence: `test_eval_reports_the_uniform_arm_the_kinds_and_who_was_dropped`
- Finding (Orion): the planned check on later answers could not work. A dropped question is never asked, so never answered.
  - Fix: the nightly check counts how often the rule speaks against the right person on album days from 2026-12-25 on.
  - Evidence: `test_the_rule_is_judged_on_album_days_after_it_was_tuned`

- Finding (second code review): that count let a person's new days lift their own bar, so a slow drift read as free. It also hid one badly hurt person among many.
  - Fix: each day is judged by the days before it, only where the rule can speak, with a verdict per person.
  - Evidence: `test_the_rule_is_judged_on_album_days_after_it_was_tuned`, `test_one_badly_hurt_person_is_not_hidden_by_the_others`
- Finding (second code review): the nightly list of groups ignored names Juniper had already ruled out.
  - Fix: it uses her answers, as live does.
  - Evidence: `test_eval_leaves_out_a_name_juniper_already_ruled_out`
- Finding (second code review): an error in the uniform read would lose the whole nightly row.
  - Fix: only this report is lost, with the reason in it.
  - Evidence: `test_eval_keeps_its_row_when_the_uniform_read_fails`

- Finding (Orion, round 2): nothing told "the rule is blind" from "there was nothing to say", and no bar showed what it rests on.
  - Fix: live counts of judged and unread groups, an error when nothing can be read, and `bars` and `spread` in the nightly row.
  - Evidence: the live-cycle test, `test_the_report_names_the_days_each_bar_rests_on`. On live data 441 of 459 guesses can be judged and 28 would be vetoed.
- Finding (third code review): the list of bars missed people with no days on a camera, and the blind error came late after a change of body model.
  - Fix: every person and camera is listed; unread groups are counted from the first one.
  - Evidence: the same two tests

- Finding (Orion, round 3): a person could be judged from 5 album days, but their own days protected them only from 20. One uniform wearer was held against on 3 of their 17 days.
  - Fix: own days count from 5 on a camera. That is now 1 of 17.
  - Evidence: `test_five_own_days_on_a_camera_already_loosen_the_bar`
- Finding (Orion, round 3): an error in a later part of the nightly's uniform report would still have lost the whole row.
  - Fix: every part is guarded.
  - Evidence: `test_eval_keeps_its_row_when_any_part_of_the_uniform_report_fails`, six parts
- Finding (Orion, round 3): the live counts are only in the container's log, which the deploy throws away.
  - Fix: the nightly row has `street_groups`, `street_guesses`, `street_judged` and `street_unread`. Today: 450, 450, 426 and 0.
  - Evidence: `test_eval_reports_the_uniform_arm_the_kinds_and_who_was_dropped`
- Finding (Orion, round 3): the two lines are plain numbers, and new text vectors could move the scale under them unseen.
  - Fix: a test pins the committed vectors and says to measure the lines again.
  - Evidence: `test_new_text_vectors_mean_measuring_the_two_lines_again`

- Finding (fourth code review): the cost verdict would have crashed for good after 1,030 judged days, about mid-March 2027.
  - Fix: the chance is worked out in logs.
  - Evidence: `test_the_cost_verdict_survives_thousands_of_days_and_names_the_newest_kind`
- Finding (fourth code review): the row could name a person's old kind, and the README misread "none judged" as blind.
  - Fix: the newest day decides; the README says what each count means, and that they do not prove the live rule runs.
  - Evidence: the same test

## Restart required

Save the old container's person-model log lines first: the restart throws them away, and they are the only "before".

```bash
docker compose --env-file .env --env-file services/orion-sql-writer/.env -f services/orion-sql-writer/docker-compose.yml up -d --build
```

## Risks / concerns

- Severity: low
- Concern: the rule was tuned on the same answers it was tested on, and most "no uniform" drops are about one person.
- Mitigation: the nightly row says "ok", "costs too much" or "too few days". The switch turns it off.
- Concern: nothing alerts when that row says "costs too much". Somebody has to read it.
- Concern: the switch is all or nothing. The row names who is over the limit, but there is no off switch per person.
- Concern: a slow change in how one person dresses is accepted sooner now that their own days count from 5, so the cost check will notice it later.
- Concern: what somebody wears is learned from as few as 5 days. One uniform wearer read as street clothes on their first two such days. Nothing was held against them then.
- Concern: groups whose question was dropped are named less often, so the nightly cost may read a little low.
- Concern: a dropped question leaves no row of its own at the moment it is dropped. The nightly row lists the groups once a day.
- Concern: a red nightly check triggers nothing. Its exit code only reaches a log file. It is red since 2026-12-24 because a delivery person is taken for the mail carrier, which this rule cannot fix.
- Concern: the two uniform wearers seen least reach a cost verdict only after about 7 weeks and 4 months.
- Concern: the album is 10 weeks old. No change of season has been tested.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5906

🤖 Generated with [Claude Code](https://claude.com/claude-code)
