# Orion's timeline keeps the words of a topic raised in chat

## Why this exists

When Juniper raises something in chat, Orion's timeline stores it as an open concern. It stored only an id, such as `open-loop-…`, and never the words. So Orion could see that something was open, but not what it was. All 321 concerns stored so far are like this.

## The broader arc

This belongs to the causal geometry work (issue #3291) and its reading-and-beliefs branch, which is trying to make sure that what Orion compares and learns from is what it claims to be.

## What came before

- PR #5688 made the reading comparison count the concerns it had to skip because they had no words. This removes that comparison.
- PR #5799 guards the view where Orion can see those counts. The view is unchanged here.

## Related tickets

- Fixes #5705 (issue #5705): every concern in Orion's timeline is stored without its words.
- Issue #3291: the arc this belongs to.

## What this changes

A topic raised in chat from now on is stored with its words, so Orion's day summary and letters can name it. A concern that is still open gets its words the next time it is raised.

Articles Orion reads are no longer compared with open concerns. They never were in practice, because no concern had words. With words, every open concern would have been offered to every article, however unrelated. Juniper chose this on 2026-12-23.

## What this does not do

It does not fill in the 321 old concerns. It does not change what counts as a concern. Items that come from Orion's own sensors, not from chat, still show only an id.
## Summary

- The query behind `attention_loop_raised` never selected `description`. The adapter read it, and its unit test handed it one, so the gap was invisible. The query now selects it.
- A chat turn can also select an item from Orion's own concept store. One sensor name was 1,061 of about 1,190 chat raises in 60 days. Naming it under "Threads with Juniper" would be false. So words are kept only for the six types whose 104 chat rows were all read and were all her topics, mostly reworded. Any other type, a new one too, keeps its words only when the phrase is in Juniper's message.
- Open concerns, and the "no nearness cutoff" path only they used, are removed from reading resonance, its citation lookup and its eval.
- The `chore` query now selects the two columns its adapter reads. No stored value changes: the adapter's fallbacks gave the same ones.

## Outcome moved

Chat topics on Orion's timeline go from 0 of 321 named to named when raised. UNVERIFIED live until the first one after deploy.

## Files changed

- `services/orion-durable-runs/app/temporal_self_sources.py`, `orion/temporal_self/sources.py`
- `orion/world_pulse_read/resonance.py`, `resonance_retrieval.py`, `resonance_findings.py`
- `services/orion-hub/evals/run_reading_resonance_eval.py`, `services/orion-hub/scripts/outreach_world_topics.py` (comment only)
- Tests, the test database helper, the resonance design's budget line, and this report

## Schema / bus / API changes

- No schema change. The reading packet's free-form counts no longer hold `concerns_without_words`, so that column of `orion_scope.reading_comparison` is NULL for new rows. The view's SQL is untouched.

## Env/config changes

None.

## Tests run

```text
Timeline on a throwaway Postgres 15, concern stored end to end:   1 passed (fails without the fix); the version
  with a real prompt and a second raise passed in CI (it was not run locally)
orion/temporal_self sources + arcs, world_pulse_read, orion_day:   552 passed, 1 skipped
durable-runs: every query against its adapter, chronicle:          82 passed
```

The new check compares the columns every timeline query selects with the fields its adapter reads. It would have caught this bug.

## Evals run

The resonance replay was not rerun. In live data nothing was ever offered through the removed path.

## Docker/build/smoke checks

UNVERIFIED live. Proof after deploy: the next chat-raised row in `temporal_self_arc` of kind `concern` has a `subject_label`.

## Review findings fixed

- Finding: an internal sensor name would have been shown as a thread with Juniper.
  - Fix: internal types need the phrase in Juniper's message.
  - Evidence: `test_a_loop_from_orions_insides_is_not_named_as_her_words` and the Postgres test.
- Finding (Orion): a list of internal types would let a new internal type be named as Juniper's words.
  - Fix: a list of allowed types instead, and a test that fails if another detector writes one of them.
- Finding (Orion): the prompt check, and a wordless concern getting words later, had no end-to-end test.
  - Fix: both are in the Postgres test. The second also has a unit test.
- Finding (Orion): the column check accepted a name that was only in a filter or a string.
  - Fix: it reads the query's own column list.
- Finding: two comments and one docstring were wrong or stale.
  - Fix: corrected.

## Restart required

`orion-durable-runs` and `orion-hub` need a rebuild.

## Risks / concerns

- Severity: Medium. These words are marked as Juniper's chat, but nothing checks that mark when Orion writes to GitHub. The gates there look for people's names and for longer copied text. The gap is older than this change, since Orion's letters already read whole chat turns, but these short phrases now appear in more places. Mitigation: none here; raised with Juniper.
- Severity: Low. The attention trace does not record whether an item came from the chat or from Orion's insides, so internal items still count as concerns. The situation detector also feeds the chat frame. It writes the type `other`, and such an item can be retyped to `plan` or `belief` from words in the message. None of the 104 rows was one, but one could be named wrongly. Taking `other` off the list was considered and refused: it would drop the words of 12 of 15 real topics and still let a retyped item through. A full fix needs a new column on the trace that names the detector. **Decision: no ticket.** Nothing is wrong live, and this repo keeps tickets for things that are. Nothing watches for it either. The check is to read the `description` of chat-scope `attention_salience_trace` rows typed `other`, `plan` or `belief` that match a real chat turn. A situation label there (a phase change, an audience mode, an affordance) is the moment to open one.
- Severity: Low. A paraphrased chat topic typed as `concept` stays an id. That was 5 topics in 60 days at most.
- Severity: Low. An old reading that cited a concern shows no finding. That was already so: the removed lookup matched only open concerns, and the 3 open ones have no words and no body.
