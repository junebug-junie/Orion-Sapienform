# Curiosity findings as Prime intentions (superseded)

**Status:** SUPERSEDED, 2026-12-08. Do not build anything from this file. The program decision is `2026-12-07-motive-from-the-mesh-design.md` (revision 2). Findings do not become acts. A finding ends in a bet on a measurement Orion did not write, and only a missed bet can become a need.
**Withdrawn asks:** the earlier ask to Juniper, "branch and start Patches 0 + 1 together", is withdrawn. Patch 0 (the `orion_finding_action` link path), Patch 1 (the `shown_count` stamp), and Patch 2 (the `finding:` adapter and the wider `notes_only`) are not to be built.
**Full earlier text:** the proposal, Juniper's review amendment, the program cut, and rev 1 of the program decision are in git history at commit `de53c6aab5` on this branch. This file keeps only what an implementer still needs: the corrections below.
**Live fact that outlives Patch 0:** Prime's take-on acts (`intention:%`) link to no output by any path: 16 of 16 read `no_link_path` in `act_downstream_use` on 2026-12-08. `ARC_SOURCE_TABLES` has no intention table, and no reader uses `correlation_id` for Prime acts, so stamping that field alone changes nothing readable. The fix is the read-side recompute join described below, not a new stamp. That is issue #4661, linked from epic #3434.

## Corrections still in force

These were wrong in the original proposal. They stay true for any later design that touches the same code.

The join in Patch 0 matches nothing. Hub already stores a correlation id on `orion_project_step`. That id is `intention_correlation_id` (`orion/schemas/intention.py`): a `uuid5` of `orion:intention:<concern_id>`. It is not the carry turn's id. Prime opens the grammar act with no correlation id (`orion/mindloop/runtime.py`, `_open`). A join on `grammar_acts.correlation_id` hits zero rows. The join that works recomputes that same id from `object_ref` (`intention:<concern_id>`) and matches the close row on it. Only a take-on that actually closed a step can become linked. Expired, let-go, and never-run acts stay unlinked. Acceptance check 1 overreaches when it says the unlinked count falls by all 15.

Patch 0 item 2, a new `TemporalSourceKind`, is a new producer of experience. It is not "read-side, no behaviour change." A source kind that no prompt reads is another unread register. The consumers are named below. They ship in the same patch as the write, or the kind waits.

Patch 1 reads `shown_count` backwards. In `naming_due` (`orion/personality/naming.py`), a disposition with no naming history is due for a name when `shown_count` is 0. Raising that counter, with no naming-log row, takes it out of the queue. The later re-ask reads `evidence_count` off the naming packet, not this column. The only writer today, `apply_namings` (`orion/personality/graph.py`), increments it when a naming attempt is applied, including a refusal. The column means "times naming was applied." The store write replaces the whole row (`shown_count = EXCLUDED.shown_count` in `personality_store.py`). A small POST that sends only the new count can wipe the disposition. Nothing dedupes `(disposition, turn)`. Do not stamp the prompt onto this column. If "times a tending line reached the prompt" is still worth having, it is a new column, and it is a different loop from this bridge. It does not belong in the first patch.

The act-shaped clause needs no Neo4j migration. The read query only returns `focus_disposition` (`disposition_cypher` in `orion/curiosity/focus.py`). The write instructions are `_outcome_section` in `orion/curiosity/kickoff_prompt.py`, near the Cypher template. The line numbers in Patch 2a (`focus.py:608-611`) are the focus blurb, which tells the model what to say and does not write the node. Both texts change together. A second free-text property is still the wrong shape. The contract below replaces it.

`_deliver_notes_only` writes `orion_project_step` itself. It refuses any other source, and it requires a project id and a workdir (`services/orion-hub/scripts/intention_order.py`). For a project step, `produced` comes from git: a new commit hash is 1, anything else is 0 (`step_close_from_heads` in `orion/dig/project.py`). Widening the source set does not create a finding branch. Nobody in the proposal turns the carry turn's reply into `artifact`.

"No new write path" is true about the route name. `notes_only` already ships. It is a new population entering a turn that already runs Bash with permissions bypassed. That is a new power, and question 5 stays open at that size.


Two more from the original research, still true:

- `shown_count` is 0 on all 13 active choice dispositions. That is because it counts namings applied, not prompt showings. It is not dead bookkeeping.
- Across 302 findings in 30 days, `novelty` tops out at 0.256. A novelty gate would have selected nothing.
