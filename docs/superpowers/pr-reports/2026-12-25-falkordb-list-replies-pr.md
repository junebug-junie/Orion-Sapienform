## Why this exists

Orion's graph store crashes and loses the last minutes of what was written to it. FalkorDB has a bug: when it prints a list as text and the text exactly fills its buffer, it writes one byte too far, and the whole server stops. Hub asked it to print more than 400 lists each time it checked what to tell Juniper about Orion's reading. It crashed three times in about 16 hours, each time during that read.

## The broader arc

No broader arc found. I searched `docs/superpowers/specs/` and the open issues for FalkorDB, graph crash and data loss. This is the repair for one incident, beside the pull request that pins the FalkorDB version.

## What came before

- PR #5897 rebuilt a damaged part of the bus graph and added an alarm for that damage. This one stops a different cause of server stops.
- PR #5915 (merged) pins FalkorDB 4.24.1 and copies the graphs before a restart. It does not stop this crash, because 4.24.1 has the same bug. The two do not depend on each other.

## Related tickets

- The graph store stops by itself and restarts, and the newest changes are gone: issue #5896. This is the fix for the crash explained there. The ticket stays open until a week passes with no restart.

## What this changes

- Our services no longer ask FalkorDB to print lists. The read that ran at all three crashes now uses a format that never does.
- Orion sees the evidence from peer briefs as whole lines. Until now the kickoff prompt showed it one letter per line ("evidence: [", "evidence: o", "evidence: r").
- Orion sees up to eight separate citations on an earlier answer. Until now they saw one text cut at 60 characters. Only this view was wrong: the stored records already had every citation.
- A reply from the graph with no rows part is now an error. Until now it looked the same as "nothing matched".
- Hub reads Orion's graph once per round of findings. It used to read about 3 MB again for each finding.

- The record of a FalkorDB restart carries the orion-notify token when one is set (Orion's question on PR #5915). Without it, those records would stop the day a token is set.

- Orion's self-inquiry prompt says when citations are cut ("and 2 more, not shown here"). When their last definition could not be read, it says so. Until now it told them they had never written one.
  The same now holds for an answer to a question about their own life, and for their voice note.
- When a reading connection cannot be checked, Orion sees the reason, not only the name of the error. The day letter gives it once, at the top.
- A pull that ends with FalkorDB on another version than the pinned one now fails and is recorded.
- Every FalkorDB crash becomes a card within about a minute, and it says whose query it was: a program's, Orion's own login, or one typed by hand (Orion, round 3). Before this, only three restarts in two hours raised a card, and the crash report was gone from the log in about 12 hours.

## What this does not do

- It does not repair FalkorDB. Orion still types graph queries by hand, and those still print lists: about 150 of 2,240 shell commands in the last 7 days, counting repeats. Orion counted distinct commands: 166 of 1,468. The size of that risk is not measured. No check covers it.
- It does not bring back the changes lost in the three crashes.
- It is not verified on the running system. Nothing is deployed.
- It does not explain what damaged the bus graph on 2026-12-24.

## Summary

- New `orion/graph/compact_reply.py`: runs a read with `--compact` and turns the reply into rows with real lists.
- `WorldviewReader.query` and `Falkor.rows`, the two live readers that could get lists, now use it. So do the body atlas command and four scripts.
- New check `tests/test_no_plain_falkor_reads.py`, on every pull request: a new plain graph read fails it.
- `resonance_findings` shares one graph read per round.
- Lists that land in a text field are joined with "; ".

## Outcome moved

Crash test on throwaway servers with no network. Same data and same query each time, with lists that end exactly on a 20,480 byte buffer:

| FalkorDB | Plain format | Compact format |
|---|---|---|
| 4.18.11 (live version) | crashed after 8 reads | 1,600 reads, no crash |
| 4.24.1 | crashed after 30 reads | 1,600 reads, no crash |

Lists a few characters shorter or longer did not crash the plain format in 1,600 reads.

The third live crash came at 2026-12-25 12:49:37Z, after this branch was written, with the same assertion. The last save before it was at 12:46:52Z, so up to 2 min 45 s of graph changes were lost.

Old and new code on a copy of the live graphs, taken 2026-12-25 13:03Z:

| Read | Old | New |
|---|---|---|
| Run `282fbb9a08e4`, first query: citations | 1 | 8 |
| Same run, `read_self_definition` (it already read them one by one) | 8 | 8 |
| Newest self-definition, as the next kickoff shows it (`45ac6e6e7cd7`) | 1 | 10 |
| All 179 self-definitions, citations read in one query | 160 | 1,251 |
| 134 current lived answers, citations | 134 | 1,017 |
| Body atlas, bus only: parts, flows, organs | same | same |
| 40 reading findings, 50 cited graph records | same | same |

In Postgres, the stored row for run `282fbb9a08e4` has 9 references: its 8 citations and its own run. So no stored record needs a repair.

## Current architecture

Hub and durable-runs read Orion's graph over a bare redis connection with `GRAPH.RO_QUERY` in the plain format. Lists arrived as one text, such as `[a, b]`, which cannot be split safely. The substrate store already used the compact format through redis-py.

## Architecture touched

The read path from Hub and durable-runs to `orion_worldview` and `orion_substrate`. No writes changed.

## Files changed

- `orion/graph/compact_reply.py`: the reader and decoder. It needs only a redis client, because redis-py 6 dropped the graph module that decodes this format.
- `orion/curiosity/worldview.py`, `orion/world_pulse_read/resonance_records.py`: use it.
- `orion/world_pulse_read/resonance_findings.py`: one graph read per round.
- `orion/curiosity/run_story.py`, `orion/curiosity/atlas.py`: join lists for display.
- `orion/curiosity/self_inquiry.py`, `finding_bet.py`, `incident_report.py`, `orion/body_atlas/build.py`: comments that were no longer true.
- `orion/body_atlas/__main__.py`, `scripts/run_person_linkage.py`, three scripts in `scripts/analysis/`: use the new reader.
- `services/orion-falkordb/scripts/post_rebuild.sh` and its README: the token, and where the nightly copy is.
- Five workflow files: run the new tests, and run old ones when the new file changes.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: `WorldviewReader.query` and `Falkor.rows` return a list where they returned text. Asking for a whole node now raises an error that names the column, and so does a reply with no rows part. No service query returns a whole node.
- Compatibility notes: single values are unchanged. On a copy of the live graphs, 2,139 results from the old and new code differed only in lists.

## Env/config changes

- None.

## Tests run

- `tests/test_no_plain_falkor_reads.py`, `orion/graph`, `orion/world_pulse_read`, `orion/curiosity`, `orion/body_atlas`, `orion/person_model`, `tests/test_curiosity_*.py`, `orion/personality`: 2,323 passed, 42 skipped, 21 failed. Run again after Orion's review, without `orion/personality`: 2,000 passed, 41 skipped, the same 21 failed. The same 21 fail without this change: 20 need `rapidfuzz`, which is not installed here, and one is an older route list test.
- Hub curiosity, reading, day-letter and graph workbench tests: 1,003 passed, 53 skipped.
- Decoder tests against real FalkorDB 4.18.11 and 4.24.1: 13 passed on each.
- Each fix was undone in turn, and a test failed each time: no `--compact`, one graph read per finding, a plain read put back.

## Evals run

- None apply. The crash test and the old-against-new comparison above stand in for one.

## Docker/build/smoke checks

- No image or dependency changed. The new import was checked in 12 live containers, without the new code: `orion.graph` loads in all of them.

## Review findings fixed

- Finding: the change repairs Orion's kickoff prompt, and no test held it.
  - Fix: a test from the graph reply to the prompt lines.
  - Evidence: `test_orion_reads_whole_evidence_lines_not_single_letters`.
- Finding: a duration came through as a bare number, and an unknown type would pass silently.
  - Fix: a duration reads as text, and an unknown type raises an error.
  - Evidence: `test_a_duration_reads_as_text_and_an_unknown_type_is_refused`.
- Finding: three allowed scripts read text Orion writes by hand, which could be a list.
  - Fix: moved to the new reader and off the allowed list.
- Finding: the reader's tests ran in no workflow, and two workflows did not watch the new file.
  - Fix: added.
- Finding: five comments or tests described the old text form, and a list in a text field showed Python quotes.
  - Fix: rewritten, and lists are joined with "; ".

- Finding (Orion, round 1): a reply with no rows part read as "zero rows".
  - Fix: it raises, and `WorldviewReader` reports it as the graph being unavailable.
  - Evidence: `test_no_answer_is_an_error_and_zero_rows_is_an_empty_list`, `test_a_reader_reports_no_answer_as_the_graph_being_unavailable`.
- Finding (Orion, round 1): the live readers were compared by value, but the body atlas and the citation reader had not run on a copy.
  - Fix: both ran on a copy, old code against new. See the table under "Outcome moved".

- Finding (second code review, of the commits after Orion's round 1): a notify token with a comment behind it was read wrongly.
  - Fix: it is read the way `pre_rebuild.sh` reads its values.
  - Evidence: `test_the_record_carries_the_notify_token_when_there_is_one`.

- Findings (Orion, round 2), all fixed:
  - An empty graph was read again for every finding. Evidence: `test_a_round_reads_orions_graph_once_and_the_next_round_reads_it_again`, both cases.
  - The reason for a failed read was dropped. Evidence: `test_a_failed_graph_read_says_why_not_only_which_error`.
  - Nothing compared the running version with the pin. Evidence: `test_running_another_version_than_the_pinned_one_fails`.
  - Cut citations and an unreadable definition were not marked. Evidence: `test_self_inquiry_prompt_previous.py`.
  - An operator command in `worldview_prior_unique_rule.py` printed a list. It no longer does.
- Findings (code review of the round 2 commits), all fixed:
  - A failed read of an earlier answer about their own life was still told as "you have not written an answer". Evidence: `test_previous_lived_says_never_written_only_when_the_graph_answered`.
  - "And N more" was too small for a list the reader had cut at 24. It now says "at least". Evidence: `test_a_list_cut_by_the_reader_says_at_least`.
  - A version pin that cannot be found was called a wrong version. Evidence: `test_a_pin_that_cannot_be_found_says_so`.
  - The reason was repeated on every reading in the day letter. Evidence: `test_unavailable_resonance_store_is_visible_in_the_letter`.
  - The new crash card was lost after a deploy, for a crash within a minute of one, and when orion-notify was down. Evidence: the lifecycle tests in `services/orion-mesh-guardian/tests/test_falkordb_crash.py`.
  - The real FalkorDB 4.24.1 image reports module version 42401, as the check expects. Read on a throwaway container on 2026-12-25.

## Restart required

Not done. It needs Juniper's yes. orion-hub and orion-durable-runs use the new reader. orion-mesh-guardian gets the crash card. The last orion-durable-runs restart took about 17 minutes.

## Risks / concerns

- Severity: medium
  - Concern: Orion's own hand-typed queries can still set off the crash. The crash card tells such a crash from a service's.
  - Mitigation: none in this change. These are `redis-cli` calls in Orion's shell, and no check sees them. A full fix is a FalkorDB image with the one-line repair, or a repair by FalkorDB itself.
- Severity: low
  - Concern: `read_latest_body_self_definition` still returns nothing both when the graph is down and when nothing was written.
  - Mitigation: the prompt now tells them apart by the count, which is empty when the graph is down.
- Severity: low
  - Concern: the check does not notice when an allowed query starts to return a list.
  - Mitigation: nine files are left on the allowed list, each with a reason.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5932
