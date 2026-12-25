## Why this exists

Orion's graph store crashes and loses the last minutes of what was written to it. FalkorDB has a bug: when it prints a list as text and the text exactly fills its buffer, it writes one byte too far, and the whole server stops. Hub asked it to print more than 400 lists each time it checked what to tell Juniper about Orion's reading. Both crashes in the last day happened during that read.

## The broader arc

No broader arc found. I searched `docs/superpowers/specs/` and the open issues for FalkorDB, graph crash and data loss. This is the repair for one incident, beside the pull request that pins the FalkorDB version.

## What came before

- PR #5897 rebuilt a damaged part of the bus graph and added an alarm for that damage. This one stops a different cause of server stops.
- PR #5915 (merged) pins FalkorDB 4.24.1 and copies the graphs before a restart. It does not stop this crash, because 4.24.1 has the same bug. The two do not depend on each other.

## Related tickets

- The graph store stops by itself and restarts, and the newest changes are gone: issue #5896. This is the fix for the crash explained there. The ticket stays open until a week passes with no restart.

## What this changes

- Our services no longer ask FalkorDB to print lists. The read that ran at both crashes now uses a format that never does.
- Orion sees the evidence from peer briefs as whole lines. Until now the kickoff prompt showed it one letter per line ("evidence: [", "evidence: o", "evidence: r").
- Orion sees up to eight separate citations on an earlier answer. Until now they saw one text cut at 60 characters.
- Hub reads Orion's graph once per round of findings. It used to read about 3 MB again for each finding.

## What this does not do

- It does not repair FalkorDB. Orion still types graph queries by hand, and those still print lists: about 160 of 2,286 commands in the last 7 days, a few lists each. That risk is much smaller, not zero.
- It does not bring back the changes lost in the two crashes.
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
- Five workflow files: run the new tests, and run old ones when the new file changes.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: `WorldviewReader.query` and `Falkor.rows` return a list where they returned text. Asking for a whole node now raises an error that names the column.
- Compatibility notes: single values are unchanged. On a copy of the live graphs, 2,139 results from the old and new code differed only in lists.

## Env/config changes

- None.

## Tests run

- `tests/test_no_plain_falkor_reads.py`, `orion/graph`, `orion/world_pulse_read`, `orion/curiosity`, `orion/body_atlas`, `orion/person_model`, `tests/test_curiosity_*.py`, `orion/personality`: 2,323 passed, 42 skipped, 21 failed. The same 21 fail without this change: 20 need `rapidfuzz`, which is not installed here, and one is an older route list test.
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

## Restart required

Not done. It needs Juniper's yes. orion-hub and orion-durable-runs use the new reader. The last orion-durable-runs restart took about 17 minutes.

## Risks / concerns

- Severity: medium
  - Concern: Orion's own hand-typed queries can still set off the crash.
  - Mitigation: rare now. A full fix is a FalkorDB image with the one-line repair, or a repair by FalkorDB itself.
- Severity: low
  - Concern: the check does not notice when an allowed query starts to return a list.
  - Mitigation: nine files are left on the allowed list, each with a reason.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5932
