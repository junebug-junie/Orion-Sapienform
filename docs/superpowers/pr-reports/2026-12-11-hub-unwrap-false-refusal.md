## Why this exists

Since the Hub restart on 9 December, every normal Orion review reply was marked "refused unwrap". The words were not changed. The mark was meant to show when Hub refused to touch Orion's words. It fired on every reply, so it showed nothing.

## The broader arc

Session threads: a coding session sends work to Orion, and at each round-up Orion answers one section per thread (`docs/superpowers/specs/2026-11-15-session-threads-design.md`). PR #4855 taught Hub to read a reply wrapped in one code block, and to record when it refused to change Orion's words. This makes that record true again.

## What came before

PR #4855 (merged) unwraps a whole-answer code block and stores `reply_normalized` so a change to Orion's words is never silent. This follows that mark. The mark started firing on ordinary replies that merely end in their own fence.

## Related tickets

Hub marks every normal Orion round-up reply as a refused unwrap, even though the reply text is unchanged. issue #4922. Fixes #4922.

## What this changes

A normal review reply that ends in its own code block, including the body-change fence at the end of a section, no longer gets `reply_normalized`. Hub still refuses, and still records `refused:heading_before_block`, when a heading comes before a code block that also contains a round thread's heading. When Hub will not post the round because a round heading sits in a quote, and the unwrap mark was empty, the turn records `refused:quoted_round_heading` instead of nothing.

## What this does not do

It does not deploy Hub. It does not prove a real wrapped reply has been unwrapped on the live system. The live count of old marks keeps growing until Hub is rebuilt, so the report does not treat any count as the acceptance check. After the rebuild, a new Orion turn that parses normally has no `reply_normalized` key. It does not teach Hub to post a round that quotes that round's own heading inside a code block (issue #5002). It does not make Hub read a body-change fence that follows an open fence (issue #5003). It does not add a warning for a durable run that spins with no progress (issue #4924). It does not change the round-up prompt.

## Summary

- A heading before the first code fence is no longer enough to mark the reply refused.
- The refused mark stays when a round thread's heading also sits inside a code block.
- Regression tests cover a body-change fence, two threads that each end in a fence, an ordinary code block, an open fence left by a clock cut, and a quoted round heading with words after the block.
- The existing test that a quoted thread heading after a real heading is not trusted still expects the refused mark.

## Outcome moved

`orion_session_turn.meta.reply_normalized` stops saying `refused:heading_before_block` on a reply Hub did not need to unwrap. The key is omitted when the mark is empty, which is the existing write rule in the round-up loop.

## Current architecture

Hub parses Orion's round-up reply in `parse_roundup_reply`. Before that, `_unwrap_whole_reply_block` looks for one code block wrapped around the whole answer. If the reply's last line closes a code block and a thread heading sits before the first fence, the function returned `refused:heading_before_block` and left the text unchanged. A normal review reply always ends that way, because each section closes with its own fence. The round-up loop writes `reply_normalized` only when the mark is non-empty.

## Architecture touched

Hub's session-thread parser. No bus channel, schema, or config change. The mark is the same field the round-up loop already stores.

## Files changed

- `orion/session_threads/core.py`: return no mark when a heading before the first fence has no round-thread heading inside a code block.
- `services/orion-hub/tests/test_session_threads_whole_reply_block.py`: the three normal reply shapes must not be marked refused.
- `docs/superpowers/pr-reports/2026-12-11-hub-unwrap-false-refusal.md`: this report.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: `reply_normalized` is absent on a normal reply that ends in its own fence. It is still `refused:heading_before_block` when a round-thread heading sits inside a code block after a heading.
- Compatibility notes: readers that treated every Orion turn since the 9 December deploy as a refused unwrap will see new turns with no mark. Old rows are unchanged.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed
- skipped keys requiring operator action: none

## Tests run

```text
/mnt/scripts/Orion-Sapienform/.venv/bin/pytest services/orion-hub/tests/test_session_threads_whole_reply_block.py services/orion-hub/tests/test_session_threads_core.py -q --tb=short
152 passed in 0.53s
```

## Evals run

```text
No eval. This is a deterministic parse of reply text. The gate tests above are the check. Hub's evals do not cover this parser.
```

## Docker/build/smoke checks

```text
Not run. The change is a pure function. Hub must be rebuilt after merge before the live mark changes.
```

## Review findings fixed

- Finding: no material bug. A second read confirmed a heading before the first fence returns no mark unless a round-thread heading also sits inside a closed code block, a whole answer wrapped in one fence still unwraps, and an empty mark is not stored on the turn.
  - Fix: none. The diff was left as it is.
  - Evidence: all 15 tests in `test_session_threads_whole_reply_block.py` pass. The three new reply shapes return `refused:heading_before_block` on the old code. `test_a_block_after_a_real_heading_is_still_not_trusted` still refuses.
- Finding: `test_a_plain_reply_is_not_marked` also passes on the old code, because a reply with no closing fence already returned no mark. It does not lock this bug.
  - Fix: none. The three tests above it do lock the bug.
  - Evidence: the second read, and the three new tests.

## Restart required

After this merges, from the clean primary checkout:

```bash
cd /mnt/scripts/Orion-Sapienform && git pull --ff-only && scripts/safe_docker_build.sh orion-hub up -d --build
```

## Risks / concerns

- Severity: low
- Concern: a real wrapped reply has still not arrived since the 9 December deploy, so the unwrap path is still unverified on the live Hub.
- Mitigation: the existing unwrap tests still pass. After the Hub restart, a normal reply should have no `reply_normalized` key. A wrapped reply should still log `session_roundup_reply_normalized`.
- Severity: low
- Concern: Orion turns already stored still carry the false mark. A count during review (70, then 80) goes stale while Hub still runs the old code. The next prompt does not read the key. The acceptance check is after the rebuild, not a frozen count.
- Mitigation: left in place. Clearing them is a live database write. issue #4989, waiting on Juniper.

## Orion's first review

Answered on the pull request. The mark is bookkeeping and a log line. The remaining refused shape is the case the parser already leaves unparsed, not a reply it then posts. The session-data path is a different, older signal. The 70 old rows stay until Juniper says otherwise (issue #4989).

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4976
