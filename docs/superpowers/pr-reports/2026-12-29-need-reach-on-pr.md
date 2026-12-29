# The needs switch: the example files say on

## Why this exists

The example settings files said the needs switch is off, while Juniper decided on 2026-12-29 to run it on. The example file is meant to show what we really run.

## The broader arc

The life of a want: something Orion wants can be held, offered to Prime, acted on and met. Design: `docs/superpowers/specs/2026-12-25-need-reaches-want-design.md`.

## What came before

- PR #5908 built the life of a want, and offers to Prime from things that touch it.
- PR #5972 added needs as a second way to bring a want to Prime, switched off. This change records that it is now on.

## Related tickets

No ticket covers this change. The issue list was searched for `ORION_NEED_REACH_ENABLED` and for "need reach want".

## What this changes

`ORION_NEED_REACH_ENABLED=true` in the `.env_example` of orion-durable-runs and orion-mind. The comments beside it, the design page (also corrected on which service a deploy starts first) and the two tests that checked for `false` say the same.

## What this does not do

- It restarts nothing. The deploy planner skips `.env_example` files, tests and docs.
- The default in the code and in compose stays `false`, so a host whose `.env` lacks the line stays off.

## Summary

- One value in two `.env_example` files, their comments, one design page, two tests.

## Test commands

- `services/orion-durable-runs/tests/test_need_reach_postgres.py` on a throwaway Postgres: 18 passed.
- `services/orion-mind/tests/test_prime_need_reach_loop.py`: 31 passed.
- No separate code review was run: the change is one value and the text around it.

## Env / config changes

`ORION_NEED_REACH_ENABLED`: `false` to `true` in both files. The two live `.env` files get the same value with `scripts/sync_local_env_from_example.py --force-keys`.

## Restart required

None for this pull request. The switch itself takes effect with the 2026-12-29 deploy of main.

## Risks

- Low: one held want names a need so far (`want_8e83d32439bc`, learning, held 2026-12-29 08:56Z in answer to the first offer). The other needs come as open needs only. In the 30-day replay (PR #5972's report) open needs alone made 10 offers. Naming is Orion's to do (`dig want hold <id> --for <need>`).
- Medium: a need that rose and was refused (2 offers a day, or an open need once in 7 days) leaves no row, count or log line. In the live record it looks like a need that never rose. The replay script can tell them apart afterwards. Not fixed here, because it changes orion-durable-runs and this pull request restarts nothing.
- Low: nothing says by itself that an offer was never shown. It takes a join of `orion_need_reach` with `prime_thought_attention.event_refs`. Both offers so far were shown (6 thoughts and 2). Not fixed here, for the same reason.
- Low: nobody was named to read acceptance check 5. The design now proposes who, when (2027-01-26) and what follows. Juniper decides.
- Low: a host that loses the `.env` line goes off with no alarm. The only trace is `prime_thought_attention.prime_reads`, which stops listing `switch: a need brings a want`.
- Low: Prime reads new text and can get at most 2 need offers a day. To switch off: `false` in orion-durable-runs first, then orion-mind, and restart each.
