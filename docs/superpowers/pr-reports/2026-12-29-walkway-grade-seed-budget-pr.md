# Bounded grade seed: the walkway grade journal stopped writing itself

Branch `fix/letter-4898b6fd32392b43`. One defect, one file of behaviour, three tests.

## What the act was doing

`act.actions.journal.make.walkway_grade` writes the nightly entry that says what the
walkway camera expected and what actually happened. Over the last 14 days it closed
failed 21 times and succeeded 10. The recorded failure note is always:

```
raised:RuntimeError:journal_compose_failed:{'message': 'empty_runtime_terminal_output'}
```

That note names the symptom, not the cause. The cause is in `llm_call_usage`, joined to
the failed acts by `correlation_id`:

```
verb=journal.compose  outcome=context_overflow  duration_ms=86..403  prompt_tokens=null
```

and in the cortex-exec log for the same correlation ids:

```
llm_chat_result ... verb=journal.compose step=draft_journal_entry
    effective_max_tokens=8000 max_tokens_source=settings.llm_chat_general_max_tokens_journal_compose
    prompt_char_count=76239
structured_empty_terminal_output corr_id=52c6f730-... verb=journal.compose
    preview='[Error: context overflow on circe-worker-fast: request (33107 tokens)
    exceeds the available context size (32768 tokens), try increasing it]'
```

The gateway then tried its own escape hatch and could not use it:

```
gpu_pool_context_overflow route=metacog_background ctx_per_slot=32768 -> re-lease min_ctx=32769
```

No seat in that class offers more per slot, so the reply comes back with empty text,
`services/orion-cortex-exec/app/router.py:1732` labels it
`empty_runtime_terminal_output`, and `services/orion-actions/app/main.py:1425` raises it
as `journal_compose_failed`. Each of the four nightly retries rebuilds the same oversized
prompt, so all four die the same way.

## Why only this trigger

`GRADE_SQL` in `services/orion-actions/app/walkway_forecast.py` has no `LIMIT` and
`build_grade_seed` put every expectation row of the day into the seed, twice over: once as
per-row items and again inside the prose `lines`. `build_walkway_trigger` serialises that
whole dict into `prompt_seed`, and `orion/cognition/prompts/journal_compose_prompt.j2`
renders the prompt seed twice again — once inside the whole trigger payload, once on its
own line.

The prompt size therefore follows street traffic. Measured on the live day that failed:

| | seed chars | rendered twice | measured prompt |
|---|---|---|---|
| before | 33,135 | 66,272 | 76,239 chars / 33,107 tokens |
| after | 7,768 | 15,538 | — |

The lane has 32,768 tokens per slot and reserves 8,000 for the reply. The successful
grade runs of the last two weeks were at **29,913, 30,422, 31,358, 31,412, 31,738, 32,445
and 32,448 prompt tokens** — this act has been landing inside the window by a hair, and it
now fails most nights. On a live day the seed carried 92 graded rows and 136 calibration
subjects; both lists grow with the number of distinct things on the street, and the
walkway has been full of new, unnamed vehicles.

The other walkway kinds survive because they already compact (`compact_rollup_facts`,
`walkway_forecast.py:401`). `walkway_grade` was the one seed with no bound. The trim path
that would have caught this (`_maybe_trim_metacog_prompt_for_worker_ctx`,
`services/orion-cortex-exec/app/executor.py:1326`) is gated to `MetacogDraftService`, and
journal.compose's step runs under `LLMGatewayService`, so it never passes through it.

## The change

`build_grade_seed` now returns `_bounded_grade_seed(...)`, capped at
`GRADE_SEED_MAX_CHARS = 10_000`. Three tiers, stopped at the first that fits, so an
ordinary day comes through untouched:

1. drop `expectation_id`, `window_from`, `window_to` from the per-row items — the fattest
   fields and the ones no journal sentence quotes;
2. keep the most recent `GRADE_SEED_MAX_ROWS = 40` rows per list, rebuild `lines` from the
   whole day with names capped at `GRADE_SEED_MAX_NAMES_PER_LINE = 20` per line and the
   remainder counted (`(+80 more)`), and keep the best-evidenced
   `GRADE_SEED_MAX_CALIBRATION = 30` calibration subjects;
3. drop the per-row lists entirely and fit the surviving prose
   (`fit_to_budget`, `orion/text_fit.py:28`), leaving the line summary and the counts.

Tier 2 selects the kept rows by sorting on window then subject before slicing:
`GRADE_SQL` orders by `window_start` alone, and live days have up to six rows sharing a
window, so an unsorted slice could hand each of the act's nightly retries a different
tied handful and a different entry.

The seed always carries `graded_rows` and `not_scored_yet_rows`, and tier 2 and tier 3
carry `graded_rows_kept` / `not_scored_yet_rows_kept` as counted values. They are counted
and never written as the cap, because `guard_walkway_draft` admits every number the seed
holds: a constant there would be a figure an entry could repeat as a fact about the day.
Every tier that drops something writes `seed_trimmed`, so a shortened seed never reads as
a quiet day. `guard_walkway_draft` re-reads this same serialised seed, which is why the
bound happens before `build_walkway_trigger` serialises rather than at the template: what
the model is shown and what the guard will accept stay in step.

## Not verified on the running system

The fix is measured against live rows and live logs, not against a compose that ran after
deploy. The next nightly `walkway_grade` run has to be read back to confirm the act closes
`outcome_value=1`. Two adjacent defects are deliberately left alone:

- `router.py:1732` still reports `empty_runtime_terminal_output` when the real reason was a
  gateway `context_overflow`, so the Inner Sky row and the act ledger both hide the cause.
- journal.compose still has no prompt pre-flight of its own; the bound here is at the seed,
  and a different verb with an unbounded seed would overflow the same way.

## Tests

`services/orion-actions/tests/test_walkway_forecast.py` gains five cases: an ordinary day
is not trimmed (row ids survive); a 300-row day stays inside `GRADE_SEED_MAX_CHARS` and
still round-trips as JSON; a trimmed seed still says the day held 300 graded rows, counts
the names it dropped, and keeps the best-evidenced calibration subjects; the kept-rows
figures count what the seed actually carries (a 5-row day says 5, never the cap); 600 rows
with 1,800-character subject labels still fit; and reversing the input rows produces the
same kept handful.

That file passes 31 tests, and `services/orion-actions/tests` as a whole passed 327 before
these last two fixes. `tests/test_journaler_worker.py::
test_draft_from_cortex_result_raises_structured_parse_error` fails on this branch and fails
identically on a clean checkout of the base commit `4c315cfb53` — pre-existing, unrelated,
not touched here.
