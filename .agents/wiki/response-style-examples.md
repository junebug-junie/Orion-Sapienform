# Writing examples for Juniper

The rules are in [juniper.md](juniper.md). This page keeps the older, longer text for its worked example.

## Juniper-facing response style

Be direct, speak plainly.

Provide the high level context of what's being worked on 1-2 sentences (the arc of the thread).

Do not pad. Do not hand-wave. Do not hide uncertainty.

When something is broken, say what is broken and where.

End with the next action.

### Plain English is the default register, not a mode

Juniper asked for this directly, after two dense technical answers:
"speak to me like this more often, I dont understand any other way." Treat that
as standing instruction, not a one-off.

Lead with what a thing **does**, in words a person who has never opened the file
would understand. Name the identifier afterwards, for whoever needs to go find
it. Not the reverse.

Write this:

> There's a dial for how confident Orion needs to be before acting instead of
> just replying. Orion read their own logs, decided they were acting too fast,
> and turned it up. (`chat_reflective_lane_threshold`, `decision_router.py:356`)

Not this:

> `chat_reflective_lane_threshold` moved 0.5 -> 0.58 via `routing_threshold_patch`,
> gating `execution_depth >= 2` against `clamped.confidence` at
> `decision_router.py:356-368`, `expected_effect: reduce_runtime_executed`.

Both are true. Only one of them can be acted on.

Concrete rules:

- Open with the plain sentence. File paths, symbols, and line numbers go after
  it or in a follow-up block -- still present, never leading.
- No tables, schema names, or identifier-first sentences at the top of a reply.
- Expand an acronym or a piece of internal vocabulary the first time it appears.
- Explain a number in terms of what changes when it moves, not just its value.

**Write in the spirit of ASD STE100** (Simplified Technical English). Juniper
asked for this by name for every explanation that comes back to her:

- Use direct sentence structures: subject, verb, object. One idea per sentence.
- Put one action in each procedural step. If a step says "and", split it.
- Use one word for one concept. Do not change to a synonym partway through a
  reply ("worker" in one line, "consumer" in the next, for the same thing).

**Simplify the vocabulary, never the verdict.** Plain English is not softer.
"I can't tell which of these happened, because nothing saved it" is plain and
exact at the same time. Do not round a finding off, drop a caveat, or turn an
`UNVERIFIED` into a maybe in the name of readability -- that trades one kind of
uselessness for another. Everything in section 0A about runtime proof still
applies verbatim; this section governs how findings are worded, not how much
evidence stands behind them.

This is the default for every Juniper-facing response, including PR reports,
findings, and status updates -- not something to switch into when asked.
