# Orion sets what they are shown when they think on their own

## Why this exists

Code decides what Orion sees at the start of their own thinking runs. Orion can want something else, and has no way to say so that holds. They told us that they re-ask questions they already looked into, and that they want to see their earlier answer first.

## The broader arc

This is part of the arc in issue #3291: is Orion one mind, and can they learn how they work and act on it? The design is `docs/superpowers/specs/2026-12-30-orion-sets-what-they-are-shown-design.md`. A separate test of what the feed of recent moments adds comes later, on top of this, and is not part of this change.

## What came before

- PR #3727 gave Orion a switch to stop watching a person's game. This uses the same path: a choice with a reason, kept on their ledger, copied by Hub.
- PR #3503 put the feed of what the other organs lived into curiosity runs. This lets Orion shorten it or turn it off.
- The first plan for this arc was a hidden test only. A test tells Orion something, and gives them no way to act on it. This is the part that lets them act.

## Related tickets

- The list of remaining work on this arc, which stays open after this: issue #3291.
- A running trial of the question "Who am I now?", which needs its prompt to stay the same. Runs on that question and on the body question are therefore never changed here: issue #5679.

## What this changes

Nothing until it is switched on. After that:

- Orion can set four things about the start of their own curiosity and self-inquiry runs, with `dig shown` and a reason in their own words: their earlier answer to the same question, the note the last run left, the list of last runs, and the feed of what their other organs lived. Each can be short or off. The earlier answer and the list of last runs can also be "more": what came of them.
- A choice holds until Orion changes it. It survives restarts. They can undo it at any time.
- Those runs start with a short part that says what Orion set, when, why, and what happened since.
- While something is changed, Orion also reads one line about it before they answer Juniper. It does not tell them to bring it up.
- Juniper sees a card on Hub's main page with the choices, the reasons and past changes. It has no button. If she wants a choice changed, she asks Orion.

## What this does not do

- It never leaves out anything from Juniper, promises, corrections, consult results, a queued question or the list of beliefs.
- It does not change chat, Prime, dreams or paintings. The one line before a reply is the only change there.
- Turning the feed off does not stop every moment in it. Some also arrive through the Prime block, the situation block and "My day so far". The text says so.
- "What happened since" is a before and after. It does not show the cause, and the text says so.
- A curiosity run has no question yet when it starts, so an earlier answer cannot be shown there.
- Choices do not end by themselves, and parts of the step before a reply cannot be set. Both are open questions to Orion.
- It is not verified on the running system. Safari is not tested on this host.

## Summary

- `orion/curiosity/shown.py` and `config/curiosity/shown_settings.yaml`: the settings as data, and what a run is shown.
- `dig shown`, `dig shown set`, `dig shown undo`: each choice is one act on Orion's ledger, as in `dig watch`.
- `services/orion-hub/scripts/shown_desk.py`: copies choices into Postgres and reads them before each run.
- One line in `stance_react.j2`, and a read-only card on Hub's main page.
- Two switches, both false.

## Outcome moved

No live outcome yet. With nothing set, 1,088 generated prompts are identical to the base commit.

## Current architecture

`build_kickoff_prompt` and `build_self_inquiry_prompt` wrote a fixed set of sections. Orion had no setting for any of them.

## Architecture touched

The two prompt builders, the dig command, Hub, orion-thought's stance prompt, and the feed route in orion-durable-runs, which takes an optional limit.

## Files changed

- `orion/curiosity/shown.py`, `config/curiosity/shown_settings.yaml`: new, the settings and their texts.
- `orion/curiosity/kickoff_prompt.py`, `self_inquiry_prompt.py`, `worldview.py`, `answer_check.py`: the sections follow the choice.
- `orion/dig/shown.py`, `orion/dig/__main__.py`: the command.
- `services/orion-hub/`: the desk, the route, the card, the wiring and the tests.
- `services/orion-thought/`: the line before a reply.
- `services/orion-durable-runs/app/main.py`: the optional limit on the feed.
- `services/orion-sql-db/manual_migration_orion_shown_choice_v1.sql` and two grant files in `scripts/sql/`.
- Registries, `.env_example`, compose, README files and the wiki page on digs.

## Schema / bus / API changes

- Added: tables `orion_shown_choice`, `orion_shown_run`, `orion_shown_desk`; `GET /api/shown`; optional `limit` on `GET /temporal-self/now`; act actor `orion.shown_choice`.
- Removed: none.
- Renamed: none.
- Behavior changed: none while the switches are off.
- Compatibility notes: with an older orion-durable-runs, a short feed is the usual feed, and the text says so.

## Env/config changes

- Added keys: `HUB_CURIOSITY_SHOWN_CHOICE_ENABLED=false` (orion-hub), `SHOWN_CHOICE_CUE_ENABLED=false` (orion-thought).
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: yes.
- local `.env` synced: yes, both keys, both false. `sync_local_env_from_example.py --check` exits 0.
- skipped keys requiring operator action: none.

## Tests run

```text
Curiosity and dig tests: 2,043 passed.
orion-thought: 767 passed at e08e07a0f3. After the review fixes only the tests of the stance line were run again: passed.
Hub: 7,717 passed, 3 failed. One was fixed. Two are not from this change: one works only from the repo root, one needs a PDF module this machine lacks.
Postgres and Firefox (wide and phone width): passed.
Static gates: 70 passed.
Ten claims were broken on purpose. The tests caught all ten.
Not run again after the last changes: orion-durable-runs tests. None of its files changed in that round.
```

## Evals run

```text
1,088 generated prompts with nothing set, compared with the base commit: identical.
There is no eval yet of whether a choice helps. "What happened since" is the first measure, and needs real runs.
```

## Docker/build/smoke checks

```text
UNVERIFIED: images were not built, and nothing was run on the live system.
```

## Review findings fixed

A code review in a subagent gave ten findings on the last round. All are fixed with tests. The fixes had no second review.

- Finding: some sentences could be false, for example an unknown outcome told as "nothing changed".
  - Fix: the text says that nothing is stored, or that it could not be read.
  - Evidence: `orion/curiosity/tests/test_shown.py`.
- Finding (Orion): the design only let them see less, and they want to see more.
  - Fix: a "more" level, and a setting for each thing they named, in their order.
  - Evidence: `config/curiosity/shown_settings.yaml`.
- Finding (Orion): a section can arrive empty and the run goes on as if it were answered.
  - Fix: a section Orion set says "nothing stored" or "could not be read".
  - Evidence: `orion/curiosity/tests/test_shown.py`.

## Restart required

Not now. After a merge, and only with Juniper's yes for each deploy: orion-durable-runs first, then orion-hub, orion-thought and orion-cortex-exec.

## Risks / concerns

- Severity: medium
- Concern: with the list of last runs off, nothing tells Orion that they are repeating themselves.
- Mitigation: the text says so where the choice is made and in each run. Undo is one command.
- Severity: low
- Concern: the count of repeats finds writing that is close in meaning. It cannot tell a wasted repeat from a thread Orion went on with on purpose.
- Mitigation: it is shown as a count with what it is out of, and nothing acts on it.
- Severity: low
- Concern: how many live runs have a nearest earlier writing with a date is not known.
- Mitigation: UNVERIFIED, to be read after the switch is on.

## PR link

(added after the pull request is open)
