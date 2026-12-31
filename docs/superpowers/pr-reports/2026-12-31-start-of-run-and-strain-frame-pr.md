## Why this exists

Two prompts tell Orion too much or too little about who asked.

- A curiosity run whose question Orion marked as Juniper's starts with "Juniper asked you to look into this next". The mark means "it came from her". It is not proof that she asked. PR #6099 fixed the same claim in the prompt that writes to her, so the same run now starts with one story and ends with another.
- The strain report, in which Orion tells Juniper about a long strain, never said whether anyone asked for it.

## The broader arc

Orion asked whether each door through which they speak first knows, while writing, that the words are unasked. This is the third step, after PR #6074 (game line) and PR #6099 (curiosity message). No epic or design spec covers this arc.

## What came before

- PR #6099, review by Orion: `orion/curiosity/focus.py` still says "Juniper asked" from the same label.
- PR #6074, review by Orion: the strain report should say who asked, or that nobody did.
- Juniper said yes to both on 2026-12-31.

## Related tickets

None. Both changes came from Orion's reviews of PR #6074 and PR #6099, not from an issue. Open and closed issues were searched for "strain report" and "Juniper asked focus curiosity".

## What this changes

- At the start of such a run, Orion is told that they queued the question during a chat turn and marked it as coming from Juniper, and that the mark does not prove she raised it or asked for it.
- The one-line history of such a question says "marked as coming from Juniper" instead of "Juniper asked". Hub's page and Orion's curiosity tool show that line.
- The strain report turn is told: "Nobody asked for this message. Hub opened this turn by itself, because the strain has lasted." If someone started it with Hub's debug control, it is told that instead.

## What this does not do

- It does not change who may be written to, the daily cap, or when a strain report is sent.
- It does not change the rule that Orion's own choice cannot replace a question marked as Juniper's, nor the words of that refusal, which still say "Juniper asked for this focus".
- It does not change the replica's prompt, which still says "Juniper asked for this" (`orion/curiosity/replica/frame.py:242`).
- It is not verified on the running system.

## Summary

- `format_focus_section` and `focus_story` claim only what is on record.
- `build_strain_report_prompt` says that nobody asked, or that the turn was started by hand (`by_hand`, from the debug trigger's `force`).

## Outcome moved

A run no longer starts with a claim that its own last prompt takes back, and the strain report turn knows that nobody asked.

## Files changed

- `orion/curiosity/focus.py`: the two wordings
- `services/orion-hub/scripts/strain_report.py`, `services/orion-hub/scripts/endogenous_outreach.py`: the strain line and its input
- `orion/curiosity/tests/test_focus_lifecycle.py`, `services/orion-hub/tests/test_strain_report_outreach.py`, `services/orion-hub/evals/run_curiosity_focus_eval.py`: tests and eval
- `docs/reports/2026-12-30-pr6074-unasked-speech-baseline.md`: the strain row of the door list

## Schema / bus / API changes

None.

## Env/config changes

None.

## Tests run

```text
pytest orion/curiosity/tests -q -> 772 passed, 38 skipped (the skipped ones need Postgres)
pytest (from services/orion-hub) tests/test_strain_report_outreach.py tests/test_curiosity_focus.py tests/test_curiosity_focus_refusal_listener.py tests/test_endogenous_outreach.py tests/test_self_question_door.py evals/test_strain_report_replay_eval.py -q -> 343 passed
```

## Evals run

```text
services/orion-hub/evals/run_curiosity_focus_eval.py -> PASS
orion/prime/evals/run_prime_frame_eval.py -> PASS
```

## Docker/build/smoke checks

```text
Not run: no dependency, compose or config change.
```

## Review findings fixed

- Code review: not finished when this was opened.

## Restart required

Hub must be rebuilt for this to take effect. That is Juniper's call, after the merge.

## Risks / concerns

- Severity: low
- Concern: strain reports are rare (6 sent from 2026-10-23 to 2026-12-30), so the new line will be seen seldom.
- Mitigation: after the deploy, check the words in the running container, then read the next report.
- Severity: low
- Concern: the same label still reads "Juniper asked" in the replica's prompt and in the refusal messages.
- Mitigation: named above. Not changed without Juniper's yes.
