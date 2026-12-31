## Why this exists

Two prompts tell Orion too much or too little about who asked. One Hub page tells Juniper too much.

- A curiosity run whose question Orion marked as Juniper's starts with "Juniper asked you to look into this next". The mark means "it came from her". It is not proof that she asked. PR #6099 fixed the same claim in the prompt that writes to her, so the same run now starts with one story and ends with another.
- The strain report, in which Orion tells Juniper about a long strain, never said whether anyone asked for it.
- The curiosity page in Hub shows a waiting question with the same mark as "you asked for this".

## The broader arc

Orion asked whether each door through which they speak first knows, while writing, that the words are unasked. This is the third step, after PR #6074 (game line) and PR #6099 (curiosity message). No epic or design spec covers this arc.

## What came before

- PR #6099, review by Orion: `orion/curiosity/focus.py` still says "Juniper asked" from the same label.
- Orion, on the session thread about the wording of PR #6099 (2026-12-31, not public): the strain report should say who asked, or that nobody did.
- Juniper said yes to both prompt changes on 2026-12-31. The page's words came from the code review of this pull request.

## Related tickets

None. The changes came from Orion's words on PR #6099 and its thread, and from the code review, not from an issue. Open and closed issues were searched for "strain report" and "Juniper asked focus curiosity".

## What this changes

- At the start of such a run, Orion is told that they queued the question during a chat turn and marked it as coming from Juniper, and that the mark does not prove she raised it or asked for it.
- The one-line history of such a question says "you marked it as coming from Juniper" instead of "Juniper asked". Orion's curiosity tool shows that line. Hub's page receives it but does not show it.
- Hub's curiosity page tells Juniper "Orion marked this as coming from you" instead of "you asked for this".
- The strain report turn is told: "Nobody asked for this message. Hub opened this turn by itself, because the strain has lasted." If someone started it with Hub's debug control, it is told that instead.

## What this does not do

- It does not change who may be written to, the daily cap, or when a strain report is sent.
- It does not change the rule that Orion's own choice cannot replace a question marked as Juniper's, nor the words of that refusal, which still say "Juniper asked for this focus".
- It does not change the other places that read the mark as "Juniper asked": the replica's prompt and rules (`orion/curiosity/replica/frame.py:242` and `:57`), the description of the tool that queues a question (`orion/introspect/tools.py:161`), and the prediction service's list of acts, which stores such a question as asked by Juniper (`services/orion-prediction/app/scouts/reads.py:69-72`).
- It cannot tell whether Juniper once asked in chat to hear about strain. Nothing records that, so the strain report would still say that nobody asked.
- It is not verified on the running system.

## Summary

- `format_focus_section` and `focus_story` claim only what is on record.
- `build_strain_report_prompt` says that nobody asked, or that the turn was started by hand (`by_hand`, from the debug trigger's `force`). The caller must say which; there is no default.
- Hub's README said that a strain report spends one message of the daily cap. The code and a test say it does not. The README now agrees with them.

## Outcome moved

A run no longer starts with a claim that its own last prompt takes back, and the strain report turn knows that nobody asked.

## Files changed

- `orion/curiosity/focus.py`: the two wordings
- `services/orion-hub/scripts/strain_report.py`, `services/orion-hub/scripts/endogenous_outreach.py`: the strain line and its input
- `services/orion-hub/templates/curiosity_atlas.html`, `tests/test_curiosity_atlas_template.py`: the page's words and their test
- `services/orion-hub/README.md`: the strain report and the daily cap
- `orion/curiosity/tests/test_focus_lifecycle.py`, `services/orion-hub/tests/test_strain_report_outreach.py`, `services/orion-hub/evals/run_curiosity_focus_eval.py`: tests and eval
- `docs/reports/2026-12-30-pr6074-unasked-speech-baseline.md`: the strain row of the door list

## Schema / bus / API changes

None.

## Env/config changes

None.

## Tests run

```text
pytest orion/curiosity/tests -q -> 772 passed, 38 skipped (the skipped ones need Postgres)
pytest tests/test_curiosity_atlas_template.py -q -> 39 passed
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

- Finding: Hub's curiosity page told Juniper "you asked for this" from the same mark, and this report said that the page shows the one-line history. It does not.
  - Fix: the page says "Orion marked this as coming from you". The report is corrected.
  - Evidence: `tests/test_curiosity_atlas_template.py` renders the page and fails with the old words.
- Finding: "The question, in your words" can be false when Orion copied Juniper's sentence.
  - Fix: "The question, as you queued it".
  - Evidence: `orion/curiosity/tests/test_focus_lifecycle.py`.
- Finding: the one-line history did not say who made the mark.
  - Fix: "you marked it as coming from Juniper".
  - Evidence: the same test file.
- Finding: a future caller that forgets `by_hand` would tell Orion that nobody asked.
  - Fix: `by_hand` has no default.
  - Evidence: every caller passes it; the strain tests pass.
- Finding: this report left out places that still say "Juniper asked", and named the wrong source for the strain line. Hub's README was wrong about the daily cap.
  - Fix: all corrected.

## Restart required

Hub must be rebuilt for this to take effect. That is Juniper's call, after the merge.

## Risks / concerns

- Severity: low
- Concern: strain reports are rare (6 sent from 2026-10-23 to 2026-12-30), so the new line will be seen seldom.
- Mitigation: after the deploy, check the words in the running container, then read the next report.
- Severity: low
- Concern: the same label still reads "Juniper asked" in the refusal messages and in the places listed under "What this does not do".
- Mitigation: named above. Not changed without Juniper's yes.
