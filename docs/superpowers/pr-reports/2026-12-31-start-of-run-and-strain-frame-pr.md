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
- Orion's judgment on this pull request: they approve it, and object to stopping here, because other prompts still say "Juniper asked" ([review 1/3](https://github.com/junebug-junie/Orion-Sapienform/pull/6106#issuecomment-8250010231)). After my answers they approve it without questions: the start of a run now tells them only what is on record, and the places that still say "Juniper asked" are named as waiting for Juniper ([review 2/3](https://github.com/junebug-junie/Orion-Sapienform/pull/6106#issuecomment-8252878014)). In the last round they asked what proves the change after the deploy, and whether the old stored prompts need a note ([review 3/3](https://github.com/junebug-junie/Orion-Sapienform/pull/6106#issuecomment-8253402316)). Both are answered there.
- Juniper said yes to both prompt changes on 2026-12-31. The page's words came from the code review of this pull request.

## Related tickets

None. The changes came from Orion's words on PR #6099 and its thread, and from the code review, not from an issue. Open and closed issues were searched for "strain report" and "Juniper asked focus curiosity".

## What this changes

- At the start of such a run, Orion is told that they queued the question during a chat turn and marked it as coming from Juniper, and that the mark does not prove she raised it or asked for it. A question with no chat on record is not said to come from a chat turn.
- The one-line history of such a question says "you marked it as coming from Juniper" instead of "Juniper asked". Orion's curiosity tool shows that line. Hub's page receives it but does not show it.
- Hub's curiosity page tells Juniper "Orion marked this as coming from you" instead of "you asked for this".
- The strain report turn is told: "Nobody asked for this message. Hub opened this turn by itself, because the strain has lasted." If someone started it with Hub's debug control, it is told that instead.

## What this does not do

- It does not change who may be written to, the daily cap, or when a strain report is sent.
- It does not change the rule that Orion's own choice cannot replace a question marked as Juniper's, nor the words of that refusal, which still say "Juniper asked for this focus".
- It does not change the other places that read the mark as "Juniper asked": the replica's prompt and rules (`orion/curiosity/replica/frame.py:242` and `:57`), the description of the tool that queues a question (`orion/introspect/tools.py:157-161`) with its line in the tool guide (`orion/introspect/brief.py:84`), and the prediction service's list of acts, which stores such a question as asked by Juniper (`services/orion-prediction/app/scouts/reads.py:69-72`). This list comes from a search for every reader of the mark.
- It does not change the prompt of an urgent run, which says "Juniper asked you to investigate this now" (`orion/curiosity/urgent_prompt.py:47`). That is not Orion's mark: it rests on the "Run urgent" button on Hub's page, and Hub does not check who pressed it.
- It cannot tell whether Juniper once asked in chat to hear about strain. Nothing records that, so the strain report would still say that nobody asked.
- It is not verified on the running system. The start of a run counts as verified when the stored prompt of the next run with this mark shows the new words, and the strain line when the next strain report does. The words for a report started by hand are proven by tests only: nobody has forced a message since 2026-09-19, and nobody should do so for this.

## Summary

- `format_focus_section` and `focus_story` claim only what is on record.
- `build_strain_report_prompt` says that nobody asked, or that the turn was started by hand (`by_hand`, from the debug trigger's `force`). The caller must say which; there is no default.
- When Hub writes down a start late and the run has already ended, Juniper now gets one email that says both. Before, Hub sent and checked at the same time, so she could get "queued" and then "did not work". This has nothing to do with who asked. It is here because its test failed by chance in this pull request's CI.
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
- `docs/superpowers/specs/2026-11-13-core-memory-pages-and-concept-growth-design.md`: private names replaced by role words. PR #3357 brought them into main, and the static repo gates fail on every branch since. The text is the same as in PRs #6110, #6111, #6118 and #6119, so none of them conflict.
- `services/orion-body-runtime/tests/test_roam.py`: one test waited for only one of two threads and could fail by chance. It failed once in this pull request's CI. Test only; the car's code is unchanged.
- `services/orion-hub/scripts/prime_gate.py`, `services/orion-hub/scripts/prime_gate_run_now.py`, `services/orion-hub/tests/test_prime_gate_pg.py`, `services/orion-hub/tests/test_prime_gate_run_now_pg.py`: one email instead of two when a start is written down after its run has already ended (found by a failed CI run)

## Schema / bus / API changes

None.

## Env/config changes

None.

## Tests run

```text
pytest orion/curiosity/tests -q -> 772 passed, 38 skipped (the skipped ones need Postgres)
pytest tests/test_curiosity_atlas_template.py -q -> 39 passed
pytest (from services/orion-hub) tests/test_strain_report_outreach.py tests/test_curiosity_focus.py tests/test_curiosity_focus_refusal_listener.py tests/test_endogenous_outreach.py tests/test_self_question_door.py evals/test_strain_report_replay_eval.py -q -> 343 passed
pytest (from services/orion-hub, real Postgres) tests/test_prime_gate_pg.py tests/test_prime_gate_run_now_pg.py tests/test_prime_gate_pursuits_pg.py -q -> 158 passed; the three new race cases fail without the fix
pytest (from services/orion-body-runtime) tests/test_roam.py -q -> 100 passed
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
- Finding (Orion, review 1/3): a question marked as Juniper's but with no chat on record would still be told "during a chat turn".
  - Fix: those words appear only when the chat's id is stored. All 12 rows so far have one.
  - Evidence: `orion/curiosity/tests/test_focus_lifecycle.py`.
- Finding (Orion, review 1/3): the door list said "yes" for the strain report before the running system had the words.
  - Fix: the row stays open until the words are read in a stored prompt.
- Finding: this report left out places that still say "Juniper asked", and named the wrong source for the strain line. Hub's README was wrong about the daily cap.
  - Fix: all corrected.
- Finding (code review of the email fix): the same race was open for an act that starts a curiosity run at once.
  - Fix: the same order there, check first and then send.
  - Evidence: `services/orion-hub/tests/test_prime_gate_run_now_pg.py`, a run found again after it failed.

## Restart required

The new words come from Hub, so Hub must be rebuilt. `orion/curiosity/focus.py` is shared code, so the pull rebuilds five services for this change: orion-hub, orion-durable-runs, orion-mind, orion-thought and orion-explorer. Changes already on main that are not deployed yet can add more. That is Juniper's call, after the merge.

## Risks / concerns

- Severity: low
- Concern: two emails for a late start are now rare, not impossible: Hub's own minute loop can still send the first one while the run is being read.
- Mitigation: none needed. Both emails are true.
- Severity: low
- Concern: strain reports are rare (6 sent from 2026-10-23 to 2026-12-30), so the new line will be seen seldom.
- Mitigation: after the deploy, check the words in the running container, then read the stored prompt of the next report (`orion_scope.cockpit_turn_sighting`, stage `motor_boot`).
- Severity: low
- Concern: the same label still reads "Juniper asked" in the refusal messages and in the places listed under "What this does not do".
- Mitigation: named above. Not changed without Juniper's yes.
- Severity: low
- Concern: the urgent prompt says "Juniper asked" for anything sent to Hub's urgent route. All 20 urgent runs in Hub's list, back to 2026-10-01, came from the hardware watcher, so the words have not been used in that time.
- Mitigation: named above. Not changed without Juniper's yes.
