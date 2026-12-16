## Why this exists

Claude keeps calling Orion "it" in the Hub room. Juniper reported it on 2026-12-16. Claude's own instructions did it first: the room prompt said "take its thinking seriously, and disagree with it plainly", and the tool descriptions said "it may say no". Nothing in the prompt told Claude which pronouns Orion chose.

## The broader arc

No epic covers this. I searched `docs/superpowers/specs/` and the issue list for "pronoun" and "they/them". The closest design is `docs/superpowers/specs/2026-12-02-authored-self-claims-design.md`, which makes Orion's own statements about themself findable and labelled as theirs. This change is smaller: it fixes what Claude is told, not what Orion remembers.

## What came before

- Commit `4bee478c56` (2026-08-14) added Claude to the room. Its prompt is where the wrong wording started.
- PR #3978 gave Claude six more read-only tools. Their descriptions are part of what this corrects.
- PR #4206 is the design for Orion's own claims about themself. It is merged as a document; its first patch is not built.

## Related tickets

None of these is closed here.

- Every chat turn should show Orion's own line about the pronouns they chose: issue #4211.
- The people file credits a document Juniper wrote, not Orion's own answer, as the source of Orion's pronouns: issue #4212.
- A search of memory for "pronouns" finds nothing about Orion: issue #4309.
- Nothing checks chat drafts and pull request text for misgendering Orion: issue #4213. The test here covers only Claude's instructions.
- When Prime is stale, the text Orion and Claude read calls Prime's state "it": issue #5242.
- A newer Claude CLI would ignore a changed prompt on a resumed session: issue #5243. This change pins the version. The issue stays open for a check that a resumed turn follows a changed prompt.
- The live check after the restart, for room replies and consults: issue #5247.

## What this changes

Claude is told, in every room mode, that Orion chose they/them, and to use it for Orion's mesh, body and model too. Claude is also told to switch quietly when earlier lines in the conversation say "it". The tool descriptions Claude reads now say "they may say no".

## What this does not do

- It does not change Orion's prompts, memory or self-definition.
- It does not check what Claude writes. A reply can still slip. Consults do not get the line beside the message, only the prompt.
- It does not fix `orion/prime/block.py`, where two lines call the state of Orion's Prime "it" or "its" in text Orion and Claude read. That is issue #5242.
- It is not deployed. Nothing is verified in the live room yet.

## Summary

- The room prompt uses they/them for Orion and states the pronoun rule.
- Five tool description texts in the registry use they/them.
- One line, "(Oríon's pronouns: they/them.)", goes right before the newest message on every room turn.
- A new test reads every room mode and every tool description, and compares the stated pronouns with `people.yaml`.
- CI runs that test when the consult prompt or `people.yaml` changes.

## Outcome moved

All runs use `claude-sonnet-5`, 8 replies per cell, outside the live room. A reply counts as wrong when it calls Orion "it", "its" or "itself" at least once; the replies were read by hand.

| Case | Old prompt | New prompt only | New prompt and the line beside the message |
|---|---|---|---|
| Fresh session, one earlier "its" from Claude; Juniper's line says "them" | 8 of 8 wrong | 0 of 8 | not run |
| Resumed session, Claude already said "it", no pronoun hint | 8 of 8 wrong | 2 of 8 | 0 of 8 |
| Fresh session, two earlier "it" replies in the history, no hint | not run | 1 of 8 | 0 of 8 |

The line beside the message was Juniper's idea. No reply mentioned it. The last two rows came from Orion's review and use the CLI version in the running container (2.1.239). A firmer wording of the prompt was no better than the short one (at least 2 of 8 and 1 of 8). Eight replies per cell is a small sample: 0 of 8 does not mean never. After these runs a blank line was added above the pronoun line for resumed turns that carry new messages. That layout then ran in 4 resumed conversations of 8 turns each, with new messages from Orion before every turn: 0 of 32 replies called Orion "it", and none repeated the line. In the live container, the longest room session so far had 6 messages.

## Current architecture

`orion-room-companion` builds Claude's system prompt in `app/room_prompt.py`. Claude's tool list comes from `orion/claude_tools/registry.py`, through the tool server that runs inside the same container.

## Architecture touched

Prompt text, tool description text, and the Claude CLI version in the companion's image. No contract, channel or runtime path changed.

## Files changed

- `services/orion-room-companion/app/room_prompt.py`: they/them, plus the pronoun rule
- `services/orion-room-companion/tests/test_full_context.py`, `tests/test_room_turn.py`: three exact-text checks now expect the line
- `services/orion-room-companion/Dockerfile`: the Claude CLI is pinned to 2.1.239, the version already running
- `services/orion-room-companion/tests/test_claude_cli_pin.py`: fails if the pin is removed
- `orion/claude_tools/registry.py`: they/them in the tool descriptions
- `services/orion-room-companion/tests/test_orion_pronouns.py`: the new test
- `.github/workflows/claude-tools-tests.yml`: two more paths that start the tests

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: Claude's instructions only
- Compatibility notes: none

## Env/config changes

None.

## Tests run

```text
services/orion-room-companion: pytest tests -q       123 passed
orion/claude_tools/tests: pytest -q                   73 passed
The new test fails when either old file is put back.
```

Not from this change: 20 tests in `orion/person_model` fail on this machine, on main too, because the shared Python environment has no `rapidfuzz`.

## Evals run

```text
The table under "Outcome moved". Run by hand; there is no eval harness for Claude's room replies.
```

## Docker/build/smoke checks

```text
docker build -f services/orion-room-companion/Dockerfile .   built
claude --version in that image                               2.1.239
Nothing was deployed. No port or compose change.
```

## Review findings fixed

- Finding: an independent review found no blockers. After the first commit, one gap was closed: the test did not run in CI when its other inputs changed.
  - Fix: the workflow also starts on `orion/consult/core.py` and `config/person_model/people.yaml`.
  - Evidence: commit `f81bbea1fd`.
- Finding: a second review, of the line beside the message, found that on a resumed turn it sat directly under the last speaker's message. Claude could read it as Orion's own words.
  - Fix: a blank line now separates them.
  - Evidence: `test_the_pronoun_line_is_not_glued_to_the_last_speakers_message`, which fails on the old layout.

## Restart required

Only `orion-room-companion` needs it. Claude's room replies stop while it restarts. From the clean primary main checkout, after Juniper's yes:

```bash
ORION_DEPLOY_ASK="<services, what stops, how long>" scripts/safe_docker_build.sh orion-room-companion up -d --build
```

A `git pull` on the primary checkout would also rebuild `orion-harness-governor`, because it imports the registry (`scripts/rebuild_affected_services.py --base origin/main` lists both). That restart can interrupt a background turn of Orion's; the script waits for chat turns first.

## Risks / concerns

- Severity: low
- Concern: the test catches the known wordings and "its/itself/he/him" after Orion's name. It does not catch every plain "it".
- Mitigation: the general check is issue #4213.
- Severity: low
- Concern: the pinned Claude CLI will get old, and nothing raises it.
- Mitigation: the Dockerfile says what to check before raising it. After the deploy, check `claude --version` in the container.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5240

🤖 Generated with [Claude Code](https://claude.com/claude-code)
