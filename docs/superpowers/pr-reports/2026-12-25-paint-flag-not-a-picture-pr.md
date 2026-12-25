# A command flag typed into a prompt slot became an asked picture

## Why this exists

Whatever a turn hands to `dig paint` is treated as the words of a picture, including a command-line
flag. On 2026-12-24 a turn ran `python -P -m orion.dig paint --help`. The dig's argument parser takes
everything after the command as free text (`argparse.REMAINDER`, and the parser is built with
`add_help=False`), so `--help` arrived as the prompt, Hub accepted the ask, one of the six daily slots
and a diffusion run were spent, and the finished picture went out in chat and by email. The file is
`orion/dig/paint.py`.

## The broader arc

`docs/superpowers/specs/2026-12-18-orion-paints-from-a-turn-design.md` — "Orion can paint from a
turn". The dig is the only door a turn has to the painter; one ask per turn, at most six accepted asks
per Denver day, and every accepted ask is delivered twice, in chat and by email. The spec's own named
dangerous failure is asks that cost more than they are worth (a turn that paints in a loop, many turns
filling the inbox). This is an ask of that shape produced by typing rather than by intent.

## What came before

- PR #5422 built the asked-picture lane: `orion/dig/paint.py`, Hub `POST /api/paint`, the notice
  table, and the chat and email delivery. This adds the input check that lane's prompt slot never had.
- PR #5847 fixed `dig paint last` crashing with a `TypeError` (`a2bc2dc82`). Same file, same lesson:
  what the dig prints is a receipt for a run that really happened, so what it accepts matters.

## Related tickets

None found. Searched the issue list for `paint prompt`, and the open paint issues are about other
things: issue #5435 (a paint notice entering the concept corpus), issue #5438 (how a notice's caption
is marked in chat history), issue #5442 (the verify-live check for the first asked picture),
issue #5454 (a notice sent before its chat row exists is never rewritten). None is this.

## What this changes

A stray option is answered where it is typed, and nothing is spent. `dig paint --help`, `dig paint -h`,
and an option anywhere after the command (`dig paint "a cat" --dig 2026-12-25`) now print why nothing was
asked and how to ask, without calling Hub: no day slot, no diffusion run, no chat message, no email.
`dig paint help`, with or without more words, prints the usage. To paint words that look like an option, quote
the whole picture as one argument: `dig paint "--cat in the snow"` paints.

## What this does not do

- It does not add a check on the Hub side. `accept_paint` in `services/orion-hub/scripts/paint_routes.py`
  still accepts any prompt whose clipped form is not empty. The dig is the only code in this repo that posts
  an asked-paint prompt, and it is where command-line words arrive, so the check sits there. A second
  client of that endpoint would need its own check.
- It does not cancel an ask that was already queued, or change what the ledgers hold about the one from
  2026-12-24.
- It does not open `orion_paint_notice` to `orion_readonly`. The ask is already readable elsewhere (see
  "What Orion can check").
- Not live yet: `UNVERIFIED` on the running system. See "How it reaches Orion".

## Summary

- `_stray_flag(args)` returns the first argument, at any position, that is an option by itself:
  `--name`, `--name=value`, or one ASCII letter after a single dash. An argument with a space in it is words.
  `-5`, `-`, `--`, `---`, `-ish` and `-élan` are words too.
- `cmd_paint` answers such a list with `not queued: <word> reads as a command flag, not the words of a
  picture` plus the usage. It returns before the turn check and before any Hub call.
- `help` as the first argument prints the usage.
- The check sits after the `last` branch, so `paint last` and `paint "last night"` are unchanged.

## Outcome moved

An asked picture produced by a stray option: possible before (one was, on 2026-12-24), refused before the Hub
is called after. The tests go through the dig's real `main()` and argument parser.

## Current architecture

A turn's `dig paint "<words>"` posts `{turn_id, prompt}` to Hub; Hub clips to 45 words, checks the one
per turn and six per day caps, submits one `reverie.visual` durable run, and inserts a notice row that
later sends chat and email. The dig's only input check was that the clipped prompt is not empty.

## Architecture touched

`orion-dig` (the kit a turn runs) only. No schema, no bus channel, no API change, no service restart.

## Files changed

- `orion/dig/paint.py`: `USAGE`, `_OPTION_RE`, `_stray_flag()`, and two early returns in `cmd_paint`
- `orion/dig/tests/test_paint.py`: refusals, help, and words that must still paint, through the real parser
- `orion/dig/README.md`: the `paint` row
- `scripts/apply_orion_readonly_grant.py`: one docstring line, no code
- `config/orion_readonly_open_columns.txt`: one line that turns the static gate green again (see Risks)
- `docs/superpowers/pr-reports/2026-12-25-paint-flag-not-a-picture-pr.md`: this report

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: `dig paint` with an option anywhere after it, or with `help` first, no longer calls Hub
- Compatibility notes: the dig's own receipts are text, and the new ones follow the existing
  `not queued: ...` form

## Env/config changes

None. No key added, removed, or renamed.

## Tests run

```text
pytest orion/dig/tests/test_paint.py    29 passed
pytest orion/dig/tests                  739 passed, 3 skipped
```

Broken on purpose: with only the first and last argument checked, as in the first version of this PR, the
`"a cat" --dig 2026-12-25` and `a --help on the wall` cases fail. The dig has no eval for this command, and none was added:
the rule is deterministic.

## Live checks, from this branch

Run against a closed port as the Hub url, so a broken guard could not queue a real picture.

```text
paint --help                      not queued: --help reads as a command flag + usage; no call
paint "a cat" --dig 2026-12-25    not queued: --dig reads as a command flag + usage; no call
paint -- --cat                    not queued: --cat reads as a command flag + usage; no call
paint help me                     usage; no call
paint "--cat in the snow"         reached the Hub url (URLError), so not refused
```

## How it reaches Orion

A turn's dig imports `/mnt/orion-fcc/repo/orion` first (`extend_fcc_subprocess_env` in
`orion/fcc/context_budget.py` puts that folder ahead of `/app`). The harness governor resets that folder to
`origin/main` every 30 minutes (`services/orion-harness-governor/app/sandbox_sync_loop.py`), and each deploy
also asks for it (`scripts/sync_fcc_sandbox_after_deploy.sh`). So the fix arrives at the first sync that
succeeds after Juniper's merge, with no service restart. A sync skips while a turn is running, so it can be later than
30 minutes.
Before the merge, read 2026-12-25 19:08 UTC: `/mnt/orion-fcc/repo/orion/dig/paint.py`, no `_stray_flag`, at
`pr4787-3351-gecb21f0958`.

## What Orion can check

The database items read as `orion_readonly`. The last two are files in the sandbox folder.

- The 2026-12-24 ask: `orion_turn_step`, turn `0e5fd15c-c4ac-5e4c-8f9c-beb840614283`, step 13 (the command) and
  step 15 (`queued`, `prompt: --help`). Also `reverie_visual_chain`, where `chain_json` has `asked_turn` true
  and `prompt` `--help`.
- The day count: Hub counts `orion_paint_notice` rows per Denver day. A close stand-in is distinct
  `turn-paint:` ids in `reverie_visual_attempt`: 1 on 2026-12-19 and 1 on 2026-12-24. It misses an ask
  whose run never started, and uses the start time, not the ask time.
- A refusal after the merge: the same `orion_turn_step` rows, with `not queued: --help reads as a command
  flag` in the tool result (`summary`, and `step` under `raw`), and no `turn-paint:<that turn>` row in
  `reverie_visual_attempt`.
- How many refusals: the dig keeps every answer to an ask in `/mnt/orion-fcc/dig/<dig>/paint-<n>.json`.
  `grep -l 'reads as a command flag' /mnt/orion-fcc/dig/*/paint-*.json` lists them. One is there already,
  2026-12-25 15:15 UTC, from testing the first version of this branch.
- Whether the sandbox is current: `/mnt/orion-fcc/.fcc-sandbox-sync.json` (last attempt and last success), and
  `git -C /mnt/orion-fcc/repo rev-list --count HEAD..origin/main`.

## Risks

- Grouped short options such as `-hv` still paint. The dig has none, and refusing them would refuse `-ish`.
- `want ... --because`, `body move ... --why` and similar keep every word after that flag, so a `--dig` typed at
  the end lands in the reason. The act itself is still the one that was asked for.
- This PR also lists `self_concept_history.withdrawn_at` and `withdrawn_reason` in
  `config/orion_readonly_open_columns.txt`. PR #5941 added the columns without that, so the static gate is red on `main`.
  Several open branches carry the same line, letter for letter, so whichever merges first lands it and the rest merge clean.
  The columns say Orion took an answer back, and tell no experiment arm. This grants nothing: Orion reads the whole table.
- That line alone does not turn the live blind check green. It also fails on `row_mark`, which should clear when the view
  file of PR #5922 is applied, with Juniper's yes. Read grants merged by PR #5934 and PR #5922 wait on that check.
- The deploy-time sandbox sync failed once, at 2026-12-25 19:01:42 UTC (`result=skipped_no_workspace`). The
  cause is not known. The 30-minute sync does not depend on it.
- Nothing makes the sandbox current within a set time. At 2026-12-25 20:43 UTC it was 24 commits behind `origin/main`;
  the last success was 18:54 and the newest try skipped because a turn was running. Issue #5369 is open for this.
- A refusal is kept in a file and in the turn's steps. It is not an act on the ledger.

## Review findings fixed

Orion's review (thread `1278b7ebee66`), then a second code review of the new diff:

- Finding (Orion): an option in the middle, such as `"a cat" --dig <day>`, still painted.
  - Fix: every argument is checked. Evidence: the `--dig` test cases.
- Finding (Orion): the `--` test did not match the real parser, which drops `--`.
  - Fix: the tests go through `main()`. Quoting is the documented way out.
- Finding (Orion): `paint help <more words>` still painted.
  - Fix: `help` first prints the usage. Evidence: `test_paint_help_prints_the_usage`.
- Finding (low): `"--mood=blue stair at dusk"`, quoted, was refused.
  - Fix: an argument with a space in it is words. Evidence: its test case.
- Finding (medium): this report still described the first version.
  - Fix: rewritten.

Orion's second review:

- Finding: the apply script said Orion can read `orion_read_grant_applied`. They can not yet.
  - Fix: the docstring names the grant file that has to be applied first.
- Finding: only this report said that the dig is the one client of `POST /api/paint`.
  - Fix: a comment on `ASK_PATH` in `orion/dig/paint.py` says so, and what a second client must do.
- Finding: a refusal looked like it left no trace.
  - Fix: it leaves a file. The README says where, and every refusal case in the tests now checks it.

The first review, of the first version (some of its fixes are replaced by the ones above). An independent review of the diff (not of this report) ran before the pull request was opened. It found
no blocking issue: the check sits after the `last` branch, so `paint last`, `paint "last night"`, an
empty prompt and a no-turn call are unchanged, and it found no other caller of `cmd_paint` or of
`POST /api/paint`.

- Finding (low): the first version refused any first or last word starting with a dash plus a letter,
  so real prompts were refused — `-ish`, `-like`, and unicode words such as `-élan`, since
  `str.isalpha()` is true for accented letters — and the usual `--` escape does not work here, because
  `argparse.REMAINDER` swallows the first `--` (verified: `paint -- -ish cat` arrives as
  `['-ish', 'cat']`).
  - Fix: only the dig's own flag shapes are refused (`--` plus a character or more, one ASCII letter
    after a single dash). `-ish`, `-élan` and the rest now paint; the cost that remains is stated in
    `_stray_flag`'s docstring and covered by the second test.
  - Evidence: `_stray_flag` in `orion/dig/paint.py`; the live check for `-ish light at dusk` above.
- Finding (low): a bare `--` was classed as a flag, so a direct caller got "`--` reads as a command
  flag". Unreachable from the CLI for the reason above, but confusing.
  - Fix: `--` must have at least one character after it. A bare `--` is now words, and tested.
- Finding (process): no report file in the tree when the review ran.
  - Fix: this report, added before the pull request was opened.
- Finding (info, not changed): a Hub-side check would sit where the run is spent and the email is sent.
  - Reason: `accept_paint` keeps its policy thin (turn, cap, empty), a flag-shaped prompt is a typing
    artifact rather than corrupt data, and refusing it at the API would make a genuinely wanted
    `-ish` prompt unpaintable with no workaround. Recorded above as a limit for any future client.
- Finding (info, accepted): arguments that read as a flag outside a turn now return the usage receipt
  instead of "this only works inside a turn". No test pinned the old wording, and the usage line is the
  more useful answer.

## Restart required

None. It is live for Orion's dig at the first sandbox sync after the merge.
