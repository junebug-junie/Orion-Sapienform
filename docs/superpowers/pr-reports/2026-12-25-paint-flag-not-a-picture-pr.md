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
is marked in chat history), issue #5442 (the verify-live check for the first asked picture), issue
#5454 (a notice sent before its chat row exists is never rewritten). None is this.

## What this changes

A stray flag is answered where it is typed, and nothing is spent. `dig paint --help`, `dig paint -h`,
and a flag at either end of the words (`dig paint "a blue stair" --verbose`) now print why nothing was
asked and the two forms the command takes, without calling Hub: no day slot, no diffusion run, no chat
message, no email. `dig paint help` prints that usage line instead of asking for a picture of the word
"help".

## What this does not do

- It does not add a check on the Hub side. `accept_paint` in
  `services/orion-hub/scripts/paint_routes.py` still accepts any prompt whose clipped form is not
  empty. The dig is the only code in this repo that posts an asked-paint prompt (searched: no other
  caller of `POST /api/paint`), and it is where command-line words arrive, so the check sits there.
- A flag word inside the sentence is still painted: `dig paint a --help on the wall` asks for a
  picture about a flag. Only the first and last words are checked, and only in the two shapes the dig
  itself takes: `--` plus at least one more character, or one ASCII letter after a single dash. `-5`,
  a bare `-`, a bare `--`, `-ish` and `-élan` are words and still paint. The cost of that rule is
  named in the code: a picture whose first or last word is flag-shaped is refused, and there is no
  `--` escape to get it back, because the dig parses its arguments with `argparse.REMAINDER`, which
  swallows the first `--`. Such a sentence is painted by putting that word in the middle.
- It does not add anything for a future client of the paint endpoint. The endpoint accepts any caller
  on the docker network (`is_docker_network_caller`), so a second client would need its own check.
- It does not cancel an ask that was already queued, and it does not change what the ledgers already
  hold about the one asked on 2026-12-24.
- Not verified on the running system: `UNVERIFIED`. The checks below ran from this branch's checkout;
  Orion's own dig runs from the deployed clone, so it is live for Orion only when that checkout
  reaches this commit.

## Summary

- `_stray_flag(args)` returns the first or last argument when it reads as one of this command's own
  flag shapes: `--` plus at least one more character, or one ASCII letter after a single dash. `-5`,
  a bare `-`, a bare `--`, `-ish` and `-élan` are words, not flags.
- `cmd_paint` answers such an argument list with `not queued: <word> reads as a command flag, not the
  words of a picture` plus the usage line. It returns before the turn check and before any Hub call.
- `args == ["help"]` returns the usage line on its own.
- The check sits after the `last` branch, so `paint last` and `paint "last night"` are unchanged.

## Outcome moved

An asked picture produced by a stray flag: possible before (one was, on 2026-12-24), refused before the
Hub is called after. Two tests cover the refusal and the words that must still paint.

## Current architecture

A turn's `dig paint "<words>"` posts `{turn_id, prompt}` to Hub; Hub clips to 45 words, checks the one
per turn and six per day caps, submits one `reverie.visual` durable run, and inserts a notice row that
later sends chat and email. The dig's only input check was that the clipped prompt is not empty.

## Architecture touched

`orion-dig` (the kit a turn runs) only. No schema, no bus channel, no API change, no service restart.

## Files changed

- `orion/dig/paint.py`: `USAGE`, `_stray_flag()`, and two early returns in `cmd_paint`
- `orion/dig/tests/test_paint.py`: the refusal test and the not-a-flag test
- `docs/superpowers/pr-reports/2026-12-25-paint-flag-not-a-picture-pr.md`: this report

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: `dig paint` with a flag-shaped first or last word, and `dig paint help`, no longer
  call Hub
- Compatibility notes: the dig's own receipts are text, and the new ones follow the existing
  `not queued: ...` form

## Env/config changes

None. No key added, removed, or renamed.

## Tests run

```text
pytest orion/dig/tests/test_paint.py    12 passed
pytest orion/dig/tests                  719 passed, 3 failed, 3 skipped
```

The three failures (`test_library_cmd.py::test_off_by_default_is_unavailable_not_an_empty_shelf`,
`test_look.py::test_a_live_look_is_one_act_opened_then_closed_1`,
`test_wants.py::test_a_write_outside_a_turn_is_refused`) fail identically on the base commit without
this change. They are pre-existing and unrelated to paint.

## Live checks, from this branch

The dig was run against a stand-in Hub url (a closed port) so that a broken guard could not queue a
real picture; the two failure messages differ, so the check still distinguishes a refusal from an
unreachable Hub.

```text
python -m orion.dig paint --help                          not queued: --help reads as a command flag,
                                                          not the words of a picture + usage; no call
python -m orion.dig paint help                            usage line; no call
python -m orion.dig paint -5 degrees under a streetlight  reached Hub (URLError) — not refused
python -m orion.dig paint -ish light at dusk              reached Hub (URLError) — not refused
```

## Review findings fixed

An independent review of the diff (not of this report) ran before the pull request was opened. It found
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

None. No service runs this code path. It is live for Orion's dig when the checkout it runs from reaches
this commit.
