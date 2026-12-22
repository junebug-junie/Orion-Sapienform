# Plain-language pull request brief

Read this before you open a pull request. The six parts below go at the top of the description, before `## Summary`. The checker refuses `gh pr create` when a part is missing or empty. It does not grade the prose.

Look these up. Remembering the current session is not enough.

1. Read the change well enough to say what it does in plain words.
2. Search `docs/superpowers/specs/` and the issue list for the broader arc. Read the design spec's summary when one matches. Do not read an unrelated spec all the way through.
3. Read each related ticket with `gh issue view`. Rewrite it as one sentence. If it is still opaque, say so and name the one concrete clue (a file, a log line, or an error).
4. Look up earlier merged pull requests on the same work. One sentence each on how this follows them.
5. Write impact and limits from the change plus those sources. Do not claim the live system changed unless something already showed it. If it is not shown, say it is not verified on the running system.

Write these headings, in this order, on their own lines:

## Why this exists

One short paragraph. The first sentence is the problem a person would recognize. A file name may follow. It does not lead.

## The broader arc

The epic or design this belongs to, and what that arc is trying to finish. If there is no epic, write `No broader arc found` and name what you searched. Do not invent an epic.

## What came before

Earlier pull requests or decisions this continues. One sentence each: what it did, and how this follows. If this is the first, say so in a sentence.

## Related tickets

Every issue this closes, follows, or depends on. One sentence in plain words, then the issue number (`issue #1234`, never a bare `#1234`). A link or a title alone does not count. The checker refuses a bare `#N` here. `Fixes #N` stays legal, and the GitHub check looks up `issue #N`, `Fixes #N` and issue links. If the ticket is still opaque after reading it, say that.

## What this changes

What a person, or Orion, can do or see afterward that they could not before. If the change only affects coding tools, say that.

## What this does not do

The limits, in plain words.

Then the technical report, starting at `## Summary`.

Hook overrides, not service env. `ORION_ALLOW_PR_NO_BRIEF=1` waives the client hook for one command. `ORION_PULL_REQUEST_BRIEF_GATE=0` turns the client hook off. The GitHub check named `pull-request-brief` still reads the stored description. Neither key is a service env key, so they are not in a service `.env_example`.

The label `no-brief` waives that GitHub check. The summary says `waived by label`. Adding or removing the label runs the check again. The client hook does not read the label. A local `gh pr create` still needs the brief, or `ORION_ALLOW_PR_NO_BRIEF=1`.

The waiver skips the whole check: the six parts and the issue lookup. Every run leaves one line, as an annotation on the check and in the step summary. It starts with `checked:`, `waived by label` or `failed:`. In the checks list a waived green and a checked green both read `pass`. The `no-brief` label on the pull request and that annotation are the only places that tell them apart.

The check reads the description and labels that GitHub put in the event, not a fresh copy. A push, an edit, or a label change starts a new run. Nothing else does. A push is not a reliable backstop: it fires only when someone pushes. If GitHub drops an `edited` event, the last result stays until the next event, green or red. This happened once: on pull request #4905 the edit at 2026-12-09 20:46:02Z started no run (the pull request's edit history has it; the workflow run list and the check runs on that head have no run after 20:45:29Z). Re-running an old run does not help, because a re-run replays the old event with the old description. To force a fresh read, edit the description again, or remove and re-add a label. Before a merge, check that the latest `pull-request-brief` run started after the last description edit.

The label is a repo setting, not a file. If it is deleted or renamed, nothing can be waived and the check goes red, so the failure is loud. The match ignores letter case. GitHub's timeline on the pull request records who added the label and when. Nothing records why, so say why in a comment.
