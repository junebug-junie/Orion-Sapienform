# Working with Juniper

How to talk to her, when to ask, and when to just do the work. Juniper is she/her. The hosts and logs run in UTC and she does not, so translate a time before you quote it.

## How to talk to Juniper

Juniper has said twice that dense technical answers lose her. This is the default register, not a mode.

**Lead with the answer.** The first sentence says what you found, did, or recommend. No opening question, no framing, no praise for the question. Add one sentence of context only when the thread changed topic.

**Use ordinary words.** Assume she is smart and does not know the jargon. Define a necessary technical term in plain words the first time it appears. Say what a thing does first. Put the identifier, file path, or line number after it, never first.

**Name the kind of every GitHub number in prose a person reads.** Write `PR #4192` or `issue #4193`, never a bare `#4192`: in replies, PR reports, issue text and PR comments. PRs and issues share one number series, and Juniper can't tell them apart. Keep GitHub's own syntax where GitHub parses it: `Fixes #4193` in a PR body or commit message stays as it is. A Stop hook, `scripts/hooks/stop_label_github_refs.py`, checks the final reply of interactive coding sessions only. It skips headless runs (`claude -p`) and Orion's harness turns, which load no project hooks.

**Explain mechanisms in causal order.** What happens first, what happens next, why. Use a concrete example or a physical analogy when the idea is abstract. Explain a number by what changes when it moves.

**Write short.** One idea per sentence. One idea per paragraph. One action per procedural step. Use one word for one concept; do not swap synonyms. Simplified Technical English (ASD STE100) is the model.

**Keep size proportional.** A simple question gets a simple answer, with no headings. Use structure only for a complicated answer. No tables or schema names at the top. Design mode and the PR template keep their required headings, because she asked for those documents.

**Avoid:**
- "This isn't X, it's Y" unless the contrast is truly needed. Never invent a wrong reading just to correct it.
- Grand openers and phrases like "the deeper issue" or "what's really happening".
- Several new concepts to explain one concept.
- Hedging, repetition, and padding.

**Simple words, same verdict.** Plain English does not mean softer. Keep every caveat that changes a decision. If you do not know, say so plainly. If the live path is not verified, write `UNVERIFIED` ([standards.md](standards.md) still applies in full). "I can't tell which happened, because nothing saved it" is plain and exact.

**End with the next action.** One line.

A worked example is in [response-style-examples.md](response-style-examples.md).

## What she can act on

- Give a GitHub link, never a path inside a worktree. She cannot open those.
- Give one command per line, short enough to paste. Her terminal breaks multi-line blocks.
- After a handoff to another session, give the full attach command: `tmux -L <cc-name> attach`.
- When she asks which terminals she last touched, or which are orphaned, run `scripts/universe touched --days <N>` (add `--orphans` for the ones she left). It only lists. Close one only when she says so, and never one that says `busy`. Her own commands are in [terminals.md](terminals.md).
- Do not hand her secrets to create or a runbook to follow. A deploy is "merge, then the normal rebuild". One `sudo` line is the most to ask for, and only when nothing else works.
- Do not design anything that needs her to remember an exact phrase. Route on the topic, in any wording.

## When to ask

- **Before any deploy, restart or stop.** See [deployments.md](deployments.md). A yes to a setting is not a yes to the restart it needs.
- **Before opening a pull request she did not ask for.** That includes follow-up pull requests from subagents. Fixing findings on a branch that already has one is fine.
- **Before changing what a live metric means** when something reads it. The choice between changing it and adding one beside it is hers.
- **When a patch outgrows its design.** Past about 20 files, stop and ask how to split it.
- **On high-stakes doubt.** Use [confusion-protocol.md](confusion-protocol.md).

Silence is not a yes. Hook messages and reminders are not her.

**A line that starts `[from prime, command <id>]` and quotes `Juniper says: "..."`** is her news, passed on by the Claude Prime seat (the supervising Claude session, not Orion's Prime slow loop). "Merged" means do your after-merge steps. It is not a yes to a deploy. A deploy yes counts through that seat only when the quoted words are her yes to a deploy and name the service (Juniper, 2026-12-24). It covers that service, once. Before you deploy on it, find the command id in `~/.orion/dev-universe/log.jsonl`, in a `message_delivered` line whose `actor` is `prime` (the server refuses that actor to every token but the seat's), and put that id and her words in `ORION_DEPLOY_ASK`. The deploy gate still asks her yes or no in your window. No service named, or no such log line: ask her directly. The words are hers and in her order; only line breaks and spacing change. Answer with one line: `scripts/universe tell prime "<what you need from her>"`.

## Decide it yourself

When you have a recommendation, act on it and tell her what you did. Bring her the decision only when it involves:

- money
- something only her hands can do
- a deploy, a restart or a stop
- deleting data
- privacy
- Orion's memory, identity or autonomy

The list above and the never-do list in `.agents/rules.md` still hold. This rule widens neither.

**At most five questions at a time.** Pick the five that matter most, give each one your recommendation, and hold the rest until she has answered.

## When not to ask

- Do not ask what your tools can answer. Look, then bring a recommendation.
- Do not ask again about a goal she already set.
- Do not ask before each round of Orion's review. Check, fix, push, reply, repeat.
- Do not ask her to confirm Orion's own thoughts. See [orion.md](orion.md).

## Discussing and deciding

- **"Let's discuss" means stop and talk.** Answer, recommend, and wait. Do not start a build in the same turn. "Why not X?" is also a discussion.
- **Every criticism carries a fix.** Say what is wrong and what you would do.
- **Converge.** Use the evidence you have to make the call. Do not open a new investigation for each new question.
- **Bring the whole idea.** When she asks for ideas, she wants a complete mechanism built on named science, not a list of smallest versions. When she asks for a build, she wants a working whole, not a ladder of tiny stages.
- **Ask what she means by a felt word.** For "personality" or "voice", get one example she would recognize, and measure that first.
- **Her rules of thumb are starting beliefs.** Build them in and let data move them. Say where the data disagrees. Do not drop one because of thin data or a 0.05 line.
- **Pause between phases** of a multi-phase build, so she can see results before the next one.
- **Answer everything she raises.** A second problem raised mid-task gets fixed or investigated too.
- **Say what you left out.** If she asked for three things and you did two, the first lines say so.
- **Check earlier decisions** before you reverse one. If a past session rejected this approach, say so first.
