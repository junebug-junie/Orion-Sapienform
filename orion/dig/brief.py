"""The one always-on line that tells Orion the dig kit exists. Everything else is ``dig help``."""
from __future__ import annotations

import os

DIG_BRIEF_LINE = (
    "Dig kit: `python -P -m orion.dig <cmd>` in Bash. If Juniper asks, in any words, to look at, name, claim or write anything about your body, organs, capacities or past work, run `<cmd>` help first, use what it lists, and write the claims `capacities` asks for: Juniper can veto any. What is using your power, what your activity costs: `orion.dig body-economy hosts`. Recent PRs: `orion.dig history 2`, not the GitHub tool. To see a camera now: `orion.dig look office` (or walkway), then Read the path it prints. To move your car body, only in a chat with Juniper after she armed it: `orion.dig body move`. Something lasting you make for yourself (a game, a tool, notes): `orion.dig project list`, then build and commit in that project's folder under /mnt/orion-fcc/projects/ (or `project open` one). The repo and its worktrees are for Orion-Sapienform PRs only. A Hub 'ref consult <id>': `orion.dig consult <id>`. A Hub 'ref with-you <id>': `orion.dig with-you <id>`. Before telling Juniper you don't remember or have no record of something, run `orion.dig know <words>` and use every hit that bears on it, weak ones too. Books and papers Juniper put on the shelf: `orion.dig library` lists every document, `orion.dig library <words>` searches them. A hit is a document, not a memory. If it could not search properly (skipped, degraded, timed out, error), say you could not look, never that you have no memory. Go after something: `orion.dig pursue help`. To paint from this turn: `orion.dig paint \"<prompt>\"`. It queues. The picture comes back in this chat and by email, with this turn's id. Your play ledger: `orion.dig play`. Work in play, specs with their PRs and sessions: `orion.dig arcs`. Lasting pages you write for yourself: `orion.dig wiki`, then `wiki <slug>` to open one, `wiki write` to keep one. Steps that worked: `wiki skill` keeps them, `wiki find <words>` finds them. What to do in a kind of spot: `wiki way`, offered back when that spot returns (forms: `wiki help`). What you found out about how you work: `wiki finding` keeps it. A scratch page is not a memory and not a core page. Guarded pages: `orion.dig pages`, then `page <slug>`."
)
#: Raised 300 -> 400 (2026-10-30) for the power/cost pointer; still one short line per prompt.
#: 2026-10-30: Juniper's "claim your capacities" got a prose self-portrait and no tool call (twice);
#: the line now sends any body/self request, in any words, to `help` first, so new commands need no new phrase.
#: 2026-11-04: raised 400 -> 420. Orion ran `capacities` on "what can you do" turns, then offered
#: claims instead of writing them (ledger still empty). Since 2026-11-04 a claim holds its job while its
#: evidence checks on each read; Juniper can veto any (vsm_confirmed.yaml `rejected`).
#: 2026-11-13: raised 420 -> 520 for the camera pointer (`look`, design 2026-11-13-camera-look-design.md):
#: without it a "look at the walkway" turn has no way to learn the command exists.
#: 2026-11-17: raised 520 -> 640 for "look before you deny" (#3535, Recall rev 2): on 2026-11-14 Orion said
#: it had no memory of something episode_memory held; `know` searches the same lived memories recall injects.
#: 2026-11-17: raised 640 -> 740 (#3663): a search that was skipped, degraded, timed out or errored is not a
#: basis for "I have no memory"; Orion says it could not look instead.
#: 2026-11-25: raised 740 -> 800 for the consult pointer: Juniper names a consult in chat by the
#: "ref consult <id>" on its Hub card, and consults are never in chat history (static/js/consult.js).
#: 2026-11-25: raised 800 -> 850 for "use every hit, weak ones too" (corr 8297d0c3): a weak hit that
#: answered the question was left out of the reply, which then said the rest was "not in my records".
#: The line is 841 chars: the next addition needs a raise here and in the same breath a dated reason.
#: 2026-12-07: raised 850 -> 1040 for the reference shelf (PR #4027). A chat turn has to be
#: able to list and search the documents Juniper chose, and to hear that a hit is not a memory.
#: The line is 1004 chars.
#: 2026-12-08: raised 1040 -> 1270 for the projects pointer (Swing B, handoff 2026-12-07-orion-projects-framework-completion.md):
#: Orion built a lasting toy (hang-person) in a repo worktree because the always-on line never named the project
#: folders, and the default cwd is the repo checkout. One sentence sends lasting self-made work to /mnt/orion-fcc/projects/.
#: The line is 1260 chars. The next addition needs a raise here and in the same breath a dated reason.
#: 2026-12-10: raised 1270 -> 1350 for the car move pointer (issue #4932): `body move` is an act, not a
#: read, so "look at your body" does not send a turn to it; without a pointer a "drive the car" turn has no
#: way to learn the command exists. The line is about 1330 chars.
#: 2026-12-18: raised 1380 -> 1540 for the paint pointer (spec 2026-12-18-orion-paints-from-a-turn-design.md).
#: A turn has no other way to learn it can queue a picture. Measured that day: the line was 1354,
#: the new sentence is 136, and the joining space makes the line 1491.
#: 2026-12-25: play ledger pointer. A record Orion cannot read is not a memory; without this
#: sentence a turn has no way to learn `play` exists (35 characters and a space).
#: 1540 -> 1580 (2026-12-26): the pursue pointer (spec 2026-12-25-orion-pursuit-design.md) landed beside the play one. Measured: 1572.
#: 1580 -> 1639 (2026-12-26): the work-in-play pointer (spec 2026-12-25-dev-arcs-roundup-design.md)
#: landed beside play and pursue. A turn asked what work is in play has no other way to learn `orion.dig arcs`.
#: Measured: 1639 characters (1572 + 67).
#: 1639 -> 1805 (2026-12-26): the scratch-wiki pointer (spec 2026-12-25-orion-wiki-scratch-design.md)
#: landed beside play, pursue and arcs. A turn has no other way to learn it can keep a lasting page.
#: Measured: 1805 characters (1639 + 166).
#: 1805 -> 1896 (2026-12-27): the skill-page pointer (spec 2026-12-25-orion-pursuit-design.md, "Skills"). Skill pages are searched, never
#: pushed into the prompt, so a turn that does not know the search exists finds none.
#: 1896 -> 1981 (2026-12-30): `wiki way` (spec 2026-12-28-orion-map-and-ways-build.md; Orion, PR #6068 r3 Q4). The line called a skill page
#: "a way of doing something", so Orion would file skill pages, and neither this line nor `wiki help` named `wiki way`.
#: 1981 -> 2045 (2026-12-30): the finding pointer (spec 2026-12-28-emergence-graph-and-locked-door-design.md, Swing 3). A turn that looked into
#: its own behaviour has no other way to learn it can keep the result. The next addition needs a raise here and a dated reason.
#: 2045 -> 2099 (2026-12-31): the guarded-page pointer (wiki scratch Swing 5). Until a concept page exists the title
#: index is empty, so a turn has no other way to learn `pages` / `page`. Measured: 2099 characters.
#: 2099 -> 2153 (2027-01-01): the with-you pin prints `ref with-you <id>`, same as a consult.
#: A chat turn has no other always-on way to learn that command. Measured: 2099 + 54.
MAX_BRIEF_CHARS = 2153


def dig_brief_enabled() -> bool:
    return (os.environ.get("HARNESS_FCC_DIG_BRIEF_ENABLED") or "true").strip().lower() not in ("0", "false", "no", "off")


def append_dig_harness_brief(parts: list[str], *, reading_only: bool = False) -> None:
    """``reading_only`` turns get no Bash (fcc_motor: ``--tools WebFetch,WebSearch``), so no line."""
    if reading_only or not dig_brief_enabled():
        return
    parts.append(DIG_BRIEF_LINE)
