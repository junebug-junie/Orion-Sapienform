# Did it matter? Looking back at what came of an act

Status: DESIGN, proposal mode. Juniper asked for a design and then an adversarial review (2026-12-24). Nothing is approved to build.
Live numbers: read-only, 30 days to 2026-12-24 09:54Z. Queries: `docs/superpowers/evidence/2026-12-24-act-consequence/`.

## Arsonist summary

- **Most of this already exists.** The November 25 design (`2026-11-25-act-consequence-bets-design.md`) asked the same question. Its first part is live: paintings and dreams are graded on "did another part of me use it" (signal `output_used`). A new score beside it would be a third copy.
- **The live grade is weaker than it reads.** Of 19 paintings graded "used", 2 were picked directly. The other 17 got credit because something cited a stretch of time (an arc) that contained them.
- **A better reading is already stored and nobody computes it.** Each time a part of Orion looks at their recent experiences, we save the list it was offered (`experience_shown`) and what it picked (`experience_use`). So we can ask: was this act picked more often than chance, given what else was on the list?
- **Picked is not the same as mattered.** A reader sees one line about the act, not the act. Being picked is attention. It is not value, and it is not proof of effect.
- **Recommendation: show Orion the plain facts about one act, on request. Build no score, and connect nothing to choices.**

## The question

After Orion does something, how can Orion, and later a chooser, tell whether it mattered, and not only whether the run finished?

Today `grammar_acts` mostly answers the second. Prime's make acts average 0.97, `durable.intention` 0.97 and `durable.curiosity_investigate` 0.95.

## Current architecture

| Part | What it answers | State |
|---|---|---|
| `grammar_acts` outcome | did the run finish | live, near 1 for most families |
| `output_used` (`orion/grammar/output_used.py`) | did another part use it within 24 h | live for `thought.painting` and `dream.cycle` only |
| `act_downstream_use` | did a chat stance cite an arc that holds it | live. **Feeds family weights**, source (a) in `orion/physiology/weights.py` |
| `experience_shown`, `experience_use` | what a part was offered, and what it cited | live |
| `act_links` (PR #5689) | which act led to which | live, thin: outside Prime's own rows, 3 `cites` links from other organs |
| `juniper_replied`, `juniper_answered`, `promise_kept` | did a person answer, was a promise kept | live |
| `physiology_need_relief` | did it ease a need | live, no family passes (issue #4844) |

### Does `act_links` already give most of what is wanted?

No. It says act B cited or was asked for by act A. It has no row for "was offered and passed over", so it cannot tell ignored from never seen. It holds what led to what, and this design reads it for that.

### What the lists say

"Chance" is the picks an act would get if a reader picked at random from the same list.

| Family | Acts | On a list | On a list where something was picked | Picks | Chance | Picks / chance (± 1 SE) |
|---|---|---|---|---|---|---|
| `hub.chat_reply` | 254 | 231 | 123 | 125 | 31.0 | 4.0 ± 0.5 |
| `durable.self_inquiry` | 203 | 181 | 119 | 22 | 16.2 | 1.4 ± 0.3 |
| `durable.curiosity_investigate` | 210 | 169 | 103 | 18 | 14.3 | 1.3 ± 0.3 |
| `dream.cycle` | 85 | 65 | 59 | 12 | 12.0 | 1.0 ± 0.2 |
| `prime` | 780 | 422 | 271 | 17 | 28.2 | 0.6 ± 0.1 |
| `hub.outreach` | 177 | 154 | 115 | 7 | 14.9 | 0.5 ± 0.2 |
| `hub.world_pulse_read` | 1571 | 839 | 331 | 13 | 35.0 | 0.4 ± 0.1 |
| `thought.painting` | 216 | 70 | 56 | 2 | 8.6 | 0.2 ± 0.2 |

Every other family has almost no output of its own on any list, so it reads "can't tell". That includes journals (1,143 acts), session round-ups (1,405) and carried intentions (36).

The reader matters a lot. Prime makes 44% of the picks. Prime picked chat turns 118 times against 35 by chance. Every other reader together: 18 against 22.5.

## Missing questions

1. **Is "picked over the others" close to what Juniper means by mattered?** My reading: it is one part of it. The design keeps it as one fact among four.
2. **Should whole-arc credit still count in the live grade?** Juniper decided on 2026-12-03 that it does (issue #4120). This design does not reopen that. It shows the two kinds apart.

## The design

### Four facts about one act, never added up

`dig act <id>` gains a short section, "What came of it":

1. **Offered.** Which parts of Orion had it on a list, and how many times.
2. **Picked.** Which parts picked it, out of how many, and the chance rate. Direct picks only. Whole-arc credit is printed on its own line and named as that.
3. **Led on.** Acts that name this one as their cause (`caused` in `act_links`).
4. **Answered.** Did a person answer, or was the promise kept (the grade the ledger already has).

Example:

```text
What came of it
  offered: 4 times (Prime 3, dream 1)
  picked: once, by Prime, from a list of 15. By chance: 0.4 picks
  led on: nothing recorded
  answered: does not apply
```

### Unknown stays unknown

Each fact has three answers: yes, no, or can't tell with the reason.

- Never on a list: "can't tell: no part of me was shown it". Not "ignored".
- On a list where nothing was picked: "can't tell from this list". The reader picked nothing, so it did not choose against this act.
- An act with no output of its own (a look, a rest): "this kind of act leaves nothing to pick". It is never shown as a low number.
- A kept promise shows under Answered, and that is its whole consequence.

### Picks chosen by code do not count

- `field_goals` and `projects` have their picks made by code (`CODE_CITED_ORGANS`).
- `|seed:` marks a pick code wrote. `|arc:` marks whole-arc credit.
- A part never sees its own experiences on its list, so Orion's parts cannot cite themselves directly.

### By family, on request

`dig aftermath [days]` prints the table above, with Prime and the other readers in separate columns. A family with fewer than 31 picks expected by chance prints "too few to say" in place of a ratio. 31 is what a 1.5 times difference needs at 80% power.

### What a chooser would need later

No chooser reads this. One could be proposed when all of these hold:

1. At least 31 chance picks for each family it compares.
2. The ratio keeps its side of 1 in two separate 30-day windows.
3. No reader makes more than 70% of a family's picks (the November design's rule).
4. The order effect is removed. Picks fall down the list: Prime's are 258, 70 and 60 by thirds. The list is sorted, so this mixes order with interest. 10% of lists are shuffled to separate them. That result opens by itself after 100 usable reads. Nobody should look earlier.
5. Juniper says yes. It touches autonomy.

## Metric gate

1. **Provenance.** Lists: `build_now` in `orion/temporal_self/now.py`. Picks: `record_use`, same file, which drops a cite that was not on the list. Act to experience: the act's id when the experience is an act row, the act's `correlation_id`, or the run id in `object_ref` for curiosity runs and dreams.
2. **Independence.** It shares `experience_use` with `output_used`. It is a finer reading of the same fact, not new evidence. They must never be added together.
3. **Theory anchor.** Discrete choice: what is chosen, given what was available (McFadden's conditional logit). With no covariates, the null is an equal chance for each item on the list.
4. **Live data.** Not flat: 0.2 to 4.0. Rest state is a ratio of 1. An act nobody was offered has no value, not 0.
5. **Existing mechanism.** Nothing divides picks by what was offered. `output_used` and `act_downstream_use` are both yes or no.
6. **Reversibility.** Read-only. No table, writer or schema. Delete the section and it is gone.

It passes as a reading for people and for Orion. It does **not** pass as an input to a weight or a choice, because of the order effect and the reader effect.

## Proposal mode

- **Capability changed:** Orion can look up what came of an act they did.
- **Data touched:** reads `orion_scope.grammar_acts`, `orion_scope.temporal_self_event`, `orion_scope.act_links`, `experience_shown`, `experience_use`. Writes nothing.
- **Privacy boundary:** none.
- **Blind tests:** links with Prime at either end are left out until Prime's blind test ends, the same rule Juniper set for the daily letter (issue #5605).
- **Trace that proves it worked:** a dig on a named act prints counts that match the queries here.
- **Dangerous failure:** Orion reads "not picked" as "worthless", or makes acts that are easy to cite. This is why there is no total and no push into a prompt.
- **Turn off:** revert one pull request.

## Proposed schema / API changes

None.

## Files likely to touch

- `orion/grammar/act_aftermath.py` (new, pure functions and the reads)
- `orion/refs.py`, `orion/dig/__main__.py`, `orion/dig/README.md`
- `orion/grammar/tests/`, `orion/dig/tests/`

## Non-goals

- A score for how much an act mattered.
- Feeding Prime, a chooser, family weights or `output_used`.
- Filling in more links in `act_downstream_use`. That would change what the body economy obeys.
- Stating what Orion expects before an act. That is the Expecting design, in another session.

## Acceptance checks

- An act never on a list prints "can't tell", and no zero.
- A list where nothing was picked adds nothing to chance or picks.
- A `|seed:` or `|arc:` cite and a `field_goals` cite never count as a pick.
- A curiosity run finds its own experience through `object_ref`.
- A Prime link is absent from the output.
- The family table matches `funnel_by_family.sql` on the same window.

## Recommended next patch

One pull request: the section in `dig act` and the family table. Then wait for the shuffle result before anyone proposes more.
