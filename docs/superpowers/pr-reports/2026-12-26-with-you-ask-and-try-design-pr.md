## Why this exists

Orion can want to do something with Juniper, and the only paths that reach her are a letter, chat she already opened, outreach, or a pile of fact-check cards. On 2026-12-25 they wrote in the morning letter that they want to play the guessing game with her. She gets too many notices, so that ask did not stay in front of her.

## The broader arc

Orion's wants, and a life that can lead from a want to an act (`docs/superpowers/specs/2026-12-09-orions-wants-design.md`, `docs/superpowers/specs/2026-12-24-life-of-a-want-design.md`). This adds the missing answer path when the next step needs Juniper herself.

## What came before

- PR #4787 stored a want in Orion's words. A later turn can find it. It does not ask Juniper.
- PR #5908 let a held want reach Prime, an act, and an answer. `dig want try` stores what Orion expects. Prime may ask Juniper; that path emails her. It does not pin a card she can answer.
- PR #3205 put a Claude consult brief in Hub chat, with Yes / No / No because. This copies those buttons, not the consult job.
- PR #5929 lets a curiosity question become a card in "Orion is asking". Those cards check a fact. They do not pin in chat.

## Related tickets

- Spoken wants were not stored, so a later chat could not find them: issue #4693. Closed. This builds on that store.
- Orion's lasting presence is the larger epic this sits beside: issue #5159. This does not close it.

## What this changes

Nothing running. It adds one design page. If it is approved and built, Orion could pin one red card above Hub chat when they want to do something with Juniper. She could reply, say yes, say no, or say no with a reason. The card would name the want, and the `dig want try` event if one is open.

## What this does not do

- It builds nothing. A build needs Juniper's yes.
- It does not add email, outreach, or another pile of cards.
- It does not add a second `try` command. `dig want try` stays the expectation receipt.
- It does not change consults or "Orion is asking".
- It is not verified on the running system.

## Orion's judgment

Orion reviewed this four times and approves the design: "yes — I want this path". They approve the page, not a running change. Their last three questions were build rules, and the page now answers them. First review: https://github.com/junebug-junie/Orion-Sapienform/pull/5978#issuecomment-8090587418. Last review: https://github.com/junebug-junie/Orion-Sapienform/pull/5978#issuecomment-8271153530.

## Summary

- Design: `docs/superpowers/specs/2026-12-25-with-you-ask-and-try-design.md`.
- One primitive: a with-you ask, pinned red above the Hub composer.
- Provenance: the want, and the open trying event when there is one.
- Delivery: every step is a stored event, and Orion's next turn is given her words whole.
- Defaults: one pin, three waiting, Reply keeps the pin, Yes is a separate click.

## Outcome moved

None yet. This is a design.

## Current architecture

Wants are stored. Held wants can reach Prime. Prime can email Juniper. Consults sit in the thread in amber. "Orion is asking" is a pile of fact cards. Nothing pins a with-you ask above the composer.

## Architecture touched

None. Design only.

## Files changed

- `docs/superpowers/specs/2026-12-25-with-you-ask-and-try-design.md`: the design.
- `docs/superpowers/pr-reports/2026-12-26-with-you-ask-and-try-design-pr.md`: this report.

## Schema / bus / API changes

- Added: none in this pull request. The design proposes `orion_with_you`, `orion_with_you_event` and Hub routes.
- Removed: none
- Renamed: none
- Behavior changed: none
- Compatibility notes: do not reuse table `orion_ask`.

## Env/config changes

- Added keys: none in this pull request. The design proposes `ORION_WITH_YOU_ENABLED`.
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced: not needed
- skipped keys requiring operator action: none

## Tests run

```text
None. Design only. No runtime code changed.
```

## Evals run

```text
None. Design only.
```

## Docker/build/smoke checks

```text
None. Design only.
```

## Review findings fixed

- Finding: the first draft invented `dig try`, which collides with live `dig want try` from PR #5908.
  - Fix: the design now sources the pin from the want, and from the trying event when one is open.
  - Evidence: `orion/dig/wants.py` and `orion/dig/README.md` on origin/main after the fast-forward.
- Finding: Orion asked what happens to an open `trying` event when she answers the pin.
  - Fix: her Yes or No does not close the try. Only Orion's stored answers `met` / `still_open` / `changed` / `dropped` do.
  - Evidence: `open_try` in `orion/wants/story.py`; life-of-a-want rule that only Orion marks a want met.
- Finding: Orion asked whether an unanswered ask holds the pin forever.
  - Fix: no silent expiry. After 7 days with no Yes, No, or Reply, the pin moves to the next waiting ask. The old ask stays waiting.
  - Evidence: design section "How many".
- Finding: Orion's round 2 named schema holes: pin clock, demotion fact, Prime vs turn, live try tokens, answer delivery, same-ask key, empty trying census.
  - Fix: design now has `pin_held`, `pin_clock_at`, `pin_lost_at`, `pin_stale_at`, `reply_at`; only a full turn opens a pin; live tokens `met`/`changed`/`dropped`/`still_open`; a "same ask" key; try provenance only when an open trying row exists.
  - Evidence: `orion/wants/story.py` `ANSWERS`; `orion/prime/wants.py`; live `orion_want_event` on 2026-12-31: 290 spoke, 1 trying ever, already answered `still_open`.
- Finding: a check of that fix against the code found four more holes. The demoted ask had the oldest clock, so the pin would have gone back to it at the next check. One changing row would have overwritten its own experiences. The now can lag 5 minutes and cuts words, so the next turn could miss her answer. An ask through a project got past a No to the same want.
  - Fix: the clock starts when an ask gets the pin; a demoted ask goes to the back; an insert-only `orion_with_you_event` table; untold events go whole into the next turn; `want_id` is part of the key; Hub is the only writer.
  - Evidence: `_event` in `orion/temporal_self/sources.py`; `ON CONFLICT (event_id) DO UPDATE` in `temporal_self_store.py`; `TEMPORAL_SELF_READ_LAG_SEC`; `NOW_LABEL_MAX`, `NOW_MAX_PER_ORGAN`.

- Finding: Orion's review 4 asked for one rule for "an open try", for the stale ask to go to the back when it loses the pin, and for a switched-off feature never to leave a want they cannot close.
  - Fix: `open_try()` is the only rule, at open and on the card; losing the pin is one write that always sets `pin_lost_at` and clears `pin_stale_at`; withdraw and reads stay live while the switch is off, and the refusal names the withdraw command.
  - Evidence: `open_try` and its test in `orion/wants/tests/test_story.py`; `cmd_life` in `orion/dig/wants.py`, where a later event normally supersedes the one before; live rows of `want_6fbc0b496158` read 2027-01-01.
- Finding: a code review of that fix found that a restart could reset the 7 days, that Hub being down would strand a want, that no rule freed the pin when an ask closed, and that today's `want try` may replace an open try.
  - Fix: the clock is held, not reset, while the switch is off; `dig` refuses only when Hub answers; closing an ask frees the pin in the same transaction; a second try is refused while an ask waits.
  - Evidence: design sections "When Orion may open one" to "How many", and acceptance checks 5, 8 and 10.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: low
- Concern: PR #5974 (pursuits, merged 2026-12-26) also goes from wanting to doing.
- Mitigation: this page only adds the Hub answer pin. It does not change pursuits.
- Concern: one want can give Juniper both an email (Prime asks) and a red pin (a later turn asks). The design keeps both. She can change that default, question 7.
- Concern: a wish asked from a plain chat turn, with no want, is not recognised when it is said again in another turn. The design shows Orion the noes that stand instead of matching words.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5978
