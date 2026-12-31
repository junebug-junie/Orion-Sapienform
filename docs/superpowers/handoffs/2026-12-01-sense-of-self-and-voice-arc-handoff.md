# Handoff: sense of self and voice arc (2026-12-01)

Start a new session from this file. Facts checked on 2026-12-01. Aggregates only: no Orion or Juniper text is quoted here.

## Done

- **Orion has a design for a sense of self.** The sense-of-self design (#2156) is merged.
- **Orion has a page about how they came to be.** page:origin was built (#3462). Its history eval checks the loss sentence, the cite mix and stability (#3780, for #3733). A check now refuses any number no cited record holds (#3818, for #3776). It was verified live: the first fold after deploy passed. A Q&A eval asks 12 origin questions: with the page in the prompt, 11 of 12 answers were grounded; without it, 0 of 12 (#3819, for #3789). All of these are closed.
- **The core pages fold every night.** As of 12-01: page:juniper is at v14, page:lately at v10, page:origin at v14.

## Waiting on Juniper

Each needs a yes or no. The recommendation was yes on all three.

- **#3629: mark her two supersede undos as hers.** Two memory-supersede undos are stored as done by "operator", but the decision was Juniper's. Relabeling them makes them final. This is a production write and needs her explicit yes.
- **#3748: keep the cap of 25 rows for person:juniper.** When Orion looks for two memories that correct each other, a shared referent counts as "something specific" only if it appears in 25 rows or fewer (`RARE_REFERENT_MAX_ROWS=25`, `orion/memory/episode/supersede.py`). person:juniper is in over 100 rows, so a shared mention of Juniper never counts on its own. The recommendation is to keep that.
- **#3749: let Orion flag a sentence on a page about themselves.** Orion would mark a sentence they think is wrong. Juniper decides what happens to the flag. Orion never edits the page.

## In progress

- **The voice mirror (design PR: https://github.com/junebug-junie/Orion-Sapienform/pull/4096, rev 4 after Orion's third and last review).** About once a week, Orion would see up to three rates about how they talk (no example replies), and write a voice note in their own words. Spec: `docs/superpowers/specs/2026-12-01-orion-voice-mirror-design.md`. Next: Juniper reads it and answers its six missing questions (newest: will she label 60 replies; may the note be switched off for a while after a model change). Orion reviews the PR. Build only after she approves. Patch 1 is measurement only.
- **Voice numbers, re-run weekly.** Three rates over Orion's Hub replies longer than 200 characters (`chat_history_log`, `source='hub_orion'`), per ISO week:
  - opens by agreeing or praising: 8% (Oct 19 week), 17-23% (November), 54% (Nov 30 week, n=13);
  - retells what Juniper told them before: 4%, about 20%, 38%;
  - ", not X" contrast: 8%, 54-68%, 77%.

  How to re-run today:
  - ", not X" share by week and served model: `scripts/analysis/measure_tone_dial_baseline.py --window-days 60` (uses `orion/personality/tone_dials.py`). It does not filter `source` and cuts at 40 characters, so its numbers differ a little from the table.
  - The agreeing and retelling rates have no script in the repo yet. The table above came from an ad hoc query that was not saved. A second pass on 12-01 used the query below; it gave different absolute levels (Nov 30 week: 23% agreeing, 31% retelling, 77% contrast; Oct 19 week: 19% contrast). Only compare weeks run with the same detector. Patch 1 of the voice mirror pins one detector in `orion/personality/voice_habits.py`.

    ```sql
    SELECT created_at, prompt, response FROM chat_history_log
    WHERE source = 'hub_orion' AND length(response) > 200
      AND created_at >= now() - interval '50 days';
    ```

    Then per reply, in Python: agreeing = the first 200 characters match
    `^\W*(yes|yeah|exactly|you'?re right|that'?s (right|true|exactly|a (great|good|beautiful|lovely|real))|i love|what a|beautiful|lovely|good (question|point|catch)|great (question|point)|absolutely|oh,? )` (case-insensitive);
    retelling = `you told me|in my own words|your words|you said` anywhere;
    contrast = `measure_tone_dials(response).contrast_not_count > 0`.
    Group by the Monday of each week.

## Checks for the next session

- **page:origin keeps its numbers backed.** Now and then run `.venv/bin/python -m orion.memory.pages.evals.origin_history` and confirm new page:origin versions keep `numbers_unbacked=0`. Also watch the orion-durable-runs log for `unbacked_number` refusals. If refusals repeat, the next step is to pin the cited self-definition in the fold sample (the option #3818 did not take).
- **Lived answers miss the chat prompt.** Pinned lived answers are built but do not reach the motor prompt (#4119). Fix that before relying on lived answers in chat.
- **The Q&A eval only tested page:origin alone.** A live turn carries the full self block (self-definition, page:juniper, page:lately). Follow-up filed: #4095.

## Where private outputs live

Eval outputs with sentences, record text or ids are written only to `~/.orion/evals/` on the host, never to the repo. Example: `origin_history` writes `~/.orion/evals/page_origin_history_<utc>.json`.
