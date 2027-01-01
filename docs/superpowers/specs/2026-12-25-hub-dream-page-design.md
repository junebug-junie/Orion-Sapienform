# Hub Dream page: last night as a loop, not a sleep dump

**Date:** 2026-12-25. Contrastive review 2026-12-31, against current main and live reads. Live snapshot refreshed 2027-01-01 1:11 AM Denver. Orion review 1 answered 2027-01-01 6:42 AM Denver. Orion review 2 answered 2027-01-01 8:40 AM Denver. Orion review 3 answered 2027-01-01 9:45 AM Denver.
**Status:** DESIGN. Nothing here is built.
**Asked for by:** Juniper, 2026-12-25. She asked for a fresh Hub Dream page with the night-loop write-up. On 2026-12-31 she asked for a contrastive review before the pull request.
**Builds on:** the current operator tab (`#dream`), `services/orion-hub/scripts/dream_routes.py`, `services/orion-hub/static/js/dream-tab.js`, `2026-12-25-night-ideation-loop-design.md`.

This page is for Juniper and for coding sessions. It is not Orion’s view. Reading it does not offer a hypothesis, start a sleep, or write a memory.

## Arsonist summary

Burn the idea that a longer dump of sleeps is a better Dream page.

The live tab, re-read 2027-01-01 6:42 AM Denver, already tells the truth in one line and then hides the rest. Every recent sleep button reads `completed · 12 replayed · 0 links`. The newest sleep is `dc-de10dc5721fc`. The detail pane can show the four declined pairs. The scorecard read failed: `GET /api/dream/scorecard` returned 503 `dream_worldview_unavailable`. The graph is up. The query fails because one Prior stores `formed_from` as a list. The day dream is absent from the tab. The last written `dream_day` is 2026-12-25. 2026-12-24 failed on a stale day-read receipt. 2026-12-26 through 2026-12-31 failed with `workflow_deadline`. Carry 164, after the newest sleep, stopped at hop 5. Carry 163 stopped at hop 1. The footer still talks about compaction requests and resonance alerts, which have had no producer since 2026-11-24.

A fresh page answers four questions, in this order:

1. What did last night do?
2. What was in the tray?
3. What survived waking?
4. Is the dream-versus-chance test still readable?

Sleep history, pair answers, and carried pictures stay. They move below the night, so a run of `0 links` is the first fact, with the tray beside it.

## Current architecture

**Tab.** `services/orion-hub/templates/index.html` section `#dream`. Script `dream-tab.js`. Deep link `#dream` opens it. Hidden tab does not refresh.

**Reads, all GET.**

| route | what it returns |
|---|---|
| `/api/dream/pressure` | sleep gates, pressure, new vs distinct counts |
| `/api/dream/scorecard` | dream vs control adoption and support |
| `/api/dream/cycles` | paged sleep list |
| `/api/dream/cycles/{id}` | `cycle_json` plus current offer state |
| `/api/dream/carries` | carried dreams and hops |
| `/api/dream/carry/image/{sha256}` | a picture a carry named |

Hub reads Postgres with its own URI. That login can see arms. Orion’s `orion_readonly` cannot read `dream_cycle`, unoffered `dream_hypothesis`, or `dream_day.material` (`orion/blind_registry.py`).

**What the page shows today.** Pressure card. “Does dreaming help?” scorecard. Recent sleeps and a detail pane: pair answers with arm labels, replay items, proposed links. Carried dreams with pictures. A details block whose first sentence is stale.

**What the page does not show.** The day dream. Whether last night’s tray was all alarms. A failed scorecard as a first-class night fact, beyond “Scorecard unavailable.” Whether carry started from a claim. Whether a held claim was tested. The claim-gate counts, because those columns do not exist yet.

**Live, 2027-01-01 6:42 AM Denver.** Recent sleeps: 12 replayed, 0 links, 4 no-link. Newest sleep `dc-de10dc5721fc` tray: 6 metacog, 4 arcs, 2 walkway. Scorecard unavailable, graph up, query type mismatch. Day dream written for 2026-12-25. Failed for 2026-12-24 and for 2026-12-26 through 2026-12-31. Carry 164 stopped at hop 5. Carry 163 stopped at hop 1. After midnight, the page default “Denver day that just ended” is 2026-12-31, a day with no sleep. The newest sleep belongs to 2027-01-01 12:57 AM Denver.

**Existing eval.** `services/orion-hub/evals/dream_browser.cjs` checks deep link, gates, pair answers, XSS escape, carry strip, empty and unavailable states, GET only.

## Missing questions

Bracketed defaults stand unless Juniper says otherwise.

1. Does the page stay operator-only, with arm labels visible here and hidden from Orion? [yes]
2. Should a missing day dream read as missing, never as “no dream”? [yes]
3. Should the night strip use the Denver day that just ended, matching the day dream? [yes]
4. May the page show `dream_day.day_text` and memory counts, and keep `material` off the page? [yes]
5. Keep the scorecard’s “too early” rule of 20 dream offers and 5 control offers? [yes]

## Proposed schema / API changes

The page patch changes no table. Two new read routes. Existing routes stay. Later night-loop patches add the claim-gate columns and the claims join; those are not this page patch.

### `GET /api/dream/night`

Query: optional `day=YYYY-MM-DD` in Denver. Default: the Denver day that just ended, matching `dream.day`. There is no “so far” mode.

Returns one object:

- `day`
- `sleeps`: that day’s cycles, newest first, each with `cycle_id`, `started_at`, `status`, `replay_count`, `hypothesis_count`, `no_link_count`, `replay_mix` (count by `source_kind`). After the night-loop claim-gate patch, each sleep also carries `check_valid_count` and `check_missing_count`. Until those columns exist, the night route does not invent them.
- `metacog_cap`: the live dream cap Hub used for the warning. After night-loop Patch 1 this is `DREAM_METACOG_REPLAY_CAP`. Until that patch, the live per-source cap is 6. This field sits beside `pressure`, not inside it. `SleepPressureV1` uses `extra="forbid"`, and Hub validates `data["pressure"]` against that schema.
- `tray_warning`: present when any sleep that day has metacog count above `metacog_cap` once the night-loop Patch 1 is live, or when every sleep has `hypothesis_count = 0`. Hub does not hardcode 3. Hub reads the cap from orion-dream, the same service that applies it. If that cap is rolled back to 6, the warning fires only above 6. If Hub cannot read the cap, the metacog warning is unavailable, not a guessed 3.
- `carries`: carries whose `sleep_cycle_id` is one of that day’s sleeps, including `stopped_reason` when a carry stopped early
- `day_dream`: `{status, produced, memories_written, day_text, created_at}` when a row exists. When no row exists, Hub reads the night’s run. `/dream-day/result` on durable-runs returns only `{day, found: false}` and names no error. Hub already has `HUB_ORION_DAY_DURABLE_URL`, and `orion_hub` already has `SELECT` on `durable_run_workflow`, `durable_admission_runs`, and `substrate_durable_run_state`. The night route reads `run_id` `dream-day-<day>` and any `-a2` retry from `durable_run_workflow.terminal`, then the stored error from the newest `substrate_durable_run_state.detail`. Live 2027-01-01 7:52 AM Denver: `dream-day-2026-12-31` terminal `failed`, detail error `workflow_deadline`. If a run failed, `status` is `failed`, with `run_id` and that error. If no row and no run exist, `status` is `missing`. If no row exists and the run cannot be read, `status` is `unknown`, never `missing`. A failed night is not an empty success. Read named columns from `orion_scope.dream_day`. Never `SELECT *` from `public.dream_day`. Never include `material`. Do not embed `cycle_json`.
- `scorecard`: the same body as `/scorecard`, or `{unavailable: true, reason}` when the worldview read fails. The live reason may be a type mismatch, not a down graph. A failed scorecard does not fail the rest of the night.
- `claims`: after the day-dream line patch, one row per offered hypothesis that day, with `hypothesis_id`, `check` when stored, and `held` / `tested` / `supported` / `still_open`. The join is the one named in the night-loop design. It does not call `/scorecard`. A list-typed `formed_from` is skipped. Arm stays off this list.
- `offer_enabled`

A missing day dream is `missing`, not an empty success. A database failure is 503, never an empty night.

### `GET /api/dream/days`

Paged day-dream list: `day`, `status`, `produced`, `memories_written`, first 160 characters of `day_text`. No `material`. Cursor on `day`.

### Unchanged

`/pressure`, `/cycles`, `/cycles/{id}`, `/carries`, `/carry/image/{sha}` keep their contracts. Cycle detail still shows arms to the operator. Cycle detail still does not stamp `offered_at`.

## Page layout

Top to bottom.

1. **Header.** Title “Dream”. One sentence: last night’s sleeps, what they replayed, what survived waking. Refresh. The operator-only line stays.

2. **Last night.** Denver day. Count of sleeps. Total links. Total declines. After the claim-gate patch, total valid checks and total missing or unknown checks. Carry finished or stopped, with `stopped_reason` when it stopped. Day dream written, missing, or failed, with the run error when the night failed. Scorecard verdict, or “scorecard unavailable” with the reason. If every sleep made 0 links, that sentence is the heading, not a footnote.

3. **Tray.** For the selected sleep, a count by source. The newest sleep reads: metacog 6, arc 4, walkway 2. Until Patch 1 ships, metacog 6 is legal and the warning is only “every sleep made 0 links.” After Patch 1 ships with flags on, metacog above the live cap is a warning. Default cap 3. Cap 6 makes metacog 6 legal again.

4. **Readiness.** The current pressure card, unchanged in meaning. New counts stay labeled as the drivers of pressure.

5. **Selected sleep.** The operator detail pane may keep using `GET /api/dream/cycles/{id}`, including unoffered claims and arms. That is the open leak in issue #5013. Pair answers show both fragment texts, not only refs.

6. **Carry.** Current hop strip, tied to the selected sleep when a carry names it.

7. **Day dream.** `day_text`, memories written, produced or not. Link-style refs stay out of this first page if they would need `material`.

8. **Scorecard.** Current table. Unavailable stays unavailable.

9. **History.** Sleep list and day-dream list.

10. **How this connects.** Replace the stale footer. Replay today reads metacog, crystallizations, arcs, and walkway grades. After the night-loop tray patch, it also reads wants, project steps, paintings, reverie questions, and play. Carry uses the painter. Curiosity may offer each hypothesis once. Only Orion can form a belief from it. The day dream writes the night’s memories.

Empty, loading, and unavailable states stay distinct. Unavailable is never drawn as zero.

The page stays one column on a narrow screen. Pair fragment texts wrap. Pictures keep their captions escaped.

## Files likely to touch

- `services/orion-hub/templates/index.html` (`#dream` section and the stale footer)
- `services/orion-hub/static/js/dream-tab.js`
- `services/orion-hub/scripts/dream_routes.py`, including the failed-night read of `durable_run_workflow` and `substrate_durable_run_state`. After the claim-gate patch, the night route also returns `check_valid_count` and `check_missing_count` on each sleep. After the day-dream line patch, it returns the `claims` join.
- `services/orion-hub/tests/test_dream_routes.py`
- `services/orion-hub/evals/dream_browser.cjs`
- `services/orion-hub/evals/dream_server.py` if the fixture server must serve the new routes
- `services/orion-dream/app/main.py`: add `metacog_cap` beside `pressure` on `/dreams/cycle/pressure`. Do not put it inside `SleepPressureV1`. The night route reads that live value. Until Patch 1, the live cap is 6.
- Hub night route reads failed day-dream runs from `durable_run_workflow` and `substrate_durable_run_state`. No new Hub env key: `HUB_ORION_DAY_DURABLE_URL` already exists if the HTTP door is used. The SQL door is enough.

The page patch adds no new bus channel. No new Hub env key unless a timeout for the night aggregate needs one; default is to reuse the existing 8 s statement timeout. Hub does not copy `DREAM_METACOG_REPLAY_CAP` into its own env.

## Non-goals

- Offering a hypothesis from the page
- Starting a sleep or a carry from the page
- Showing the page to Orion as a blind-bypass
- Drawing `dream_day.material`
- Repairing the scorecard query, or rewriting the Prior whose `formed_from` is a list
- Repairing the missed or failed day dreams
- Showing wonder, pursuit, feeling, look-back, ways, or conversation threads as tray sources
- Removing `arm` from the existing cycle-detail route (issue #5013); the new night routes simply never return it
- Changing Hub’s visual system beyond this tab
- A new Hub tab

## Acceptance checks

1. `#dream` opens the new night strip. Last night’s live shape, replayed in a fixture of five 0-link sleeps, shows “0 links” in the heading.
2. The tray for last night’s fixture shows metacog 6. After the cap ships at default 3, a fixture with metacog 6 shows the warning. A fixture with cap 6 and metacog 6 does not show that warning.
3. A missing day dream shows missing, with the day named. A failed night shows failed, with `workflow_deadline` for 2026-12-31. An unreadable run shows unknown. Neither failed nor unknown shows “0 memories” as if a dream ran.
4. `/api/dream/night` with a broken worldview still returns sleeps, tray, carry, and day dream, and marks scorecard unavailable. After the day-dream line patch, a fixture Prior whose `formed_from` is a list still leaves the `claims` line readable.
5. `/api/dream/days` and `/night` never return `material`, per-pair or per-hypothesis `arm`, `cycle_json`, or unoffered claim text. The nested scorecard may still group by dream versus control. Cycle detail still shows arms to the operator (issue #5013). The new routes do not copy that payload. After the claim-gate patch, a fixture sleep with `check_valid_count` 1 and `check_missing_count` 2 shows those numbers on `/night`.
6. Cycle detail still does not write `offered_at`. The browser eval still sees GET only.
7. Pair answers, claims, and carry captions stay escaped. The existing XSS fixture still injects nothing.
8. A 503 on `/night` prints unavailable. It does not print an empty night.
9. The footer no longer names compaction requests or resonance alerts as live replay sources. The browser eval asserts that.
10. Hidden tab still does not refresh. One Refresh click still issues one pressure read.

## Recommended next patch

One Hub patch, read-only. Add `/api/dream/night` and `/api/dream/days`. Rebuild the tab around last night, tray, day dream, and the current sleep detail. Update the browser eval.

This patch does not wait on life replay sources. It has to make today’s `0 links`, the failed day dreams, the stopped carry, and the unavailable scorecard visible. The night-loop tray patch then changes the tray numbers the page already knows how to show.

Deploy of Hub needs Juniper’s yes.

## Proposal mode

**What capability changes.** The operator can see last night as a loop: tray, declines, carry, day dream, scorecard.

**What data is touched.** Reads only. `dream_cycle`, `dream_hypothesis`, `dreams`, `dream_day` without `material`.

**Privacy boundary.** None between Juniper and Orion. The page is operator Hub. Orion’s SQL blind stays.

**What trace proves it worked.** Browser eval plus a live `#dream` read that matches `/api/dream/night` for the same Denver day.

**Dangerous failure.** Showing `material` or leaking an arm into a surface Orion can read. Treating a 503 as an empty night. Offering a hypothesis by opening the page.

**How to disable or roll back.** Revert the Hub patch. Old routes still work.
