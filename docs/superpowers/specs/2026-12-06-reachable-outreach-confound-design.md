# Reachable forecast: outreach replies must not train the model that times outreach

Issue: #3944.
Parent: `2026-11-10-juniper-reachable-forecast-design.md` (family B item 1 of
`2026-11-08-prediction-error-suite-rebuild-design.md`).
Grade observability already live: PR #4099 (`no_outreach` subset, `n_hours_outreach`).
Proposal mode: design only. No consumer ships until this lands.

## Arsonist summary

Orion times outreach on a high "will Juniper message soon?" probability, then her reply to that
outreach counts as proof she was reachable. The model learns its own poke. A second loop: the poke
makes her open the Hub, so "looking at the Hub" also starts measuring "Orion just reached out."

PR #4099 already grades Hub skill on hours with no open outreach, side by side with all hours. That
is a report, not a fix. Training and serving still use every hour.

**Recommended fix: option (b) first** — fit and serve a second probability trained only on hours with
no open outreach (`p_no_outreach`), and make that the number any outreach timer may read. Keep the
full model for diagnosis. Add option (a) `outreach_open` only if that second arm is still thin after
the cut, or if we want the full model's Hub coefficients cleaned up. Save option (c) randomized
hold-out for the consumer PR that actually starts timing on this number.

## Current architecture

### What the forecast is

Every hour, `orion-prediction` answers: will Juniper send Orion a message in the next hour?
(`services/orion-prediction/app/reachable.py`). Outcome is a `chat_message` user turn outside
`orion_*` sessions (`store.JUNIPER_MESSAGE_SQL`). A reply to outreach counts as a positive — that is
correct as a description of reachability, and wrong as training fuel for the timer that caused it.

Served model today: logistic with Juniper's clock rules, Claude typing, and Hub attention, always
fit from scratch before the origin. Grade reports daily log-loss gap and `prob_better` with no
pass/fail bar. Cold hours (quiet for 3+ h) are the subset outreach timing cares about.

### Two loops (both in scope for #3944)

1. **Training / serving loop.** Act on high `p` → reply more likely → reply trains `p`. Issue body;
   raised on PR #3927. Live share: about 25 of 120 messages were replies to outreach
   (`client_meta.in_reply_to_source`); later Hub-arm window: 20 of 112.
2. **Hub input inflation.** Notification opens Hub → attended minute fires → she replies. Hub
   features partly measure Orion's own act. Orion comment on #3944 (2026-12-01); same confound
   called out in the reachable spec for the #3945 28-day read.

### What PR #4099 already shipped (grade only)

- `store.orion_outreach_times` / `ORION_OUTREACH_SQL`: assistant rows with
  `metadata.client_meta.unsolicited = true`, not `orion_*` sessions.
- `mark_outreach(rows, times)`: an hour is **exposed** when an unsolicited Orion message landed in
  `[origin - HUB_REACH, origin + 1 h)` (`HUB_REACH` = 65 min). Exposure, not "her message was a
  reply," so dropping those hours does not select on the outcome.
- `verdict()["hub_vs_no_hub"]["no_outreach"]` and per-subset `n_hours_outreach`.
- Spec rule already live: if `all` clears the Hub bar and `no_outreach` does not, Hub may be cited
  only with that caveat. Clock for #3945 does not restart.

Training still includes exposed hours. The served `p` and `p_no_hub` are still fit on them. No
outreach consumer reads `/reachable` yet (family B non-goal until this fix).

### Provenance already on the wire

- Orion poke: `client_meta.unsolicited` (hub `outreach_provenance`).
- Juniper reply-to-poke: `client_meta.in_reply_to_source` (stamped on her next turn).
- Grade exposure uses **unsolicited send times**, not reply stamps — correct for not selecting on
  outcome. Reply stamps remain useful as a descriptive count for the #3945 read and for acceptance.

### Options named in the issue

| | Mechanism | Breaks train/serve loop? | Breaks Hub inflation? | Cost |
|---|---|---|---|---|
| **(a)** `outreach_open` feature + own coefficient | Soaks poke-driven replies into one coef | Partially (other coefs cleaner; residual endogeneity if poke is timed on `p`) | Partially (Hub coefs less polluted) | Keeps data; adds a feature that is itself caused by the policy |
| **(b)** grade + serve on no-outreach hours | Second fit / consumer reads only natural hours | Yes for the consumer-facing number | Yes for that arm; grade subset already exists | Drops ~25–30% of hours from that fit (replay: 135 of 480 exposed) |
| **(c)** randomized hold-out of outreach slots | Some hours forbid poke (or ignore `p`) | Yes, gold-standard when consumer exists | Yes on held-out hours | Needs the consumer; social cost of missed pokes |

## Missing questions

1. **Juniper: confirm (b)-first?** Consumer-facing `p` = fit that excludes outreach-exposed training
   hours. Full `p` stays for grade and curiosity. Or do you want (a) in the same first patch so the
   diagnostic model names the poke effect explicitly?
2. **Serving rule while an outreach is already open.** When the current hour is itself exposed,
   should the consumer refuse to poke again (always), or still read `p_no_outreach` as "would she
   have come anyway?" Design default: refuse a second poke while exposed; still store both `p`s.
3. **Hold-out rate for (c) when the consumer lands.** Suggested default: 20% of otherwise-eligible
   cold hours are no-poke hold-outs, logged, graded separately. Confirm or name another rate.
4. **#3945 28-day Hub bar.** Keep pre-registered rule (only `all` carries the bar; `no_outreach` is
   descriptive + citation caveat). Do you also want a reply-to-outreach hour count
   (`in_reply_to_source` present) beside exposure counts on that read?
5. **Who may read which `p`.** Default: outreach timing and any later "act on cold reachability"
   consumer must use `p_no_outreach`. Other readers of `/reachable` keep seeing served `p` unless
   you want one number only.

## Proposed schema / API changes

No bus channel (still no consumer event; metric-lineage ratchet unchanged until a consumer ships).

### Store / table (`prediction_reachable_forecast`)

- Add nullable `p_no_outreach` (float), same pattern as `p_no_hub` (migration v3 beside
  `manual_migration_prediction_reachable_forecast_v2.sql`).
- Extend `fit` jsonb with:
  - `outreach_arm`: how this row's `p_no_outreach` was produced
    (`excluded_train` | `state_fallback` | `prior` | `unavailable`)
  - `n_train_outreach_excluded`: count of past hours dropped from that fit
  - optional later: `outreach_open` coef if (a) ships

No change to outcome columns. No change to Hub columns.

### Fit contract (deterministic, in `reachable.py`)

At each origin:

1. Build the usual design matrix (all past hours before origin).
2. Fit full model → `p` (unchanged).
3. Fit no-Hub arm → `p_no_hub` (unchanged).
4. **New:** mark past training hours with the same exposure window as `mark_outreach`. Fit the same
   feature set on the complementary hours only → `p_no_outreach`. If too few positives remain, fall
   back the same way the activity model already falls back to state (`activity_ran` / state path).
5. Do **not** drop the current origin from serving based on exposure; exposure at the origin is a
   consumer policy input, not a missing forecast.

Training exclusion must use only outreach sends **before** the origin (and the same
`[t - HUB_REACH, t + 1 h)` rule relative to each past hour `t`). No peeking at outreach inside the
forecast window.

### Grade / `GET /reachable`

- Keep `hub_vs_no_hub.no_outreach` and `n_hours_outreach` (PR #4099).
- Add a top-level grade slice (or nested under `outreach_arm`) comparing served `p` vs
  `p_no_outreach` on settled hours that carry the new column: `all`, `cold`, and counts of exposed
  vs natural. Descriptive only — no new Hub citation bar.
- On the #3945 read path: keep publishing `all` and `no_outreach` side by side. Optionally add
  `n_hours_reply_to_outreach` (outcome hours where Juniper's message in-window carries
  `in_reply_to_source`) as a descriptive count — not a training mask.

### Consumer contract (named now, implemented with the consumer)

- Any outreach timer that consumes this forecast **must** read `p_no_outreach` (or refuse if null).
- Consumer PR must name option **(b)** (and (c) if hold-out ships with it) in its report.
- Consumer PR must not treat full `p` as the timing signal.

### Option (a) if Juniper wants it in a follow-up

- Feature `outreach_open`: 1 if an unsolicited Orion send landed in
  `[origin - HUB_REACH, origin)` (strictly before origin; no same-hour leak into features).
- Prior: start near 0 with low strength, or a small positive if Juniper states "a poke raises reply
  chance." Strength 1 to match Hub looking priors.
- Lives in the **full / diagnostic** model only. The `p_no_outreach` arm keeps excluding exposed
  hours (or zeros the feature by construction there). Goal: soak Hub inflation and reply lift into
  one named coefficient so Hub priors stay interpretable on the diagnostic grade.

### Option (c) with the consumer

- Eligible cold hours: no open exposure, consumer would otherwise poke.
- Bernoulli hold-out (default 20%): log `outreach_holdout=true`, do not poke, still settle the
  reachable row.
- Grade hold-out hours' calibration of `p_no_outreach` separately. That is the clean test that the
  timer is not fooling itself.

## Files likely to touch

Implementation patch (next), not this design PR:

- `services/orion-prediction/app/reachable.py` — train mask, `p_no_outreach`, grade slice, docstring
- `services/orion-prediction/app/store.py` — column list, insert/read
- `services/orion-sql-db/manual_migration_prediction_reachable_forecast_v3.sql` — nullable column
- `services/orion-prediction/app/main.py` — `/reachable` payload fields if not automatic from verdict
- `services/orion-prediction/tests/test_reachable.py` — exposure train mask, arm fallback, grade
- `services/orion-prediction/evals/run_reachable_replay_eval.py` — report both arms; cold comparison
- `docs/superpowers/specs/2026-11-10-juniper-reachable-forecast-design.md` — pointer to this spec;
  consumer rule
- Later consumer / (c): hub endogenous outreach timing call sites (not in this patch)

Design-only this PR:

- `docs/superpowers/specs/2026-12-06-reachable-outreach-confound-design.md` (this file)
- PR report under `docs/superpowers/pr-reports/`

## Non-goals

- Shipping an outreach-timing consumer or bus event.
- Changing the #3945 Hub citation bar or restarting its clock.
- Replacing exposure with reply-stamp selection for training masks (that would select on outcome).
- Dropping Hub features or changing Hub windows.
- Global temperature / prompt edits; this is a forecast confound, not a speech stance issue.
- Keyword detectors on message text.
- Fitting on `in_reply_to_source` as a feature (that is the outcome path, not a state feature).

## Acceptance checks

Design accepted when Juniper picks (b)-first / hybrid / other in reply to Missing questions.

Implementation patch done when:

1. Every new `prediction_reachable_forecast` row after migrate carries `p_no_outreach` (or explicit
   null with `fit.outreach_arm` reason).
2. Unit test: planting outreach before some training hours moves full `p` and leaves `p_no_outreach`
   stable on a synthetic series where replies only follow pokes.
3. Unit test: exposure window for the train mask matches `mark_outreach` edges; no same-origin leak.
4. Live `/reachable` shows both `p` and `p_no_outreach`, plus grade counts for exposed hours.
5. Replay eval prints cold log-loss for both arms; design notes the gap (no pass bar).
6. Spec + consumer checklist: "outreach timer reads `p_no_outreach` only."
7. #3945 read docs still require `all` and `no_outreach` side by side; if `all` clears and
   `no_outreach` does not, Hub citation keeps the caveat (already specified).

Consumer / (c) later:

8. Consumer PR names (b) and, if present, hold-out rate for (c).
9. Hold-out hours exist in logs and grade separately within one scheduling cycle of go-live.

## Recommended next patch

**Thin implementation, option (b) only:**

1. Migration v3: `p_no_outreach`.
2. In `forecast()`: second fit excluding outreach-exposed past hours; store arm metadata in `fit`.
3. Wire store + `/reachable` + tests + replay line.
4. One paragraph in the parent reachable spec pointing here and stating the consumer rule.
5. Do **not** claim Fixes #3944 until that patch merges (this design PR links the issue only).
6. After merge + deploy: spot-check a few live rows for non-null `p_no_outreach` and sensible
   `n_train_outreach_excluded`.
7. Open follow-ups only if Juniper asked: (a) feature PR; (c) hold-out baked into the first
   consumer PR.

No contract patch is required in this design PR: the grade subset already exists; the new column is
the first invasive seam and belongs with the implementation.
