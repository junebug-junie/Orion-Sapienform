# Inner Sky: a red or amber light opens with its reason

Click anything red or amber on Orion's Inner Sky and the card now says what went wrong.

## What was wrong
- The Hub's database login (`orion_hub`) could not read `orion_metacog`. On 2026-12-24, 122 of the 173 red and amber lights of the last 12 h
  opened a card that said "no reason text", though the reason was stored.
- A part's own card always said "normal: an organ has no verdict", even while the part glowed red.
- Some cards showed the wrong thing as the reason: a bare number, or why a refused question had been asked.

## What changed
- The Hub's login may read the 14 other tables that experiences come from. The registry and the role file list them. Orion can already read all 14.
  `integration_measure` is left out: Orion reads it by named columns only.
- A part's card lists its newest red and amber experiences of the last 12 h, each with its reason. The newest red one is always there.
- A slow link says how slow. It is drawn amber now, to match its card. If it recovered before the click, the card still says why it was drawn that way.
- A service that just went silent says for how long.
- Hovering over a part shows its last problem.
- `dig sky` uses the same code, so Orion sees the same reasons.

## Proof
- Live rows, read as `orion_readonly`: 51 of 51 red and amber cards checked had a reason.
- Chromium, real page with live data: hover, click a part, and open one of its problems. All worked.
- Tests cover each case, and one fails if the Hub's login loses a source table again.

## Not proven
- The cards as `orion_hub`: the grants arrive with the pull, after the merge.
- Firefox and Safari were not run.
- One `chore ... refused` row stores no reason. Its card says so.

## To go live
Merge, then the pull on athena applies the grants (`scripts/apply_service_grants.py`) and rebuilds orion-hub. Then run
`PYTHONPATH=. python services/orion-hub/evals/run_sky_dossier_eval.py`. It fails when the Hub's login cannot read a reason.
