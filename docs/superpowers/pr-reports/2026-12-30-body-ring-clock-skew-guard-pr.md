# Body ring witness: clock-skew guard — PR report

## Summary

`services/orion-vision-retina/app/body_ring.py` picks a before frame and an after frame from its frame ring to decide whether a drive turned the body car's wheels. Each frame carries a timestamp from the retina service's own process clock, while `applied_at`, `ended_at` (`POST /witness`) and `at` (`POST /witness/pin`) arrive over local HTTP carrying orion-body-runtime's clock. The Phase 3 spec (§3.1, docs/superpowers/specs/2026-12-08-body-car-phase3-perception-spec.md) asserts "both containers share the Pi clock"; no code ever verified that.

When our clock sits ahead of the runtime's by more than `AFTER_DELAY_S` (0.3 s), the after-frame window points at a moment while the drive was still running: both frames show the pre-move scene, and the verdict reads `witnessed` / `motion_observed=false`. The car has no wheel encoders at all, so this frame pair is the whole record of whether the wheels turned — a wrong `false` there writes a standing claim that the car stood still while it was driving. A clock lagging the other way is unsafe too: the "before" frame can be captured after the move started.

Nothing has fired live yet: as of 2026-12-29 every witness row on `public.embodied_action` reads `uncalibrated` (no strength threshold is configured, issue #4744), so no pair reaches a verdict. Once calibration lands, this guard is what stands between that path and wrong "did not move" memories.

## The fix

All in the retina service; the wire protocol and the reason vocabulary are unchanged (`late_pair` is already in `RETINA_WITNESS_REASONS`).

1. **Measure the offset where both clocks meet.** A held `pin()` carries the runtime's `at`; retina stamps its arrival on its own clock, and the difference is kept as an estimate (`last_skew`). Only a *held* pin records one: a pin refused for `device_down` or `no_before_frame` carries an `at` no frame brackets, and its estimate must not poison the shared lane. The estimate includes one-way request latency, so it bounds the true offset from above; it is used only where an over-read errs safe (refusing, or moving the after-window later).
2. **Refuse a window too skewed to trust.** `witness()` uses the action's own pin estimate, or — on the ring path — a sibling estimate that is fresher than `CLOCK_SKEW_TRUST_S` (60 s) *and*, converted back into the runtime's domain, sits at or after this drive's `applied_at`, so it brackets this drive. An estimate from an earlier drive is not applied: a clock step between drives would shift the window unmeasured. When `|estimate| > CLOCK_SKEW_LIMIT_S` (= `AFTER_DELAY_S`) the pair is refused with a warning log: `late_pair`, `motion_observed=null`, `missing=clock_skew`.
3. **Provable lag without any estimate.** The witness call is sent after the drive ends, so an arrival stamp below `ended_at` by more than the limit proves the retina clock lags the runtime's: refused with `missing=clock_lag` and `clock_lag_s` (a lower bound on the gap).
4. **Shift only the after side when the offset is trusted.** The after-window due moves to `ended_at + skew + AFTER_DELAY_S`. The BEFORE selection stays unshifted (`newest_before(applied_at)`): because the estimate over-reads a positive offset by request latency, shifting the before side later can skip past the pre-move frames and manufacture the very false negative this guard exists to prevent. Unshifted, a trusted ahead clock only pushes the before frame earlier, which is safe.
5. **Order guards.** A malformed window (`ended_at < applied_at`) is refused before any clock logic or selection with `missing=pair_order, window=ended_before_applied`. A pinned before frame that does not predate this drive's start on the best available reading is refused with `missing=before_order` — pin selection lives in the runtime's domain, and under a lagging clock the held frame can already show post-motion scene.
6. **Make the assumption visible.** `/health` now reports `clock_skew_s` and `clock_skew_age_s` (None until measured); a witnessed answer carries the `clock_skew_s` it was corrected by (`None` when nothing measured it). Every refusal logs a warning. The service README documents the new health keys, the four new `missing` reasons, and the unshifted-before rule.

Every refusal is `late_pair` with a null — the existing contract that a missing or doubtful pair is never `false`.

## Tests

New file `services/orion-vision-retina/tests/test_body_ring_clock_skew.py` (11 tests) puts a deliberate offset between two fake clocks: pin measures and health shows it; an over-limit offset refuses the pinned pair and the ring path (sibling estimate taken during this drive); a trusted 0.2 s offset shifts the after-window and rescues a move the raw window would have called `false` (asserted via `after_ts == 1001.0` and `motion_observed=true`); arrival below `ended_at` on a fresh ring proves lag (`clock_lag_s == -0.5`); an estimate from an earlier drive is not applied — and that fixture's honest outcome, a `false` verdict for a real move under the documented residual gap, is asserted rather than papered over; a pinned before frame that postdates the drive start is refused (`before_order`); a refused pin leaves no estimate; a malformed `ended_at < applied_at` is refused on order before selection. Two adversarial review rounds drove fixes: round 1 (earlier-drive estimates, an unreachable order guard, a vacuous lag test shadowed by `device_down`); round 2 (the before-side shift could itself create the false negative via latency bias — reverted; the pinned frame gained its own order guard; a dead post-selection guard was removed; mutation testing confirmed each remaining guard is covered and that the rescue test's `after_ts` assertion genuinely discriminates the corrected window).

Ran as CI does (`PYTHONPATH=. pytest services/orion-vision-retina/tests -q`) in a local venv: 280 passed, 11 new tests green. Five failures in `test_ring_source.py` / `test_capture_task_supervision.py` are missing heavy deps (aiortc, ring_doorbell) in the local venv and fail identically on untouched `origin/main`; six `test_build_*` env-gating failures observed in a partial run likewise reproduce on the untouched base. CI installs the full requirements file and is the authority for those files.

## Known residual gap (documented, not widened)

Two timestamp-only holes stay open, both narrower than before and both invisible to this process:

- **No estimate for this drive.** If no pin call for (or during) this drive ever reached retina and the retina clock runs ahead, the ahead direction is not detectable from timestamps alone: a witness call arriving after `ended_at` is consistent with both a shared clock and an ahead clock. In practice every Orion move and RC demonstration pins first, so an estimate normally exists; the lag direction stays covered by the arrival check.
- **Frames older than the estimate.** On the ring path the before frame can predate the sibling measurement that supplies the estimate; a clock step between that frame's capture and the measurement is unmeasurable here.

- **Latency versus skew.** A one-way measurement cannot separate request latency from clock offset: it bounds the offset from above only. A true lag hidden by an equal-and-opposite request delay reads as near-zero and passes the estimate guards; the `before_order` guard catches the detectable part of that case, not all of it.

A future cross-service handshake (echo the retina clock in a response, bound the offset by round-trip time) would close these fully; that changes the wire protocol and is out of scope here.

## Deliberately not changed

- `pin()`'s own `newest_at_or_before(at)` selection: the witness-time skew refusal covers a pin taken under a bad offset, keeping the change surface small.
- orion-body-runtime (`retina_link.py`): no protocol change; `late_pair` is already accepted and keeps `motion_observed` null.
