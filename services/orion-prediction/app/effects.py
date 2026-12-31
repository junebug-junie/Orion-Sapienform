"""Causal endpoints' orchestration: data loading + storage around app/causal.py.

``best_effect(action)`` is the Orion-facing answer to "if X happens, how much does the target
move?": the newest experimental estimate if one exists, else the pooled observational estimates,
else nothing plus the advice to run a switchback experiment. ``claim_kind`` always says which.
An experimental answer on a heat-balance target also cites, beside it, what the newest stored
heat-per-watt fit predicts from the watts that experiment actually moved (app/heat_balance.py).
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from app.causal import (
    CausalError,
    analyze_switchback,
    design_switchback,
    intervention_effect,
    scenario,
    time_of_day_profile,
)
from app.engine import Engine, InputStale
from app.event_pair import EventPairRefused, event_pair_effect, visits
from app.events import breaks_between
from app.frame import covariate_series, mask_windows, to_grain, training_slice
from app.heat_balance import HEAT_BALANCE, HeatBalanceRefused, fit_heat_per_watt, predict_heat, store_fit
from app.models import build_models, split_seasonalities
from app.run_cap import LEDGER_SETTLE, hold_failed, pooled, result_details, start_check, subject_of, usable
from app.series import SeriesSpec

ITS_MODEL = "mstl_ets"
PROFILE_DAYS = 14
EVENT_PAIR_MAX_EVENTS = 200_000   # per selector; above this the read is refused, never truncated


def selector_key(sel: dict) -> str:
    """Stable label for one event selector, e.g. ``vision_events:person_presence@walkway``."""
    key = f"{sel['source']}:{sel['event_type']}" + (f"@{sel['stream_id']}" if sel.get("stream_id") else "")
    return key + (f"~visit{int(sel['visit_gap_sec'])}s" if sel.get("visit_gap_sec") else "")


def _guard_slowest(row: dict) -> float | None:
    """The runner's guard timing from one logged block. Blocks logged by hand carry free text or nothing."""
    try:
        return json.loads(row.get("notes") or "{}").get("guard_slowest_sec")
    except (ValueError, TypeError, AttributeError):
        return None


class Effects:
    def __init__(self, engine: Engine):
        self.engine = engine
        self.store = engine.store
        self._manip_watts: dict[str, dict] = {}   # experiment_id -> measured watts (blocks never change)

    def _spec(self, series_id: str, role: str | None = None) -> SeriesSpec:
        spec = self.engine.registry.get(series_id)
        if spec is None or (role and spec.role != role):
            raise CausalError(f"unknown {role or ''} series {series_id}".replace("  ", " "))
        return spec

    def outcome_spec(self, series_id: str) -> SeriesSpec:
        """A series an experiment may measure: a forecast target, or one declared for ``causal-effects``."""
        spec = self._spec(series_id)
        if spec.role != "target" and "causal-effects" not in spec.consumers:
            raise CausalError(f"{series_id} is not an experiment outcome (not a target, no causal-effects consumer)")
        return spec

    def _series(self, spec: SeriesSpec, start: datetime, end: datetime) -> pd.Series:
        """Regular view with the spec's exclusions (registry + change events) masked out."""
        return mask_windows(to_grain(self.store.points(spec, start, end), spec.grain_min, spec.agg,
                                     spec.max_fill_min, start=start, end=end), spec.exclude)

    # --- level 1 --------------------------------------------------------------------------
    def scenario(self, series_id: str, covariate_id: str, path: list[float], days: float = 7.0) -> dict:
        spec = self.engine.effective(self._spec(series_id, "target"), self.engine.clock())
        if covariate_id not in spec.covariates:
            raise CausalError(f"{covariate_id} is not a declared covariate of {series_id}")
        cov = self._spec(covariate_id)
        now = self.engine.clock()
        end = self.engine.latest_complete_bucket(spec, now) + pd.Timedelta(minutes=spec.grain_min)
        start = end.to_pydatetime() - timedelta(days=days)
        if spec.train_from and start < spec.train_from:
            start = spec.train_from
        y = training_slice(self._series(spec, start, end.to_pydatetime()), spec)
        # The same covariate view training uses (real buckets, derived rules, exclusions); scenario's own
        # gap checks then refuse a covariate that is mostly missing instead of interpolating it.
        x = mask_windows(covariate_series(self.store, cov, start, end.to_pydatetime(), y.index), spec.exclude)
        res = scenario(y, x, covariate_id, path, spec.grain_min)
        return {**res.__dict__, "series_id": series_id, "unit": spec.unit, "covariate_unit": cov.unit}

    # --- level 2 --------------------------------------------------------------------------
    def log_intervention(self, action: str, started_at: datetime, ended_at: datetime, source: str,
                         notes: str = "", arm: str | None = None, experiment_id: str | None = None) -> dict:
        if ended_at <= started_at:
            raise CausalError("ended_at must be after started_at")
        return self.store.insert_intervention({"action": action, "started_at": started_at, "ended_at": ended_at,
                                               "source": source, "notes": notes, "arm": arm,
                                               "experiment_id": experiment_id})

    def estimate_intervention(self, intervention_id: str, series_id: str, pre_days: float = 3.0,
                              lag_min: int = 30) -> dict:
        spec = self._spec(series_id, "target")
        iv = self.store.intervention(intervention_id)
        if iv is None:
            raise CausalError("unknown intervention")
        if iv.get("experiment_id"):
            raise CausalError("this intervention is an experiment block; analyze the experiment instead")
        start, end = iv["started_at"], iv["ended_at"]
        now = self.engine.clock()
        if end + timedelta(minutes=lag_min) > now:
            raise CausalError("the intervention window (plus lag) has not finished yet")
        span_start = start - timedelta(days=pre_days * 4)
        stop = end + timedelta(minutes=lag_min + spec.grain_min)
        crossed = breaks_between(self.engine.change_events(), series_id, span_start, stop)
        if crossed:
            raise CausalError(f"a change-event break at {crossed[-1].isoformat()} falls inside the "
                              "intervention's history window; its counterfactual would straddle two regimes")
        spec = self.engine.effective(spec, now)
        series = self._series(spec, span_start, stop)
        usable, _ = split_seasonalities(spec, int(pre_days * 1440 // spec.grain_min))
        model = build_models(spec, usable)[ITS_MODEL]
        busy = [(r["started_at"], r["ended_at"] + timedelta(minutes=lag_min)) for r in self.store.interventions(limit=500)
                if str(r["intervention_id"]) != str(intervention_id)]
        est = intervention_effect(series, model, start, end, spec.grain_min, pre_days=pre_days, lag_min=lag_min,
                                  busy=busy)
        return self.store.insert_effect({"action": iv["action"], "series_id": series_id, "claim_kind": est.claim_kind,
                                         "intervention_id": str(intervention_id), "effect": est.effect,
                                         "ci_lo": est.ci_lo, "ci_hi": est.ci_hi, "p_value": est.p_value,
                                         "n": est.n, "details": est.details})

    # --- level 2b: event -> event ---------------------------------------------------------------
    def _event_seconds(self, sel: dict, start: datetime, end: datetime) -> np.ndarray:
        rows = self.store.event_times(sel["source"], sel["event_type"], sel.get("stream_id"), start, end,
                                      EVENT_PAIR_MAX_EVENTS)
        if len(rows) > EVENT_PAIR_MAX_EVENTS:
            raise EventPairRefused(f"{selector_key(sel)} has more than {EVENT_PAIR_MAX_EVENTS} events in range; "
                                   "narrow the time range")
        return visits(np.array([(t - start).total_seconds() for t in rows], dtype=float),
                      float(sel.get("visit_gap_sec") or 0.0))

    def event_pair(self, a: dict, b: dict, start: datetime, end: datetime, lag_min_sec: float, lag_max_sec: float,
                   n_placebo: int = 999, seed: int = 0, placebo: str = "same_time_of_day") -> dict:
        """Does A raise B's rate within [lag_min, lag_max] after it? Stored as an observational estimate.
        Raises ``EventPairRefused`` (with counts) when there is too little data to answer."""
        if end <= start:
            raise EventPairRefused("end must be after start")
        if end > self.engine.clock():
            raise EventPairRefused("end is in the future; events there have not happened yet")
        same_rows = (a["source"] == b["source"] and a["event_type"] == b["event_type"]
                     and (a.get("stream_id") is None or b.get("stream_id") is None
                          or a.get("stream_id") == b.get("stream_id")))
        if same_rows and lag_min_sec <= 0:
            raise EventPairRefused("A and B can be the same rows: lag_min must be > 0 or each A counts itself")
        res = event_pair_effect(self._event_seconds(a, start, end), self._event_seconds(b, start, end),
                                (end - start).total_seconds(), lag_min_sec, lag_max_sec, n_placebo, seed,
                                placebo=placebo)
        details = {"estimator": "event_pair", "a": a, "b": b, "start": start.isoformat(), "end": end.isoformat(),
                   **{k: v for k, v in res.__dict__.items() if k != "claim_kind"}}
        row = self.store.insert_effect({"action": f"event_pair:{selector_key(a)}",
                                        "series_id": selector_key(b), "claim_kind": res.claim_kind,
                                        "effect": res.rate_ratio, "ci_lo": None, "ci_hi": None,
                                        "p_value": res.p_value, "n": res.n_a, "details": details})
        return {**row, "summary": (f"{selector_key(b)} was {res.rate_ratio:.2f}x its baseline rate within "
                                   f"[{lag_min_sec:g}s, {lag_max_sec:g}s] after {selector_key(a)} "
                                   f"({res.observed_b_in_windows} seen vs {res.expected_b_in_windows:.1f} expected; "
                                   f"{res.placebo} placebo p={res.p_value:.3f}). Observational: a common cause would look the same.")}

    # --- level 3 --------------------------------------------------------------------------
    def guard(self, spec: SeriesSpec) -> dict:
        t = spec.threshold("experiment_guard")
        if t is None:
            return {"safe": False, "reason": f"{spec.series_id} declares no experiment_guard threshold"}
        st = self.engine.state.get(spec.series_id)
        if st is None or st.served is None:
            return {"safe": False, "reason": "no current selection"}
        now = self.engine.clock()
        spec = self.engine.effective(spec, now)
        series = self.engine.load_series(spec, now, timedelta(minutes=spec.train_window_min + spec.grain_min))
        origin = self.engine.latest_complete_bucket(spec, now)
        try:
            built = self.engine.build_forecast(spec, series, origin, now, adapt=False)   # reads exceedance only
        except InputStale as exc:
            return {"safe": False, "reason": f"input stale ({exc})", "checked_at": now.isoformat()}
        except Exception as exc:  # noqa: BLE001 -- no forecast means no permission
            return {"safe": False, "reason": f"no forecast: {type(exc).__name__}: {exc}"[:300],
                    "checked_at": now.isoformat()}
        ex = next((e for e in built["payload"].exceedance if e.name == "experiment_guard"), None)
        p = ex.probability if ex else None
        safe = p is not None and p < (t.max_probability if t.max_probability is not None else 0.0)
        return {"safe": safe, "probability": p, "threshold": t.value, "window_min": t.window_min,
                "max_probability": t.max_probability, "checked_at": now.isoformat(),
                "reason": "ok" if safe else ("probability unknown" if p is None else "too likely to overheat")}

    def design_experiment(self, action: str, series_id: str, start_at: datetime, block_min: int, n_blocks: int,
                          burn_in_min: int, seed: int | None = None, guard_series_id: str | None = None,
                          max_off_run: int | None = None) -> dict:
        """``guard_series_id``: the series whose heat guard is recorded, when it is not the outcome."""
        spec = self.outcome_spec(series_id)
        if burn_in_min >= block_min:
            raise CausalError("burn_in_min must be shorter than block_min")
        guard = self.guard(self._spec(guard_series_id, "target") if guard_series_id else spec)
        design = design_switchback(start_at, block_min, n_blocks, seed, max_off_run)
        row = {"experiment_id": str(uuid.uuid4()), "action": action, "series_id": series_id,
               "created_at": self.engine.clock(), "burn_in_min": burn_in_min, "design": design, "guard": guard}
        self.store.insert_experiment(row)
        return {**row, "status": "designed",
                "note": ("No dispatcher runs this design. Whoever performs the action logs each block via "
                         "POST /interventions with experiment_id and arm, then calls /experiments/{id}/analyze. "
                         "Re-check GET /experiments/guard before every ON block.")}

    def analyze_experiment(self, experiment_id: str) -> dict:
        exp = self.store.experiment(experiment_id)
        if exp is None:
            raise CausalError("unknown experiment")
        # The result lists every block with its arm (details.blocks[].arm), and Orion's read role can read it. Written
        # mid-run, past arms would tell the rest of a balanced design, so nothing is analyzed until every DESIGN block
        # has ended, logged or not (PR #4238 review).
        planned = [pd.Timestamp(b["end"]) for b in (exp.get("design") or {}).get("blocks") or []]
        if planned and max(planned).to_pydatetime() > self.engine.clock():
            raise CausalError("the experiment's design has blocks that have not finished")
        subject = subject_of(exp["action"])
        if subject is not None:
            # One result per experiment, ever: each stored row becomes one experience for Orion.
            for r in self.store.effects(exp["action"], exp["series_id"]):
                if str(r.get("experiment_id")) == str(experiment_id) and r["effect"] is not None:
                    if exp["status"] == "designed":   # stored, but the status write after it failed
                        self.store.set_experiment_status(experiment_id, "analyzed")
                    return {**r, "already_stored": True}
            if planned and max(planned).to_pydatetime() + LEDGER_SETTLE > self.engine.clock():
                raise CausalError(f"act starts reach the ledger late; analyze {LEDGER_SETTLE} after the last block")
        spec = self.outcome_spec(exp["series_id"])
        logged = [r for r in self.store.interventions(experiment_id=experiment_id, limit=1000) if r["arm"]]
        if not logged:
            raise CausalError("no logged blocks for this experiment")
        blocks = self._match_design(exp, logged)
        first = min(pd.Timestamp(b["start"]) for b in blocks).to_pydatetime()
        last = max(pd.Timestamp(b["end"]) for b in blocks).to_pydatetime()
        if last > self.engine.clock():
            raise CausalError("the experiment has blocks that have not finished")
        spec = self.engine.effective(spec, self.engine.clock())
        hist_start = first - timedelta(days=PROFILE_DAYS)
        before = breaks_between(self.engine.change_events(), spec.series_id, hist_start, first)
        if before:   # the time-of-day profile must come from the regime the experiment ran in
            hist_start = before[-1]
        history = self._series(spec, hist_start, first)
        profile = time_of_day_profile(history.dropna(), spec.grain_min) if history.notna().any() else None
        series = self._series(spec, first, last)
        est = analyze_switchback(series, blocks, exp["burn_in_min"], spec.grain_min, profile, design=exp["design"])
        if est.effect is not None:
            if subject is not None:
                est.details.update(result_details(exp, subject, spec.unit, est,
                                                  start_check(self.store, subject, blocks)))
            # How long the heat guard took, block by block (null: none answered). Orion's read role can read this row, not the block notes.
            took = [_guard_slowest(r) for r in sorted(logged, key=lambda r: pd.Timestamp(r["started_at"]))]
            if any(v is not None for v in took):
                est.details["guard_slowest_sec"] = took
        row = self.store.insert_effect({"action": exp["action"], "series_id": spec.series_id,
                                        "claim_kind": est.claim_kind, "experiment_id": experiment_id,
                                        "effect": est.effect, "ci_lo": est.ci_lo, "ci_hi": est.ci_hi,
                                        "p_value": est.p_value, "n": est.n, "details": est.details})
        if est.effect is not None:   # last: "analyzed" without a stored result would never be looked at again
            self.store.set_experiment_status(experiment_id, "analyzed")
        return row

    @staticmethod
    def _match_design(exp: dict, logged: list[dict], tolerance_min: float = 2.0) -> list[dict]:
        """Only blocks run as randomised count as an experiment: each logged block must be a design
        block (start and end within tolerance, same arm) for the experiment's own action."""
        design = exp["design"]["blocks"]
        tol = pd.Timedelta(minutes=tolerance_min)
        used, out, bad = set(), [], []
        for r in logged:
            if r["action"] != exp["action"]:
                bad.append(f"{r['intervention_id']}: action {r['action']} != {exp['action']}")
                continue
            s0, s1 = pd.Timestamp(r["started_at"]), pd.Timestamp(r["ended_at"])
            hit = next((b for b in design if b["index"] not in used
                        and abs(pd.Timestamp(b["start"]) - s0) <= tol and abs(pd.Timestamp(b["end"]) - s1) <= tol), None)
            if hit is None:
                bad.append(f"{r['intervention_id']}: {s0.isoformat()} matches no design block")
            elif hit["arm"] != r["arm"]:
                bad.append(f"{r['intervention_id']}: logged arm {r['arm']} but the design says {hit['arm']}")
            else:
                used.add(hit["index"])
                out.append({"index": hit["index"], "arm": hit["arm"], "start": s0.isoformat(), "end": s1.isoformat()})
        if bad:
            raise CausalError("logged blocks do not follow the randomised design: " + "; ".join(bad[:5]))
        return sorted(out, key=lambda b: b["index"])

    # --- heat per watt ------------------------------------------------------------------------
    def experiment_watts(self, experiment_id: str) -> tuple[dict, float | None]:
        """The watts an experiment's ON blocks moved (its manipulation check, recomputed from the logged
        blocks) and its block length. Cached only once the experiment is finished (analyzed or
        cancelled) AND every watts entry is a real estimate: a running experiment gains blocks, and a
        read error must be retried, not remembered."""
        hit = self._manip_watts.get(experiment_id)
        if hit is not None:
            return hit
        from app.experiment_runner import manipulation_watts

        exp = self.store.experiment(experiment_id)
        if exp is None:
            raise CausalError("unknown experiment")
        if subject_of(exp["action"]) is not None and not any(
                usable(r) for r in self.store.effects(exp["action"], exp["series_id"])
                if str(r.get("experiment_id")) == str(experiment_id)):
            raise CausalError("this experiment has no result whose hold was shown to work, so it moved no known watts")
        logged = [r for r in self.store.interventions(experiment_id=experiment_id, limit=1000) if r["arm"]]
        if not logged:
            raise CausalError("no logged blocks for this experiment")
        watts = manipulation_watts(self, self._match_design(exp, logged))
        block_min = (exp.get("design") or {}).get("block_min")
        out = (watts, float(block_min) if block_min is not None else None)
        if exp.get("status") in ("analyzed", "cancelled") and not any("error" in v for v in watts.values()):
            self._manip_watts[experiment_id] = out
        return out

    def heat_per_watt(self, series_id: str, days: float = 7.0, experiment_id: str | None = None,
                      store: bool = False) -> dict:
        """Fit target-minus-room against machine watts; optionally convert an experiment's measured
        watts into a predicted target change, and store the fit (one row per machine). Any registered
        series declared in heat_balance.HEAT_BALANCE may be the target, whatever its forecast role: the
        closet top is a covariate (never forecast) read only here."""
        self._spec(series_id)
        fit = fit_heat_per_watt(self, series_id, days)
        out = fit.as_dict()
        if experiment_id:
            out["experiment"] = {"experiment_id": experiment_id,
                                 "prediction": predict_heat(out, *self.experiment_watts(experiment_id))}
        if store:
            out["estimate_ids"] = [str(r["estimate_id"]) for r in store_fit(self.store, fit)]
        return out

    def latest_heat_fit(self, series_id: str) -> dict | None:
        cfg = HEAT_BALANCE.get(series_id)
        if cfg is None:
            return None
        rows = [r for w in cfg["watts"] for r in self.store.effects(f"heat_per_watt:{w}", series_id)[:1]]
        return max(rows, key=lambda r: r["created_at"])["details"] if rows else None

    def _heat_prediction(self, experiment_id: str, series_id: str) -> dict | None:
        """Best effort: never costs the experimental answer it sits beside."""
        if series_id not in HEAT_BALANCE:
            return None
        try:
            fit = self.latest_heat_fit(series_id)
            if fit is None:
                return {"predicted_c": None, "reason": "no stored heat-per-watt fit; POST /effects/heat-per-watt"}
            pred = predict_heat(fit, *self.experiment_watts(experiment_id))
            return {**pred, "claim_kind": "observational_effect", "fit_end": fit.get("end"),
                    "fit_r2": fit.get("r2")}
        except (CausalError, HeatBalanceRefused) as exc:
            return {"predicted_c": None, "reason": str(exc)[:300]}
        except Exception as exc:  # noqa: BLE001
            return {"predicted_c": None, "reason": f"{type(exc).__name__}: {exc}"[:300]}

    # --- the Orion-facing answer --------------------------------------------------------------
    def best_effect(self, action: str, series_id: str) -> dict:
        spec = self.outcome_spec(series_id)
        rows = [r for r in self.store.effects(action, series_id) if r["effect"] is not None and not hold_failed(r)
                and (subject_of(action) is None or usable(r))]   # a hold that did not work measured nothing
        exp = [r for r in rows if r["claim_kind"] == "experimental_effect"]
        subject = subject_of(action)
        if exp and subject is not None:   # one morning is a wide interval: the answer is all the runs together
            exp = [r for r in exp if r["details"].get("shape") == exp[0]["details"].get("shape")]   # the newest run's
            p = pooled(exp)
            return {"action": action, "series_id": series_id, "unit": spec.unit, "claim_kind": "experimental_effect",
                    "effect": p["effect"], "ci_lo": p["ci_lo"], "ci_hi": p["ci_hi"],
                    "p_value": exp[0]["p_value"] if len(exp) == 1 else None, "n": len(exp),
                    "estimate_ids": [str(r["estimate_id"]) for r in exp],
                    "summary": (f"{len(exp)} randomised run(s): with {subject.normal}, {series_id} is "
                                f"{p['effect']:+.1f} {spec.unit} (95% {p['ci_lo']:+.1f}..{p['ci_hi']:+.1f}) against "
                                f"holding {subject.starts}")}
        if exp:
            r = exp[0]
            out = {"action": action, "series_id": series_id, "unit": spec.unit, "claim_kind": "experimental_effect",
                   "effect": r["effect"], "ci_lo": r["ci_lo"], "ci_hi": r["ci_hi"], "p_value": r["p_value"],
                   "n": r["n"], "estimate_ids": [str(r["estimate_id"])],
                   "summary": f"randomised experiment: {action} changes {series_id} by {r['effect']:+.2f} {spec.unit}"}
            heat = self._heat_prediction(str(r["experiment_id"]), series_id) if r.get("experiment_id") else None
            if heat is not None:
                out["heat_balance_prediction"] = heat
                if heat.get("predicted_c") is not None:
                    where = ("room free to warm, 0-2 h" if heat.get("basis") == "total"
                             else "room held fixed: the comparable basis for short blocks")
                    out["summary"] += (f"; heat-per-watt predicts {heat['predicted_c']:+.2f} {spec.unit} "
                                       f"(95% {heat['ci_lo']:+.2f}..{heat['ci_hi']:+.2f}, {where}) from the "
                                       "watts it moved")
            return out
        # Newest estimate per intervention only: re-estimating one occurrence must not count it twice.
        newest: dict[str, dict] = {}
        for r in rows:   # store.effects is newest-first
            # ci_lo is NULL on event_pair rows (a rate ratio, not a shift in this series): keep them out.
            if r["claim_kind"] == "observational_effect" and r["ci_lo"] is not None:
                newest.setdefault(str(r["intervention_id"]), r)
        obs = list(newest.values())
        if obs:
            # Inverse-variance pool, with each estimate's SE read off its placebo 95% interval.
            se = np.array([max((r["ci_hi"] - r["ci_lo"]) / (2 * 1.96), 1e-9) for r in obs])
            w = 1 / se ** 2
            eff = float(np.sum(w * np.array([r["effect"] for r in obs])) / np.sum(w))
            pse = float(np.sqrt(1 / np.sum(w)))
            return {"action": action, "series_id": series_id, "unit": spec.unit, "claim_kind": "observational_effect",
                    "effect": eff, "ci_lo": eff - 1.96 * pse, "ci_hi": eff + 1.96 * pse, "p_value": None,
                    "n": len(obs), "estimate_ids": [str(r["estimate_id"]) for r in obs],
                    "summary": (f"{len(obs)} logged occurrence(s): {action} went with {eff:+.2f} {spec.unit}; "
                                "confounded by anything that changed at the same time. Run a switchback "
                                "experiment for a causal answer.")}
        return {"action": action, "series_id": series_id, "unit": spec.unit, "claim_kind": "none", "effect": None,
                "ci_lo": None, "ci_hi": None, "p_value": None, "n": 0, "estimate_ids": [],
                "summary": (f"no estimate for {action}: log occurrences via POST /interventions, or design a "
                            "switchback experiment via POST /experiments/design")}
