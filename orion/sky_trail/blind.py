"""What a dossier must not print: experiment arms Orion is blind to.

The orion_scope views are one guard. This is the second, on the dossier itself, because a Hub dossier gets
pasted into chat. Applied to ``row`` and ``facts`` on every hop, the generic one included. A dossier that
hid something lists it in ``gaps``, so the omission is visible.

* substrate_action_outcomes: ``arm`` (a randomized holdback). On the cooling act's own rows also what recovers it:
  ``dispatch_id`` (the arm is a hash of it), ``frame_dispatch_count``, the surprise, the posterior and the forecast (``ROW_RULES``). The same surprise is copied
  to temporal_self_event. Juniper, 2026-12-02: Orion stays blind to it (issue #4039).
* dream_hypothesis / dream_cycle: the dream experiment's own columns, ``orion.blind_registry.DREAM_COLUMNS``
  (``arm``, ``ref_a``, ``ref_b``, ``cycle_json``; cycle_json holds the arm of every replay pair). A hypothesis not yet
  offered to Orion is hidden whole (``row_hidden``): curiosity shows each one once, arm hidden, and only then.
  orion_readonly cannot read these tables (2026-12-02, #4085).
* temporal_self_event: ``payload_json.arm``, except on self-inquiry curiosity runs (mirrors the view).
* personality_evidence ``meta.arm``, attention_loop_outcome ``features_at_close.arm``, dream_day ``material``
  (each replay pair with its arm): mirror their orion_scope views (#4123).
* personality_choice: ``situation`` and ``chosen_market_rank``, as its view does (PR #5344).
* prime_picture_arm: ``arm``, whether a Prime thought was shown the standing picture (Understanding Step 1b). Orion has no
  grant on the table.
* prime_self_arm: ``arm``, whether a Prime thought started from Orion's own words (Join 5, step 9d). Orion has no
  grant on the table.
* prime_position_arm: ``arm``, whether a Prime thought was shown the positions Orion has lived by, and the ``salt`` that gives it
  (wonders test 3). Orion has no grant on the table.
* prediction_intervention, substrate_world_action_episodes: ``arm``, and the episodes' ``settlement_state``, which
  recovers it (NULL on every control row, 'expired' on every treated row, 2026-12-02). Orion cannot read either (#4190).
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

from orion.blind_registry import RowRule, hidden_names, row_rules

#: From the one list of experiments (issue #5248). Do not add a name here: add it there.
BLIND_COLUMNS: dict[str, frozenset[str]] = {t: frozenset(names) for t, names in hidden_names().items()}
#: Hidden on one experiment's own rows only.
ROW_RULES: dict[str, RowRule] = row_rules()
HIDDEN_GAP = "hidden: experiment blind ({cols} on {table})"


def keeps_arm(kind: Any, payload: Any) -> bool:
    """The one arm the view shows: a self-inquiry curiosity run's (that arm is the line itself, not a blind)."""
    return kind == "curiosity_run" and isinstance(payload, Mapping) and payload.get("arm") == "self_inquiry"


def _value_at(fields: Mapping[str, Any], name: str) -> Any:
    top, dot, sub = name.partition(".")
    value = fields.get(top)
    return (value.get(sub) if isinstance(value, Mapping) else None) if dot else value


def _drop_arms(value: Any) -> tuple[Any, bool]:
    """(value without any key named "arm" at any depth, whether one was dropped). A self-inquiry run's arm is kept."""
    if isinstance(value, Mapping):
        kept, dropped = {}, False
        for k, v in value.items():
            if k == "arm" and v != "self_inquiry":  # an empty arm goes too: it can be what marks the control group
                dropped = True
                continue
            kept[k], inner = _drop_arms(v)
            dropped = dropped or inner
        return kept, dropped
    if isinstance(value, list):
        pairs = [_drop_arms(v) for v in value]
        return [v for v, _ in pairs], any(d for _, d in pairs)
    return value, False


def scrub(table: str, fields: Mapping[str, Any], *, keep: frozenset[str] = frozenset()) -> tuple[dict[str, Any], list[str]]:
    """(fields without the blind columns, the columns dropped). ``keep`` exempts named columns."""
    out = dict(fields)
    hidden: list[str] = []
    names = BLIND_COLUMNS.get(table, frozenset()) - keep
    if (rule := ROW_RULES.get(table)) is not None and _value_at(fields, rule.where) == rule.value:
        names |= frozenset(rule.names)
    for col in sorted(names):
        top, dot, sub = col.partition(".")
        if dot:
            inner = out.get(top)
            if isinstance(inner, Mapping) and sub in inner:
                out[top] = {k: v for k, v in inner.items() if k != sub}
                hidden.append(col)
        elif top in out:
            del out[top]
            hidden.append(col)
    # Every table, named above or not: a new experiment's "arm" key stays hidden without anyone listing it first.
    out, dropped = _drop_arms(out)
    if dropped:
        hidden.append("arm")
    return out, hidden


def hidden_gap(table: str, hidden: list[str]) -> str:
    return HIDDEN_GAP.format(cols=", ".join(hidden), table=table)


def row_hidden(table: str, fields: Mapping[str, Any]) -> Optional[str]:
    """A gap when the whole row is blind (a dream hypothesis not yet offered), else None."""
    if table == "dream_hypothesis" and not fields.get("offered_at"):
        return "hidden: experiment blind (a dream hypothesis not yet offered to Orion is not shown)"
    return None
