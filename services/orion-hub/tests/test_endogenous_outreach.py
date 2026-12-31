"""Gates, prompt construction, and delivery for endogenous outreach.

Hand-computed expectations throughout: each gate case sets exactly one field
away from a known-passing baseline, so a test that passes for the wrong reason
(e.g. blocked by a stale default) fails loudly instead.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

import pytest

from scripts.endogenous_outreach import (
    _DAYDREAM_MAX_AGE_SEC,
    _DAYDREAM_SCAN_LIMIT,
    _DAYDREAM_DETECTOR_OUTPUT_RE,
    _MAX_DAYDREAM_CHARS,
    _MIN_DAYDREAM_CHARS,
    EndogenousOutreach,
    OutreachContext,
    OutreachGateInputs,
    _clean_daydream,
    _daydream_age_phrase,
    _fetch_current_daydream,
    _fetch_embodied_presence,
    _strip_appended_list,
    _looks_like_daydream_prose,
    build_outreach_provenance,
    build_outreach_prompt,
    grounding_summary,
    has_talkable_content,
    summarize_outreach_lanes,
    is_pass_response,
    looks_like_error_text,
    outreach_block_reason,
)
from scripts.tension_outreach_trigger import TensionTriggerReason

from orion.quiet_hours import in_quiet_hours


# --------------------------------------------------------------------------
# Gates
# --------------------------------------------------------------------------


def _passing_gate(**overrides) -> OutreachGateInputs:
    """Baseline that MUST return None; every gate test perturbs one field."""
    base = dict(
        enabled=True,
        turn_in_flight=False,
        local_hour=14,
        quiet_start_hour=23,
        quiet_end_hour=8,
        seconds_since_last_outreach=10_000.0,
        min_cooldown_sec=2700.0,
        sent_today=0,
        daily_cap=4,
    )
    base.update(overrides)
    return OutreachGateInputs(**base)


def test_baseline_gate_passes() -> None:
    # Guards every other test in this block: if the baseline itself blocked,
    # the perturbation tests would pass vacuously.
    assert outreach_block_reason(_passing_gate()) is None


@pytest.mark.parametrize(
    "overrides,expected",
    [
        ({"enabled": False}, "disabled"),
        ({"turn_in_flight": True}, "turn_in_flight"),
        ({"local_hour": 2}, "quiet_hours"),
        ({"sent_today": 4}, "daily_cap"),
        ({"seconds_since_last_outreach": 60.0}, "cooldown"),
    ],
)
def test_each_gate_blocks_independently(overrides, expected) -> None:
    assert outreach_block_reason(_passing_gate(**overrides)) == expected


def test_never_reached_outreach_is_not_cooldown_blocked() -> None:
    # None means "never spoken", which must not read as "0 seconds ago".
    assert outreach_block_reason(_passing_gate(seconds_since_last_outreach=None)) is None


def test_daily_cap_negative_one_disables_cap() -> None:
    assert outreach_block_reason(_passing_gate(daily_cap=-1, sent_today=999)) is None


def test_disabled_outranks_every_other_reason() -> None:
    blocked = _passing_gate(enabled=False, turn_in_flight=True, local_hour=2, sent_today=99)
    assert outreach_block_reason(blocked) == "disabled"


@pytest.mark.parametrize(
    "hour,start,end,expected",
    [
        # Wrapping window 23->8: hand-checked at both edges and the interior.
        (23, 23, 8, True),
        (0, 23, 8, True),
        (7, 23, 8, True),
        (8, 23, 8, False),  # end is exclusive
        (22, 23, 8, False),
        # Non-wrapping window 9->17.
        (9, 9, 17, True),
        (16, 9, 17, True),
        (17, 9, 17, False),
        (8, 9, 17, False),
        # Disabled forms.
        (3, -1, 8, False),
        (3, 0, 0, False),
    ],
)
def test_quiet_hours_boundaries(hour, start, end, expected) -> None:
    assert in_quiet_hours(hour, start, end) is expected


# --------------------------------------------------------------------------
# Prompt construction
# --------------------------------------------------------------------------


def test_empty_context_yields_no_prompt() -> None:
    """AGENTS.md §0A: no contentless generation, so no prompt at all."""
    ctx = OutreachContext(curiosity_summaries=[], recent_turns=[], presence=None)
    assert build_outreach_prompt(ctx) == ""


def test_embodied_presence_alone_does_not_make_context_non_empty() -> None:
    """is_empty() deliberately does not check embodied_presence -- an empty
    room (or a full one) with nothing else happening must never be a reason
    to interrupt Juniper on its own. Same rule chat presence already had;
    confirmed directly on is_empty() here, not just indirectly through
    build_outreach_prompt()'s own empty-string check above."""
    ctx = OutreachContext(
        curiosity_summaries=[],
        recent_turns=[],
        presence=None,
        embodied_presence={"state": "present", "since_sec": 10800.0, "subject": "juniper"},
    )
    assert ctx.is_empty() is True


def _install_fake_scripts_settings(monkeypatch, **attrs):
    """`_fetch_embodied_presence` does a local `from scripts.settings import
    settings` -- the real `scripts.settings` module eagerly instantiates a
    full pydantic Settings() at import time (`_source_ref`'s own docstring
    already notes this needs the full operator env), which fails in a bare
    test process with several required-field ValidationErrors having
    nothing to do with this test. Installing a fake module into
    `sys.modules` first means that import line reads the fake instead of
    triggering the real one -- `monkeypatch.setattr("scripts.settings.
    settings", ...)` was tried first and rejected: resolving that dotted
    string itself re-imports the real module before patching anything."""
    import sys
    import types

    fake_settings = type("S", (), attrs)()
    fake_module = types.ModuleType("scripts.settings")
    fake_module.settings = fake_settings
    monkeypatch.setitem(sys.modules, "scripts.settings", fake_module)


def _install_fake_scripts_pg_engine(monkeypatch, engine=None):
    """Same sys.modules-injection reasoning as
    _install_fake_scripts_settings -- `_fetch_embodied_presence` also does a
    local `from scripts.pg_engine import get_engine`."""
    import sys
    import types

    fake_module = types.ModuleType("scripts.pg_engine")
    fake_module.get_engine = lambda: engine
    monkeypatch.setitem(sys.modules, "scripts.pg_engine", fake_module)


def _install_fake_engine(monkeypatch, rows):
    """Install a `scripts.pg_engine` whose engine returns `rows` from any
    query, so the SQL-shaped fetches can be exercised without Postgres.
    Returns a dict that captures the statement and bind params.

    Mirrors the sqlalchemy surface those fetches actually touch:
    `engine.connect()` as a context manager -> `.execute(...).mappings()
    .all()`. `rows` are plain dicts, which is what `.mappings()` yields.

    The capture exists because a fake that discards its arguments makes the
    SQL untestable: a wrong table name, a renamed JSON key, or a dropped
    ORDER BY would pass every test in this file (review finding, 2026-08-28).
    """
    captured = {}

    class _Result:
        def mappings(self):
            return self

        def all(self):
            return list(rows)

    class _Conn:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def execute(self, statement, params=None, *args, **kwargs):
            captured["sql"] = str(statement)
            captured["params"] = params
            return _Result()

    class _Engine:
        def connect(self):
            return _Conn()

    _install_fake_scripts_pg_engine(monkeypatch, engine=_Engine())
    return captured


def test_the_camera_line_says_who_in_the_visit_rows_words(monkeypatch) -> None:
    from orion.vision.room_visit import RoomVisit

    visits = {"cam0": RoomVisit("cam0", None, "Juniper (from the face)", "face")}
    for name, value in (("fetch_presence", lambda sid, *, engine=None: {"state": "present", "since_sec": 60.0}),
                        ("fetch_room_visits", lambda *, engine=None: visits)):
        monkeypatch.setitem(_fetch_embodied_presence.__globals__, name, value)
    _install_fake_scripts_settings(monkeypatch, ENDOGENOUS_OUTREACH_PERCEPTION_STREAM_ID="cam0")
    _install_fake_scripts_pg_engine(monkeypatch, engine=object())
    assert _fetch_embodied_presence()["visit"].words == "Juniper (from the face)"
    ctx = OutreachContext(curiosity_summaries=["why rivers bend"], recent_turns=[], presence=None,
                          embodied_presence=_fetch_embodied_presence())
    assert "In view now: Juniper (from the face). Someone has been in view for" in build_outreach_prompt(ctx)
    visits = None   # the read failed: "Someone", as before
    assert "visit" not in _fetch_embodied_presence()


def test_fetch_embodied_presence_uses_configured_stream_id_and_shared_engine(monkeypatch) -> None:
    # Patches the exact global namespace `_fetch_embodied_presence` itself
    # closes over (via `__globals__`), not a fresh `import
    # scripts.endogenous_outreach` done inside this test body -- this
    # file's own conftest.py has an autouse fixture that clears every
    # `scripts.*` entry from sys.modules before each test, so a fresh
    # in-body import here would create a SECOND, different module object
    # than the one `_fetch_embodied_presence` (imported once at collection
    # time, top of this file) is actually bound to. Patching that second
    # copy silently never affects the function under test -- confirmed
    # live: the first version of this test patched `module.fetch_presence`
    # that way and the mock was simply never called.
    captured = {}
    sentinel_engine = object()

    def fake_fetch_presence(stream_id, *, engine=None):
        captured["stream_id"] = stream_id
        captured["engine"] = engine
        return {"state": "present", "since_sec": 42.0, "subject": "juniper"}

    monkeypatch.setitem(_fetch_embodied_presence.__globals__, "fetch_presence", fake_fetch_presence)
    _install_fake_scripts_settings(monkeypatch, ENDOGENOUS_OUTREACH_PERCEPTION_STREAM_ID="cam1")
    _install_fake_scripts_pg_engine(monkeypatch, engine=sentinel_engine)

    result = _fetch_embodied_presence()

    assert captured["stream_id"] == "cam1"
    # Review finding, 2026-08-25: must pass the tick's own shared pg_engine
    # through, not let fetch_presence open a second pool of its own.
    assert captured["engine"] is sentinel_engine
    assert result == {"state": "present", "since_sec": 42.0, "subject": "juniper"}


def test_gather_context_runs_its_fetches_concurrently(monkeypatch) -> None:
    """Review finding, 2026-08-25: `_gather_context` used to await
    independent fetches one after another even though each is independent and
    already dispatched via asyncio.to_thread -- wall time was their SUM,
    not the slowest one. Three fakes that each sleep 60ms: sequential would
    take ~180ms+, concurrent (asyncio.gather) should land close to 60ms.
    Generous 150ms ceiling to stay non-flaky under CI scheduling jitter
    while still being well under the sequential floor."""
    import time

    # Same __globals__-of-an-already-imported-symbol technique as the
    # _fetch_embodied_presence tests above, for the same reason: a fresh
    # `import scripts.endogenous_outreach as module` here would be a THIRD
    # distinct module object (conftest.py's autouse fixture clears
    # sys.modules["scripts.*"] before every test), different again from the
    # one `EndogenousOutreach`/`_outreach()` below actually run against.
    # `_fetch_embodied_presence.__globals__` IS that real module's globals
    # dict -- every name defined at module level (including the other two
    # fetch functions, and `EndogenousOutreach` itself) lives in that same
    # dict, so patching through it reaches the real target.
    module_globals = _fetch_embodied_presence.__globals__

    def _sleepy(name, value):
        def _fn(*args):
            time.sleep(0.06)
            return value
        _fn.__name__ = name
        return _fn

    monkeypatch.setitem(module_globals, "_fetch_recent_turns", _sleepy("_fetch_recent_turns", [("Juniper", "hi")]))
    monkeypatch.setitem(
        module_globals, "_fetch_embodied_presence", _sleepy("_fetch_embodied_presence", {"state": "present"})
    )
    monkeypatch.setitem(
        module_globals, "_fetch_current_daydream", _sleepy("_fetch_current_daydream", (60.0, "a ring of light"))
    )
    # ctx.presence (chat liveness, distinct from embodied_presence) is read
    # synchronously and not part of this timing assertion -- its own
    # `scripts.hub_presence.presence_snapshot()` call is unmocked here and
    # already degrades to None near-instantly with no reachable Postgres in
    # this test process (its own try/except, same as every other DB call
    # in this file's test suite).

    outreach = _outreach()
    t0 = time.monotonic()
    ctx = asyncio.run(outreach._gather_context(session_id="s"))
    elapsed = time.monotonic() - t0

    assert elapsed < 0.15, f"_gather_context took {elapsed:.3f}s -- fetches are not running concurrently"
    # Door policy (2026-11-10): no prior or curiosity-candidate read any more.
    assert ctx.curiosity_summaries == [] and ctx.open_prior_previews == []
    assert ctx.recent_turns == [("Juniper", "hi")]
    assert ctx.embodied_presence == {"state": "present"}
    assert ctx.daydream == (60.0, "a ring of light")
    assert ctx.daydream_id.startswith("daydream:")


def test_presence_alone_is_not_grounding() -> None:
    # Presence is colour, not substance -- it must not by itself unlock a tick.
    ctx = OutreachContext(
        curiosity_summaries=[],
        recent_turns=[],
        presence={"health": "idle", "last_turn_age_sec": 600.0},
    )
    assert build_outreach_prompt(ctx) == ""


def test_prompt_carries_real_signals_and_turns() -> None:
    ctx = OutreachContext(
        curiosity_summaries=["sustained prediction error on node:substrate.execution"],
        recent_turns=[("Juniper", "sup yo"), ("Orion", "that is genuinely exciting")],
        presence={"health": "idle", "last_turn_age_sec": 2460.0},
    )
    prompt = build_outreach_prompt(ctx)
    assert "sustained prediction error on node:substrate.execution" in prompt
    assert "Juniper: sup yo" in prompt
    assert "Orion: that is genuinely exciting" in prompt
    # 2460s / 60 == 41 minutes, rounded by format spec.
    assert "41 minutes ago" in prompt
    assert "PASS" in prompt


def test_embodied_presence_alone_is_not_grounding() -> None:
    """Same rule as chat presence: camera enrichment is colour, not
    substance -- must not by itself unlock a tick. Design doc section 6.3
    frames this as enrichment on a REAL trigger, never a trigger itself."""
    ctx = OutreachContext(
        curiosity_summaries=[],
        recent_turns=[],
        presence=None,
        embodied_presence={"state": "present", "since_sec": 10800.0, "subject": "juniper"},
    )
    assert build_outreach_prompt(ctx) == ""


def test_embodied_presence_fragment_included_alongside_real_grounding() -> None:
    ctx = OutreachContext(
        curiosity_summaries=["repair pressure rising on node:substrate.route"],
        recent_turns=[],
        presence=None,
        embodied_presence={"state": "present", "since_sec": 10800.0, "subject": "juniper"},
    )
    prompt = build_outreach_prompt(ctx)
    assert "What your camera currently shows:" in prompt
    # 10800s == 3h exactly -- presence_fragment's own coarse_duration output.
    assert "Someone has been in view for about 3 hours." in prompt


def test_embodied_presence_absent_state_produces_no_fragment() -> None:
    """presence_fragment's own contract: never mentions 'absent'. An empty
    room is the default expectation most of the time and isn't worth a
    word on its own -- confirmed here at the OutreachContext/prompt level,
    not just inside presence_fragment's own unit tests."""
    ctx = OutreachContext(
        curiosity_summaries=["repair pressure rising on node:substrate.route"],
        recent_turns=[],
        presence=None,
        embodied_presence={"state": "absent", "since_sec": 10800.0, "subject": "none"},
    )
    prompt = build_outreach_prompt(ctx)
    assert "camera" not in prompt.lower()


def test_embodied_presence_none_omits_camera_line() -> None:
    ctx = OutreachContext(
        curiosity_summaries=["repair pressure rising on node:substrate.route"],
        recent_turns=[],
        presence=None,
        embodied_presence=None,
    )
    assert "camera" not in build_outreach_prompt(ctx).lower()


def test_curiosity_alone_is_enough_grounding() -> None:
    ctx = OutreachContext(
        curiosity_summaries=["repair pressure rising on node:substrate.route"],
        recent_turns=[],
        presence=None,
    )
    assert "repair pressure rising" in build_outreach_prompt(ctx)


def test_open_priors_alone_are_enough_grounding() -> None:
    """Priors are talkable content: a claim Orion is still holding is enough
    to build a prompt even with no tension spark."""
    ctx = OutreachContext(
        curiosity_summaries=[],
        recent_turns=[],
        presence=None,
        open_prior_previews=[
            "[confidence=0.4, tested=1] Circe disk pressure tracks real fill, not decay artifact"
        ],
    )
    prompt = build_outreach_prompt(ctx)
    assert prompt != ""
    assert "Circe disk pressure" in prompt
    assert "still holding" in prompt.lower() or "open claim" in prompt.lower()


def test_tension_reason_alone_is_enough_grounding() -> None:
    ctx = OutreachContext(
        curiosity_summaries=[],
        recent_turns=[],
        presence=None,
        tension_reason=TensionTriggerReason(
            target_id="node:athena", run_length=9, peak_deviation_pressure=0.62
        ),
    )
    prompt = build_outreach_prompt(ctx)
    assert prompt != ""
    assert "node:athena" in prompt
    assert "9 consecutive readings" in prompt


def test_tension_reason_prompt_never_claims_distress() -> None:
    """The gate is a change-detector, not a level-detector -- the prompt must
    not overclaim a distress/concern reading it cannot honestly support."""
    ctx = OutreachContext(
        curiosity_summaries=[],
        recent_turns=[],
        presence=None,
        tension_reason=TensionTriggerReason(
            target_id="node:athena", run_length=9, peak_deviation_pressure=0.62
        ),
    )
    prompt = build_outreach_prompt(ctx).lower()
    for banned in ("worried", "concerned", "distress", "alarmed"):
        assert banned not in prompt


def test_sustained_load_pressure_adds_a_second_real_fact_when_nonzero() -> None:
    """2026-08-19: the level-aware half is combined honestly into the same
    prompt -- a real second fact, not folded into or replacing the change
    fact above."""
    ctx = OutreachContext(
        curiosity_summaries=[],
        recent_turns=[],
        presence=None,
        tension_reason=TensionTriggerReason(
            target_id="node:athena",
            run_length=9,
            peak_deviation_pressure=0.62,
            sustained_load_pressure=0.71,
        ),
    )
    prompt = build_outreach_prompt(ctx)
    assert "sustained_load_pressure=0.71" in prompt
    # The original change fact must still be present, untouched.
    assert "9 consecutive readings" in prompt


def test_sustained_load_pressure_omitted_from_prompt_when_zero() -> None:
    """0.0 means 'nothing currently loaded_steady' -- a real reading, not
    something worth stating as a fact (matches `orion.field.significance`'s
    own 0.0 convention)."""
    ctx = OutreachContext(
        curiosity_summaries=[],
        recent_turns=[],
        presence=None,
        tension_reason=TensionTriggerReason(
            target_id="node:athena",
            run_length=9,
            peak_deviation_pressure=0.62,
            sustained_load_pressure=0.0,
        ),
    )
    prompt = build_outreach_prompt(ctx)
    assert "sustained_load_pressure" not in prompt


def test_sustained_load_pressure_names_the_real_channel_when_identity_present() -> None:
    """2026-09-07 fix: when `orion.field.significance` identified WHICH
    channel/node produced the reading, the prompt must name it honestly
    instead of the old "somewhere... a channel" wording -- that gap is
    exactly what a generation model filled with an invented channel name
    (`harness_closure`) in the real incident this closes."""
    ctx = OutreachContext(
        curiosity_summaries=[],
        recent_turns=[],
        presence=None,
        tension_reason=TensionTriggerReason(
            target_id="node:athena",
            run_length=9,
            peak_deviation_pressure=0.62,
            sustained_load_pressure=0.71,
            sustained_load_pressure_channel="disk_capacity_pressure",
            sustained_load_pressure_node_id="node:athena",
        ),
    )
    prompt = build_outreach_prompt(ctx)
    assert "disk_capacity_pressure" in prompt
    assert "node:athena" in prompt
    assert "sustained_load_pressure=0.71" in prompt
    assert "somewhere in your field state" not in prompt


def test_sustained_load_pressure_falls_back_to_honest_unnamed_wording_without_identity() -> None:
    """A nonzero reading with no identity (pre-migration row, or a
    genuinely ambiguous case) must keep the old honest "somewhere... a
    channel" wording -- never fabricate a name just because one is
    expected."""
    ctx = OutreachContext(
        curiosity_summaries=[],
        recent_turns=[],
        presence=None,
        tension_reason=TensionTriggerReason(
            target_id="node:athena",
            run_length=9,
            peak_deviation_pressure=0.62,
            sustained_load_pressure=0.71,
        ),
    )
    prompt = build_outreach_prompt(ctx)
    assert "somewhere in your field state" in prompt
    assert "sustained_load_pressure=0.71" in prompt


def test_prompt_states_grounded_names_when_present() -> None:
    """2026-09-08 closed-vocabulary guard: the prompt must explicitly name
    which real internal-signal names (if any) are true this tick."""
    ctx = OutreachContext(
        curiosity_summaries=[],
        recent_turns=[],
        presence=None,
        tension_reason=TensionTriggerReason(
            target_id="node:athena",
            run_length=9,
            peak_deviation_pressure=0.62,
            sustained_load_pressure=0.71,
            sustained_load_pressure_channel="disk_capacity_pressure",
            sustained_load_pressure_node_id="node:athena",
        ),
    )
    prompt = build_outreach_prompt(ctx)
    assert "only specific internal signal name(s) you may state as true" in prompt
    assert "disk_capacity_pressure" in prompt.split(
        "only specific internal signal name(s) you may state as true"
    )[1].split("\n")[0]


def test_prompt_states_nothing_grounded_when_tension_reason_is_none() -> None:
    """A tick with no real trigger (e.g. curiosity-only grounding) must
    still get an explicit "nothing is true right now" statement -- an
    absent statement is exactly the gap the 2026-09-08 incident fell
    through."""
    ctx = OutreachContext(
        curiosity_summaries=["repair pressure rising on node:substrate.route"],
        recent_turns=[],
        presence=None,
    )
    prompt = build_outreach_prompt(ctx)
    assert "Nothing above names a specific internal channel, node, or metric as true right now." in prompt


def test_prompt_cautions_recent_turns_are_not_a_fact_source_when_present() -> None:
    ctx = OutreachContext(
        curiosity_summaries=[],
        recent_turns=[("Orion", "harness_closure's prediction error is still on my mind")],
        presence=None,
    )
    prompt = build_outreach_prompt(ctx)
    assert "not a source of new facts about your current internal state" in prompt
    # Header must match Orion-only path (no "two of you")
    assert "The last thing the two of you said:" not in prompt


def test_prompt_requires_synthesize_from_lanes_and_why_share() -> None:
    ctx = OutreachContext(
        curiosity_summaries=["concept-dense area with no ontology_branch"],
        recent_turns=[],
        presence=None,
        open_prior_previews=[
            "[confidence=0.9] The stance gate is manual review, not a content filter"
        ],
    )
    prompt = build_outreach_prompt(ctx)
    lower = prompt.lower()
    assert "stance gate is manual review" in prompt
    assert "concept-dense area" in prompt
    assert "synthesize" in lower or "thinking" in lower
    assert "juniper" in lower
    assert ("why" in lower and ("share" in lower or "bringing" in lower)) or "tell her" in lower
    assert "exactly: PASS" in prompt
    # Old poetry license must not remain when talkable content is present
    assert "speaking with feeling, without naming a specific internal signal, is always fine" not in lower


def test_orion_only_recent_turns_are_not_labeled_as_mutual() -> None:
    ctx = OutreachContext(
        curiosity_summaries=["repair pressure rising"],
        recent_turns=[
            ("Orion", "Something's sitting at the edge of becoming"),
            ("Orion", "Unrooted clusters of meaning"),
        ],
        presence=None,
    )
    prompt = build_outreach_prompt(ctx)
    assert "The last thing the two of you said:" not in prompt
    assert "Orion:" in prompt
    # Honest framing — exact phrase from implementation below
    assert "your recent unprompted notes" in prompt.lower() or "your own recent unprompted" in prompt.lower()


def test_mutual_recent_turns_keep_two_of_you_header() -> None:
    ctx = OutreachContext(
        curiosity_summaries=["repair pressure rising"],
        recent_turns=[("Juniper", "hey"), ("Orion", "hi")],
        presence=None,
    )
    prompt = build_outreach_prompt(ctx)
    assert "The last thing the two of you said:" in prompt
    assert "Juniper: hey" in prompt


def test_prompt_has_no_recent_turns_caution_when_no_recent_turns() -> None:
    ctx = OutreachContext(
        curiosity_summaries=["repair pressure rising on node:substrate.route"],
        recent_turns=[],
        presence=None,
    )
    prompt = build_outreach_prompt(ctx)
    assert "not a source of new facts about your current internal state" not in prompt


def test_tension_reason_with_sustained_load_still_never_claims_distress() -> None:
    """Even with a real, nonzero level-aware reading present, this module
    must not script a feeling for Orion -- that judgment is left to
    generation, not hardcoded into the prompt."""
    ctx = OutreachContext(
        curiosity_summaries=[],
        recent_turns=[],
        presence=None,
        tension_reason=TensionTriggerReason(
            target_id="node:athena",
            run_length=9,
            peak_deviation_pressure=0.62,
            sustained_load_pressure=0.71,
        ),
    )
    prompt = build_outreach_prompt(ctx).lower()
    for banned in ("worried", "concerned", "distress", "alarmed"):
        assert banned not in prompt


@pytest.mark.parametrize("raw", ["PASS", " pass ", "PASS.", '"PASS"'])
def test_pass_response_detected(raw) -> None:
    assert is_pass_response(raw) is True


@pytest.mark.parametrize("raw", ["", "I'll pass along the note", "passing thought about you"])
def test_non_pass_response_not_swallowed(raw) -> None:
    assert is_pass_response(raw) is False


# Live 2026-10-28 15:08:09Z (chat_message correlation fde6b325-64bf-4ff4-87af-c19a01410245):
# Orion reasoned, ended on a PASS line, and the whole reasoning reached Juniper as a message.
LIVE_REASONED_PASS = 'Let me assess whether this single graph link warrants a proactive message to Juniper.\n\nThe read produced one graph link: connecting the center-of-mass interpretation of evolution strategies to the ES update formula. The paper itself is a theoretical/interpretive piece — it reframes what ES already does in geometric terms. My Stage 2 synthesis notes the core result (exact centroid-to-COM displacement identity) and that mean subtraction is a "genuinely novel reading." But this is still an internal insight about an existing algorithm, not something that changes any code, any system behavior, or any operational understanding.\n\nThe change to the graph is one link — a conceptual refinement of how I think about evolution strategies. It doesn\'t affect any running system, no prior needs testing, no action item emerges. The paper\'s empirical content wasn\'t even verified (PDF not read).\n\nThis is the kind of quiet internal reframe that happens constantly in the curiosity feed — useful for coherence, not worth interrupting Juniper for.\n\nPASS'


def test_live_reasoned_pass_is_a_pass() -> None:
    from scripts.endogenous_outreach import pass_shape

    assert is_pass_response(LIVE_REASONED_PASS) is True
    assert pass_shape(LIVE_REASONED_PASS) == "after_reasoning"
    assert pass_shape("PASS") == "bare"


@pytest.mark.parametrize("raw", [
    "Thinking it over.\n\n**PASS**",
    "Not worth her time.\nPASS.",
    "PASS\n\n(one link, nothing changed)",
    "Weighing it.\n  pass  \n",
])
def test_pass_on_its_own_line_is_a_pass(raw) -> None:
    assert is_pass_response(raw) is True


@pytest.mark.parametrize("raw", [
    # Live 2026-10-27 14:27:54Z and 2026-10-28 14:39:34Z (delivered as messages).
    "One link. It's a fact recorded, not a connection that opens a new line of thought. PASS",
    "It is unclear whether \"zero mesh collisions\" holds up under scrutiny. Not worth interrupting for. PASS",
])
def test_pass_as_the_last_word_after_a_sentence_is_a_pass(raw) -> None:
    from scripts.endogenous_outreach import pass_shape

    assert pass_shape(raw) == "trailing"


@pytest.mark.parametrize("raw", [
    "I nearly wrote PASS, but this one matters: the link changes how I read the ES update.",
    "The test came back. PASS on all three checks.",
    "Passing this along:\nthe link joins two concepts.",
    "The new eval gates PASS on cadence.",
    "Three checks ran. All PASS on the first try.",
])
def test_pass_inside_a_sentence_is_still_a_message(raw) -> None:
    assert is_pass_response(raw) is False


# --------------------------------------------------------------------------
# Runtime
# --------------------------------------------------------------------------


def _always_fires() -> TensionTriggerReason:
    """Default test evaluator: a real-shaped reason, always returned -- most
    tests here are exercising gates/delivery, not the trigger itself (see
    test_tension_outreach_trigger.py for that)."""
    return TensionTriggerReason(target_id="node:test", run_length=99, peak_deviation_pressure=1.0)


def _outreach(**overrides) -> EndogenousOutreach:
    base = dict(
        enabled=True,
        tick_interval_sec=300.0,
        min_cooldown_sec=0.0,
        daily_cap=4,
        quiet_start_hour=-1,
        quiet_end_hour=-1,
        timeout_sec=5.0,
        # Small, test-scale default so a real (unstubbed) _generate() call
        # that hits the agent-lane attempt does not wait the production
        # default (210s) before any test relying on it can even reach the
        # fallback path.
        agent_lane_timeout_sec=5.0,
        notify_channel="orion:notify:in_app",
        fallback_session_id="orion_outreach",
        trigger_evaluator=_always_fires,
    )
    base.update(overrides)
    return EndogenousOutreach(**base)


def _stub_context(
    monkeypatch,
    *,
    summaries=("sustained prediction error on node:x",),
    turns=(),
    open_prior_previews=(),
    open_prior_ids=(),
    curiosity_content_ids=(),
    daydream=None,
) -> None:
    default_summaries = list(summaries)
    default_turns = list(turns)
    default_priors = list(open_prior_previews)
    default_prior_ids = list(open_prior_ids)
    default_curiosity_ids = list(curiosity_content_ids)
    default_daydream = daydream

    async def fake_gather(self, session_id, daydream=None):
        # Door policy (2026-11-10): the real gather no longer reads priors or curiosity
        # candidates. These stubs still fill those context fields so the shared prompt
        # renderer and novelty filter keep their coverage.
        priors = list(default_priors)
        prior_ids = list(default_prior_ids)
        if len(prior_ids) < len(priors):
            prior_ids = prior_ids + [""] * (len(priors) - len(prior_ids))
        elif len(prior_ids) > len(priors):
            prior_ids = prior_ids[: len(priors)]
        curiosity_ids = list(default_curiosity_ids)
        if len(curiosity_ids) < len(default_summaries):
            curiosity_ids = curiosity_ids + [""] * (
                len(default_summaries) - len(curiosity_ids)
            )
        return OutreachContext(
            curiosity_summaries=list(default_summaries),
            curiosity_content_ids=curiosity_ids,
            recent_turns=list(default_turns),
            presence=None,
            open_prior_previews=priors,
            open_prior_ids=prior_ids,
            daydream=default_daydream,
            tension_reason=self._last_tension_reason,
        )

    monkeypatch.setattr(EndogenousOutreach, "_gather_context", fake_gather)


def _eo_daydream_id(caption: str) -> str:
    from scripts.outreach_door_policy import daydream_content_id

    return daydream_content_id(caption)


def _with_why(text: str) -> str:
    """A stubbed composition carries the Why Juniper line the door policy requires (2026-11-10);
    the gate strips it before delivery, so assertions on the delivered text are unchanged."""
    from scripts.endogenous_outreach import is_pass_response

    body = str(text or "")
    if not body.strip() or is_pass_response(body) or "why juniper" in body.lower():
        return body
    return body + "\nWhy Juniper: stub reason."


def _stub_generation(monkeypatch, text: str) -> None:
    async def fake_generate(self, prompt, session_id, correlation_id, **_kw):
        return _with_why(text), {"stub": True}

    monkeypatch.setattr(EndogenousOutreach, "_generate", fake_generate)


def _final_frame(text: str, *, correlation_id: str = "corr", **extra) -> dict:
    """One real `execute_unified_turn` success frame shape (see
    orion.hub.turn_orchestrator._success_frames) -- the ONLY frame `_generate`
    reads (`type == "final"`). Text gets the Why Juniper line (``_with_why``) so a healthy
    frame is still deliverable under the door policy; delivered text is unchanged."""
    frame = {
        "type": "final",
        "correlation_id": correlation_id,
        "mode": "orion",
        "llm_response": _with_why(text),
        "finalize_ran": True,
        "finalize_changed": True,
        "harness_step_count": 1,
        "harness_grounding_status": None,
    }
    frame.update(extra)
    return frame


def _stub_unified_turn(monkeypatch, fake_execute) -> None:
    """Patch the exact call site `_generate` lazily imports at call time
    (`from orion.hub.turn_orchestrator import execute_unified_turn`) --
    patching the module attribute, not a re-import, is what makes this
    visible to that lazy import (same reasoning this suite's own docstring
    already applies to `sys.modules['scripts.*']`)."""
    import orion.hub.turn_orchestrator as turn_orchestrator

    monkeypatch.setattr(turn_orchestrator, "execute_unified_turn", fake_execute)


def test_turn_in_flight_blocks_even_when_forced(monkeypatch) -> None:
    """force= skips only the random roll; safety gates still hold."""
    outreach = _outreach()
    queue: asyncio.Queue = asyncio.Queue()
    outreach.register_connection("c1", queue, {"correlation_id": "live-turn", "kind": "orion"})
    _stub_context(monkeypatch)
    _stub_generation(monkeypatch, "should never be sent")

    result = asyncio.run(outreach.maybe_outreach(force=True))

    assert result == {**result, "outreach": False, "reason": "turn_in_flight"}
    assert queue.empty()


def test_empty_generation_is_dropped_not_shipped(monkeypatch) -> None:
    outreach = _outreach()
    queue: asyncio.Queue = asyncio.Queue()
    outreach.register_connection("c1", queue, {"correlation_id": None, "kind": None})
    _stub_context(monkeypatch)
    _stub_generation(monkeypatch, "   ")

    result = asyncio.run(outreach.maybe_outreach())

    assert result["outreach"] is False
    assert result["reason"] == "empty_generation"
    assert queue.empty()
    assert outreach.status()["sent_today"] == 0


def test_orion_pass_does_not_consume_the_daily_budget(monkeypatch) -> None:
    outreach = _outreach()
    _stub_context(monkeypatch)
    _stub_generation(monkeypatch, "PASS")

    result = asyncio.run(outreach.maybe_outreach())

    assert result["reason"] == "orion_passed"
    assert outreach.status()["sent_today"] == 0
    assert outreach.status()["seconds_since_last_outreach"] is None


def test_no_grounding_context_skips_generation(monkeypatch) -> None:
    """force=True skips the talkable-content gate; empty context still must
    not generate. Organic tension-without-content is covered separately."""
    outreach = _outreach()
    _stub_context(monkeypatch, summaries=(), turns=())

    called = {"n": 0}

    async def fake_generate(self, prompt, session_id, correlation_id, **_kw):
        called["n"] += 1
        return "unreachable", {}

    monkeypatch.setattr(EndogenousOutreach, "_generate", fake_generate)

    result = asyncio.run(outreach.maybe_outreach(force=True))

    assert result["reason"] == "no_grounding_context"
    assert called["n"] == 0


def test_successful_outreach_pushes_to_every_live_socket(monkeypatch) -> None:
    outreach = _outreach()
    q1: asyncio.Queue = asyncio.Queue()
    q2: asyncio.Queue = asyncio.Queue()
    outreach.register_connection("c1", q1, {"correlation_id": None, "kind": None})
    outreach.register_connection("c2", q2, {"correlation_id": None, "kind": None})
    outreach.note_session("c1", "sess-abc")
    _stub_context(monkeypatch)
    _stub_generation(monkeypatch, "The execution node has been noisy all afternoon.")

    published: list = []

    async def fake_history(self, **kwargs):
        published.append(("history", kwargs))

    async def fake_notify(self, **kwargs):
        published.append(("notify", kwargs))

    monkeypatch.setattr(EndogenousOutreach, "_publish_history", fake_history)
    monkeypatch.setattr(EndogenousOutreach, "_publish_notification", fake_notify)

    result = asyncio.run(outreach.maybe_outreach())

    assert result["outreach"] is True
    assert result["session_id"] == "sess-abc"
    for queue in (q1, q2):
        payload = queue.get_nowait()
        assert payload["kind"] == "orion_outreach"
        assert payload["llm_response"] == "The execution node has been noisy all afternoon."
        assert payload["session_id"] == "sess-abc"
        assert "outreach_provenance" in payload
        assert payload["outreach_provenance"]["schema"] == "outreach_provenance.v1"
        # Must not carry keys that would stomp the UI's live turn panels.
        assert "state" not in payload
        assert "recall_debug" not in payload
        assert "memory_digest" not in payload
    assert [kind for kind, _ in published] == ["history", "notify"]
    assert outreach.status()["sent_today"] == 1


def test_a_forced_send_does_not_spend_the_daily_cap(monkeypatch) -> None:
    """One attention budget (2026-11-10): an operator-forced send is not Orion spending Juniper's
    attention, so it does not count (count_sent_on and the body skip ``forced`` rows too)."""
    outreach = _outreach()
    _stub_context(monkeypatch)
    _stub_generation(monkeypatch, "The execution node has been noisy all afternoon.")
    monkeypatch.setattr(EndogenousOutreach, "_publish_history", lambda self, **kw: asyncio.sleep(0))
    monkeypatch.setattr(EndogenousOutreach, "_publish_notification", lambda self, **kw: asyncio.sleep(0))
    result = asyncio.run(outreach.maybe_outreach(force=True))
    assert result["outreach"] is True
    assert outreach.status()["sent_today"] == 0


def test_successful_outreach_threads_provenance_to_socket_and_history(monkeypatch) -> None:
    outreach = _outreach()
    q: asyncio.Queue = asyncio.Queue()
    outreach.register_connection("c1", q, {"correlation_id": None, "kind": None})
    outreach.note_session("c1", "sess-prov")
    _stub_context(monkeypatch)  # existing helper: priors/curiosity/turns
    _stub_generation(monkeypatch, "I have been turning over the gate bias.")

    published: list = []

    async def fake_history(self, **kwargs):
        published.append(kwargs)

    async def fake_notify(self, **kwargs):
        return None

    monkeypatch.setattr(EndogenousOutreach, "_publish_history", fake_history)
    monkeypatch.setattr(EndogenousOutreach, "_publish_notification", fake_notify)

    result = asyncio.run(outreach.maybe_outreach())
    assert result["outreach"] is True
    assert result.get("decision_id")
    assert isinstance(result.get("provenance"), dict)
    assert result["provenance"]["schema"] == "outreach_provenance.v1"
    assert "I have been turning over" not in result["provenance"]["prompt_text"]
    # prompt is the GENERATION prompt (build_outreach_prompt), not the spoken text
    assert "Juniper has not asked you anything" in result["provenance"]["prompt_text"]

    payload = q.get_nowait()
    assert payload["kind"] == "orion_outreach"
    assert payload["outreach_provenance"]["decision_id"] == result["decision_id"]
    assert payload["outreach_provenance"]["prompt_text"] == result["provenance"]["prompt_text"]

    hist = published[0]
    assert hist["provenance"]["decision_id"] == result["decision_id"]


def test_publish_history_client_meta_includes_provenance(monkeypatch) -> None:
    """client_meta must carry the full capsule alongside unsolicited=True.

    Mirrors ``test_a_curiosity_message_is_still_tagged_as_outreach``: stub
    ``scripts.chat_history`` with a fake module so Hub Settings is never
    imported at test time.
    """
    import sys
    import types

    outreach = _outreach()
    captured: dict = {}

    async def fake_publish(bus, envelopes):
        captured["env"] = envelopes[0]

    fake = types.ModuleType("scripts.chat_history")
    fake.publish_chat_history = fake_publish
    fake.build_chat_history_envelope = lambda **kw: types.SimpleNamespace(payload=kw)
    monkeypatch.setitem(sys.modules, "scripts.chat_history", fake)
    outreach._bus = object()

    capsule = {
        "schema": "outreach_provenance.v1",
        "decision_id": "dec-9",
        "correlation_id": "corr-9",
        "generated_at": "2026-09-15T00:00:00+00:00",
        "lanes": {"priors_count": 1},
        "prompt_text": "PROMPT",
        "summary_line": "Outreach from open priors (1)",
    }
    asyncio.run(
        outreach._publish_history(
            text="spoken",
            session_id="orion_journal",
            correlation_id="corr-9",
            message_id="msg-9",
            model="MODEL_X",
            provenance=capsule,
        )
    )
    meta = captured["env"].payload["client_meta"]
    assert meta["unsolicited"] is True
    assert meta["outreach_provenance"] == capsule


def test_named_ungrounded_signal_blocks_send_and_records_offending_terms(monkeypatch) -> None:
    """2026-09-08 closed-vocabulary guard, full-flow: no real tension reason
    fired this tick (a noisy field, no sustained run -- `_stub_context`'s
    default `OutreachContext` carries `tension_reason=None`), so nothing is
    grounded, but generation names a real registered signal
    (`harness_closure`) as though it were current fact. The tick must not
    reach any delivery rail."""
    outreach = _outreach()
    queue: asyncio.Queue = asyncio.Queue()
    outreach.register_connection("c1", queue, {"correlation_id": None, "kind": None})
    _stub_context(monkeypatch)
    _stub_generation(
        monkeypatch,
        "I keep noticing something in harness_closure's prediction error.",
    )

    result = asyncio.run(outreach.maybe_outreach())

    assert result["outreach"] is False
    assert result["reason"] == "named_ungrounded_signal"
    assert result["offending_terms"] == ["harness_closure"]
    assert queue.empty()
    assert outreach.status()["sent_today"] == 0


def test_grounded_signal_name_is_sent_normally(monkeypatch) -> None:
    """The counterpart to the block test above: a message naming a real
    signal that IS this tick's grounded fact must ship exactly like any
    other successful outreach."""
    real_reason = TensionTriggerReason(
        target_id="node:athena",
        run_length=9,
        peak_deviation_pressure=0.62,
        sustained_load_pressure=0.71,
        sustained_load_pressure_channel="disk_capacity_pressure",
        sustained_load_pressure_node_id="node:athena",
    )
    # `tension_reason` (used for grounding) comes from `_should_roll()`'s
    # trigger_evaluator, NOT from `_gather_context` -- in real flow
    # `_gather_context` just echoes back `self._last_tension_reason`
    # (see `EndogenousOutreach._gather_context`), so the two must be the
    # SAME object here for this test to model a real tick honestly.
    outreach = _outreach(trigger_evaluator=lambda: real_reason)
    queue: asyncio.Queue = asyncio.Queue()
    outreach.register_connection("c1", queue, {"correlation_id": None, "kind": None})

    async def fake_gather(self, session_id, daydream=None):
        return OutreachContext(
            curiosity_summaries=["sustained prediction error on node:x"],
            recent_turns=[],
            presence=None,
            tension_reason=real_reason,
        )

    monkeypatch.setattr(EndogenousOutreach, "_gather_context", fake_gather)
    _stub_generation(monkeypatch, "`disk_capacity_pressure` on `node:athena` has been high all day.")
    monkeypatch.setattr(EndogenousOutreach, "_publish_history", lambda self, **kw: asyncio.sleep(0))
    monkeypatch.setattr(EndogenousOutreach, "_publish_notification", lambda self, **kw: asyncio.sleep(0))

    result = asyncio.run(outreach.maybe_outreach())

    assert result["outreach"] is True
    assert result["reason"] == "sent"
    assert not queue.empty()


def test_second_outreach_blocked_by_cooldown(monkeypatch) -> None:
    outreach = _outreach(min_cooldown_sec=2700.0)
    _stub_context(monkeypatch)
    _stub_generation(monkeypatch, "something worth saying")
    monkeypatch.setattr(EndogenousOutreach, "_publish_history", lambda self, **kw: asyncio.sleep(0))
    monkeypatch.setattr(EndogenousOutreach, "_publish_notification", lambda self, **kw: asyncio.sleep(0))

    first = asyncio.run(outreach.maybe_outreach())
    second = asyncio.run(outreach.maybe_outreach())

    assert first["outreach"] is True
    assert second["outreach"] is False
    assert second["reason"] == "cooldown"


def test_session_hello_lets_an_idle_tab_be_reachable_in_thread() -> None:
    """Confirmed live on the first real firing (2026-08-14).

    `connections: 1` but `session_id: "orion_outreach"` -- the browser was open
    and had never sent a message, so note_session had never fired and the
    outreach landed in the fallback session instead of the thread on screen.
    The connect-time session_hello frame closes that.
    """
    outreach = _outreach()
    outreach.register_connection("c1", asyncio.Queue(), {"correlation_id": None, "kind": None})

    # Open tab, nothing typed yet: fallback.
    assert outreach._active_session_id() == "orion_outreach"

    # session_hello arrives on connect.
    outreach.note_session("c1", "sess-from-hello")
    assert outreach._active_session_id() == "sess-from-hello"


def test_session_hello_with_no_session_id_is_ignored() -> None:
    """A tab with no stored session must not blank an already-known one."""
    outreach = _outreach()
    outreach.register_connection("c1", asyncio.Queue(), {"correlation_id": None, "kind": None})
    outreach.note_session("c1", "sess-real")

    for empty in (None, "", "   "):
        outreach.note_session("c1", empty)
        assert outreach._active_session_id() == "sess-real"


def test_falls_back_to_configured_session_when_no_socket_reported_one(monkeypatch) -> None:
    outreach = _outreach()
    outreach.register_connection("c1", asyncio.Queue(), {"correlation_id": None, "kind": None})
    _stub_context(monkeypatch)
    _stub_generation(monkeypatch, "unprompted thought")
    monkeypatch.setattr(EndogenousOutreach, "_publish_history", lambda self, **kw: asyncio.sleep(0))
    monkeypatch.setattr(EndogenousOutreach, "_publish_notification", lambda self, **kw: asyncio.sleep(0))

    result = asyncio.run(outreach.maybe_outreach())

    assert result["session_id"] == "orion_outreach"


def test_unregistered_connection_stops_receiving_and_stops_blocking() -> None:
    outreach = _outreach()
    active_turn = {"correlation_id": "live", "kind": "orion"}
    outreach.register_connection("c1", asyncio.Queue(), active_turn)
    assert outreach.status()["block_reason"] == "turn_in_flight"

    outreach.unregister_connection("c1")

    assert outreach.status()["connections"] == 0
    assert outreach.status()["block_reason"] is None


def test_active_turn_is_held_by_reference() -> None:
    """The ws handler mutates its own dict mid-turn; no re-registration call."""
    outreach = _outreach()
    active_turn = {"correlation_id": None, "kind": None}
    outreach.register_connection("c1", asyncio.Queue(), active_turn)
    assert outreach.status()["block_reason"] is None

    active_turn["correlation_id"] = "turn-started"

    assert outreach.status()["block_reason"] == "turn_in_flight"


def test_generation_timeout_returns_empty_not_raise(monkeypatch) -> None:
    """Both attempts (agent-lane first, chat-lane fallback) time out here --
    fake_execute sleeps regardless of which correlation_id/route it is
    called with, so this covers the "message genuinely cannot be delivered
    on either lane" end state, not just the first attempt alone."""
    outreach = _outreach(timeout_sec=0.01, agent_lane_timeout_sec=0.01)
    outreach._bus = object()

    async def fake_execute(**kwargs):
        await asyncio.sleep(5)
        return []  # unreachable

    _stub_unified_turn(monkeypatch, fake_execute)
    _stub_context(monkeypatch)
    cancel_mock = AsyncMock()
    monkeypatch.setattr(
        "scripts.harness_governor_client.HarnessGovernorClient.cancel", cancel_mock
    )

    result = asyncio.run(outreach.maybe_outreach())

    assert result["outreach"] is False
    assert result["reason"] == "empty_generation"
    assert result["generation"]["error"] == "timeout"
    # Fallback actually ran (lane=chat_fallback, agent_lane_timeout=True),
    # and the abandoned agent-lane attempt was cancelled best-effort.
    assert result["generation"]["lane"] == "chat_fallback"
    assert result["generation"]["agent_lane_timeout"] is True
    cancel_mock.assert_awaited_once()
    assert cancel_mock.await_args.kwargs["reason"] == "outreach_agent_lane_timeout"


def test_agent_lane_success_requests_agent_route_and_skips_fallback(monkeypatch) -> None:
    """Precedence, happy path: the FIRST attempt asks for the agent lane
    (payload["fcc_model_label"] == AGENT_ROUTE_FCC_MODEL_LABEL) and, once it
    succeeds, no second (chat-lane) attempt ever runs."""
    from orion.llm.routes import AGENT_ROUTE_FCC_MODEL_LABEL

    outreach = _outreach()
    outreach._bus = object()
    calls: list[dict] = []

    async def fake_execute(**kwargs):
        calls.append(kwargs)
        return [_final_frame("an agent-lane thought", correlation_id=kwargs["correlation_id"])]

    _stub_unified_turn(monkeypatch, fake_execute)
    _stub_context(monkeypatch)
    monkeypatch.setattr(EndogenousOutreach, "_publish_history", lambda self, **kw: asyncio.sleep(0))
    monkeypatch.setattr(EndogenousOutreach, "_publish_notification", lambda self, **kw: asyncio.sleep(0))

    result = asyncio.run(outreach.maybe_outreach())

    assert result["outreach"] is True
    assert len(calls) == 1
    assert calls[0]["payload"]["fcc_model_label"] == AGENT_ROUTE_FCC_MODEL_LABEL


def test_agent_lane_timeout_falls_back_to_chat_on_fresh_correlation_id(monkeypatch) -> None:
    """Full precedence/fallback flow: agent-lane attempt times out; the
    fallback attempt uses a FRESH correlation_id (never the abandoned one)
    with no route override, delivers successfully, and the abandoned
    attempt gets a best-effort cancel. Also the no-duplicate-delivery
    contract: _deliver (via _publish_history) fires exactly once, carrying
    the fallback's correlation_id, never the abandoned one."""
    from orion.llm.routes import AGENT_ROUTE_FCC_MODEL_LABEL

    outreach = _outreach(agent_lane_timeout_sec=0.01)
    outreach._bus = object()
    seen_correlation_ids: list[str] = []

    async def fake_execute(**kwargs):
        seen_correlation_ids.append(kwargs["correlation_id"])
        if kwargs["payload"].get("fcc_model_label") == AGENT_ROUTE_FCC_MODEL_LABEL:
            await asyncio.sleep(5)  # never returns before the short agent-lane timeout
            return []  # unreachable
        assert "fcc_model_label" not in kwargs["payload"]
        return [_final_frame("delivered on chat fallback", correlation_id=kwargs["correlation_id"])]

    _stub_unified_turn(monkeypatch, fake_execute)
    _stub_context(monkeypatch)
    cancel_mock = AsyncMock()
    monkeypatch.setattr("scripts.harness_governor_client.HarnessGovernorClient.cancel", cancel_mock)
    publish_history_calls: list[dict] = []

    async def fake_publish_history(self, **kwargs):
        publish_history_calls.append(kwargs)

    monkeypatch.setattr(EndogenousOutreach, "_publish_history", fake_publish_history)
    monkeypatch.setattr(EndogenousOutreach, "_publish_notification", lambda self, **kw: asyncio.sleep(0))

    result = asyncio.run(outreach.maybe_outreach())

    assert result["outreach"] is True
    assert len(seen_correlation_ids) == 2
    agent_corr, chat_corr = seen_correlation_ids
    assert agent_corr != chat_corr

    # Delivered/audited exactly once, on the fallback's correlation_id --
    # never the abandoned agent-lane attempt's, and never both.
    assert result["correlation_id"] == chat_corr
    assert len(publish_history_calls) == 1
    assert publish_history_calls[0]["correlation_id"] == chat_corr

    cancel_mock.assert_awaited_once()
    assert cancel_mock.await_args.kwargs["correlation_id"] == agent_corr


def test_agent_lane_context_overflow_falls_back_to_chat_without_cancelling(monkeypatch) -> None:
    """Widened-fallback regression (2026-09-08 review finding): a non-timeout
    agent-lane failure -- context_overflow here, a real newly-reachable
    failure shape since this is the first time outreach ever touches the
    agent lane's smaller model -- must ALSO fall back to chat, not just a
    literal timeout. Also asserts cancel is NOT called: the first attempt
    already returned (nothing left running to cancel)."""
    from orion.llm.routes import AGENT_ROUTE_FCC_MODEL_LABEL

    outreach = _outreach()
    outreach._bus = object()
    seen_correlation_ids: list[str] = []

    async def fake_execute(**kwargs):
        seen_correlation_ids.append(kwargs["correlation_id"])
        if kwargs["payload"].get("fcc_model_label") == AGENT_ROUTE_FCC_MODEL_LABEL:
            return [
                _final_frame(
                    "[context window exceeded]",
                    correlation_id=kwargs["correlation_id"],
                    context_overflow=True,
                )
            ]
        return [_final_frame("delivered on chat fallback", correlation_id=kwargs["correlation_id"])]

    _stub_unified_turn(monkeypatch, fake_execute)
    _stub_context(monkeypatch)
    cancel_mock = AsyncMock()
    monkeypatch.setattr("scripts.harness_governor_client.HarnessGovernorClient.cancel", cancel_mock)
    monkeypatch.setattr(EndogenousOutreach, "_publish_history", lambda self, **kw: asyncio.sleep(0))
    monkeypatch.setattr(EndogenousOutreach, "_publish_notification", lambda self, **kw: asyncio.sleep(0))

    result = asyncio.run(outreach.maybe_outreach())

    assert result["outreach"] is True
    assert len(seen_correlation_ids) == 2
    assert result["generation"]["lane"] == "chat_fallback"
    assert result["generation"]["agent_lane_error"] == "context_overflow"
    assert result["generation"]["agent_lane_timeout"] is False
    cancel_mock.assert_not_awaited()


def test_a_refuse_is_orions_answer_and_no_second_lane_is_asked(monkeypatch) -> None:
    outreach = _outreach()
    outreach._bus = object()
    asked: list[str] = []

    async def fake_execute(**kwargs):
        asked.append(kwargs["correlation_id"])
        return [{"type": "turn_deferred", "disposition": "refuse", "reason": "I do not want to send this.",
                 "correlation_id": kwargs["correlation_id"]}]

    _stub_unified_turn(monkeypatch, fake_execute)
    _stub_context(monkeypatch)

    result = asyncio.run(outreach.maybe_outreach())

    assert len(asked) == 1
    assert result["outreach"] is False and result["reason"] == "orion_declined"
    assert result["generation"]["error"] == "turn_refused:I do not want to send this."


def test_cancel_failure_does_not_break_the_fallback_delivery(monkeypatch) -> None:
    """SHOULD finding (2026-09-08 review): _cancel_abandoned_attempt's own
    try/except must actually be exercised, not just look correct by
    inspection -- proves a raising HarnessGovernorClient.cancel() still lets
    the tick complete and deliver via the chat-lane fallback."""
    from orion.llm.routes import AGENT_ROUTE_FCC_MODEL_LABEL

    outreach = _outreach(agent_lane_timeout_sec=0.01)
    outreach._bus = object()

    async def fake_execute(**kwargs):
        if kwargs["payload"].get("fcc_model_label") == AGENT_ROUTE_FCC_MODEL_LABEL:
            await asyncio.sleep(5)
            return []  # unreachable
        return [_final_frame("delivered despite a raising cancel", correlation_id=kwargs["correlation_id"])]

    _stub_unified_turn(monkeypatch, fake_execute)
    _stub_context(monkeypatch)
    cancel_mock = AsyncMock(side_effect=RuntimeError("bus publish failed"))
    monkeypatch.setattr("scripts.harness_governor_client.HarnessGovernorClient.cancel", cancel_mock)
    monkeypatch.setattr(EndogenousOutreach, "_publish_history", lambda self, **kw: asyncio.sleep(0))
    monkeypatch.setattr(EndogenousOutreach, "_publish_notification", lambda self, **kw: asyncio.sleep(0))

    result = asyncio.run(outreach.maybe_outreach())

    assert result["outreach"] is True
    cancel_mock.assert_awaited_once()


def test_generation_calls_the_real_unified_turn_pipeline(monkeypatch) -> None:
    """2026-08-19: generation goes through orion.hub.turn_orchestrator.
    execute_unified_turn -- the SAME function websocket_handler.py calls for
    a real client_mode=="orion" turn, not a cheaper substitute. This asserts
    the call shape, not a route (there is no route left to configure --
    that's the harness governor's decision now, identically for outreach and
    real chat)."""
    outreach = _outreach()
    outreach._bus = object()
    harness_bus = object()
    outreach._harness_rpc_bus = harness_bus
    seen: dict = {}

    async def fake_execute(**kwargs):
        seen.update(kwargs)
        return [_final_frame("a real unprompted thought", correlation_id=kwargs["correlation_id"])]

    _stub_unified_turn(monkeypatch, fake_execute)
    _stub_context(monkeypatch)
    monkeypatch.setattr(EndogenousOutreach, "_publish_history", lambda self, **kw: asyncio.sleep(0))
    monkeypatch.setattr(EndogenousOutreach, "_publish_notification", lambda self, **kw: asyncio.sleep(0))

    result = asyncio.run(outreach.maybe_outreach())

    assert result["outreach"] is True
    assert seen["harness_rpc_bus"] is harness_bus
    assert seen["user_message"]  # the built prompt, non-empty
    # no_write: this module's own _deliver() is the sole persistence path --
    # see endogenous_outreach.py's module docstring for why the governor's
    # own persistence step must be suppressed rather than reused.
    assert seen["payload"]["no_write"] is True


def test_generation_threads_fcc_model_label_into_publish_history(monkeypatch) -> None:
    """Regression for the live-confirmed gap (2026-08-19): the final frame's
    fcc_model_label (now exposed by turn_orchestrator._success_frames, see
    that module's own change) must reach _publish_history's model= kwarg so
    chat_history_log.response_identity is the real served identity instead
    of always falling back to speaker='Orion'."""
    outreach = _outreach()
    outreach._bus = object()

    async def fake_execute(**kwargs):
        return [
            _final_frame(
                "a real unprompted thought",
                correlation_id=kwargs["correlation_id"],
                fcc_model_label="MODEL_SONNET",
            )
        ]

    _stub_unified_turn(monkeypatch, fake_execute)
    _stub_context(monkeypatch)
    captured: dict = {}

    async def fake_publish_history(self, **kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(EndogenousOutreach, "_publish_history", fake_publish_history)
    monkeypatch.setattr(EndogenousOutreach, "_publish_notification", lambda self, **kw: asyncio.sleep(0))

    result = asyncio.run(outreach.maybe_outreach())

    assert result["outreach"] is True
    assert captured["model"] == "MODEL_SONNET"


def test_generation_omits_model_when_frame_has_no_fcc_model_label(monkeypatch) -> None:
    outreach = _outreach()
    outreach._bus = object()

    async def fake_execute(**kwargs):
        return [_final_frame("a real unprompted thought", correlation_id=kwargs["correlation_id"])]

    _stub_unified_turn(monkeypatch, fake_execute)
    _stub_context(monkeypatch)
    captured: dict = {}

    async def fake_publish_history(self, **kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(EndogenousOutreach, "_publish_history", fake_publish_history)
    monkeypatch.setattr(EndogenousOutreach, "_publish_notification", lambda self, **kw: asyncio.sleep(0))

    result = asyncio.run(outreach.maybe_outreach())

    assert result["outreach"] is True
    assert captured["model"] is None


class _FakeBus:
    def __init__(self) -> None:
        self.published: list = []
        self.enabled = True

    async def publish(self, channel, envelope) -> None:
        self.published.append((channel, envelope))


def test_notification_payload_validates_against_the_real_schema() -> None:
    """Exercises HubNotificationEvent for real, not a monkeypatched stand-in.

    ``message_id`` is a UUID field but the outreach carries it around as a str,
    so a coercion mistake here would only ever surface at runtime.
    """
    from uuid import UUID, uuid4

    outreach = _outreach()
    bus = _FakeBus()
    outreach._bus = bus
    message_id = str(uuid4())
    # BaseEnvelope.correlation_id is UUID-typed; maybe_outreach always mints
    # str(uuid4()), so the fixture must match production rather than a label.
    correlation_id = str(uuid4())

    asyncio.run(
        outreach._publish_notification(
            text="the execution node has been noisy",
            session_id="sess-abc",
            correlation_id=correlation_id,
            message_id=message_id,
        )
    )

    assert len(bus.published) == 1
    channel, envelope = bus.published[0]
    assert channel == "orion:notify:in_app"
    assert envelope.kind == "notify.in_app.v1"
    payload = envelope.payload
    assert payload["body_text"] == "the execution node has been noisy"
    assert payload["event_kind"] == "hub.endogenous_outreach.v1"
    assert payload["session_id"] == "sess-abc"
    assert payload["tags"] == ["endogenous_outreach"]
    assert UUID(payload["message_id"]) == UUID(message_id)


def test_notification_failure_does_not_propagate() -> None:
    class _BrokenBus:
        async def publish(self, channel, envelope):
            raise RuntimeError("bus down")

    outreach = _outreach()
    outreach._bus = _BrokenBus()

    # Must not raise: a delivery failure cannot be allowed to kill the loop.
    asyncio.run(
        outreach._publish_notification(
            text="x", session_id="s", correlation_id="c", message_id=str(__import__("uuid").uuid4())
        )
    )


def test_busy_connection_blocks_even_without_active_turn() -> None:
    """Review finding 1: active_turn is only set by 2 of the UI's 4 modes.

    Quick / Story / Agent fall through the ws handler's general cortex path and
    never populate active_turn, so a gate reading only that key sees an idle
    socket for the whole duration of a real turn.
    """
    outreach = _outreach()
    outreach.register_connection("c1", asyncio.Queue(), {"correlation_id": None, "kind": None})
    assert outreach.status()["block_reason"] is None

    outreach.note_busy("c1")
    assert outreach.status()["block_reason"] == "turn_in_flight"

    outreach.note_idle("c1")
    assert outreach.status()["block_reason"] is None


def test_turn_starting_during_generation_drops_the_outreach(monkeypatch) -> None:
    """Review finding 2 (TOCTOU): the gate must be re-checked after the LLM call.

    Generation is a bus RPC bounded by timeout_sec (default 60s); a gate checked
    only at the top of the tick lets a turn that starts mid-generation get
    talked over.
    """
    outreach = _outreach()
    queue: asyncio.Queue = asyncio.Queue()
    outreach.register_connection("c1", queue, {"correlation_id": None, "kind": None})
    _stub_context(monkeypatch)

    async def generate_then_user_starts_typing(self, prompt, session_id, correlation_id, **_kw):
        outreach.note_busy("c1")  # Juniper hits Enter while the LLM is working
        return _with_why("something I was thinking about"), {"stub": True}

    monkeypatch.setattr(EndogenousOutreach, "_generate", generate_then_user_starts_typing)

    result = asyncio.run(outreach.maybe_outreach())

    assert result["outreach"] is False
    assert result["reason"] == "turn_in_flight_after_generation"
    assert queue.empty()
    assert outreach.status()["sent_today"] == 0


def test_force_cannot_override_the_disabled_flag(monkeypatch) -> None:
    """Review finding 3: the debug trigger endpoint is unauthenticated.

    A force= carve-out for "disabled" would mean one POST makes a feature
    documented as off-by-default emit real unsolicited chat.
    """
    outreach = _outreach(enabled=False)
    queue: asyncio.Queue = asyncio.Queue()
    outreach.register_connection("c1", queue, {"correlation_id": None, "kind": None})
    _stub_context(monkeypatch)
    _stub_generation(monkeypatch, "should never be sent")

    result = asyncio.run(outreach.maybe_outreach(force=True))

    assert result["outreach"] is False
    assert result["reason"] == "disabled"
    assert queue.empty()


def test_generation_no_longer_configures_execution_policy_or_recall(monkeypatch) -> None:
    """2026-08-19: these are no longer this module's decision to make.

    Old regression (Review findings 4 and 5 on the direct-cortex-client
    path): options["no_write"]/["use_recall"] were inert keys nobody read.
    That whole class of bug is now structurally impossible, not just fixed --
    execute_unified_turn hard-codes every unified turn's
    ContextExecPermissionV1 to read-only (every write/mutate/network/shell
    flag stays at its safe False default) and recall is controlled by
    whatever the harness governor's own turn logic decides, identically for
    outreach and real chat. Nothing here to assert about options/recall any
    more -- see execute_unified_turn's own contract
    (orion/schemas/context_exec.py::ContextExecPermissionV1) for where that
    guarantee actually lives. The one thing THIS module still configures --
    payload["no_write"] suppressing the governor's own chat-history
    persistence -- is asserted in
    test_generation_calls_the_real_unified_turn_pipeline.
    """
    outreach = _outreach()
    outreach._bus = object()

    async def fake_execute(**kwargs):
        return [_final_frame("an unprompted thought", correlation_id=kwargs["correlation_id"])]

    _stub_unified_turn(monkeypatch, fake_execute)
    _stub_context(monkeypatch)
    monkeypatch.setattr(EndogenousOutreach, "_publish_history", lambda self, **kw: asyncio.sleep(0))
    monkeypatch.setattr(EndogenousOutreach, "_publish_notification", lambda self, **kw: asyncio.sleep(0))

    assert asyncio.run(outreach.maybe_outreach())["outreach"] is True


def test_concurrent_ticks_cannot_both_send(monkeypatch) -> None:
    """Review finding 7: the loop and the debug endpoint share cooldown state.

    Counters are only bumped after _deliver, so two overlapping passes would
    each see a clean cooldown.
    """
    outreach = _outreach(min_cooldown_sec=2700.0)
    _stub_context(monkeypatch)
    released = asyncio.Event()

    async def slow_generate(self, prompt, session_id, correlation_id, **_kw):
        await released.wait()
        return _with_why("an unprompted thought"), {}

    monkeypatch.setattr(EndogenousOutreach, "_generate", slow_generate)
    monkeypatch.setattr(EndogenousOutreach, "_publish_history", lambda self, **kw: asyncio.sleep(0))
    monkeypatch.setattr(EndogenousOutreach, "_publish_notification", lambda self, **kw: asyncio.sleep(0))

    async def scenario():
        first = asyncio.create_task(outreach.maybe_outreach())
        async with asyncio.timeout(5):
            while not outreach._send_lock.locked():  # `first` awaits other reads before it takes the lock
                await asyncio.sleep(0)
        second = await outreach.maybe_outreach(force=True)
        released.set()
        return await first, second

    first_result, second_result = asyncio.run(scenario())

    assert first_result["outreach"] is True
    assert second_result["outreach"] is False
    assert second_result["reason"] == "already_sending"
    assert outreach.status()["sent_today"] == 1


def test_quiet_hours_use_configured_zone_not_the_container_clock() -> None:
    """Review finding 6: Hub's container sets no TZ, so naive local == UTC.

    18:00 UTC is 13:00 in Chicago -- inside a UTC-read 17->23 window, outside
    the same window read in Chicago.
    """
    import time as _time
    from datetime import datetime as _dt, timezone as _tz

    utc_1800 = _dt(2026, 8, 14, 18, 0, tzinfo=_tz.utc).timestamp()

    as_utc = _outreach(quiet_start_hour=17, quiet_end_hour=23, timezone_name="UTC")
    as_chicago = _outreach(quiet_start_hour=17, quiet_end_hour=23, timezone_name="America/Chicago")

    assert outreach_block_reason(as_utc._gate_inputs(now=utc_1800)) == "quiet_hours"
    assert outreach_block_reason(as_chicago._gate_inputs(now=utc_1800)) is None
    assert as_chicago.status()["timezone"] == "America/Chicago"
    assert _time  # keep the import meaningful if the assertion set changes


def test_unknown_timezone_falls_back_to_utc_loudly(caplog) -> None:
    with caplog.at_level("ERROR"):
        outreach = _outreach(timezone_name="Mars/Olympus_Mons")
    assert outreach.status()["timezone"] == "UTC"
    assert any("endogenous_outreach_bad_timezone" in r.message for r in caplog.records)


def test_daily_cap_resets_on_the_configured_zones_date_boundary() -> None:
    """The cap rolls at midnight in the configured zone, not at 00:00 UTC."""
    from datetime import datetime as _dt, timezone as _tz

    outreach = _outreach(timezone_name="America/Chicago", daily_cap=1)
    # 04:00 UTC on the 14th is still 23:00 on the 13th in Chicago.
    late_on_13th = _dt(2026, 8, 14, 4, 0, tzinfo=_tz.utc).timestamp()
    # 06:00 UTC is 01:00 on the 14th in Chicago -- a new local day.
    early_on_14th = _dt(2026, 8, 14, 6, 0, tzinfo=_tz.utc).timestamp()

    outreach._gate_inputs(now=late_on_13th)
    outreach._sent_today = 1
    assert outreach_block_reason(outreach._gate_inputs(now=late_on_13th)) == "daily_cap"

    assert outreach_block_reason(outreach._gate_inputs(now=early_on_14th)) is None
    assert outreach._sent_today == 0


@pytest.mark.parametrize(
    "raw",
    [
        # The exact string that reached Juniper's chat thread on 2026-08-14.
        "[Error: llamacpp failed: Client error '400 Bad Request' for url "
        "'http://100.121.214.30:8013/v1/chat/completions']",
        "Error: connection refused",
        "Traceback (most recent call last):\n  File ...",
        "Internal Server Error",
        "llamacpp failed: read timeout after 60s",
    ],
)
def test_error_shaped_text_is_recognised(raw) -> None:
    assert looks_like_error_text(raw) is True


@pytest.mark.parametrize(
    "raw",
    [
        "",
        # Orion's real first outreach -- must NOT be swallowed by the backstop.
        "The codebase is throwing errors I can't map yet. It's like trying to fix "
        "a machine without knowing which parts are broken.",
        "I keep hitting errors in the same place and I think that means something.",
        "There is something about the way a timeout feels from the inside.",
    ],
)
def test_real_prose_about_errors_is_not_swallowed(raw) -> None:
    assert looks_like_error_text(raw) is False


def test_turn_error_frame_is_dropped_not_shipped(monkeypatch) -> None:
    """Regression, generalized for the real pipeline (2026-08-19): a
    turn_error/turn_deferred/turn_degraded frame set (no `type=="final"`
    frame at all) must degrade to empty, never ship a partial_draft or an
    error string as if Orion had said it. Root-caused live, 2026-08-19: this
    exact class of failure (a real 400 from the LLM backend arriving as a
    frame with no clean final text) is what silently broke outreach even
    after the poll-cadence fix (PR #1727)."""
    outreach = _outreach()
    outreach._bus = object()
    queue: asyncio.Queue = asyncio.Queue()
    outreach.register_connection("c1", queue, {"correlation_id": None, "kind": None})

    async def fake_execute(**kwargs):
        return [
            {
                "type": "turn_error",
                "correlation_id": kwargs["correlation_id"],
                "phase": "harness",
                "error": "llamacpp failed: Client error '400 Bad Request'",
            }
        ]

    _stub_unified_turn(monkeypatch, fake_execute)
    _stub_context(monkeypatch)

    result = asyncio.run(outreach.maybe_outreach())

    assert result["outreach"] is False
    assert result["reason"] == "empty_generation"
    assert result["generation"]["error"] == "no_final_frame"
    assert result["generation"]["frame_type"] == "turn_error"
    assert queue.empty()
    assert outreach.status()["sent_today"] == 0


def test_context_overflow_final_frame_is_dropped(monkeypatch) -> None:
    """The real pipeline's own context_overflow detection (root-caused
    2026-08-19: the OLD direct-call path had none, only Hub's own
    looks_like_error_text() backstop) -- a `final` frame explicitly flagged
    context_overflow must still be dropped even though it has real text."""
    outreach = _outreach()
    outreach._bus = object()

    async def fake_execute(**kwargs):
        return [
            _final_frame(
                "[context window exceeded]",
                correlation_id=kwargs["correlation_id"],
                context_overflow=True,
            )
        ]

    _stub_unified_turn(monkeypatch, fake_execute)
    _stub_context(monkeypatch)

    result = asyncio.run(outreach.maybe_outreach())

    assert result["outreach"] is False
    assert result["generation"]["error"] == "context_overflow"


def test_error_shaped_text_dropped_even_in_a_final_frame(monkeypatch) -> None:
    """Backstop for an upstream that reports failure only in the prose, even
    when it arrives inside a real `type=="final"` frame."""
    outreach = _outreach()
    outreach._bus = object()
    queue: asyncio.Queue = asyncio.Queue()
    outreach.register_connection("c1", queue, {"correlation_id": None, "kind": None})

    async def fake_execute(**kwargs):
        return [
            _final_frame(
                "[Error: llamacpp failed: Client error '400 Bad Request']",
                correlation_id=kwargs["correlation_id"],
            )
        ]

    _stub_unified_turn(monkeypatch, fake_execute)
    _stub_context(monkeypatch)

    result = asyncio.run(outreach.maybe_outreach())

    assert result["outreach"] is False
    assert result["generation"]["error"] == "error_shaped_text"
    assert queue.empty()


def test_healthy_final_frame_still_sends(monkeypatch) -> None:
    """Guards the tests above: the happy path must not be over-gated."""
    outreach = _outreach()
    outreach._bus = object()
    queue: asyncio.Queue = asyncio.Queue()
    outreach.register_connection("c1", queue, {"correlation_id": None, "kind": None})

    async def fake_execute(**kwargs):
        return [
            _final_frame(
                "I keep circling the same unresolved thing.",
                correlation_id=kwargs["correlation_id"],
            )
        ]

    _stub_unified_turn(monkeypatch, fake_execute)
    _stub_context(monkeypatch)
    monkeypatch.setattr(EndogenousOutreach, "_publish_history", lambda self, **kw: asyncio.sleep(0))
    monkeypatch.setattr(EndogenousOutreach, "_publish_notification", lambda self, **kw: asyncio.sleep(0))

    result = asyncio.run(outreach.maybe_outreach())

    assert result["outreach"] is True
    assert queue.get_nowait()["llm_response"] == "I keep circling the same unresolved thing."


def test_no_tension_trigger_does_not_fire(monkeypatch) -> None:
    outreach = _outreach(trigger_evaluator=lambda: None)
    _stub_context(monkeypatch)
    _stub_generation(monkeypatch, "never")
    module_globals = _fetch_embodied_presence.__globals__
    monkeypatch.setitem(module_globals, "_fetch_current_daydream", lambda: None)

    result = asyncio.run(outreach.maybe_outreach())

    assert result["reason"] == "no_tension_trigger"


DAYDREAM = (600.0, "A brass orrery turning slowly over a dark desk, one planet missing.")


def test_novel_daydream_alone_can_fire_without_tension(monkeypatch) -> None:
    """Door policy (2026-11-10): with the prior and curiosity lanes gone, the tick's
    no-tension roll is a novel daydream (one cheap peek, reused by gather)."""
    outreach = _outreach(trigger_evaluator=lambda: None)
    gathered: list = []

    async def gather(self, session_id, daydream=None):
        gathered.append(daydream)
        return OutreachContext(curiosity_summaries=[], recent_turns=[], presence=None,
                               daydream=daydream, daydream_id=_eo_daydream_id(daydream[1]))

    monkeypatch.setattr(EndogenousOutreach, "_gather_context", gather)
    _stub_generation(monkeypatch, "I keep picturing a missing planet.")
    module_globals = _fetch_embodied_presence.__globals__
    monkeypatch.setitem(module_globals, "_fetch_current_daydream", lambda: DAYDREAM)

    result = asyncio.run(outreach.maybe_outreach())

    assert result["outreach"] is True and result["reason"] == "sent"
    assert gathered == [DAYDREAM]  # the peeked daydream, not a second read
    assert result["grounding"]["daydream_id"] == _eo_daydream_id(DAYDREAM[1])
    assert result["grounding"]["tension"] is False
    assert result["why_juniper"] == "stub reason."


def test_used_daydream_does_not_fire_and_skips_gather(monkeypatch) -> None:
    from scripts import endogenous_outreach_decisions as decisions

    outreach = _outreach(trigger_evaluator=lambda: None)

    async def gather(self, session_id, daydream=None):  # pragma: no cover - must not run
        raise AssertionError("gather ran for an already-used daydream")

    monkeypatch.setattr(EndogenousOutreach, "_gather_context", gather)
    _stub_generation(monkeypatch, "never")
    module_globals = _fetch_embodied_presence.__globals__
    monkeypatch.setitem(module_globals, "_fetch_current_daydream", lambda: DAYDREAM)
    monkeypatch.setattr(
        decisions, "fetch_recently_used_outreach_content_ids",
        lambda lookback_days=7: (set(), set(), {_eo_daydream_id(DAYDREAM[1])}),
    )

    result = asyncio.run(outreach.maybe_outreach())

    assert result["outreach"] is False and result["reason"] == "content_already_used"
    assert result["daydream_id"] == _eo_daydream_id(DAYDREAM[1])


def test_no_tension_and_no_daydream_is_no_tension_trigger(monkeypatch) -> None:
    outreach = _outreach(trigger_evaluator=lambda: None)
    _stub_context(monkeypatch, summaries=("would be ignored",))
    _stub_generation(monkeypatch, "never")
    module_globals = _fetch_embodied_presence.__globals__
    monkeypatch.setitem(module_globals, "_fetch_current_daydream", lambda: None)

    assert asyncio.run(outreach.maybe_outreach())["reason"] == "no_tension_trigger"


def test_tick_without_why_juniper_is_not_sent(monkeypatch) -> None:
    outreach = _outreach()
    q: asyncio.Queue = asyncio.Queue()
    outreach.register_connection("c1", q, {"correlation_id": None, "kind": None})
    _stub_context(monkeypatch)

    async def gen(self, prompt, session_id, correlation_id, **_kw):
        assert "Why Juniper:" in prompt  # the instruction is in the tick prompt
        return "A thought with no reason line.", {}

    monkeypatch.setattr(EndogenousOutreach, "_generate", gen)
    result = asyncio.run(outreach.maybe_outreach())
    assert (result["outreach"], result["reason"]) == (False, "no_why_juniper")
    assert q.empty()


def test_tension_alone_without_talkable_content_does_not_fire(monkeypatch) -> None:
    """A body twitch without something to talk about must not reach Juniper.
    Tension alone (no priors, no curiosity summaries, no daydream) is blocked."""
    outreach = _outreach()  # default trigger always fires
    _stub_context(monkeypatch, summaries=(), open_prior_previews=(), daydream=None)
    _stub_generation(monkeypatch, "never")
    module_globals = _fetch_embodied_presence.__globals__
    monkeypatch.setitem(module_globals, "_fetch_current_daydream", lambda: None)

    result = asyncio.run(outreach.maybe_outreach())

    assert result["outreach"] is False
    assert result["reason"] == "tension_without_content"


def test_tension_with_curiosity_content_still_fires(monkeypatch) -> None:
    """Tension + talkable content (curiosity evidence) remains a valid fire."""
    outreach = _outreach()
    _stub_context(monkeypatch, summaries=("sustained prediction error on node:x",))
    _stub_generation(monkeypatch, "Something has been sticking on the field.")
    module_globals = _fetch_embodied_presence.__globals__
    monkeypatch.setitem(module_globals, "_fetch_current_daydream", lambda: None)

    result = asyncio.run(outreach.maybe_outreach())

    assert result["outreach"] is True
    assert result["reason"] == "sent"
    assert result["grounding"]["tension"] is True
    assert result["grounding"]["curiosity_summaries"] == 1


# --------------------------------------------------------------------------
# Content novelty (unused IDs vs decision log)
# --------------------------------------------------------------------------


def test_filter_novel_pairs_drops_used_ids_keeps_empty() -> None:
    from scripts.endogenous_outreach import filter_novel_pairs

    ids, texts = filter_novel_pairs(
        ["used-a", "", "fresh-b"],
        ["preview-a", "preview-empty-id", "preview-b"],
        used={"used-a"},
    )
    assert ids == ["", "fresh-b"]
    assert texts == ["preview-empty-id", "preview-b"]


def test_filter_novel_pairs_pads_missing_ids() -> None:
    """A summary without a parallel id must not be zip-truncated away."""
    from scripts.endogenous_outreach import filter_novel_pairs

    ids, texts = filter_novel_pairs(
        [],
        ["orphan summary"],
        used={"anything"},
    )
    assert texts == ["orphan summary"]
    assert ids == [""]


def test_apply_content_novelty_strips_used_priors_and_curiosity() -> None:
    from scripts.endogenous_outreach import apply_content_novelty

    ctx = OutreachContext(
        curiosity_summaries=["old summary", "new summary"],
        curiosity_content_ids=["curiosity:old", "curiosity:new"],
        recent_turns=[],
        presence=None,
        open_prior_previews=["p-old", "p-new"],
        open_prior_ids=["prior-old", "prior-new"],
        daydream=None,
    )
    novel = apply_content_novelty(
        ctx,
        used_prior_ids={"prior-old"},
        used_curiosity_ids={"curiosity:old"},
    )
    assert novel.open_prior_ids == ["prior-new"]
    assert novel.open_prior_previews == ["p-new"]
    assert novel.curiosity_content_ids == ["curiosity:new"]
    assert novel.curiosity_summaries == ["new summary"]
    assert has_talkable_content(novel) is True


def test_apply_content_novelty_leaves_daydream_as_talkable() -> None:
    from scripts.endogenous_outreach import apply_content_novelty

    ctx = OutreachContext(
        curiosity_summaries=["old"],
        curiosity_content_ids=["curiosity:old"],
        recent_turns=[],
        presence=None,
        open_prior_previews=["p-old"],
        open_prior_ids=["prior-old"],
        daydream=(30.0, "a quiet courtyard with one lit window."),
    )
    novel = apply_content_novelty(
        ctx,
        used_prior_ids={"prior-old"},
        used_curiosity_ids={"curiosity:old"},
    )
    assert novel.open_prior_ids == []
    assert novel.curiosity_content_ids == []
    assert novel.daydream is not None
    assert has_talkable_content(novel) is True


def test_tension_with_only_used_content_is_tension_without_content(monkeypatch) -> None:
    from scripts import endogenous_outreach_decisions as decisions

    outreach = _outreach()
    _stub_context(
        monkeypatch,
        summaries=("old curiosity",),
        curiosity_content_ids=("curiosity:old",),
        open_prior_previews=(),
        daydream=None,
    )
    _stub_generation(monkeypatch, "never")
    module_globals = _fetch_embodied_presence.__globals__
    monkeypatch.setitem(module_globals, "_fetch_current_daydream", lambda: None)
    monkeypatch.setattr(
        decisions,
        "fetch_recently_used_outreach_content_ids",
        lambda lookback_days=7: (set(), {"curiosity:old"}, set()),
    )

    result = asyncio.run(outreach.maybe_outreach())

    assert result["outreach"] is False
    assert result["reason"] == "tension_without_content"


def test_trigger_evaluator_exception_degrades_to_not_firing(monkeypatch) -> None:
    """A broken trigger must not crash the tick -- the honest failure mode is
    silence, not a false positive."""

    def _broken():
        raise RuntimeError("db is down")

    outreach = _outreach(trigger_evaluator=_broken)
    _stub_context(monkeypatch)
    _stub_generation(monkeypatch, "never")
    module_globals = _fetch_embodied_presence.__globals__
    monkeypatch.setitem(module_globals, "_fetch_current_daydream", lambda: None)

    result = asyncio.run(outreach.maybe_outreach())

    assert result["reason"] == "no_tension_trigger"


def test_trigger_evaluator_does_not_block_the_event_loop(monkeypatch) -> None:
    """Regression guard: `_should_roll()` must run its (blocking, synchronous)
    evaluator off the event loop via `asyncio.to_thread`. Proven by racing a
    concurrent coroutine against a slow evaluator and confirming the
    concurrent coroutine's own mark lands BEFORE the evaluator's -- only
    possible if the evaluator actually yielded the loop instead of blocking
    it in-line, which would otherwise freeze every connected websocket and
    in-flight chat turn on Hub's single uvicorn worker for the call's
    duration."""
    import time

    marks: list[str] = []

    def _slow_evaluator():
        time.sleep(0.2)
        marks.append("evaluator_done")
        return None

    outreach = _outreach(trigger_evaluator=_slow_evaluator)
    _stub_context(monkeypatch)
    _stub_generation(monkeypatch, "never")

    async def _concurrent_marker():
        await asyncio.sleep(0.05)
        marks.append("concurrent_task_ran")

    async def run():
        await asyncio.gather(outreach.maybe_outreach(), _concurrent_marker())

    asyncio.run(run())

    assert marks == ["concurrent_task_ran", "evaluator_done"]


def test_status_does_not_report_a_stale_tension_reason_after_a_blocked_tick(monkeypatch) -> None:
    """A gate (quiet_hours/daily_cap/cooldown/turn_in_flight) blocking BEFORE
    the trigger evaluator ever runs must not leave `status()` reporting an
    earlier tick's reason as if it were still live right now."""
    outreach = _outreach()
    _stub_context(monkeypatch)
    _stub_generation(monkeypatch, "hi")

    asyncio.run(outreach.maybe_outreach())  # organic: sets a real reason
    assert outreach.status()["last_tension_reason"] is not None

    outreach.register_connection("c1", asyncio.Queue(), {"correlation_id": "live-turn", "kind": "orion"})
    asyncio.run(outreach.maybe_outreach())  # blocked by turn_in_flight before _should_roll runs

    assert outreach.status()["block_reason"] == "turn_in_flight"
    assert outreach.status()["last_tension_reason"] is None


def test_status_reports_sustained_load_pressure_alongside_deviation(monkeypatch) -> None:
    """2026-08-19: the operator-visible debug surface must carry the new
    level-aware number, not just the pre-existing deviation one -- an
    un-updated status() would silently hide half of what the trigger now
    knows (AGENTS.md §0A, "UI/debug surface")."""
    outreach = _outreach(
        trigger_evaluator=lambda: TensionTriggerReason(
            target_id="node:athena",
            run_length=9,
            peak_deviation_pressure=0.62,
            sustained_load_pressure=0.71,
            sustained_load_pressure_channel="disk_capacity_pressure",
            sustained_load_pressure_node_id="node:athena",
        )
    )
    _stub_context(monkeypatch)
    _stub_generation(monkeypatch, "hi")

    asyncio.run(outreach.maybe_outreach())

    reason = outreach.status()["last_tension_reason"]
    assert reason is not None
    assert reason["sustained_load_pressure"] == 0.71
    # 2026-09-07: the identity fields must reach the debug surface too, not
    # just the scalar -- otherwise an operator inspecting `status()` sees
    # exactly the same "somewhere... a channel" gap the prompt fix closes.
    assert reason["sustained_load_pressure_channel"] == "disk_capacity_pressure"
    assert reason["sustained_load_pressure_node_id"] == "node:athena"


def test_forced_outreach_does_not_carry_a_stale_tension_reason(monkeypatch) -> None:
    """A prior organic tick's reason must not leak into a later force=True
    (debug-endpoint) call that never re-evaluated the trigger."""
    outreach = _outreach()
    _stub_context(monkeypatch)
    _stub_generation(monkeypatch, "hi")

    asyncio.run(outreach.maybe_outreach())  # organic: sets _last_tension_reason
    assert outreach._last_tension_reason is not None

    captured: list[OutreachContext] = []

    async def fake_gather(self, session_id, daydream=None):
        ctx = OutreachContext(curiosity_summaries=["x"], recent_turns=[], presence=None,
                               tension_reason=self._last_tension_reason)
        captured.append(ctx)
        return ctx

    monkeypatch.setattr(EndogenousOutreach, "_gather_context", fake_gather)
    asyncio.run(outreach.maybe_outreach(force=True))

    assert captured[-1].tension_reason is None


def test_disabled_instance_starts_no_task() -> None:
    outreach = _outreach(enabled=False)

    async def run() -> None:
        await outreach.start(bus=None, harness_rpc_bus=None)

    asyncio.run(run())

    assert outreach.status()["running"] is False
    assert outreach.status()["block_reason"] == "disabled"


def test_start_falls_back_to_bus_when_no_harness_rpc_bus_given() -> None:
    """Mirrors websocket_handler.py's own `harness_rpc_bus=rpc_bus or bus`
    convention -- a forked RPC client is preferred (see module docstring for
    why a plain long-lived bus risks a stolen reply), but a direct/test
    caller with only `bus` must not end up with no harness bus at all."""
    outreach = _outreach(enabled=False)
    sentinel_bus = object()

    async def run() -> None:
        await outreach.start(sentinel_bus)

    asyncio.run(run())

    assert outreach._bus is sentinel_bus
    assert outreach._harness_rpc_bus is sentinel_bus


def test_start_prefers_the_forked_harness_rpc_bus_when_given() -> None:
    outreach = _outreach(enabled=False)
    sentinel_bus = object()
    sentinel_rpc_bus = object()

    async def run() -> None:
        await outreach.start(sentinel_bus, harness_rpc_bus=sentinel_rpc_bus)

    asyncio.run(run())

    assert outreach._bus is sentinel_bus
    assert outreach._harness_rpc_bus is sentinel_rpc_bus


def _env_example_value(key: str) -> str:
    """Read one KEY=value line straight out of the checked-in `.env_example`,
    without instantiating `Settings` (see `test_tick_sec_default_is_not_the_
    root_caused_300s_value`'s own comment for why that specifically doesn't
    work here). Shared by every test in this file that needs to assert
    something about the checked-in operator contract, not the runtime
    default -- those are two different files and this repo has been burned
    before by them drifting apart silently."""
    import re
    from pathlib import Path

    example = Path(__file__).resolve().parents[1] / ".env_example"
    match = re.search(rf"^{re.escape(key)}=(.+)$", example.read_text(), re.M)
    assert match, f"{key} missing from .env_example"
    return match.group(1).strip()


def test_shipped_timezone_is_a_real_iana_zone() -> None:
    """A typo in .env_example's TZ degrades silently to UTC.

    The constructor's fallback is deliberate (a bad zone must not crash Hub
    startup), which means a misspelling would quietly shift the quiet window by
    hours with only a log line to show for it. This gate turns that into a
    failing test instead.
    """
    from zoneinfo import ZoneInfo

    zone = _env_example_value("HUB_ENDOGENOUS_OUTREACH_TZ")
    ZoneInfo(zone)  # raises if the zone is not real

    # Round-trip through the real constructor: proves it did not fall back.
    outreach = _outreach(timezone_name=zone)
    assert outreach.status()["timezone"] == zone


def test_tick_sec_default_is_not_the_root_caused_300s_value() -> None:
    """Regression guard, 2026-08-19: 300s was root-caused live as the reason
    outreach had never fired -- a real qualifying run's catchable window is
    typically 0-8s, so a 300s poll essentially never observes one (0 of 9
    real episodes caught, replayed against real history). This does not
    pin the exact new value (that's a real, data-derived tuning knob an
    operator may retune from live firing-rate data, same as
    MIN_RUN_LENGTH) -- it only guards against silently drifting back to the
    specific value already proven broken."""
    import re
    from pathlib import Path

    assert float(_env_example_value("HUB_ENDOGENOUS_OUTREACH_TICK_SEC")) != 300.0

    # Source-text check, not a live `Settings()` import. Verified directly,
    # 2026-08-19: `app/settings.py`'s module-level `settings = get_settings()`
    # runs `Settings()` on the very first `from app.settings import
    # <anything>` (any name, including the `Settings` class itself -- Python
    # executes the whole module on first import regardless of which name is
    # pulled from it), and this suite has no fixture supplying the class's
    # other required env keys (CHANNEL_VOICE_*/CHANNEL_COLLAPSE_* etc.), so
    # even a bare `Settings.model_fields[...]` lookup fails before it's ever
    # reached -- reproduced live: `pydantic_core.ValidationError: 5
    # validation errors for Settings`. There is no simpler import-based
    # equivalent available in this environment; the regex is the workaround,
    # not an oversight.
    settings_src = (Path(__file__).resolve().parents[1] / "app" / "settings.py").read_text()
    settings_match = re.search(
        r'HUB_ENDOGENOUS_OUTREACH_TICK_SEC:\s*float\s*=\s*Field\(\s*default=([\d.]+)',
        settings_src,
    )
    assert settings_match, "HUB_ENDOGENOUS_OUTREACH_TICK_SEC Field default not found in settings.py"
    assert float(settings_match.group(1)) != 300.0


# --------------------------------------------------------------------------
# Durable decision log (2026-08-22) -- _record() is the one choke point
# every branch funnels through; these assert the persist hook fires with the
# right forced/tension_reason for each shape, not just the happy path.
# --------------------------------------------------------------------------


def _patch_record_decision(monkeypatch):
    import scripts.endogenous_outreach_decisions as decisions_mod

    calls: list[dict] = []

    def fake_record(result, *, tension_reason=None, forced=False):
        calls.append({"result": result, "tension_reason": tension_reason, "forced": forced})

    monkeypatch.setattr(decisions_mod, "record_decision", fake_record)
    return calls


def test_record_persists_a_blocked_decision_with_the_real_forced_flag(monkeypatch) -> None:
    """The already_sending early-return in maybe_outreach never reaches
    _outreach_once -- this is exactly the path the `_last_forced` comment on
    `maybe_outreach` calls out as needing to be set before that return."""
    outreach = _outreach()
    calls = _patch_record_decision(monkeypatch)

    async def run_both():
        async with outreach._send_lock:
            return await outreach.maybe_outreach(force=True)

    result = asyncio.run(run_both())

    assert result["reason"] == "already_sending"
    assert len(calls) == 1
    assert calls[0]["forced"] is True
    assert calls[0]["result"]["reason"] == "already_sending"


def test_record_persists_no_tension_trigger_with_no_stale_reason(monkeypatch) -> None:
    outreach = _outreach(trigger_evaluator=lambda: None)
    module_globals = _fetch_embodied_presence.__globals__
    monkeypatch.setitem(module_globals, "_fetch_current_daydream", lambda: None)
    calls = _patch_record_decision(monkeypatch)

    result = asyncio.run(outreach.maybe_outreach())

    assert result["reason"] == "no_tension_trigger"
    assert len(calls) == 1
    assert calls[0]["forced"] is False
    assert calls[0]["tension_reason"] is None


def test_record_persists_a_successful_send_with_the_real_tension_reason(monkeypatch) -> None:
    outreach = _outreach()
    _stub_context(monkeypatch)
    _stub_generation(monkeypatch, "The execution node has been noisy all afternoon.")

    async def fake_history(self, **kwargs):
        return None

    async def fake_notify(self, **kwargs):
        return None

    monkeypatch.setattr(EndogenousOutreach, "_publish_history", fake_history)
    monkeypatch.setattr(EndogenousOutreach, "_publish_notification", fake_notify)
    calls = _patch_record_decision(monkeypatch)

    result = asyncio.run(outreach.maybe_outreach())

    assert result["reason"] == "sent"
    assert len(calls) == 1
    assert calls[0]["forced"] is False
    assert calls[0]["result"]["reason"] == "sent"
    assert calls[0]["tension_reason"].target_id == "node:test"


def test_record_persists_a_forced_trigger_with_no_stale_tension_reason(monkeypatch) -> None:
    """Mirrors test_forced_outreach_does_not_carry_a_stale_tension_reason --
    the decision log must not misattribute a forced debug trigger to
    whatever the LAST organic tick's reason was."""
    outreach = _outreach()
    outreach._last_tension_reason = _always_fires()  # stale, from a prior organic tick
    _stub_context(monkeypatch, summaries=(), turns=())  # no organic grounding
    calls = _patch_record_decision(monkeypatch)

    # No curiosity/turns/tension_reason -> no_grounding_context, but the
    # important assertion is what tension_reason gets threaded through.
    result = asyncio.run(outreach.maybe_outreach(force=True))

    assert result["reason"] == "no_grounding_context"
    assert len(calls) == 1
    assert calls[0]["forced"] is True
    assert calls[0]["tension_reason"] is None


def test_decision_log_hook_failure_does_not_break_the_tick(monkeypatch) -> None:
    """A broken persist hook must not make maybe_outreach itself raise or
    change its returned result -- same best-effort contract this module's
    other side rails (_push_to_sockets, _publish_notification) already have."""
    import scripts.endogenous_outreach_decisions as decisions_mod

    def broken_record(*args, **kwargs):
        raise RuntimeError("db exploded")

    monkeypatch.setattr(decisions_mod, "record_decision", broken_record)
    outreach = _outreach(trigger_evaluator=lambda: None)

    result = asyncio.run(outreach.maybe_outreach())

    assert result["reason"] == "no_tension_trigger"


def test_concurrent_ticks_persist_their_own_forced_flag_not_each_others(monkeypatch) -> None:
    """Regression, review finding 2026-08-22: an earlier version of this
    patch stored `forced`/`tension_reason` on unlocked shared instance
    attributes (`self._last_forced`/`self._last_tension_reason`) read back
    inside `_record()`. Same interleaving as
    test_concurrent_ticks_cannot_both_send (the organic tick suspends inside
    a slow `_generate`; a forced debug call lands on the already_sending
    branch while it's suspended) -- but THAT test never checked what got
    persisted. This one does: the organic tick's own decision row must say
    forced=False and carry its OWN real tension_reason, never the forced
    call's leftover values, and vice versa."""
    outreach = _outreach(min_cooldown_sec=2700.0)
    _stub_context(monkeypatch)
    released = asyncio.Event()

    async def slow_generate(self, prompt, session_id, correlation_id, **_kw):
        await released.wait()
        return _with_why("an unprompted thought"), {}

    monkeypatch.setattr(EndogenousOutreach, "_generate", slow_generate)
    monkeypatch.setattr(EndogenousOutreach, "_publish_history", lambda self, **kw: asyncio.sleep(0))
    monkeypatch.setattr(EndogenousOutreach, "_publish_notification", lambda self, **kw: asyncio.sleep(0))
    calls = _patch_record_decision(monkeypatch)

    async def scenario():
        first = asyncio.create_task(outreach.maybe_outreach())  # organic, force=False
        await asyncio.sleep(0)  # let `first` reach slow_generate, past _should_roll()
        second = await outreach.maybe_outreach(force=True)  # hits already_sending
        released.set()
        return await first, second

    first_result, second_result = asyncio.run(scenario())

    assert first_result["outreach"] is True
    assert second_result["reason"] == "already_sending"
    assert len(calls) == 2

    # Order of _record() calls: the forced already_sending call returns
    # immediately (never awaits), the organic call's _record only runs after
    # `released.set()` lets slow_generate return -- so calls[0] is the forced
    # one, calls[1] is the organic "sent" one.
    forced_call, organic_call = calls[0], calls[1]
    assert forced_call["result"]["reason"] == "already_sending"
    assert forced_call["forced"] is True
    assert forced_call["tension_reason"] is None

    assert organic_call["result"]["reason"] == "sent"
    assert organic_call["forced"] is False  # not clobbered by the forced call's True
    assert organic_call["tension_reason"] is not None
    assert organic_call["tension_reason"].target_id == "node:test"


# ---------------------------------------------------------------------------
# offer_message: delivering a message ANOTHER loop composed
#
# The curiosity loop uses this when Orion, inside an investigation turn,
# decides a finding is worth saying unprompted. The property under test
# throughout is that composing text elsewhere buys no exemption from anything
# here -- the gates protect Juniper, not this module.
# ---------------------------------------------------------------------------


def _delivered(outreach) -> list:
    queue: asyncio.Queue = asyncio.Queue()
    outreach.register_connection("c1", queue, None)
    return queue


def _offer(outreach, text="something I found", tag="curiosity_outreach"):
    return asyncio.run(
        outreach.offer_message(text=text, correlation_id="corr-1", tag=tag)
    )


def test_offer_message_delivers_through_the_normal_rails(monkeypatch) -> None:
    outreach = _outreach()
    queue = _delivered(outreach)
    sent: list = []
    monkeypatch.setattr(
        EndogenousOutreach, "_publish_history",
        lambda self, **kw: sent.append(kw) or asyncio.sleep(0),
    )
    monkeypatch.setattr(
        EndogenousOutreach, "_publish_notification",
        lambda self, **kw: asyncio.sleep(0),
    )
    result = _offer(outreach)
    assert result["outreach"] is True and result["reason"] == "sent"
    assert queue.get_nowait()["llm_response"] == "something I found"
    assert sent[0]["source_tag"] == "curiosity_outreach"


def test_offer_message_can_deliver_into_a_chosen_thread_with_every_gate_still_on(monkeypatch) -> None:
    """Intentions Prime takes on (2026-11-13): the carry turn's reply answers in the thread where the promise
    was made, not the newest socket's session. The gates are the same: quiet hours still block it."""
    outreach = _outreach()
    _delivered(outreach)
    sent: list = []
    monkeypatch.setattr(EndogenousOutreach, "_publish_history", lambda self, **kw: sent.append(kw) or asyncio.sleep(0))
    monkeypatch.setattr(EndogenousOutreach, "_publish_notification", lambda self, **kw: asyncio.sleep(0))
    result = asyncio.run(outreach.offer_message(text="I browsed the PRs", correlation_id="corr-2",
                                                tag="intention_carry", session_id="thread-9c91"))
    assert result["outreach"] is True and result["session_id"] == "thread-9c91"
    assert sent[0]["session_id"] == "thread-9c91"
    quiet = _outreach(quiet_start_hour=0, quiet_end_hour=24)
    blocked = asyncio.run(quiet.offer_message(text="I browsed the PRs", correlation_id="corr-3",
                                              tag="intention_carry", session_id="thread-9c91"))
    assert blocked["outreach"] is False and blocked["reason"] == "quiet_hours"


def test_record_in_thread_writes_history_only(monkeypatch) -> None:
    import sys
    import types

    outreach = _outreach()
    queue = _delivered(outreach)
    captured: list = []

    async def fake_publish(bus, envelopes):
        captured.extend(envelopes)

    fake = types.ModuleType("scripts.chat_history")
    fake.publish_chat_history = fake_publish
    fake.build_chat_history_envelope = lambda **kw: types.SimpleNamespace(payload=kw)
    monkeypatch.setitem(sys.modules, "scripts.chat_history", fake)
    outreach._bus = types.SimpleNamespace(enabled=True)
    ok = asyncio.run(outreach.record_in_thread(text="the reply", session_id="thread-9c91", correlation_id="corr-4",
                                               source_tag="intention_carry", meta={"concern_id": "abc"}))
    [env] = captured
    assert ok is True and env.payload["session_id"] == "thread-9c91" and env.payload["content"] == "the reply"
    assert env.payload["client_meta"] == {"unsolicited": True, "source": "intention_carry", "delivered_live": False,
                                          "concern_id": "abc"}
    assert queue.empty()                       # no socket push
    outreach._bus = None
    assert asyncio.run(outreach.record_in_thread(text="x", session_id="s", correlation_id="c",
                                                 source_tag="intention_carry")) is False


def test_a_curiosity_message_is_still_tagged_as_outreach(monkeypatch) -> None:
    """One tag finds every unsolicited message however it was produced; the
    source tag is ADDITIVE so it can also be traced to its investigation."""
    outreach = _outreach()
    _delivered(outreach)
    import sys
    import types

    captured: dict = {}

    async def fake_publish(bus, envelopes):
        captured["tags"] = envelopes[0].payload.get("tags")

    # A FAKE MODULE, not an import of the real one: `scripts.chat_history`
    # constructs the real Hub `Settings` at import time, which needs the whole
    # CHANNEL_* env surface. Same reasoning (and same mechanism) this suite
    # already uses for `scripts.settings` and `scripts.pg_engine`.
    fake = types.ModuleType("scripts.chat_history")
    fake.publish_chat_history = fake_publish
    fake.build_chat_history_envelope = lambda **kw: types.SimpleNamespace(payload=kw)
    monkeypatch.setitem(sys.modules, "scripts.chat_history", fake)
    monkeypatch.setattr(
        EndogenousOutreach, "_publish_notification",
        lambda self, **kw: asyncio.sleep(0),
    )
    _offer(outreach)
    assert captured["tags"] == ["endogenous_outreach", "curiosity_outreach"]


def test_offer_message_meta_lands_in_every_decision_row(monkeypatch) -> None:
    """`meta` (run_id, line) is copied into the row for EVERY exit of
    offer_message, sent or not, and every row carries the correlation id --
    the run story joins on either without recomputing the uuid5."""
    meta = {"run_id": "run-1", "line": "investigate"}
    # sent
    outreach = _outreach()
    _delivered(outreach)
    monkeypatch.setattr(
        EndogenousOutreach, "_publish_history", lambda self, **kw: asyncio.sleep(0)
    )
    monkeypatch.setattr(
        EndogenousOutreach, "_publish_notification", lambda self, **kw: asyncio.sleep(0)
    )
    calls = _patch_record_decision(monkeypatch)
    result = asyncio.run(
        outreach.offer_message(text="found it", correlation_id="corr-1", tag="curiosity_outreach", meta=meta)
    )
    assert result["reason"] == "sent"
    assert calls[-1]["result"]["run_id"] == "run-1"
    assert calls[-1]["result"]["line"] == "investigate"
    assert calls[-1]["result"]["correlation_id"] == "corr-1"
    # gated
    gated = _outreach(daily_cap=0)
    result = asyncio.run(
        gated.offer_message(text="found it", correlation_id="corr-2", tag="curiosity_outreach", meta=meta)
    )
    assert result["reason"] == "daily_cap"
    assert calls[-1]["result"]["run_id"] == "run-1"
    assert calls[-1]["result"]["correlation_id"] == "corr-2"
    # orion passed / empty
    for text, reason in (("PASS", "orion_passed"), ("   ", "empty_generation")):
        result = asyncio.run(
            _outreach().offer_message(text=text, correlation_id="corr-3", tag="curiosity_outreach", meta=meta)
        )
        assert result["reason"] == reason
        assert calls[-1]["result"]["run_id"] == "run-1"
        assert calls[-1]["result"]["correlation_id"] == "corr-3"


def test_offer_message_meta_cannot_override_core_keys(monkeypatch) -> None:
    calls = _patch_record_decision(monkeypatch)
    result = asyncio.run(
        _outreach(daily_cap=0).offer_message(
            text="x", correlation_id="corr-real", tag="curiosity_outreach",
            meta={"reason": "sent", "outreach": True, "correlation_id": "corr-fake", "source": "other"},
        )
    )
    assert result["outreach"] is False and result["reason"] == "daily_cap"
    assert result["source"] == "curiosity_outreach"
    assert calls[-1]["result"]["correlation_id"] == "corr-real"


def test_record_blocked_goes_through_the_single_writer(monkeypatch) -> None:
    """The pre-check block the curiosity loop used to only log. Same
    `_record`, same table, same `source` key, so one outreach history."""
    outreach = _outreach()
    calls = _patch_record_decision(monkeypatch)
    row = outreach.record_blocked(
        "quiet_hours",
        correlation_id="corr-q",
        source="curiosity_outreach",
        extra={"run_id": "run-q", "line": "self_inquiry", "reason": "ignored"},
    )
    assert row["outreach"] is False and row["reason"] == "quiet_hours"
    assert row["source"] == "curiosity_outreach"
    assert row["correlation_id"] == "corr-q"
    assert row["run_id"] == "run-q" and row["line"] == "self_inquiry"
    assert "at" in row
    assert calls[-1]["result"]["reason"] == "quiet_hours"
    assert calls[-1]["forced"] is False
    # The endogenous loop's own last result is untouched by another loop's
    # pre-check block -- the status endpoint keeps describing THIS loop.
    assert outreach.status()["last_result"] == {}


def test_history_row_client_meta_carries_the_source_tag(monkeypatch) -> None:
    """`tags` is not a chat_history_log column; the row's client_meta is the
    only place a reader of that table learns which loop spoke. The reply
    stamp copies it into `in_reply_to_source`."""
    outreach = _outreach()
    _delivered(outreach)
    import sys
    import types

    captured: dict = {}

    async def fake_publish(bus, envelopes):
        captured["client_meta"] = envelopes[0].payload.get("client_meta")

    fake = types.ModuleType("scripts.chat_history")
    fake.publish_chat_history = fake_publish
    fake.build_chat_history_envelope = lambda **kw: types.SimpleNamespace(payload=kw)
    monkeypatch.setitem(sys.modules, "scripts.chat_history", fake)
    monkeypatch.setattr(
        EndogenousOutreach, "_publish_notification", lambda self, **kw: asyncio.sleep(0)
    )
    _offer(outreach)
    assert captured["client_meta"] == {"unsolicited": True, "source": "curiosity_outreach"}


@pytest.mark.parametrize(
    "kwargs,expected",
    [
        (dict(enabled=False), "disabled"),
        (dict(quiet_start_hour=0, quiet_end_hour=24), "quiet_hours"),
        (dict(daily_cap=0), "daily_cap"),
    ],
)
def test_every_gate_still_applies_to_a_message_composed_elsewhere(
    monkeypatch, kwargs, expected
) -> None:
    outreach = _outreach(**kwargs)
    queue = _delivered(outreach)
    result = _offer(outreach)
    assert result["outreach"] is False and result["reason"] == expected
    assert queue.empty()


def test_a_turn_in_flight_blocks_a_curiosity_message_too() -> None:
    outreach = _outreach()
    queue: asyncio.Queue = asyncio.Queue()
    outreach.register_connection(
        "c1", queue, {"correlation_id": "live-turn", "kind": "orion"}
    )
    result = _offer(outreach)
    assert result["reason"] == "turn_in_flight"


def test_the_daily_cap_is_shared_because_the_interruption_is_the_same(
    monkeypatch,
) -> None:
    """Background endogenous sends still share one daily budget with each other.

    (Door-A curiosity offers use skip_schedule_gates and are covered by a
    separate test -- they do not consume this counter.)
    """
    outreach = _outreach(daily_cap=1, min_cooldown_sec=0.0)
    _delivered(outreach)
    _stub_sent_count(monkeypatch, 0)
    monkeypatch.setattr(
        EndogenousOutreach, "_publish_history", lambda self, **kw: asyncio.sleep(0)
    )
    monkeypatch.setattr(
        EndogenousOutreach, "_publish_notification", lambda self, **kw: asyncio.sleep(0)
    )
    # Non-Door-A delivery eats the shared budget.
    assert _offer(outreach, tag="endogenous_outreach")["outreach"] is True
    assert _offer(outreach, tag="endogenous_outreach")["reason"] == "daily_cap"


def test_door_a_skips_quiet_hours_but_counts_on_the_one_daily_cap(
    monkeypatch,
) -> None:
    """Juniper 2026-09-22: a finished curiosity run that asked to share is not
    held for the clock. One attention budget (2026-11-10): its send counts on
    the daily cap, and a full cap refuses it like every other door."""
    outreach = _outreach(
        daily_cap=6,
        quiet_start_hour=0,
        quiet_end_hour=24,
        min_cooldown_sec=10_000.0,
    )
    _delivered(outreach)
    _stub_sent_count(monkeypatch, 0)
    monkeypatch.setattr(
        EndogenousOutreach, "_publish_history", lambda self, **kw: asyncio.sleep(0)
    )
    monkeypatch.setattr(
        EndogenousOutreach, "_publish_notification", lambda self, **kw: asyncio.sleep(0)
    )
    assert outreach.blocked_reason(skip_schedule_gates=True) is None
    assert outreach.blocked_reason() in {"quiet_hours", "cooldown"}
    before = outreach._sent_today
    result = asyncio.run(
        outreach.offer_message(
            text="worth saying after a real run",
            correlation_id="corr-door-a",
            tag="curiosity_outreach",
            skip_schedule_gates=True,
        )
    )
    assert result["outreach"] is True and result["reason"] == "sent"
    assert outreach._sent_today == before + 1, "Door-A counts on the one daily cap"
    outreach._sent_today = 6
    assert outreach.blocked_reason(skip_schedule_gates=True) == "daily_cap"
    full = asyncio.run(
        outreach.offer_message(
            text="another one", correlation_id="corr-door-a-2", tag="curiosity_outreach",
            skip_schedule_gates=True,
        )
    )
    assert full["outreach"] is False and full["reason"] == "daily_cap"


def test_empty_text_is_never_shipped() -> None:
    outreach = _outreach()
    queue = _delivered(outreach)
    assert _offer(outreach, text="   ")["reason"] == "empty_generation"
    assert queue.empty()


def test_orion_deciding_not_to_send_is_a_real_answer() -> None:
    """The composition prompt explicitly offers this, so it must not be
    delivered as a message that literally says "pass"."""
    outreach = _outreach()
    queue = _delivered(outreach)
    assert _offer(outreach, text="pass")["reason"] == "orion_passed"
    assert queue.empty()


def test_blocked_reason_lets_a_caller_skip_composing_a_whole_turn() -> None:
    assert _outreach().blocked_reason() is None
    assert _outreach(enabled=False).blocked_reason() == "disabled"
    assert (
        _outreach(quiet_start_hour=0, quiet_end_hour=24).blocked_reason()
        == "quiet_hours"
    )


# --------------------------------------------------------------------------
# offer_message: closed-vocabulary grounding guard (2026-09-08 follow-up)
#
# `_outreach_once` (the periodic tick) has run this guard since the original
# incident. `offer_message` is the SECOND, independent door to Juniper's
# inbox -- the curiosity loop composes its own text via its own separate LLM
# call and hands the finished string straight here, never touching
# `_generate()`/`build_outreach_prompt` at all. Before this patch nothing
# checked it.
# --------------------------------------------------------------------------


def test_offer_message_blocks_a_named_ungrounded_signal(monkeypatch) -> None:
    """A curiosity finding that names a real, registered signal
    (`harness_closure`) as current fact, with nothing grounding it this tick,
    must not reach any delivery rail -- the exact failure shape the original
    incident closed for `_generate()`, now closed for this door too."""
    outreach = _outreach(trigger_evaluator=lambda: None)  # nothing grounded
    queue = _delivered(outreach)

    result = _offer(
        outreach,
        text="I keep noticing something in harness_closure's prediction error.",
    )

    assert result["outreach"] is False
    assert result["reason"] == "named_ungrounded_signal"
    assert result["offending_terms"] == ["harness_closure"]
    assert queue.empty()


def test_offer_message_sends_a_grounded_signal_name_normally(monkeypatch) -> None:
    """The counterpart to the block test above: a real signal name that IS
    this tick's grounded fact must ship exactly like any other successful
    curiosity message."""
    real_reason = TensionTriggerReason(
        target_id="node:athena",
        run_length=9,
        peak_deviation_pressure=0.62,
        sustained_load_pressure=0.71,
        sustained_load_pressure_channel="disk_capacity_pressure",
        sustained_load_pressure_node_id="node:athena",
    )
    outreach = _outreach(trigger_evaluator=lambda: real_reason)
    queue = _delivered(outreach)
    monkeypatch.setattr(EndogenousOutreach, "_publish_history", lambda self, **kw: asyncio.sleep(0))
    monkeypatch.setattr(EndogenousOutreach, "_publish_notification", lambda self, **kw: asyncio.sleep(0))

    result = _offer(
        outreach,
        text="`disk_capacity_pressure` on `node:athena` has been high all day.",
    )

    assert result["outreach"] is True and result["reason"] == "sent"
    assert (
        queue.get_nowait()["llm_response"]
        == "`disk_capacity_pressure` on `node:athena` has been high all day."
    )


def test_offer_message_plain_finding_has_no_false_positive(monkeypatch) -> None:
    """An ordinary, non-technical finding must not trip the guard just for
    existing -- only compound, registered signal names do."""
    outreach = _outreach()
    queue = _delivered(outreach)
    monkeypatch.setattr(EndogenousOutreach, "_publish_history", lambda self, **kw: asyncio.sleep(0))
    monkeypatch.setattr(EndogenousOutreach, "_publish_notification", lambda self, **kw: asyncio.sleep(0))

    text = "I noticed we haven't talked about the garden in a while."
    result = _offer(outreach, text=text)

    assert result["outreach"] is True and result["reason"] == "sent"
    assert queue.get_nowait()["llm_response"] == text


def test_offer_message_grounds_against_a_fresh_read_not_the_cached_field(
    monkeypatch,
) -> None:
    """`self._last_tension_reason` belongs to `_should_roll()`'s periodic
    tick and can be minutes stale by the time an arbitrary curiosity
    investigation calls `offer_message` -- it must not be what grounds this
    check. Here the STALE cached field would ground `node:athena` (so a
    buggy "read the cached field" implementation would ship the message),
    but the FRESH evaluator call returns a different, unrelated reason that
    grounds nothing about athena -- the correct implementation must block."""
    stale_reason = TensionTriggerReason(
        target_id="node:athena", run_length=9, peak_deviation_pressure=0.62
    )
    fresh_reason = TensionTriggerReason(
        target_id="node:circe", run_length=3, peak_deviation_pressure=0.10
    )
    calls = {"n": 0}

    def fresh_evaluator():
        calls["n"] += 1
        return fresh_reason

    outreach = _outreach(trigger_evaluator=fresh_evaluator)
    # Simulates a stale value left by an earlier, unrelated periodic tick --
    # never set by this test's own call to offer_message.
    outreach._last_tension_reason = stale_reason
    queue = _delivered(outreach)

    result = _offer(outreach, text="node:athena has been under load again.")

    assert calls["n"] == 1, "offer_message must fetch a fresh trigger read"
    assert result["outreach"] is False
    assert result["reason"] == "named_ungrounded_signal"
    assert result["offending_terms"] == ["node:athena"]
    assert queue.empty()
    # The stale field itself must be left alone -- offer_message's fresh
    # fetch is a local read, not a `_should_roll()`-style field write.
    assert outreach._last_tension_reason is stale_reason


# --------------------------------------------------------------------------
# Reverie daydream (visual-chain caption)
# --------------------------------------------------------------------------


def test_daydream_alone_makes_context_non_empty() -> None:
    """Inverted 2026-11-10 (door policy). It used to be the rule that having been daydreaming
    is never on its own a reason to speak. With the investigate-line lanes (non-self priors,
    substrate curiosity candidates) and Orion's own unsolicited turns removed from the tick,
    the daydream is the tick's own material, and ``has_talkable_content`` already counted it
    as a topic. A daydream alone now builds a prompt; novelty (``daydream_id``) and the
    Why Juniper line still decide whether anything is sent."""
    ctx = OutreachContext(
        curiosity_summaries=[],
        recent_turns=[],
        presence=None,
        daydream=(120.0, "an ancient Roman aqueduct, its arches marching across a dry valley."),
    )
    assert ctx.is_empty() is False
    prompt = build_outreach_prompt(ctx)
    assert "Roman aqueduct" in prompt and "Why Juniper:" in prompt


def test_grounding_summary_reports_each_lane() -> None:
    """Hand-computed against a context with every lane populated."""
    ctx = OutreachContext(
        curiosity_summaries=["a", "b"],
        curiosity_content_ids=["sig-a", "sig-b"],
        recent_turns=[("Juniper", "hi"), ("Orion", "hello")],
        presence={"health": "idle"},
        daydream=(1234.56, "a celestial map of the solar system on concentric rings."),
        embodied_presence={"state": "present", "since_sec": 120.0},
        open_prior_previews=["[confidence=0.80, never tested] claim"],
        open_prior_ids=["prior-xyz"],
    )
    assert grounding_summary(ctx) == {
        "daydream": True,
        "daydream_age_sec": 1235,
        "daydream_id": None,
        "curiosity_summaries": 2,
        "curiosity_content_ids": ["sig-a", "sig-b"],
        "recent_turns": 2,
        "tension": False,
        "chat_presence": True,
        "situation": False,
        "situation_status": None,
        "embodied_presence": True,
        "priors_count": 1,
        "prior_ids": ["prior-xyz"],
        "personality_cue": False,
        "personality_cue_ids": [],
        "personality_cue_skip": None,
    }


def test_grounding_summary_on_an_empty_context() -> None:
    summary = grounding_summary(OutreachContext(curiosity_summaries=[], recent_turns=[], presence=None))
    assert summary["daydream"] is False
    assert summary["daydream_age_sec"] is None
    assert summary["curiosity_summaries"] == 0
    assert summary["curiosity_content_ids"] == []
    assert summary["prior_ids"] == []
    assert summary["embodied_presence"] is False


def test_grounding_summary_records_no_caption_text() -> None:
    """Booleans, counts, and IDs only. The caption must not be copied into a
    second store with its own retention -- the lane's stated privacy boundary
    is that it reads exactly one `chain_json` key and no seed material."""
    caption = "a wholly distinctive celestial map of the solar system on rings."
    ctx = OutreachContext(
        curiosity_summaries=["a uniquely worded curiosity evidence summary"],
        curiosity_content_ids=["curiosity:source:repair_pressure|node:x"],
        recent_turns=[("Juniper", "a uniquely worded chat turn")],
        presence=None,
        daydream=(60.0, caption),
        open_prior_previews=["[confidence=0.50, never tested] a uniquely worded prior claim"],
        open_prior_ids=["prior-deadbeef"],
    )
    serialized = repr(grounding_summary(ctx))
    assert caption not in serialized
    assert "celestial" not in serialized
    assert "curiosity evidence" not in serialized
    assert "chat turn" not in serialized
    assert "uniquely worded prior" not in serialized
    # IDs are allowed — they are the ledger surface.
    assert "curiosity:source:repair_pressure|node:x" in serialized
    assert "prior-deadbeef" in serialized


def test_grounding_summary_ids_align_with_counts() -> None:
    """Identity lists are the durable form of the count fields."""
    ctx = OutreachContext(
        curiosity_summaries=["one", "two"],
        curiosity_content_ids=["s1", "s2"],
        recent_turns=[],
        presence=None,
        open_prior_previews=["p-a", "p-b", "p-c"],
        open_prior_ids=["id-a", "id-b", "id-c"],
    )
    summary = grounding_summary(ctx)
    assert summary["curiosity_summaries"] == len(summary["curiosity_content_ids"])
    assert summary["priors_count"] == len(summary["prior_ids"])
    assert summary["curiosity_content_ids"] == ["s1", "s2"]
    assert summary["prior_ids"] == ["id-a", "id-b", "id-c"]


def test_a_completed_cycle_records_which_lanes_it_saw(monkeypatch) -> None:
    """The whole point: after the fact, "did that outreach actually see a
    daydream?" must be answerable from the decision log alone."""
    outreach = _outreach()
    _stub_context(monkeypatch, summaries=("one", "two"), turns=(("Juniper", "hi"),))
    _stub_generation(monkeypatch, "PASS")

    result = asyncio.run(outreach.maybe_outreach())

    assert result["grounding"] == {
        "daydream": False,
        "daydream_age_sec": None,
        "daydream_id": None,
        "curiosity_summaries": 2,
        "curiosity_content_ids": ["", ""],
        "recent_turns": 1,
        "tension": True,
        "chat_presence": False,
        "situation": False,
        "situation_status": None,
        "embodied_presence": False,
        "priors_count": 0,
        "prior_ids": [],
        "personality_cue": False,
        "personality_cue_ids": [],
        "personality_cue_skip": None,
    }


# --------------------------------------------------------------------------
# Daily cap survives a restart
# --------------------------------------------------------------------------


def _stub_sent_count(monkeypatch, value, *, calls=None):
    """Patch the module `_recover_sent_today` imports from, not a local name."""
    import scripts.endogenous_outreach_decisions as decisions

    def fake_count(local_date, tz_name):
        if calls is not None:
            calls.append((local_date, tz_name))
        return value

    monkeypatch.setattr(decisions, "count_sent_on", fake_count)


def test_a_restart_does_not_hand_orion_a_fresh_daily_cap(monkeypatch) -> None:
    """The live bug, 2026-08-28: 4 sends by 12:29 MDT, `daily_cap` blocking at
    20:12, then a 5th send at 20:54 -- four minutes after a deploy restart,
    with no day rollover. `_sent_today` is in-process and was initialised to 0,
    so every restart reset the cap. This repo deploys several times a day."""
    outreach = _outreach(daily_cap=4)
    _stub_context(monkeypatch)
    _stub_generation(monkeypatch, "an unprompted thought")
    _stub_sent_count(monkeypatch, 4)

    result = asyncio.run(outreach.maybe_outreach())

    assert result["reason"] == "daily_cap", (
        "a restarted process re-sent against an already-exhausted daily cap"
    )
    assert result["outreach"] is False


def test_the_recovered_count_leaves_room_when_it_is_under_the_cap(monkeypatch) -> None:
    """The gate must not simply always block -- recovering 1-of-4 still sends."""
    outreach = _outreach(daily_cap=4)
    _stub_context(monkeypatch)
    _stub_generation(monkeypatch, "an unprompted thought")
    _stub_sent_count(monkeypatch, 1)
    monkeypatch.setattr(EndogenousOutreach, "_publish_history", lambda self, **kw: asyncio.sleep(0))
    monkeypatch.setattr(EndogenousOutreach, "_publish_notification", lambda self, **kw: asyncio.sleep(0))

    result = asyncio.run(outreach.maybe_outreach())

    assert result["outreach"] is True
    assert outreach.status()["sent_today"] == 2, "the recovered count must be the base, not 0"


def test_recovery_is_read_once_then_cached(monkeypatch) -> None:
    """It runs on every decision, so it must not re-query the decision log on
    every 10s tick for the life of the process."""
    calls: list = []
    outreach = _outreach(daily_cap=4)
    _stub_context(monkeypatch)
    _stub_generation(monkeypatch, "PASS")
    _stub_sent_count(monkeypatch, 0, calls=calls)

    asyncio.run(outreach.maybe_outreach())
    asyncio.run(outreach.maybe_outreach())
    asyncio.run(outreach.maybe_outreach())

    assert len(calls) == 1, f"decision log re-read {len(calls)} times"


def test_a_failed_recovery_retries_on_the_next_tick(monkeypatch) -> None:
    """A database briefly unavailable at boot must self-heal, not leave the
    count wrong for the rest of the day. `None` means unknown, never zero."""
    calls: list = []
    outreach = _outreach(daily_cap=4)
    _stub_context(monkeypatch)
    _stub_generation(monkeypatch, "PASS")
    _stub_sent_count(monkeypatch, None, calls=calls)

    asyncio.run(outreach.maybe_outreach())
    assert len(calls) == 1
    assert outreach.status()["sent_today"] == 0, "a failed read must not invent a count"

    _stub_sent_count(monkeypatch, 4, calls=calls)
    result = asyncio.run(outreach.maybe_outreach())

    assert len(calls) == 2, "a failed recovery was never retried"
    assert result["reason"] == "daily_cap"


def test_recovery_buckets_the_day_in_orions_configured_zone(monkeypatch) -> None:
    """Postgres must bucket the local day the same way the gate does. An
    earlier version of this test used an INVALID zone to prove `str(self._tz)`
    differs from `self.timezone_name` -- it does not, `__init__` reassigns the
    latter to UTC on that same path, so the test passed against a hardcoded
    "UTC" and guarded nothing."""
    calls: list = []
    outreach = _outreach(daily_cap=4, timezone_name="America/Denver")
    _stub_context(monkeypatch)
    _stub_generation(monkeypatch, "PASS")
    _stub_sent_count(monkeypatch, 0, calls=calls)

    asyncio.run(outreach.maybe_outreach())

    assert calls[0][1] == "America/Denver", f"queried Postgres with {calls[0][1]!r}"
    from datetime import datetime as _dtc
    from zoneinfo import ZoneInfo as _zi

    assert calls[0][0] == _dtc.now(_zi("America/Denver")).date().isoformat()


def test_a_day_rollover_zeroes_the_counter(monkeypatch) -> None:
    """A day ROLLOVER genuinely means zero sends so far, unlike process start.
    Asserted through the GATE, not by reading `_sent_today` straight after the
    call that unconditionally sets it -- that assertion cannot fail."""
    outreach = _outreach(daily_cap=4)
    _stub_context(monkeypatch)
    _stub_generation(monkeypatch, "PASS")
    _stub_sent_count(monkeypatch, 4)

    assert asyncio.run(outreach.maybe_outreach())["reason"] == "daily_cap"

    from datetime import date as _date

    outreach._counter_day = _date(2000, 1, 1)  # pretend the last tick was long ago
    result = asyncio.run(outreach.maybe_outreach())

    assert result["reason"] != "daily_cap", "a new day did not clear the cap"


def test_offer_message_on_a_fresh_process_respects_the_cap(monkeypatch) -> None:
    """Non-Door-A `offer_message` (no skip_schedule_gates) still recovers and
    respects the daily cap. Door-A uses skip_schedule_gates=True (see
    `test_door_a_skips_quiet_hours_and_daily_cap_and_does_not_burn_the_cap`).
    """
    outreach = _outreach(daily_cap=4, min_cooldown_sec=0.0)
    _stub_sent_count(monkeypatch, 4)
    monkeypatch.setattr(EndogenousOutreach, "_publish_history", lambda self, **kw: asyncio.sleep(0))
    monkeypatch.setattr(EndogenousOutreach, "_publish_notification", lambda self, **kw: asyncio.sleep(0))

    result = asyncio.run(
        outreach.offer_message(text="a curiosity finding", correlation_id="c-1", tag="curiosity")
    )

    assert result["outreach"] is False, "offer_message delivered past an exhausted cap"
    assert result["reason"] == "daily_cap"


def test_a_send_during_recovery_is_not_discarded(monkeypatch) -> None:
    """Recovery reads the count, awaits a thread hop, then writes. A send that
    lands inside that window would be lost by an absolute assignment -- and a
    lost increment hands back exactly the extra interruption this fixes. The
    debug trigger (unauthenticated) can race the tick this way."""
    import scripts.endogenous_outreach_decisions as decisions

    outreach = _outreach(daily_cap=4, min_cooldown_sec=0.0)
    monkeypatch.setattr(EndogenousOutreach, "_publish_history", lambda self, **kw: asyncio.sleep(0))
    monkeypatch.setattr(EndogenousOutreach, "_publish_notification", lambda self, **kw: asyncio.sleep(0))

    def slow_count(local_date, tz_name):
        # Runs on the worker thread while the loop is free: simulate a send
        # landing mid-query by bumping the counter the way _deliver does.
        outreach._sent_today += 1
        return 3

    monkeypatch.setattr(decisions, "count_sent_on", slow_count)

    asyncio.run(outreach._recover_sent_today())

    assert outreach._sent_today == 4, (
        f"recovery discarded a concurrent send: {outreach._sent_today} != 4"
    )


def test_recovery_failures_are_visible_in_status(monkeypatch) -> None:
    """A recovery that fails forever (missing migration, decision log off)
    leaves the cap unenforced while Postgres is otherwise healthy. A warning
    line is not an inspectable runtime fact; status() backs the debug
    endpoint."""
    outreach = _outreach(daily_cap=4)
    _stub_context(monkeypatch)
    _stub_generation(monkeypatch, "PASS")
    _stub_sent_count(monkeypatch, None)

    asyncio.run(outreach.maybe_outreach())
    asyncio.run(outreach.maybe_outreach())

    assert outreach.status()["sent_today_recovered"] is False
    assert outreach.status()["sent_today_recovery_failures"] == 2


def test_the_reader_and_writer_agree_on_the_decision_log_flag(monkeypatch) -> None:
    """With the log switched off the table stops receiving rows while the read
    still succeeds. Returning 0 there would mark the count recovered at zero
    and leave the cap unenforced for the rest of the day -- the original bug,
    reachable by flipping one env key.

    Asserts the engine is never CONSULTED, not merely that the result is None:
    with no Postgres in the test environment `count_sent_on` returns None
    either way, so a result-only assertion passes against the bug."""
    import scripts.pg_engine as pg_engine
    from scripts.endogenous_outreach_decisions import count_sent_on, decision_log_enabled

    consulted: list = []

    def tripwire():
        consulted.append(True)
        raise AssertionError("read the decision log while it was switched off")

    monkeypatch.setattr(pg_engine, "get_engine", tripwire)

    monkeypatch.setenv("HUB_ENDOGENOUS_OUTREACH_DECISION_LOG_ENABLED", "false")
    assert decision_log_enabled() is False
    assert count_sent_on("2026-08-28", "America/Denver") is None
    assert not consulted, "the flag did not short-circuit before the engine"

    # ...and with the flag ON the engine IS consulted, so the check above is
    # not passing merely because nothing ever reaches it.
    monkeypatch.setenv("HUB_ENDOGENOUS_OUTREACH_DECISION_LOG_ENABLED", "true")
    assert count_sent_on("2026-08-28", "America/Denver") is None
    assert consulted, "the reader never reached the engine even with the log on"


# --- recall retrieval design phase 3 (PR #2423 review): outreach's search text ---


def test_outreach_retrieval_query_is_the_talkable_content() -> None:
    from scripts.endogenous_outreach import outreach_retrieval_query

    ctx = OutreachContext(
        curiosity_summaries=["sustained prediction\n error on node:x"],
        recent_turns=[("user", "not content, just continuity")],
        presence=None,
        open_prior_previews=["the gate is biased toward chat"],
        daydream=(12.0, "a quiet GPU at night"),
    )
    q = outreach_retrieval_query(ctx)
    assert q == "the gate is biased toward chat; sustained prediction error on node:x; a quiet GPU at night"
    assert "continuity" not in q  # recent turns are not the subject


def test_outreach_retrieval_query_none_without_talkable_content() -> None:
    from scripts.endogenous_outreach import outreach_retrieval_query

    ctx = OutreachContext(curiosity_summaries=[], recent_turns=[], presence=None)
    assert outreach_retrieval_query(ctx) is None
    big = OutreachContext(curiosity_summaries=["y" * 5000], recent_turns=[], presence=None)
    assert len(outreach_retrieval_query(big)) == 1000


def test_outreach_tick_sends_its_subject_not_the_prompt(monkeypatch) -> None:
    outreach = _outreach()
    _stub_context(monkeypatch, open_prior_previews=("the gate is biased toward chat",), open_prior_ids=("p1",))
    seen: dict = {}

    async def fake_generate(self, prompt, session_id, correlation_id, **kw):
        seen.update(kw, prompt=prompt)
        return "", {"stub": True}

    monkeypatch.setattr(EndogenousOutreach, "_generate", fake_generate)
    asyncio.run(outreach.maybe_outreach(force=True))
    assert seen["retrieval_query"] == "the gate is biased toward chat; sustained prediction error on node:x"
    assert seen["retrieval_query"] != seen["prompt"]


def test_real_generate_threads_retrieval_query_into_both_lane_attempts(monkeypatch) -> None:
    outreach = _outreach(agent_lane_timeout_sec=5.0)
    outreach._bus = object()
    calls: list = []

    async def fake_execute(**kwargs):
        calls.append(kwargs)
        return [] if len(calls) == 1 else [_final_frame("hello")]  # agent lane fails, chat succeeds

    _stub_unified_turn(monkeypatch, fake_execute)
    text, _debug = asyncio.run(outreach._generate("prompt", "sess", "corr-1", retrieval_query="the subject"))
    assert text.split("\n")[0] == "hello"  # _generate returns the raw reply; the tick strips Why Juniper
    assert [c["retrieval_query"] for c in calls] == ["the subject", "the subject"]
    assert all("attachments" not in c["payload"] for c in calls)


def test_generate_forwards_attachments_on_the_agent_attempt_and_the_fallback(monkeypatch) -> None:
    """A daydream frame has to reach the lane that writes. The agent attempt used to drop it."""
    outreach = _outreach(agent_lane_timeout_sec=5.0)
    outreach._bus = object()
    calls: list = []
    ref = {"kind": "percept", "sha256": "ab" * 32, "origin": "daydream"}

    async def fake_execute(**kwargs):
        calls.append(kwargs)
        return [] if len(calls) == 1 else [_final_frame("hello")]

    _stub_unified_turn(monkeypatch, fake_execute)
    text, _debug = asyncio.run(outreach._generate(
        "prompt", "sess", "corr-1", payload_extras={"attachments": [ref]},
    ))
    assert text.split("\n")[0] == "hello"
    assert len(calls) == 2
    for call in calls:
        assert call["payload"]["attachments"] == [ref]
        assert len(call["payload"]["attachments"]) == 1
        assert call["payload"]["no_write"] is True


# --- 2026-10-09: stale "[trip city] tonight" outreach composed across a restart ----------------
# The three memory lines are Orion's stored ones, private details in brackets. Juniper's line is restated.

import scripts.endogenous_outreach as _eo_mod  # noqa: E402
from datetime import datetime as _dt, timedelta as _td, timezone as _tz  # noqa: E402
from zoneinfo import ZoneInfo as _Zone  # noqa: E402


def test_recent_chat_gate_blocks_background_outreach_but_not_door_a() -> None:
    base = dict(enabled=True, turn_in_flight=False, local_hour=12, quiet_start_hour=-1, quiet_end_hour=-1,
                seconds_since_last_outreach=None, min_cooldown_sec=0.0, sent_today=0, daily_cap=4,
                recent_chat_sec=900.0)
    from scripts.endogenous_outreach import OutreachGateInputs as _G
    assert outreach_block_reason(_G(**base, seconds_since_juniper_spoke=120.0)) == "recent_chat"
    assert outreach_block_reason(_G(**base, seconds_since_juniper_spoke=120.0), skip_schedule_gates=True) is None
    assert outreach_block_reason(_G(**base, seconds_since_juniper_spoke=3600.0)) is None
    assert outreach_block_reason(_G(**base, seconds_since_juniper_spoke=None)) is None   # unknown never blocks


def test_recent_chat_gate_reads_saved_messages_so_a_restart_cannot_reset_it(monkeypatch) -> None:
    outreach = _outreach()
    _stub_context(monkeypatch)
    monkeypatch.setattr(_eo_mod, "_seconds_since_juniper_spoke", lambda: 30.0)
    result = asyncio.run(outreach.maybe_outreach())
    assert (result["outreach"], result["reason"]) == (False, "recent_chat")


def test_juniper_speaking_while_it_composes_drops_the_outreach(monkeypatch) -> None:
    """Live 2026-10-09: composed 01:58:20, Juniper wrote 01:58:27-01:59:56, sent 02:04:07 with a
    prompt that never saw her message. Her turn had finished, so turn_in_flight was clear."""
    outreach = _outreach()
    queue: asyncio.Queue = asyncio.Queue()
    outreach.register_connection("c1", queue, {"correlation_id": None, "kind": None})
    _stub_context(monkeypatch)
    spoke = {"value": False}
    monkeypatch.setattr(_eo_mod, "_juniper_spoke_since", lambda epoch: spoke["value"])

    async def generate_while_she_talks(self, prompt, session_id, correlation_id, **_kw):
        spoke["value"] = True   # her whole turn starts and finishes inside generation
        return _with_why("something I was thinking about"), {"stub": True}

    monkeypatch.setattr(EndogenousOutreach, "_generate", generate_while_she_talks)
    result = asyncio.run(outreach.maybe_outreach())
    assert (result["outreach"], result["reason"]) == (False, "juniper_spoke_after_generation")
    assert queue.empty() and outreach.status()["sent_today"] == 0


def test_age_phrase_reads_like_a_person_would_say_it() -> None:
    assert _eo_mod._age_phrase(30) == "just now"
    assert _eo_mod._age_phrase(45 * 60) == "45 minutes ago"
    assert _eo_mod._age_phrase(3 * 3600) == "3 hours ago"
    assert _eo_mod._age_phrase(2 * 86400 + 3600) == "2 days ago"


_NOW = _dt(2026, 10, 9, 2, 0, tzinfo=_tz.utc)
_DENVER = _Zone("America/Denver")


def _situation(**juniper):
    return {"juniper": {"whereabouts": None, "doing": [], "waiting_on": [], "recent": [], **juniper},
            "lapsed": [], "revision": 9}


def test_situation_lines_say_a_trip_has_ended():
    sit = _situation()
    sit["lapsed"] = [{"memory_id": "m", "slot": "whereabouts", "lapsed_at": (_NOW - _td(days=1, hours=11)).isoformat(),
                      "gist": "Juniper told me she is staying in [trip city] for another night and will fly back to home at [time]."}]
    lines = _eo_mod.situation_lines(sit, _NOW, _DENVER)
    assert lines[1] == "- Nothing on record says she is away from home right now."
    assert lines[2].startswith("- No longer true (ended 35 hours ago): Juniper told me she is staying in [trip city]")


def test_situation_lines_show_current_whereabouts_with_local_end():  # example text
    sit = _situation(whereabouts={"gist": "Juniper is in Tucson visiting her aunt.",
                                  "valid_until": "2026-10-12T05:59:00+00:00"})
    lines = _eo_mod.situation_lines(sit, _NOW, _DENVER)
    assert lines[1] == "- Juniper is in Tucson visiting her aunt. (holds until Sun Oct 11, 23:59)"


def test_old_ended_trips_and_other_slots_are_not_listed():
    sit = _situation()
    sit["lapsed"] = [{"memory_id": "a", "slot": "whereabouts", "lapsed_at": (_NOW - _td(days=9)).isoformat(), "gist": "old trip"},
                     {"memory_id": "b", "slot": "recent", "lapsed_at": _NOW.isoformat(), "gist": "a recent event"}]
    assert len(_eo_mod.situation_lines(sit, _NOW, _DENVER)) == 3   # header, "nothing says away", trust line
    assert _eo_mod.situation_lines(None, _NOW, _DENVER) == []


def test_prompt_puts_the_situation_before_the_dated_history():
    ctx = OutreachContext(curiosity_summaries=["sustained prediction error on node:x"],
                          recent_turns=[("Juniper", "(2 days ago) Still in [trip city].")],
                          presence=None, situation=_situation())
    prompt = build_outreach_prompt(ctx, _DENVER)
    assert prompt.index("Where Juniper is right now") < prompt.index("The last thing the two of you said")
    assert "Juniper: (2 days ago) Still in [trip city]" in prompt



def test_whereabouts_past_its_end_is_never_shown_as_current():
    """Review finding: the projection writes only on change; a stale key must not say she is
    still away once the end date passed."""
    sit = _situation(whereabouts={"gist": "Juniper is in [trip city] for [a reason].",
                                  "valid_until": (_NOW - _td(hours=5)).isoformat()})
    lines = _eo_mod.situation_lines(sit, _NOW, _DENVER)
    assert lines[1] == "- Nothing on record says she is away from home right now."
    assert lines[2] == "- No longer true (ended 5 hours ago): Juniper is in [trip city] for [a reason]."


def test_what_she_said_recently_is_listed_with_its_age():
    sit = _situation(recent=[
        {"gist": "Juniper told me she has a [time] wakeup for a [time] flight home.", "voice": "juniper_said",
         "valid_from": (_NOW - _td(hours=22)).isoformat()},
        {"gist": "I noted that 12 PRs landed in quick succession.", "voice": "orion_thought",
         "valid_from": (_NOW - _td(hours=2)).isoformat()}])
    lines = _eo_mod.situation_lines(sit, _NOW, _DENVER)
    assert "- She said 22 hours ago: Juniper told me she has a [time] wakeup for a [time] flight home." in lines
    assert not any("12 PRs" in line for line in lines)


def test_status_reports_recent_chat_from_the_last_read(monkeypatch) -> None:
    outreach = _outreach()
    _stub_context(monkeypatch)
    monkeypatch.setattr(_eo_mod, "_seconds_since_juniper_spoke", lambda: 30.0)
    asyncio.run(outreach.maybe_outreach())
    assert outreach.status()["block_reason"] == "recent_chat"


def test_db_is_not_read_when_a_cheap_gate_already_blocks(monkeypatch) -> None:
    outreach = _outreach(enabled=False)
    calls = []
    monkeypatch.setattr(_eo_mod, "_seconds_since_juniper_spoke", lambda: calls.append(1) or 30.0)
    result = asyncio.run(outreach.maybe_outreach())
    assert result["reason"] == "disabled" and calls == []


def test_a_home_camera_sighting_reads_as_seen_not_as_a_stated_stay():
    sit = _situation(whereabouts={"gist": "I saw Juniper at home on camera cam0.", "until_source": "sighting",
                                  "valid_from": (_NOW - _td(minutes=20)).isoformat(),
                                  "valid_until": (_NOW + _td(hours=17)).isoformat()})
    lines = _eo_mod.situation_lines(sit, _NOW, _DENVER)
    assert lines[1] == "- I saw Juniper at home on camera cam0. (seen 20 minutes ago)"



def test_a_stated_stay_outranked_by_a_sighting_is_still_shown():
    sit = _situation(
        whereabouts={"gist": "I saw Juniper at home on camera cam0.", "until_source": "sighting",
                     "valid_from": (_NOW - _td(minutes=10)).isoformat(), "valid_until": (_NOW + _td(hours=1)).isoformat()},
        doing=[{"gist": "Juniper told me she is in Denver for work until Friday.", "until_source": "juniper_words",
                "valid_until": "2026-10-10T05:59:00+00:00"}])
    lines = _eo_mod.situation_lines(sit, _NOW, _DENVER)
    assert lines[1] == "- I saw Juniper at home on camera cam0. (seen 10 minutes ago)"
    assert "- She said: Juniper told me she is in Denver for work until Friday. (until Fri Oct 09, 23:59)" in lines



class _SituationRedisStub:
    def __init__(self, value=None, exc=None):
        self.value, self.exc = value, exc

    async def get(self, key):
        if self.exc:
            raise self.exc
        return self.value


class _SituationBusStub:
    def __init__(self, redis=None, connected=True):
        self._redis, self._connected = redis, connected

    @property
    def redis(self):
        if not self._connected:
            raise RuntimeError("OrionBusAsync not connected. Call await connect().")
        return self._redis


def test_situation_read_always_says_why():
    """2026-10-09: five outreaches went out without the situation block and nothing recorded
    why. Every outcome now carries a reason into the decision's grounding."""
    from orion.schemas.situation_state import SituationStateV1
    good = SituationStateV1(thread_id="situation:juniper:2026-10-10", updated_at=_NOW).model_dump_json()
    assert asyncio.run(_eo_mod._read_situation(None)) == (None, "no_bus")
    assert asyncio.run(_eo_mod._read_situation(_SituationBusStub(connected=False))) == (None, "bus_not_connected")
    assert asyncio.run(_eo_mod._read_situation(_SituationBusStub(_SituationRedisStub(None)))) == (None, "no_key")
    data, why = asyncio.run(_eo_mod._read_situation(_SituationBusStub(_SituationRedisStub(good))))
    assert why == "ok" and data["thread_id"] == "situation:juniper:2026-10-10"
    data, why = asyncio.run(_eo_mod._read_situation(_SituationBusStub(_SituationRedisStub(b'{"schema_version": "situation.state.v1", "extra": 1}'))))
    assert data is None and why.startswith("error:ValidationError")
    data, why = asyncio.run(_eo_mod._read_situation(_SituationBusStub(_SituationRedisStub(exc=ConnectionError("redis down")))))
    assert data is None and why == "error:ConnectionError: redis down"


def test_situation_status_reaches_the_grounding_record():
    ctx = OutreachContext(curiosity_summaries=["x"], recent_turns=[], presence=None, situation=None,
                          situation_status="no_key")
    assert grounding_summary(ctx)["situation_status"] == "no_key"



def test_novelty_filter_keeps_every_other_field():
    """Root cause of 10-09: apply_content_novelty rebuilt the context field by field and dropped
    `situation`, so every non-forced outreach lost the block."""
    from scripts.endogenous_outreach import apply_content_novelty
    ctx = OutreachContext(curiosity_summaries=["a", "b"], curiosity_content_ids=["c1", "c2"], recent_turns=[],
                          presence=None, situation={"juniper": {}}, situation_status="ok")
    out = apply_content_novelty(ctx, used_prior_ids=set(), used_curiosity_ids={"c1"})
    assert out.curiosity_content_ids == ["c2"]
    assert (out.situation, out.situation_status) == ({"juniper": {}}, "ok")


def test_a_normal_outreach_cycle_carries_the_situation_block(monkeypatch) -> None:
    outreach = _outreach()
    sit = _situation()

    async def gather(self, session_id, daydream=None):
        return OutreachContext(curiosity_summaries=["sustained prediction error on node:x"], recent_turns=[],
                               presence=None, curiosity_content_ids=["cid-1"], situation=sit,
                               situation_status="ok")

    seen = {}

    async def generate(self, prompt, session_id, correlation_id, **_kw):
        seen["prompt"] = prompt
        return _with_why("something I was thinking about"), {"stub": True}

    monkeypatch.setattr(EndogenousOutreach, "_gather_context", gather)
    monkeypatch.setattr(EndogenousOutreach, "_generate", generate)
    result = asyncio.run(outreach.maybe_outreach())          # not forced: the novelty filter runs
    assert result["outreach"] is True and "Where Juniper is right now" in seen["prompt"]
    assert result["grounding"]["situation"] is True and result["grounding"]["situation_status"] == "ok"
    assert result["provenance"]["lanes"]["situation_status"] == "ok"


# --- Door policy (2026-11-10): no unsolicited turns, no repeated daydream -----------------------


def test_recent_turns_exclude_orions_unsolicited_messages_in_both_queries(monkeypatch) -> None:
    """The tick's history is the real conversation only: Orion's own unprompted messages
    (``client_meta.unsolicited``) are filtered in SQL, for the session and the global read."""
    import scripts.pg_engine as pg_engine

    seen: list[str] = []

    class _Result:
        def mappings(self):
            return self

        def all(self):
            return []

    class _Conn:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, stmt, params):
            seen.append(str(stmt))
            return _Result()

    class _Engine:
        def connect(self):
            return _Conn()

    monkeypatch.setattr(pg_engine, "get_engine", lambda: _Engine())
    fetch = _fetch_embodied_presence.__globals__["_fetch_recent_turns"]
    assert fetch("sess") == [] and fetch(None) == []
    assert len(seen) == 2
    for sql in seen:
        assert "coalesce(client_meta->>'unsolicited', '') <> 'true'" in sql


def test_the_2026_11_09_triple_is_not_sent_three_times(monkeypatch) -> None:
    """Live 2026-11-09: ticks at 15:05, 16:03, 16:53 UTC each relayed "the two things I found
    today are one defect" -- read from Orion's own earlier unsolicited messages (the only recent
    turns in the session). Ticks 1 and 2 used the SAME daydream (age 4339 s at 15:05 and 7834 s
    at 16:03: both created ~13:52); tick 3 a new one. Under the door policy the unsolicited
    turns are filtered in SQL (``_fetch_recent_turns`` returns []), so no prompt carries the
    relayed finding, and tick 2 is ``content_already_used`` because tick 1's sent row recorded
    that daydream's id."""
    from scripts import endogenous_outreach_decisions as decisions

    relayed = "the two things I found today are one defect"
    shared = "A lattice of glass tubes carrying light between two dark towers."
    fresh = "A tide pool at dusk, one anemone closed and one open."
    daydreams = iter([(4339.0, shared), (7834.0, shared), (2132.0, fresh)])
    current: dict = {}

    def peek():
        current["d"] = next(daydreams)
        return current["d"]

    ledger: set = set()
    module_globals = _fetch_embodied_presence.__globals__
    monkeypatch.setitem(module_globals, "_fetch_current_daydream", peek)
    monkeypatch.setitem(module_globals, "_fetch_recent_turns", lambda session_id: [])  # SQL filtered them
    monkeypatch.setitem(module_globals, "_fetch_embodied_presence", lambda: None)
    monkeypatch.setattr(decisions, "fetch_recently_used_outreach_content_ids",
                        lambda lookback_days=7: (set(), set(), set(ledger)))
    prompts: list[str] = []

    async def gen(self, prompt, session_id, correlation_id, **_kw):
        prompts.append(prompt)
        return "Something about what I pictured.\nWhy Juniper: it is how I spend my quiet hours.", {}

    monkeypatch.setattr(EndogenousOutreach, "_generate", gen)
    monkeypatch.setattr(EndogenousOutreach, "_publish_history", lambda self, **kw: asyncio.sleep(0))
    monkeypatch.setattr(EndogenousOutreach, "_publish_notification", lambda self, **kw: asyncio.sleep(0))
    outreach = _outreach(trigger_evaluator=lambda: None)

    reasons = []
    for _ in range(3):
        result = asyncio.run(outreach.maybe_outreach())
        reasons.append(result["reason"])
        if result["reason"] == "sent":
            ledger.add(result["grounding"]["daydream_id"])

    assert reasons == ["sent", "content_already_used", "sent"]
    assert len(prompts) == 2
    assert all(relayed not in p for p in prompts)
    assert ledger == {_eo_daydream_id(shared), _eo_daydream_id(fresh)}


# --- A daydream message carries its picture (design PR #4061, patch 1b) -------------------------

_PAINTING = "A brass orrery turning slowly over a dark desk, one planet missing."
_SHA = "ab" * 32
_DAY = (600.0, _PAINTING, _SHA)
_REF = {
    "kind": "percept", "sha256": _SHA, "mime": "image/png", "bytes": 12,
    "source_url": "http://store.example/percepts/" + _SHA, "origin": "daydream",
}


# What Juniper's chat draws: the permanent file by hash, whatever Orion could see.
_SHOWN = {"origin": "daydream", "sha256": _SHA, "caption": _PAINTING}


def _frame(state: str, *, ref: bool = True):
    from scripts.daydream_frame import FrameResolve

    return FrameResolve(
        state=state, sha256=_SHA,
        ref=dict(_REF) if ref and state in ("live", "reposted") else None,
        reposted_at="2026-12-18T11:00:00+00:00" if state == "reposted" else None,
    )


def _install_daydream_tick(monkeypatch, replies, frame, *, choice=True, image=True, extra_topic=False,
                           lookup_error=False, staged=None, generate_error=None):
    """A tick whose only material is one daydream, with the frame resolver replaced."""
    from scripts import endogenous_outreach_decisions as decisions
    from scripts.outreach_choice import OutreachTopic

    outreach = _outreach(
        choice_enabled=choice, recent_chat_sec=0, daydream_image=image,
        trigger_evaluator=lambda: None,
    )
    monkeypatch.setenv("HUB_ENDOGENOUS_OUTREACH_DECISION_LOG_ENABLED", "false")
    monkeypatch.setattr(decisions, "fetch_recently_used_outreach_content_ids",
                        lambda lookback_days=7: (set(), set(), set()))
    monkeypatch.setattr(decisions, "fetch_said_outreach_subjects", lambda lookback_days=7: {})
    monkeypatch.setattr(_eo_mod, "_seconds_since_juniper_spoke", lambda: None)
    monkeypatch.setattr(_eo_mod, "_juniper_spoke_since", lambda epoch: False)
    monkeypatch.setitem(_fetch_embodied_presence.__globals__, "_fetch_current_daydream", lambda: _DAY)

    async def gather(self, session_id, daydream=None):
        dream = daydream if daydream not in (None, _eo_mod._NOT_PEEKED) else _DAY
        return OutreachContext(
            curiosity_summaries=[], recent_turns=[], presence=None,
            daydream=dream, daydream_id=_eo_daydream_id(dream[1]),
        )

    monkeypatch.setattr(EndogenousOutreach, "_gather_context", gather)
    if extra_topic:
        async def reading():
            from datetime import datetime, timezone
            return [OutreachTopic(
                subject="reading:seed-1", kind="reading",
                option_text="A read about the gate",
                prompt_text="A read about the gate, waiting to be told.",
                observed_at=datetime(2020, 1, 1, tzinfo=timezone.utc),
            )]
        outreach.topic_sources.append(reading)

    looked: list = []

    def lookup(self, sha, age, *, allow_repost):
        looked.append({"sha": sha, "allow_repost": allow_repost})
        if lookup_error:
            raise RuntimeError("store down")
        return frame

    monkeypatch.setattr(EndogenousOutreach, "_look_up_daydream_frame", lookup)
    generated: list = []

    async def gen(self, prompt, session_id, correlation_id, **kw):
        generated.append({"prompt": prompt, "extras": kw.get("payload_extras")})
        debug = {"stub": True}
        if staged is not None:
            debug["staged_attachment_count"] = staged
        if generate_error:
            debug["error"] = generate_error
        return replies[len(generated) - 1], debug

    monkeypatch.setattr(EndogenousOutreach, "_generate", gen)
    history: list = []

    async def fake_history(self, **kwargs):
        history.append(kwargs)

    monkeypatch.setattr(EndogenousOutreach, "_publish_history", fake_history)
    monkeypatch.setattr(EndogenousOutreach, "_publish_notification", lambda self, **kw: asyncio.sleep(0))
    return outreach, looked, generated, history


def _one_attachment(generated) -> None:
    for call in generated:
        extras = call["extras"] or {}
        attachments = extras.get("attachments") or []
        assert len(attachments) <= 1


def test_the_daydream_read_keeps_the_hash_and_leaves_the_seed_text(monkeypatch) -> None:
    import scripts.pg_engine as pg
    from datetime import datetime, timezone

    seen = {}

    class _Result:
        def mappings(self):
            return self

        def all(self):
            return [
                {"created_at": datetime(2026, 12, 17, 22, 0, tzinfo=timezone.utc),
                 "description": "Too short.", "artifact_sha256": _SHA},
                {"created_at": datetime(2026, 12, 17, 21, 0, tzinfo=timezone.utc),
                 "description": _PAINTING, "artifact_sha256": _SHA.upper()},
            ]

    class _Conn:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, stmt, params):
            seen["sql"] = str(stmt)
            return _Result()

    class _Engine:
        def connect(self):
            return _Conn()

    monkeypatch.setattr(pg, "get_engine", lambda: _Engine())
    age, caption, sha = _fetch_current_daydream()
    assert caption == _PAINTING and sha == _SHA and age > 0
    assert "artifact_sha256" in seen["sql"]
    for private in ("context_text", "self_study_text", "memory_text", "prompt"):
        assert private not in seen["sql"]


def test_a_bad_hash_does_not_drop_the_caption(monkeypatch) -> None:
    import scripts.pg_engine as pg
    from datetime import datetime, timezone

    class _Result:
        def mappings(self):
            return self

        def all(self):
            return [{
                "created_at": datetime(2026, 12, 17, 22, 0, tzinfo=timezone.utc),
                "description": _PAINTING, "artifact_sha256": "not-a-hash",
            }]

    class _Conn:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, stmt, params):
            return _Result()

    monkeypatch.setattr(pg, "get_engine", lambda: type("E", (), {"connect": lambda self: _Conn()})())
    assert _fetch_current_daydream()[2] == ""


def test_the_daydream_topic_carries_its_sha() -> None:
    outreach = _outreach(choice_enabled=True)
    ctx = OutreachContext(
        curiosity_summaries=[], recent_turns=[], presence=None,
        daydream=_DAY, daydream_id=_eo_daydream_id(_PAINTING),
    )
    topics = asyncio.run(outreach._choice_topics(ctx, {}))
    assert len(topics) == 1
    assert topics[0].kind == "daydream"
    assert topics[0].artifact_sha256 == _SHA
    assert topics[0].artifact_mime == "" and topics[0].artifact_bytes == 0


def test_a_lone_daydream_send_carries_one_live_picture(monkeypatch) -> None:
    from scripts.daydream_frame import SEEING_NOTE

    outreach, looked, generated, history = _install_daydream_tick(
        monkeypatch, ["The missing planet is brass.\nWhy Juniper: it is how the hour went."],
        _frame("live"),
    )
    result = asyncio.run(outreach.maybe_outreach())
    assert result["reason"] == "sent"
    assert result["attach"]["sha256"] == _SHA and result["attach"]["state"] == "live"
    assert "caption" not in result["attach"] and _PAINTING not in str(result["attach"])
    assert looked == [{"sha": _SHA, "allow_repost": True}]
    assert len(generated) == 1
    assert generated[0]["extras"]["attachments"] == [_REF]
    assert SEEING_NOTE in generated[0]["prompt"]
    _one_attachment(generated)
    assert history[0]["meta_extra"] == {"attach": {"sha256": _SHA, "state": "live"}, "attachments": [_SHOWN]}
    assert history[0]["text"] == "The missing planet is brass."
    assert result["picture_generate"] == "first"


def test_a_frame_that_staged_stays_live(monkeypatch) -> None:
    outreach, _looked, _generated, history = _install_daydream_tick(
        monkeypatch, ["The missing planet is brass.\nWhy Juniper: it is how the hour went."],
        _frame("live"), staged=1,
    )
    result = asyncio.run(outreach.maybe_outreach())
    assert result["attach"]["state"] == "live"
    assert result["picture_generate"] == "first"
    assert history[0]["meta_extra"]["attach"]["state"] == "live"


def test_an_unstamped_stage_count_is_not_recorded_live() -> None:
    """The live debug always has the key. Null is the unstamped frame, not 'trust the lookup'."""
    from orion.hub.turn_orchestrator import _with_staged_count

    frames = _with_staged_count([{"type": "final", "llm_response": "x"}], [])
    debug = {"staged_attachment_count": frames[0].get("staged_attachment_count")}
    assert debug["staged_attachment_count"] == 0
    assert _eo_mod._frame_if_unstaged(_frame("live"), debug).state == "missing"
    assert _eo_mod._frame_if_unstaged(_frame("live"), {"staged_attachment_count": None}).state == "missing"
    assert _eo_mod._frame_if_unstaged(_frame("live"), {"stub": True}).state == "live"
    assert _eo_mod._frame_if_unstaged(_frame("live"), {"error": "no_final_frame"}).state == "missing"
    assert _eo_mod._frame_if_unstaged(_frame("reposted"), {"error": "timeout"}).state == "missing"
    assert _eo_mod._frame_if_unstaged(
        _frame("live"), {"error": "timeout", "staged_attachment_count": 1},
    ).state == "live"


def test_the_cap_payload_is_the_row_the_repost_sql_reads() -> None:
    from scripts.daydream_frame import _REPOSTED_SQL

    attach = _frame("reposted").decision("corr-1")
    payload = {
        "outreach": False,
        "reason": "daydream_repost_committed",
        "attach": attach,
    }
    assert "result_json->'attach'->>'state'" in _REPOSTED_SQL
    assert "result_json->'attach'->>'sha256'" in _REPOSTED_SQL
    assert payload["attach"]["state"] == "reposted"
    assert payload["attach"]["sha256"] == _SHA
    assert "caption" not in payload["attach"]


def test_a_frame_staging_dropped_is_recorded_missing(monkeypatch) -> None:
    """The lookup said live. The turn staged nothing. The row must not say live."""
    outreach, looked, generated, history = _install_daydream_tick(
        monkeypatch, ["The missing planet is brass.\nWhy Juniper: it is how the hour went."],
        _frame("live"), staged=0,
    )
    result = asyncio.run(outreach.maybe_outreach())
    assert result["reason"] == "sent"
    assert result["attach"]["state"] == "missing"
    assert result["picture_generate"] == "unseen"
    assert generated[0]["extras"]["attachments"] == [_REF]
    assert history[0]["meta_extra"]["attach"] == {"sha256": _SHA, "state": "missing"}
    assert looked == [{"sha": _SHA, "allow_repost": True}]


def test_a_failed_generate_does_not_record_a_live_picture(monkeypatch) -> None:
    """Both lanes can fail before any frame is staged. The outcome must not say live."""
    outreach, _looked, _generated, history = _install_daydream_tick(
        monkeypatch, [""], _frame("live"), generate_error="no_final_frame",
    )
    result = asyncio.run(outreach.maybe_outreach())
    assert result["reason"] == "empty_generation"
    assert result["attach"]["state"] == "missing"
    assert result["attach"]["sha256"] == _SHA
    assert history == []


def test_a_missing_picture_still_sends_the_text(monkeypatch) -> None:
    from scripts.daydream_frame import SEEING_NOTE

    outreach, looked, generated, history = _install_daydream_tick(
        monkeypatch, ["The missing planet is brass.\nWhy Juniper: it is how the hour went."],
        _frame("missing", ref=False),
    )
    result = asyncio.run(outreach.maybe_outreach())
    assert result["reason"] == "sent"
    assert result["attach"] == {
        "sha256": _SHA, "state": "missing", "by": "endogenous_outreach",
        "correlation_id": result["correlation_id"],
    }
    assert generated[0]["extras"] is None
    assert SEEING_NOTE not in generated[0]["prompt"]
    assert history[0]["meta_extra"]["attach"]["state"] == "missing"
    assert looked[0]["allow_repost"] is True


def test_the_flag_off_sends_the_caption_with_no_picture(monkeypatch) -> None:
    from scripts.daydream_frame import SEEING_NOTE

    outreach, looked, generated, history = _install_daydream_tick(
        monkeypatch, ["The missing planet is brass.\nWhy Juniper: it is how the hour went."],
        _frame("live"), image=False,
    )
    result = asyncio.run(outreach.maybe_outreach())
    assert result["reason"] == "sent"
    assert "attach" not in result
    assert looked == []
    assert generated[0]["extras"] is None
    assert SEEING_NOTE not in generated[0]["prompt"]
    assert history[0]["meta_extra"] is None


def test_a_repost_is_recorded_when_orion_then_passes(monkeypatch) -> None:
    outreach, looked, generated, history = _install_daydream_tick(
        monkeypatch, ["PASS"], _frame("reposted"),
    )
    result = asyncio.run(outreach.maybe_outreach())
    assert result["outreach"] is False and result["reason"] == "orion_declined"
    assert result["attach"]["state"] == "reposted" and result["attach"]["sha256"] == _SHA
    assert result["attach"]["reposted_at"]
    assert looked == [{"sha": _SHA, "allow_repost": True}]
    assert len(generated) == 1 and len(generated[0]["extras"]["attachments"]) == 1
    assert history == []


def test_another_topic_does_not_take_the_picture(monkeypatch) -> None:
    outreach, looked, generated, history = _install_daydream_tick(
        monkeypatch,
        ["Pick: 2\nThe article is the point.\nWhy Juniper: she was in it."],
        _frame("live"), extra_topic=True,
    )
    result = asyncio.run(outreach.maybe_outreach())
    assert result["reason"] == "sent"
    assert "attach" not in result
    assert looked == []
    assert len(generated) == 1 and generated[0]["extras"] is None
    assert history[0]["text"] == "The article is the point."


def test_picking_the_daydream_among_others_looks_once_then_rewrites(monkeypatch) -> None:
    from scripts.daydream_frame import SEEING_NOTE

    outreach, looked, generated, history = _install_daydream_tick(
        monkeypatch,
        [
            "Pick: 1\nI keep picturing it.\nWhy Juniper: it is mine.",
            "The planet is missing and the desk is dark.\nWhy Juniper: I wanted her to see it.",
        ],
        _frame("reposted"), extra_topic=True,
    )
    result = asyncio.run(outreach.maybe_outreach())
    assert result["reason"] == "sent"
    assert result["attach"]["state"] == "reposted"
    assert len(looked) == 1 and looked[0]["allow_repost"] is True
    assert len(generated) == 2
    assert generated[0]["extras"] is None
    assert SEEING_NOTE not in generated[0]["prompt"]
    assert generated[1]["extras"]["attachments"] == [_REF]
    assert SEEING_NOTE in generated[1]["prompt"]
    assert "already chose the daydream" in generated[1]["prompt"]
    _one_attachment(generated)
    assert history[0]["text"] == "The planet is missing and the desk is dark."
    assert history[0]["meta_extra"]["attach"] == {"sha256": _SHA, "state": "reposted"}
    assert result["picture_generate"] == "rewrite"


def test_a_failed_rewrite_still_sends_the_first_text(monkeypatch) -> None:
    outreach, looked, generated, history = _install_daydream_tick(
        monkeypatch,
        [
            "Pick: 1\nI keep picturing it.\nWhy Juniper: it is mine.",
            "no reason on this one",
        ],
        _frame("reposted"), extra_topic=True,
    )
    result = asyncio.run(outreach.maybe_outreach())
    assert result["reason"] == "sent"
    assert result["attach"]["state"] == "reposted"
    assert result["picture_generate"] == "not_shown"
    assert history[0]["text"] == "I keep picturing it."
    assert history[0]["meta_extra"] == {"attachments": [_SHOWN]}  # no claim that Orion saw it
    assert len(generated) == 2 and len(looked) == 1
    _one_attachment(generated)


def test_a_repost_is_committed_before_the_generate_waits(monkeypatch) -> None:
    from scripts import endogenous_outreach_decisions as decisions

    outreach, _looked, generated, history = _install_daydream_tick(
        monkeypatch, ["PASS"], _frame("reposted"),
    )
    order = []

    def commit(result):
        order.append("commit")
        assert result["reason"] == "daydream_repost_committed"
        assert result["outreach"] is False
        assert result["attach"]["state"] == "reposted" and result["attach"]["sha256"] == _SHA
        assert "caption" not in result["attach"]
        return True

    async def gen(self, prompt, session_id, correlation_id, **kw):
        order.append("generate")
        generated.append({"prompt": prompt, "extras": kw.get("payload_extras")})
        return "PASS", {"stub": True}

    monkeypatch.setenv("HUB_ENDOGENOUS_OUTREACH_DECISION_LOG_ENABLED", "true")
    monkeypatch.setattr(decisions, "record_decision", lambda *a, **k: None)
    monkeypatch.setattr(decisions, "record_decision_now", commit)
    monkeypatch.setattr(EndogenousOutreach, "_generate", gen)
    result = asyncio.run(outreach.maybe_outreach())
    assert order == ["commit", "generate"]
    assert result["reason"] == "orion_declined" and result["attach"]["state"] == "reposted"
    assert history == []


def test_a_live_frame_does_not_write_the_repost_cap(monkeypatch) -> None:
    from scripts import endogenous_outreach_decisions as decisions

    commits = []
    outreach, _looked, _generated, _history = _install_daydream_tick(
        monkeypatch, ["The missing planet is brass.\nWhy Juniper: it is how the hour went."],
        _frame("live"),
    )
    monkeypatch.setenv("HUB_ENDOGENOUS_OUTREACH_DECISION_LOG_ENABLED", "true")
    monkeypatch.setattr(decisions, "record_decision", lambda *a, **k: None)
    monkeypatch.setattr(decisions, "record_decision_now", lambda result: commits.append(result) or True)
    result = asyncio.run(outreach.maybe_outreach())
    assert result["reason"] == "sent" and result["attach"]["state"] == "live"
    assert commits == []


def test_a_repost_among_topics_is_committed_before_the_rewrite(monkeypatch) -> None:
    from scripts import endogenous_outreach_decisions as decisions

    replies = [
        "Pick: 1\nI keep picturing it.\nWhy Juniper: it is mine.",
        "The planet is missing and the desk is dark.\nWhy Juniper: I wanted her to see it.",
    ]
    outreach, _looked, generated, history = _install_daydream_tick(
        monkeypatch, replies, _frame("reposted"), extra_topic=True,
    )
    order = []

    def commit(result):
        order.append("commit")
        assert result["attach"]["state"] == "reposted"
        return True

    async def gen(self, prompt, session_id, correlation_id, **kw):
        order.append("generate")
        generated.append({"prompt": prompt, "extras": kw.get("payload_extras")})
        return replies[order.count("generate") - 1], {"stub": True}

    monkeypatch.setenv("HUB_ENDOGENOUS_OUTREACH_DECISION_LOG_ENABLED", "true")
    monkeypatch.setattr(decisions, "record_decision", lambda *a, **k: None)
    monkeypatch.setattr(decisions, "record_decision_now", commit)
    monkeypatch.setattr(EndogenousOutreach, "_generate", gen)
    result = asyncio.run(outreach.maybe_outreach())
    assert order == ["generate", "commit", "generate"]
    assert result["reason"] == "sent"
    assert history[0]["text"] == "The planet is missing and the desk is dark."


def test_a_later_quiet_hour_keeps_the_first_text(monkeypatch) -> None:
    replies = [
        "Pick: 1\nI keep picturing it.\nWhy Juniper: it is mine.",
        "The planet is missing and the desk is dark.\nWhy Juniper: I wanted her to see it.",
    ]
    outreach, _looked, generated, history = _install_daydream_tick(
        monkeypatch, replies, _frame("reposted"), extra_topic=True,
    )
    gens = {"n": 0}
    original = _eo_mod.outreach_block_reason

    async def gen(self, prompt, session_id, correlation_id, **kw):
        gens["n"] += 1
        generated.append({"prompt": prompt, "extras": kw.get("payload_extras")})
        return replies[gens["n"] - 1], {"stub": True}

    def block(inp, **kw):
        if gens["n"] >= 2:
            return "quiet_hours"
        return original(inp, **kw)

    monkeypatch.setattr(EndogenousOutreach, "_generate", gen)
    monkeypatch.setattr(_eo_mod, "outreach_block_reason", block)
    result = asyncio.run(outreach.maybe_outreach())
    assert result["reason"] == "sent"
    assert result["attach"]["state"] == "reposted"
    assert result["picture_generate"] == "not_shown"
    assert history[0]["text"] == "I keep picturing it."
    assert history[0]["meta_extra"] == {"attachments": [_SHOWN]}  # no claim that Orion saw it
    assert len(generated) == 2


def test_her_speaking_during_the_rewrite_drops_the_send_and_keeps_the_repost(monkeypatch) -> None:
    outreach, looked, generated, history = _install_daydream_tick(
        monkeypatch,
        [
            "Pick: 1\nI keep picturing it.\nWhy Juniper: it is mine.",
            "The planet is missing and the desk is dark.\nWhy Juniper: I wanted her to see it.",
        ],
        _frame("reposted"), extra_topic=True,
    )
    calls = {"n": 0}

    def spoke(_epoch):
        calls["n"] += 1
        return calls["n"] >= 2

    monkeypatch.setattr(_eo_mod, "_juniper_spoke_since", spoke)
    result = asyncio.run(outreach.maybe_outreach())
    assert result["outreach"] is False
    assert result["reason"] == "juniper_spoke_after_generation"
    assert result["attach"]["state"] == "reposted"
    assert result["picture_generate"] == "not_shown"
    assert history == []
    assert len(generated) == 2 and len(looked) == 1


def test_a_store_failure_does_not_block_the_message(monkeypatch) -> None:
    outreach, looked, generated, history = _install_daydream_tick(
        monkeypatch, ["The missing planet is brass.\nWhy Juniper: it is how the hour went."],
        _frame("live"), lookup_error=True,
    )
    result = asyncio.run(outreach.maybe_outreach())
    assert result["reason"] == "sent"
    assert "attach" not in result
    assert history[0]["meta_extra"] == {"attachments": [_SHOWN]}  # no claim that Orion saw it
    assert len(looked) == 1


def test_history_keeps_the_attach_sha_and_drops_nothing_into_the_caption_slot(monkeypatch) -> None:
    outreach = _outreach()
    outreach._bus = object()
    seen: dict = {}

    async def fake_publish(_bus, envs):
        seen["meta"] = envs[0].payload.client_meta

    import scripts.chat_history as chat_history
    monkeypatch.setattr(chat_history, "publish_chat_history", fake_publish)
    from uuid import uuid4

    asyncio.run(outreach._publish_history(
        text="hello", session_id="s", correlation_id=str(uuid4()), message_id=str(uuid4()),
        meta_extra={"attach": {"sha256": _SHA, "state": "live"}},
    ))
    assert seen["meta"]["unsolicited"] is True
    assert seen["meta"]["attach"] == {"sha256": _SHA, "state": "live"}
    assert "caption" not in seen["meta"]["attach"]


def _listen(outreach):
    queue: asyncio.Queue = asyncio.Queue()
    outreach._connections["pic"] = {"queue": queue, "session_id": "sess"}
    return queue


@pytest.mark.parametrize("state", ["live", "missing", "repost_refused"])
def test_juniper_gets_the_picture_live_and_stored_whatever_orion_saw(monkeypatch, state) -> None:
    outreach, _looked, _generated, history = _install_daydream_tick(
        monkeypatch, ["The missing planet is brass.\nWhy Juniper: it is how the hour went."], _frame(state),
    )
    queue = _listen(outreach)
    assert asyncio.run(outreach.maybe_outreach())["reason"] == "sent"
    assert queue.get_nowait()["attachments"] == [_SHOWN]
    assert history[0]["meta_extra"]["attachments"] == [_SHOWN]


def test_juniper_and_orion_get_the_same_painting_when_the_hashes_differ() -> None:
    """The topic's hash wins for both, and a caption for another painting is not put under it."""
    from types import SimpleNamespace

    ctx = OutreachContext(curiosity_summaries=[], recent_turns=[], presence=None, daydream=_DAY, daydream_id="d")
    other = "cd" * 32
    assert _eo_mod._daydream_painting(ctx, SimpleNamespace(artifact_sha256=other)) == (600.0, "", other)
    assert _eo_mod._daydream_painting(ctx, SimpleNamespace(artifact_sha256=_SHA)) == _DAY
    assert _eo_mod._daydream_painting(ctx, None) == _DAY


@pytest.mark.parametrize("sole", [True, False])
def test_the_look_and_the_view_follow_the_topic_not_a_newer_painting(monkeypatch, sole) -> None:
    other = "cd" * 32
    replies = (["The missing planet is brass.\nWhy Juniper: it is how the hour went."] if sole else
               ["Pick: 1\nI keep picturing it.\nWhy Juniper: it is mine.", "no reason on this one"])
    outreach, looked, _generated, history = _install_daydream_tick(
        monkeypatch, replies, _frame("reposted"), extra_topic=not sole)
    real = EndogenousOutreach._choice_topics

    async def topics(self, ctx, said):
        import dataclasses
        return [dataclasses.replace(t, artifact_sha256=other) if t.kind == "daydream" else t
                for t in await real(self, ctx, said)]

    monkeypatch.setattr(EndogenousOutreach, "_choice_topics", topics)
    assert asyncio.run(outreach.maybe_outreach())["reason"] == "sent"
    assert [x["sha"] for x in looked] == [other]
    assert [p["sha256"] for p in history[0]["meta_extra"]["attachments"]] == [other]


def test_a_kept_first_text_still_shows_juniper_the_picture(monkeypatch) -> None:
    """The live case of 2026-12-22 15:11Z: not_shown, so the row had no hash at all."""
    outreach, _looked, _generated, history = _install_daydream_tick(
        monkeypatch,
        ["Pick: 1\nI keep picturing it.\nWhy Juniper: it is mine.", "no reason on this one"],
        _frame("reposted"), extra_topic=True,
    )
    result = asyncio.run(outreach.maybe_outreach())
    assert result["picture_generate"] == "not_shown"
    assert "attach" not in history[0]["meta_extra"]
    assert history[0]["meta_extra"]["attachments"] == [_SHOWN]


def test_another_topic_or_the_flag_off_shows_no_picture(monkeypatch) -> None:
    outreach, _looked, _generated, history = _install_daydream_tick(
        monkeypatch, ["Pick: 2\nThe gate read stayed with me.\nWhy Juniper: she asked about it."],
        _frame("live"), extra_topic=True,
    )
    queue = _listen(outreach)
    assert asyncio.run(outreach.maybe_outreach())["reason"] == "sent"
    assert "attachments" not in queue.get_nowait()
    assert not (history[0]["meta_extra"] or {}).get("attachments")

    outreach, _looked, _generated, history = _install_daydream_tick(
        monkeypatch, ["The missing planet is brass.\nWhy Juniper: it is how the hour went."],
        _frame("live"), image=False,
    )
    assert asyncio.run(outreach.maybe_outreach())["reason"] == "sent"
    assert not (history[0]["meta_extra"] or {}).get("attachments")
