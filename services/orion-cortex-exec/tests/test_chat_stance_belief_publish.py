"""Tests for chat_stance.py's _publish_chat_stance_belief() (self-model
rebuild arc, 2026-09-05) -- the real wiring point a code review flagged as
untested: it's the one thing that calls publish_chat_stance_belief_log_sync
from inside the actual chat turn, off asyncio.to_thread rather than inline,
with a real UnifiedRelationalBeliefSetV1-shaped object."""
import asyncio
import importlib.util
import sys
import types
from pathlib import Path

SERVICE_DIR = Path(__file__).resolve().parents[1]
APP_DIR = SERVICE_DIR / "app"
PACKAGE_NAME = "orion_cortex_exec"
APP_PACKAGE_NAME = f"{PACKAGE_NAME}.app"
if PACKAGE_NAME not in sys.modules:
    pkg = types.ModuleType(PACKAGE_NAME)
    pkg.__path__ = [str(SERVICE_DIR)]
    sys.modules[PACKAGE_NAME] = pkg
if APP_PACKAGE_NAME not in sys.modules:
    pkg = types.ModuleType(APP_PACKAGE_NAME)
    pkg.__path__ = [str(APP_DIR)]
    sys.modules[APP_PACKAGE_NAME] = pkg

REPO_ROOT = SERVICE_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

_chat_stance_key = f"{APP_PACKAGE_NAME}.chat_stance"
if _chat_stance_key in sys.modules:
    chat_stance = sys.modules[_chat_stance_key]
else:
    spec = importlib.util.spec_from_file_location(_chat_stance_key, APP_DIR / "chat_stance.py")
    chat_stance = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    sys.modules[spec.name] = chat_stance
    spec.loader.exec_module(chat_stance)


class _FakeBeliefs:
    def __init__(self, *, anchors=None, degraded_producers=None, lineage=None):
        self.anchors = anchors or {}
        self.degraded_producers = degraded_producers or []
        self.lineage = lineage or {}


def test_publish_chat_stance_belief_noop_when_beliefs_none():
    calls = []
    orig = chat_stance.publish_chat_stance_belief_log_sync

    def spy(**kwargs):
        calls.append(kwargs)

    chat_stance.publish_chat_stance_belief_log_sync = spy
    try:
        asyncio.run(chat_stance._publish_chat_stance_belief({}, None))
    finally:
        chat_stance.publish_chat_stance_belief_log_sync = orig

    assert calls == []


def test_publish_chat_stance_belief_calls_publish_with_real_beliefs(monkeypatch):
    calls = []

    def spy(**kwargs):
        calls.append(kwargs)

    monkeypatch.setattr(chat_stance, "publish_chat_stance_belief_log_sync", spy)

    beliefs = _FakeBeliefs(
        anchors={"orion": object()},
        degraded_producers=["producer_x"],
        lineage={"orion": "producer_x"},
    )
    ctx = {"correlation_id": "corr-1", "session_id": "sess-1", "turn_change_appraisal": {"shift_kind": "repair"}}

    asyncio.run(chat_stance._publish_chat_stance_belief(ctx, beliefs))

    assert len(calls) == 1
    kwargs = calls[0]
    assert kwargs["anchors"] == beliefs.anchors
    assert kwargs["degraded_producers"] == beliefs.degraded_producers
    assert kwargs["lineage"] == beliefs.lineage
    # Passed through as-read (lowercase); normalization is
    # publish_chat_stance_belief_log_sync's own responsibility -- this test
    # just confirms the real appraisal value reaches the call at all.
    assert kwargs["shift_kind"] == "repair"
    assert kwargs["ctx"] is ctx


def test_publish_chat_stance_belief_never_raises_when_publish_fails(monkeypatch):
    def broken(**kwargs):
        raise RuntimeError("simulated redis failure")

    monkeypatch.setattr(chat_stance, "publish_chat_stance_belief_log_sync", broken)

    beliefs = _FakeBeliefs()
    # Must not raise.
    asyncio.run(chat_stance._publish_chat_stance_belief({}, beliefs))


class _FakeBrief:
    def __init__(self, *, interaction_regime=None, task_mode="direct_response"):
        self.interaction_regime = interaction_regime
        self.task_mode = task_mode


def test_publish_chat_stance_classification_skips_blank_regime_and_mode(monkeypatch, caplog):
    """A slice of empty strings must not land a null/null/null row."""
    import logging

    calls = []

    def spy(**kwargs):
        calls.append(kwargs)

    monkeypatch.setattr(chat_stance, "publish_chat_stance_belief_log_sync", spy)
    with caplog.at_level(logging.WARNING, logger="orion.cortex.exec.chat_stance"):
        asyncio.run(
            chat_stance.publish_chat_stance_classification(
                {"correlation_id": "corr-empty"},
                _FakeBrief(interaction_regime="  ", task_mode=""),
            )
        )
    assert calls == []
    assert any("empty_regime_and_mode" in rec.message for rec in caplog.records)


def test_publish_chat_stance_classification_calls_publish_with_regime_and_mode(monkeypatch):
    """2026-09-10 (design doc: self-report-tool-discipline-design.md) --
    the whole point of this function: interaction_regime/task_mode reach
    publish_chat_stance_belief_log_sync with the other belief-set fields
    left None, since this call site doesn't have a beliefs object."""
    calls = []

    def spy(**kwargs):
        calls.append(kwargs)

    monkeypatch.setattr(chat_stance, "publish_chat_stance_belief_log_sync", spy)

    ctx = {"correlation_id": "corr-5", "session_id": "sess-5"}
    brief = _FakeBrief(interaction_regime="relational", task_mode="reflective_dialogue")

    asyncio.run(chat_stance.publish_chat_stance_classification(ctx, brief))

    assert len(calls) == 1
    kwargs = calls[0]
    assert kwargs["interaction_regime"] == "relational"
    assert kwargs["task_mode"] == "reflective_dialogue"
    assert kwargs["raw_interaction_regime"] is None
    assert kwargs["raw_task_mode"] is None
    assert kwargs["classification_mutated"] is None
    assert kwargs["needs_self_model_check"] is False
    assert kwargs["anchors"] is None
    assert kwargs["degraded_producers"] is None
    assert kwargs["lineage"] is None
    assert kwargs["ctx"] is ctx


def test_publish_chat_stance_classification_persists_self_model_flag(monkeypatch):
    calls = []

    def spy(**kwargs):
        calls.append(kwargs)

    monkeypatch.setattr(chat_stance, "publish_chat_stance_belief_log_sync", spy)
    brief = _FakeBrief(interaction_regime="relational", task_mode="identity_dialogue")
    brief.needs_self_model_check = True
    asyncio.run(
        chat_stance.publish_chat_stance_classification(
            {"correlation_id": "corr-flag"},
            brief,
        )
    )
    assert calls[0]["needs_self_model_check"] is True
    assert calls[0]["interaction_regime"] == "relational"


def test_publish_chat_stance_classification_records_pre_enforce_mutation(monkeypatch):
    calls = []

    def spy(**kwargs):
        calls.append(kwargs)

    monkeypatch.setattr(chat_stance, "publish_chat_stance_belief_log_sync", spy)

    brief = _FakeBrief(interaction_regime="relational", task_mode="reflective_dialogue")
    asyncio.run(
        chat_stance.publish_chat_stance_classification(
            {"correlation_id": "corr-6"},
            brief,
            raw_interaction_regime="instrumental",
            raw_task_mode="direct_response",
        )
    )

    assert len(calls) == 1
    kwargs = calls[0]
    assert kwargs["interaction_regime"] == "relational"
    assert kwargs["task_mode"] == "reflective_dialogue"
    assert kwargs["raw_interaction_regime"] == "instrumental"
    assert kwargs["raw_task_mode"] == "direct_response"
    assert kwargs["classification_mutated"] is True
    assert kwargs["anchors"] is None


def test_publish_chat_stance_classification_case_only_change_is_not_mutation(monkeypatch):
    calls = []

    def spy(**kwargs):
        calls.append(kwargs)

    monkeypatch.setattr(chat_stance, "publish_chat_stance_belief_log_sync", spy)
    brief = _FakeBrief(interaction_regime="relational", task_mode="reflective_dialogue")
    asyncio.run(
        chat_stance.publish_chat_stance_classification(
            {},
            brief,
            raw_interaction_regime="Relational",
            raw_task_mode="reflective_dialogue",
        )
    )
    assert calls[0]["classification_mutated"] is False


def test_publish_omitted_raw_field_is_not_a_mutation(monkeypatch):
    """Passing one raw field must not treat the omitted one as a change."""
    calls = []

    def spy(**kwargs):
        calls.append(kwargs)

    monkeypatch.setattr(chat_stance, "publish_chat_stance_belief_log_sync", spy)
    brief = _FakeBrief(interaction_regime="relational", task_mode="reflective_dialogue")
    asyncio.run(
        chat_stance.publish_chat_stance_classification(
            {},
            brief,
            raw_task_mode="reflective_dialogue",
        )
    )
    assert calls[0]["raw_interaction_regime"] is None
    assert calls[0]["raw_task_mode"] == "reflective_dialogue"
    assert calls[0]["classification_mutated"] is False


def test_publish_chat_stance_classification_skip_is_a_warning(monkeypatch, caplog):
    import logging

    def broken(**kwargs):
        raise RuntimeError("simulated redis failure")

    monkeypatch.setattr(chat_stance, "publish_chat_stance_belief_log_sync", broken)
    with caplog.at_level(logging.DEBUG, logger="orion.cortex.exec.chat_stance"):
        asyncio.run(chat_stance.publish_chat_stance_classification({}, _FakeBrief()))
    warnings = [
        rec
        for rec in caplog.records
        if rec.levelno == logging.WARNING and "chat_stance_classification_publish_skip" in rec.message
    ]
    assert warnings


def test_synthesize_path_passes_pre_enforce_raw_fields():
    """The LLM synthesize site publishes after enforce. The raw keywords
    must be on that call. The mind-handoff shortcut has no enforce step,
    so it keeps the two-argument call.

    This only checks that the call is in executor.py. It does not show the
    step ran. Live hub turns use stance_react, not chat_general's
    synthesize_chat_stance_brief, so this call site writes no rows today."""
    import ast

    tree = ast.parse((APP_DIR / "executor.py").read_text())
    calls = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
        if name == "publish_chat_stance_classification":
            calls.append({kw.arg for kw in node.keywords})
    assert {"raw_interaction_regime", "raw_task_mode"} in calls
    assert set() in calls or any("raw_interaction_regime" not in names for names in calls)


def test_publish_chat_stance_classification_never_raises_when_publish_fails(monkeypatch):
    def broken(**kwargs):
        raise RuntimeError("simulated redis failure")

    monkeypatch.setattr(chat_stance, "publish_chat_stance_belief_log_sync", broken)

    # Must not raise.
    asyncio.run(chat_stance.publish_chat_stance_classification({}, _FakeBrief()))


def test_publish_chat_stance_classification_offloads_to_a_thread(monkeypatch):
    seen_thread_ids = []
    main_thread_id = None

    def spy(**kwargs):
        import threading

        seen_thread_ids.append(threading.get_ident())

    monkeypatch.setattr(chat_stance, "publish_chat_stance_belief_log_sync", spy)

    async def run():
        import threading

        nonlocal main_thread_id
        main_thread_id = threading.get_ident()
        await chat_stance.publish_chat_stance_classification({}, _FakeBrief())

    asyncio.run(run())

    assert len(seen_thread_ids) == 1
    assert seen_thread_ids[0] != main_thread_id


def test_publish_chat_stance_belief_offloads_to_a_thread(monkeypatch):
    """The whole point of the review fix: this must not call
    publish_chat_stance_belief_log_sync directly on the event loop."""
    seen_thread_ids = []
    main_thread_id = None

    def spy(**kwargs):
        import threading

        seen_thread_ids.append(threading.get_ident())

    monkeypatch.setattr(chat_stance, "publish_chat_stance_belief_log_sync", spy)

    async def run():
        import threading

        nonlocal main_thread_id
        main_thread_id = threading.get_ident()
        await chat_stance._publish_chat_stance_belief({}, _FakeBeliefs())

    asyncio.run(run())

    assert len(seen_thread_ids) == 1
    assert seen_thread_ids[0] != main_thread_id
