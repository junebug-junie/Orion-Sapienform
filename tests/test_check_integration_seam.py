"""The integration gate (scripts/check_integration_seam.py): the repo passes; each planted producer fails and
names its fix; an exemption with a reason passes; one without a reason fails."""

from __future__ import annotations

import copy
import importlib.util
import sys
from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from orion.integration.act_actors import PASS_THROUGH, ActScan, scan  # noqa: E402

_spec = importlib.util.spec_from_file_location("check_integration_seam", REPO / "scripts/check_integration_seam.py")
seam = importlib.util.module_from_spec(_spec)
sys.modules["check_integration_seam"] = seam
_spec.loader.exec_module(seam)


@pytest.fixture(scope="module")
def real():
    return seam.gather(REPO)


def planted(real, **changes):
    # mind=None and Rules 9-11 inputs=None: these tests plant organs/kinds to isolate Rules 1-7.
    # Rules 8-11 have their own dedicated tests below and in tests/test_mind_map.py.
    inp = replace(real, registry=copy.deepcopy(real.registry), notes=[], mind=None,
                  organ_colors=None, arc_kinds=None, arc_source_kinds=None, folded_source_kinds=None,
                  experience_only_kinds=None, code_retired_kinds=None, source_query_kinds=None,
                  body_atlas_declared=None)
    for k, v in changes.items():
        setattr(inp, k, v)
    if "repo_root" in changes:
        # Organs that already read the now keep their real reader under the planted root, so a test
        # that plants one organ's reader sees only that organ's verdict.
        for spec in (real.registry.get("organs") or {}).values():
            rel = (spec or {}).get("reads_now")
            if rel and (real.repo_root / rel).is_file() and not (inp.repo_root / rel).exists():
                (inp.repo_root / rel).parent.mkdir(parents=True, exist_ok=True)
                (inp.repo_root / rel).write_text((real.repo_root / rel).read_text(encoding="utf-8"), encoding="utf-8")
    return inp


def test_the_repo_passes(real):
    assert seam.check(real) == []
    assert real.channels_base is not None, "no merge base with origin/main: rule 6 did not run (fetch origin main)"
    assert len(real.families) >= 41 and "intention.carry" in real.workflows and "turn_promise" in real.intention_sources


def test_an_organ_in_no_part_of_the_mind_fails_and_a_new_map_exemption_is_listed(real):
    organs = copy.deepcopy(real.registry)
    organs["organs"]["smell"] = {"temporal_sources": [], "exempt_emit": "new", "exempt_read": "new", "exempt_acts": "new"}
    errs = seam.check(planted(real, registry=organs, mind=real.mind))
    assert len(errs) == 1 and "'smell' is in no part of the mind" in errs[0] and "mind_map.yaml" in errs[0]
    mind = {**real.mind, "exempt_parts": {"smell": "not settled"}}
    assert seam.check(planted(real, registry=organs, mind=mind)) == []
    fresh = seam.new_exemptions(planted(real, base_registry=real.registry, mind=mind, base_mind=real.mind))
    assert fresh == ["mind_map.exempt_parts.smell: not settled"]


def test_a_new_family_with_no_organ_fails_and_names_the_fix(real):
    errs = seam.check(planted(real, families=real.families + ["thought.new_organ"]))
    assert len(errs) == 1 and "family 'thought.new_organ'" in errs[0]
    assert "config/physiology/families.yaml" in errs[0] and "config/integration/organs.yaml" in errs[0]


def test_a_new_workflow_value_fails(real):
    # Use a name that is not a real DurableWorkflowV1 value.
    errs = seam.check(planted(real, workflows=real.workflows + ["unregistered.workflow"]))
    assert len(errs) == 1 and "workflow 'unregistered.workflow'" in errs[0] and "DurableWorkflowV1" in errs[0]


def test_a_new_intention_adapter_fails(real):
    # Use a name that is not a real adapter (Swing B registered project_step).
    errs = seam.check(planted(real, intention_sources=real.intention_sources + ["unregistered_step"]))
    assert len(errs) == 1 and "intention source adapter 'unregistered_step'" in errs[0]


def test_a_new_channel_in_the_diff_fails_and_an_old_one_is_not_relitigated(real):
    base = sorted(set(real.channels_now) - {"orion:some:old"})
    errs = seam.check(planted(real, channels_now=real.channels_now + ["orion:new:organ_output"], channels_base=base))
    assert len(errs) == 1 and "channel 'orion:new:organ_output'" in errs[0] and "merge base" in errs[0]
    # Every existing channel is in the base: none of the ~365 is checked.
    assert seam.check(planted(real, channels_base=list(real.channels_now))) == []


def test_a_new_temporal_source_kind_with_no_organ_fails(real):
    # project_step is a real kind owned by organ projects (Swing B slice 2). Plant a name that is not.
    errs = seam.check(planted(real, temporal_kinds=real.temporal_kinds + ["unregistered_kind"]))
    assert len(errs) == 1 and "TemporalSourceKind 'unregistered_kind'" in errs[0]


def test_an_exemption_with_a_reason_passes_and_one_without_fails(real):
    inp = planted(real, families=real.families + ["thought.new_organ"],
                  channels_now=real.channels_now + ["orion:new:organ_output"], channels_base=list(real.channels_now))
    inp.registry["exempt_families"]["thought.new_organ"] = "a probe, not an organ's output; removed in two weeks"
    inp.registry["exempt_channels"] = {"orion:new:organ_output": "carries a health ping, no experience"}
    assert seam.check(inp) == []
    inp.registry["exempt_families"]["thought.new_organ"] = "  "
    errs = seam.check(inp)
    assert any("has no reason" in e for e in errs) and any("thought.new_organ" in e for e in errs)


def test_a_registered_channel_passes(real):
    inp = planted(real, channels_now=real.channels_now + ["orion:new:organ_output"], channels_base=list(real.channels_now))
    inp.registry["organs"]["reverie"]["channels"] = ["orion:new:organ_output"]
    assert seam.check(inp) == []


def test_an_organ_must_emit_or_say_why_and_read_or_say_why(real):
    inp = planted(real)
    # Since integration patch 7a every organ emits: plant an organ that emits nothing and gives no reason.
    inp.registry["organs"]["personality"]["temporal_sources"] = []
    inp.registry["organs"]["personality"].pop("exempt_emit", None)
    del inp.registry["organs"]["camera"]["exempt_read"]
    errs = seam.check(inp)
    assert any("organ 'personality' emits no TemporalSourceKind" in e for e in errs)
    assert any("organ 'camera' has no reads_now module and no exempt_read" in e for e in errs)


def test_reads_now_must_really_read_the_now_and_record_cites(real, tmp_path):
    files = {
        "reader.py": ("from orion.temporal_self.now import build_now, record_use\n", True),
        "route_reader.py": ("NOW = 'http://durable-runs:8121/temporal-self/now?organ=prime'\n"
                            "USE = 'http://durable-runs:8121/temporal-self/now/use'\n", True),
        # reads but records nothing
        "reads_only.py": ("NOW = 'http://durable-runs:8121/temporal-self/now?organ=prime'\n", False),
        # liars: a comment, a module docstring, a function docstring (none is code)
        "comment_liar.py": ("# reads /temporal-self/now and posts /temporal-self/now/use\nimport orion.temporal_self\n", False),
        "docstring_liar.py": ('"""TODO: read GET /temporal-self/now and POST /temporal-self/now/use here."""\n', False),
        "func_docstring_liar.py": ('def f():\n    """Unlike /temporal-self/now and /temporal-self/now/use ..."""\n', False),
    }
    for name, (text, _) in files.items():
        (tmp_path / name).write_text(text)
    for name, ok in [*((n, ok) for n, (_, ok) in files.items()), ("missing.py", False)]:
        inp = planted(real, repo_root=tmp_path)
        # Organs that already read the now in the real repo point at files that do not exist under
        # tmp_path: point them at the valid planted reader so only the organ under test is judged.
        for organ, spec in inp.registry["organs"].items():
            if organ != "prime" and (spec or {}).get("reads_now"):
                spec["reads_now"] = "reader.py"
        inp.registry["organs"]["prime"]["reads_now"] = name
        inp.registry["organs"]["prime"].pop("exempt_read", None)  # prime reads the now since patch 3
        errs = seam.check(inp)
        assert (errs == []) is ok, (name, errs)


def test_an_organ_may_not_hold_a_claim_and_its_exemption(real, tmp_path):
    (tmp_path / "reader.py").write_text("from orion.temporal_self.now import build_now, record_use\n")
    inp = planted(real, repo_root=tmp_path)
    inp.registry["organs"]["prime"]["reads_now"] = "reader.py"
    inp.registry["organs"]["prime"]["exempt_read"] = "planted"  # and an exemption beside it
    inp.registry["organs"]["reverie"]["exempt_emit"] = "why"  # it emits
    errs = seam.check(inp)
    assert any("'prime' both names reads_now and is exempt" in e for e in errs)
    assert any("'reverie' both emits and is exempt" in e for e in errs)


def test_a_stale_channel_entry_fails(real):
    inp = planted(real)
    # Keep the real exemptions: replacing them would unregister a channel added on this branch.
    inp.registry["exempt_channels"] = {**(inp.registry.get("exempt_channels") or {}), "orion:no:such:channel": "why"}
    assert seam.check(inp) == ["channel 'orion:no:such:channel' is named in config/integration/organs.yaml "
                               "but does not exist; remove it."]


def test_a_claim_on_a_producer_that_does_not_exist_fails(real):
    inp = planted(real)
    inp.registry["organs"]["memory"]["workflows"].append("no.such.workflow")
    errs = seam.check(inp)
    assert errs == ["workflow 'no.such.workflow' is named in config/integration/organs.yaml but does not exist; remove it."]


def test_a_producer_claimed_twice_fails(real):
    inp = planted(real)
    inp.registry["organs"]["dream"]["families"].append("thought.reverie")
    assert any("claimed by 2 organs" in e for e in seam.check(inp))


def test_new_exemptions_are_listed_for_the_reviewer(real):
    inp = planted(real, base_registry=copy.deepcopy(real.registry))
    assert seam.new_exemptions(inp) == []
    inp.registry["exempt_workflows"]["project.step"] = "why"
    assert seam.new_exemptions(inp) == ["exempt_workflows.project.step: why"]


# ------------------------------------------------------------------ rule 7: every organ acts under its own name


def scan_with(real, actors=None, unresolved=None):
    return ActScan(actors={**real.act_scan.actors, **(actors or {})}, unresolved=[*real.act_scan.unresolved, *(unresolved or [])])


def test_the_real_scan_reads_every_act_call(real):
    assert {e for e, _ in real.act_scan.unresolved} == set(PASS_THROUGH)
    # One of each way an actor is written: literal, constant, imported constant, module attribute, if/else, 2nd positional.
    assert {"hub.outreach", "hub.promise", "vision.room_arrival", "orion.watch_choice", "thought.painting",
            "thought.dream_hop", "durable.letter_chore"} <= set(real.act_scan.actors)
    assert any("day_letter.py" in s for s in real.act_scan.actors["prime"])


def test_a_new_organ_with_no_word_about_acts_fails(real):
    inp = planted(real)
    inp.registry["organs"]["new_organ"] = {"temporal_sources": [], "exempt_emit": "why", "reads_now": None, "exempt_read": "why"}
    errs = seam.check(inp)
    assert len(errs) == 1 and "organ 'new_organ' has none of acts, exempt_acts, owed_acts" in errs[0]
    inp.registry["organs"]["new_organ"]["exempt_acts"] = "it only counts"
    assert seam.check(inp) == []


def test_an_organ_has_only_one_word_about_acts_and_a_reason(real):
    inp = planted(real)
    inp.registry["organs"]["prime"]["exempt_acts"] = "why"
    inp.registry["organs"]["feeling"]["exempt_acts"] = " "
    del inp.registry["organs"]["reading"]["acts"]
    inp.registry["organs"]["dream"]["acts"] = "dream.cycle"  # a string, not a list
    errs = seam.check(inp)
    assert len(errs) == 4
    assert any("'prime' has acts and exempt_acts" in e for e in errs)
    assert any("'feeling': exempt_acts" in e and "no reason" in e for e in errs)
    assert any("'reading' has none of" in e for e in errs)
    assert any("'dream': acts" in e and "must be a list" in e for e in errs)


def test_owed_acts_only_shrinks(real):
    base = copy.deepcopy(real.registry)
    inp = planted(real, base_registry=base)
    assert seam.check(inp) == []
    # A new organ cannot start by owing.
    inp.registry["organs"]["new_organ"] = {"temporal_sources": [], "exempt_emit": "why", "reads_now": None,
                                           "exempt_read": "why", "owed_acts": "later"}
    errs = seam.check(inp)
    assert len(errs) == 1 and "'new_organ' owes acts now" in errs[0] and "only shrinks" in errs[0]
    # Nor can an organ that acted, or never would, go back to owing.
    del inp.registry["organs"]["new_organ"]
    inp.registry["organs"]["feeling"] = {**base["organs"]["feeling"], "owed_acts": "later"}
    del inp.registry["organs"]["feeling"]["exempt_acts"]
    assert [e for e in seam.check(inp) if "'feeling' owes acts now" in e]
    # An organ may pay a part and still say what it owes, with a reason.
    part = planted(real, base_registry=base, act_scan=scan_with(real, {"thought.reverie": ["x.py:1"]}))
    part.registry["organs"]["reverie"]["acts"] = ["thought.reverie"]
    assert seam.check(part) == [] and seam.dropped_acts(part) == []
    part.registry["organs"]["reverie"]["owed_acts"] = " "
    assert [e for e in seam.check(part) if "'reverie': owed_acts" in e and "no reason" in e]
    # Paying the debt passes.
    paid = planted(real, base_registry=base, act_scan=scan_with(real, {"thought.reverie": ["x.py:1"]}))
    del paid.registry["organs"]["reverie"]["owed_acts"]
    paid.registry["organs"]["reverie"]["acts"] = ["thought.reverie"]
    assert seam.check(paid) == []


def test_a_debt_or_an_act_that_leaves_the_list_is_shown_to_the_reviewer(real):
    base = copy.deepcopy(real.registry)
    inp = planted(real, base_registry=base)
    assert seam.dropped_acts(inp) == []
    organs = inp.registry["organs"]
    organs["reverie"]["exempt_acts"] = organs["reverie"].pop("owed_acts")  # a debt declared void, with no code
    organs["play"]["acts"].remove("orion.watch_choice")  # an act that never had a row, deleted
    organs["camera"]["acts"].remove("vision.ask")
    organs["camera"]["retired_acts"] = {"vision.ask": {"last": date(2026, 12, 1), "why": "x"}}  # retired is not gone
    assert seam.dropped_acts(inp) == ["act orion.watch_choice (play)", "owed_acts of reverie"]
    assert [e.split(":")[0] for e in seam.new_exemptions(inp)] == ["organs.camera.retired_acts.vision.ask", "organs.reverie.exempt_acts"]


def test_the_ratchet_waits_for_a_base_that_has_the_fields(real):
    base = copy.deepcopy(real.registry)
    for spec in base["organs"].values():
        for key in seam.ACT_KEYS:
            spec.pop(key, None)
    assert seam.check(planted(real, base_registry=base)) == []


def test_an_act_no_organ_claims_fails_and_names_the_place(real):
    errs = seam.check(planted(real, act_scan=scan_with(real, {"hub.new_thing": ["services/orion-hub/scripts/x.py:9"]})))
    assert len(errs) == 1 and "'hub.new_thing'" in errs[0] and "services/orion-hub/scripts/x.py:9" in errs[0]


def test_a_claim_on_an_act_nobody_builds_and_a_double_claim_fail(real):
    inp = planted(real)
    inp.registry["organs"]["prime"]["acts"].append("prime.never_built")
    inp.registry["organs"]["chat"]["acts"].append("vision.ask")
    errs = seam.check(inp)
    assert len(errs) == 2
    assert any("'prime.never_built' is claimed by prime" in e and "no code builds" in e for e in errs)
    assert any("'vision.ask' is claimed by 2 organs" in e for e in errs)


def test_an_act_whose_actor_cannot_be_read_fails_and_a_stale_pass_through_fails(real):
    errs = seam.check(planted(real, act_scan=scan_with(real, unresolved=[("orion/x.py::who()", "orion/x.py:3")])))
    assert len(errs) == 1 and errs[0].startswith("orion/x.py:3: cannot read which actor")
    gone = ActScan(actors=real.act_scan.actors, unresolved=real.act_scan.unresolved[1:])
    errs = seam.check(planted(real, act_scan=gone))
    assert len(errs) == 1 and real.act_scan.unresolved[0][0] in errs[0] and "no call uses" in errs[0]


def test_unproven_acts_need_a_claimed_actor_a_date_and_a_why(real):
    inp = planted(real)
    inp.registry["unproven_acts"] = {"no.such.actor": {"until": date(2027, 1, 1), "why": "x"},
                                     "prime": {"until": "2027-01-01", "why": "x"}, "vision.ask": {"until": date(2027, 1, 1)}}
    errs = seam.check(inp)
    assert len(errs) == 3 and any("no.such.actor" in e and "no organ claims" in e for e in errs)
    assert sum("needs until" in e for e in errs) == 2


def test_a_retired_act_keeps_its_organ_and_must_really_be_gone(real):
    inp = planted(real, base_registry=copy.deepcopy(real.registry))
    camera = inp.registry["organs"]["camera"]
    camera["retired_acts"] = {"vision.old": {"last": date(2026, 12, 1), "why": "renamed"}}
    assert seam.check(inp) == []
    assert [e.split(":")[0] for e in seam.new_exemptions(inp)] == ["organs.camera.retired_acts.vision.old"]
    camera["retired_acts"] = {"vision.ask": {"last": date(2026, 12, 1), "why": "x"}, "vision.old": {"last": "2026-12-01"}}
    errs = seam.check(inp)
    assert len(errs) == 2 and "'vision.ask'" in errs[0] and "still claimed" in errs[0]
    assert "'vision.old'" in errs[1] and "needs last" in errs[1]


def test_new_act_exemptions_are_listed_for_the_reviewer(real):
    base = copy.deepcopy(real.registry)
    del base["organs"]["feeling"]["exempt_acts"], base["organs"]["reverie"]["owed_acts"], base["unproven_acts"]["orion.watch_choice"]
    got = seam.new_exemptions(planted(real, base_registry=base))
    assert [g.split(":")[0] for g in got] == ["organs.feeling.exempt_acts", "organs.reverie.owed_acts", "unproven_acts.orion.watch_choice"]


def test_the_scan_follows_names_and_never_drops_a_call_it_cannot_read(tmp_path):
    def put(rel, text):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text)

    put("orion/names.py", "ACTOR = 'a.imported'\n")
    put("orion/chain.py", "from orion.names import ACTOR as AGAIN\n")
    put("services/svc/app/local.py", "WHO = 'a.service'\n")
    put("services/svc/app/acts.py", """
from orion.grammar.acts import build_act
from orion.chain import AGAIN
import orion.names as N
from app.local import WHO
from .local import WHO as REL
MINE = 'a.constant'
actor = 'a.shadowed'  # g's parameter hides it
def f(req, actor, rows):
    build_act(actor='a.literal'); build_act(actor=MINE); build_act(actor=AGAIN); acts.build_act(actor=N.ACTOR)
    ActV1(actor=WHO); ActV1(actor=REL)
    who = 'a.yes' if req else 'a.no'
    build_act(actor=who)
    RunActFamily('fam', 'a.family', 'make')
def g(actor, rows, **kw):
    build_act(actor=actor); build_act(**kw); build_act(actor=f'a.{actor}'); build_act(actor=missing)
    for r in rows:
        build_act(actor=r)
    half = 'a.half' if rows else actor
    build_act(actor=half)
""")
    put("services/svc/tests/helper.py", "build_act(actor='a.test')\n")
    put("services/svc/app/test_x.py", "build_act(actor='a.test')\n")
    put("scripts/tool.py", "build_act(actor='a.script')\n")
    put("orion/broken.py", "build_act(\n")
    got = scan(tmp_path)
    assert set(got.actors) == {"a.literal", "a.constant", "a.imported", "a.service", "a.yes", "a.no", "a.family", "a.script"}
    assert len(got.actors["a.imported"]) == 2 and len(got.actors["a.service"]) == 2
    here = "services/svc/app/acts.py::"
    assert sorted(e for e, _ in got.unresolved) == sorted(
        ["orion/broken.py::<file does not parse>", here + "actor", here + "<no actor=>", here + "f'a.{actor}'",
         here + "missing", here + "r", here + "half"])


@pytest.mark.parametrize("name, code, want", [
    ("a class constant wins inside its class", "A = 'mod'\nclass K:\n    A = 'cls'\n    x = build_act(actor=A)\n", {"cls"}),
    ("a method does not see it", "A = 'mod'\nclass K:\n    A = 'cls'\n    def m(self):\n        build_act(actor=A)\n", {"mod"}),
    ("a parameter hides a module", "import orion.names as N\ndef f(N):\n    build_act(actor=N.ACTOR)\n", None),
    ("a local import hides a constant", "A = 'x'\ndef f():\n    import q as A\n    build_act(actor=A)\n", None),
    ("a global set elsewhere", "A = 'x'\ndef s():\n    global A\n    A = 'y'\ndef f():\n    build_act(actor=A)\n", None),
    ("the service's own module first", "from scripts.w import A\nbuild_act(actor=A)\n", {"from.service"}),
    ("imported under another name", "from orion.grammar.acts import build_act as mk\nmk(actor='x')\n", None),
    ("assigned", "mk = build_act\nmk(actor='x')\n", None),
    ("passed on", "partial(build_act, actor='x')\n", None),
    ("subclassed", "class M(ActV1):\n    pass\nM(actor='x')\n", None),
    ("a type is not a use", "def f(a: ActV1) -> list[ActV1]:\n    d: dict[str, ActV1] = {}\n    return isinstance(a, ActV1) and [a]\n", set()),
])
def test_the_scan_reads_the_right_name_or_says_it_cannot(tmp_path, name, code, want):
    for rel, text in {"orion/names.py": "ACTOR = 'a'\n", "scripts/w.py": "A = 'from.root'\n",
                      "services/hub/scripts/w.py": "A = 'from.service'\n", "services/hub/app/x.py": code}.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text)
    got = scan(tmp_path)
    assert set(got.actors) == (want or set()), name
    assert bool(got.unresolved) is (want is None), (name, got.unresolved)


def test_the_registry_parses_for_the_now(real):
    from orion.integration.organs import load_organs

    reg = load_organs()
    assert set(reg.organs) == set(real.registry["organs"])


# ------------------------------------------------------------------ rules 9-11: mind-surface gates


def test_rule9_every_organ_has_a_valid_color_in_inner_sky_core(real):
    assert real.organ_colors is not None
    assert seam.check(planted(real, organ_colors=dict(real.organ_colors))) == []
    # Comments containing braces must not truncate parsing
    parsed = seam.parse_organ_colors("/* { not this } */\nvar ORGAN_COLORS = { // }\n  camera: '#3fa9ff', /* } */ body: '#ff8a5c' };")
    assert parsed == {"camera": "#3fa9ff", "body": "#ff8a5c"}
    # Missing color fails
    missing = {k: v for k, v in real.organ_colors.items() if k != "feeling"}
    errs = seam.check(planted(real, organ_colors=missing))
    assert len(errs) == 1 and "'feeling'" in errs[0] and "no color" in errs[0]
    # Invalid hex, stale organ, duplicate hex, fallback grey, too-close pair, and too-close to pursuit all fail
    bad = {**real.organ_colors, "feeling": "coral", "ghost_organ": "#123456",
           "chores": real.organ_colors["camera"].upper(), "wants": "#9aa3c7",
           "projects": "#3fa9fe", "rhythm": "#e63bfe"}
    errs = seam.check(planted(real, organ_colors=bad))
    assert any("'feeling'" in e and "invalid color" in e for e in errs)
    assert any("unknown organ 'ghost_organ'" in e for e in errs)
    assert any("'chores'" in e and "reuses color" in e for e in errs)
    assert any("'wants'" in e and "fallback grey" in e for e in errs)
    assert any("'projects'" in e and "too close (CIE Lab" in e for e in errs)
    assert any("'rhythm'" in e and "too close to pursuit" in e for e in errs)


def test_rule10_chronology_disposition_covers_active_kinds_and_matches_sources(real):
    inp = planted(real, arc_kinds=list(real.arc_kinds), arc_source_kinds=dict(real.arc_source_kinds),
                  folded_source_kinds=dict(real.folded_source_kinds),
                  experience_only_kinds=list(real.experience_only_kinds),
                  retired_kinds=list(real.retired_kinds),
                  code_retired_kinds=list(real.code_retired_kinds),
                  source_query_kinds=list(real.source_query_kinds),
                  today=date(2026, 12, 28))
    assert seam.check(inp) == []
    # Missing kind fails
    del inp.registry["chronology"]["experience_only"]["reading_turn"]
    errs = seam.check(inp)
    assert any("'reading_turn' has no chronology disposition" in e for e in errs)
    assert any("'reading_turn'" in e and "EXPERIENCE_ONLY_KINDS" in e for e in errs)
    # Invalid category, empty why, bad ArcKind, double-bucket, arcs.py mismatch, deferred expiry,
    # planned_promotions validation, and retired_kinds escape hatch all fail
    inp2 = planted(real, arc_kinds=list(real.arc_kinds), arc_source_kinds=dict(real.arc_source_kinds),
                   folded_source_kinds=dict(real.folded_source_kinds),
                   experience_only_kinds=list(real.experience_only_kinds),
                   retired_kinds=list(real.retired_kinds),
                   code_retired_kinds=["reverie_chain"],  # drift from mind_map retired_kinds
                   source_query_kinds=list(real.source_query_kinds) + ["reverie_chain"],  # active producer on retired kind
                   today=date(2027, 1, 20))  # past 2027-01-15 deadlines
    inp2.registry["chronology"]["experience_only"]["reading_turn"] = {"category": "bogus", "why": "~60/day without as_of"}
    inp2.registry["chronology"]["experience_only"]["feeling_transition"] = {"category": "deferred_arc", "why": "missing dates"}
    inp2.registry["chronology"]["experience_only"]["rest_transition"] = {
        "category": "deferred_arc", "since": date(2026, 12, 27), "until": date(2027, 6, 1), "why": ">90d without issue",
    }
    inp2.registry["chronology"]["unproven_arcs"]["roam"] = {
        "since": date(2026, 12, 28), "until": date(2027, 6, 1), "why": ">90d unproven without issue",
    }
    inp2.registry["chronology"]["unproven_arcs"]["review"] = {
        "since": date(2026, 12, 28), "until": date(2027, 1, 15), "why": "expired synthetic unproven arc",
    }
    inp2.registry["chronology"]["arcs"]["curiosity_run"] = "sleep"  # valid ArcKind, wrong vs arcs.py
    inp2.registry["chronology"]["folded"]["gpu_wait"] = "context"  # valid role, wrong vs arcs.py
    inp2.registry["chronology"]["folded"]["curiosity_run"] = "context"
    inp2.registry["chronology"]["planned_promotions"] = {
        "gpu_wait": {"target_arc": "wait", "why": "expired", "since": date(2026, 12, 27), "until": date(2027, 1, 15)},
        "not_folded": {"target_arc": "", "why": "", "since": "bad", "until": "2027-01-15"},
    }
    errs2 = seam.check(inp2)
    assert any("has category 'bogus'" in e for e in errs2)
    assert any("reading_turn" in e and "as_of: YYYY-MM-DD" in e for e in errs2)
    assert any("feeling_transition" in e and "needs since: YYYY-MM-DD" in e for e in errs2)
    assert any("feeling_transition" in e and "needs until: YYYY-MM-DD" in e for e in errs2)
    assert any("rest_transition" in e and "link a tracked GitHub issue" in e for e in errs2)
    assert any("unproven_arcs.roam" in e and "link a tracked GitHub issue" in e for e in errs2)
    assert any("unproven_arcs.review" in e and "expired on 2027-01-15" in e for e in errs2)
    assert any("planned_promotions.gpu_wait" in e and "expired on 2027-01-15" in e for e in errs2)
    assert any("planned_promotions.not_folded" in e and "currently in chronology.folded" in e for e in errs2)
    assert any("chronology.arcs.curiosity_run" in e and "ARC_SOURCE_KINDS" in e for e in errs2)
    assert any("chronology.folded.gpu_wait" in e and "FOLDED_SOURCE_KINDS" in e for e in errs2)
    assert any("'curiosity_run' appears in multiple chronology buckets" in e for e in errs2)
    assert any("expectation_verdict" in e and "RETIRED_KINDS" in e for e in errs2)
    assert any("reverie_chain" in e and "active SourceQuery" in e for e in errs2)
    # Malformed experience_only list must not crash new_exemptions()
    bad_exp = planted(real, base_registry=copy.deepcopy(real.registry))
    bad_exp.registry["chronology"]["experience_only"] = ["not-a-map"]
    assert isinstance(seam.new_exemptions(bad_exp), list)
    # New/changed experience_only and unproven_arcs entries surface in new_exemptions
    base = copy.deepcopy(real.registry)
    del base["chronology"]["experience_only"]["reading_turn"]
    del base["chronology"]["unproven_arcs"]["roam"]
    fresh = seam.new_exemptions(planted(real, base_registry=base))
    assert any(line.startswith("chronology.experience_only.reading_turn: [high_frequency as_of 2026-12-26]") for line in fresh)
    assert any(line.startswith("chronology.unproven_arcs.roam: [since 2026-12-28 -> until 2027-01-31 (34d)]") for line in fresh)
    # Changing since against the merge base is refused by Rule 10 (prevents resetting cumulative age)
    inp_reset = planted(real, arc_kinds=list(real.arc_kinds), arc_source_kinds=dict(real.arc_source_kinds),
                        folded_source_kinds=dict(real.folded_source_kinds),
                        experience_only_kinds=list(real.experience_only_kinds),
                        retired_kinds=list(real.retired_kinds),
                        code_retired_kinds=list(real.code_retired_kinds),
                        source_query_kinds=list(real.source_query_kinds),
                        base_registry=copy.deepcopy(real.registry),
                        today=date(2026, 12, 28))
    inp_reset.registry["chronology"]["experience_only"]["feeling_transition"]["since"] = date(2026, 12, 28)
    inp_reset.registry["chronology"]["unproven_arcs"]["roam"]["since"] = date(2026, 12, 29)
    errs_reset = seam.check(inp_reset)
    assert any("feeling_transition" in e and "changed since from 2026-12-27 to 2026-12-28" in e for e in errs_reset)
    assert any("unproven_arcs.roam" in e and "changed since from 2026-12-28 to 2026-12-29" in e for e in errs_reset)


def test_rule11_body_atlas_declared_services_exist_as_folders_or_compose_services(real, tmp_path):
    assert real.body_atlas_declared is not None
    assert seam.check(planted(real, body_atlas_declared=real.body_atlas_declared)) == []
    # Docker Compose !override tags must not cause a compose file to be skipped
    svc_dir = tmp_path / "services" / "orion-sample"
    svc_dir.mkdir(parents=True)
    (svc_dir / "docker-compose.yml").write_text(
        "services:\n  orion-override-svc:\n    command: !override ['echo', 'hi']\n", encoding="utf-8"
    )
    assert seam._compose_services(tmp_path) == ["orion-override-svc"]
    # Compose-only service (like orion-closet-env) passes in host_services
    ok_declared = {
        "compose_services": ["orion-closet-env"],
        "host_services": [("config/biometrics/node_catalog.yaml:unmonitored_nodes.pan-1", "orion-closet-env")],
        "writer_services": [("config/integration/postgres_table_writers.yaml:services.orion-hub", "orion-hub")],
    }
    assert seam.check(planted(real, body_atlas_declared=ok_declared)) == []
    # Unknown host service and unknown writer service both fail
    bad_declared = {
        "compose_services": [],
        "host_services": [("mesh-utilities/common/include_services_circe.txt", "orion-no-such-host-svc")],
        "writer_services": [("config/integration/postgres_table_writers.yaml:services.orion-ghost", "orion-ghost")],
    }
    errs = seam.check(planted(real, body_atlas_declared=bad_declared))
    assert len(errs) == 2
    assert any("orion-no-such-host-svc" in e for e in errs)
    assert any("orion-ghost" in e for e in errs)
