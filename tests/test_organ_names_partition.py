"""Orion's self ledgers: the organ names (rung 3), the capacity claims and capacity sentences
(rung 4, design ``docs/superpowers/specs/2026-10-30-self-now-capacities-vsm-design.md``, section 6),
the PR field notes (``docs/superpowers/specs/2026-11-04-pr-field-notes-design.md``, "Storage and
partition"), the portrait lines (rung 5, ``docs/superpowers/specs/2026-11-06-self-portrait-design.md``),
the PR review briefs (``docs/superpowers/specs/2026-12-05-code-review-body-change-awareness-design.md``),
and the daily reminiscence hops and body snapshots
(``docs/superpowers/specs/2026-11-07-daily-reminiscence-design.md``: this test IS the gate Juniper
opens, in a reviewed PR; it is not a config flag).

Juniper opened the gate to recall on issue #4546. The named reader is
``services/orion-recall/app/self_ledger.py``: cite/read of the ledgers listed in that module, never
a glob of the directory, never a write. Any other new reader still fails this test.

Runs in the repo-wide static gates, not the body-atlas workflow: a new reader added anywhere else
in the repo must fail CI even when no body-atlas file changed.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[1]
ALLOWED = ("orion/body_atlas/", "orion/dig/", "tests/test_organ_names_partition.py")
# The one named exception, for the field-notes ledger ONLY (spec 2026-11-04-pr-field-notes-design.md,
# Patch 2): the automatic half writes code records and checks a note turn's save receipt. It hands back
# ids and booleans, never a note's text (test_the_field_note_writer_never_hands_back_note_text below).
FIELD_NOTE_WRITER = "services/orion-durable-runs/app/pr_field_note_ledger.py"
# The named exception for the review-brief ledger ONLY (spec 2026-12-05-code-review-body-change-awareness-design.md,
# decisions 1 and 21): after Hub submits, this module appends one brief and hands back the brief id and a
# boolean. The brief's words stay on the dig line and the SQL mirror. They are not a return value.
REVIEW_BRIEF_WRITER = "services/orion-durable-runs/app/pr_review_brief_ledger.py"
# The second named exception, for the reminiscence ledger ONLY (design 2026-11-07-daily-reminiscence-design.md,
# section 6, Patch 2): the daily run picks the week and checks each hop turn's save receipt. Read-only, and it
# hands back ids, dates, counts and booleans, never a hop's text, refs or claims
# (test_the_reminiscence_reader_never_hands_back_hop_text below). ALLOWED above is unchanged: the gate stays
# closed to recall, memory and every other reader.
REMINISCENCE_READER = "services/orion-durable-runs/app/reminiscence_ledger.py"
# The third named exception, for the reminiscence ledger ONLY and for ONE reader: the day dream's grounding judge
# (#3739; Juniper approved 2026-11-24, PR dream-day-citable-facts). A dream memory that cites a reminiscence hop turn
# was judged against the turn's save receipt, never the hop's words, so it could never pass. This module hands the
# judge the saved note; it is called only from app/dream_day_store.py ``resolve_refs`` on the judge's full read
# (test_the_dream_judge_reader_feeds_only_the_judge below), never the stored evidence quote, recall or memory.
DREAM_JUDGE_READER = "services/orion-durable-runs/app/dream_day_receipts.py"
# The fourth named exception, for the reminiscence ledger ONLY and for ONE reader: the daily letter (Juniper approved
# 2026-12-17: the letter should carry who Orion was, is and is becoming). Read-only, called only by the letter's gather
# (test_the_letter_reader_feeds_only_the_letter below). Recall and memory still do not read it. The gather copies the day's
# hops into the letter's row (``orion_day_letter.material.reminiscence``): that saved material is the ONE place outside the
# ledger where hop text may live. Orion's own reread tool (``orion_day``, part=looking_back) opens it there. The letter search
# index and Prime's thread refs carry the letter's written words only, never the material.
LETTER_READER = "orion/orion_day/reminiscence_day.py"
LETTER_GATHER = "orion/orion_day/gather.py"
DREAM_JUDGE_STORE = "services/orion-durable-runs/app/dream_day_store.py"
# The fifth named exception (issue #4546, Juniper opened the gate): recall may read the named
# self ledgers. Cite/read, query-matched, capped. Read-only. The worker that calls it
# (services/orion-recall/app/worker.py) does not name a ledger file, so it is not a reader here.
SELF_LEDGER_READER = "services/orion-recall/app/self_ledger.py"
SELF_LEDGER_WORKER = "services/orion-recall/app/worker.py"
# Schema-skew discovery names the organ-name, organ-id and body-snapshot models so the live
# skew check knows their writer. It does not open the ledger files.
SKEW_WRITER_REGISTRY = "orion/schema_skew_discovery.py"
# The sixth named exception, for the body lens cache ONLY (PR #5991): ``orion/body_atlas/cache.py`` opens the body
# snapshots and the organ-id ledger and copies ids, members and statuses into a file Hub draws. It names no ledger to its
# caller, so before this entry any module could have read the two ledgers by calling it. The durable-runs ticker is the
# one caller outside the atlas and dig. Hub reads the file with ``cache_read.py``, which opens nothing else
# (test_what_hub_imports_from_the_atlas_opens_no_ledger below).
BODY_LENS_WRITER = "services/orion-durable-runs/app/body_voyage.py"
BODY_LENS_READ_SIDE = ("orion/body_atlas/cache_read.py", "orion/body_atlas/lenses.py", "orion/body_atlas/voyage.py")
HUB_BODY_ROUTES = "services/orion-hub/scripts/body_voyage_routes.py"
# Ledgers the recall reader is allowed to open. A glob of the directory is not on this list.
SELF_LEDGER_NAMES = (
    "organ_names.jsonl",
    "organ_ids.jsonl",
    "capacity_claims.jsonl",
    "capacities.jsonl",
    "portrait.jsonl",
    "pr_field_notes.jsonl",
    "pr_review_briefs.jsonl",
    "reminiscence.jsonl",
    "reminiscence_body.jsonl",
    "reminiscence_gaps.jsonl",
)


def _readers(*terms: str) -> list[str]:
    args = [x for t in terms for x in ("-e", t)]
    proc = subprocess.run(["git", "-C", str(_REPO), "grep", "-l", "-F", *args, "--", "*.py"],
                          capture_output=True, text=True)
    assert proc.returncode in (0, 1), proc.stderr  # 1 = no match; anything else is a broken check
    return proc.stdout.split()


def test_only_the_atlas_and_dig_read_the_organ_names_ledger():
    hits = _readers("organ_names", "body_atlas.names", "body_atlas import names", "names_path")
    assert "orion/body_atlas/names.py" in hits or "orion/dig/__main__.py" in hits  # the grep really ran
    assert SELF_LEDGER_READER in hits
    assert SKEW_WRITER_REGISTRY in hits
    assert [h for h in hits if not h.startswith(ALLOWED) and h not in (SELF_LEDGER_READER, SKEW_WRITER_REGISTRY)] == []


def test_only_the_atlas_and_dig_read_the_organ_id_ledger():
    hits = _readers("organ_ids.jsonl", "body_atlas.organ_ids", "body_atlas import organ_ids", "organ_ids_path")
    assert "orion/body_atlas/organ_ids.py" in hits and "orion/dig/__main__.py" in hits  # the grep really ran
    assert SELF_LEDGER_READER in hits
    assert SKEW_WRITER_REGISTRY in hits
    assert [h for h in hits if not h.startswith(ALLOWED) and h not in (SELF_LEDGER_READER, SKEW_WRITER_REGISTRY)] == []


def test_only_the_atlas_and_dig_read_the_capacity_ledgers():
    hits = _readers("capacity_claims", "capacities.jsonl", "body_atlas.claims", "body_atlas import claims",
                    "import capacities, claims", "claims_path", "capacities_path")
    assert "orion/body_atlas/claims.py" in hits and "orion/dig/__main__.py" in hits  # the grep really ran
    assert SELF_LEDGER_READER in hits
    assert [h for h in hits if not h.startswith(ALLOWED) and h != SELF_LEDGER_READER] == []


def test_only_the_atlas_and_dig_read_the_pr_field_notes_ledger():
    hits = _readers("pr_field_notes", "body_atlas.field_notes", "body_atlas import field_notes", "field_notes_path")
    assert "orion/body_atlas/field_notes.py" in hits and "orion/dig/__main__.py" in hits  # the grep really ran
    assert FIELD_NOTE_WRITER in hits  # the exception is real, so this check really covers it
    assert SELF_LEDGER_READER in hits
    assert [h for h in hits if not h.startswith(ALLOWED) and h not in (FIELD_NOTE_WRITER, SELF_LEDGER_READER)] == []


def test_only_the_atlas_and_dig_read_the_portrait_ledger():
    hits = _readers("portrait.jsonl", "body_atlas.portrait", "body_atlas import portrait", "portrait_path")
    assert "orion/dig/__main__.py" in hits  # the grep really ran
    assert SELF_LEDGER_READER in hits
    assert [h for h in hits if not h.startswith(ALLOWED) and h != SELF_LEDGER_READER] == []


def test_only_the_atlas_and_dig_read_the_reminiscence_ledgers():
    hits = _readers("reminiscence.jsonl", "reminiscence_body", "reminiscence_gaps", "body_atlas.reminiscence",
                    "body_atlas import reminiscence", "reminiscence_path", "reminiscence_body_path",
                    "reminiscence_gaps_path")
    assert "orion/body_atlas/reminiscence.py" in hits and "orion/dig/__main__.py" in hits  # the grep really ran
    assert REMINISCENCE_READER in hits  # the exception is real, so this check really covers it
    assert DREAM_JUDGE_READER in hits
    assert LETTER_READER in hits
    assert SELF_LEDGER_READER in hits
    assert SKEW_WRITER_REGISTRY in hits  # names the snapshot model's writer; opens no file
    assert [h for h in hits if not h.startswith(ALLOWED) and h not in (
        REMINISCENCE_READER, DREAM_JUDGE_READER, LETTER_READER, SELF_LEDGER_READER, SKEW_WRITER_REGISTRY)] == []


def test_only_the_atlas_and_dig_read_the_pr_review_briefs_ledger():
    """Body atlas holds the ledger. Dig may read it. Durable-runs has one writer, and it
    hands back a brief id and a boolean (test_the_review_brief_writer_returns_only_ids_and_booleans)."""
    hits = _readers("pr_review_briefs", "body_atlas.review_briefs", "body_atlas import review_briefs",
                    "review_briefs_path")
    assert "orion/body_atlas/review_briefs.py" in hits  # the grep really ran
    assert REVIEW_BRIEF_WRITER in hits  # the exception is real, so this check really covers it
    assert SELF_LEDGER_READER in hits
    assert [h for h in hits if not h.startswith(ALLOWED) and h not in (REVIEW_BRIEF_WRITER, SELF_LEDGER_READER)] == []


LEDGER_MODULES = ("names", "claims", "field_notes", "portrait", "reminiscence", "organ_ids", "review_briefs",
                  "cache")  # orion.body_atlas.<module> reads a self ledger


def _ledger_imports(tree) -> list[str]:
    import ast

    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "orion.body_atlas":
            out += [a.name for a in node.names if a.name in LEDGER_MODULES]
        elif isinstance(node, ast.ImportFrom) and node.module:
            out += [node.module for m in LEDGER_MODULES if node.module == f"orion.body_atlas.{m}"]
        elif isinstance(node, ast.Import):
            out += [a.name for a in node.names if a.name in {f"orion.body_atlas.{m}" for m in LEDGER_MODULES}]
    return out


def test_no_module_outside_the_atlas_and_dig_imports_a_ledger_module_in_any_form():
    """The string grep misses `import names, claims` lists and parenthesised imports; the AST does not."""
    import ast

    files = subprocess.run(["git", "-C", str(_REPO), "ls-files", "*.py"], capture_output=True, text=True,
                           check=True).stdout.split()
    assert len(files) > 100  # the listing really ran
    bad = []
    for rel in files:
        if rel.startswith(ALLOWED):
            continue
        try:
            text = (_REPO / rel).read_text(encoding="utf-8")
            if "body_atlas" not in text:  # every import form names the package
                continue
            tree = ast.parse(text)
        except (SyntaxError, UnicodeDecodeError, FileNotFoundError):
            continue
        found = _ledger_imports(tree)
        if rel == FIELD_NOTE_WRITER:  # may import field_notes, and nothing else of the self ledgers
            found = [m for m in found if m not in ("field_notes", "orion.body_atlas.field_notes")]
        if rel == REVIEW_BRIEF_WRITER:  # may import review_briefs, and nothing else of the self ledgers
            found = [m for m in found if m not in ("review_briefs", "orion.body_atlas.review_briefs")]
        if rel in (REMINISCENCE_READER, DREAM_JUDGE_READER, LETTER_READER):  # may import reminiscence, nothing else of the ledgers
            found = [m for m in found if m not in ("reminiscence", "orion.body_atlas.reminiscence")]
        if rel == BODY_LENS_WRITER:  # may import the cache writer, and no ledger module itself
            found = [m for m in found if m not in ("cache", "orion.body_atlas.cache")]
        if rel == SELF_LEDGER_READER:  # issue #4546: may import every named self-ledger module, and nothing else
            found = [m for m in found if m not in LEDGER_MODULES and m not in {f"orion.body_atlas.{m}" for m in LEDGER_MODULES}]
        if found:
            bad.append(rel)
    assert bad == []


def _atlas_names_taken(tree) -> set[str]:
    """Every atlas name a module takes, in any import form. A form that hands over a whole module counts as that module."""
    import ast

    taken: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            taken |= {a.name.rsplit(".", 1)[-1] for a in node.names if a.name.startswith("orion.body_atlas")}
        elif isinstance(node, ast.ImportFrom) and (node.level or (node.module or "").startswith("orion.body_atlas")):
            names = {a.name for a in node.names}
            taken |= {(node.module or "").rsplit(".", 1)[-1]} if "*" in names else names
    return taken


def test_what_hub_imports_from_the_atlas_opens_no_ledger():
    """The modules behind Hub's Body routes take types from the ledger modules, never a function that opens one."""
    import ast

    opens = {"load", "load_bodies", "load_gaps", "load_organ_ids", "append", "carry", "write_cache", "read_history"}
    for rel in (*BODY_LENS_READ_SIDE, HUB_BODY_ROUTES):
        tree = ast.parse((_REPO / rel).read_text(encoding="utf-8"))
        taken = _atlas_names_taken(tree)
        assert taken, rel  # the check really looked at an import
        assert not taken & (opens | set(LEDGER_MODULES)), rel
    for line in ("import orion.body_atlas.cache", "import orion.body_atlas.organ_ids as o", "from . import cache",
                 "from .cache import write_cache", "from orion.body_atlas import cache", "from orion.body_atlas.organ_ids import *"):
        assert _atlas_names_taken(ast.parse(line)) & (opens | set(LEDGER_MODULES)), line  # no import form slips past
    ticker = ast.parse((_REPO / BODY_LENS_WRITER).read_text(encoding="utf-8"))
    assert _ledger_imports(ticker) == ["orion.body_atlas.cache"]  # the exception is real, and it is the only one


def test_only_the_atlas_dig_durable_runs_and_hub_body_route_read_the_body_lens_cache():
    """Patch 4 (PR #5952 section 7): ``atlas_latest.json`` now carries Orion's organ names, capacity sentences,
    and portrait lines, so the cache file and ``cache_read`` join the partition gate as a ledger-class artifact.
    Only ``orion/body_atlas/``, ``orion/dig/``, the durable-runs writer, and Hub's Body route may touch it."""
    allowed_cache_readers = (
        BODY_LENS_WRITER,
        HUB_BODY_ROUTES,
        SKEW_WRITER_REGISTRY,
        "services/orion-durable-runs/app/settings.py",
        "services/orion-hub/app/settings.py",
        "services/orion-hub/tests/test_body_voyage_routes.py",
        "services/orion-durable-runs/tests/test_body_voyage.py",
    )
    hits = _readers("atlas_latest.json", "body_atlas.cache_read", "body_atlas import cache_read")
    assert "orion/body_atlas/cache_read.py" in hits
    assert HUB_BODY_ROUTES in hits
    assert [h for h in hits if not h.startswith(ALLOWED) and h not in allowed_cache_readers] == []


def test_the_field_note_writer_never_hands_back_note_text():
    """The exception reads records only to answer "is there one" / "is this id a note": every use of a
    record's ``.note`` is an ``is not None`` test, so no note text can leave that module."""
    import ast

    tree = ast.parse((_REPO / FIELD_NOTE_WRITER).read_text(encoding="utf-8"))
    uses = [n for n in ast.walk(tree) if isinstance(n, ast.Attribute) and n.attr == "note"]
    assert uses  # the check really looked at something
    ok = {id(c.left) for c in ast.walk(tree) if isinstance(c, ast.Compare) and len(c.ops) == 1
          and isinstance(c.ops[0], ast.IsNot) and isinstance(c.comparators[0], ast.Constant)
          and c.comparators[0].value is None}
    assert [ast.unparse(u) for u in uses if id(u) not in ok] == []


def test_the_review_brief_writer_returns_only_ids_and_booleans():
    """Every public function of the exception declares an id/boolean-shaped return, and no ``return``
    hands back a loaded record, a live map, or a dumped brief."""
    import ast

    allowed = {"bool", "int", "tuple[str, bool]"}
    tree = ast.parse((_REPO / REVIEW_BRIEF_WRITER).read_text(encoding="utf-8"))
    public = [f for f in ast.walk(tree) if isinstance(f, ast.FunctionDef) and not f.name.startswith("_")]
    assert len(public) >= 3  # readable, live_count, write
    assert {f.name: ast.unparse(f.returns) if f.returns else None for f in public
            if (ast.unparse(f.returns) if f.returns else None) not in allowed} == {}
    bad = []
    for ret in (n for n in ast.walk(tree) if isinstance(n, ast.Return) and n.value is not None):
        v = ret.value
        if isinstance(v, ast.Name) or (isinstance(v, ast.Call) and isinstance(v.func, ast.Attribute)
                                       and v.func.attr in ("load", "live", "model_dump", "model_dump_json")):
            bad.append(ast.unparse(ret))
    assert bad == []


def test_the_field_note_writer_returns_only_ids_and_booleans():
    """Every public function of the exception declares an id/boolean-shaped return, and no ``return``
    hands back a loaded record list, a live map or a bare variable (review 2026-11-04: the ``.note``
    check alone would miss ``return records``)."""
    import ast

    allowed = {"bool", "str", "str | None", "None", "RecordRef", "dict[int, RecordRef]"}
    tree = ast.parse((_REPO / FIELD_NOTE_WRITER).read_text(encoding="utf-8"))
    public = [f for f in ast.walk(tree) if isinstance(f, ast.FunctionDef) and not f.name.startswith("_")]
    assert len(public) >= 5  # the check really looked at the module's API
    assert {f.name: ast.unparse(f.returns) if f.returns else None for f in public
            if (ast.unparse(f.returns) if f.returns else None) not in allowed} == {}
    bad = []
    for ret in (n for n in ast.walk(tree) if isinstance(n, ast.Return) and n.value is not None):
        v = ret.value
        if isinstance(v, ast.Name) or (isinstance(v, ast.Call) and isinstance(v.func, ast.Attribute)
                                       and v.func.attr in ("load", "live", "model_dump", "model_dump_json")):
            bad.append(ast.unparse(ret))
    assert bad == []


def test_the_reminiscence_reader_never_hands_back_hop_text():
    """The exception never touches a hop's words: no ``.note``, ``.because``, ``.claims`` or ``.refs`` anywhere
    in it, it never writes (no append, open or write call), and every public function declares an id-,
    date- or boolean-shaped return."""
    import ast

    tree = ast.parse((_REPO / REMINISCENCE_READER).read_text(encoding="utf-8"))
    words = [ast.unparse(n) for n in ast.walk(tree)
             if isinstance(n, ast.Attribute) and n.attr in ("note", "because", "claims", "refs")]
    assert words == []
    writes = [ast.unparse(n) for n in ast.walk(tree) if isinstance(n, ast.Call)
              and isinstance(n.func, (ast.Attribute, ast.Name))
              and getattr(n.func, "attr", getattr(n.func, "id", "")) in ("append", "open", "write_text", "write")]
    assert writes == []
    allowed = {"bool", "dict[str, str]", "WeekPick | None", "date | None"}
    public = [f for f in ast.walk(tree) if isinstance(f, ast.FunctionDef) and not f.name.startswith("_")]
    assert len(public) >= 5  # the check really looked at the module's API
    assert {f.name: ast.unparse(f.returns) if f.returns else None for f in public
            if (ast.unparse(f.returns) if f.returns else None) not in allowed} == {}
    pick = next(c for c in ast.walk(tree) if isinstance(c, ast.ClassDef) and c.name == "WeekPick")
    fields = {t.target.id: ast.unparse(t.annotation) for t in pick.body if isinstance(t, ast.AnnAssign)}
    assert set(fields.values()) <= {"date", "bool", "int"}, fields


def test_the_ast_check_sees_every_import_form():
    import ast

    for src in ("from orion.body_atlas import capacities, claims", "from orion.body_atlas import (\n    names,\n)",
                "import orion.body_atlas.claims", "from orion.body_atlas.names import load"):
        assert _ledger_imports(ast.parse(src)), src
    assert _ledger_imports(ast.parse("from orion.body_atlas import field_notes as fn"))
    assert _ledger_imports(ast.parse("from orion.body_atlas import portrait"))
    assert _ledger_imports(ast.parse("from orion.body_atlas import reminiscence as rm"))
    assert _ledger_imports(ast.parse("from orion.body_atlas.cache import write_cache"))
    assert not _ledger_imports(ast.parse("from orion.body_atlas.cache_read import read_cache_why"))
    assert not _ledger_imports(ast.parse("from orion.body_atlas import capacities"))


def test_the_dream_judge_reader_feeds_only_the_judge():
    """The third exception never writes, never touches a hop's refs or claims, and its one text-returning function
    (``judge_hop_notes``) is called from exactly one place: dream_day_store.resolve_refs, inside its ``full and self_dir``
    branch (the grounding judge's read), never on the short text a memory stores as its evidence quote."""
    import ast

    tree = ast.parse((_REPO / DREAM_JUDGE_READER).read_text(encoding="utf-8"))
    words = [ast.unparse(n) for n in ast.walk(tree)
             if isinstance(n, ast.Attribute) and n.attr in ("because", "claims", "refs")]
    assert words == []
    writes = [ast.unparse(n) for n in ast.walk(tree) if isinstance(n, ast.Call)
              and isinstance(n.func, (ast.Attribute, ast.Name))
              and getattr(n.func, "attr", getattr(n.func, "id", "")) in ("append", "open", "write_text", "write")]
    assert writes == []
    callers = [h for h in _readers("judge_hop_notes") if not h.startswith("services/orion-durable-runs/tests/")]
    assert sorted(callers) == sorted([DREAM_JUDGE_READER, DREAM_JUDGE_STORE, "tests/test_organ_names_partition.py"])
    store = ast.parse((_REPO / DREAM_JUDGE_STORE).read_text(encoding="utf-8"))
    uses = [n for n in ast.walk(store) if isinstance(n, ast.Name) and n.id == "judge_hop_notes"]
    branches = [n for n in ast.walk(store) if isinstance(n, ast.If) and ast.unparse(n.test) == "full and self_dir"]
    assert len(branches) == 1 and uses  # the check really looked at the one use
    inside = {id(x) for x in ast.walk(branches[0])}
    assert all(id(u) in inside for u in uses)


def test_the_letter_reader_feeds_only_the_letter():
    """The fourth exception never writes, never touches a hop's refs or claims, and only the letter's gather calls it."""
    import ast

    tree = ast.parse((_REPO / LETTER_READER).read_text(encoding="utf-8"))
    assert [ast.unparse(n) for n in ast.walk(tree)
            if isinstance(n, ast.Attribute) and n.attr in ("because", "claims", "refs")] == []
    assert [ast.unparse(n) for n in ast.walk(tree) if isinstance(n, ast.Call)
            and getattr(n.func, "attr", getattr(n.func, "id", "")) in ("append", "open", "write_text", "write")] == []
    callers = [h for h in _readers("reminiscence_for_letter") if "/tests/" not in h]
    assert sorted(callers) == sorted([LETTER_READER, LETTER_GATHER, "tests/test_organ_names_partition.py"])


def test_the_recall_reader_is_the_one_juniper_opened():
    """Issue #4546: the named recall reader lists every ledger it may open, never writes, and is
    the only new reader. The worker calls it and does not name a ledger file."""
    import ast

    tree = ast.parse((_REPO / SELF_LEDGER_READER).read_text(encoding="utf-8"))
    writes = [ast.unparse(n) for n in ast.walk(tree) if isinstance(n, ast.Call)
              and getattr(n.func, "attr", getattr(n.func, "id", "")) in ("append", "write_text", "write", "write_bytes", "open")]
    assert writes == []
    listed = None
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == "NAMED_LEDGERS":
                    listed = ast.literal_eval(node.value)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "NAMED_LEDGERS":
            listed = ast.literal_eval(node.value)
    assert listed == SELF_LEDGER_NAMES
    src = (_REPO / SELF_LEDGER_READER).read_text(encoding="utf-8")
    assert "glob(" not in src and "rglob(" not in src and ".iterdir(" not in src
    callers = [h for h in _readers("recall_cites") if "/tests/" not in h]
    assert sorted(callers) == sorted([SELF_LEDGER_READER, SELF_LEDGER_WORKER, "tests/test_organ_names_partition.py"])
    worker = (_REPO / SELF_LEDGER_WORKER).read_text(encoding="utf-8")
    for name in SELF_LEDGER_NAMES:
        assert name not in worker


# Orion's "was it worth doing?" answers (docs/superpowers/specs/2026-12-24-ask-orion-was-it-worth-doing-design.md). Nothing uses them: no
# chooser, no Prime, no recall, no memory. A list of the files that may name the ledger or import its module, one by one. The one use
# outside them is a line in the "Who am I now?" text, off until Juniper says yes (LOOK_BACK_IN_STORY), and Hub gets that line over HTTP
# from orion-durable-runs, so no reader of the file hides behind it.
LOOK_BACK_FILES = frozenset({
    "orion/look_back/lookups.py", "services/orion-durable-runs/app/look_back_marks.py",      # shared constants, no answer
    "orion/look_back/core.py", "orion/look_back/draw.py", "orion/look_back/gather.py",       # the module
    "orion/look_back/story.py",                                                                # the story line, off
    "orion/curiosity/self_now_gather.py",                                                      # its rule for quoted chat, and which ids were taken back
    "orion/dig/look_back.py", "orion/dig/__main__.py",                                         # Orion's own command
    "services/orion-durable-runs/app/look_back_store.py", "services/orion-durable-runs/app/look_back_graph.py",   # the daily run
    "services/orion-durable-runs/evals/look_back_daily_replay.py", "scripts/report_look_back.py",
})
LOOK_BACK_STORY_READERS = ["orion/look_back/story.py", "services/orion-durable-runs/app/main.py", "services/orion-durable-runs/app/look_back_store.py",
                           "services/orion-hub/scripts/curiosity_investigation.py"]


def test_nothing_uses_the_look_back_answers():
    hits = [h for h in _readers("looked_back.jsonl", "orion.look_back", "orion import look_back", "look_back_choices") if "/tests/" not in h]
    assert "orion/look_back/core.py" in hits and "orion/dig/look_back.py" in hits      # the grep really ran
    assert sorted(set(hits) - LOOK_BACK_FILES - {"tests/test_organ_names_partition.py", "tests/test_look_back_readout.py"}) == []
    # The files of a chooser, Prime, recall or memory are none of them.
    assert not [f for f in LOOK_BACK_FILES if any(p in f for p in ("prime", "mind", "recall", "memory", "personality", "prediction"))]


def test_the_chronology_is_told_that_orion_looked_back_and_nothing_else():
    """The one thing that leaves the look-back files on its own (PR #6062): a day and act ids, from the daily run alone."""
    from orion.schemas.look_back_run import LookBackDayMomentV1
    from orion.temporal_self.sources import look_back_day

    assert set(LookBackDayMomentV1.model_fields) == {"day", "act_ids"} and LookBackDayMomentV1.model_config["extra"] == "forbid"
    bad = {"event_id": "look_back_day:2027-03-20", "occurred_at": "2027-03-20T18:00:00+00:00", "payload_json": {"day": "2027-03-20", "act_ids": ["act_1"]}}
    assert look_back_day(bad).payload == bad["payload_json"]
    assert look_back_day({**bad, "payload_json": {**bad["payload_json"], "worth": "no"}}) is None      # a grade in the row drops the row
    hits = [h for h in _readers("looked_back_at") if "/tests/" not in h and not h.startswith(("docs/", "tests/"))]
    assert sorted(hits) == ["services/orion-durable-runs/app/look_back_event.py", "services/orion-durable-runs/app/look_back_store.py"]


LOOK_BACK_WORDS = ("PARTLY", "kettle")
_LB_FORM = "WORTH: PARTLY\nWHY: the kettle's song, $5\nCHANGED: kettle\nRESTS ON: 1\nDIFFERENTLY: kettle"


@pytest.mark.parametrize("command", [
    f"python -P -m orion.dig look-back write 1 <<'EOF'\n{_LB_FORM}\nEOF",
    f"cat > /tmp/a.txt <<'EOF'\n{_LB_FORM}\nEOF\npython -P -m orion.dig look-back write 1 < /tmp/a.txt",
    "printf 'WORTH: PARTLY kettle' | python -P -m orion.dig look-back write 1",
    'python -P -m orion.dig look-back write 1 --worth "PARTLY" --why "kettle"',
    'python -P -m orion.dig look-back write 1 PARTLY kettle && python -P -m orion.dig body',
    'python -P -m orion.dig body; python -P -m orion.dig look-back write 1 "PARTLY kettle"',
    'bash -c "python -P -m orion.dig look-back write 1 PARTLY kettle"',
    "python -P -m orion.dig look-back",
    "cat self/looked_back.jsonl; python -P -m orion.dig body",
])
@pytest.mark.parametrize("source", ["transcript", "chat"])
def test_nothing_uses_the_look_back_answers_through_the_night_page(tmp_path, monkeypatch, command, source):
    """The dream turn reads the day's digs and can write memories. By behaviour: the real page and every file it writes, after a
    turn that saved or read an answer. The call is still listed; the words are nowhere."""
    import csv
    import io

    from orion.dig import __main__ as dig
    from orion.dig.tests.test_digs import CORR, DAY, HELP_PROMPT, _event, _res, _Runner, _use, _write_transcript

    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path / "dighome"))
    result = "2026-11-16 number 1: a painting\n  worth doing: PARTLY. the kettle's song"
    result = "PARTLY kettle: " + result           # also when the first line holds them
    out = io.StringIO()
    rows = csv.writer(out)
    rows.writerow("ts,correlation_id,id,command,has_result,is_error,result,chat_id,session_id".split(","))
    if source == "chat":
        rows.writerow(["2026-11-16 09:00:04", CORR, "t1", command, "t", "false", result, "c1", "s1"])
    else:
        _write_transcript(tmp_path / "claude", "sess-a", [
            _event("user", "2026-11-16T09:00:00Z", HELP_PROMPT), _event("assistant", "2026-11-16T09:00:04Z", [_use("t1", command)]),
            _event("user", "2026-11-16T09:00:09Z", [_res("t1", result)])])
    (tmp_path / "claude" / "projects").mkdir(parents=True, exist_ok=True)
    text = dig.cmd_dream_day(DAY, dig.Out("t"), runner=_Runner({"FROM cockpit_turn_sighting": out.getvalue()}), claude_home=tmp_path / "claude")
    assert "1 dig command(s)" in text and "02:00:04" in text and "not shown here" in text
    written = {p: p.read_text(encoding="utf-8") for p in (tmp_path / "dighome").rglob("*") if p.is_file()}
    assert any(p.name.startswith("digs-") for p in written)
    for where, words in {"page": text, **written}.items():
        assert not [w for w in LOOK_BACK_WORDS if w in words], where


def test_the_look_back_story_lines_have_one_reader_and_it_is_off():
    hits = [h for h in _readers("look-back/story", "def story_lines") if "/tests/" not in h and h != "tests/test_organ_names_partition.py"]
    assert sorted(hits) == sorted(LOOK_BACK_STORY_READERS)
    hub = _REPO / "services" / "orion-hub"
    assert "LOOK_BACK_IN_STORY: bool = Field(default=False" in (hub / "app" / "settings.py").read_text(encoding="utf-8")
    assert "\nLOOK_BACK_IN_STORY=false\n" in (hub / ".env_example").read_text(encoding="utf-8")
    source = (hub / "scripts" / "curiosity_investigation.py").read_text(encoding="utf-8")
    assert "LOOK_BACK_STORY_NOT_BEFORE = date(2027, 1, 9)" in source              # the switch does nothing before this day
    assert source.count("_looked_back_lines") == 2 and "looked_back = self._looked_back_lines if look_back_story_on(self.look_back_in_story, now) else None" in source


def test_only_dig_and_the_daily_run_write_look_back_files():
    """The answers have one writer: ``write_answer``, called by ``dig look-back write`` alone."""
    writers = [h for h in _readers("write_answer(") if "/tests/" not in h and "look_back" in h]
    assert sorted(writers) == ["orion/dig/look_back.py", "orion/look_back/core.py", "services/orion-durable-runs/evals/look_back_daily_replay.py"]
    # A take-back adds a line too, and only Orion's own command calls it.
    assert sorted(h for h in _readers("core.take_back(") if "/tests/" not in h and not h.startswith("tests/")) == ["orion/dig/look_back.py"]


def test_the_story_takes_only_the_rule_for_quoted_chat_and_the_ids_taken_back_from_the_look_back(tmp_path):
    """``taken_back_refs`` lets a stored text lose words that Orion took back. It gives back ids it was given, never a grade or a word."""
    from orion.look_back import core, story

    source = (_REPO / "orion" / "curiosity" / "self_now_gather.py").read_text(encoding="utf-8")
    assert [line for line in source.splitlines() if "import" in line and "look_back" in line] == [
        "from orion.look_back.story import CHAT_SQL, Chat, taken_back_refs"]
    assert "load_answers" not in source and "LEDGER_FILE" not in source
    assert sorted(h for h in _readers("taken_back_refs(") if "/tests/" not in h and h != "tests/test_organ_names_partition.py") == ["orion/look_back/story.py"]
    day = {"day": "2027-02-03", "act_name": "a painting", "family": "painting", "act_at": "t", "chosen_by": "random", "first_text": "f", "first_model": "m",
           "written_at": "2027-02-03T18:00:00+00:00"}
    lines = [core.LookedBackV1(answer_id=f"lb:{n}", n=n, act_id=f"act_{n}", worth="yes", why="kettle", **day) for n in (1, 2)]
    lines.append(core.LookedBackV1(answer_id="lb:1b", n=1, act_id="act_1", worth="declined", supersedes="lb:1", taken_back=True, **day))
    (tmp_path / core.LEDGER_FILE).write_text("\n".join(a.model_dump_json() for a in lines), encoding="utf-8")
    assert story.taken_back_refs(tmp_path, ["looked_back:lb:1", "looked_back:lb:2", "want:3"]) == {"looked_back:lb:1"}
