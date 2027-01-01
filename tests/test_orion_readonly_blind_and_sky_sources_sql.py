"""Shape pins for scripts/sql/2026-12-02_orion_readonly_blind_arms_and_sky_sources.sql and its live gate
(issues #4190, #4085, #4123)."""
from __future__ import annotations

import importlib.util
import os
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SQL = (ROOT / "scripts/sql/2026-12-02_orion_readonly_blind_arms_and_sky_sources.sql").read_text()
BODY = "\n".join(line for line in SQL.splitlines() if not line.lstrip().startswith("--"))
EXPERIMENT_TABLES = ("dream_hypothesis", "dream_cycle", "prediction_intervention", "substrate_world_action_episodes",
                     "curiosity_offer_decisions", "substrate_signal_control_cells")


def _view(name: str) -> str:
    m = re.search(rf"CREATE OR REPLACE VIEW orion_scope\.{name} AS\s+SELECT (.+?)\s+FROM public\.{name};", BODY, re.S)
    assert m, name
    return m.group(1)


def _gate():
    spec = importlib.util.spec_from_file_location("gate", ROOT / "scripts/check_orion_readonly_blind_live.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_one_transaction_and_the_default_privilege_is_removed():
    assert BODY.strip().startswith("BEGIN;") and BODY.strip().endswith("COMMIT;")
    assert "ALTER DEFAULT PRIVILEGES FOR ROLE postgres IN SCHEMA public REVOKE SELECT ON TABLES FROM orion_readonly;" in BODY


def test_experiment_tables_are_revoked_and_never_granted_whole():
    for t in EXPERIMENT_TABLES:
        assert f"REVOKE ALL ON public.{t} FROM orion_readonly;" in BODY
        assert not re.search(rf"GRANT\s+SELECT\s+ON\s+public\.{t}\b", BODY)
    assert "temporal_self_event" not in BODY


def test_views_leave_the_arm_out():
    for name in ("personality_evidence", "attention_loop_outcome", "dream_day"):
        cols = [c.strip() for c in _view(name).split(",")]
        assert "arm" not in cols and "*" not in cols, name
        assert f"GRANT SELECT ON orion_scope.{name} TO orion_readonly;" in BODY
        assert f"REVOKE ALL ON public.{name} FROM orion_readonly;" in BODY
    assert "material" not in _view("dream_day")
    # A view without arm still leaked it (settlement_state); these two get no view at all.
    for name in ("prediction_intervention", "substrate_world_action_episodes"):
        assert f"DROP VIEW IF EXISTS orion_scope.{name};" in BODY
        assert f"VIEW orion_scope.{name} AS" not in BODY


def test_the_town_hold_plan_and_the_nested_curiosity_arm_are_closed():
    """#4278, #4302."""
    assert "REVOKE ALL ON public.prediction_experiment FROM orion_readonly;" in BODY
    assert "orion_scope.strip_arm_keys(meta) AS meta" in _view("personality_evidence")
    loops = _view("attention_loop_outcome")
    assert loops.count("orion_scope.strip_arm_keys(features_at_close)") == 2 and "END AS features_at_close" in loops
    hidden = {n.split(".", 1)[1] for n in _gate().REGISTRY.hidden_names()["attention_loop_outcome"]}
    assert set(re.search(r"ARRAY\[(.+?)\]", loops)[1].replace("'", "").split(", ")) == hidden - {"arm"}  # issue #4039
    assert "WHERE k !~ '^([A-Za-z0-9]+_)*arms?$'" in BODY  # the same name rule as the gate's KEY_RE
    mig = (ROOT / "services/orion-sql-db/manual_migration_prediction_v1.sql").read_text()
    grants = " ".join(_gate().granted_relations(mig))
    assert "prediction_experiment" not in grants and "prediction_intervention" not in grants


def test_no_grant_anywhere_opens_an_experiment_table():
    named = _gate().named_anywhere()
    for t in (*EXPERIMENT_TABLES, "prediction_experiment"):
        assert f"public.{t}" not in named, t


def test_gate_reads_every_grant_in_the_file():
    rels = _gate().granted_relations(SQL)
    assert "public.orion_metacog" in rels and "orion_scope.dream_day" in rels
    ws = _gate().granted_relations((ROOT / "scripts/sql/2026-12-02_grant_orion_readonly_working_set.sql").read_text())
    assert "public.journal_entries" in ws and "public.cockpit_turn_sighting" not in ws and len(ws) == 16


def test_the_sweep_finds_a_nested_or_renamed_arm_key_and_keeps_the_allowed_ones():
    g = _gate()
    t = ("public.t", "doc", "created_at", "table")
    sql = g.section_sql(t)
    assert "'#rows'" in sql and "now() - interval '1 day'" in sql
    assert "TABLESAMPLE SYSTEM (1) ORDER BY random() LIMIT 2000" in sql and "'\"self_inquiry\"'" in sql
    assert "FROM orion_scope.u LIMIT 2000" in g.section_sql(("orion_scope.u", "j", "", "view"))
    assert "interval" not in g.section_sql(t, full=True)
    # The SQL regex is POSIX ARE; Python's re reads these patterns the same way.
    rx = re.compile(g.KEY_RE)
    doc = ('{"choice_situation": {"curiosity_arm": "value_order"}, "design": {"arms": ["on"]}, "alarm": 1, '
           '"warm": 2, "payload": "{\\"arm\\": \\"control\\"}"}')
    assert sorted(m.group(1) for m in rx.finditer(doc)) == ["arm", "arms", "curiosity_arm"]
    # In Orion's own turn records only a structural key counts; quoted source code is text Orion already read.
    assert "public.cockpit_turn_sighting.raw" in g.TRANSCRIPT_COLUMNS
    assert g.KEY_RE_STRUCTURAL in g.section_sql(("public.cockpit_turn_sighting", "raw", "ts", "table"))
    assert g.KEY_RE_STRUCTURAL not in sql
    # A table over 1 GB gets 300 sampled rows and no time filter (a time filter there is a full scan).
    heavy = g.section_sql(("public.cockpit_turn_sighting", "raw", "ts", "table", "heavy"))
    assert "ORDER BY random() LIMIT 300" in heavy and "ORDER BY ts DESC LIMIT 300" in heavy and "interval" not in heavy and f"'{g.HEAVY_TIMEOUT_S - 5}s'" in heavy
    # Light rows: the column query says how many of the newest fit (NEWEST_BYTES).
    light = g.section_sql(("public.orion_turn_step", "step", "recorded_at", "table", "heavy", "5000"))
    assert "ORDER BY recorded_at DESC LIMIT 5000" in light and "ORDER BY random() LIMIT 300" in light
    structural = re.compile(g.KEY_RE_STRUCTURAL)
    assert [m.group(1) for m in structural.finditer(doc)] == ["curiosity_arm", "arms"]


def test_one_slow_column_costs_only_itself():
    g = _gate()
    cols = [("public.a", "j", "", "table"), ("public.b", "j", "", "table"),
            ("public.prediction_reachable_forecast", "fit", "", "table")]
    answers = {"public.a": (True, ["#rows|10", "curiosity_arm|3"]), "public.b": (False, []),
               "public.prediction_reachable_forecast": (True, ["#rows|5", "arm|17"])}

    def run(sql, full=False):
        return answers[next(r for r in answers if f"FROM {r} " in sql)]

    found, unswept, rows, retried = g.sweep(cols, run)
    assert found == ["public.a.j key curiosity_arm (3 matches)"] and unswept == ["public.b.j"] and rows == 15
    assert retried == 1


def test_an_unswept_column_is_tried_once_more_and_a_second_miss_stays_unswept():
    """Issue #4356: one slow column fails the gate, then the same column passes a minute later."""
    g = _gate()
    cols = [("public.a", "j", "", "table"), ("public.b", "j", "", "table")]
    calls = {"public.a": 0, "public.b": 0}

    def run(sql, full=False):
        rel = "public.a" if "FROM public.a " in sql else "public.b"
        calls[rel] += 1
        if rel == "public.b" and calls[rel] == 1:
            return False, []
        if rel == "public.b":
            return True, ["#rows|4", "arm|2"]
        return True, ["#rows|3"]

    found, unswept, rows, retried = g.sweep(cols, run, workers=4)
    assert calls == {"public.a": 1, "public.b": 2}
    assert unswept == [] and rows == 7 and retried == 1
    assert found == ["public.b.j key arm (2 matches)"]

    calls["public.b"] = 0

    def always_slow(sql, full=False):
        rel = "public.b" if "FROM public.b " in sql else "public.a"
        calls[rel] = calls.get(rel, 0) + 1
        if rel == "public.b":
            return False, []
        return True, ["#rows|1"]

    found, unswept, rows, retried = g.sweep(cols, always_slow, workers=4)
    assert calls["public.b"] == 2 and unswept == ["public.b.j"] and found == [] and rows == 1
    assert retried == 1


def test_the_second_try_gets_a_longer_limit_while_it_fits_and_the_run_ends_in_time(monkeypatch):
    """2026-12-31: orion_turn_step needed 13 to 30 s of disk reads against a limit of 20, twice in a row, and grants were refused.
    Every column here uses its whole limit. The run still ends under the cron's cap, and keeps what the first pass found."""
    g = _gate()
    short, long = g.SECTION_TIMEOUT_S - 5, g.HEAVY_TIMEOUT_S - 5
    clock = [0.0]
    monkeypatch.setattr(g.time, "monotonic", lambda: clock[0])
    limits: dict[str, list[int]] = {}

    def slow(sql, full=False):
        rel = re.search(r"FROM public\.(\w+) ", sql)[1]
        limit = int(re.search(r"statement_timeout = '(\d+)s'", sql)[1])
        limits.setdefault(rel, []).append(limit)
        if rel == "leak":
            return True, ["#rows|1", "arm|1"]
        clock[0] += limit
        return False, []

    cols = [("public.leak", "j", "", "table")] + [(f"public.t{i}", "j", "", "table") for i in range(8)]
    # Its second try comes with 40 s left: enough for a normal column, not for a heavy one.
    cols.insert(4, ("public.big", "j", "", "table", "heavy", "300"))
    found, unswept, _rows, retried = g.sweep(cols, slow, workers=1)
    assert found == ["public.leak.j key arm (1 matches)"] and len(unswept) == retried == 9
    assert limits["t0"] == [short, long] and [short, short] in limits.values()
    assert limits["big"] == [long]
    assert [u for u in unswept if "no time left" in u][-1:] and "public.big.j (no time left for a second try)" in unswept
    assert "public.t0.j" in unswept                                    # tried twice, too slow both times
    runner = (ROOT / "scripts/run_orion_readonly_blind_between_deploys.py").read_text()
    cap = int(re.search(r"^SWEEP_TIMEOUT_S = (\d+)$", runner, re.M)[1])
    assert clock[0] <= g.SWEEP_BUDGET_S <= cap - 100                   # the other reads of the check need time too


def test_a_first_pass_that_runs_out_of_time_stops_and_keeps_what_it_found(monkeypatch):
    """Orion's review 4: the budget stopped second tries only, so a slow first pass could still run into the cron's kill."""
    g = _gate()
    clock = [0.0]
    monkeypatch.setattr(g.time, "monotonic", lambda: clock[0])
    started: list[str] = []

    def slow(sql, full=False):
        started.append(re.search(r"FROM public\.(\w+)\b", sql)[1])
        if started[-1] == "leak":
            return True, ["#rows|1", "arm|1"]
        clock[0] += g.SECTION_TIMEOUT_S - 5
        return False, []

    cols = [("public.leak", "j", "", "table")] + [(f"public.t{i}", "j", "", "table") for i in range(60)]
    found, unswept, _rows, retried = g.sweep(cols, slow, workers=1)
    assert found == ["public.leak.j key arm (1 matches)"] and len(unswept) == 60
    assert clock[0] <= g.SWEEP_BUDGET_S and "public.t59" not in {f"public.{s}" for s in started}
    assert "public.t59.j (no time left to read it)" in unswept and "public.t0.j (no time left for a second try)" in unswept
    assert retried == len(started) - 1                                 # only what was read once can be read again
    started.clear()
    g.sweep(cols, slow, full=True, workers=1)
    assert len(started) == 61                                          # --full has no budget


def test_the_column_detail_names_the_time_column_or_says_there_is_none():
    g = _gate()
    detail: list[str] = []
    g.sweep([("public.a", "j", "expires_at", "table", "", ""), ("public.b", "j", "", "table", "heavy", "1262")],
            lambda sql, full=False: (True, ["#rows|3"]), detail=detail)
    assert detail[0].endswith(" newest_by=expires_at")
    assert detail[1].endswith(" newest_by=none (no usable time column: sampled rows only)")


def test_the_wiki_names_every_kind_that_stops_new_grants():
    text = (ROOT / ".agents/wiki/access.md").read_text()
    [line] = [ln for ln in text.splitlines() if ln.startswith("`failed` stops the standing yes")]
    stops = line.split("These kinds stop it", 1)[1].split(". ", 1)[0]
    assert set(re.findall(r"`([a-z_]+)`", stops)) == set(_gate().LABEL_KINDS)


def test_the_number_of_newest_rows_reaches_the_read_of_a_large_table():
    """The column query works it out, the sweep has to use it: a row cut to five fields falls back to 300 without a word."""
    g = _gate()
    fake, _run = _fake([])
    sent: list[str] = []
    g.problems(lambda q: ["public.big|j|created_at|table|heavy|4321"] if q == g.JSON_COLS_SQL else fake(q),
               lambda sql, full=False: sent.append(sql) or (True, ["#rows|1"]))
    assert len(sent) == 1 and "FROM public.big ORDER BY created_at DESC LIMIT 4321" in sent[0]


def test_the_sample_reads_the_column_only_for_the_rows_it_keeps():
    sql = _gate().section_sql(("public.t", "doc", "", "table"))
    assert "SELECT doc::text AS t FROM (SELECT doc FROM public.t TABLESAMPLE SYSTEM (1) ORDER BY random() LIMIT 2000) x" in sql


def test_fold_hides_an_omitted_output_column_and_leaves_the_filter_table():
    """Issue #5434: SELECT a.id AS renamed FROM a, b WHERE b.id = a.id assesses a, not b."""
    import base64

    g = _gate()
    tree = (
        "({QUERY :rtable ({RANGETBLENTRY :rtekind 0 :relid 9 :relkind v} "
        "{RANGETBLENTRY :rtekind 0 :relid 9 :relkind v} "
        "{RANGETBLENTRY :rtekind 0 :relid 10 :relkind r} "
        "{RANGETBLENTRY :rtekind 0 :relid 11 :relkind r}) "
        ":targetList ({TARGETENTRY :expr {VAR :varno 3 :varattno 1 :varlevelsup 0} "
        ":resname renamed :resjunk false}) "
        ":jointree {FROMEXPR :quals {VAR :varno 4 :varattno 1 :varlevelsup 0}}})"
    )
    blob = base64.b64encode(tree.encode()).decode()
    rows = [
        f"a|1|public.both|{blob}",
        "c|1|public.both|aa|1|id|10",
        "c|1|public.both|aa|2|a_only|10",
        "c|1|public.both|bb|1|id|11",
        "c|1|public.both|bb|2|b_only|11",
        "not a target row",
    ]
    hidden, uncovered, assessed = g.fold_target_list(
        ["public.aa.kept"],
        ["public.both (closed bases not assessed: aa, bb)",
         "orion_scope.outer (base is a view, not assessed: public.mid)"],
        rows,
    )
    assert hidden == ["public.aa.a_only", "public.aa.kept"]
    assert uncovered == [
        "public.both (closed bases not assessed: bb)",
        "orion_scope.outer (base is a view, not assessed: public.mid)",
    ]
    assert assessed == 1
    assert g.fold_target_list(["public.aa.kept"], ["leave me"], []) == (["public.aa.kept"], ["leave me"], 0)


def test_a_whole_row_reference_shows_the_table_and_lists_no_omitted_column():
    import base64

    g = _gate()
    g._taken_columns = lambda _text: {10: None}
    blob = base64.b64encode(b"x").decode()
    hidden, uncovered, assessed = g.fold_target_list(
        [],
        ["public.star (closed bases not assessed: star_t)"],
        [f"a|1|public.star|{blob}", "c|1|public.star|star_t|1|secret|10"],
    )
    assert hidden == [] and uncovered == [] and assessed == 1


def test_a_tree_that_does_not_parse_is_not_assessed():
    g = _gate()
    hidden, uncovered, assessed = g.fold_target_list(
        ["public.aa.kept"],
        ["public.both (closed bases not assessed: aa)"],
        ["a|1|public.both|%%%not-base64%%%", "c|1|public.both|aa|1|id|10"],
    )
    assert assessed == 0
    assert hidden == ["public.aa.kept"]
    assert uncovered == ["public.both (closed bases not assessed: aa)"]


def test_a_database_error_names_the_database_line():
    g = _gate()

    class _Boom(Exception):
        stderr = "ERROR: canceling statement due to statement timeout\n"

    class _BoomBytes(Exception):
        stderr = b"ERROR: canceling statement due to statement timeout\n"

    assert g._failure_text(_Boom()) == "ERROR: canceling statement due to statement timeout"
    assert g._failure_text(_BoomBytes()) == "ERROR: canceling statement due to statement timeout"
    assert g._failure_text(RuntimeError("Command ['docker', 'exec']")).startswith("Command")


def test_grants_mode_names_a_readable_relation_no_file_has(capsys):
    g = _gate()
    named = {"public.kept"}

    def read(q):
        return ["public.kept", "public.scratch", "public.pg_stat_statements"]

    assert g.main(["--grants"], read=read, named=named) == 1
    out = capsys.readouterr().out
    assert "failed reason=unnamed_grant" in out and "public.scratch" in out
    assert "pg_stat_statements" not in out
    assert g.main(["--grants"], read=lambda _q: ["public.kept"], named=named) == 0
    assert capsys.readouterr().out.strip() == "ok grants"


def test_the_grant_parser_stops_at_each_statement_and_skips_comments():
    g = _gate()
    sql = ("GRANT SELECT ON a, b TO writer;\nGRANT SELECT ON c TO orion_readonly;\n"
           "/* GRANT SELECT ON d TO orion_readonly; */\n-- GRANT SELECT ON e TO orion_readonly;\n"
           "GRANT SELECT ON TABLE orion_scope.f, g TO orion_readonly, other;")
    assert g.granted_relations(sql) == ["public.c", "orion_scope.f", "public.g"]


def _fake(arm_cols, default="0", readable=(), sweep=(True, ["#rows|1"]), fallback="0", viewdef="ok",
          view_strip=(), window="closed|0|7", mode="open|7|7", choices="ok", hidden=(), uncovered=(),
          reading="ok", reading_values="ok", ungranted_scope=(), statement_timeout=("statement_timeout=5min",),
          open_whole=(), row_marks=(), owner_rights=(), draws="0|0|0"):
    def read(q: str) -> list[str]:
        if "#owner_rights" in q:
            return list(owner_rights)
        if "#statement_timeout" in q:
            return list(statement_timeout)
        if "#open_whole" in q:
            return list(open_whole)
        if "#row_marks" in q:
            return list(row_marks) if "orion_scope.attention_loop_outcome" in q else []
        if "#targetlist" in q:
            return []
        if "#uncovered" in q:
            return list(uncovered)
        if "#scope_ungranted" in q:
            return list(ungranted_scope)
        if "#hidden" in q:
            return list(hidden)
        if "orion_scope.personality_choice" in q:
            return [choices]
        if "#reading_values" in q:
            return [reading_values]
        if "orion_scope.reading_comparison" in q:
            return [reading]
        if "exploration_mode" in q:
            return [mode]
        if "experience_blind_window" in q:
            return [window]
        if "t.ended_at IS NOT NULL" in q:
            return [draws]
        # The turn-record strip check and the bus-fallback view check both call pg_get_viewdef.
        if "strip_arm_keys" in q:
            return list(view_strip)
        if "pg_get_viewdef" in q:
            return [viewdef]
        if "bus_fallback_log_meta" in q:
            return [fallback]
        if "has_column_privilege('orion_readonly', format" in q:
            return list(arm_cols)
        if "'json'::regtype" in q:
            return ["public.t|doc|created_at|table"]
        if "pg_default_acl" in q:
            return [default]
        return list(readable)
    return read, (lambda _s, full=False: sweep)


def _all_granted():
    g = _gate()
    return {r for f in g.GRANT_FILES for r in g.granted_relations(f.read_text())}


def test_gate_passes_when_all_clear(capsys):
    g = _gate()
    rel = _all_granted()
    read, run = _fake([], readable=sorted(rel))
    assert g.main([], read, run, named=rel, host_runs_sql_db=lambda: True) == 0
    assert g.main(["--line"], read, run, named=rel, host_runs_sql_db=lambda: True) == 0
    assert capsys.readouterr().out.strip().splitlines()[-1] == (
        "ok columns=1 rows_read=1 hidden=0 uncovered=0 retried=0 assessed=0 known_open=0 "
        "arms_known=arousal_spell_understanding,cooling_act,feeling_transition_understanding,orion_self_test,personality_holdback,prime_holdback")


def test_a_function_that_reads_with_its_owners_rights_fails_the_gate(capsys):
    """None exists today. One that orion_readonly can call returns what its owner reads, and no grant shows it."""
    g = _gate()
    rel = _all_granted()
    read, run = _fake([], readable=sorted(rel), owner_rights=["public.lend()"])
    assert g.main(["--line"], read, run, named=rel, host_runs_sql_db=lambda: True) == 1
    out = capsys.readouterr().out
    assert "failed reason=owner_rights_function" in out and "public.lend()" in out
    assert "owner_rights_function" in g.LABEL_KINDS      # so the standing yes waits while one exists


def test_gate_skips_only_where_no_sql_db_should_run(capsys):
    g = _gate()
    assert g.main(["--line"], *_fake([]), named=set(), host_runs_sql_db=lambda: False) == 0
    assert capsys.readouterr().out.strip() == "skipped reason=no_sql_db_on_this_host"


def test_a_body_left_in_the_fallback_view_fails_the_gate(capsys):
    """The view's error is text, so the JSON arm sweep never sees a pasted body (issue #4954)."""
    g = _gate()
    rel = _all_granted()
    assert any(p.name == "2026-12-11_grant_orion_readonly_bus_fallback_meta.sql" for p in g.GRANT_FILES)
    for needle in ("{\"", "\"prompt\"", "prompt='", "reasoning_trace='", "\"arm\"",
                    "created_at_ts IS NULL", "length(error) > 300", "in kind", "in correlation_id"):
        assert needle in g.FALLBACK_TEXT_SQL, needle
    assert "kind,error,created_at_ts,correlation_id" in g.FALLBACK_VIEW_SQL
    assert "pg_get_viewdef" in g.FALLBACK_VIEW_SQL and "payload" in g.FALLBACK_VIEW_SQL
    read, run = _fake([], readable=sorted(rel), fallback="2")
    assert g.main(["--line"], read, run, named=rel, host_runs_sql_db=lambda: True) == 1
    assert "failed reason=fallback_text" in capsys.readouterr().out


def test_gate_fails_on_each_kind_of_problem(capsys):
    g = _gate()
    rel = _all_granted()
    cases = {
        "arm_column": _fake(["public.dream_hypothesis.arm"], readable=sorted(rel)),
        "arm_key": _fake([], readable=sorted(rel), sweep=(True, ["#rows|1", "arms|1"])),
        "default_grant": _fake([], default="1", readable=sorted(rel)),
        "grant_missing": _fake([], readable=sorted(rel - {"public.orion_metacog"})),
        "unnamed_grant": _fake([], readable=sorted(rel | {"public.secret_table"})),
        "unswept": _fake([], readable=sorted(rel), sweep=(False, [])),
        "fallback_view": _fake([], readable=sorted(rel), viewdef="no-left"),
        "choice_view": _fake([], readable=sorted(rel), choices="option fields"),
        "reading_view": _fake([], readable=sorted(rel), reading="definition"),
        "reading_values": _fake([], readable=sorted(rel), reading_values="values: decision"),
        "no_statement_timeout": _fake([], readable=sorted(rel), statement_timeout=()),
        "new_column": _fake([], readable=sorted(rel), open_whole=["orion_metacog.id", "orion_metacog.which_group"]),
        "row_mark": _fake([], readable=sorted(rel), row_marks=["features_at_close.terminal (8 rows)"]),
    }
    for kind, (read, run) in cases.items():
        assert g.main(["--line"], read, run, named=rel, host_runs_sql_db=lambda: True) == 1, kind
        assert f"failed reason={kind}" in capsys.readouterr().out, kind


def test_a_lost_column_fails_the_gate_though_its_table_still_reads(capsys):
    """Orion's review of PR #5977, round 3. The SQL itself runs in tests/test_play_ledger_pg.py."""
    g, rel = _gate(), _all_granted()
    fake, run = _fake([], readable=sorted(rel))
    asked = []

    def read(q):
        if "#named_columns" not in q:
            return fake(q)
        asked.append(q)
        return ["public.prediction_action_bet.shadow"]

    assert g.main(["--line"], read, run, named=rel, host_runs_sql_db=lambda: True) == 1
    assert capsys.readouterr().out.startswith(
        "failed reason=grant_column_missing problems=1 kinds=grant_column_missing first=orion_readonly cannot read "
        "public.prediction_action_bet.shadow (2026-12-25_grant_orion_readonly_prediction_action_bet.sql)")
    assert "('public.prediction_action_bet', 'shadow')" in asked[0] and "('public.chat_turn_path', " in asked[0]
    assert g.main([], read, run, named=rel, host_runs_sql_db=lambda: True) == 1
    assert "apply: python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-25_grant_orion_readonly_prediction_action_bet.sql" in capsys.readouterr().out
    # The whole table closed: one finding for the table, not one for each column.
    fake, run = _fake([], readable=sorted(rel - {"public.prediction_action_bet"}))
    assert [k for k, _ in g.problems(read, run, named=rel)] == ["grant_missing"]


def test_the_two_hourly_line_names_a_changed_reading_view_even_when_it_is_not_first(capsys):
    """Orion's review of PR #5799, round 2: the runner keeps only this line, so the kind must be in it."""
    g, rel = _gate(), _all_granted()
    seen = f"definition: md5 {'0' * 32}, Postgres 15.19"
    for extra, start in (({}, "failed reason=reading_view problems=1 kinds=reading_view first=the live "
                              f"orion_scope.reading_comparison is not what its grant file says ({seen}) columns="),
                         ({"choices": "option fields"}, "failed reason=choice_view problems=2 kinds=choice_view,reading_view first=")):
        read, run = _fake([], readable=sorted(rel), reading=seen, **extra)
        assert g.main(["--line"], read, run, named=rel, host_runs_sql_db=lambda: True) == 1
        assert capsys.readouterr().out.startswith(start)


def test_the_column_report_tells_a_label_clean_run_from_a_green_one(capsys):
    """Orion's review of PR #5230, round 2: a run that fails on a grant alone must still say no label was readable."""
    g = _gate()
    rel = _all_granted()
    grant_only = {"readable": sorted(rel | {"public.secret_table"})}
    for sweep, verdict in (((True, ["#rows|7"]), "LABELS clean: 0"), ((True, ["#rows|7", "arms|2"]), "LABELS NOT clean: "),
                           ((False, []), "LABELS NOT clean: ")):
        read, run = _fake([], sweep=sweep, **grant_only)
        assert g.main(["--columns"], read, run, named=rel, host_runs_sql_db=lambda: True) == 1
        out = capsys.readouterr().out
        assert verdict in out and "COLUMN " in out and " rule=" in out and "secret_table" in out
    assert [g.rule_for(c)[0] for c in ("public.orion_turn_step.step", "public.orion_session_turn.meta", "public.t.doc")] \
        == ["real-keys-only", "stored-json", "strict"]


def test_a_hidden_mark_fails_before_its_window_closes_and_a_still_hidden_one_after(capsys):
    """Issue #5155: which reads of the now were shuffled. Hidden until 100 are in, then open by itself."""
    rel = _all_granted()
    g = _gate()
    for window, base, code in (("closed|0|7", False, 0), ("open|7|7", False, 0), ("closed|2|7", False, 1),
                               ("open|0|7", False, 1), ("closed|0|7", True, 1)):
        readable = rel | ({"public.experience_shown_shuffle"} if base else set())
        read, run = _fake([], readable=sorted(readable), window=window)
        assert g.main(["--line"], read, run, named=readable, host_runs_sql_db=lambda: True) == code, (window, base)
        if code:
            assert "failed reason=blind_mark" in capsys.readouterr().out
    assert "public.experience_shown_shuffle" not in g.named_anywhere()


def test_a_draw_of_orion_s_own_test_is_hidden_until_its_test_has_ended(capsys):
    """Issue #3291. The query itself runs on Postgres in orion/self_tests/tests/test_store_pg.py."""
    g = _gate()
    view, base = "orion_scope.orion_self_test_draw", "public.orion_self_test_draw"
    for draws, extra, code in (("0|0|0", {view}, 0), ("0|8|8", {view}, 0), ("1|9|8", {view}, 1), ("0|0|8", {view}, 1),
                               ("", {view}, 1), ("0|0|0", {view, base}, 1)):
        readable = _all_granted() | extra
        read, run = _fake([], readable=sorted(readable), draws=draws)
        assert g.main(["--line"], read, run, named=readable, host_runs_sql_db=lambda: True) == code, (draws, extra)
        if code:
            assert "failed reason=blind_mark" in capsys.readouterr().out
    assert base not in g.named_anywhere() and view in g.named_anywhere()


def test_the_arm_of_the_mode_comparison_is_open_until_it_starts_and_hidden_while_it_runs(capsys):
    """Issue #5157: scout_look.picked_by and reach. Nothing is hidden before the first context-led look."""
    g = _gate()
    view = "orion_scope.scout_look"
    for mode, extra, code in (("open|7|7", {view}, 0), ("hidden|0|7", {view}, 0), ("hidden|7|7", {view}, 1),
                              ("open|0|7", {view}, 1), ("hidden|0|7", {view, "public.scout_look"}, 1)):
        readable = _all_granted() | extra
        read, run = _fake([], readable=sorted(readable), mode=mode)
        assert g.main(["--line"], read, run, named=readable, host_runs_sql_db=lambda: True) == code, (mode, extra)
        if code:
            assert "failed reason=blind_mark" in capsys.readouterr().out
    assert "public.scout_look" not in g.named_anywhere() and view in g.named_anywhere()


def test_a_hidden_column_is_really_tried_and_not_only_asked_about():
    """Orion's review of PR #5254: a privilege function can say no where a select says yes."""
    g, rel = _gate(), _all_granted()
    for error, bad in (("ERROR:  permission denied for table scout_look", False), ('ERROR:  relation "public.scout_look" does not exist', False),
                       (None, True), ("could not connect", True)):
        tried = []
        read, run = _fake([], readable=sorted(rel))
        found = g.problems(read, run, named=rel, attempt=lambda column: tried.append(column) or error)
        assert bool(found) is bad and {k for k, _ in found} <= {"blind_mark"}
        assert {"public.scout_look.picked_by", "public.scout_look.reach", "public.exploration_work.mode", "public.experience_shown_shuffle.shuffled",
                "public.orion_self_test_draw.lost", "public.orion_self_test_draw.elsewhere"} <= set(tried)


def test_the_attention_test_progress_grant_is_checked_forward_and_opens_nothing_else():
    g = _gate()
    path = ROOT / "scripts/sql/2026-12-17_grant_attention_test_progress.sql"
    assert path in g.GRANT_FILES and g.granted_relations(path.read_text()) == ["public.attention_test_progress"]


def test_applied_grant_files_are_checked_forward(capsys):
    """Issues #5488, #5553, #5566, #5575, #5752: already-applied grant files fail grant_missing if dropped."""
    g = _gate()
    expected = {
        "2026-12-18_grant_orion_readonly_vision_naming.sql": ["orion_scope.vision_naming_answer"],
        "2026-12-20_grant_orion_readonly_act_links.sql": ["orion_scope.act_links"],
        "2026-12-23_grant_orion_readonly_reading_comparison.sql": ["orion_scope.reading_comparison"],
        "2026-12-20_grant_orion_readonly_fingerprints_and_pe_history.sql": [
            "public.orion_schema_fingerprints",
            "public.substrate_node_prediction_error_history",
        ],
        "2026-12-20_grant_orion_readonly_model_call_budget.sql": [
            "orion_scope.model_call_budget_event",
            "orion_scope.model_call_budget_status",
        ],
    }
    rel = _all_granted()
    for fname, relations in expected.items():
        path = ROOT / "scripts/sql" / fname
        assert path in g.GRANT_FILES, fname
        assert g.granted_relations(path.read_text()) == relations
        for r in relations:
            assert r in rel
            read, run = _fake([], readable=sorted(rel - {r}))
            assert g.main(["--line"], read, run, named=rel, host_runs_sql_db=lambda: True) == 1
            out = capsys.readouterr().out
            assert "failed reason=grant_missing" in out and r in out


def test_zero_or_unset_statement_timeout_fails_blind_gate(capsys):
    """Issue #5366: unset, zero, sub-ms, or invalid statement_timeout on orion_readonly fails."""
    g = _gate()
    rel = _all_granted()
    for bad in (
        (),
        ("statement_timeout=0",),
        ("statement_timeout=0ms",),
        ("statement_timeout=0s",),
        ("statement_timeout=.0",),
        ("statement_timeout=0.",),
        ("statement_timeout=+0",),
        ("statement_timeout=-0",),
        ("statement_timeout=0e0",),
        ("statement_timeout=0.4ms",),
        ("statement_timeout=100us",),
        ("statement_timeout=not-a-duration",),
    ):
        read, run = _fake([], readable=sorted(rel), statement_timeout=bad)
        assert g.main(["--line"], read, run, named=rel, host_runs_sql_db=lambda: True) == 1, bad
        assert "failed reason=no_statement_timeout" in capsys.readouterr().out
    for good in (("statement_timeout=1ms",), ("statement_timeout=5min",), ("statement_timeout=1000",)):
        read, run = _fake([], readable=sorted(rel), statement_timeout=good)
        assert g.main(["--line"], read, run, named=rel, host_runs_sql_db=lambda: True) == 0, good
        assert capsys.readouterr().out.startswith("ok")
    assert "no_statement_timeout" not in g.LABEL_KINDS


def test_statement_timeout_sql_file_sets_5min_on_throwaway_postgres():
    """Issue #5366: apply 2026-12-20_set_orion_readonly_statement_timeout.sql on real Postgres."""
    uri = os.environ.get("BLIND_ARM_GUARD_TEST_POSTGRES_URI", "").strip()
    if not uri:
        if os.environ.get("GITHUB_WORKFLOW") == "orion_readonly blind-arm guard":
            pytest.fail("the workflow lost BLIND_ARM_GUARD_TEST_POSTGRES_URI")
        pytest.skip("no throwaway Postgres (BLIND_ARM_GUARD_TEST_POSTGRES_URI unset)")
    if "55432" in uri or "conjourney" in uri.lower():
        pytest.fail("BLIND_ARM_GUARD_TEST_POSTGRES_URI points at the live database")
    import psycopg2

    g = _gate()
    sql_path = ROOT / "scripts/sql/2026-12-20_set_orion_readonly_statement_timeout.sql"
    sql = sql_path.read_text(encoding="utf-8")
    stmts = [s.strip() for s in g._body(sql).split(";") if s.strip()]
    assert stmts == [
        "BEGIN",
        "SET LOCAL lock_timeout = '10s'",
        "ALTER ROLE orion_readonly SET statement_timeout = '5min'",
        "COMMIT",
    ]
    conn = psycopg2.connect(uri)
    try:
        conn.autocommit = True
        with conn.cursor() as cur:
            cur.execute("DO $$ BEGIN CREATE ROLE orion_readonly; EXCEPTION WHEN duplicate_object THEN NULL; END $$")
            cur.execute("SELECT current_database()")
            (dbname,) = cur.fetchone()
            cur.execute("ALTER ROLE orion_readonly RESET statement_timeout")
            cur.execute(f'ALTER ROLE orion_readonly IN DATABASE "{dbname}" RESET statement_timeout')
            cur.execute(g.ROLE_TIMEOUT_SQL)
            assert cur.fetchall() == []
            for _ in range(2):
                for stmt in stmts:
                    cur.execute(stmt)
            cur.execute(g.ROLE_TIMEOUT_SQL)
            assert cur.fetchall() == [("statement_timeout=5min",)]
            # Per-database override to 0 must win over cluster-wide 5min and fail the gate.
            cur.execute(f'ALTER ROLE orion_readonly IN DATABASE "{dbname}" SET statement_timeout = 0')
            cur.execute(g.ROLE_TIMEOUT_SQL)
            assert cur.fetchall() == [("statement_timeout=0",)]
            cur.execute(f'ALTER ROLE orion_readonly IN DATABASE "{dbname}" RESET statement_timeout')
    finally:
        conn.close()


def test_the_layer2_grant_is_checked_forward():
    """An unapplied read grant on the hourly table fails the live gate instead of staying quiet."""
    g = _gate()
    path = ROOT / "scripts/sql/2026-12-11_grant_orion_readonly_whole_body_structure.sql"
    assert path in g.GRANT_FILES
    granted = g.granted_relations(path.read_text())
    assert granted == ["public.whole_body_structure_hourly"]
    rel = _all_granted()
    read, run = _fake([], readable=sorted(rel - {"public.whole_body_structure_hourly"}))
    assert g.main([], read, run, named=rel, host_runs_sql_db=lambda: True) == 1


def test_the_graph_table_grant_is_checked_forward():
    """Orion's review of PR #4859, round 2, question 6: losing one of the three graph tables fails the live gate."""
    g = _gate()
    graph = g.granted_relations((ROOT / "scripts/sql/2026-12-09_grant_orion_readonly_graph_tables.sql").read_text())
    assert set(graph) == {"public.grammar_edges", "public.memory_crystallization_sources", "public.memory_card_edges"}
    rel = _all_granted()
    assert set(graph) <= rel
    read, run = _fake([], readable=sorted(rel - {"public.grammar_edges"}))
    assert g.main([], read, run, named=rel, host_runs_sql_db=lambda: True) == 1


def test_hidden_columns_are_listed_but_never_fail_the_gate(capsys):
    """Orion's review of PR #5372, question 5: a column a view leaves out is a named blind spot, not silence."""
    g = _gate()
    rel = _all_granted()
    read, run = _fake([], readable=sorted(rel), hidden=[
        "public.gpu_pool_leases.new_lane", "public.bus_fallback_log.payload"])
    assert g.main([], read, run, named=rel, host_runs_sql_db=lambda: True) == 0
    out = capsys.readouterr().out
    assert "HIDDEN public.gpu_pool_leases.new_lane (no read view on that table shows it)" in out
    assert "HIDDEN public.bus_fallback_log.payload (no read view on that table shows it)" in out
    assert "FAIL" not in out
    assert g.main(["--line"], read, run, named=rel, host_runs_sql_db=lambda: True) == 0
    assert capsys.readouterr().out.strip() == "ok columns=1 rows_read=1 hidden=2 uncovered=0 retried=0 assessed=0 known_open=0 " \
        "arms_known=arousal_spell_understanding,cooling_act,feeling_transition_understanding,orion_self_test,personality_holdback,prime_holdback"


def test_hidden_columns_follow_the_view_definition_not_a_hand_list():
    """A renamed view is mapped by pg_depend, not by writing its name into the gate."""
    sql = _gate().HIDDEN_COLUMNS_SQL
    assert "pg_depend" in sql and "#hidden" in sql
    assert "bus_fallback_log" not in sql and "viewname =" not in sql
    assert "has_table_privilege('orion_readonly', v.oid, 'SELECT')" in sql
    uncovered = _gate().UNCOVERED_SQL
    assert "refobjsubid = 0" in uncovered and "#uncovered" in uncovered


def test_an_uncovered_base_is_named_and_an_ungranted_scope_view_fails(capsys):
    """Orion's review of PR #5401: a declined base is a line, and an ungranted orion_scope view is not coverage."""
    g = _gate()
    rel = _all_granted()
    line = "orion_scope.memory_crystallizations (closed bases not assessed: aitown_chat_history_log)"
    read, run = _fake([], readable=sorted(rel), uncovered=[line])
    assert g.main([], read, run, named=rel, host_runs_sql_db=lambda: True) == 0
    out = capsys.readouterr().out
    assert f"UNCOVERED {line}" in out
    assert "FAIL" not in out
    read, run = _fake([], readable=sorted(rel), ungranted_scope=["orion_scope.left_out"])
    assert g.main([], read, run, named=rel, host_runs_sql_db=lambda: True) == 1
    failed = capsys.readouterr().out
    assert ("FAIL orion_readonly cannot read orion_scope.left_out; an ungranted orion_scope view is not coverage. "
            "fix: GRANT SELECT ON orion_scope.left_out TO orion_readonly") in failed


def test_a_renamed_view_hides_its_source_columns_and_a_filter_table_does_not():
    """public.bus_fallback_log_meta is the shape: one source, a different name. A joined filter table is not."""
    uri = os.environ.get("BLIND_ARM_GUARD_TEST_POSTGRES_URI", "").strip()
    if not uri:
        if os.environ.get("GITHUB_WORKFLOW") == "orion_readonly blind-arm guard":
            pytest.fail("the workflow lost BLIND_ARM_GUARD_TEST_POSTGRES_URI")
        pytest.skip("no throwaway Postgres")
    if "55432" in uri or "/conjourney" in uri:
        pytest.fail("BLIND_ARM_GUARD_TEST_POSTGRES_URI points at the live database")
    import psycopg2

    gate = _gate()
    conn = psycopg2.connect(uri)
    try:
        with conn.cursor() as cur:
            cur.execute("DO $$ BEGIN CREATE ROLE orion_readonly; EXCEPTION WHEN duplicate_object THEN NULL; END $$")
            cur.execute("CREATE SCHEMA IF NOT EXISTS orion_scope")
            cur.execute("CREATE TABLE public.hidden_gate_src (id int, body text, secret text)")
            cur.execute("""
                CREATE VIEW public.hidden_gate_meta
                  WITH (security_barrier = true, security_invoker = false) AS
                  SELECT id, left(coalesce(body, ''), 10) AS body FROM public.hidden_gate_src
            """)
            cur.execute("GRANT SELECT ON public.hidden_gate_meta TO orion_readonly")
            cur.execute("CREATE TABLE public.hidden_gate_same (id int, extra text)")
            cur.execute("CREATE VIEW orion_scope.hidden_gate_same AS SELECT id FROM public.hidden_gate_same")
            cur.execute(gate.HIDDEN_COLUMNS_SQL)
            before_grant = {row[0] for row in cur.fetchall()}
            assert "public.hidden_gate_same.extra" not in before_grant
            cur.execute("GRANT SELECT ON orion_scope.hidden_gate_same TO orion_readonly")
            cur.execute("CREATE TABLE public.hidden_gate_join_main (id int, kept text, dropped text)")
            cur.execute("CREATE TABLE public.hidden_gate_join_filter (window_id text, closes_at timestamptz, noise text)")
            cur.execute("""
                CREATE VIEW orion_scope.hidden_gate_join_main AS
                  SELECT m.id, m.kept FROM public.hidden_gate_join_main m
                  CROSS JOIN (SELECT EXISTS (SELECT 1 FROM public.hidden_gate_join_filter f
                                              WHERE f.closes_at > now()) AS hidden) h
            """)
            cur.execute("GRANT SELECT ON orion_scope.hidden_gate_join_main TO orion_readonly")
            cur.execute("CREATE TABLE public.hidden_gate_a (id int, a_only text)")
            cur.execute("CREATE TABLE public.hidden_gate_b (id int, b_only text)")
            cur.execute("""
                CREATE VIEW public.hidden_gate_both AS
                  SELECT a.id AS renamed FROM public.hidden_gate_a a, public.hidden_gate_b b WHERE b.id = a.id
            """)
            cur.execute("GRANT SELECT ON public.hidden_gate_both TO orion_readonly")
            cur.execute("CREATE TABLE public.hidden_gate_closed (id int, hole text)")
            cur.execute("CREATE VIEW public.hidden_gate_peek AS SELECT id FROM public.hidden_gate_closed")

            def hidden() -> set[str]:
                cur.execute(gate.HIDDEN_COLUMNS_SQL)
                return {row[0] for row in cur.fetchall()}

            found = hidden()
            assert "public.hidden_gate_src.secret" in found
            assert "public.hidden_gate_src.id" not in found and "public.hidden_gate_src.body" not in found
            assert "public.hidden_gate_same.extra" in found and "public.hidden_gate_same.id" not in found
            assert "public.hidden_gate_join_main.dropped" in found
            assert "public.hidden_gate_join_filter.noise" not in found
            assert "public.hidden_gate_join_filter.closes_at" not in found
            assert "public.hidden_gate_a.a_only" not in found and "public.hidden_gate_b.b_only" not in found
            assert "public.hidden_gate_closed.hole" not in found
            cur.execute("GRANT SELECT (id) ON public.hidden_gate_src TO orion_readonly")
            granted_id = hidden()
            assert "public.hidden_gate_src.secret" in granted_id
            assert "public.hidden_gate_src.id" not in granted_id
            cur.execute("REVOKE SELECT (id) ON public.hidden_gate_src FROM orion_readonly")
            cur.execute("GRANT SELECT ON public.hidden_gate_src TO orion_readonly")
            assert "public.hidden_gate_src.secret" not in hidden()
            cur.execute("REVOKE SELECT ON public.hidden_gate_src FROM orion_readonly")
            assert "public.hidden_gate_src.secret" in hidden()
            cur.execute("""
                SELECT table_name FROM information_schema.view_table_usage
                 WHERE view_schema = 'public' AND view_name = 'hidden_gate_meta' AND table_schema = 'public'
            """)
            assert {row[0] for row in cur.fetchall()} == {"hidden_gate_src"}
            cur.execute(gate.UNCOVERED_SQL)
            uncovered = [row[0] for row in cur.fetchall()]
            assert any(row.startswith("public.hidden_gate_both ") and "hidden_gate_a" in row and "hidden_gate_b" in row
                       for row in uncovered)
            assert any("hidden_gate_join_filter" in row for row in uncovered)
            assert not any("hidden_gate_src" in row or "hidden_gate_same" in row for row in uncovered)

            cur.execute("CREATE VIEW orion_scope.hidden_gate_src AS SELECT id, body, secret FROM public.hidden_gate_src")
            assert "public.hidden_gate_src.secret" in hidden()
            cur.execute("GRANT SELECT ON orion_scope.hidden_gate_src TO orion_readonly")
            assert "public.hidden_gate_src.secret" not in hidden()
            cur.execute("DROP VIEW orion_scope.hidden_gate_src")
            cur.execute("REVOKE SELECT ON public.hidden_gate_meta FROM orion_readonly")
            assert "public.hidden_gate_src.secret" not in hidden()

            cur.execute("CREATE TABLE public.hidden_gate_under (id int, secret text)")
            cur.execute("CREATE VIEW public.hidden_gate_mid AS SELECT id, secret FROM public.hidden_gate_under")
            cur.execute("CREATE VIEW public.hidden_gate_outer AS SELECT id FROM public.hidden_gate_mid")
            cur.execute("GRANT SELECT ON public.hidden_gate_outer TO orion_readonly")
            cur.execute("""
                CREATE MATERIALIZED VIEW public.hidden_gate_mat AS
                  SELECT id, secret FROM public.hidden_gate_under
            """)
            cur.execute("CREATE VIEW public.hidden_gate_over_mat AS SELECT id FROM public.hidden_gate_mat")
            cur.execute("GRANT SELECT ON public.hidden_gate_over_mat TO orion_readonly")
            cur.execute(gate.UNCOVERED_SQL)
            nested = [row[0] for row in cur.fetchall()]
            assert any("hidden_gate_outer" in row and "a view" in row and "hidden_gate_mid" in row
                       for row in nested)
            assert any("hidden_gate_over_mat" in row and "a materialized view" in row
                       and "hidden_gate_mat" in row for row in nested)
            cur.execute(gate.HIDDEN_COLUMNS_SQL)
            walked = {row[0] for row in cur.fetchall()}
            assert "public.hidden_gate_under.secret" not in walked

            cur.execute("CREATE TABLE public.hidden_gate_rel (id int, secret text)")
            cur.execute("""
                CREATE VIEW public.hidden_gate_rel_n AS
                  SELECT count(*)::int AS n FROM public.hidden_gate_rel
            """)
            cur.execute("GRANT SELECT ON public.hidden_gate_rel_n TO orion_readonly")
            cur.execute("""
                SELECT dep.refobjsubid
                  FROM pg_class v
                  JOIN pg_rewrite rw ON rw.ev_class = v.oid
                  JOIN pg_depend dep ON dep.classid = 'pg_rewrite'::regclass
                   AND dep.objid = rw.oid
                   AND dep.refclassid = 'pg_class'::regclass
                   AND dep.deptype = 'n'
                  JOIN pg_class src ON src.oid = dep.refobjid
                 WHERE v.relname = 'hidden_gate_rel_n' AND src.relname = 'hidden_gate_rel'
            """)
            assert {row[0] for row in cur.fetchall()} == {0}
            cur.execute(gate.UNCOVERED_SQL)
            rel_lines = [row[0] for row in cur.fetchall()]
            assert any("hidden_gate_rel_n" in row and "closed bases not assessed" in row
                       and "hidden_gate_rel" in row for row in rel_lines)
            cur.execute(gate.HIDDEN_COLUMNS_SQL)
            assert "public.hidden_gate_rel.secret" not in {row[0] for row in cur.fetchall()}

            cur.execute("CREATE TABLE public.hidden_gate_expr (id int, body text, secret text)")
            cur.execute("CREATE TABLE public.hidden_gate_expr_b (id int, noise text)")
            cur.execute("""
                CREATE VIEW public.hidden_gate_expr_v AS
                  SELECT left(a.body, 10) AS chopped
                    FROM public.hidden_gate_expr a, public.hidden_gate_expr_b b
                   WHERE b.id = a.id
            """)
            cur.execute("GRANT SELECT ON public.hidden_gate_expr_v TO orion_readonly")

            def cover():
                cur.execute(gate.HIDDEN_COLUMNS_SQL)
                hidden_rows = [row[0] for row in cur.fetchall()]
                cur.execute(gate.UNCOVERED_SQL)
                uncovered_rows = [row[0] for row in cur.fetchall()]
                cur.execute(gate.TARGET_LIST_SQL)
                target_rows = [row[0] for row in cur.fetchall()]
                return gate.fold_target_list(hidden_rows, uncovered_rows, target_rows)

            folded_h, folded_u, assessed = cover()
            assert assessed >= 1
            assert "public.hidden_gate_a.a_only" in folded_h
            assert "public.hidden_gate_a.id" not in folded_h
            assert "public.hidden_gate_b.b_only" not in folded_h
            assert any(row.startswith("public.hidden_gate_both ") and "hidden_gate_b" in row
                       and "hidden_gate_a" not in row for row in folded_u)
            assert "public.hidden_gate_expr.secret" in folded_h
            assert "public.hidden_gate_expr.id" in folded_h
            assert "public.hidden_gate_expr.body" not in folded_h
            assert "public.hidden_gate_expr_b.noise" not in folded_h
            assert "public.hidden_gate_expr_b.id" not in folded_h
            assert any("hidden_gate_expr_v" in row and "hidden_gate_expr_b" in row for row in folded_u)
            assert not any(row.endswith("hidden_gate_expr)") or "hidden_gate_expr," in row for row in folded_u)
            assert "public.hidden_gate_rel.secret" not in folded_h
            assert any("hidden_gate_rel_n" in row and "hidden_gate_rel" in row for row in folded_u)
            assert any("hidden_gate_join_filter" in row for row in folded_u)
    finally:
        conn.rollback()
        conn.close()


def test_a_real_query_tree_hides_the_column_the_output_leaves_out():
    """Orion's review of PR #5479, round 2: fold a tree Postgres stored, not one written by hand.

    The name rule pairs this view (one source, a different name), so the live target-list
    query does not emit it. The rows here are that view's real pg_rewrite.ev_action, encoded
    the same way TARGET_LIST_SQL encodes one.
    """
    uri = os.environ.get("BLIND_ARM_GUARD_TEST_POSTGRES_URI", "").strip()
    if not uri:
        if os.environ.get("GITHUB_WORKFLOW") == "orion_readonly blind-arm guard":
            pytest.fail("the workflow lost BLIND_ARM_GUARD_TEST_POSTGRES_URI")
        pytest.skip("no throwaway Postgres")
    if "55432" in uri or "/conjourney" in uri:
        pytest.fail("BLIND_ARM_GUARD_TEST_POSTGRES_URI points at the live database")
    import psycopg2

    gate = _gate()
    conn = psycopg2.connect(uri)
    try:
        with conn.cursor() as cur:
            cur.execute("DO $$ BEGIN CREATE ROLE orion_readonly; EXCEPTION WHEN duplicate_object THEN NULL; END $$")
            cur.execute("CREATE SCHEMA IF NOT EXISTS orion_scope")
            cur.execute("CREATE TABLE public.closed_base (id int, secret text)")
            cur.execute("CREATE VIEW orion_scope.closed_view AS SELECT id FROM public.closed_base")
            cur.execute("GRANT SELECT ON orion_scope.closed_view TO orion_readonly")
            cur.execute(r"""
                SELECT 'a|' || v.oid::text || '|orion_scope.closed_view|' ||
                       replace(encode(convert_to(rw.ev_action::text, 'UTF8'), 'base64'), E'\n', '')
                  FROM pg_class v
                  JOIN pg_namespace n ON n.oid = v.relnamespace
                  JOIN pg_rewrite rw ON rw.ev_class = v.oid AND rw.ev_type = '1'
                 WHERE n.nspname = 'orion_scope' AND v.relname = 'closed_view'
                UNION ALL
                SELECT 'c|' || v.oid::text || '|orion_scope.closed_view|closed_base|' ||
                       a.attnum::text || '|' || a.attname || '|' || c.oid::text
                  FROM pg_class v
                  JOIN pg_namespace n ON n.oid = v.relnamespace
                  JOIN pg_class c ON c.relname = 'closed_base'
                  JOIN pg_namespace cn ON cn.oid = c.relnamespace AND cn.nspname = 'public'
                  JOIN pg_attribute a ON a.attrelid = c.oid AND a.attnum > 0 AND NOT a.attisdropped
                 WHERE n.nspname = 'orion_scope' AND v.relname = 'closed_view'
            """)
            rows = [row[0] for row in cur.fetchall()]
        assert sum(row.startswith("a|") for row in rows) == 1
        hidden, uncovered, assessed = gate.fold_target_list(
            [],
            ["orion_scope.closed_view (closed bases not assessed: closed_base)"],
            rows,
        )
        assert hidden == ["public.closed_base.secret"]
        assert uncovered == []
        assert assessed == 1
    finally:
        conn.rollback()
        conn.close()
