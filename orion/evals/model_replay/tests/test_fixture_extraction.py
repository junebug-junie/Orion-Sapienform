from __future__ import annotations

import json
import re

import pytest

from orion.evals.model_replay import extract
from orion.evals.model_replay.fixture import (
    FIXTURE_PATH, HARNESS_TOOLS, READING_TOOLS, REPLACED_TEXT_PATH, TEMPLATE_DRIFT_PATH, load_tasks, text_sha256,
)

DRIFT = json.loads(TEMPLATE_DRIFT_PATH.read_text(encoding="utf-8"))
LIVED = DRIFT["lived_answers_sha256"]


def _brief_row(run_id: str, line: str = "investigate", **brief):
    return {"run_id": run_id, "terminal": "completed",
            "request": {"brief": {"line": line, "prompt": f"brief prompt for {run_id}", **brief}}}


def _reading_row(run_id: str):
    prompt = (f"Fetch the url below with WebFetch\nseed_id=digest_item:{run_id}:x kind=digest_item run_id=r-{run_id}\n"
              f"url=https://example.org/{run_id}\ntitle=T {run_id}\nsection=world\nRequired JSON shape:")
    return {"run_id": run_id, "terminal": "completed", "request_json": {"brief": {"prompt": prompt}}}


@pytest.fixture()
def rows():
    questions = [["what_are_you", "What are you?"], ["last_day_unasked", "What did you do?"],
                 ["cannot_do_now", "What can't you do?"], ["who_matters", "Who matters?"]]
    cur = {r: _brief_row(r) for r, _, _ in extract.CURIOSITY_RUNS}
    ss = {r: _brief_row(r, line="self_sense_eval", questions=questions,
                        lived_answers=[{"question_id": "lived.what_are_you", "content": f"lived {r}",
                                        "gist": f"gist {r}", "gist_state": "current",
                                        "created_at": "2026-11-29T09:00:00+00:00"}])
          for r, _ in extract.SELF_SENSE_SNAPSHOTS}
    rd = {r: _reading_row(r) for r, _, _, _ in extract.READING_RUNS}
    return cur, ss, rd


def test_build_tasks_shape(rows):
    tasks = extract.build_tasks(*rows)
    assert extract.task_counts(tasks) == {"curiosity": 10, "self_sense": 8, "reading": 6, "stance_react": 6}
    assert len({t.task_id for t in tasks}) == 30
    reading = [t for t in tasks if t.kind == "reading"]
    assert sum(t.fetch.mode == "fail" for t in reading) == 2
    assert all(t.fetch.fail_error for t in reading if t.fetch.mode == "fail")
    assert all(t.reading_only and t.tools == list(READING_TOOLS) and t.reading_seed for t in reading)
    assert reading[0].reading_seed.url.startswith("https://example.org/")
    cur = [t for t in tasks if t.kind == "curiosity"]
    assert all(t.write_claim_check and t.tools == list(HARNESS_TOOLS) for t in cur)
    assert "curiosity-d4db8c2bacb4" in {t.task_id for t in cur}
    stance = [t for t in tasks if t.kind == "stance_react"]
    assert all(t.tools == [] and t.expect == "thought_json" for t in stance)


def test_stance_prompt_uses_production_template_and_lived_answers(rows):
    tasks = extract.build_tasks(*rows)
    ss = next(t for t in tasks if t.task_id == "self_sense-s1-what_are_you")
    assert "internal stance reactor" in ss.stance_prompt
    assert '"What are you?"' in ss.stance_prompt          # user_message | tojson
    # The snapshot's gist renders as its own block (the shared renderer); the full answer does not.
    assert "- what_are_you (2026-11-29): gist" in ss.stance_prompt
    assert "What I found when I asked myself" in ss.stance_prompt
    assert '"lived ' not in ss.stance_prompt and "(lived /" not in ss.stance_prompt
    orion_lines, _ = extract.fallback_identity()
    assert orion_lines[0] in ss.stance_prompt


def test_missing_source_row_raises(rows):
    cur, ss, rd = rows
    cur.pop("d4db8c2bacb4")
    with pytest.raises(KeyError):
        extract.build_tasks(cur, ss, rd)


def test_lived_gist_lines_from_answers_never_render_an_answer_without_a_gist():
    """A stored brief from before gists existed renders no lived block, as production would:
    code never makes a gist out of an answer."""
    assert extract.lived_gist_lines_from_answers([{"question_id": "lived.q", "content": "word " * 2000}]) == []
    lines = extract.lived_gist_lines_from_answers([{"question_id": "lived.q", "content": "word " * 2000,
                                       "gist": "A short version I wrote myself.", "gist_state": "current"}])
    assert lines[1:] == ["- q: A short version I wrote myself."]


def test_committed_fixture_loads_and_matches_design():
    tasks = load_tasks(FIXTURE_PATH)
    assert extract.task_counts(tasks) == {"curiosity": 10, "self_sense": 8, "reading": 6, "stance_react": 6}
    d4db = next(t for t in tasks if t.task_id == "curiosity-d4db8c2bacb4")
    assert 'run_id "d4db8c2bacb4"' in d4db.user_message
    assert {t.snapshot for t in tasks if t.kind == "self_sense"} == {"s1", "s2"}


def test_committed_fixture_has_no_credentials():
    text = FIXTURE_PATH.read_text(encoding="utf-8")
    for pattern in (r"ghp_[A-Za-z0-9]{20}", r"sk-[A-Za-z0-9]{20}", r"PGPASSWORD=\S", r"://[^\s:/@$]+:[^\s@$]+@",
                    r"github_pat_[A-Za-z0-9_]{20}"):
        assert not re.search(pattern, text), pattern


def test_a_fresh_extract_is_never_written_inside_a_checkout(monkeypatch, tmp_path, rows):
    """A fresh extract holds private chat, and this repo is public."""
    import scripts.extract_model_replay_fixture as cli

    before = FIXTURE_PATH.read_bytes()
    monkeypatch.setattr(cli, "build", lambda: (extract.build_tasks(*rows), LIVED))
    assert cli.main(["--out", str(FIXTURE_PATH)]) == 2 and FIXTURE_PATH.read_bytes() == before
    sibling = tmp_path / "sibling"                    # another worktree: its .git is a file
    (sibling / "deep").mkdir(parents=True)
    (sibling / ".git").write_text("gitdir: elsewhere")
    (tmp_path / "link").symlink_to(sibling / "deep")
    monkeypatch.chdir(sibling)
    for bad in (str(sibling / "deep" / "t.jsonl"), str(tmp_path / "link" / "t.jsonl"), "t.jsonl"):
        assert cli.main(["--out", bad]) == 2, bad
    with pytest.raises(SystemExit):
        cli.main([])                                 # no default target
    assert cli.main(["--out", str(tmp_path / "t.jsonl")]) == 0
    assert len(load_tasks(tmp_path / "t.jsonl")) == 30


def _as_extracted(task):
    """A fresh extract of a mixed task: other text, and an origin the check does not compare."""
    if task.origin != "mixed":
        return task
    return task.model_copy(update={"user_message": "live text", "stance_prompt": "live text", "origin": "needs_brackets",
                                    "redacted": False})


def test_check_watches_the_tasks_whose_text_was_replaced(monkeypatch, tmp_path, capsys):
    import scripts.extract_model_replay_fixture as cli

    kept = load_tasks(FIXTURE_PATH)
    i = next(i for i, x in enumerate(kept) if x.origin == "mixed")

    def check(committed, fresh):
        monkeypatch.setattr(cli, "load_tasks", lambda: committed)
        monkeypatch.setattr(cli, "build", lambda: (fresh, LIVED))
        code = cli.main(["--check"])
        return code, capsys.readouterr().out

    live = [_as_extracted(x) for x in kept]
    assert check(kept, live)[0] == 0
    edited = [*kept]
    edited[i] = kept[i].model_copy(update={"user_message": "an edit"})
    code, out = check(edited, live)
    assert code == 1 and "replaced text changed" in out and "an edit" not in out
    code, out = check(kept, [*live[:i], kept[i], *live[i + 1:]])
    assert code == 1 and "equals the fresh extract" in out
    moved = [*kept]
    moved[i] = kept[i].model_copy(update={"origin": "system"})
    assert check(moved, live)[0] == 1
    other = [*live]
    other[i] = live[i].model_copy(update={"timeout_sec": 1.0})
    assert check(kept, other)[0] == 1
    # one problem never hides another
    j = next(j for j, x in enumerate(kept) if x.origin == "system")
    both = [*live]
    both[j] = live[j].model_copy(update={"timeout_sec": 1.0})
    code, out = check(edited, both)
    assert code == 1 and "replaced text changed" in out and kept[j].task_id in out


def test_every_replaced_text_matches_its_stored_hash():
    want = json.loads(REPLACED_TEXT_PATH.read_text(encoding="utf-8"))
    assert want == {x.task_id: text_sha256(x) for x in load_tasks(FIXTURE_PATH) if x.origin == "mixed"}


def test_check_names_the_tasks_that_drift_and_never_their_text(monkeypatch, capsys):
    import scripts.extract_model_replay_fixture as cli

    tasks = load_tasks(FIXTURE_PATH)
    tasks_live = [_as_extracted(x) for x in tasks]
    monkeypatch.setattr(cli, "build", lambda: (tasks_live, LIVED))
    assert cli.main(["--check"]) == 0
    at = next(i for i, x in enumerate(tasks) if x.origin == "system")
    fresh = [*tasks_live]
    fresh[at] = tasks[at].model_copy(update={"user_message": "PRIVATE LINE"})
    monkeypatch.setattr(cli, "build", lambda: (fresh, LIVED))
    assert cli.main(["--check"]) == 1
    out = capsys.readouterr().out
    assert tasks[at].task_id in out and tasks[at + 1].task_id not in out and "PRIVATE LINE" not in out
    for other in (tasks_live[::-1], tasks_live[1:], [*tasks_live, tasks_live[0]]):
        monkeypatch.setattr(cli, "build", lambda: (other, LIVED))
        assert cli.main(["--check"]) == 1


def test_check_passes_on_the_recorded_template_drift_and_fails_on_anything_new(monkeypatch, tmp_path, capsys):
    import scripts.extract_model_replay_fixture as cli

    kept = load_tasks(FIXTURE_PATH)

    def check(fresh, lived=LIVED):
        monkeypatch.setattr(cli, "build", lambda: (fresh, lived))
        code = cli.main(["--check"])
        return code, capsys.readouterr().out

    # A newer template: every stance prompt renders differently, from the same inputs.
    live = [_as_extracted(x).model_copy(
        update={"stance_prompt": "TODAY " + extract.render_stance_prompt(x.user_message)}) for x in kept]
    code, out = check(live)
    assert code == 0 and "18 stance prompts differ" in out and "DRIFT" not in out and "TODAY" not in out
    # The expected drift hides no other field of the same task.
    at = next(i for i, x in enumerate(kept) if x.origin == "system")
    for field, value in (("user_message", "NEW WORDS"), ("timeout_sec", 1.0)):
        changed = [*live]
        changed[at] = live[at].model_copy(update={field: value})
        code, out = check(changed)
        assert code == 1 and field in out.split("(fields: ")[1].split(")")[0].split(", ") and kept[at].task_id in out and "NEW WORDS" not in out
    # A broken render is not a newer template: empty, or without the message, or without who Orion is.
    whole = live[at].stance_prompt
    message, identity = json.dumps(kept[at].user_message), extract.fallback_identity()[0][0]
    assert message in whole and identity in whole
    for broken in ("", whole.replace(message, ""), whole.replace(identity, "")):
        code, out = check([*live[:at], live[at].model_copy(update={"stance_prompt": broken}), *live[at + 1:]])
        assert code == 1 and f"{kept[at].task_id}: its fresh stance prompt lacks" in out
    # An edit to a frozen stance prompt is not excused by the template either.
    edited = [*kept]
    edited[at] = kept[at].model_copy(update={"stance_prompt": "AN EDIT"})
    monkeypatch.setattr(cli, "load_tasks", lambda: edited)
    code, out = check(live)
    assert code == 1 and f"{kept[at].task_id}: the frozen text changed" in out and "AN EDIT" not in out
    monkeypatch.setattr(cli, "load_tasks", lambda: kept)
    # Other lived answers are real drift, not the template.
    code, out = check(live, {**LIVED, "s2": "0" * 64})
    assert code == 1 and "s2: the lived answers" in out and "s1:" not in out
    # A task that is not in the record is new drift.
    short = tmp_path / "drift.json"
    short.write_text(json.dumps({**DRIFT, "tasks": {k: v for k, v in DRIFT["tasks"].items() if k != kept[at].task_id}}))
    monkeypatch.setattr(cli, "TEMPLATE_DRIFT_PATH", short)
    code, out = check(live)
    assert code == 1 and "1 task(s) differ" in out and "fields: stance_prompt)" in out and kept[at].task_id in out


def test_build_hashes_the_lived_answers_of_each_snapshot(monkeypatch, rows):
    import scripts.extract_model_replay_fixture as cli

    cur, ss, rd = rows

    def hashes():
        results = iter([[*cur.values(), *ss.values()], list(rd.values())])
        monkeypatch.setattr(cli, "ro_query", lambda sql: next(results))
        tasks, lived = cli.build()
        assert len(tasks) == 30
        return lived

    before = hashes()
    assert list(before) == ["s1", "s2"] == sorted(LIVED) and before["s1"] != before["s2"]
    ss[extract.SELF_SENSE_SNAPSHOTS[1][0]]["request"]["brief"]["lived_answers"][0]["gist"] = "another gist"
    after = hashes()
    assert after["s1"] == before["s1"] and after["s2"] != before["s2"]


def test_the_template_drift_record_holds_the_frozen_text_of_every_unchanged_task():
    assert DRIFT["tasks"] == {x.task_id: text_sha256(x) for x in load_tasks(FIXTURE_PATH) if x.origin == "system"}


def test_a_bad_task_is_reported_without_its_text():
    from orion.evals.model_replay.fixture import ReplayTaskV1

    with pytest.raises(ValueError) as err:
        ReplayTaskV1.model_validate({"task_id": "a", "user_message": ["PRIVATE LINE"]})
    assert "user_message" in str(err.value) and "PRIVATE LINE" not in str(err.value)


def test_a_fresh_extract_says_which_tasks_need_brackets(rows):
    cur, ss, rd = rows
    cur["8998e10d39ff"] = _brief_row("8998e10d39ff", line="self_inquiry")
    origin = {t.task_id: t.origin for t in extract.build_tasks(cur, ss, rd)}
    briefs = {o for k, o in origin.items() if "curiosity" in k}
    assert briefs == {"needs_brackets"} and "stance-curiosity-8998e10d39ff" in origin
    assert {o for k, o in origin.items() if "curiosity" not in k} == {"system"}


def test_every_committed_task_says_if_it_uses_brackets():
    """No committed task still needs brackets. A brief that uses them is mixed."""
    tasks = {t.task_id: t for t in load_tasks(FIXTURE_PATH)}
    assert {t.origin for t in tasks.values()} == {"mixed", "system"}
    assert {k for k, t in tasks.items() if t.origin == "mixed"} == (
        {k for k, t in tasks.items() if t.kind == "curiosity"}
        | {"stance-curiosity-dc425159dfcc", "stance-curiosity-8998e10d39ff"})


def test_a_task_without_an_origin_does_not_load(tmp_path):
    row = json.loads(FIXTURE_PATH.read_text(encoding="utf-8").splitlines()[0])
    row.pop("origin")
    (tmp_path / "t.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="origin"):
        load_tasks(tmp_path / "t.jsonl")


def test_every_changed_task_says_it_is_redacted():
    for t in load_tasks(FIXTURE_PATH):
        assert t.redacted == (t.origin == "mixed"), t.task_id
        assert t.redacted or not re.search(r"\[[a-z][a-z ,]*\]", t.user_message + t.stance_prompt), t.task_id


def test_a_removed_dream_link_is_gone_whole():
    gone = 0
    for t in load_tasks(FIXTURE_PATH):
        lines = t.user_message.split("\n")
        for a, b in zip(lines, lines[1:]):
            assert a.startswith("  hypothesis dh-") == b.startswith("    why the dream linked them:"), t.task_id
        if t.kind == "curiosity":
            gone += sum(x.startswith("  [a dream link was removed") for x in lines)
    assert gone == 5


def test_a_stance_prompt_holds_its_own_brief_exactly():
    """A brief edited without its stance prompt would show the two models different text."""
    from orion.cognition.prompt_render import prompt_environment

    show = prompt_environment().from_string("{{ m | tojson }}")
    for t in load_tasks(FIXTURE_PATH):
        assert show.render(m=t.user_message) in t.stance_prompt, t.task_id
