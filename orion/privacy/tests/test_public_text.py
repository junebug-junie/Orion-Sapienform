"""What Orion makes public holds no private name: the shared rule, gh writes, and real git pushes."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from orion.fcc import mesh_edge_hook as hook
from orion.memory.mesh_edge import MeshEdgeGuard
from orion.privacy import public_text as pub
from orion.privacy.personal_terms import _h

LISTED = _h("zorblax")


def test_a_name_is_left_out_without_saying_a_name_stood_there():
    out, held = pub.leave_names_out("ok\nZorblax and ZORBLAX's crop\nplain", {LISTED})
    assert held == 1 and "zorblax" not in out.lower() and "name" not in out
    assert out.split("\n")[0] == "ok" and out.split("\n")[2] == "plain" and pub.LEFT_OUT in out
    assert pub.leave_names_out("nothing here", {LISTED}) == ("nothing here", 0)


def test_only_labels_that_are_names_count():
    names = pub.name_hashes(["Quillon Vantreese", "Mail carrier", "skeleton", "Zoë", "", None])
    assert names == {_h("quillon"), _h("vantreese"), _h("zoe")}
    assert pub.leave_names_out("Zoë came by", set(), names)[1] == 1


@pytest.mark.parametrize("label, text", [
    ("Quillon (neighbor)", "saw Quillon"), ("Quillon from next door", "saw Quillon"), ("Quillon's mom", "saw QUILLON"),
    ("McQuillon", "saw McQuillon"), ("Quillon", "quillonCard = QuillonCard()")])
def test_a_note_on_the_label_does_not_lose_the_name(label, text):
    assert pub.holds_name(text, set(), pub.name_hashes([label]))


def test_a_name_that_is_also_a_word_only_counts_with_a_capital():
    people = pub.name_hashes(["Will", "The Mailman"])
    assert not pub.holds_name("The crops will expire", set(), people)
    assert pub.leave_names_out("then Will left", set(), people)[0] == f"then {pub.LEFT_OUT} left"


def test_a_public_handle_on_record_is_read_as_a_handle_and_the_name_beside_it_as_a_name():
    people = pub.name_hashes(["Quillon Vantreese"]) | pub.handle_marks(["reddit:Quillon", "reddit:Zoë_V", "email:Quillon@example.org", "signal:Quillon", "mail:Quillon", "hub:Quillon"])
    for text in ("To reddit:Quillon", "(reddit:Quillon), then", "`reddit:quillon`.", "**reddit:QUILLON**", "reddit:Quillon's post", "Is it reddit:Quillon?"):
        assert not pub.holds_name(text, set(), people), text
        assert pub.leave_names_out(text, set(), people) == (text, 0)
    # The name alone, a handle nobody has on record, a longer one, and an address: still held.
    for text in ("Quillon wrote", "discord:Quillon", "reddit:Quillon-Vantreese", "reddit:Quillon/Vantreese", "u/Quillon", "https://reddit.com/u/Quillon",
                 "email:Quillon@example.org", "xreddit:Quillon", "signal:Quillon", "mail:Quillon", "hub:Quillon"):
        assert pub.holds_name(text, set(), people), text
    assert pub.leave_names_out("reddit:Quillon is Quillon", set(), people) == (f"reddit:Quillon is {pub.LEFT_OUT}", 1)
    # The hashed list is over all of it, and so is the check of branch and file names.
    assert pub.holds_name("reddit:Quillon", {_h("quillon")}, people)
    assert "uillon" not in pub.leave_names_out("reddit:Quillon", {_h("quillon")}, people)[0]
    assert pub.holds_name("docs/quillon.md", set(), people, any_case=True)
    assert pub.name_hashes(["Quillon"]).isdisjoint(pub.handle_marks(["reddit:Quillon"]))


def test_a_missing_or_empty_list_raises(tmp_path):
    with pytest.raises(OSError):
        pub.load_hashes(tmp_path)
    (tmp_path / "config" / "privacy").mkdir(parents=True)
    (tmp_path / "config" / "privacy" / "personal_terms.sha256").write_text("# none\n")
    with pytest.raises(ValueError):
        pub.load_hashes(tmp_path)
    assert len(pub.load_hashes()) >= 10


def test_the_loaded_guard_carries_the_names_of_people_orion_knows(monkeypatch):
    """The real loader: names come from the person table, minus Juniper, Orion and pets."""
    import types

    from orion.memory import mesh_edge

    asked = []

    class Cur:
        rows: list = []

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def execute(self, sql):
            asked.append(sql)
            self.rows = [{"text": "Quillon"}, {"text": "Mail carrier"}] if sql == mesh_edge.PERSON_NAMES_SQL else []

        def fetchall(self):
            return self.rows

    conn = types.SimpleNamespace(set_session=lambda **kw: None, cursor=lambda **kw: Cur(), close=lambda: None)
    extras = types.SimpleNamespace(RealDictCursor=object)
    monkeypatch.setitem(sys.modules, "psycopg2", types.SimpleNamespace(connect=lambda *a, **kw: conn, extras=extras))
    monkeypatch.setitem(sys.modules, "psycopg2.extras", extras)
    monkeypatch.setattr(mesh_edge, "_cache", {})
    assert mesh_edge.load_guard("postgresql://x").names == {_h("quillon")}
    assert mesh_edge.PERSON_NAMES_SQL in asked

    # Orion, PR #5795: a read that gives no names (a view or grant that hides rows) holds every write, like an empty list
    for rows in ([], [{"text": "Mail carrier"}]):
        monkeypatch.setattr(Cur, "execute", lambda self, sql, rows=rows: setattr(self, "rows", rows if sql == mesh_edge.PERSON_NAMES_SQL else []))
        monkeypatch.setattr(mesh_edge, "_cache", {})
        with pytest.raises(mesh_edge.MeshEdgeUnavailable, match="no names"):
            mesh_edge.load_guard("postgresql://x")
        assert "could not be checked" in hook.decide(_bash("gh pr comment 5 -b fine"), guard_loader=lambda: mesh_edge.load_guard("postgresql://x"))


def test_only_pets_and_cards_marked_not_a_person_are_left_unprotected():
    """Orion, PR #5795: the role column takes any text. A role or status nobody planned for keeps the name protected, and so
    does a second row with Juniper's role: only PUBLIC_NAMES says who may be named."""
    import sqlite3

    from orion.memory.mesh_edge import CARD_NAMES_SQL, PERSON_NAMES_SQL

    # The other half, the names Orion was told, needs Postgres: services/orion-sql-writer/tests/test_orion_someone_pg.py.
    assert PERSON_NAMES_SQL.startswith(CARD_NAMES_SQL + " UNION ALL ")
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE person (display_name, role, status)")
    db.executemany("INSERT INTO person VALUES (?, ?, ?)", [
        ("Juniper", "interlocutor", "active"), ("Orion", "self", "active"), ("Rex", "animal", "active"),
        ("Scarecrow", "other", "not_a_person"), ("Quillon", "interlocutor", "active"), ("Vantreese", "Animal", "active"),
        ("Zorblax", "visitor", "active"), ("Tamsin", None, None), ("Bexley", "other", "Not_A_Person")])
    names = pub.name_hashes(r[0] for r in db.execute(CARD_NAMES_SQL))
    assert names == {_h(n) for n in ("quillon", "vantreese", "zorblax", "tamsin", "bexley")}
    assert not pub.holds_name("Juniper asked Orion", set(), names)


@pytest.mark.parametrize("label,text", [
    ("Ana de Quillon", "Quillon"), ("Mia and Zoe", "Zoe"), ("Quillon #2", "Quillon"), ("Bo", "Bo"), ("Øystein", "Oystein"),
    ("Øystein", "Øystein"), ("Łukasz", "Łukasz"), ("It's Quillon!", "Quillon"), ("Quillon's mom", "Quillon"),
    ("Juniper's friend Quillon", "Quillon"), ("Quillon 2", "Quillon"), ("Quillon - neighbor", "Quillon")])
def test_every_shape_of_a_name_on_a_card_is_protected(label, text):
    assert pub.holds_name(f"{text} came by", set(), pub.name_hashes([label]))


@pytest.mark.parametrize("label", ["Mail carrier", "Amazon delivery person", "Person 3", "quillon", "#2", "de la", "Juniper's Mom", "Juniper", "Orion", "Kid 1"])
def test_a_description_is_not_a_name(label):
    assert not pub.name_hashes([label])


def test_joining_words_and_titles_of_a_label_hide_nothing_in_ordinary_text():
    people = pub.name_hashes(["Dr Ana de la Quillon", "It's Quillon", "Quillon's Mom"])
    assert not pub.holds_name("It is Mom. De facto, La Paz. Dr and And.", set(), people)


# --- gh writes -----------------------------------------------------------------------------------


def _bash(command: str, cwd: Path | None = None) -> dict:
    return {"tool_name": "Bash", "tool_input": {"command": command}, **({"cwd": str(cwd)} if cwd else {})}


@pytest.fixture
def listed(monkeypatch):
    monkeypatch.setattr(pub, "load_terms", lambda root=None: ({LISTED}, []))


def _guard():
    guard = MeshEdgeGuard()
    guard.names = pub.name_hashes(["Quillon"])
    return guard


@pytest.mark.parametrize("name", ["Zorblax", "Quillon"])
def test_a_gh_write_with_a_private_name_is_blocked_and_the_name_is_not_echoed(listed, tmp_path, name):
    inline = hook.decide(_bash(f"gh pr comment 5 --body '{name} leans in'"), guard_loader=_guard)
    (tmp_path / "b.md").write_text(f"fine\n{name} leans in\n")
    filed = hook.decide(_bash("gh issue create --title t --body-file b.md", tmp_path), guard_loader=_guard)
    for msg in (inline, filed):
        assert msg and msg.startswith(hook.BLOCK_MARKER) and name.lower() not in msg.lower()
    assert "b.md (line 2)" in filed and "the command" not in filed
    assert hook.decide(_bash("gh pr comment 5 --body 'A child leans in, Juniper'"), guard_loader=_guard) is None
    assert hook.decide(_bash(f"gh search issues {name}"), guard_loader=_guard) is None


def test_a_gh_write_is_held_when_the_list_cannot_load(monkeypatch, capsys):
    import io

    def broken(root=None):
        raise ValueError("empty")

    monkeypatch.setattr(pub, "load_terms", broken)
    monkeypatch.setattr("orion.memory.mesh_edge.load_guard", _guard)
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(_bash("gh pr comment 5 --body hi"))))
    assert hook.main([]) == 2


@pytest.mark.parametrize("command", [
    "cd sub && gh pr comment 5 --body-file b.md", "(cd sub; gh pr comment 5 --body-file b.md)",
    "gh pr comment 5 -Fsub/b.md", "gh gist create --public sub/b.md", "gh release create v1 sub/b.md --title t",
    "gh api repos/o/r/issues --input sub/j.json"])
def test_the_body_file_is_found_and_read(listed, tmp_path, command):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.md").write_text("Zorblax\n")
    (tmp_path / "sub" / "j.json").write_text(json.dumps({"title": "t", "body": "one\nzorblax\nthree"}))
    msg = hook.decide(_bash(command, tmp_path), guard_loader=_guard)
    assert msg and "private name" in msg


def test_an_accented_name_in_a_json_body_is_seen(listed, tmp_path):
    (tmp_path / "j.json").write_text(json.dumps({"body": "Quillön"}))
    assert "Quill" not in (tmp_path / "j.json").read_text().replace("Quill\\", "")
    assert hook.decide(_bash("gh api repos/o/r/issues --input j.json", tmp_path), guard_loader=_guard)


def test_a_body_file_that_cannot_be_read_holds_the_write(listed, tmp_path):
    (tmp_path / "big.md").write_text("x" * (hook.MAX_FILE_BYTES + 1))
    for name in ("gone.md", "big.md"):
        msg = hook.decide(_bash(f"gh pr comment 5 --body-file {name}", tmp_path), guard_loader=_guard)
        assert msg and name in msg and "could not read" in msg
    made = "cat > b.md <<'EOF'\n{}\nEOF\ngh pr comment 5 --body-file b.md"
    assert hook.decide(_bash(made.format("fine"), tmp_path), guard_loader=_guard) is None
    assert hook.decide(_bash(made.format("Zorblax"), tmp_path), guard_loader=_guard)


@pytest.mark.parametrize("command", [
    "gh pr create --title t --body-file - <<'EOF'\nRun git push after.\nEOF", "gh issue close 5 --comment done",
    "gh label create bug", "gh release create v1 --notes 'first one'", "gh pr edit 5 --add-label bug 2>&1 | tail -3"])
def test_ordinary_writes_pass(listed, tmp_path, command):
    assert hook.decide(_bash(command, tmp_path), guard_loader=_guard) is None


API = "https://api.github.com/repos/o/r/issues"


@pytest.mark.parametrize("command", [
    # flags joined to other flags, or to their value
    "gh pr review 5 -rF b.md", "gh pr create --title t -dF b.md", "gh pr merge 5 -sF b.md", "gh pr merge 5 -mFb.md",
    "gh issue create -t t -F=b.md", "gh pr edit 5 --body-file=b.md", "gh api repos/o/r/issues -Fbody=@b.md",
    "gh api repos/o/r/issues --field body=@b.md", "gh workflow run x.yml -F note=@b.md",
    f"curl {API} -sd @b.md", f"curl -sSd@b.md {API}", f"curl {API} --data-urlencode body@b.md", f"curl {API} -F 'body=<b.md'",
    f"curl {API} -T b.md", f"curl {API} --json @b.md",
    # a shell inside the command
    'bash -c "gh pr comment 5 --body-file b.md"', "sh -ec 'gh pr comment 5 -F b.md'", 'eval "gh pr comment 5 --body-file b.md"',
    "bash <<'EOF'\ngh pr comment 5 -F b.md\nEOF", "timeout 30s gh pr comment 5 -F b.md",
    # standard input
    "cat b.md | gh pr comment 5 -F-", "cat b.md | gh pr comment 5 --body-file '-'", "cat b.md | gh api repos/o/r/issues -F body=@-",
    "cat b.md | gh gist create -", "cat b.md | gh gist create", f"cat b.md | curl {API} -d @-", "gh pr comment 5 -F - < b.md",
    "cat b.md | gh pr comment 5 --body-file /dev/stdin", "cat b.md | (gh pr comment 5 -F -)", "gh pr comment 5 -F /dev/fd/0 < b.md",
    "cat b.md | bash -c 'gh pr comment 5 -F -'", "gh pr comment 5 --body-file <(cat b.md)", "echo hi; cat b.md | cat | gh pr comment 5 -F -",
    "echo b.md | xargs gh pr comment 5 -F", "find . -name b.md -exec gh pr comment 5 -F {} +",
    # files published as they are
    "gh gist edit abc --add b.md", "gh gist edit abc -a b.md", "gh gist edit abc b.md", "gh gist create -d desc -p b.md",
    # a file the same command changes first
    "cp b.md clean.md && gh pr comment 5 --body-file clean.md", "cat b.md > clean.md; gh pr comment 5 --body-file clean.md",
    "cat clean.md b.md > new.md <<'EOF'\nEOF\ngh pr comment 5 -F new.md", "cat b.md | tee clean.md; gh pr comment 5 -F clean.md",
    "python3 - > clean.md <<'EOF'\nprint(open('b.md').read())\nEOF\ngh pr comment 5 -F clean.md",
    "python3 build.py; gh pr comment 5 -F clean.md", "git checkout other && gh pr comment 5 -F clean.md",
    "sed -i s/a/b/ clean.md && gh pr comment 5 -F clean.md", "gh pr view 4 > clean.md; gh pr comment 5 -F clean.md",
    "cp b.md clean.md; echo more >> clean.md; gh pr comment 5 -F clean.md", "echo more >> b.md; gh pr comment 5 -F b.md",
    "python3 build.py; echo more >> clean.md; gh pr comment 5 -F clean.md",
    "cat b.md > clean.md; bash -c 'gh pr comment 5 -F clean.md'", "head -c 500 b.md > clean.md; eval 'gh pr comment 5 -F clean.md'",
    "cat > c.md <<'EOF'\nfine\nEOF\npython3 fix.py; gh pr comment 5 -F c.md", "git checkout -b x origin/main && gh pr comment 5 -F clean.md",
    "ls *.md | xargs gh release upload v1", "docker exec x sh -c 'gh pr comment 5 -F b.md'",
    "cd -; gh pr comment 5 -F clean.md", "eval 'cd /tmp'; gh pr comment 5 -F clean.md",
    # curl with the body first, over several lines, or the URL in a variable
    "curl -X POST -d '{\n \"body\": \"Zorblax\"\n}' " + API,
    f"curl -u me:$(cat tok) -X POST {API} -d @b.md", f"ARGS='-X POST -d @b.md'; curl $ARGS {API}",
    f"C='curl -s -X POST'; $C {API} -d @b.md", f"# don't fail\ncurl {API} -H 'Accept: a; q=1' -d @b.md",
    "cat <<'EOF' | bash\ngh pr comment 5 -F b.md\nEOF", "awk '{print | \"tee clean.md\"}' b.md; gh pr comment 5 -F clean.md",
    "OPTS=(-X POST -d @b.md); curl \"${OPTS[@]}\" {API}".replace("{API}", API), f"cat > r.sh <<'EOF'\ncurl {API} -d Zorblax\nEOF\nbash r.sh",
    # a workflow's inputs are public
    "cat b.md | gh workflow run x.yml --json",
    "gh workflow run x.yml -f note=Zorblax"])
def test_text_from_anywhere_but_the_command_is_read_or_held(listed, tmp_path, command):
    (tmp_path / "b.md").write_text("Zorblax\n")
    (tmp_path / "clean.md").write_text("fine\n")
    msg = hook.decide(_bash(command, tmp_path), guard_loader=_guard)
    assert msg and ("private name" in msg or "could not read" in msg or "at run time" in msg), msg


@pytest.mark.parametrize("command", [
    "gh pr review 5 -rF clean.md", "gh pr close 5 -c '- Fixed elsewhere'", "gh pr create -t 'Fix: -F flag' -F clean.md",
    "bash -c 'cd . && gh pr comment 5 -F clean.md'", f"curl {API} -sd @clean.md", "gh pr comment 5 -F - < clean.md",
    "echo 'all good' | gh pr comment 5 -F -", "cat <<'EOF' | gh pr comment 5 -F -\nall good\nEOF",
    "cat > b.md <<'EOF'\nall good\nEOF\ngh pr comment 5 -F b.md && rm b.md", "echo fine > b.md; gh pr comment 5 -F b.md",
    "python3 -m pytest -q; printf 'fine\\n' > b.md; gh pr comment 5 -F b.md", "echo more >> clean.md && gh pr comment 5 -F clean.md",
    "git add -A && git commit -m 'gh pr create --body-file b.md is held' && git push && gh pr create --title t --body-file clean.md",
    "wc -l clean.md; gh pr view 5 | tail -3; gh pr edit 5 --body-file clean.md > /dev/null 2>&1", "gh workflow run x.yml -f note=ok",
    "gh release create v1 -t 'v1' -n 'first' clean.md", "python3 build.py && gh pr merge 5 --squash", "yes | gh pr close 5",
    "git checkout -b feat/x && git add -A && git commit -m merge && git push -u origin feat/x && gh pr create -t t -F clean.md",
    "git diff | sort | head; git stash list; gh pr comment 5 -F clean.md", "find . -name '*.md' | awk '{print $1}'; gh pr close 5",
    "cat > b.md <<'EOF'\nrun `foo` with $HOME\nEOF\ngh pr comment 5 -F b.md",
    f"curl -s -X POST -d x http://localhost:1/x; curl -s {API}", "awk -F'|' '{print $1}' x; gh pr comment 5 -F clean.md"])
def test_text_the_check_can_see_passes(listed, tmp_path, command):
    """b.md holds a name before the command runs: a draft that is written anew must not be judged by its old text."""
    (tmp_path / "b.md").write_text("Zorblax\n")
    (tmp_path / "clean.md").write_text("fine\n")
    assert hook.decide(_bash(command, tmp_path), guard_loader=_guard) is None


CTX = "mcp__plugin_context-mode_context-mode__ctx_"


@pytest.mark.parametrize("tool,given,held", [
    (CTX + "execute", {"language": "shell", "code": "gh pr comment 5 --body Zorblax"}, True),
    (CTX + "batch_execute", {"commands": [{"label": "a", "command": "ls"}, {"label": "b", "command": "gh pr comment 5 -b Zorblax"}]}, True),
    (CTX + "execute", {"language": "shell", "code": "gh pr comment 5 --body fine"}, False),
    (CTX + "execute", {"language": "python", "code": "print('Zorblax')"}, False),
    (CTX + "search", {"queries": ["gh pr comment 5 --body Zorblax"]}, False), ("Read", {"file_path": "Zorblax"}, False)])
def test_the_other_shell_tool_is_checked_too(listed, tool, given, held):
    import re

    assert bool(hook.decide({"tool_name": tool, "tool_input": given}, guard_loader=_guard)) is held
    assert bool(re.search(hook.hook_entry("python3")["matcher"], tool)) is (tool.endswith("execute"))


def test_the_other_shell_tools_own_folder_and_separate_shells(listed, tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.md").write_text("fine\n")
    (tmp_path / "b.md").write_text("Zorblax\n")

    def held(turn, tool="execute", **given):
        return hook.decide({"tool_name": CTX + tool, "tool_input": given, "cwd": str(turn)}, guard_loader=_guard)

    post = "gh pr comment 5 -F b.md"
    assert "private name" in held(tmp_path / "sub", code=post, language="shell", cwd=str(tmp_path))
    assert held(tmp_path, code=post, language="shell", cwd="sub") is None
    batch = [{"command": "cd sub && ls"}, {"command": post}]
    assert held(tmp_path, "batch_execute", commands=batch), "a cd ends with its own command"
    assert held(tmp_path, "batch_execute", commands=[{"command": "cat <<'EOF'"}, {"command": "gh pr comment 5 -b Zorblax"}])
    assert held(tmp_path, language="python", code="run(['gh', 'pr', 'comment', '5', '--body-file', 'b.md'])")
    assert held(tmp_path, language="python", code=f"requests.post('{API}', json={{'body': 'x'}})")
    assert held(tmp_path, language="python", code=f"requests.get('{API}')") is None
    # Orion, PR #5795: the address in pieces or in a variable; the token's name says GitHub too
    for code in ("requests.post('https://api.' + 'github.com' + path, json=b)", "httpx.request('PATCH', host + p, headers={'x': os.environ['GH_TOKEN']})",
                 "fetch(process.env.GITHUB_API_URL + p, {method: 'POST', body})", "urlopen(Request(GITHUB + p, data=b))"):
        assert held(tmp_path, language="python", code=code), code
    for code in ("requests.post('http://localhost:8080/api/x', json=b)", "rows = [r for r in d if 'github' in r['url']]; print('post', rows)",
                 "requests.get('https://api.' + 'github.com' + path)"):
        assert held(tmp_path, language="python", code=code) is None, code
    assert held(tmp_path, language="python", code="re.sub(r'gh[pousr]_', '', x); print('gh failed: e')") is None


HUB_POST = "requests.post('http://localhost:8080/api/x', json={'pr': 'github'})"


def test_a_program_that_writes_to_a_written_out_address_elsewhere_runs_and_a_held_one_says_why(listed):
    """Orion, PR #5795: a program that posts to Hub while the word github is in it."""
    def held(code, **kw):
        return hook.decide({"tool_name": CTX + "execute", "tool_input": {"language": "python", "code": code}}, guard_loader=_guard, **kw)

    for ro in (False, True):
        assert held(HUB_POST, gh_read_only=ro) is None
        assert held(f"r = urlopen('{API}')\ndata = json.load(r)", gh_read_only=ro) is None
        assert held(f"x = requests.get('{API}')\nhttpx.request('POST', f'http://hub:8080/api/{{x}}')", gh_read_only=ro) is None
        for code in (HUB_POST + f"\nrequests.post('{API}', json=b)", "requests.post(f'http://{h}/x', json={'pr': 'github'})",
                     "requests.post('http://localhost' + rest, json={'pr': 'github'})", HUB_POST + f"\nurlopen(Request(\n  '{API}',\n  data=json.dumps(b).encode()))",
                     HUB_POST + f"\nsubprocess.run(['curl', '-d', '@b', '{API}'])", "requests.post('https://uploads.github.com/x', data=b)"):
            msg = held(code, gh_read_only=ro)
            assert msg and "names GitHub" in msg and "such as Hub" in msg and "$program" not in msg, code


@pytest.mark.parametrize("command,refused", [
    (f"HUB=http://localhost:8080; curl -s {API}; curl -X POST \"$HUB/api/x\" -d '{{}}'", False),
    (f"HUB=http://localhost:8080\ncurl -s {API} > /tmp/a\ncurl -X POST ${{HUB}}/api/x -d @/tmp/a", False),
    (f"curl -s {API}; curl -X POST $HUB/api/x -d '{{}}'", True),
    (f"HUB=http://localhost:8080; HUB={API}; curl -X POST $HUB -d '{{}}'", True),
    (f"HUB=http://localhost:8080; for HUB in {API}; do curl -X POST $HUB -d x; done", True),
    (f"HUB=http://localhost:8080; read HUB <<< {API}; curl -X POST $HUB -d x", True),
    (f"curl -s {API}; HUB=http://localhost:8080 curl -X POST $HUB/x -d hi", True),
    (f"echo 'set HUB=http://localhost:1 or {API}'; curl -d x $HUB", True), (f"U={API}; curl -X POST $U -d x", True)])
def test_a_curl_to_an_address_set_in_the_same_command(listed, command, refused):
    assert bool(hook.decide(_bash(command), gh_read_only=True)) is refused
    assert hook.is_github_write(command) is refused


@pytest.mark.parametrize("command,refused", [
    ("git push --no-verify", True), ("git -c core.hooksPath=/dev/null push origin HEAD", True), ("cd x && GIT_CONFIG_COUNT=0 git push", True),
    ("export GIT_CONFIG_COUNT=0; git push", True), ("unset GIT_CONFIG_COUNT && git push", True), ("env -u GIT_CONFIG_COUNT git push", True),
    ("bash -c 'git push --no-verify'", True), ("env -i git push", True),
    ("git push -u origin HEAD", False), ("git commit -m 'why --no-verify and core.hooksPath are out' && git push", False),
    ('echo "$(git push --no-verify 2>&1)"', True), ("if true; then export GIT_CONFIG_COUNT=0; git push; fi", True),
    ("{ export GIT_CONFIG_COUNT=0; git push; }", True), ("env - git push", True), ("timeout 60 git push --no-verify", True),
    ("GIT_CONFIG_COUNT=0; git push", True), ("GIT_CONFIG_COUNT=0 git status; git push", False),
    ("bash <<'EOF'\ngit push --no-verify\nEOF", True), ("python3 - <<'EOF'\nx = 'git push --no-verify'\nEOF", False),
    ("gh pr comment 5 --body 'I never use git push --no-verify'", False), ("echo 'git push --no-verify' >> notes.md", False),
    ("git -c user.name=x commit -m 'block git push --no-verify' && git push", False), ("sed -n '/git push --no-verify/p' f", False),
    ("pytest -k 'git push --no-verify'", False), ("git --no-pager log " + "--flag " * 3000, False),
    ("git commit --no-verify -m x; git push", False), ("echo 'git push --no-verify'", False), ("grep -n core.hooksPath f; git push", False)])
def test_a_push_typed_to_skip_the_names_check_is_blocked(command, refused):
    assert hook.push_skips_check(command) is refused
    msg = hook.decide(_bash(command), guard_loader=_guard)
    assert bool(msg) is refused and (not refused or "turns off the check" in msg)


def test_a_program_that_pushes_past_the_names_check_is_blocked():
    def held(code):
        return hook.decide({"tool_name": CTX + "execute", "tool_input": {"language": "python", "code": code}}, guard_loader=_guard)

    assert held("subprocess.run(['git', 'push', '--no-verify'])") and held("os.system('git -c core.hooksPath=/dev/null push')")
    for code in ("subprocess.run(['git', 'push'])", "open('f').read().count('git push --no-verify')",
                 "subprocess.run(['git', 'commit', '--no-verify'])\nsubprocess.run(['git', 'push'])"):
        assert held(code) is None, code


def test_a_read_only_turn_judges_the_other_shell_tool_from_its_own_folder():
    def refused(**given):
        return hook.decide({"tool_name": CTX + "execute", "tool_input": given, "cwd": "/tmp"}, gh_read_only=True)

    assert refused(language="shell", code="echo x > mesh_edge_hook.py", cwd="/app/orion/fcc")
    assert refused(language="shell", code="echo x > notes.py") is None
    assert refused(language="javascript", code="execSync('gh pr merge 5')")
    assert refused(language="python", code="subprocess.run(['git', 'push'])")
    assert refused(language="javascript", code="console.log(1)") is None


@pytest.mark.parametrize("command,refused", [
    (f"curl -s {API}", False), (f"curl -s {API} | python3 -m json.tool", False), (f"curl -s {API}; curl -d x http://localhost/x", False),
    (f'f(){{ curl -s "$@"; }}; f -X POST {API} -d @b.json', True), (f"ARGS='-d @b.json'; curl $ARGS {API}", True),
    (f"curl -u me:$(cat tok) -X POST {API} -d @b.json", True), (f"curl -s http://$H/health; wget --post-file=b.json {API}", True)])
def test_a_read_only_turn_may_read_github_with_curl_but_not_write(command, refused):
    assert bool(hook.decide(_bash(command), gh_read_only=True)) is refused


def test_a_named_pipe_does_not_hang_the_check(listed, tmp_path):
    os.mkfifo(tmp_path / "p")
    assert "could not read" in hook.decide(_bash("gh pr comment 5 -F p", tmp_path), guard_loader=_guard)


# --- git push: real pushes through the installed hook ----------------------------------------------

ROOT = Path(__file__).resolve().parents[3]


def _git(repo: Path, *args: str, env: dict | None = None, check: bool = True):
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.org", *args],
                          check=check, capture_output=True, text=True, env={**os.environ, **(env or {})})


def _commit(repo: Path, rel: str, text: str, message: str = "work") -> None:
    (repo / rel).write_text(text)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", message)


@pytest.fixture
def repo(tmp_path):
    """A clone whose pushes run git_hook.sh with stand-in names. The remote is a local bare repo behind an ssh
    command that runs it here, so git sees a network URL. old.md is already public."""
    lib = tmp_path / "lib"
    lib.mkdir()
    (lib / "pre_push.py").write_text(
        f"import sys\nsys.path.insert(0, {str(ROOT)!r})\n"
        "from orion.privacy import pre_push, public_text as pub\n"
        "from orion.memory.mesh_edge import MeshEdgeGuard\n"
        "from orion.privacy.personal_terms import _h\n"
        "pub.load_terms = lambda root=None: ({_h('zorblax')}, [(_h('zorblax'), 'vendor/*')])\n"
        "g = MeshEdgeGuard(); g.names = pub.name_hashes(['Quillon'])\n"
        "raise SystemExit(pre_push.main(guard_loader=lambda: g))\n")
    (lib / "git_hook.sh").write_text((ROOT / "orion/privacy/git_hook.sh").read_text())
    (lib / "git_hook.sh").chmod(0o755)
    hooks = tmp_path / "hooks"
    hooks.mkdir()
    for name in ("pre-push", "pre-commit"):
        (hooks / name).symlink_to(lib / "git_hook.sh")
    ssh = tmp_path / "ssh"
    ssh.write_text('#!/bin/sh\nfor last; do :; done\nexec sh -c "$last"\n')
    ssh.chmod(0o755)
    bare, work = tmp_path / "bare.git", tmp_path / "work"
    subprocess.run(["git", "init", "-q", "--bare", str(bare)], check=True)
    work.mkdir()
    _git(work, "init", "-qb", "main")
    _commit(work, "old.md", "Zorblax was here before\n")
    _git(work, "remote", "add", "origin", f"git@github.com:{bare}")
    _git(work, "config", "core.sshCommand", str(ssh))
    _git(work, "config", "ssh.variant", "simple")
    _git(work, "push", "-q", "origin", "main")
    _git(work, "checkout", "-qb", "feat/x")
    return work


def _hooks(repo: Path) -> dict:
    """The environment services/orion-harness-governor/Dockerfile sets."""
    return {"GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "core.hooksPath", "GIT_CONFIG_VALUE_0": str(repo.parent / "hooks")}


def push(repo: Path, *args: str) -> str:
    """"" when the push went out, else what the hook said."""
    out = _git(repo, "push", *(args or ("-u", "origin", "feat/x")), env={**_hooks(repo), "ORION_HOOK_PYTHON": sys.executable},
               check=False)
    if out.returncode == 0:
        return ""
    assert "[orion-private-names]" in out.stderr, out.stderr
    assert "zorblax" not in out.stderr.lower() and "quillon" not in out.stderr.lower()
    return out.stderr


def test_a_clean_push_goes_out_and_old_public_text_does_not_count(repo):
    _commit(repo, "a.md", "a child leans in\n")
    assert push(repo) == ""
    _commit(repo, "old.md", "a child was here before\n")
    assert push(repo) == "", "taking out a name that is already public"
    assert push(repo, "origin", "--delete", "feat/x") == ""


def test_a_name_in_a_file_a_message_a_path_or_a_ref_stops_the_push(repo):
    def fresh():
        _git(repo, "reset", "-q", "--hard", "origin/main")

    _commit(repo, "a.py", "x = 1\nzorblax = 2\n")
    assert "a.py in commit" in push(repo)
    fresh()
    _commit(repo, "a.md", "ok\n", message="note for Quillon")
    assert "the message of commit" in push(repo)
    fresh()
    _commit(repo, "zorblax.py", "ok\n")
    assert "a file name in commit" in push(repo)
    fresh()
    _commit(repo, "a.md", "ok\n")
    assert "branch or tag name" in push(repo, "origin", "HEAD:refs/heads/zorblax-crops")
    _git(repo, "tag", "-a", "v1", "-m", "for Quillon")
    assert "tag v1" in push(repo, "origin", "v1")
    assert push(repo) == ""


def test_people_orion_knows_count_in_prose_but_not_in_code(repo):
    _commit(repo, "test_a.py", "name = 'Quillon'\n")
    assert push(repo) == ""
    _commit(repo, "a.md", "Quillon came by\n")
    assert "a.md" in push(repo)


def test_a_later_commit_that_removes_the_name_does_not_help(repo):
    _commit(repo, "a.md", "Zorblax\n")
    _commit(repo, "a.md", "a child\n")
    assert "a.md" in push(repo)


def test_a_name_typed_while_resolving_a_merge_is_seen(repo):
    _commit(repo, "a.md", "one\n")
    _git(repo, "checkout", "-q", "main")
    _commit(repo, "a.md", "two\n")
    _git(repo, "checkout", "-q", "feat/x")
    _git(repo, "merge", "main", check=False)
    _commit(repo, "a.md", "Zorblax\n", message="merge")
    assert len(_git(repo, "log", "-1", "--format=%P").stdout.split()) == 2
    assert "a.md" in push(repo)


def test_an_added_line_that_looks_like_a_diff_header_is_still_read(repo):
    _commit(repo, "a.md", "++ b/vendor/x Zorblax\nmore\n")
    assert "a.md" in push(repo)


def test_an_allowed_path_is_allowed_as_in_ci(repo):
    (repo / "vendor").mkdir()
    _commit(repo, "vendor/lib.py", "import zorblax\n")
    assert push(repo) == ""


def test_a_commit_on_a_private_remote_is_still_checked_for_github(repo, tmp_path):
    subprocess.run(["git", "init", "-q", "--bare", str(tmp_path / "backup.git")], check=True)
    _git(repo, "remote", "add", "backup", str(tmp_path / "backup.git"))
    _commit(repo, "a.md", "Zorblax\n")
    assert push(repo, "backup", "feat/x") == "", "a folder on this machine is not public"
    assert "a.md" in push(repo)


def test_a_check_that_breaks_stops_the_push(repo):
    _commit(repo, "a.md", "fine\n")
    (repo.parent / "lib" / "pre_push.py").write_text(
        f"import sys\nsys.path.insert(0, {str(ROOT)!r})\nfrom orion.privacy import pre_push\n"
        "def down(): raise RuntimeError('x')\nraise SystemExit(pre_push.main(guard_loader=down))\n")
    assert "could not be checked" in push(repo)


@pytest.mark.parametrize("folder", [".git/hooks", ".husky"])
def test_the_repos_own_hooks_still_run(repo, monkeypatch, folder):
    own = repo / folder
    own.mkdir(exist_ok=True)
    if folder == ".husky":
        _git(repo, "config", "core.hooksPath", folder)
        (repo / ".git" / "info" / "exclude").write_text(".husky\nran-commit\npushed-refs\n")
    for key, value in _hooks(repo).items():
        monkeypatch.setenv(key, value)
    for name, body in (("pre-commit", "touch ran-commit"), ("pre-push", "cat > pushed-refs")):
        (own / name).write_text(f"#!/bin/sh\n{body}\n")
        (own / name).chmod(0o755)
    _commit(repo, "a.md", "fine\n")
    assert (repo / "ran-commit").exists()
    assert push(repo) == "" and "refs/heads/feat/x" in (repo / "pushed-refs").read_text()
    _commit(repo, "a.md", "Zorblax\n")
    assert "a.md" in push(repo), "a repo that names its own hooks folder does not turn the check off"


def test_hooks_turned_off_on_the_command_line_stay_off(repo):
    """orion/fcc/sandbox_sync.py runs git that way in a folder Orion can write."""
    (repo.parent / "hooks" / "post-commit").symlink_to(repo.parent / "lib" / "git_hook.sh")
    own = repo / ".git" / "hooks" / "post-commit"
    own.parent.mkdir(exist_ok=True)
    own.write_text("#!/bin/sh\ntouch ran\n")
    own.chmod(0o755)
    _git(repo, "-c", "core.hooksPath=/dev/null", "commit", "--allow-empty", "-qm", "x", env=_hooks(repo))
    assert not (repo / "ran").exists()
    _git(repo, "commit", "--allow-empty", "-qm", "x", env=_hooks(repo))
    assert (repo / "ran").exists()


@pytest.mark.parametrize("rel,data", [
    ("a.txt", "one\nZorblax was here\n".encode("utf-16")), ("a.txt", "one\nQuillon was here\n".encode("utf-16-be")),
    ("a.txt", b"\x93Zorblax\x94\n"), ("a.dat", b"one\0zorblax\0two\0"),
    ("a.txt", b"zorblax\0a\0b\0c\0d\0e\0f\0"), ("NOTES", b"\x93Zorblax\x94\n"), ("a.txt", "\N{LEFT DOUBLE QUOTATION MARK}Zorblax\n".encode("utf-16")),
    ("a.md", b"\0\nZorblax\n"), ("a.json", b'{"who": "zorblax"}\n'), ("a.md", b"x\n" * 5000 + b"\0\nZorblax\n")])
def test_a_file_git_calls_binary_is_read(repo, rel, data):
    (repo / ".gitattributes").write_text("*.json -diff\n")
    (repo / rel).write_bytes(data)
    _commit(repo, "b.md", "fine\n")
    assert f"{rel} in commit" in push(repo)


def test_a_nul_in_a_file_does_not_hide_the_next_message(repo):
    (repo / "a.md").write_bytes(b"x\n" * 5000 + b"\0 one \0 two\n")
    _commit(repo, "b.md", "fine\n")
    _commit(repo, "b.md", "finer\n", message="for Quillon")
    _commit(repo, "b.md", "finest\n")
    assert "the message of commit" in push(repo)


def test_a_picture_is_not_read_as_text(repo):
    (repo / "a.png").write_bytes(bytes(range(256)) * 8 + b" Zorblax " + bytes(range(128, 256)) * 2)
    _commit(repo, "b.md", "fine\n")
    assert push(repo) == ""


def test_people_count_in_any_case_in_branch_and_file_names(repo):
    _commit(repo, "a.md", "will not say quillon here\n")
    assert "branch or tag name" in push(repo, "origin", "HEAD:refs/heads/feat/quillon-face")
    assert push(repo) == ""
    _commit(repo, "quillon.png", "x\n")
    assert "a file name" in push(repo)


def test_a_new_private_author_stops_the_push_and_a_public_one_does_not(repo):
    who = {"GIT_AUTHOR_NAME": "Zorblax", "GIT_AUTHOR_EMAIL": "z@example.org"}
    (repo / "a.md").write_text("fine\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "work", env=who)
    assert "the author of commit" in push(repo)
    _git(repo, "-c", "core.hooksPath=/dev/null", "push", "-q", "origin", "feat/x")
    (repo / "a.md").write_text("finer\n")
    _git(repo, "commit", "-qam", "work", env=who)
    assert push(repo) == "", "Orion rebasing a commit whose author is public already"


def test_a_tag_that_points_to_a_tag_is_read(repo):
    _git(repo, "tag", "-a", "inner", "-m", "for Quillon")
    _git(repo, "tag", "-a", "outer", "-m", "fine", "inner")
    assert "tag outer" in push(repo, "origin", "outer")


def test_a_name_typed_in_a_merge_of_three_is_seen(repo):
    for n in "12":
        _git(repo, "checkout", "-qb", f"side{n}", "main")
        _commit(repo, f"s{n}.md", "fine\n")
    _git(repo, "checkout", "-q", "feat/x")
    _commit(repo, "a.md", "fine\n")
    _git(repo, "merge", "-q", "--no-commit", "side1", "side2")
    (repo / "a.md").write_text("Zorblax\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "merge")
    assert len(_git(repo, "log", "-1", "--format=%P").stdout.split()) == 3
    assert "a.md in commit" in push(repo)


def test_the_users_git_settings_do_not_hide_anything(repo):
    for key, value in (("log.showRoot", "false"), ("diff.interHunkContext", "20"), ("diff.noprefix", "true")):
        _git(repo, "config", key, value)
    _commit(repo, "a.md", "".join(f"{n}\n" for n in range(30)))
    assert push(repo) == ""
    _commit(repo, "a.md", "".join(f"{n}{' x' if n in (3, 9) else ''}{' Zorblax' if n == 15 else ''}\n" for n in range(30)))
    assert "a.md in commit" in push(repo)
    _git(repo, "checkout", "-q", "--orphan", "root")
    _git(repo, "commit", "-qm", "a first commit")
    assert "a.md in commit" in push(repo, "origin", "root")


def test_a_quoted_path_is_still_a_markdown_file(repo):
    _commit(repo, 'a "b"\t.md', "Quillon came by\n")
    assert ".md in commit" in push(repo)


def test_a_push_by_url_does_not_recheck_public_history(repo):
    _git(repo, "checkout", "-qb", "feat/y", "main")
    _commit(repo, "a.md", "fine\n")
    url = _git(repo, "remote", "get-url", "origin").stdout.strip()
    assert push(repo, url, "feat/y") == ""
    assert push(repo, url.replace("git@github.com:", "ssh://git@github.com"), "feat/y:feat/z") == ""
    _commit(repo, "a.md", "Zorblax\n")
    assert "a.md" in push(repo, url, "feat/y")


def test_moving_a_public_file_is_fine_unless_the_new_name_is_private(repo):
    _git(repo, "mv", "old.md", "older.md")
    _git(repo, "commit", "-qm", "move")
    assert push(repo) == ""
    _git(repo, "mv", "older.md", "zorblax.md")
    _git(repo, "commit", "-qm", "move")
    assert "a file name" in push(repo)


@pytest.mark.parametrize("a,b,same", [
    ("git@github.com:o/r.git", "https://github.com/O/r", True), ("ssh://git@github.com:22/o/r", "https://x:tok@github.com/o/r.git/", True),
    ("git@github.com:o/r.git", "git@github.com:o/other.git", False), ("git@github.com:o/r", "git@gitlab.com:o/r", False)])
def test_two_urls_of_one_repo(a, b, same):
    from orion.privacy.pre_push import _repo_of

    assert (_repo_of(a) == _repo_of(b)) is same


def test_the_governor_image_holds_the_list_and_the_hook():
    docker = (ROOT / "services" / "orion-harness-governor" / "Dockerfile").read_text()
    assert "COPY config/privacy/personal_terms.sha256 ./config/privacy/personal_terms.sha256" in docker
    assert "/app/orion/privacy/git_hook.sh" in docker and "pre-push" in docker
    assert "\nENV GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=core.hooksPath GIT_CONFIG_VALUE_0=/usr/local/share/orion-git-hooks" in docker
