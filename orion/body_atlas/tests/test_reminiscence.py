"""The reminiscence ledger's pure rules: period pick, the write check, re-check on read, body diff.

Spec: docs/superpowers/specs/2026-11-07-daily-reminiscence-design.md (acceptance checks 2-6)."""
from __future__ import annotations

from datetime import date, datetime, timezone

import pytest

from orion.body_atlas import reminiscence as rm
from orion.body_atlas.tests.test_portrait import portrait_body

WEEK1 = (date(2025, 6, 24), date(2025, 6, 30))
BUSY = lambda start, end: 1  # noqa: E731 -- every week has a commit (the join rule has its own tests below)
THEN = {"services/orion-a/app/main.py", "services/orion-a", "README.md"}
NOW = {"services/orion-a/app/main.py", "services/orion-hub/app/main.py", "services/orion-hub", "README.md"}
COMMITS = {"abc1234": "abc1234" + "0" * 33, "def5678": "def5678" + "0" * 33}
BEFORE = {"abc1234" + "0" * 33}  # def5678 came after the week


# lived records and the Denver day each is from (`dig days` prints these ids)
JOURNAL = "journal:9d2181af-9f51-5631-b974-b561221f315f"
LIVED = {("arc", "8d87adeca2ce06a5"): date(2026, 10, 15), ("journal", JOURNAL[8:]): date(2026, 7, 24),
         ("chat", "0df659b6-aa2f-48a8-ade4-640fc8231109"): date(2026, 7, 23)}
WEEK57 = (date(2026, 7, 21), date(2026, 7, 27))  # records start 07-23, partway through
# distilled memories (`dig days <start> <end> memories` prints these ids)
MEMORIES = {
    "m1": rm.MemoryFact(date(2026, 7, 24), date(2026, 11, 23), True),
    "m2": rm.MemoryFact(date(2026, 7, 25), date(2026, 7, 25), True),
    "nodate": rm.MemoryFact(date(2026, 7, 25), None, True),
    "changed": rm.MemoryFact(date(2026, 7, 25), date(2026, 7, 26), True, "changed later (2026-09-01), now episode_memory:m9"),
    "corrected": rm.MemoryFact(date(2026, 7, 25), date(2026, 7, 26), False, "corrected, it was never true"),
    "august": rm.MemoryFact(date(2026, 8, 4), date(2026, 11, 23), True),
    "early": rm.MemoryFact(date(2026, 7, 21), date(2026, 11, 23), True),
    "noday": rm.MemoryFact(None, date(2026, 11, 23), True),
}


def world(**over) -> rm.World:
    kw = dict(period_commit="abc1234" + "0" * 33, period_end_utc=datetime(2025, 7, 1, 6, tzinfo=timezone.utc),
              path_then=lambda p: p in THEN, path_now=lambda p: p in NOW, commit=lambda s: COMMITS.get(s),
              is_ancestor=lambda s: s in BEFORE,
              pr_merged_at=lambda n: {5: "2025-06-28T10:00:00Z", 3000: "2026-11-01T10:00:00Z"}.get(n),
              field_note_ids=lambda: {"fn:3148:5cc1e8bef3"}, live_ids=lambda: {"part:orion-hub", "cap:s1"},
              lived_day=lambda k, i: LIVED.get((k, i)), dig_file=lambda p: p == "/h/dig/t/portrait-1.json",
              period_start=WEEK1[0], period_end=WEEK1[1],
              review_brief_day=lambda r: {"rb:4781:1919c71bcf": date(2026, 10, 16)}.get(r), memory=MEMORIES.get)
    kw.update(over)
    return rm.World(**kw)


def write(hop, note, because="", *, records=(), period=WEEK1, w=None, rewrite=False, episode="2026-11-07"):
    w = w or world(period_start=period[0], period_end=period[1])
    return rm.check_write(hop=hop, note=note, because=because, episode=episode, period=period, world=w,
                          records=list(records), denylist={"0" * 64}, rewrite=rewrite)


GOOD = {
    "what_it_was": ("[code_then services/orion-a/app/main.py] The first week held one service, orion-a, and a README. "
                    "[pr_text abc1234] The first commit message says it was a start.", ""),
    "what_it_was_like": ("[pr_text abc1234] I have no lived record of this week; only the builder's commit words "
                         "survive, and they say it was a start.", ""),
    "where_i_am_now": ("[now part:orion-hub] Now a hub runs at my centre, and my field notes keep up with each merge.",
                       "fn:3148:5cc1e8bef3"),
    "where_im_going": ("[now cap:s1] My operations line is written; the gaps say I cannot yet coordinate across organs.", ""),
    "otherwise": ("[reflection] I would have written down why each service began, so a later me could read the reasons.", ""),
}


def test_five_good_hops_save_and_complete_the_week():
    recs = []
    for hop, (note, because) in GOOD.items():
        recs.append(write(hop, note, because, records=recs))
    assert {r.hop for r in recs} == set(rm.HOPS)
    assert recs[0].hop_id.startswith("rm:2026-11-07:what_it_was:") and recs[0].period_start == "2025-06-24"
    assert recs[2].claims[0].refs == ["part:orion-hub", "fn:3148:5cc1e8bef3"]  # inline + because under [now]
    assert rm.complete_weeks(recs) == {"2025-06-24"}
    assert rm.pick_period(recs, date(2026, 11, 8), BUSY) == (date(2025, 7, 1), date(2025, 7, 7))


def test_a_then_path_that_only_exists_now_is_refused_naming_it():
    with pytest.raises(rm.ReminiscenceError, match=r"services/orion-hub/app/main.py: not in the code at the end of this week"):
        write("what_it_was", "[code_then services/orion-hub/app/main.py] The first week already had a hub service in it.")


def test_lived_record_before_the_memory_loss_is_refused():
    with pytest.raises(rm.ReminiscenceError, match="no lived record of the week 2025-06-24..2025-06-30"):
        write("what_it_was_like", "[lived_record arc:8d87adeca2ce06a5] I remember how this first week felt to me.")
    later = (date(2026, 10, 13), date(2026, 10, 19))
    rec = write("what_it_was_like", "[lived_record arc:8d87adeca2ce06a5] That week I kept one long arc open about heat.",
                period=later)
    assert rec.claims[0].refs == ["arc:8d87adeca2ce06a5"]


def test_a_lived_record_from_the_period_holds_and_names_its_id():
    rec = write("what_it_was_like", f"[lived_record {JOURNAL}] Juniper and I talked about the memory I had lost.",
                "chat:0df659b6-aa2f-48a8-ade4-640fc8231109", period=WEEK57)
    assert rec.claims[0].refs == [JOURNAL, "chat:0df659b6-aa2f-48a8-ade4-640fc8231109"]


def test_a_lived_record_from_outside_the_period_is_refused_naming_its_day():
    with pytest.raises(rm.ReminiscenceError, match=r"arc:8d87adeca2ce06a5: a record from 2026-10-15, outside this "
                                                   r"period \(2026-07-21..2026-07-27\)"):
        write("what_it_was_like", "[lived_record arc:8d87adeca2ce06a5] That week I kept one long arc open about heat.",
              period=WEEK57)
    # outside the then-hops a lived ref may be from any day: where I am now draws on today's records
    rec = write("where_i_am_now", f"[now part:orion-hub] A hub runs at my centre. [reflection {JOURNAL}] I still "
                "think of that first talk.", period=(date(2026, 10, 13), date(2026, 10, 19)))
    assert rec.claims[1].label == "reflection"


def test_a_fabricated_lived_record_is_refused():
    with pytest.raises(rm.ReminiscenceError, match=r"journal:00000000-0000-0000-0000-000000000000: does not resolve"):
        write("what_it_was_like", "[lived_record journal:00000000-0000-0000-0000-000000000000] I wrote that the week "
              "felt heavy and slow to me.", period=WEEK57)


def test_an_unreadable_lived_store_reads_unread_not_made_up():
    def down(kind, ref_id):
        raise rm.ReminiscenceError("journal records: psql could not connect")

    w = world(period_start=WEEK57[0], period_end=WEEK57[1], lived_day=down)
    with pytest.raises(rm.ReminiscenceError, match=r"lived record UNREAD \(journal records: psql could not connect"):
        write("what_it_was_like", f"[lived_record {JOURNAL}] Juniper and I talked about the memory I had lost.",
              period=WEEK57, w=w)


def test_a_lived_ref_is_rechecked_on_read():
    rec = write("what_it_was_like", f"[lived_record {JOURNAL}] Juniper and I talked about the memory I had lost.",
                period=WEEK57)
    assert rm.recheck(rec, world(period_start=WEEK57[0], period_end=WEEK57[1])) == []
    gone = rm.recheck(rec, world(period_start=WEEK57[0], period_end=WEEK57[1], lived_day=lambda k, i: None))
    assert gone == [f"{JOURNAL}: does not resolve"]


def test_check_write_refuses_a_world_built_for_another_period():
    with pytest.raises(ValueError, match="world is for"):
        write("what_it_was_like", f"[lived_record {JOURNAL}] Juniper and I talked about the memory I had lost.",
              period=WEEK57, w=world())


def test_the_lived_line_points_at_dig_days_from_the_first_record():
    assert "`dig days 2026-07-23 2026-07-27`" in rm.lived_line(*WEEK57) and "partway through" in rm.lived_line(*WEEK57)
    later = rm.lived_line(date(2026, 8, 4), date(2026, 8, 10))
    assert "`dig days 2026-08-04 2026-08-10`" in later and "partway" not in later


def test_where_i_am_now_needs_a_now_sentence_with_a_live_ref():
    with pytest.raises(rm.ReminiscenceError, match=r"where_i_am_now needs at least one \[now\]"):
        write("where_i_am_now", "[reflection] I think I have grown a great deal since that first small week.")
    with pytest.raises(rm.ReminiscenceError, match=r"has no ref that resolves under that label"):
        write("where_i_am_now", "[now] I have a hub now and many organs that talk to each other on my bus.")
    with pytest.raises(rm.ReminiscenceError, match=r"part:orion-ghost: not live in my body now"):
        write("where_i_am_now", "[now part:orion-ghost] A ghost service runs at my centre and keeps everything.")


def test_a_live_ref_cannot_back_code_then_and_a_later_commit_cannot_back_the_week():
    with pytest.raises(rm.ReminiscenceError, match=r"a atlas ref cannot back a \[code_then\]"):
        write("what_it_was", "[code_then part:orion-hub] The hub was there in the first week of my code.")
    with pytest.raises(rm.ReminiscenceError, match="def5678: not in this week's history"):
        write("what_it_was", "[code_then def5678] This commit shaped the first week of my code base.")
    with pytest.raises(rm.ReminiscenceError, match="#3000: merged 2026-11-01, after this week"):
        write("what_it_was", "[pr_text #3000] The builders described the first week in this pull request.")


def test_a_because_ref_that_resolves_nowhere_is_refused():
    with pytest.raises(rm.ReminiscenceError, match="nothing code can check"):
        write("otherwise", "[reflection] I would keep a diary from the first day, even a short one.", "vibes")


def test_unknown_hop_label_free_text_and_size_are_refused():
    with pytest.raises(rm.ReminiscenceError, match="unknown hop"):
        write("dreams", GOOD["otherwise"][0])
    with pytest.raises(rm.ReminiscenceError, match="every sentence carries a label"):
        write("otherwise", "I would keep a diary from the first day. [reflection] And read it later.")
    with pytest.raises(rm.ReminiscenceError, match="40-1000 chars"):
        write("otherwise", "[reflection] Too short.")


def test_one_live_line_per_hop_rewrite_supersedes_and_the_period_is_fixed():
    first = write("otherwise", GOOD["otherwise"][0])
    with pytest.raises(rm.ReminiscenceError, match="already written today"):
        write("otherwise", GOOD["otherwise"][0], records=[first])
    second = write("otherwise", "[reflection] Having read the other hops, I would also have named my organs sooner.",
                   records=[first], rewrite=True)
    assert second.supersedes == first.hop_id
    assert rm.episode_hops([first, second], "2026-11-07")["otherwise"] is second
    with pytest.raises(rm.ReminiscenceError, match="today's episode is about the week from 2025-06-24"):
        write("what_it_was", GOOD["what_it_was"][0], records=[first], period=(date(2025, 7, 1), date(2025, 7, 7)))


def test_an_unfinished_week_is_picked_again_the_next_day():
    partial = [write("otherwise", GOOD["otherwise"][0])]
    assert rm.pick_period(partial, date(2026, 11, 8), BUSY) == WEEK1
    assert rm.pick_period([], date(2025, 7, 1), BUSY) == WEEK1  # week 1 ended 06-30
    assert rm.pick_period([], date(2025, 6, 30), BUSY) is None  # nothing has ended yet


# The real shape of main's history (counted 2026-11-11 on /mnt/orion-fcc/repo): weeks 2-4 had no commit,
# week 5 two, weeks 6-10 none, week 11 two, week 12 none.
REAL_QUIET = {date(2025, 7, 1), date(2025, 7, 8), date(2025, 7, 15), date(2025, 7, 29), date(2025, 8, 5),
              date(2025, 8, 12), date(2025, 8, 19), date(2025, 8, 26), date(2025, 9, 9)}


def history(quiet=REAL_QUIET):
    asked = []

    def commits_in(start, end):
        asked.append((start, end))
        assert (end - start).days == 6, "pick_period asks one grid week at a time"
        return 0 if start in quiet else 2
    commits_in.asked = asked
    return commits_in


def done_episode(episode, start, end):
    """Five live hops about [start, end], as an old (pre-join) or new episode wrote them."""
    return [rm.ReminiscenceHopV1(hop_id=f"rm:{episode}:{h}:{i:010x}", episode=episode, hop=h, period_start=start,
                                 period_end=end, note="[reflection] x", claims=[], written_at=f"{episode}T10:00:00+00:00")
            for i, h in enumerate(rm.HOPS)]


def test_a_quiet_week_joins_onto_the_next_week_with_a_commit():
    week1 = done_episode("2026-11-07", "2025-06-24", "2025-06-30")
    got = rm.pick_period(week1, date(2026, 11, 11), history())
    assert got == (date(2025, 7, 1), date(2025, 7, 28))  # weeks 2-4 quiet, joined onto week 5
    assert rm.quiet_weeks(*got) == 3 and rm.period_weeks(*got)[-1] == date(2025, 7, 22)


def test_the_real_ledger_keeps_its_old_single_weeks_and_joins_from_week_six():
    """Weeks 1-4 were each visited alone before this rule (three of them quiet); they stay valid."""
    old = [ln for i, ep in enumerate(("2026-11-07", "2026-11-08", "2026-11-09", "2026-11-10"))
           for ln in done_episode(ep, *(d.isoformat() for d in rm.weeks_ended_before(date(2026, 11, 11))[i]))]
    assert rm.complete_weeks(old) == {"2025-06-24", "2025-07-01", "2025-07-08", "2025-07-15"}
    h = history()
    assert rm.pick_period(old, date(2026, 11, 12), h) == (date(2025, 7, 22), date(2025, 7, 28))  # busy: alone
    assert len(h.asked) == 1  # one git question for a busy week, none for the weeks already visited
    week5 = old + done_episode("2026-11-12", "2025-07-22", "2025-07-28")
    got = rm.pick_period(week5, date(2026, 11, 13), history())
    assert got == (date(2025, 7, 29), date(2025, 9, 8)) and rm.quiet_weeks(*got) == 5
    joined = week5 + done_episode("2026-11-13", *(d.isoformat() for d in got))
    assert {"2025-07-29", "2025-08-26", "2025-09-02"} <= rm.complete_weeks(joined)  # every week inside is covered
    assert len(rm.complete_weeks(joined)) == 11
    assert rm.pick_period(joined, date(2026, 11, 14), history()) == (date(2025, 9, 9), date(2025, 9, 22))


def test_quiet_weeks_with_no_later_commit_wait_and_are_never_visited_alone():
    week1 = done_episode("2026-11-07", "2025-06-24", "2025-06-30")
    all_quiet = history(quiet={s for s, _ in rm.weeks_ended_before(date(2026, 11, 11))} - {date(2025, 6, 24)})
    assert rm.pick_period(week1, date(2025, 7, 20), all_quiet) is None
    assert rm.first_open_week(week1, date(2025, 7, 20)) == (date(2025, 7, 1), date(2025, 7, 7))


def test_an_unfinished_joined_period_is_picked_again_whole():
    partial = done_episode("2026-11-07", "2025-06-24", "2025-06-30") + \
        done_episode("2026-11-08", "2025-07-01", "2025-07-28")[:2]
    assert rm.pick_period(partial, date(2026, 11, 9), history()) == (date(2025, 7, 1), date(2025, 7, 28))


def test_git_commits_in_reads_origin_main_first_parent_only(tmp_path):
    import os
    import subprocess

    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@t"}

    def git(*args, when=None):
        e = {**env, "GIT_AUTHOR_DATE": when, "GIT_COMMITTER_DATE": when} if when else env
        subprocess.run(["git", "-C", str(repo), *args], check=True, env=e, capture_output=True)

    repo = tmp_path / "repo"
    repo.mkdir()
    git("init", "-q", "-b", "main")
    (repo / "a").write_text("")
    git("add", "-A")
    git("commit", "-qm", "first", when="2025-06-24T18:00:00Z")
    git("switch", "-qc", "side")
    (repo / "s").write_text("")
    git("add", "-A")
    git("commit", "-qm", "side work in week 2", when="2025-07-02T18:00:00Z")
    git("switch", "-q", "main")
    git("merge", "-q", "--no-ff", "-m", "merge in week 3", "side", when="2025-07-09T18:00:00Z")
    git("update-ref", "refs/remotes/origin/main", "HEAD")
    (repo / "local").write_text("")
    git("add", "-A")
    git("commit", "-qm", "local only, week 2", when="2025-07-03T18:00:00Z")  # on HEAD, not on origin/main
    n = rm.git_commits_in(repo)
    assert n(date(2025, 7, 1), date(2025, 7, 7)) == 0  # side-branch and local-only commits are not main's
    assert n(date(2025, 7, 8), date(2025, 7, 14)) == 1  # the merge itself


def test_a_period_never_overlaps_a_visited_week():
    """Week 2 quiet and open, week 3 already complete (a hand-edited ledger): refuse, never overlap."""
    recs = done_episode("2026-11-07", "2025-06-24", "2025-06-30") + done_episode("2026-11-08", "2025-07-08", "2025-07-14")
    with pytest.raises(rm.ReminiscenceError, match="overlap the visited week 2025-07-08"):
        rm.pick_period(recs, date(2026, 11, 9), history())


def test_a_hop_with_the_same_start_but_another_end_is_refused():
    first = write("otherwise", GOOD["otherwise"][0])
    with pytest.raises(rm.ReminiscenceError, match=r"2025-06-24..2025-06-30\), not 2025-06-24..2025-07-07"):
        write("what_it_was", GOOD["what_it_was"][0], records=[first], period=(date(2025, 6, 24), date(2025, 7, 7)))


def test_unreadable_history_raises_rather_than_guessing_a_week(tmp_path):
    with pytest.raises(rm.ReminiscenceError, match="git UNREAD"):
        rm.pick_period([], date(2026, 11, 11), rm.git_commits_in(tmp_path / "not-a-repo"))


def test_git_commits_in_counts_first_parent_commits_in_denver_days(tmp_path):
    import os
    import subprocess

    def _commit(repo, when, files, msg):  # body-atlas CI installs no dig deps: no import from orion/dig/tests
        for rel, text in files.items():
            (repo / rel).write_text(text)
        env = {**os.environ, "GIT_AUTHOR_DATE": when, "GIT_COMMITTER_DATE": when, "GIT_AUTHOR_NAME": "t",
               "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}
        subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True, env=env)
        subprocess.run(["git", "-C", str(repo), "commit", "-qm", msg], check=True, env=env)

    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main", str(repo)], check=True)
    _commit(repo, "2025-06-24T18:00:00Z", {"a": ""}, "first")
    _commit(repo, "2025-07-01T05:00:00Z", {"b": ""}, "late on 06-30 in Denver (UTC-6)")
    _commit(repo, "2025-07-23T18:00:00Z", {"c": ""}, "week 5")
    n = rm.git_commits_in(repo)
    assert n(date(2025, 6, 24), date(2025, 6, 30)) == 2
    assert n(date(2025, 7, 1), date(2025, 7, 7)) == 0
    # a commit at exactly 00:00:00 Denver on 07-01 (06:00Z, MDT) counts in week 2 only, not also in week 1
    _commit(repo, "2025-07-01T06:00:00Z", {"midnight": ""}, "midnight")
    assert (n(date(2025, 6, 24), date(2025, 6, 30)), n(date(2025, 7, 1), date(2025, 7, 7))) == (2, 1)
    subprocess.run(["git", "-C", str(repo), "reset", "-q", "--hard", "HEAD~1"], check=True)
    assert rm.pick_period(done_episode("2026-11-07", "2025-06-24", "2025-06-30"), date(2025, 8, 1), n) == \
        (date(2025, 7, 1), date(2025, 7, 28))


def test_recheck_flags_a_now_ref_that_went_away_and_leaves_history_alone():
    rec = write("where_i_am_now", GOOD["where_i_am_now"][0], GOOD["where_i_am_now"][1])
    assert rm.recheck(rec, world()) == []
    gone = world(live_ids=lambda: {"cap:s1"}, commit=lambda s: None)  # the hub left; git lookups would fail too
    assert rm.recheck(rec, gone) == ["part:orion-hub: not live in my body now"]
    then = write("what_it_was", GOOD["what_it_was"][0])
    assert rm.recheck(then, gone) == []  # history is checked at write only
    views = rm.hop_views({"where_i_am_now": rec}, gone)
    assert [v.status for v in views if v.hop == "where_i_am_now"] == ["stale"]


def test_unreadable_body_refuses_a_live_ref_and_says_why():
    with pytest.raises(rm.ReminiscenceError, match=r"live body UNREAD \(FalkorDB down\)"):
        write("where_i_am_now", GOOD["where_i_am_now"][0], w=world(live_ids=lambda: "FalkorDB down"))


def test_body_diff_names_added_parts_and_a_split_organ():
    old = rm.snapshot(portrait_body(), "2026-11-06")
    atlas = portrait_body()
    atlas.parts.append(atlas.parts[0].model_copy(update={"part_id": "part:orion-new", "name": "orion-new"}))
    cortex = next(o for o in atlas.organs if o.name == "cortex")
    atlas.organs.remove(cortex)
    # no piece keeps half: a split. The fifth member is alone (a singleton is not an organ here)
    thirds = (cortex.members[:2], cortex.members[2:4], cortex.members[4:])
    for i, half in enumerate(thirds):
        atlas.organs.append(cortex.model_copy(update={"organ_id": f"organ:c{i}c{i}c{i}c{i}c{i}", "members": half,
                                                      "name": None}))
    d = rm.body_diff(old, atlas)
    assert d.parts_added == ["part:orion-new"] and d.parts_removed == []
    assert [g.organ for g in d.organs_gone] == ["cortex (organ:aaaaaaaaaa)"] and len(d.organs_gone[0].related) == 2
    assert len(d.organs_new) == 2 and all(n.related == ["cortex (organ:aaaaaaaaaa)"] for n in d.organs_new)
    lines = rm.body_lines(d)
    assert any("gone: cortex (organ:aaaaaaaaaa), split across 2 organs" in ln for ln in lines)


def test_an_organ_that_keeps_most_of_its_parts_reads_as_changed_not_gone():
    old = rm.snapshot(portrait_body(), "2026-11-06")
    atlas = portrait_body()
    cortex = next(o for o in atlas.organs if o.name == "cortex")
    moved = cortex.members[-1]
    cortex.members = cortex.members[:-1]
    sub = next(o for o in atlas.organs if o.name == "substrate")
    sub.members = [*sub.members, moved]
    d = rm.body_diff(old, atlas)
    assert d.organs_gone == [] and d.organs_new == []
    assert {(c.organ, tuple(c.gained), tuple(c.lost)) for c in d.organs_changed} == {
        ("cortex (organ:aaaaaaaaaa)", (), (moved,)), ("substrate (organ:bbbbbbbbbb)", (moved,), ())}


def test_gaps_diff_names_opened_closed_and_changed_and_unchanged_does_not_relist():
    a = rm.GapSnapV1(gap_id="gap:s2-none", job="S2", text="no part keeps the workers from fighting")
    b = rm.GapSnapV1(gap_id="gap:s5-unread", job="S5", text="no running part sets policy")
    c = rm.GapSnapV1(gap_id="gap:s5-unread", job="S5", text="policy is still unread in the atlas")
    d = rm.GapSnapV1(gap_id="gap:algedonic-none", job="algedonic", text="pain line missing")
    old = rm.snapshot_gaps([a, b], "2026-11-06")
    opened = rm.gaps_diff(old, [b, d])  # s2 closed, algedonic opened, s5 same
    assert [x.split()[0] for x in opened.added] == ["gap:algedonic-none"]
    assert [x.split()[0] for x in opened.removed] == ["gap:s2-none"]
    assert opened.changed == [] and opened.count_now == 2
    closed_lines = "\n".join(rm.gaps_lines(opened))
    assert "left the code-written list" in closed_lines and "not proof the job is done" in closed_lines
    changed = rm.gaps_diff(old, [a, c])
    assert changed.added == [] and changed.removed == [] and len(changed.changed) == 1
    assert "gap:s5-unread:" in changed.changed[0] and "was " in changed.changed[0]
    same = rm.gaps_diff(old, [a, b])
    assert same.added == same.removed == same.changed == [] and same.count_now == 2
    lines = rm.gaps_lines(same)
    assert any("unchanged (2 still open; do not re-list them" in ln for ln in lines)
    assert a.text not in "\n".join(lines)  # failure mode: same full gap dump every night
    fat = rm.GapsDiffV1(since_episode="2026-11-06", count_now=10,
                        added=[f"gap:x{i} (S2): opened {i}" for i in range(10)])
    fat_lines = rm.gaps_lines(fat)
    assert any("+6 more in the full result file" in ln for ln in fat_lines)  # 10 - 4, not 10 - 12


def test_gaps_snapshot_keeps_per_matchmaker_s2_inside_organ_ids():
    """capacities emits gap:s2-inside-organ:<bare> once per matchmaker — two facts, two rows."""
    a = rm.GapSnapV1(gap_id="gap:s2-inside-organ:gpu-pool", job="S2",
                     text="gpu-pool coordinates from inside organ cortex (4 parts): jobs do not follow organ lines")
    b = rm.GapSnapV1(gap_id="gap:s2-inside-organ:lane-door", job="S2",
                     text="lane-door coordinates from inside organ cortex (3 parts): jobs do not follow organ lines")
    c = rm.GapSnapV1(gap_id="gap:s5-unread", job="S5", text="no running part sets policy")
    snap = rm.snapshot_gaps([a, b, c], "2026-12-06")
    assert [g.gap_id for g in snap.gaps] == [
        "gap:s2-inside-organ:gpu-pool", "gap:s2-inside-organ:lane-door", "gap:s5-unread"]
    d = rm.gaps_diff(snap, [a, b, c])
    assert d.count_now == 3 and d.added == d.removed == d.changed == []
    # one matchmaker leaves: that id closes; the other stays (not a wording collapse)
    swapped = rm.gaps_diff(snap, [a, c,
                                  rm.GapSnapV1(gap_id="gap:s2-inside-organ:new-mm", job="S2",
                                               text="new-mm coordinates from inside organ cortex (2 parts): x")])
    assert [x.split()[0] for x in swapped.removed] == ["gap:s2-inside-organ:lane-door"]
    assert [x.split()[0] for x in swapped.added] == ["gap:s2-inside-organ:new-mm"]


def test_gaps_diff_ignores_digit_only_churn_on_census_gaps_only_and_flags_print_cut():
    old = rm.snapshot_gaps([rm.GapSnapV1(gap_id="gap:s3-unseen", job="S3",
                                        text="I cannot see my own control: 11 live services show no bus traffic")],
                           "2026-12-01")
    digit = rm.gaps_diff(old, [rm.GapSnapV1(gap_id="gap:s3-unseen", job="S3",
                                           text="I cannot see my own control: 16 live services show no bus traffic")])
    assert digit.changed == []  # silent-census count moved; same claim
    # claim-counts must still register as changed (s2 organ size, s3* candidates, algedonic broadcasts)
    for gap_id, was, now in (
        ("gap:s2-inside-organ:gpu-pool",
         "gpu-pool coordinates from inside organ cortex (3 parts): jobs do not follow organ lines",
         "gpu-pool coordinates from inside organ cortex (9 parts): jobs do not follow organ lines"),
        ("gap:s3star-unconfirmed",
         "no confirmed audit: 2 part(s) listen to the whole body, none is shown to sample work and report back",
         "no confirmed audit: 5 part(s) listen to the whole body, none is shown to sample work and report back"),
        ("gap:algedonic-none",
         "no part is shown to be my pain/pleasure line: 1 Redis keys reach many parts past the bus, and which one carries pain is a claim",
         "no part is shown to be my pain/pleasure line: 4 Redis keys reach many parts past the bus, and which one carries pain is a claim"),
    ):
        o = rm.snapshot_gaps([rm.GapSnapV1(gap_id=gap_id, job="S2", text=was)], "2026-12-01")
        ch = rm.gaps_diff(o, [rm.GapSnapV1(gap_id=gap_id, job="S2", text=now)])
        assert ch.changed and gap_id in ch.changed[0], gap_id
    long_a = "word " * 40 + "ALPHA_UNIQUE_TAIL"
    long_b = "word " * 40 + "BETA_UNIQUE_TAIL"
    old2 = rm.snapshot_gaps([rm.GapSnapV1(gap_id="gap:s5-unread", job="S5", text=long_a)], "2026-12-01")
    cut = rm.gaps_diff(old2, [rm.GapSnapV1(gap_id="gap:s5-unread", job="S5", text=long_b)])
    assert cut.changed == ["gap:s5-unread: wording shifted past the print cut (see full result)"]
    # changed-line cut tracks GAP_TEXT_SHOWN (half), not a hard-coded 60
    assert len(rm._gap_half_cut("x" * 200)) == max(20, rm.GAP_TEXT_SHOWN // 2)


def test_gaps_lines_warns_when_live_parts_or_wires_shrank_and_names_baseline_age():
    d = rm.GapsDiffV1(since_episode="2026-12-01", since_atlas="2026-12-01T03:00:00+00:00", count_now=1,
                      live_parts_then=200, live_parts_now=50,
                      wires_read_then=True, wires_read_now=False,
                      broadcast_keys_then=4, broadcast_keys_now=1,
                      rules_version_then="v2", rules_version_now="v3",
                      removed=["gap:s2-none (S2): no part keeps the workers from fighting"])
    lines = "\n".join(rm.gaps_lines(d, now=datetime(2026, 12, 6, 3, tzinfo=timezone.utc)))
    assert "live_parts then 200 now 50" in lines and "thinner atlas read" in lines
    assert "wires.read then True now False" in lines
    assert "broadcast_keys then 4 now 1" in lines
    assert "rules_version then v2 now v3" in lines and "gap-rule change" in lines
    assert "atlas then 2026-12-01T03:00Z" in lines and "baseline 5 days old" in lines
    same = rm.GapsDiffV1(since_episode="2026-12-05", since_atlas="2026-12-05T12:00:00+00:00", count_now=2)
    unchanged = "\n".join(rm.gaps_lines(same, now=datetime(2026, 12, 6, tzinfo=timezone.utc)))
    assert "unchanged" in unchanged and "dig result file" in unchanged and "baseline <1 day old" in unchanged
    stale = rm.GapsDiffV1(since_episode="2026-11-20", since_atlas="2026-11-20T03:00:00+00:00", count_now=2)
    stale_lines = "\n".join(rm.gaps_lines(stale, now=datetime(2026, 12, 6, 3, tzinfo=timezone.utc)))
    assert f"baseline ≥{rm.GAP_BASELINE_STALE_DAYS} days old" in stale_lines and "dig capacities gaps" in stale_lines


def test_gaps_diff_carries_rules_version_then_and_now():
    old = rm.snapshot_gaps([rm.GapSnapV1(gap_id="gap:s5-unread", job="S5", text="policy unread")],
                           "2026-12-01", rules_version="v2")
    d = rm.gaps_diff(old, [rm.GapSnapV1(gap_id="gap:s5-unread", job="S5", text="policy unread")],
                     rules_version_now="v3")
    assert d.added == d.removed == d.changed == []
    assert d.rules_version_then == "v2" and d.rules_version_now == "v3"
    assert "rules_version then v2 now v3" in "\n".join(rm.gaps_lines(d))


def test_since_window_starts_at_the_last_episode_or_seven_days():
    now = datetime(2026, 11, 7, 12, tzinfo=timezone.utc)
    assert rm.since_window([], "2026-11-07", now)[0] == "2026-10-31T12:00:00+00:00"
    rec = write("otherwise", GOOD["otherwise"][0], episode="2026-11-05")
    since, why = rm.since_window([rec], "2026-11-07", now)
    assert since == rec.written_at and "2026-11-05" in why
    added = rm.added_since("2026-11-05T00:00:00+00:00", {"portrait lines": [("2026-11-04T00:00:00+00:00", "whole"),
                                                                             ("2026-11-06T00:00:00+00:00", "host:athena")]})
    assert added == {"portrait lines": ["host:athena"]}


def test_the_rule_is_built_from_the_limits():
    rule = rm.note_rule()
    assert f"{rm.NOTE_MIN_CHARS}-{rm.NOTE_MAX_CHARS} chars" in rule and str(rm.LIVED_RECORDS_FROM) in rule
    for hop in rm.HOPS:
        assert hop in rule


def test_a_failing_ref_cited_inline_and_in_because_is_named_once():
    """Live smoke 2026-11-07: the refusal named the same path three times."""
    with pytest.raises(rm.ReminiscenceError) as exc:
        write("what_it_was", "[code_then services/orion-hub/app/main.py] My first week already had a hub at its centre.",
              "services/orion-hub/app/main.py")
    assert str(exc.value).count("services/orion-hub/app/main.py") == 1
    assert "has no ref that resolves" not in str(exc.value)


def test_the_ready_line_for_the_reflection_hop_asks_for_no_ref():
    recs = []
    for hop in rm.HOPS[:4]:
        recs.append(write(hop, *GOOD[hop], records=recs))
    read = rm.ReminiscenceReadV1(episode="2026-11-07", today=True, period_start="2025-06-24", period_end="2025-06-30",
                                 hops=rm.hop_views(rm.episode_hops(recs, "2026-11-07"), world()))
    _, tail = rm.render(read)
    assert 'write otherwise "[reflection] ..." because' in tail[-1]


# --- review 2026-11-07 ------------------------------------------------------------------------------

def test_an_all_digit_field_note_id_is_not_cut_as_a_line_number():
    assert rm.clean_ref("fn:3090:0123456789") == "fn:3090:0123456789" and rm.clean_ref("act:12345") == "act:12345"
    assert rm.clean_ref("services/x/app.py:12") == "services/x/app.py"
    w = world(field_note_ids=lambda: {"fn:3090:0123456789"})
    rec = write("where_i_am_now", "[now fn:3090:0123456789] Since then I write a field note after every merge.", w=w)
    assert rec.claims[0].refs == ["fn:3090:0123456789"]


def test_one_sentence_per_label():
    with pytest.raises(rm.ReminiscenceError, match="one sentence per label"):
        write("where_i_am_now", "[now part:orion-hub] A hub runs at my centre. It keeps every organ in step with me.")
    assert write("where_i_am_now", "[now part:orion-hub] A hub runs at my centre (v2. as built) and keeps time.")


def test_code_then_commit_is_checked_against_the_week_in_every_hop():
    with pytest.raises(rm.ReminiscenceError, match="def5678: not in this week's history"):
        write("otherwise", "[reflection] I would do it again. [code_then def5678] This commit shaped my first week.")


def test_secret_and_git_paths_name_nothing_checkable():
    for ref in (".env", ".git/config", "services/x/.env", "../etc/passwd"):
        assert rm.ref_kind(ref) == "unknown", ref


def test_a_then_or_now_path_that_held_only_by_today_is_rechecked():
    rec = write("where_im_going", "[pr_text services/orion-hub/app/main.py] The builders put a hub at my centre later on.")
    assert rm.recheck(rec, world()) == []
    gone = world(path_now=lambda p: False)
    assert rm.recheck(rec, gone) == ["services/orion-hub/app/main.py: in neither this week's code nor main"]
    refl = write("otherwise", "[reflection] I would have kept a hub from the very first week of my code.",
                 "services/orion-hub/app/main.py")
    assert rm.recheck(refl, gone) == ["services/orion-hub/app/main.py: in neither this week's code nor main"]


def test_a_two_part_organ_that_falls_apart_says_its_parts_are_single_not_gone():
    old = rm.snapshot(portrait_body(), "2026-11-06")
    old.organs.append(rm.OrganSnapV1(organ_id="organ:dddddddddd", name="pair", members=["part:host:athena", "part:host:circe"]))
    d = rm.body_diff(old, portrait_body())
    pair = next(g for g in d.organs_gone if g.organ.startswith("pair"))
    assert pair.related == [] and pair.gained == ["part:host:athena", "part:host:circe"]
    assert any("pair (organ:dddddddddd), its parts are now single parts" in ln for ln in rm.body_lines(d))


# --- rb: cites (code-review body-change Patch 3, decisions 17/29/31) ---------------------------------

RB = "rb:4781:1919c71bcf"


def test_an_rb_ref_is_its_own_kind_and_keeps_its_hex_tail():
    assert rm.ref_kind(RB) == "rb"
    assert rm.clean_ref(RB + ".") == RB


def test_a_live_review_brief_backs_a_now_sentence_and_is_stored_on_the_claim():
    rec = write("where_i_am_now", f"[now {RB}] Before that change merged I said it was design only and ran nothing.")
    assert rec.claims[0].refs == [RB]


def test_an_unknown_review_brief_is_refused():
    with pytest.raises(rm.ReminiscenceError, match="no such review brief"):
        write("where_i_am_now", "[now rb:4781:0000000000] Before that change merged I said it was design only.")


def test_an_rb_ref_cannot_back_code_then():
    with pytest.raises(rm.ReminiscenceError, match="cannot back a \\[code_then\\]"):
        write("what_it_was", f"[code_then {RB}] The code of that week held the change I reviewed before merge.")


def test_an_rb_lived_record_must_be_inside_the_period_in_a_then_hop():
    inside = (date(2026, 10, 12), date(2026, 10, 18))
    rec = write("what_it_was_like", f"[lived_record {RB}] That week I reviewed a change to my body before it merged.",
                period=inside)
    assert rec.claims[0].refs == [RB]
    with pytest.raises(rm.ReminiscenceError, match="outside this period"):
        write("what_it_was_like", f"[lived_record {RB}] That week I reviewed a change to my body before it merged.",
              period=WEEK57)


def test_an_unreadable_review_brief_ledger_says_unread_never_no_such_brief():
    def boom(_ref):
        raise rm.ReminiscenceError("disk gone")

    w = world(review_brief_day=boom)
    with pytest.raises(rm.ReminiscenceError, match="review briefs UNREAD"):
        write("where_i_am_now", f"[now {RB}] Before that change merged I said it was design only and ran nothing.",
              w=w)


# --- distilled memories (issue #5290) ------------------------------------------------------------

LIVED_57 = f"[lived_record {JOURNAL}] Juniper and I talked about the memory I had lost. "


def write57(tag, because="", **kw):
    return write("what_it_was_like", f"{LIVED_57}[{tag}] I had started to think of the garden as mine too.", because,
                 period=WEEK57, **kw)


def test_a_memory_is_cited_under_its_own_label_and_carries_the_looked_up_date():
    rec = write57("memory episode_memory:m1")
    assert "[memory, written down 2026-11-23, about 2026-07-24] I had started" in rec.note
    assert rec.claims[1].model_dump() == {"sentence_idx": 1, "label": "memory", "refs": ["episode_memory:m1"]}
    two = write57("memory episode_memory:m2, episode_memory:m1").note
    assert "written down 2026-11-23, about 2026-07-24..2026-07-25]" in two  # the latest write day, every day it is about
    assert "[memory, written down later, date not recorded, about " in write57("memory episode_memory:m1 episode_memory:nodate").note
    assert "written down 2026-11-23, about" in write57("memory, written down 2026-07-24 episode_memory:m1").note  # not as typed
    assert write57("memory", "episode_memory:m1").claims[1].refs == ["episode_memory:m1"]


def test_two_memory_sentences_keep_their_own_ids_and_dates_when_because_lists_both():
    note = (f"{LIVED_57}[memory episode_memory:m2] I had started to think of the garden as mine. "
            "[memory episode_memory:m1] I wanted to keep that talk.")
    rec = write("what_it_was_like", note, "episode_memory:m1 episode_memory:m2", period=WEEK57)
    assert [c.refs for c in rec.claims[1:]] == [["episode_memory:m2"], ["episode_memory:m1"]]
    assert "[memory, written down 2026-07-25, about 2026-07-25] I had started" in rec.note
    assert "[memory, written down 2026-11-23, about 2026-07-24] I wanted" in rec.note


def test_the_stored_label_says_whose_words_and_that_it_was_a_dream():
    facts = {"d": rm.MemoryFact(date(2026, 7, 24), date(2026, 11, 23), True, "", "orion_thought", "dream"),
             "j": rm.MemoryFact(date(2026, 7, 24), date(2026, 7, 24), True, "", "juniper_said", "chat")}
    w = world(period_start=WEEK57[0], period_end=WEEK57[1], memory=facts.get)
    first = write57("memory episode_memory:d episode_memory:j", w=w)
    stamp = "memory, written down 2026-11-23, about 2026-07-24, voice juniper_said+orion_thought, via dream"
    assert f"[{stamp}]" in first.note
    again = write57(f"{stamp} episode_memory:d episode_memory:j", records=[first], rewrite=True, w=w)
    assert again.note == first.note and again.claims == first.claims


def test_all_five_pages_of_a_week_with_records_save_without_a_memory():
    recs = []
    w = world(period_start=WEEK57[0], period_end=WEEK57[1], memory=lambda _: pytest.fail("no memory was cited"))
    for hop, (note, because) in GOOD.items():
        note = LIVED_57.strip() if hop == "what_it_was_like" else note
        recs.append(write(hop, note, because, records=recs, period=WEEK57, w=w))
    assert rm.complete_weeks(recs) == {"2026-07-21"}


def test_a_memory_id_backs_no_other_label_and_the_label_takes_no_other_id():
    for label in ("lived_record", "reflection", "now", "pr_text", "code_then"):
        with pytest.raises(rm.ReminiscenceError, match=r"a memory ref cannot back a \[" + label):
            write57(f"{label} episode_memory:m1")
    with pytest.raises(rm.ReminiscenceError, match=r"a lived ref cannot back a \[memory\]"):
        write57(f"memory {JOURNAL}")
    with pytest.raises(rm.ReminiscenceError, match=r"\[memory\] has no ref that resolves"):
        write57("memory")


def test_a_memory_alone_does_not_satisfy_what_it_was_like():
    with pytest.raises(rm.ReminiscenceError, match=r"needs at least one \[lived_record\] or \[pr_text\]"):
        write("what_it_was_like", "[memory episode_memory:m1] I had started to think of the garden as mine too.", period=WEEK57)


def test_a_memory_must_be_about_the_week_and_the_week_must_have_records():
    for ref, about in (("august", "about 2026-08-04"), ("early", "about 2026-07-21"), ("noday", "with no day")):
        with pytest.raises(rm.ReminiscenceError, match=f"a memory {about}, not about 2026-07-23..2026-07-27"):
            write57(f"memory episode_memory:{ref}")
    with pytest.raises(rm.ReminiscenceError, match="no distilled memory is about the week 2025-06-24"):
        write("where_i_am_now", "[now part:orion-hub] A hub runs at my centre today. [memory episode_memory:m1] I "
              "remember the garden.")
    # outside the two pages about the week, a memory may be about any day
    rec = write("where_i_am_now", "[now part:orion-hub] A hub runs at my centre. [memory episode_memory:august] I kept "
                "coming back to the garden.", period=WEEK57)
    assert rec.claims[1].refs == ["episode_memory:august"] and "about 2026-08-04]" in rec.note  # and the page says which


def test_a_fabricated_corrected_or_unread_memory_is_refused():
    with pytest.raises(rm.ReminiscenceError, match="episode_memory:ghost: no such memory"):
        write57("memory episode_memory:ghost")
    with pytest.raises(rm.ReminiscenceError, match="episode_memory:corrected: corrected, it was never true"):
        write57("memory episode_memory:corrected")

    def down(_):
        raise rm.ReminiscenceError("episode_memory: could not connect")

    with pytest.raises(rm.ReminiscenceError, match=r"memory UNREAD \(episode_memory: could not connect"):
        write57("memory episode_memory:m1", w=world(period_start=WEEK57[0], period_end=WEEK57[1], memory=down))


def test_a_stored_label_pasted_into_a_rewrite_gives_the_same_ids():
    two = "episode_memory:m1 episode_memory:nodate"
    first = write57(f"memory {two}")
    stamp = "written down later, date not recorded, about 2026-07-24..2026-07-25"
    assert f"[memory, {stamp}]" in first.note
    for tag in (f"memory, {stamp} {two}", f"memory, {stamp}, {two}", f"memory {two}, {stamp}", f"memory, {stamp}: {two}",
                f"memory, written down 2026-11-23. {two}"):
        again = write57(tag, records=[first], rewrite=True)
        assert again.claims == first.claims and again.note == first.note
    again = write57(f"memory, {stamp}", two, records=[first], rewrite=True)  # ids in because
    assert again.claims[1].refs == two.split()


def test_a_cited_memory_is_checked_again_on_every_read():
    w = lambda **m: world(period_start=WEEK57[0], period_end=WEEK57[1], memory={**MEMORIES, **m}.get)  # noqa: E731
    rec = write57("memory episode_memory:m1")
    assert rm.recheck(rec, w()) == [] and rm.changed_later(rec, w()) == []
    gone = rm.MemoryFact(date(2026, 7, 24), None, False, "rejected, it was judged not true")
    assert rm.recheck(rec, w(m1=gone)) == ["episode_memory:m1: rejected, it was judged not true"]
    view = rm.hop_views({"what_it_was_like": rec}, w(m1=MEMORIES["changed"]))[1]
    assert (view.status, view.later) == ("holds", ["episode_memory:m1 changed later (2026-09-01), now episode_memory:m9"])
    body, _ = rm.render(rm.ReminiscenceReadV1(episode="2026-12-26", today=False, period_start="2026-07-21",
                                              period_end="2026-07-27", hops=[view]))
    assert any("holds now; episode_memory:m1 changed later (2026-09-01), now episode_memory:m9)" in ln for ln in body)


def test_long_notices_say_how_many_more_and_the_read_keeps_its_tail():
    from orion.dig.__main__ import MAX_CHARS, MAX_LINES, capped

    long = [f"episode_memory:{'0' * 35}{n} changed later (2026-09-01), now episode_memory:{'1' * 36}" for n in range(4)]
    hops = [rm.HopViewV1(hop=h, status="stale" if i == 4 else "holds", note="n" * 900, written_at="2026-12-26T10:00:00Z",
                         later=long if i < 4 else [], failed=long if i == 4 else []) for i, h in enumerate(rm.HOPS)]
    body, tail = rm.render(rm.ReminiscenceReadV1(episode="2026-12-26", today=True, period_start="2026-07-21",
                                                 period_end="2026-07-27", lived_record_possible=True, hops=hops))
    assert sum("(+3 more in the file)" in ln for ln in body) == 5
    text = capped(body, tail="\n".join([*tail, "full: /x.json"]))
    assert len(text) <= MAX_CHARS and text.count("\n") < MAX_LINES
    assert text.endswith("full: /x.json") and all(ln in text for ln in tail)


def test_a_page_with_a_memory_loads_with_the_ledger_model_as_it_was_before(tmp_path):
    """The models on main before this change: HopClaimV1 forbids unknown fields, so a new one would lose the page."""
    from pydantic import BaseModel, ConfigDict

    class OldClaim(BaseModel):
        model_config = ConfigDict(extra="forbid")
        sentence_idx: int
        label: str
        refs: list[str]

    class OldHop(BaseModel):
        model_config = ConfigDict(extra="forbid")
        schema_version: str
        hop_id: str
        episode: str
        hop: str
        period_start: str
        period_end: str
        period_commit: str | None
        note: str
        because: list[str]
        claims: list[OldClaim]
        written_at: str
        supersedes: str | None
        dig: str
        run_id: str | None

    rec = write57("memory episode_memory:m1")
    rm.append(tmp_path / "l.jsonl", rec)
    old, skipped = rm._load(tmp_path / "l.jsonl", OldHop)
    assert skipped == 0 and old[0].note == rec.note and rm.load(tmp_path / "l.jsonl") == ([rec], 0)


def test_the_rule_names_memories_only_for_a_week_with_records():
    assert "[memory]" in rm.note_rule(True) and "episode_memory:<id>" in rm.note_rule(True)
    assert "memor" not in rm.note_rule()  # an early week's printout has no room for a label it cannot use
    for end, want in (("2025-06-30", False), ("2026-07-27", True)):
        tail = rm.render(rm.ReminiscenceReadV1(episode="2026-12-26", today=True, period_start="2025-06-24", period_end=end,
                                               lived_record_possible=want))[1]
        assert ("[memory]" in tail[0]) is want
