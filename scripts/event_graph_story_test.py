#!/usr/bin/env python3
"""The event graph's story test, one entry point (spec 2026-12-22-event-graph-memory-design.md, "The test").

    candidates   fetch chats to choose from. No model. Prints ids, dates and counts.
    correct      open the page where Juniper chooses, corrects, locks and judges the stories.
    draft        a second local model drafts each chosen story (Ternary Bonsai on gpu2).
    run          the builder under test, on --part tuning or --part held-out. Prints totals.
    report       the newest held-out result (or --part tuning) as a file for the repo, where Orion can read it. Counts, shares and hashes only.

Real stories stay in ~/.orion/event-graph-gold, readable by the owner only. Nothing here prints story text.
``draft`` and ``run`` need ORION_BUS_URL (the GPU pool). When Orion needs the seat back they stop with exit
code 3, and the same command carries on from there.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "orion" / "memory" / "events" / "results"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from orion.evals.leased_llm import (  # noqa: E402
    EXIT_RECALLED,
    EXIT_UNAVAILABLE,
    LaneCallError,
    LaneRecalled,
    LaneUnavailable,
    operator_lane_sync,
)
from orion.memory.events import runner  # noqa: E402
from orion.memory.events.build import MAX_TOKENS, builder_sha  # noqa: E402
from orion.memory.events.prompt import BuildInput, render_prompt  # noqa: E402
from orion.memory.events.store import DEFAULT_ROOT, GoldStore, InputStore, Refused, permission, private_root  # noqa: E402


def cmd_candidates(args: argparse.Namespace, inputs: InputStore, gold: GoldStore) -> int:
    from orion.memory.events.source import host_fetch, load_pool

    pool = load_pool(host_fetch(), days=args.days, min_details=args.min_details)
    gold.save_pool(pool)
    for c in pool.conversations:
        print(f"{c.conversation_id}  {c.started_at:%Y-%m-%d %H:%M}Z  {len(c.turns)} messages  {len(c.details)} details  "
              f"about {len(render_prompt(BuildInput(c, tuple(pool.things[c.conversation_id])))) // 4} tokens to read")
    someone = {t.ref: t.pronouns for things in pool.things.values() for t in things if t.kind in ("person", "animal")}
    if missing := sum(p is None for p in someone.values()):
        print(f"{missing} of the {len(someone)} people and animals in these chats have no pronouns on the People page. A story keeps "
              "what the page said when it was fetched, so fill those in first, then run this again.")
    print(f"An answer may be {MAX_TOKENS} tokens long, and it grows with every detail and with every chat of a story. The draft step is the "
          "first to measure one, before the stories are locked.")
    print(f"{len(pool.conversations)} chats to choose from, saved privately in {gold.root / 'pool.json'}. Next: the correct command.")
    return 0


def tailnet_address() -> str:
    found = subprocess.run(["tailscale", "ip", "-4"], capture_output=True, text=True, timeout=10) if shutil.which("tailscale") else None
    if found is None or found.returncode != 0 or not found.stdout.split():
        raise Refused("This machine has no Tailscale address right now.")
    return found.stdout.split()[0]


def cmd_correct(args: argparse.Namespace, inputs: InputStore, gold: GoldStore) -> int:
    from orion.memory.events.page import Page, make_server, new_token

    page = Page(inputs, gold, new_token())
    host = tailnet_address() if args.host == "tailnet" else args.host
    server = make_server(page, host, args.port)
    print(f"Open this address: http://{host}:{server.server_address[1]}/{page.token}/", flush=True)
    print("The address is a key: whoever has all of it can read and change the stories. Stop the page when you are done.", flush=True)
    print("Everything is saved as you press Save. Ctrl+C stops the page.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    say_unreported(gold)
    return 0


def say_unreported(gold: GoldStore) -> None:
    root = "" if gold.root == DEFAULT_ROOT else f"--root {gold.root} "
    for part, run_id in runner.unreported(gold, RESULTS):
        print(f"The verdict of {run_id} is not in the repo yet. Next: python scripts/event_graph_story_test.py {root}report --part {part.replace('_', '-')}", file=sys.stderr)


def cmd_draft(args: argparse.Namespace, inputs: InputStore, gold: GoldStore) -> int:
    ready, waiting = runner.draft_waiting(gold)
    for story_id in waiting:
        print(f"{story_id}: waits for Juniper to group it on the page first")
    if not ready:
        print("nothing to draft")
        return 0
    failed = 0
    with operator_lane_sync(runner.DRAFT_LANE, holder=runner.HOLDER) as lane:
        for story_id in ready:
            outcome = runner.draft_story(inputs, gold, story_id, runner.leased_ask(lane))
            failed += outcome != "built"
            if outcome == "built":
                draft = gold.draft(story_id)
                cut = f". {draft.answers_cut_off} earlier tries were cut at the limit, so this story may be too long for the builder" if draft.answers_cut_off else ""
                print(f"{story_id}: draft made. Longest answer: {draft.longest_answer or 'an unknown number of'} of {MAX_TOKENS} tokens{cut}", flush=True)
            elif outcome == "cut":
                print(f"{story_id}: no usable draft, because an answer was cut at {MAX_TOKENS} tokens. The builder has the same limit, so choose a shorter story", flush=True)
            else:
                print(f"{story_id}: no usable draft. Juniper can put it together by hand", flush=True)
    return 1 if failed else 0


def cmd_run(args: argparse.Namespace, inputs: InputStore, gold: GoldStore) -> int:
    part = args.part.replace("-", "_")
    permission(inputs, gold, part, builder_sha())   # before waiting for a GPU seat
    runner.seat_config_sha(), runner.tree_rev()     # and so is a settings file that cannot be read
    with operator_lane_sync(runner.BUILDER_LANE, holder=runner.HOLDER) as lane:
        result = runner.run(inputs, gold, part, runner.leased_ask(lane), seat=runner.seat_of(lane), say=lambda s: print(s, file=sys.stderr, flush=True))
    print(json.dumps(result, indent=1))
    if result["verdict"] == "NEEDS_JUDGEMENT":
        print("Next: the correct command. Juniper has questions to answer on the page.", file=sys.stderr)
    say_unreported(gold)
    return 0


def cmd_report(args: argparse.Namespace, inputs: InputStore, gold: GoldStore) -> int:
    report = runner.public_report(gold, args.part.replace("-", "_"))
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{report['run_id']}.json"
    path.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(f"{args.part}, {report['verdict']}: written to {path}. Commit it with the pull request that uses the result.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="the private folder (default: %(default)s)")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("candidates")
    p.add_argument("--days", type=int, default=90)
    p.add_argument("--min-details", type=int, default=5)
    p.set_defaults(run=cmd_candidates)
    p = sub.add_parser("correct")
    p.add_argument("--host", default="127.0.0.1", help="use tailnet to open it from another of your machines, over Tailscale")
    p.add_argument("--port", type=int, default=8899)
    p.set_defaults(run=cmd_correct)
    sub.add_parser("draft").set_defaults(run=cmd_draft)
    p = sub.add_parser("run")
    p.add_argument("--part", required=True, choices=("tuning", "held-out"))
    p.set_defaults(run=cmd_run)
    p = sub.add_parser("report")
    p.add_argument("--part", default="held-out", choices=("tuning", "held-out"))
    p.add_argument("--out", type=Path, default=RESULTS, help="the folder for the file (default: %(default)s)")
    p.set_defaults(run=cmd_report)
    args = parser.parse_args(argv)
    try:
        root = private_root(args.root)
        return args.run(args, InputStore(root), GoldStore(root))
    except (Refused, runner.WrongModel) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 1
    except LaneRecalled:
        print("STOPPED: Orion needed the GPU seat. What was done is saved. Run the same command again to carry on.", file=sys.stderr)
        return EXIT_RECALLED
    except LaneUnavailable as exc:
        print(f"NO SEAT: {exc}", file=sys.stderr)
        return EXIT_UNAVAILABLE
    except LaneCallError as exc:
        print(f"MODEL CALL FAILED: {exc}. What was done is saved. Run the same command again to carry on.", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 -- a traceback can quote a story, so only where it broke is printed
        at = traceback.extract_tb(exc.__traceback__)[-1]
        print(f"BROKE: {type(exc).__name__} at {at.filename}:{at.lineno}. The message is left out because it can quote a story.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
