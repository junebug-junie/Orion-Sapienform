#!/usr/bin/env python3
"""Offline trial: does Memorilla find "this reminds me of..." messages better than Orion's present search?

Design: docs/superpowers/specs/2026-12-25-memorilla-hunch-trial-design.md. Run sheet, with every command:
docs/runbooks/memorilla-hunch-trial.md. Prints counts, ids and scores only, never message text.

    estimate      memory and disk, worked out from the configs (no torch)
    power         how large a gain the invented days can see, by simulation
    dry-run       the whole path on a CPU with tiny random models (needs the clone; proves code, not quality)
    build         write the invented days
    export-real   athena: read Juniper's old messages into private files outside the repo
    rewrites      athena: recall's own query rewrites, through a leased seat
    port-check    hecate: does our float16 port behave like the published model?
    run           hecate: all arms over one set of messages
    judge         athena: a local model judges real proposals, blind; also checks itself on invented pairs
    verdict       apply the win rule
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from orion.memory.hunch import days, fit, judge, score, search  # noqa: E402

HOME = Path("~/.orion/hunch-trial").expanduser()
HOLDER = "operator:memorilla-hunch-trial"
JUDGE_LANE = "agent"
REWRITE_LANE = "fast"


def say(message: Any) -> None:
    print(message if isinstance(message, str) else json.dumps(message, indent=1), flush=True)


def save(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")


def load_json(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def files(home: Path, part: str) -> dict[str, Path]:
    return {name: home / f"{part}-{name}.jsonl" for name in ("docs", "probes", "rewrites", "ranks", "labels")}


def scored_invented(home: Path) -> dict[str, Any] | None:
    f = files(home, "invented")
    if not f["ranks"].exists():
        return None
    gold = {p["id"]: p["gold"] for p in days.read_jsonl(f["probes"])}
    rows = [r for r in days.read_jsonl(f["ranks"]) if gold[r["probe"]]]
    scores = {arm: [score.hit(r["arms"][arm], gold[r["probe"]]) for r in rows] for arm in rows[0]["arms"]}
    return score.compare(scores, [r["cluster"] for r in rows], "invented")


def scored_real(home: Path) -> dict[str, Any] | None:
    f = files(home, "real")
    if not (f["ranks"].exists() and f["labels"].exists()):
        return None
    ranks = days.read_jsonl(f["ranks"])
    labels = {(x["probe"], x["doc"]): x["yes"] for x in days.read_jsonl(f["labels"])}
    scores, kept = judge.judged_scores(ranks, labels)
    if not kept:
        return None
    return {**score.compare(scores, kept, "real"), "dropped": len(ranks) - len(kept),
            "unjudged": sum(pair not in labels for pair in judge.pooled_pairs(ranks))}


def rewrites_complete(home: Path, part: str) -> bool:
    f = files(home, part)
    if not (f["probes"].exists() and f["rewrites"].exists()):
        return False
    return {p["id"] for p in days.read_jsonl(f["probes"])} <= {r["probe"] for r in days.read_jsonl(f["rewrites"])}


def full_verdict(home: Path) -> dict[str, Any]:
    port, accuracy = load_json(home / "port-check.json"), load_json(home / "judge-check.json")
    invented, real = scored_invented(home), scored_real(home)
    parts = ["invented"] + (["real"] if real else [])
    return {**score.verdict(invented, real, port_ok=port and port["ok"],
                            rewrites_complete=all(rewrites_complete(home, p) for p in parts),
                            judge_accuracy=accuracy and accuracy["balanced_accuracy"]),
            "invented": invented, "real": real}


def need_real_allowed(home: Path) -> None:
    """Real chats are read only after a pass on the invented days."""
    got = score.verdict(scored_invented(home), None, port_ok=(load_json(home / "port-check.json") or {}).get("ok"),
                        rewrites_complete=rewrites_complete(home, "invented"), judge_accuracy=None)
    if got["verdict"] != "RUN_REAL":
        raise SystemExit(f"refused: real chats wait for a pass on the invented days ({got['verdict']}: {got['why']})")


def cmd_estimate(args: argparse.Namespace) -> int:
    say(fit.estimate())
    return 0


def cmd_power(args: argparse.Namespace) -> int:
    say({f"true gain of {g:.0%}": score.power(g) for g in (0.0, 0.10, 0.15, 0.20)})
    return 0


def cmd_build(args: argparse.Namespace) -> int:
    docs, probes = days.build_invented()
    f = files(args.home, "invented")
    days.write_private(f["docs"], docs)
    days.write_private(f["probes"], probes)
    say({"docs": len(docs), "probes": len(probes)})
    return 0


def cmd_export_real(args: argparse.Namespace) -> int:
    need_real_allowed(args.home)
    from scripts.orion_sql_read import argv, check

    got = subprocess.run(argv(check(days.real_sql())), capture_output=True, text=True, timeout=120, check=False)
    if got.returncode != 0:
        raise SystemExit(f"database read failed with exit {got.returncode}")   # never echo output: it is chat
    docs, probes = days.real_from_rows([json.loads(line) for line in got.stdout.split("\n") if line.strip()])
    f = files(args.home, "real")
    days.write_private(f["docs"], docs)
    days.write_private(f["probes"], probes)
    say({"docs": len(docs), "probes": len(probes), "days": len({p["cluster"] for p in probes})})
    return 0


def ask(lane: Any, body: dict[str, Any]) -> dict[str, Any]:
    """One model call. A failure is reported by its status only: a server may repeat the request, which is chat."""
    from orion.evals.leased_llm import LaneCallError

    try:
        return lane.chat(body)
    except LaneCallError as exc:
        status = exc.status
    raise SystemExit(f"a model call failed (HTTP status {status}); finished work is saved, run the step again")


def cmd_rewrites(args: argparse.Namespace) -> int:
    search.load_recall()
    import orion_recall_app.lived_rewrite as rw

    from orion.evals.leased_llm import operator_lane_sync

    f = files(args.home, args.part)
    done = days.read_jsonl(f["rewrites"]) if f["rewrites"].exists() else []
    have = {r["probe"] for r in done}
    todo = [p for p in days.read_jsonl(f["probes"]) if p["id"] not in have]
    if todo:
        with operator_lane_sync(REWRITE_LANE, holder=HOLDER) as lane:
            try:
                for p in todo:
                    if p.get("long"):           # live recall does not rewrite a very long message
                        done.append({"probe": p["id"], "queries": []})
                        continue
                    prompt = rw.build_prompt(p["text"], [rw.ContextTurn(**t) for t in p["context"]])
                    reply = ask(lane, {"messages": [{"role": "user", "content": prompt}], "temperature": 0.0,
                                       "max_tokens": rw.MAX_TOKENS,
                                       "chat_template_kwargs": {"enable_thinking": False}})
                    text = reply["choices"][0]["message"]["content"]
                    if not str(text or "").strip():
                        raise SystemExit("the rewrite model gave an empty reply; stopping, so it is not read as NONE")
                    done.append({"probe": p["id"], "queries": search.recall_queries(p["text"], str(text))})
            finally:
                days.write_private(f["rewrites"], done)
    say({"rewritten": len(done), "with_queries": sum(bool(r["queries"]) for r in done)})
    return 0


def real_loaders(args: argparse.Namespace, up: Any) -> Any:
    import torch

    from orion.memory.hunch import port
    from orion.memory.hunch.models import Embedder, Reranker
    from orion.memory.hunch.run import Loaders

    m, dev = args.models, args.device
    return Loaders(qwen=lambda: Embedder.load(str(m / "Qwen3-Embedding-4B"), "last", dev, torch.float16),
                   bge=lambda: Embedder.load(str(m / "bge-large-en-v1.5"), "mean", dev, torch.float32),
                   rerank=lambda: Reranker.load(str(m / "bge-reranker-v2-m3"), dev, torch.float32),
                   memory=lambda: port.load_memory(up, m / "Memorilla-Qwen3-8B" / "pv4", dev),
                   decoder=lambda: port.Decoder.load(up, str(m / "Qwen3-8B"), dev))


def peak_gib() -> float | None:
    import torch

    return round(torch.cuda.max_memory_allocated() / fit.GIB, 1) if torch.cuda.is_available() else None


def cmd_port_check(args: argparse.Namespace) -> int:
    import torch

    from orion.memory.hunch import port, port_check
    from orion.memory.hunch.run import _free

    up = port.load_upstream(args.memorilla)
    load = real_loaders(args, up)
    memory = load.memory()
    rows, questions, docs = port_check.read_pv4(args.models / "Memorilla-Data")
    report = port_check.check(
        rows, questions, docs, load_qwen=load.qwen, load_decoder=load.decoder, free=_free,
        look=lambda d, q: port.look(memory, torch.from_numpy(d), torch.from_numpy(q)),
        system=up.benchmarks.PERSONA_PROMPT)
    save(args.home / "port-check.json", {**report, "peak_gib": peak_gib()})
    say({**report, "peak_gib": peak_gib()})
    return 0 if report["ok"] else 1


def cmd_run(args: argparse.Namespace) -> int:
    from orion.memory.hunch import port
    from orion.memory.hunch.run import run_arms

    if args.part == "real":
        need_real_allowed(args.home)
    if not rewrites_complete(args.home, args.part):
        raise SystemExit("refused: run `rewrites` first, or present recall would be tested without its own first step")
    f = files(args.home, args.part)
    rewrites = {r["probe"]: r["queries"] for r in days.read_jsonl(f["rewrites"])}
    up = port.load_upstream(args.memorilla)
    rows = run_arms(days.read_jsonl(f["docs"]), days.read_jsonl(f["probes"]), rewrites, real_loaders(args, up), say)
    days.write_private(f["ranks"], rows)
    say({"probes": len(rows), "peak_gib": peak_gib()})
    return 0


def cmd_judge(args: argparse.Namespace) -> int:
    from orion.evals.leased_llm import operator_lane_sync

    known, real = files(args.home, "invented"), files(args.home, "real")
    idocs, iprobes = days.read_jsonl(known["docs"]), days.read_jsonl(known["probes"])
    pairs = judge.known_pairs(iprobes, days.read_jsonl(known["ranks"]))
    with operator_lane_sync(JUDGE_LANE, holder=HOLDER) as lane:
        text = {x["id"]: x["text"] for x in idocs + iprobes}
        said = [judge.parse(ask(lane, judge.body(text[p], text[d]))) for p, d, _ in pairs]
        report = {**judge.accuracy([t for *_, t in pairs], said), "pairs": len(pairs), "no_answer": sum(s is None for s in said)}
        save(args.home / "judge-check.json", report)
        say(report)
        if report["balanced_accuracy"] < score.MIN_JUDGE_ACCURACY:
            say("the judge is not good enough on known answers: real proposals were not judged")
            return 1
        text = {x["id"]: x["text"] for x in days.read_jsonl(real["docs"]) + days.read_jsonl(real["probes"])}
        labels = days.read_jsonl(real["labels"]) if real["labels"].exists() else []
        have = {(x["probe"], x["doc"]) for x in labels if x["yes"] is not None}
        labels = [x for x in labels if x["yes"] is not None]
        try:
            for p, d in judge.pooled_pairs(days.read_jsonl(real["ranks"])):
                if (p, d) not in have:
                    labels.append({"probe": p, "doc": d, "yes": judge.parse(ask(lane, judge.body(text[p], text[d])))})
        finally:
            days.write_private(real["labels"], labels)
    say({"judged": len(labels), "yes": sum(x["yes"] is True for x in labels),
         "no_answer": sum(x["yes"] is None for x in labels)})
    return 0


def cmd_verdict(args: argparse.Namespace) -> int:
    report = full_verdict(args.home)
    save(args.home / "verdict.json", report)
    say(report)
    return 0


def cmd_dry_run(args: argparse.Namespace) -> int:
    from orion.memory.hunch import port, tiny
    from orion.memory.hunch.run import run_arms

    up = port.load_upstream(args.memorilla)
    docs, probes = days.build_invented()
    probes = probes[: args.probes]
    rows = run_arms(docs, probes, {p["id"]: [] for p in probes}, tiny.loaders(up, [d["text"] for d in docs]), say)
    arms = sorted(rows[0]["arms"])
    say({"dry_run": "code path only, random weights: scores mean nothing", "probes": len(rows), "docs": len(docs),
         "arms": arms, "empty_proposals": {a: sum(not r["arms"][a] for r in rows) for a in arms}})
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--home", type=Path, default=HOME, help="private folder, outside the repo")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("estimate", cmd_estimate), ("power", cmd_power), ("build", cmd_build), ("export-real", cmd_export_real),
                     ("judge", cmd_judge), ("verdict", cmd_verdict)):
        sub.add_parser(name).set_defaults(fn=fn)
    p = sub.add_parser("rewrites")
    p.add_argument("--part", choices=("invented", "real"), required=True)
    p.set_defaults(fn=cmd_rewrites)
    for name, fn in (("dry-run", cmd_dry_run), ("port-check", cmd_port_check), ("run", cmd_run)):
        p = sub.add_parser(name)
        p.add_argument("--memorilla", type=Path, required=True, help="clone of snap-stanford/memorilla")
        if name == "dry-run":
            p.add_argument("--probes", type=int, default=12)
        else:
            p.add_argument("--models", type=Path, required=True)
            p.add_argument("--device", default="cuda:0")
        if name == "run":
            p.add_argument("--part", choices=("invented", "real"), required=True)
        p.set_defaults(fn=fn)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
