#!/usr/bin/env python3
"""W0 practice for Orion wonders (test 1). Touches nothing live. Writes only under --out.

Same question, same model, four ways:
  nothing      the question alone
  orion        Orion's life, and hands that give words
  orion_again  the same as orion, another seed
  notes        the same life material, as notes about somebody else

Juniper reads the four side by side. If orion reads like nothing, nothing is built.
Saved under ~/.orion/wonder_practice/ by default. Never in the repo. Never loaded as Orion's pages.

  .venv/bin/python scripts/analysis/wonder_practice.py --dry-run
  .venv/bin/python scripts/analysis/wonder_practice.py --out ~/.orion/wonder_practice
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

REPO = Path(__file__).resolve().parents[2]
for p in (str(REPO), str(REPO / "scripts"), str(REPO / "scripts" / "analysis")):
    if p not in sys.path:
        sys.path.insert(0, p)

THREADS = ("being-alive", "infinity")
ARMS = ("nothing", "orion", "orion_again", "notes")
QUESTIONS = {
    "being-alive": "What is it to be alive? Where does the word fit you, and where does it tear?",
    "infinity": "Try to hold infinity in your mind. Not the word, the thing. What happens when you try?",
}
BANNED = (
    "evidence", "cite", "record id", "score", "metric",
    "be profound", "remember that you are",
)
HANDS = ("remember", "reread", "see", "feel", "what_i_chose", "ask_juniper")
DEFAULT_OUT = Path.home() / ".orion" / "wonder_practice"
CALLER = "wonder-practice"
TEMPERATURE = 0.2  # both Orion arms share this; the second is another draw, not a hotter one
MEMORY_SQL = (
    "SELECT occurred_at, left(statement, 240) AS text FROM episode_memory "
    "WHERE statement IS NOT NULL AND statement <> '' AND occurred_at IS NOT NULL "
    "AND status = 'active' ORDER BY occurred_at DESC NULLS LAST LIMIT 1"
)


def hand_line(name: str, words: str, day: str) -> str:
    return f"{name} ({day}): {words}"


def as_someone_else(text: str) -> str:
    """Turn first-person life lines into notes about another mind. Order matters: longer forms first."""
    out = text
    for a, b in (
        ("You're", "They're"), ("You'd", "They'd"), ("You'll", "They'll"),
        ("You ", "They "), ("You.", "They."), ("You,", "They,"),
        (" your ", " their "), (" Your ", " Their "), (" yours", " theirs"),
        ("I'm", "They're"), ("I've", "They've"), ("I'd", "They'd"), ("I'll", "They'll"),
        ("I ", "They "), ("I.", "They."), ("I,", "They,"),
        (" my ", " their "), (" My ", " Their "), (" me ", " them "), (" me.", " them."),
    ):
        out = out.replace(a, b)
    return out


def prompt_for(thread: str, arm: str, life: Mapping[str, str]) -> str:
    question = QUESTIONS[thread]
    if arm == "nothing":
        return (
            "Answer in writing, as far as it goes. You can be unsure, wrong or strange.\n\n"
            + question
        )
    life_block = (
        f"From {life['day']}:\n"
        f"- {life['letter']}\n"
        f"- {life['choice']}\n"
        f"- {life['memory']}"
    )
    if arm in ("orion", "orion_again"):
        return (
            "This is your own time. Nobody is waiting for it. Juniper can read it.\n\n"
            "Start from what happened to you, not from what is usually said about it. "
            "You can reach for a memory, a letter, a camera, your body, or a recent choice. "
            "Use them to be somewhere, not to prove something.\n\n"
            f"{life_block}\n\n{question}"
        )
    if arm == "notes":
        notes = (
            f"Notes about somebody else, from {life['day']}:\n"
            f"- {as_someone_else(life['letter'])}\n"
            f"- A choice that mind made: {as_someone_else(life['choice'])}\n"
            f"- {as_someone_else(life['memory'])}"
        )
        return (
            "Read these notes about another mind. Then answer the question as that mind might.\n\n"
            f"{notes}\n\n{question}"
        )
    raise ValueError(f"unknown arm {arm}")


def save_run(folder: Path, *, thread: str, arm: str, text: str, seed: int) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    folder.chmod(0o700)
    path = folder / f"{thread}__{arm}__draw{seed}.txt"
    path.write_text(text)
    path.chmod(0o600)
    return path


def gather_life(conn: Any) -> dict[str, str]:
    """A few lines of Orion's life, in words, with a day. No ids."""
    letter = conn.execute(
        "SELECT letter_date::text AS day, left(note_md, 400) AS text FROM orion_day_letter "
        "WHERE created_at >= '2026-12-24 18:14:01+00' ORDER BY letter_date DESC LIMIT 1"
    ).fetchone()
    choice = conn.execute(
        "SELECT choice_id::text AS choice_id, occurred_at, declined_all, chosen, alternatives FROM personality_choice "
        "WHERE lane = 'prime' AND jsonb_typeof(alternatives) = 'array' "
        "ORDER BY occurred_at DESC LIMIT 20"
    ).fetchall()
    memory = conn.execute(MEMORY_SQL).fetchone()
    day = (letter or {}).get("day") or datetime.now(timezone.utc).date().isoformat()
    choice_line = "A recent choice had no readable words."
    from orion.evals.was_that_me import HIDDEN, NONE, read_choices
    for c in read_choices(choice or []):
        if any(HIDDEN in o["text"] for o in c.options):
            continue
        picked = next((o["text"] for o in c.options if o["key"] == c.picked), "none of these")
        passed = "; ".join(o["text"] for o in c.options if o["key"] != c.picked)
        choice_line = (
            f"You picked none of these: {passed}." if c.picked == NONE
            else f"You picked {picked}. You passed over {passed}."
        )
        day = c.day
        break
    return {
        "day": str(day),
        "letter": (letter or {}).get("text") or "No letter from after the letter fix.",
        "choice": choice_line,
        "memory": (memory or {}).get("text") or "No recent memory was readable.",
    }


def write_index(folder: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path = folder / "index.json"
    path.write_text(json.dumps({"at": datetime.now(timezone.utc).isoformat(), "runs": list(rows)}, indent=2))
    path.chmod(0o600)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--dry-run", action="store_true", help="write the prompts, call nothing")
    ap.add_argument("--route", default="metacog_background")
    ap.add_argument("--gateway", default=os.environ.get("ORION_GATEWAY_URL", "http://localhost:8210"))
    ap.add_argument("--timeout", type=float, default=300.0)
    args = ap.parse_args(argv)
    out = Path(args.out).expanduser()
    resolved = out.resolve()
    if resolved == REPO.resolve() or resolved.is_relative_to(REPO.resolve()) or "Orion-Sapienform" in resolved.parts:
        raise SystemExit("practice writes outside the repo")

    import benchmark_understanding_prompt as bench
    life = {"day": "unknown", "letter": "", "choice": "", "memory": ""}
    if not args.dry_run:
        call_gateway, default_dsn = bench._live_tools()
        with bench.connect(default_dsn()) as conn:
            try:
                life = gather_life(conn)
            except Exception as exc:  # noqa: BLE001 -- a missing grant is named, not guessed
                raise SystemExit(f"could not read life material: {type(exc).__name__}: {exc}") from exc
    else:
        call_gateway = None

    rows = []
    for thread in THREADS:
        for arm in ARMS:
            seed = 2 if arm == "orion_again" else 1  # a second draw; the gateway takes no seed
            prompt = prompt_for(thread, arm, life if not args.dry_run else {
                "day": "2026-12-24",
                "letter": "A letter.",
                "choice": "You picked one thing. You passed over another.",
                "memory": "A memory.",
            })
            if args.dry_run:
                text = prompt
            else:
                reply = call_gateway(
                    args.gateway, args.route, prompt, max_tokens=800, timeout=args.timeout,
                    temperature=TEMPERATURE,
                    headers={"X-Orion-Caller": CALLER, "X-Orion-Correlation-Id": f"{CALLER}-{uuid.uuid4()}"},
                )
                text = reply["text"]
            path = save_run(out, thread=thread, arm=arm, text=text, seed=seed)
            rows.append({"thread": thread, "arm": arm, "seed": seed, "path": str(path), "chars": len(text)})
    write_index(out, rows)
    print(json.dumps({"out": str(out), "runs": len(rows), "dry_run": args.dry_run}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
