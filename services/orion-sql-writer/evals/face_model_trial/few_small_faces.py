"""How often is a name wrong when a visit has few or small faces? Replays the live rule (app/vision_belief.decide) on every labelled face.

    python few_small_faces.py <faces.jsonl> [--few 0] [--json out.json]

Each row of the file: crop_id, stream_id, observed_at, v (AdaFace vector), px, prob, recipe, ex ([[label, polarity, source, guess], ...]).
README, "Few and small faces", has the query. The file holds face vectors of real people: keep it on the host. This prints counts only.

A visit here is one person at one camera with no gap over 5 minutes. All pictures of that local day are left out of the album, so a
visit is never compared with itself. "Stranger": the same visit with that person hidden from the album, so any name is wrong.
"One face": each picture of a visit alone, at most 5 a visit, so that long visits do not fill the count.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

HERE = Path(__file__).resolve()
sys.path[:0] = [str(HERE.parents[2]), str(HERE.parents[4])]

from app import vision_belief as vb  # noqa: E402

TZ, GAP = ZoneInfo("America/Denver"), timedelta(minutes=5)
BANDS = ((0, 30), (30, 40), (40, 60), (60, 10_000))


def load(path: Path):
    rows = []
    with path.open() as fh:
        for line in fh:
            line = line.replace("\\\\", "\\").strip()
            if line.startswith("{"):
                rows.append(json.loads(line))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("faces", type=Path)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--few", type=int, default=vb.FEW, help="0: the rule before 2026-12-30 (face-belief-v1)")
    args = ap.parse_args()
    vb.FEW = args.few
    album_rows, truth, face = [], {}, {}
    for r in load(args.faces):
        f = vb.Face(r["crop_id"], datetime.fromisoformat(r["observed_at"]), vb.unit(np.asarray(r["v"], dtype=np.float32)),
                    float(r["px"] or 0), float(r["prob"] or 0), r["recipe"] or "")
        yes = {label.strip().casefold() for label, polarity, _, guess in r["ex"] or [] if polarity == 1 and not guess}
        no = {label.strip().casefold() for label, polarity, *_ in r["ex"] or [] if polarity == -1}
        for label, polarity, _, guess in r["ex"] or []:
            album_rows.append((label, polarity, guess, f.crop_id, f.at, r["v"], f.px, f.prob, f.recipe))
        if len(yes - no) == 1 and vb.usable(f):
            truth[f.crop_id] = next(iter(yes - no))
            face[f.crop_id] = (r["stream_id"], f)
    full = vb.build_album(album_rows, {}, frozenset())
    day = {c: f.at.astimezone(TZ).date() for c, (_, f) in face.items()}

    visits, last = [], {}
    for c, (cam, f) in sorted(face.items(), key=lambda x: x[1][1].at):
        key = (cam, truth[c], "saved" if vb.SAVED in f.recipe else "enlarged" if vb.ENLARGED in f.recipe else "live")
        if key in last and f.at - last[key][-1][1].at <= GAP and day[last[key][-1][0]] == day[c]:
            last[key].append((c, f))
        else:
            last[key] = [(c, f)]
            visits.append((key, last[key]))

    by_day: dict = {}

    def album(d, hidden=None):
        if d not in by_day:
            by_day[d] = {p: [f for f in fs if f.at.astimezone(TZ).date() != d] for p, fs in full.faces.items()}
        return vb.Album({p: fs for p, fs in by_day[d].items() if p.casefold() != hidden},
                        {p: [f for f in fs if f.at.astimezone(TZ).date() != d] for p, fs in full.refused.items()})

    count: dict = defaultdict(Counter)
    rng = np.random.default_rng(0)
    for (cam, who, recipe), pics in visits:
        fs = [f for _, f in pics]
        d = day[pics[0][0]]
        one = [[fs[i]] for i in sorted(rng.choice(len(fs), min(5, len(fs)), replace=False))]
        known = who in {p.casefold() for p, x in album(d).faces.items() if len(x) >= vb.MIN_ALBUM_FACES}
        for unit, groups in (("visit", [fs]), ("one face", one)):
            for g in groups:
                px = float(np.median([f.px for f in g]))
                band = next(f"{lo}-{hi}" if hi < 9999 else f"{lo}+" for lo, hi in BANDS if lo <= px < hi)
                n = "1" if len(g) == 1 else "2" if len(g) == 2 else "3+"
                b = vb.decide(g, album(d))
                s = vb.decide(g, album(d, hidden=who))
                k = (unit, "laptop" if cam == "carbon" else "other", recipe, n, band)
                count[k]["tried"] += 1
                if known:
                    count[k]["known"] += 1
                    count[k]["right"] += b.person is not None and b.person.casefold() == who
                count[k]["wrong"] += b.person is not None and b.person.casefold() != who
                count[k]["stranger_named"] += s.person is not None
    out = [{"unit": k[0], "camera": k[1], "recipe": k[2], "faces": k[3], "px": k[4], **{x: int(c[x]) for x in ("tried", "known", "right", "wrong", "stranger_named")}}
           for k, c in sorted(count.items())]
    print(f"{'unit':9} {'camera':7} {'recipe':9} {'faces':5} {'px':6} tried known right wrong stranger_named")
    for r in out:
        print(f"{r['unit']:9} {r['camera']:7} {r['recipe']:9} {r['faces']:5} {r['px']:6} {r['tried']:5} {r['known']:5} {r['right']:5} {r['wrong']:5} {r['stranger_named']:5}")
    if args.json:
        args.json.write_text(json.dumps({"few": args.few, "rows": out, "people_in_album": sum(len(f) >= vb.MIN_ALBUM_FACES for f in full.faces.values())}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
