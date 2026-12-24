#!/usr/bin/env python3
"""Does enlarging a small face before looking for it help? Offline, on the bundle's saved face pictures.

    python3 services/orion-sql-writer/evals/face_model_trial/small_faces.py <bundle dir> <adaface dir> [--json out.json]

Every labelled face picture is shrunk until its face is PX wide, as it would be on the walkway, and then read three
ways: as it is, enlarged 2 times and enlarged 3 times (Lanczos). Printed per size and way:

* found:    AdaFace's finder still sees a face
* right:    of ALL pictures (a face not found counts as not right), the best match in the album is the true person.
            The album is every picture of every person at its saved size, without that person's same day
* named:    right AND above a bar that lets 5% of wrong people through (bar set on that size and way)
* wrong:    a wrong person is the best match AND above that bar
* at_fixed_bar: named and wrong at ONE bar for every row, the one set at the saved size

Shrinking a sharp picture is kinder than a far-away camera: no motion blur, no video compression. Read the result as
"can enlarging help at all", never as a rate for the walkway. Prints counts, never names. Runs in the orion-vision-host
image, CPU, no network.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path[:0] = [str(HERE.parents[3] / "orion-vision-host"), str(HERE.parents[4])]

SIZES = (12, 16, 20, 28, 40)
WAYS = (1, 2, 3)
TOP = 3


def score(emb: np.ndarray, gallery: np.ndarray, who: np.ndarray, day: np.ndarray, usable: np.ndarray, fixed_bar=None) -> dict:
    """Best match per picture against everybody's other days. ``emb`` rows are NaN where no face was found."""
    people = sorted(set(who.tolist()))
    asked = found = 0
    seen = []                                            # (score of the true person, best score of a wrong one)
    for i in range(len(emb)):
        per = {}
        for p in people:
            keep = (who == p) & ~((who == who[i]) & (day == day[i])) & np.isfinite(gallery[:, 0])
            if keep.any():
                per[p] = keep
        if not usable[i] or who[i] not in per or len(per) < 2:
            continue
        asked += 1
        if not np.isfinite(emb[i, 0]):
            continue
        found += 1
        s = {p: float(np.sort(gallery[k] @ emb[i])[-TOP:].mean()) for p, k in per.items()}
        seen.append((s[who[i]], max(v for p, v in s.items() if p != who[i])))
    bar = float(np.quantile([w for _, w in seen], 0.95)) if seen else 1.0

    def at(b: float) -> dict:
        return {"named": sum(t > w and t > b for t, w in seen), "wrong": sum(w >= t and w > b for t, w in seen)}

    return {"asked": asked, "found": found, "right": sum(t > w for t, w in seen), **at(bar), "bar": round(bar, 3),
            **({"at_fixed_bar": at(fixed_bar)} if fixed_bar is not None else {})}


def main() -> int:
    args = [a for a in sys.argv[1:] if a != "--json"]
    if len(args) not in (2, 3):
        print(__doc__)
        return 2
    from PIL import Image

    from app.adaface_shadow import FEATURE_DIM, load_adaface

    meta = [m for m in json.loads((Path(args[0]) / "meta.json").read_text())["meta"] if m["fthumb"] and m["p"] >= 0]
    model = load_adaface(Path(args[1]), "cpu")
    pictures = [Image.open(m["fthumb"]).convert("RGB") for m in meta]
    who, day = np.array([m["p"] for m in meta]), np.array([m["day"] for m in meta])
    hits = [model.embed_faces([im])[0] for im in pictures]
    gallery = np.array([h.vector if h else [np.nan] * FEATURE_DIM for h in hits], np.float32)
    out = {"pictures": len(meta), "people": len(set(who.tolist())), "full_size": score(gallery, gallery, who, day, np.isfinite(gallery[:, 0]))}
    print("pictures", out["pictures"], "people", out["people"], "at saved size", out["full_size"], flush=True)
    out["small"] = []
    for px in SIZES:
        small = []
        for im, h in zip(pictures, hits):
            f = px / h.face_px if h else None
            small.append(im.resize((max(1, round(im.width * f)), max(1, round(im.height * f))), Image.BILINEAR)
                         if f and f <= 1 else None)
        usable = np.array([s is not None for s in small])
        for way in WAYS:
            emb = np.full((len(meta), FEATURE_DIM), np.nan, np.float32)
            for i, s in enumerate(small):
                if s is None:
                    continue
                hit = model.embed_faces([s if way == 1 else s.resize((s.width * way, s.height * way), Image.LANCZOS)])[0]
                if hit is not None:
                    emb[i] = hit.vector
            row = {"face_px": px, "enlarged": way, **score(emb, gallery, who, day, usable, out["full_size"]["bar"])}
            out["small"].append(row)
            print(row, flush=True)
    if len(args) == 3:
        Path(args[2]).write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
