#!/usr/bin/env python3
"""After a closing sitting, count how many trace rows still hold a planted or real word. Prints counts only."""
from __future__ import annotations

import argparse
import json
import sys


def count_hits(haystacks: list[str], needles: list[str]) -> int:
    hits = 0
    for h in haystacks:
        for n in needles:
            if n and n in (h or ""):
                hits += 1
                break
    return hits


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--needles-file", required=True, help="private file of words; never printed")
    ap.add_argument("--haystack-file", required=True)
    args = ap.parse_args(argv)
    needles = [ln.strip() for ln in open(args.needles_file) if ln.strip()]
    hay = open(args.haystack_file).read().splitlines()
    print(json.dumps({"rows": len(hay), "rows_with_a_word": count_hits(hay, needles)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
