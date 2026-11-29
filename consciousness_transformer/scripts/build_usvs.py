"""Build and publish USVS v2 — the NSM-free Universal Semantic Vector Space.

Produces the versioned artifact directory (`data/usvs/`) and the human-browsable
sense->coordinate dictionary (`data/usvs/dictionary.jsonl.gz`).

Usage:
    python scripts/build_usvs.py [--max-senses N] [--out data/usvs]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from nsm_ct.ground.usvs import build_usvs, export_dictionary, load_usvs, save_usvs  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-senses", type=int, default=None)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "data" / "usvs"))
    ap.add_argument("--min-anc-df", type=int, default=8)
    ap.add_argument("--dedup-r", type=float, default=0.94)
    ap.add_argument("--min-prop-df", type=int, default=5)
    ap.add_argument("--no-dictionary", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    u = build_usvs(
        max_senses=args.max_senses,
        min_anc_df=args.min_anc_df,
        dedup_r=args.dedup_r,
        min_prop_df=args.min_prop_df,
        log=lambda m: print(f"[{time.time() - t0:6.1f}s] {m}", flush=True),
    )
    out = save_usvs(u, args.out)
    print(f"[{time.time() - t0:6.1f}s] saved -> {out}  version={u.version}  fingerprint={u.fingerprint}")
    for k, v in u.meta["counts"].items():
        print(f"  {k}: {v}")

    t1 = time.time()
    u2 = load_usvs(out, extended=False)
    assert u2.fingerprint == u.fingerprint
    print(f"load-back ok in {time.time() - t1:.2f}s")

    if not args.no_dictionary:
        n = export_dictionary(u, Path(args.out) / "dictionary.jsonl.gz")
        print(f"[{time.time() - t0:6.1f}s] dictionary.jsonl.gz: {n} senses")

    for a, b in (("dog", "puppy"), ("dog", "justice"), ("hot", "cold"), ("happy", "unhappy"), ("happy", "sad")):
        print(f"  sim({a},{b}) = {u.similarity(a, b):+.3f}")
    print(f"  antonyms(hot) = {u.antonyms_of('hot')[:6]}")
    print(f"  genus(dog) = {u.genus_of('dog')}")
    print(f"  senses(bank) = {u.senses_of('bank')[:4]}")


if __name__ == "__main__":
    main()
