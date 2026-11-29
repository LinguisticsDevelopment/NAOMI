"""Benchmark trained Mind (Memory + MindLoopNet + NaomiDecoder) on FairytaleQA valid/test.

Usage:
  python scripts/eval_naomi_mind.py --split test --with-decoder
"""
from __future__ import annotations

import argparse
import json
import pickle
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from naomi.decoder import DEFAULT_ORDERER_CKPT, NaomiDecoder  # noqa: E402
from naomi.mind import DEFAULT_MIND_CKPT, Mind, _subtree_tokens_in_order  # noqa: E402
from naomi.reader import Reader, normalize  # noqa: E402
from naomi.types import Tree  # noqa: E402
from nsm_ct.corpus_text import iter_sentences  # noqa: E402

DATA_DIR = ROOT / "data" / "fairytaleqa_full"
TREE_CACHE_PKL = ROOT / "runs" / "naomi_mind" / "fairytaleqa_trees.pkl"


def _lcs_len(a: Sequence[str], b: Sequence[str]) -> int:
    if not a or not b:
        return 0
    dp = [0] * (len(b) + 1)
    for x in a:
        prev = 0
        for j, y in enumerate(b):
            cur = dp[j + 1]
            dp[j + 1] = prev + 1 if x == y else max(dp[j], dp[j + 1])
            prev = cur
    return dp[-1]


def rouge_l_and_f1(pred: str, gold: str) -> Tuple[float, float]:
    ptoks = [t for t in normalize(pred).split() if t]
    gtoks = [t for t in normalize(gold).split() if t]
    if not ptoks or not gtoks:
        return 0.0, 0.0
    lcs = _lcs_len(ptoks, gtoks)
    r_rl = lcs / len(gtoks)
    p_rl = lcs / len(ptoks)
    rl = (2 * p_rl * r_rl / (p_rl + r_rl)) if (p_rl + r_rl) > 0 else 0.0

    g_cnt: Dict[str, int] = {}
    for t in gtoks:
        g_cnt[t] = g_cnt.get(t, 0) + 1
    common = 0
    for t in ptoks:
        if g_cnt.get(t, 0) > 0:
            common += 1
            g_cnt[t] -= 1
    p_f1 = common / len(ptoks)
    r_f1 = common / len(gtoks)
    f1 = (2 * p_f1 * r_f1 / (p_f1 + r_f1)) if (p_f1 + r_f1) > 0 else 0.0
    return rl, f1


class CachedReader(Reader):
    """Fast Reader backed by ``fairytaleqa_trees.pkl`` with live fallback on cache miss."""

    def __init__(self, tree_cache: Dict[str, Optional[Tree]], **kwargs):
        super().__init__(**kwargs)
        self._pkl_cache = tree_cache

    def read(self, sentence: str, sentence_index=None):
        if sentence in self._pkl_cache:
            from naomi.types import ReadResult, SOURCE_ENCODER, SOURCE_NONE
            t = self._pkl_cache[sentence]
            return ReadResult(sentence=sentence, tree=t, source=SOURCE_ENCODER if t is not None else SOURCE_NONE)
        return super().read(sentence, sentence_index)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=("valid", "test"))
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--with-decoder", action="store_true")
    ap.add_argument("--ckpt", default=str(DEFAULT_MIND_CKPT))
    ap.add_argument("--abstain-thr", type=float, default=0.5)
    ap.add_argument("--live-reader", action="store_true")
    ap.add_argument("--neg-check", type=int, default=100)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from nsm_ct.ground.usvs import load_usvs
    usvs = load_usvs(str(ROOT / "data" / "usvs"))
    if args.live_reader or not TREE_CACHE_PKL.exists():
        reader = Reader(use_parser=False, use_encoder=True, cache_path=None)
    else:
        tree_cache = pickle.loads(TREE_CACHE_PKL.read_bytes())
        reader = CachedReader(tree_cache, use_parser=False, use_encoder=True, cache_path=None)

    dec = NaomiDecoder.load(str(DEFAULT_ORDERER_CKPT), usvs=usvs) if args.with_decoder else None
    mind = Mind(
        reader=reader,
        decoder=dec,
        ckpt_path=args.ckpt,
        abstain_threshold=args.abstain_thr,
    )

    rows = [json.loads(l) for l in open(DATA_DIR / f"{args.split}.json", encoding="utf-8")]
    if args.max_rows is not None:
        rows = rows[:args.max_rows]

    t0 = time.time()
    # Empty memory abstain sanity check
    mind.forget()
    empty_abs = not mind.ask(rows[0]["question"]).stated

    last_content = None
    cov = 0
    dec_rl_all, sub_rl_all, f1_all = [], [], []
    dec_rl_ans = []
    by_exim: Dict[str, List[float]] = defaultdict(list)
    by_attr: Dict[str, List[float]] = defaultdict(list)

    for idx, row in enumerate(rows, 1):
        if row["content"] != last_content:
            mind.forget()
            mind.teach(iter_sentences(row["content"]))
            last_content = row["content"]
        ans = mind.ask(row["question"])
        if ans.stated and ans.text:
            cov += 1
            rl_dec, f1_dec = rouge_l_and_f1(ans.text, row["answer"])
            sub_str = _subtree_tokens_in_order(ans.support.root) if ans.support is not None else ans.text
            rl_sub, _ = rouge_l_and_f1(sub_str, row["answer"])
            dec_rl_ans.append(rl_dec)
        else:
            rl_dec, f1_dec, rl_sub = 0.0, 0.0, 0.0
        dec_rl_all.append(rl_dec)
        sub_rl_all.append(rl_sub)
        f1_all.append(f1_dec)
        by_exim[row.get("ex_or_im", "unknown")].append(rl_dec)
        by_attr[row.get("attribute", "unknown")].append(rl_dec)
        if idx % 200 == 0 or idx == len(rows):
            print(f"[{args.split}] {idx}/{len(rows)} cov={cov/idx:.3f} rl={np.mean(dec_rl_all):.4f} ({time.time()-t0:.1f}s)")

    # Wrong-passage negative abstention check
    rng = random.Random(123)
    contents = list({r["content"] for r in rows})
    neg_ok = 0
    neg_n = min(args.neg_check, len(rows))
    for r in rng.sample(rows, neg_n):
        wrong_c = rng.choice(contents)
        while wrong_c == r["content"] and len(contents) > 1:
            wrong_c = rng.choice(contents)
        mind.forget()
        mind.teach(iter_sentences(wrong_c))
        if not mind.ask(r["question"]).stated:
            neg_ok += 1

    summary = {
        "split": args.split,
        "n": len(rows),
        "with_decoder": bool(args.with_decoder),
        "coverage": round(cov / max(1, len(rows)), 4),
        "rouge_l_all_usvs_decoded": round(float(np.mean(dec_rl_all)), 4),
        "rouge_l_all_subtree": round(float(np.mean(sub_rl_all)), 4),
        "rouge_l_answered": round(float(np.mean(dec_rl_ans)) if dec_rl_ans else 0.0, 4),
        "token_f1_all": round(float(np.mean(f1_all)), 4),
        "by_ex_or_im": {k: round(float(np.mean(v)), 4) for k, v in sorted(by_exim.items())},
        "by_attribute": {k: round(float(np.mean(v)), 4) for k, v in sorted(by_attr.items())},
        "wrong_passage_abstain_rate": round(neg_ok / max(1, neg_n), 4),
        "empty_memory_abstain": empty_abs,
        "seconds": round(time.time() - t0, 1),
    }
    print(json.dumps(summary, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
