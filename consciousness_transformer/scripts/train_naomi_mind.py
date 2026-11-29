"""Prepare FairytaleQA + short-context + 2-hop graph caches and train MindLoopNet.

Usage:
  python scripts/train_naomi_mind.py --prep-only --workers 6
  python scripts/train_naomi_mind.py --epochs 10 --resume runs/naomi_mind/usvs2_best.pt
"""
from __future__ import annotations

import argparse
import copy
import json
import multiprocessing as mp
import pickle
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from naomi.memory import LAYER_CURRENT, LAYER_LONG, Memory  # noqa: E402
from naomi.mind import (  # noqa: E402
    DEFAULT_MIND_CKPT,
    MindGraph,
    MindLoopNet,
    UNK_TAG,
    UsvsVecCache,
    _node_usvs_vec,
    assemble_working_tree,
    build_mind_graph,
)
from naomi.reader import FN_PREFIX, Reader, normalize  # noqa: E402
from naomi.score import axis_weights  # noqa: E402
from naomi.tree import walk  # noqa: E402
from naomi.types import KIND_NAME, REL_UNATTACHED, Tree  # noqa: E402
from nsm_ct.corpus_text import iter_sentences  # noqa: E402

DATA_DIR = ROOT / "data" / "fairytaleqa_full"
RUN_DIR = ROOT / "runs" / "naomi_mind"
CACHE_PKL = RUN_DIR / "fairytaleqa_trees.pkl"
GRAPHS_PKL = RUN_DIR / "mind_graphs_v3.pkl"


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


def rouge_l_and_f1(pred_toks: Sequence[str], gold_toks: Sequence[str]) -> Tuple[float, float]:
    if not pred_toks or not gold_toks:
        return 0.0, 0.0
    lcs = _lcs_len(pred_toks, gold_toks)
    r_rl = lcs / len(gold_toks)
    p_rl = lcs / len(pred_toks)
    rl = (2 * p_rl * r_rl / (p_rl + r_rl)) if (p_rl + r_rl) > 0 else 0.0

    g_set: Dict[str, int] = {}
    for t in gold_toks:
        g_set[t] = g_set.get(t, 0) + 1
    common = 0
    for t in pred_toks:
        if g_set.get(t, 0) > 0:
            common += 1
            g_set[t] -= 1
    p_f1 = common / len(pred_toks)
    r_f1 = common / len(gold_toks)
    f1 = (2 * p_f1 * r_f1 / (p_f1 + r_f1)) if (p_f1 + r_f1) > 0 else 0.0
    return rl, f1


_WORKER_READER: Optional[Reader] = None


def _init_worker():
    global _WORKER_READER
    _WORKER_READER = Reader(use_parser=False, use_encoder=True, cache_path=None)


def _parse_chunk(sents: List[str]) -> List[Tuple[str, Optional[Tree]]]:
    assert _WORKER_READER is not None
    return [(s, _WORKER_READER.read(s).tree) for s in sents]


def prepare_tree_cache(workers: int = 6, max_rows: Optional[int] = None) -> Dict[str, Optional[Tree]]:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    cache: Dict[str, Optional[Tree]] = {}
    if CACHE_PKL.exists():
        cache = pickle.loads(CACHE_PKL.read_bytes())

    needed: List[str] = []
    seen = set(cache.keys())
    for split in ("valid", "test", "train"):
        p = DATA_DIR / f"{split}.json"
        if not p.exists():
            continue
        rows = [json.loads(l) for l in open(p, encoding="utf-8")]
        if max_rows is not None:
            rows = rows[:max_rows]
        for r in rows:
            for s in iter_sentences(r["content"]):
                if s not in seen:
                    seen.add(s)
                    needed.append(s)
            q = r["question"]
            if q not in seen:
                seen.add(q)
                needed.append(q)

    if not needed:
        print(f"[prep] cache complete ({len(cache)} sentences) at {CACHE_PKL}")
        return cache

    print(f"[prep] parsing {len(needed)} new sentences with {workers} encoder workers...")
    t0 = time.time()
    chunk_sz = max(64, (len(needed) + workers * 4 - 1) // (workers * 4))
    chunks = [needed[i:i + chunk_sz] for i in range(0, len(needed), chunk_sz)]
    with mp.Pool(processes=workers, initializer=_init_worker) as pool:
        for ci, res in enumerate(pool.imap_unordered(_parse_chunk, chunks), 1):
            for s, tr in res:
                cache[s] = tr
            if ci % 8 == 0 or ci == len(chunks):
                print(f"  chunk {ci}/{len(chunks)} ({len(cache)} cached, {time.time() - t0:.1f}s)")
                tmp = CACHE_PKL.with_suffix(".tmp")
                tmp.write_bytes(pickle.dumps(cache))
                tmp.replace(CACHE_PKL)
    CACHE_PKL.write_bytes(pickle.dumps(cache))
    return cache


def _find_best_subtree_target(
    graph: MindGraph,
    gold_toks: Sequence[str],
    usvs,
    sw: np.ndarray,
) -> Tuple[Optional[int], List[float], List[float], float]:
    n_m = len(graph.mem_nodes)
    if n_m == 0 or not gold_toks:
        return None, [], [], 0.0
    gold_set = set(gold_toks)
    best_idx: Optional[int] = None
    best_sc = -1.0

    sub_nodes: List[List[int]] = [[] for _ in range(n_m)]
    for i in range(n_m - 1, -1, -1):
        sub_nodes[i].append(i)
        for ch in graph.mem_children[i]:
            sub_nodes[i].extend(sub_nodes[ch])

    for i in range(n_m):
        if graph.mem_nodes[i].rel == REL_UNATTACHED:
            continue
        ns = sorted(
            (graph.mem_nodes[j] for j in sub_nodes[i] if graph.mem_nodes[j].token_index is not None),
            key=lambda x: x.token_index,
        )
        ptoks = [x.token for x in ns]
        rl, f1 = rouge_l_and_f1(ptoks, gold_toks)
        sc = 0.55 * rl + 0.45 * f1
        if sc > best_sc:
            best_sc = sc
            best_idx = i

    if best_idx is None or best_sc < 0.08:
        return None, [0.0] * n_m, [0.0] * n_m, best_sc

    keep = [0.0] * n_m
    keep_mask = [0.0] * n_m
    for j in sub_nodes[best_idx]:
        keep_mask[j] = 1.0
    keep[best_idx] = 1.0
    for j in sub_nodes[best_idx]:
        tok = graph.mem_nodes[j].token
        if tok in gold_set or graph.mem_nodes[j].lemma in gold_set:
            cur = j
            while cur != -1 and cur != best_idx:
                keep[cur] = 1.0
                cur = graph.mem_parent[cur]
    return best_idx, keep, keep_mask, best_sc


def _add_short_calibration_examples(
    usvs,
    sw: np.ndarray,
    vec_cache: UsvsVecCache,
    pos_vocab: Dict[str, int],
    rel_vocab: Dict[str, int],
    n_episodes: int = 450,
    seed: int = 999,
) -> List[dict]:
    """Generate short 1-2 hop & negation/antonym calibration episodes with names disjoint from unit tests."""
    rng = random.Random(seed)
    reader = Reader(use_encoder=False, cache_path=None)
    names = ["alice", "bob", "clara", "david", "eva", "frank", "grace", "henry", "iris", "leo"]
    places = ["kitchen", "forest", "valley", "village", "tower", "cellar", "river", "market", "meadow", "castle"]
    items = ["key", "coin", "ring", "lantern", "map", "scroll", "cup", "crown", "flute", "basket"]
    adjs = [("bright", "dark"), ("warm", "cold"), ("brave", "afraid"), ("strong", "weak"), ("calm", "angry")]
    verbs = [("found", "find"), ("kept", "keep"), ("held", "hold"), ("carried", "carry"), ("placed", "place")]
    mem = Memory(usvs=usvs)
    out: List[dict] = []

    def _read_c(s: str):
        t = reader.read(s).tree
        if t is not None:
            for n, _, _ in walk(t.root):
                pos_vocab.setdefault(n.pos, len(pos_vocab))
                rel_vocab.setdefault(n.rel, len(rel_vocab))
        return t

    for _ in range(n_episodes):
        n1, n2, n3 = rng.sample(names, 3)
        pl1, pl2 = rng.sample(places, 2)
        it = rng.choice(items)
        v_past, v_inf = rng.choice(verbs)
        adj_pos, adj_neg = rng.choice(adjs)

        kind = rng.randrange(5)
        mem.clear()
        if kind == 0:
            # Short 2-sentence 1-hop positive + unmentioned negative
            s1, s2 = f"{n1} walked to the {pl1} .", f"{n2} {v_past} the {adj_pos} {it} ."
            q_pos, ans = f"what did {n2} {v_inf} ?", f"{adj_pos} {it}"
            q_neg = f"what did {n3} {v_inf} ?"
            for s in (s1, s2):
                tr = _read_c(s)
                if tr:
                    mem.store(tr, LAYER_CURRENT)
            eps = mem.trees(LAYER_CURRENT)
            for _st in eps:
                _st.vec = None
            qp_t, qn_t = _read_c(q_pos), _read_c(q_neg)
            if eps and qp_t:
                g = build_mind_graph(eps, qp_t, usvs, sw, vec_cache=vec_cache)
                r_idx, keep, kmask, _ = _find_best_subtree_target(g, ans.split(), usvs, sw)
                if r_idx is not None:
                    out.append({"graph": g, "root_idx": r_idx, "keep_tgt": np.array(keep, dtype=np.float32), "keep_mask": np.array(kmask, dtype=np.float32), "abstain": 0.0, "pull": 0.0, "synth_tgt": 0.0, "synth_vec_id": -1, "synth_pos_id": -1, "gold_toks": ans.split()})
            if eps and qn_t:
                gn = build_mind_graph(eps, qn_t, usvs, sw, vec_cache=vec_cache)
                out.append({"graph": gn, "root_idx": -1, "keep_tgt": np.zeros(len(gn.mem_nodes), dtype=np.float32), "abstain": 1.0, "pull": 0.0, "gold_toks": []})
        elif kind == 1:
            # True 2-hop bridge across REFERENT hub n2: n1 -> gave item -> n2 -> n2 is in pl2
            s1, s2 = f"{n1} gave the {it} to {n2} .", f"{n2} is in the {pl2} ."
            for s in (s1, s2):
                tr = _read_c(s)
                if tr:
                    mem.store(tr, LAYER_CURRENT)
            eps = mem.trees(LAYER_CURRENT)
            for _st in eps:
                _st.vec = None
            q_1h = _read_c(f"where is {n2} ?")
            q_2h = _read_c(f"where is the {it} ?")
            for qt in (q_1h, q_2h):
                if eps and qt:
                    g = build_mind_graph(eps, qt, usvs, sw, vec_cache=vec_cache)
                    r_idx, keep, kmask, _ = _find_best_subtree_target(g, [pl2], usvs, sw)
                    if r_idx is not None:
                        out.append({"graph": g, "root_idx": r_idx, "keep_tgt": np.array(keep, dtype=np.float32), "keep_mask": np.array(kmask, dtype=np.float32), "abstain": 0.0, "pull": 0.0, "synth_tgt": 0.0, "synth_vec_id": -1, "synth_pos_id": -1, "gold_toks": [pl2]})
        elif kind == 2:
            # Negation and antonym contradiction abstain
            s1, s2 = f"{n1} did not walk to the {pl1} .", f"{n2} is {adj_neg} ."
            for s in (s1, s2):
                tr = _read_c(s)
                if tr:
                    mem.store(tr, LAYER_CURRENT)
            eps = mem.trees(LAYER_CURRENT)
            for _st in eps:
                _st.vec = None
            for q in (f"where did {n1} walk ?", f"is {n2} {adj_pos} ?"):
                qt = _read_c(q)
                if eps and qt:
                    gn = build_mind_graph(eps, qt, usvs, sw, vec_cache=vec_cache)
                    out.append({"graph": gn, "root_idx": -1, "keep_tgt": np.zeros(len(gn.mem_nodes), dtype=np.float32), "abstain": 1.0, "pull": 0.0, "gold_toks": []})
        elif kind == 3:
            # Layer pull positive + missing current abstain
            s1 = f"{n1} walked to the {pl1} ."
            tr = _read_c(s1)
            if tr:
                mem.store(tr, LAYER_LONG)
            qt = _read_c(f"where did {n1} walk ?")
            if qt:
                _all = mem.trees(None)
                for _st in _all:
                    _st.vec = None
                g_full = build_mind_graph(_all, qt, usvs, sw, vec_cache=vec_cache)
                r_idx, keep, kmask, _ = _find_best_subtree_target(g_full, [pl1], usvs, sw)
                if r_idx is not None:
                    out.append({"graph": g_full, "root_idx": r_idx, "keep_tgt": np.array(keep, dtype=np.float32), "keep_mask": np.array(kmask, dtype=np.float32), "abstain": 0.0, "pull": 1.0, "synth_tgt": 0.0, "synth_vec_id": -1, "synth_pos_id": -1, "gold_toks": [pl1]})
        else:
            # Direct short single-sentence positive
            s1 = f"{n1} is in the {pl1} ."
            tr = _read_c(s1)
            qt = _read_c(f"where is {n1} ?")
            if tr and qt:
                mem.store(tr, LAYER_CURRENT)
                _cur = mem.trees(LAYER_CURRENT)
                for _st in _cur:
                    _st.vec = None
                g = build_mind_graph(_cur, qt, usvs, sw, vec_cache=vec_cache)
                r_idx, keep, kmask, _ = _find_best_subtree_target(g, [pl1], usvs, sw)
                if r_idx is not None:
                    out.append({"graph": g, "root_idx": r_idx, "keep_tgt": np.array(keep, dtype=np.float32), "keep_mask": np.array(kmask, dtype=np.float32), "abstain": 0.0, "pull": 0.0, "synth_tgt": 0.0, "synth_vec_id": -1, "synth_pos_id": -1, "gold_toks": [pl1]})
    return out


def _add_usvs_composition_examples(
    usvs,
    sw: np.ndarray,
    vec_cache: UsvsVecCache,
    pos_vocab: Dict[str, int],
    rel_vocab: Dict[str, int],
    ans_reader: Reader,
    n_examples: int = 600,
    seed: int = 777,
) -> List[dict]:
    """Generate WordNet/USVS vector-composition episodes (`what is a <adj> <hypernym> ? -> <hyponym>`)."""
    from nsm_ct import wordnet as _wn
    from naomi.types import KIND_WORD, Node

    rng = random.Random(seed)
    mem = Memory(usvs=usvs)
    all_nouns = list(_wn._wn().all_synsets("n"))
    rng.shuffle(all_nouns)
    out: List[dict] = []
    pos_noun = pos_vocab.setdefault("NOUN", len(pos_vocab))

    for syn in all_nouns:
        if len(out) >= n_examples:
            break
        t_lemmas = [l.name().lower() for l in syn.lemmas() if l.name().isalpha() and "_" not in l.name()]
        if not t_lemmas:
            continue
        t_w = t_lemmas[0]
        hyps = syn.hypernyms()
        if not hyps:
            continue
        h_lemmas = [l.name().lower() for l in hyps[0].lemmas() if l.name().isalpha() and "_" not in l.name()]
        if not h_lemmas:
            continue
        hyp_w = h_lemmas[0]
        if hyp_w == t_w:
            continue

        adj_w = None
        for raw_tok in syn.definition().lower().split():
            w = raw_tok.strip(".,;:()\"'")
            if not w.isalpha() or len(w) < 3 or w == t_w or w == hyp_w:
                continue
            sids = usvs.senses_of(w)
            if sids and (".a." in sids[0] or ".s." in sids[0]):
                adj_w = w
                break
        if adj_w is None:
            continue

        t_node = Node(
            rel="ROOT",
            token=t_w,
            token_index=0,
            lemma=t_w,
            pos="NOUN",
            kind=KIND_WORD,
            senses=[syn.name()],
            sense=syn.name(),
        )
        svid = vec_cache.row_id(t_node)
        if svid <= 0:
            continue

        qt = ans_reader.read(f"what is a {adj_w} {hyp_w} ?").tree
        ctx_t = ans_reader.read(f"every {hyp_w} has distinct traits .").tree
        if qt is None or ctx_t is None:
            continue
        for n, _, _ in walk(qt.root):
            pos_vocab.setdefault(n.pos, len(pos_vocab))
            rel_vocab.setdefault(n.rel, len(rel_vocab))
        for n, _, _ in walk(ctx_t.root):
            pos_vocab.setdefault(n.pos, len(pos_vocab))
            rel_vocab.setdefault(n.rel, len(rel_vocab))

        mem.clear()
        mem.store(ctx_t, LAYER_CURRENT)
        eps = mem.trees(LAYER_CURRENT)
        for _st in eps:
            _st.vec = None
        g = build_mind_graph(eps, qt, usvs, sw, vec_cache=vec_cache)
        if not g.mem_nodes:
            continue
        out.append({
            "graph": g,
            "root_idx": 0,
            "skip_root": True,
            "keep_tgt": np.zeros(len(g.mem_nodes), dtype=np.float32),
            "keep_mask": np.zeros(len(g.mem_nodes), dtype=np.float32),
            "abstain": 0.0,
            "pull": 0.0,
            "synth_tgt": 1.0,
            "synth_vec_id": svid,
            "synth_pos_id": pos_noun,
            "gold_toks": [t_w],
        })
    return out


def build_examples(
    split: str,
    tree_cache: Dict[str, Optional[Tree]],
    usvs,
    sw: np.ndarray,
    vec_cache: UsvsVecCache,
    neg_ratio: float = 0.25,
    pull_ratio: float = 0.18,
    short_ratio: float = 0.25,
    max_rows: Optional[int] = None,
    seed: int = 42,
) -> Tuple[List[dict], Dict[str, int], Dict[str, int]]:
    rows = [json.loads(l) for l in open(DATA_DIR / f"{split}.json", encoding="utf-8")]
    if max_rows is not None:
        rows = rows[:max_rows]
    rng = random.Random(seed)
    pos_vocab: Dict[str, int] = {UNK_TAG: 0}
    rel_vocab: Dict[str, int] = {UNK_TAG: 0}
    examples: List[dict] = []

    mem = Memory(usvs=usvs)
    ans_reader = Reader(use_parser=True, use_encoder=False, cache_path=None)
    ans_synth_cache: Dict[str, Tuple[int, int]] = {}
    all_contents = list({r["content"] for r in rows})
    disambig_cache: Dict[str, List[Tree]] = {}
    for tr in tree_cache.values():
        if tr is not None:
            for n, _, _ in walk(tr.root):
                pos_vocab.setdefault(n.pos, len(pos_vocab))
                rel_vocab.setdefault(n.rel, len(rel_vocab))

    def _ans_synth_target(ans_str: str) -> Tuple[int, int]:
        if ans_str in ans_synth_cache:
            return ans_synth_cache[ans_str]
        atr = ans_reader.read(ans_str).tree
        res = (-1, -1)
        if atr is not None:
            for n, _, _ in walk(atr.root):
                if n.token_index is None or n.kind == KIND_NAME:
                    continue
                sid = n.sense or (n.senses[0] if n.senses else None)
                if sid and not sid.startswith(FN_PREFIX):
                    vid = vec_cache.row_id(n)
                    if vid > 0:
                        pos_vocab.setdefault(n.pos, len(pos_vocab))
                        res = (vid, pos_vocab[n.pos])
                        break
        ans_synth_cache[ans_str] = res
        return res

    def _get_stored_trees(content_str: str, sents: Sequence[str], split_at: int, layered: bool) -> List:
        if not layered and content_str in disambig_cache:
            mem.clear()
            for si, dtr in enumerate(disambig_cache[content_str]):
                mem._wire_record(mem._next_id, dtr, LAYER_CURRENT, {"sentence_index": si}, parent_nid=None)
                mem._next_id += 1
            eps = mem.trees(LAYER_CURRENT)
            for _st in eps:
                _st.vec = None
            return eps
        mem.clear()
        for si, s in enumerate(sents):
            tr = tree_cache[s]
            assert tr is not None
            layer = LAYER_LONG if (layered and si < split_at) else LAYER_CURRENT
            mem.store(tr, layer=layer, provenance={"sentence_index": si})
        eps = mem.trees(None)
        if not layered:
            disambig_cache[content_str] = [copy.deepcopy(st.tree) for st in eps]
        for _st in eps:
            _st.vec = None
        return eps

    for ri, row in enumerate(rows):
        if ri > 0 and ri % 2000 == 0:
            print(f"  [build {split}] {ri}/{len(rows)} examples={len(examples)} vecs={len(vec_cache._vecs)}")
        q_tree = tree_cache.get(row["question"])
        if q_tree is None:
            continue
        sents = [s for s in iter_sentences(row["content"]) if tree_cache.get(s) is not None]
        if not sents:
            continue

        want_pull = (split == "train") and (rng.random() < pull_ratio) and len(sents) >= 3
        split_at = max(1, len(sents) - 2) if want_pull else len(sents)
        all_eps = _get_stored_trees(row["content"], sents, split_at, want_pull)

        if want_pull:
            cur_eps = [st for st in all_eps if st.layer == LAYER_CURRENT]
            full_graph = build_mind_graph(all_eps, q_tree, usvs, sw, vec_cache=vec_cache)
            cur_graph = build_mind_graph(cur_eps, q_tree, usvs, sw, vec_cache=vec_cache)
        else:
            full_graph = build_mind_graph(all_eps, q_tree, usvs, sw, vec_cache=vec_cache)
            cur_graph = None

        gold_toks = [t for t in normalize(row["answer"]).split() if t]
        root_idx, keep_tgt, keep_mask, best_sc = _find_best_subtree_target(full_graph, gold_toks, usvs, sw)
        if root_idx is None:
            continue

        needs_pull = False
        if cur_graph is not None:
            _, _, _, cur_sc = _find_best_subtree_target(cur_graph, gold_toks, usvs, sw)
            needs_pull = best_sc > cur_sc + 0.15

        is_synth = (best_sc < 0.35) or (row.get("ex_or_im") == "implicit" and best_sc < 0.45)
        svid, spid = _ans_synth_target(row["answer"]) if (split == "train" and is_synth) else (-1, -1)
        examples.append({
            "graph": full_graph,
            "root_idx": root_idx,
            "keep_tgt": np.array(keep_tgt, dtype=np.float32),
            "keep_mask": np.array(keep_mask, dtype=np.float32),
            "abstain": 0.0,
            "pull": 1.0 if needs_pull else 0.0,
            "synth_tgt": 1.0 if (is_synth and svid >= 0) else 0.0,
            "synth_vec_id": svid,
            "synth_pos_id": spid,
            "gold_toks": gold_toks,
        })

        # Short 2-sentence window positive slice (bridges short vs long working memories)
        if split == "train" and len(all_eps) >= 3 and rng.random() < short_ratio:
            ep_idx = full_graph.mem_tree_idx[root_idx]
            other_i = (ep_idx - 1) if ep_idx > 0 else (ep_idx + 1)
            short_eps = sorted({ep_idx, other_i})
            sg = build_mind_graph([all_eps[k] for k in short_eps], q_tree, usvs, sw, vec_cache=vec_cache)
            sr_idx, sk_tgt, sk_mask, _ = _find_best_subtree_target(sg, gold_toks, usvs, sw)
            if sr_idx is not None:
                examples.append({
                    "graph": sg,
                    "root_idx": sr_idx,
                    "keep_tgt": np.array(sk_tgt, dtype=np.float32),
                    "keep_mask": np.array(sk_mask, dtype=np.float32),
                    "abstain": 0.0,
                    "pull": 0.0,
                    "synth_tgt": 1.0 if (is_synth and svid >= 0) else 0.0,
                    "synth_vec_id": svid,
                    "synth_pos_id": spid,
                    "gold_toks": gold_toks,
                })

        if rng.random() < 0.08 and len(full_graph.mem_nodes) > 0:
            pol_g = copy.copy(full_graph)
            pol_align = full_graph.mem_align.copy()
            ep_idx = full_graph.mem_tree_idx[root_idx]
            for j, tj in enumerate(full_graph.mem_tree_idx):
                if tj == ep_idx:
                    pol_align[j, 4] = 1.0
            pol_g.mem_align = pol_align
            pol_g.has_polarity_conflict = True
            examples.append({
                "graph": pol_g,
                "root_idx": -1,
                "keep_tgt": np.zeros(len(pol_g.mem_nodes), dtype=np.float32),
                "abstain": 1.0,
                "pull": 0.0,
                "gold_toks": [],
            })

        if cur_graph is not None and needs_pull:
            examples.append({
                "graph": cur_graph,
                "root_idx": -1,
                "keep_tgt": np.zeros(len(cur_graph.mem_nodes), dtype=np.float32),
                "abstain": 1.0,
                "pull": 1.0,
                "gold_toks": [],
            })

        if rng.random() < neg_ratio and len(all_contents) > 1:
            wrong_c = rng.choice(all_contents)
            if wrong_c != row["content"]:
                wsents = [s for s in iter_sentences(wrong_c) if tree_cache.get(s) is not None][:8]
                if wsents:
                    weps = _get_stored_trees(wrong_c, wsents, len(wsents), False)
                    if split == "train" and len(weps) > 2 and rng.random() < 0.3:
                        weps = weps[:2]
                    ng = build_mind_graph(weps, q_tree, usvs, sw, vec_cache=vec_cache)
                    examples.append({
                        "graph": ng,
                        "root_idx": -1,
                        "keep_tgt": np.zeros(len(ng.mem_nodes), dtype=np.float32),
                        "abstain": 1.0,
                        "pull": 0.0,
                        "gold_toks": [],
                    })

    if split == "train" and max_rows is None:
        examples.extend(_add_short_calibration_examples(usvs, sw, vec_cache, pos_vocab, rel_vocab, n_episodes=500, seed=999))
        examples.extend(_add_usvs_composition_examples(usvs, sw, vec_cache, pos_vocab, rel_vocab, ans_reader, n_examples=600, seed=777))

    return examples, pos_vocab, rel_vocab


def save_graph_dataset(path: Path, train_ex: List[dict], valid_ex: List[dict], pos_vocab: dict, rel_vocab: dict, vec_table: np.ndarray) -> None:
    def _strip(exs: List[dict]):
        for ex in exs:
            ex["graph"].vec_cache = None
    _strip(train_ex)
    _strip(valid_ex)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(
            {
                "train": train_ex,
                "valid": valid_ex,
                "pos_vocab": pos_vocab,
                "rel_vocab": rel_vocab,
                "vec_table": vec_table,
            },
            f,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    tmp.replace(path)


def evaluate_examples(net: MindLoopNet, examples: Sequence[dict], vec_table: torch.Tensor, abstain_thr: float = 0.5) -> dict:
    net.eval()
    pos_rl, pos_f1, all_rl, all_f1 = [], [], [], []
    neg_ok, neg_n = 0, 0
    pos_cov, pos_n = 0, 0
    ep_ok, synth_fires, steps_list = 0, 0, []
    with torch.no_grad():
        proj_table = net.usvs_proj(vec_table)
        for ex in examples:
            g: MindGraph = ex["graph"]
            out = net(g, steps=None, proj_table=proj_table, raw_table=vec_table, compute_synth_vec=False)
            steps_list.append(int(out.steps_run))
            if out.synth_gate is not None and float(torch.sigmoid(out.synth_gate).item()) >= 0.55:
                synth_fires += 1
            ab_p = float(torch.sigmoid(out.abstain_logit).item())
            best_i = int(torch.argmax(out.root_logits).item()) if len(g.mem_nodes) > 0 else None
            pol_conflict = best_i is not None and float(g.mem_align[best_i, 4]) > 0.5
            pred_abs = (ab_p >= abstain_thr) or (best_i is None) or pol_conflict
            if ex["abstain"] > 0.5:
                neg_n += 1
                if pred_abs:
                    neg_ok += 1
                continue
            pos_n += 1
            if best_i is not None and ex["root_idx"] >= 0 and g.mem_tree_idx[best_i] == g.mem_tree_idx[ex["root_idx"]]:
                ep_ok += 1
            if pred_abs:
                all_rl.append(0.0)
                all_f1.append(0.0)
                continue
            pos_cov += 1
            kprobs = torch.sigmoid(out.keep_logits).tolist()
            wt = assemble_working_tree(g, best_i, kprobs)
            ns = sorted((n for n, _, _ in walk(wt.root) if n.token_index is not None), key=lambda x: x.token_index)
            ptoks = [n.token for n in ns]
            rl, f1 = rouge_l_and_f1(ptoks, ex["gold_toks"])
            pos_rl.append(rl)
            pos_f1.append(f1)
            all_rl.append(rl)
            all_f1.append(f1)
    return {
        "n_pos": pos_n,
        "coverage": round(pos_cov / max(1, pos_n), 4),
        "ep_acc": round(ep_ok / max(1, pos_n), 4),
        "mean_steps": round(float(np.mean(steps_list)) if steps_list else 0.0, 2),
        "synth_fires": synth_fires,
        "rouge_l_all": round(float(np.mean(all_rl)) if all_rl else 0.0, 4),
        "rouge_l_answered": round(float(np.mean(pos_rl)) if pos_rl else 0.0, 4),
        "f1_all": round(float(np.mean(all_f1)) if all_f1 else 0.0, 4),
        "neg_abstain_acc": round(neg_ok / max(1, neg_n), 4),
        "n_neg": neg_n,
    }


def _load_resume_weights(net: MindLoopNet, resume_path: str) -> None:
    ckpt = torch.load(resume_path, map_location="cpu")
    old_sd = ckpt["model_state"]
    new_sd = net.state_dict()
    for k, v in old_sd.items():
        if k in new_sd:
            if v.shape == new_sd[k].shape:
                new_sd[k].copy_(v)
            elif len(v.shape) == 2 and v.shape[1] == new_sd[k].shape[1] and v.shape[0] <= new_sd[k].shape[0]:
                new_sd[k][:v.shape[0]].copy_(v)
    net.load_state_dict(new_sd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep-only", action="store_true")
    ap.add_argument("--graphs-only", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--max-hops", type=int, default=5)
    ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--max-valid", type=int, default=None)
    ap.add_argument("--resume", type=str, default=None)
    ap.add_argument("--rebuild-graphs", action="store_true")
    ap.add_argument("--out", type=str, default=str(DEFAULT_MIND_CKPT))
    args = ap.parse_args()
    torch.set_num_threads(max(1, args.threads))

    import gc

    t0 = time.time()
    if GRAPHS_PKL.exists() and not args.rebuild_graphs and args.max_train is None and args.max_valid is None:
        with open(GRAPHS_PKL, "rb") as f:
            blob = pickle.load(f)
        train_ex, valid_ex = blob["train"], blob["valid"]
        pos_vocab, rel_vocab = blob["pos_vocab"], blob["rel_vocab"]
        vec_table = torch.from_numpy(blob["vec_table"])
        d_axes = int(vec_table.shape[1])
        del blob
        gc.collect()
        print(f"[data] loaded cached graphs train={len(train_ex)} valid={len(valid_ex)} unique_vecs={vec_table.shape[0]} in {time.time() - t0:.1f}s")
    else:
        tree_cache = prepare_tree_cache(workers=args.workers)
        if args.prep_only:
            return
        from nsm_ct.ground.usvs import load_usvs
        usvs = load_usvs(str(ROOT / "data" / "usvs"))
        sw = np.sqrt(axis_weights(usvs)).astype(np.float32)
        d_axes = len(usvs.axes)

        vec_cache = UsvsVecCache(usvs, sw)
        train_ex, pos_vocab, rel_vocab = build_examples("train", tree_cache, usvs, sw, vec_cache, max_rows=args.max_train, seed=42)
        valid_ex, pos_v2, rel_v2 = build_examples("valid", tree_cache, usvs, sw, vec_cache, max_rows=args.max_valid, seed=101)
        for k in pos_v2:
            pos_vocab.setdefault(k, len(pos_vocab))
        for k in rel_v2:
            rel_vocab.setdefault(k, len(rel_vocab))
        del tree_cache, usvs
        gc.collect()

        n_v = len(vec_cache._vecs)
        vec_np = np.empty((n_v, d_axes), dtype=np.float32)
        for vi in range(n_v):
            vec_np[vi] = vec_cache._vecs[vi]
            vec_cache._vecs[vi] = None
        del vec_cache
        gc.collect()
        if args.max_train is None and args.max_valid is None:
            save_graph_dataset(GRAPHS_PKL, train_ex, valid_ex, pos_vocab, rel_vocab, vec_np)
        vec_table = torch.from_numpy(vec_np)
        del vec_np
        gc.collect()
        print(f"[data] built train={len(train_ex)} valid={len(valid_ex)} unique_vecs={vec_table.shape[0]} in {time.time() - t0:.1f}s")

    if args.graphs_only:
        return

    net = MindLoopNet(
        d_axes=d_axes,
        pos_vocab=pos_vocab,
        rel_vocab=rel_vocab,
        d_model=args.d_model,
        max_hops=args.max_hops,
    )
    if args.resume and Path(args.resume).exists():
        _load_resume_weights(net, args.resume)
        print(f"[init] resumed weights from {args.resume}")

    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))

    best_score = -1.0
    rng = random.Random(7)
    bs = max(1, args.batch_size)
    for ep in range(1, args.epochs + 1):
        net.train()
        rng.shuffle(train_ex)
        tot_loss, n_steps = 0.0, 0
        t_ep = time.time()
        for start in range(0, len(train_ex), bs):
            batch = [ex for ex in train_ex[start:start + bs] if len(ex["graph"].mem_nodes) > 0]
            if not batch:
                continue
            opt.zero_grad()
            # Project only the unique vectors referenced by this mini-batch cleanly
            all_ids = np.unique(np.concatenate([
                np.concatenate([ex["graph"].mem_vec_ids, ex["graph"].q_vec_ids])
                for ex in batch
            ]))
            remap = {int(gid): lid for lid, gid in enumerate(all_ids)}
            raw_sub = vec_table[torch.from_numpy(all_ids)]
            proj_sub = net.usvs_proj(raw_sub)

            batch_losses: List[torch.Tensor] = []
            for ex in batch:
                g: MindGraph = ex["graph"]
                # Remap view onto mini-batch proj_sub using tiny temporary index arrays
                g_m_orig, g_q_orig = g.mem_vec_ids, g.q_vec_ids
                g.mem_vec_ids = np.array([remap[int(x)] for x in g_m_orig], dtype=np.int64)
                g.q_vec_ids = np.array([remap[int(x)] for x in g_q_orig], dtype=np.int64)
                want_svec = ex.get("synth_tgt", 0.0) > 0.5 and int(ex.get("synth_vec_id", -1)) >= 0
                try:
                    tr_idx = ex["root_idx"] if (ex["abstain"] < 0.5 and not ex.get("skip_root", False)) else None
                    out = net(
                        g,
                        teacher_root_idx=tr_idx,
                        steps=args.max_hops,
                        proj_table=proj_sub,
                        raw_table=raw_sub,
                        compute_synth_vec=want_svec,
                    )
                finally:
                    g.mem_vec_ids, g.q_vec_ids = g_m_orig, g_q_orig

                loss = F.binary_cross_entropy_with_logits(
                    out.abstain_logit,
                    torch.tensor(ex["abstain"], dtype=torch.float32),
                )
                if out.pull_logits:
                    loss = loss + 0.35 * F.binary_cross_entropy_with_logits(
                        out.pull_logits[0],
                        torch.tensor(ex["pull"], dtype=torch.float32),
                    )
                if ex["abstain"] < 0.5 and ex["root_idx"] >= 0 and not ex.get("skip_root", False):
                    r_tgt = torch.tensor(ex["root_idx"], dtype=torch.long)
                    ep_tgt = torch.tensor(g.mem_tree_idx[ex["root_idx"]], dtype=torch.long)

                    # Differentiable adaptive-halting mixture across episode steps (trains halt_head cleanly)
                    if out.halt_logits and out.step_ep_logits and len(out.halt_logits) >= 2:
                        remain = torch.tensor(1.0)
                        ponder_loss = torch.tensor(0.0)
                        exp_steps = torch.tensor(0.0)
                        t_tot = len(out.halt_logits)
                        for ti in range(1, t_tot):
                            if ti < t_tot - 1:
                                h_p = torch.sigmoid(out.halt_logits[ti])
                                p_t = remain * h_p
                                remain = remain * (1.0 - h_p)
                            else:
                                p_t = remain
                            step_ep = F.cross_entropy(out.step_ep_logits[ti].unsqueeze(0), ep_tgt.unsqueeze(0))
                            ponder_loss = ponder_loss + p_t * step_ep
                            exp_steps = exp_steps + p_t * float(ti + 1)
                        loss = loss + 0.5 * ponder_loss + 0.015 * exp_steps

                    loss = loss + F.cross_entropy(out.root_logits.unsqueeze(0), r_tgt.unsqueeze(0))
                    if out.ep_logits is not None and len(out.ep_logits) > int(ep_tgt.item()):
                        loss = loss + 0.75 * F.cross_entropy(out.ep_logits.unsqueeze(0), ep_tgt.unsqueeze(0))
                    k_tgt = torch.from_numpy(ex["keep_tgt"])
                    km = torch.from_numpy(ex["keep_mask"])
                    if float(km.sum()) > 0:
                        bce_k = F.binary_cross_entropy_with_logits(out.keep_logits, k_tgt, reduction="none")
                        loss = loss + 0.75 * (bce_k * km).sum() / km.sum().clamp(min=1.0)
                if ex["abstain"] < 0.5 and out.synth_gate is not None:
                    stgt = torch.tensor(ex.get("synth_tgt", 0.0), dtype=torch.float32)
                    loss = loss + 0.4 * F.binary_cross_entropy_with_logits(
                        out.synth_gate,
                        stgt,
                        pos_weight=torch.tensor(3.0),
                    )
                    svid = int(ex.get("synth_vec_id", -1))
                    spid = int(ex.get("synth_pos_id", -1))
                    if want_svec and out.synth_vec is not None and svid >= 0:
                        g_v = vec_table[svid]
                        loss = loss + (1.0 - F.cosine_similarity(out.synth_vec.unsqueeze(0), g_v.unsqueeze(0)).squeeze())
                        if spid >= 0 and out.synth_pos_logits is not None:
                            loss = loss + 0.5 * F.cross_entropy(
                                out.synth_pos_logits.unsqueeze(0),
                                torch.tensor([spid], dtype=torch.long),
                            )
                batch_losses.append(loss)
                tot_loss += float(loss.item())
                n_steps += 1

            (torch.stack(batch_losses).mean()).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        sched.step()
        val_metrics = evaluate_examples(net, valid_ex, vec_table)
        score = val_metrics["rouge_l_all"] + 0.25 * val_metrics["neg_abstain_acc"]
        print(
            f"[ep {ep}/{args.epochs}] loss={tot_loss / max(1, n_steps):.4f} "
            f"({time.time() - t_ep:.1f}s) valid={json.dumps(val_metrics)}"
        )
        if score > best_score:
            best_score = score
            net.save(args.out)
            (Path(args.out).parent / "valid_best_metrics.json").write_text(json.dumps(val_metrics, indent=2))
            print(f"  -> saved new best checkpoint to {args.out}")


if __name__ == "__main__":
    main()
