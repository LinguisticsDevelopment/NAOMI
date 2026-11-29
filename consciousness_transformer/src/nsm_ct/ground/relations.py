"""WordNet synset-graph extraction and tiered relation stores for USVS v2."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

ANTONYM_TIERS = ("direct", "satellite_head", "satellite_satellite")
DEFAULT_ANTONYM_TIERS = ("direct", "satellite_head")


@dataclass
class SynsetGraph:
    """Full WordNet synset graph with deterministic sorted synset indices."""

    all_ss: List
    sids: List[str]
    sidx: Dict[str, int]
    edges: Dict[str, np.ndarray]  # keys: hyp, similar, also, attr, ant


def extract_synset_graph(max_senses: Optional[int] = None) -> SynsetGraph:
    """Extract sorted WordNet synsets and typed relation arrays."""
    from ..wordnet import _wn

    wn = _wn()
    all_ss = sorted(wn.all_synsets(), key=lambda s: s.name())
    if max_senses is not None:
        all_ss = all_ss[:max_senses]
    sids = [s.name() for s in all_ss]
    sidx = {s: i for i, s in enumerate(sids)}

    edges = {k: set() for k in ("hyp", "similar", "also", "attr", "ant", "deriv", "mero", "cause", "ent")}
    for i, ss in enumerate(all_ss):
        for h in ss.hypernyms() + ss.instance_hypernyms():
            j = sidx.get(h.name())
            if j is not None and j != i:
                edges["hyp"].add((i, j))
        if ss.pos() == "s":
            for h in ss.similar_tos():
                j = sidx.get(h.name())
                if j is not None and j != i:
                    edges["similar"].add((i, j))
        for a in ss.also_sees():
            j = sidx.get(a.name())
            if j is not None and j != i:
                edges["also"].add((min(i, j), max(i, j)))
        if ss.pos() in ("a", "s"):
            for at in ss.attributes():
                j = sidx.get(at.name())
                if j is not None and j != i:
                    edges["attr"].add((i, j))
        for m in ss.part_meronyms() + ss.substance_meronyms() + ss.member_meronyms():
            j = sidx.get(m.name())
            if j is not None and j != i:
                edges["mero"].add((i, j))
        for c in ss.causes():
            j = sidx.get(c.name())
            if j is not None and j != i:
                edges["cause"].add((i, j))
        for e_ss in ss.entailments():
            j = sidx.get(e_ss.name())
            if j is not None and j != i:
                edges["ent"].add((i, j))
        for lem in ss.lemmas():
            for ant in lem.antonyms():
                j = sidx.get(ant.synset().name())
                if j is not None and j != i:
                    edges["ant"].add((min(i, j), max(i, j)))
            for d in lem.derivationally_related_forms() + lem.pertainyms():
                j = sidx.get(d.synset().name())
                if j is not None and j != i:
                    edges["deriv"].add((min(i, j), max(i, j)))

    arr_edges = {k: np.array(sorted(v), dtype=np.int64).reshape(-1, 2) for k, v in edges.items()}
    return SynsetGraph(all_ss=all_ss, sids=sids, sidx=sidx, edges=arr_edges)


def m24_edge_split(graph: SynsetGraph, test_frac: float = 0.2, seed: int = 0) -> Dict[str, np.ndarray]:
    """Deterministic boolean held-out test masks per relation type (M24 guard)."""
    rng = random.Random(seed)
    split: Dict[str, np.ndarray] = {}
    for k, arr in graph.edges.items():
        idx = list(range(len(arr)))
        rng.shuffle(idx)
        n_te = int(round(test_frac * len(arr)))
        te = set(idx[:n_te])
        split[k] = np.array([i in te for i in range(len(arr))], dtype=bool)
    return split


def extract_word_antonyms(graph: SynsetGraph) -> List[Tuple[str, str, str]]:
    """Tiered word-level antonym pairs (`direct | satellite_head | satellite_satellite`)."""
    best: Dict[Tuple[str, str], int] = {}

    def note(a: str, b: str, tier: int) -> None:
        al, bl = a.lower(), b.lower()
        if al == bl:
            return
        key = (al, bl) if al < bl else (bl, al)
        prev = best.get(key)
        if prev is None or tier < prev:
            best[key] = tier

    for ss in graph.all_ss:
        if ss.pos() == "s":
            continue
        for lem in ss.lemmas():
            w = lem.name()
            for ant in lem.antonyms():
                note(w, ant.name(), 0)
                if ss.pos() == "a":
                    for sat in ant.synset().similar_tos():
                        for sl in sat.lemmas():
                            note(w, sl.name(), 1)
                if ant.synset().pos() == "a":
                    for sat_w in ss.similar_tos():
                        for wl in sat_w.lemmas():
                            note(wl.name(), ant.name(), 1)
    # Include satellite-head direct links in tier 1 and satellite-satellite in tier 2
    for ss in graph.all_ss:
        if ss.pos() != "s":
            continue
        for head in ss.similar_tos():
            for lem in head.lemmas():
                for ant in lem.antonyms():
                    for sl in ss.lemmas():
                        note(sl.name(), ant.name(), 1)
                        if ant.synset().pos() == "a":
                            for sat2 in ant.synset().similar_tos():
                                for sl2 in sat2.lemmas():
                                    note(sl.name(), sl2.name(), 2)
    return sorted((a, b, ANTONYM_TIERS[t]) for (a, b), t in best.items())


def extract_word_genus(graph: SynsetGraph, max_synsets_per_word: int = 3) -> List[Tuple[str, str]]:
    """Directed `(hyponym_lemma, hypernym_head_lemma)` pairs from primary WordNet hypernyms."""
    pairs = set()
    seen_lemmas: Dict[str, int] = {}
    for ss in graph.all_ss:
        hyps = ss.hypernyms()
        if not hyps:
            continue
        head = hyps[0].lemmas()[0].name().lower()
        for lem in ss.lemmas():
            w = lem.name().lower()
            c = seen_lemmas.get(w, 0)
            if c < max_synsets_per_word and w != head:
                pairs.add((w, head))
                seen_lemmas[w] = c + 1
    return sorted(pairs)
