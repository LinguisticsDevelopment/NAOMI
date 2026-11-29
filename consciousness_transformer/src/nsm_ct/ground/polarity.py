"""Block C: Signed WordNet bipolar scales with zero English cue words.

Constructs orthogonal signed scalar axes (`scale:*`) deterministically from WordNet:
1. Bipartite 2-coloring of connected antonym components.
2. Union-find merging of components sharing an `attribute` noun synset (aligned via
   `also_see` links across adjective clusters).
3. Deterministic pole orientation using SemCor lemma tag-count markedness
   (higher-frequency unmarked pole = +1.0, marked opposite = -1.0; zero English
   word lists).
4. 1-hop signed propagation over `similar_to` (`0.85`) and `also_see` (`0.50`).
"""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from scipy import sparse

from .relations import SynsetGraph


def build_block_c(
    graph: SynsetGraph,
    *,
    ant_train_mask: Optional[np.ndarray] = None,
    sim_train_mask: Optional[np.ndarray] = None,
    attr_train_mask: Optional[np.ndarray] = None,
    also_train_mask: Optional[np.ndarray] = None,
    deriv_train_mask: Optional[np.ndarray] = None,
    sim_decay: float = 0.85,
    also_decay: float = 0.50,
    deriv_decay: float = 0.65,
) -> Tuple[sparse.csr_matrix, List[str], Dict[str, int]]:
    """Build Block C signed bipolar CSR matrix `[N, D_c]` and axis names."""
    all_ss = graph.all_ss
    n_syn = len(all_ss)
    ant_edges = graph.edges["ant"][ant_train_mask] if ant_train_mask is not None else graph.edges["ant"]
    sim_edges = graph.edges["similar"][sim_train_mask] if sim_train_mask is not None else graph.edges["similar"]
    attr_edges = graph.edges["attr"][attr_train_mask] if attr_train_mask is not None else graph.edges["attr"]
    also_edges = graph.edges["also"][also_train_mask] if also_train_mask is not None else graph.edges["also"]
    deriv_arr = graph.edges.get("deriv", np.zeros((0, 2), dtype=np.int64))
    deriv_edges = deriv_arr[deriv_train_mask] if deriv_train_mask is not None else deriv_arr

    syn_count = np.array([sum(lem.count() for lem in ss.lemmas()) for ss in all_ss], dtype=np.int64)

    sim_adj: Dict[int, List[int]] = defaultdict(list)
    for sat, head in sim_edges:
        s_i, h_i = int(sat), int(head)
        sim_adj[h_i].append(s_i)
        sim_adj[s_i].append(h_i)

    also_adj: Dict[int, Set[int]] = defaultdict(set)
    for a, b in also_edges:
        ai, bi = int(a), int(b)
        also_adj[ai].add(bi)
        also_adj[bi].add(ai)

    deriv_adj: Dict[int, Set[int]] = defaultdict(set)
    for a, b in deriv_edges:
        ai, bi = int(a), int(b)
        deriv_adj[ai].add(bi)
        deriv_adj[bi].add(ai)

    cluster_count = syn_count.copy()
    for i in range(n_syn):
        if sim_adj[i]:
            cluster_count[i] += sum(int(syn_count[nb]) for nb in sim_adj[i])

    attr_of_adj: Dict[int, Set[int]] = defaultdict(set)
    for adj_i, noun_i in attr_edges:
        attr_of_adj[int(adj_i)].add(int(noun_i))

    # 1. Bipartite 2-coloring of WordNet antonym components
    ant_adj: Dict[int, Set[int]] = defaultdict(set)
    for a, b in ant_edges:
        ai, bi = int(a), int(b)
        ant_adj[ai].add(bi)
        ant_adj[bi].add(ai)

    visited: Set[int] = set()
    raw_comps: List[Tuple[Set[int], Set[int]]] = []
    for u0 in sorted(ant_adj):
        if u0 in visited:
            continue
        color = {u0: 0}
        q = deque([u0])
        visited.add(u0)
        while q:
            u = q.popleft()
            for v in sorted(ant_adj[u]):
                if v not in color:
                    color[v] = 1 - color[u]
                    visited.add(v)
                    q.append(v)
        P = {u for u, c in color.items() if c == 0}
        Q = {u for u, c in color.items() if c == 1}
        if P and Q:
            raw_comps.append((P, Q))

    def pole_score(S: Set[int]) -> Tuple[int, int, str]:
        return (
            sum(int(syn_count[u]) for u in S),
            sum(int(cluster_count[u]) for u in S),
            min(all_ss[u].name() for u in S),
        )

    # 2. Merge components sharing an attribute noun synset, aligned via `also_see`
    oriented = [
        [set(P), set(Q)] if pole_score(P) >= pole_score(Q) else [set(Q), set(P)]
        for P, Q in raw_comps
    ]
    comp_attrs: List[Set[int]] = []
    attr_to_comps: Dict[int, List[int]] = defaultdict(list)
    for idx, (P, Q) in enumerate(raw_comps):
        ats: Set[int] = set()
        for u in P | Q:
            ats |= attr_of_adj[u]
        comp_attrs.append(ats)
        for at in ats:
            attr_to_comps[at].append(idx)

    par = list(range(len(raw_comps)))

    def find(x: int) -> int:
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    for _at, cids in sorted(attr_to_comps.items()):
        cids_sorted = sorted(
            cids,
            key=lambda c: sum(int(syn_count[u]) for u in oriented[c][0] | oriented[c][1]),
            reverse=True,
        )
        r0 = find(cids_sorted[0])
        for c in cids_sorted[1:]:
            r1 = find(c)
            if r0 == r1:
                continue
            P0, Q0 = oriented[r0]
            P1, Q1 = oriented[r1]
            same_links = (
                sum(1 for x in P0 for y in P1 if y in also_adj[x])
                + sum(1 for x in Q0 for y in Q1 if y in also_adj[x])
            )
            opp_links = (
                sum(1 for x in P0 for y in Q1 if y in also_adj[x])
                + sum(1 for x in Q0 for y in P1 if y in also_adj[x])
            )
            if opp_links > same_links:
                P1, Q1 = Q1, P1
            oriented[r0][0] |= P1
            oriented[r0][1] |= Q1
            comp_attrs[r0] |= comp_attrs[r1]
            par[r1] = r0

    scales: List[Tuple[Set[int], Set[int], str]] = []
    seen_roots: Set[int] = set()
    used_names: Set[str] = set()
    for idx in range(len(raw_comps)):
        r = find(idx)
        if r in seen_roots:
            continue
        seen_roots.add(r)
        P, Q = oriented[r]
        if pole_score(P) < pole_score(Q):
            P, Q = Q, P
        if comp_attrs[r]:
            best_at = max(comp_attrs[r], key=lambda a: (int(syn_count[a]), all_ss[a].name()))
            nm = f"scale:attr:{all_ss[best_at].lemmas()[0].name().lower()}:{all_ss[best_at].name()}"
        else:
            p_top = max(P, key=lambda u: (int(syn_count[u]), int(cluster_count[u]), all_ss[u].name()))
            q_top = max(Q, key=lambda u: (int(syn_count[u]), int(cluster_count[u]), all_ss[u].name()))
            nm = f"scale:{all_ss[p_top].name()}/{all_ss[q_top].name()}"
        if nm in used_names:
            nm = f"{nm}#{len(scales)}"
        used_names.add(nm)
        scales.append((P, Q, nm))

    # 3. Propagate signed weights via `similar_to` and `also_see`
    rows, cols, vals = [], [], []
    covered: Set[int] = set()
    for k, (P, Q, _) in enumerate(scales):
        val_map: Dict[int, float] = {u: 1.0 for u in P}
        for u in Q:
            val_map[u] = -1.0

        if sim_decay > 0:
            sim_contrib: Dict[int, float] = defaultdict(float)
            for u in P:
                for nb in sim_adj[u]:
                    if nb not in val_map:
                        sim_contrib[nb] += sim_decay
            for u in Q:
                for nb in sim_adj[u]:
                    if nb not in val_map:
                        sim_contrib[nb] -= sim_decay
            for nb, v in sim_contrib.items():
                if abs(v) > 1e-6:
                    val_map[nb] = float(np.clip(v, -sim_decay, sim_decay))

        if also_decay > 0:
            also_contrib: Dict[int, float] = defaultdict(float)
            for u in P:
                for nb in also_adj[u]:
                    if nb not in val_map:
                        also_contrib[nb] += also_decay
            for u in Q:
                for nb in also_adj[u]:
                    if nb not in val_map:
                        also_contrib[nb] -= also_decay
            for nb, v in also_contrib.items():
                if abs(v) > 1e-6:
                    val_map[nb] = float(np.clip(v, -also_decay, also_decay))

        if deriv_decay > 0:
            deriv_contrib: Dict[int, float] = defaultdict(float)
            for u, base_v in list(val_map.items()):
                if abs(base_v) < 0.75:
                    continue
                for nb in deriv_adj[u]:
                    if nb not in val_map:
                        deriv_contrib[nb] += base_v * deriv_decay
            for nb, v in deriv_contrib.items():
                if abs(v) > 1e-6:
                    val_map[nb] = float(np.clip(v, -deriv_decay, deriv_decay))

        for syn_i, v in sorted(val_map.items()):
            rows.append(syn_i)
            cols.append(k)
            vals.append(v)
            covered.add(syn_i)

    M_c = sparse.csr_matrix((vals, (rows, cols)), shape=(n_syn, len(scales)), dtype=np.float64)
    scale_names = [nm for _, _, nm in scales]
    counts = {"scales": len(scale_names), "senses_with_scale": len(covered)}
    return M_c, scale_names, counts
