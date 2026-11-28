"""Axis assembly for USVS v2: Block A (operators) and Block B (taxonomic/domain)."""

from __future__ import annotations

import json
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy import sparse

from .relations import SynsetGraph

_REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_LEXICON_DIR = _REPO_ROOT / "quantum_parser" / "lexicons"

# Pure grammatical subtype -> Block A operator-axis offsets for surface forms.
# Keyed strictly on parser `SubType` enum names and Block A axis names (no English words).
MORPHOLOGY_SUBTYPE_DIMS: Dict[str, Dict[str, float]] = {
    "PAST": {"BEFORE": 1.0},
    "PAST_PARTICIPLE": {"BEFORE": 1.0},
    "PRESENT_3SG": {"NOW": 0.5},
    "THIRD_PERSON": {"NOW": 0.5},
    "PARTICIPLE": {"NOW": 0.5},
    "SINGULAR": {"ONE": 0.25},
    "PLURAL": {"MUCH_MANY": 0.5},
    "COMPARATIVE": {"MORE": 0.5},
    "SUPERLATIVE": {"MORE": 1.0},
}


def operator_axes(
    ext_axes: Sequence[Dict[str, str]] = (),
    lexicons: Sequence[Dict] = (),
) -> List[str]:
    """Collect the deterministic Block A closed-class operator axis names from data."""
    names: List[str] = []
    seen: Set[str] = set()
    for ax in ext_axes:
        nm = ax["name"]
        if nm not in seen:
            names.append(nm)
            seen.add(nm)
    extra: Set[str] = set()
    for lex in lexicons:
        for entry in lex.get("entries", {}).values():
            for reading in entry.get("readings", ()):
                for axis in reading.get("dims", {}):
                    if axis not in seen:
                        extra.add(axis)
    return names + sorted(extra)


def morphology_dims_for(subtypes: Iterable[str]) -> Dict[str, float]:
    """Return the combined Block A axis offsets for grammatical morphology subtypes."""
    out: Dict[str, float] = {}
    for st in subtypes:
        for ax, val in MORPHOLOGY_SUBTYPE_DIMS.get(st, {}).items():
            if val > out.get(ax, 0.0):
                out[ax] = val
    return out


def dedup_sparse_columns(X: sparse.csr_matrix, r_thresh: float = 0.9) -> List[int]:
    """Keep representative columns, dropping columns with Pearson r > r_thresh to a broader column."""
    n_rows, n_cols = X.shape
    if n_cols == 0:
        return []
    Xc = X.tocsc()
    nnz_col = np.diff(Xc.indptr)
    live = np.where(nnz_col > 0)[0]
    if len(live) == 0:
        return []

    sums = np.asarray(Xc.sum(axis=0)).ravel()
    sq_sums = np.asarray(Xc.multiply(Xc).sum(axis=0)).ravel()
    means = sums / n_rows
    vars_n = np.maximum(sq_sums - n_rows * (means ** 2), 0.0)
    stds = np.sqrt(vars_n)

    order = live[np.argsort(-nnz_col[live], kind="mergesort")]
    X_sub = Xc[:, order]
    G = (X_sub.T @ X_sub).toarray()
    m_sub = means[order]
    s_sub = stds[order]

    kept: List[int] = []
    dropped = np.zeros(len(order), dtype=bool)
    for i in range(len(order)):
        if dropped[i] or s_sub[i] <= 1e-12:
            dropped[i] = True
            continue
        kept.append(int(order[i]))
        cov = G[i, i + 1:] - n_rows * m_sub[i] * m_sub[i + 1:]
        denom = s_sub[i] * s_sub[i + 1:]
        valid = denom > 1e-12
        r = np.zeros(len(order) - i - 1)
        r[valid] = cov[valid] / denom[valid]
        for rel in np.where(r > r_thresh)[0]:
            dropped[i + 1 + rel] = True
    kept.sort()
    return kept


def build_block_b(
    graph: SynsetGraph,
    *,
    hyp_train_mask: Optional[np.ndarray] = None,
    min_anc_df: int = 50,
    max_anc_frac: float = 0.5,
    dedup_r: float = 0.9,
    min_dom_df: int = 2,
    domain_decay: float = 0.7,
    max_domain_hops: int = 3,
    ic_weight_anc: bool = True,
) -> Tuple[sparse.csr_matrix, List[str], Dict[str, int]]:
    """Build Block B sparse matrix `[N, D_b]` over `lex:`, `anc:`, and `attr:` axes.

    Pass ``hyp_train_mask`` (boolean over ``graph.edges['hyp']`` where True = train) for
    M24 held-out evaluation; omit for full production builds.
    """
    all_ss = graph.all_ss
    n_syn = len(all_ss)
    sidx = graph.sidx
    hyp_all = graph.edges["hyp"]
    hyp_edges = hyp_all[hyp_train_mask] if hyp_train_mask is not None else hyp_all

    parents: Dict[int, List[int]] = defaultdict(list)
    children: Dict[int, List[int]] = defaultdict(list)
    for c, p in hyp_edges:
        ci, pi = int(c), int(p)
        parents[ci].append(pi)
        children[pi].append(ci)

    # 1. WordNet lexicographer categories (`lex:*`)
    lexnames = sorted({ss.lexname() for ss in all_ss})
    lex_idx = {lx: k for k, lx in enumerate(lexnames)}
    A_lex = sparse.csr_matrix(
        (np.ones(n_syn, dtype=np.float64), (np.arange(n_syn), [lex_idx[ss.lexname()] for ss in all_ss])),
        shape=(n_syn, len(lexnames)),
    )
    lex_axes = [f"lex:{lx}" for lx in lexnames]

    # 2. All-depth branch-deduplicated hypernym ancestors (`anc:*`)
    anc_sets: List[Set[int]] = [set() for _ in range(n_syn)]
    anc_df: Counter = Counter()
    for i in range(n_syn):
        seen: Set[int] = set()
        q = deque(parents[i])
        while q:
            p = q.popleft()
            if p not in seen:
                seen.add(p)
                for gp in parents[p]:
                    q.append(gp)
        anc_sets[i] = seen
        anc_df[i] += 1
        for a in seen:
            anc_df[a] += 1

    max_df = int(max_anc_frac * n_syn)
    cand_anc = sorted(
        a for a, df in anc_df.items()
        if min_anc_df <= df <= max_df and ((all_ss[a].pos() == "v") or all_ss[a].min_depth() >= 1)
    )
    cand_pos = {a: k for k, a in enumerate(cand_anc)}
    a_rows, a_cols, a_vals = [], [], []
    for i in range(n_syn):
        if i in cand_pos:
            a_rows.append(i)
            a_cols.append(cand_pos[i])
            a_vals.append(1.0)
        for a in anc_sets[i]:
            k = cand_pos.get(a)
            if k is not None:
                a_rows.append(i)
                a_cols.append(k)
                a_vals.append(1.0)
    A_anc = sparse.csr_matrix((a_vals, (a_rows, a_cols)), shape=(n_syn, len(cand_anc)), dtype=np.float64)
    keep_anc = dedup_sparse_columns(A_anc, r_thresh=dedup_r)
    kept_anc_ids = [cand_anc[k] for k in keep_anc]
    A_anc = A_anc[:, keep_anc].tocsr()
    if ic_weight_anc and A_anc.shape[1] > 0:
        df_col = np.asarray((A_anc != 0).sum(axis=0)).ravel()
        ic = 1.0 - np.log(df_col + 1.0) / np.log(n_syn + 1.0)
        A_anc = A_anc.multiply(ic).tocsr()
    anc_axes = [f"anc:{all_ss[a].name()}" for a in kept_anc_ids]

    # 3. Synset-canonical inherited domain markers (`attr:*`)
    dom_map: Dict[int, Set[int]] = defaultdict(set)
    for i, ss in enumerate(all_ss):
        for d in ss.topic_domains() + ss.region_domains() + ss.usage_domains():
            j = sidx.get(d.name())
            if j is not None:
                dom_map[i].add(j)
                dom_map[j].add(j)

    dom_weights: Dict[int, Dict[int, float]] = defaultdict(dict)
    for i, ds in dom_map.items():
        for d in ds:
            dom_weights[i][d] = 1.0
    for src, ds in dom_map.items():
        for d_ax in ds:
            q = deque([(src, 0)])
            seen = {src}
            while q:
                u, dist = q.popleft()
                if dist >= max_domain_hops:
                    continue
                for ch in children[u]:
                    w_val = domain_decay ** (dist + 1)
                    if w_val > dom_weights[ch].get(d_ax, 0.0):
                        dom_weights[ch][d_ax] = w_val
                    if ch not in seen:
                        seen.add(ch)
                        q.append((ch, dist + 1))

    dom_df = Counter(d for ddict in dom_weights.values() for d in ddict)
    cand_dom = sorted(d for d, df in dom_df.items() if df >= min_dom_df)
    dom_pos = {d: k for k, d in enumerate(cand_dom)}
    d_rows, d_cols, d_vals = [], [], []
    for i, ddict in dom_weights.items():
        for d, v in ddict.items():
            k = dom_pos.get(d)
            if k is not None:
                d_rows.append(i)
                d_cols.append(k)
                d_vals.append(v)
    A_dom = sparse.csr_matrix((d_vals, (d_rows, d_cols)), shape=(n_syn, len(cand_dom)), dtype=np.float64)
    keep_dom = dedup_sparse_columns(A_dom, r_thresh=dedup_r)
    kept_dom_ids = [cand_dom[k] for k in keep_dom]
    A_dom = A_dom[:, keep_dom].tocsr()

    dom_axes: List[str] = []
    seen_dom_names: Set[str] = set()
    for d in kept_dom_ids:
        base = f"attr:{all_ss[d].lemmas()[0].name().lower()}"
        nm = base if base not in seen_dom_names else f"attr:{all_ss[d].name()}"
        seen_dom_names.add(nm)
        dom_axes.append(nm)

    M_b = sparse.hstack([A_lex, A_anc, A_dom], format="csr")
    counts = {
        "lex": len(lex_axes),
        "anc": len(anc_axes),
        "anc_raw": len(cand_anc),
        "attr_domain": len(dom_axes),
        "attr_domain_raw": len(cand_dom),
    }
    return M_b, lex_axes + anc_axes + dom_axes, counts
