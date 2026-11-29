"""Axis assembly for USVS v3:
- Block A: deterministic closed-class operators & morphology offsets
- Block B: WordNet taxonomy (`lex:`, `anc:`), domains (`attr:`), meronyms (`mero:`),
  causes/entailments (`cause:`, `ent:`), plus cross-POS `deriv:` inheritance
- Block D: antonym-safe disambiguated WordNet gloss property concepts (`prop:`)
- Block E: compact 32-dim orthogonal tie-breakers (`id:`) guaranteeing 100% unique vectors
"""

from __future__ import annotations

import itertools
import re
from collections import Counter, defaultdict, deque
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy import sparse

from .relations import SynsetGraph

_REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_LEXICON_DIR = _REPO_ROOT / "quantum_parser" / "lexicons"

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

_GLOSS_TOK_RE = re.compile(r"[a-z]+")
_N_TIE_AXES = 32
_TIE_TRIPLES: List[Tuple[int, int, int]] = list(itertools.combinations(range(_N_TIE_AXES), 3))
_TIE_SIGNS: List[Tuple[float, float, float]] = [
    (1.0 if (m & 1) else -1.0, 1.0 if (m & 2) else -1.0, 1.0 if (m & 4) else -1.0)
    for m in range(8)
]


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


def dedup_sparse_columns(X: sparse.csr_matrix, r_thresh: float = 0.94, max_cols: int = 8000) -> List[int]:
    """Keep representative columns, dropping columns with Pearson r > r_thresh to a broader column."""
    n_rows, n_cols = X.shape
    if n_cols == 0:
        return []
    Xc = X.tocsc()
    nnz_col = np.diff(Xc.indptr)
    live = np.where(nnz_col > 0)[0]
    if len(live) == 0:
        return []
    if len(live) > max_cols:
        # Keep broadest/most informative columns before pairwise Gram matrix
        top_idx = np.argsort(-nnz_col[live], kind="mergesort")[:max_cols]
        live = live[top_idx]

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


def _ic_scale(M: sparse.csr_matrix, n_syn: int) -> sparse.csr_matrix:
    if M.shape[1] == 0:
        return M
    df_col = np.asarray((M != 0).sum(axis=0)).ravel()
    ic = 1.0 - np.log(df_col + 1.0) / np.log(n_syn + 1.0)
    return M.multiply(ic).tocsr()


def _build_rel_block(
    n_syn: int,
    edges: np.ndarray,
    children: Dict[int, List[int]],
    prefix: str,
    all_ss: Sequence,
    *,
    min_df: int = 2,
    dedup_r: float = 0.94,
    inherit_hops: int = 0,
    inherit_decay: float = 0.55,
    base_weight: float = 0.65,
    anchor_target: bool = False,
) -> Tuple[sparse.csr_matrix, List[str]]:
    if len(edges) == 0:
        return sparse.csr_matrix((n_syn, 0), dtype=np.float64), []

    weights: Dict[int, Dict[int, float]] = defaultdict(dict)
    for src, target in edges:
        si, ti = int(src), int(target)
        weights[si][ti] = base_weight
        if anchor_target:
            weights[ti][ti] = max(weights[ti].get(ti, 0.0), base_weight)
        if inherit_hops > 0:
            q = deque([(si, 0)])
            seen = {si}
            while q:
                u, dist = q.popleft()
                if dist >= inherit_hops:
                    continue
                for ch in children[u]:
                    wv = base_weight * (inherit_decay ** (dist + 1))
                    if wv > weights[ch].get(ti, 0.0):
                        weights[ch][ti] = wv
                    if ch not in seen:
                        seen.add(ch)
                        q.append((ch, dist + 1))

    df = Counter(t for d in weights.values() for t in d)
    cand = sorted(t for t, c in df.items() if c >= min_df)
    if not cand:
        return sparse.csr_matrix((n_syn, 0), dtype=np.float64), []
    pos = {t: k for k, t in enumerate(cand)}
    r_idx, c_idx, vals = [], [], []
    for i, d in weights.items():
        for t, v in d.items():
            k = pos.get(t)
            if k is not None:
                r_idx.append(i)
                c_idx.append(k)
                vals.append(v)
    M = sparse.csr_matrix((vals, (r_idx, c_idx)), shape=(n_syn, len(cand)), dtype=np.float64)
    keep = dedup_sparse_columns(M, r_thresh=dedup_r)
    M = _ic_scale(M[:, keep].tocsr(), n_syn)
    ax_names = [f"{prefix}{all_ss[cand[k]].name()}" for k in keep]
    return M, ax_names


def build_block_b(
    graph: SynsetGraph,
    *,
    hyp_train_mask: Optional[np.ndarray] = None,
    min_anc_df: int = 8,
    max_anc_frac: float = 0.5,
    dedup_r: float = 0.94,
    min_dom_df: int = 2,
    domain_decay: float = 0.7,
    max_domain_hops: int = 3,
    ic_weight_anc: bool = True,
    deriv_tax_decay: float = 0.65,
) -> Tuple[sparse.csr_matrix, List[str], Dict[str, int]]:
    """Build Block B sparse matrix `[N, D_b]` over `lex:`, `anc:`, `attr:`, `mero:`, `cause:`, `ent:`."""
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
    keep_anc = dedup_sparse_columns(A_anc, r_thresh=dedup_r, max_cols=7000)
    kept_anc_ids = [cand_anc[k] for k in keep_anc]
    A_anc = A_anc[:, keep_anc].tocsr()
    if ic_weight_anc and A_anc.shape[1] > 0:
        A_anc = _ic_scale(A_anc, n_syn)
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

    # 4. Meronyms (`mero:*`), causes (`cause:*`), and entailments (`ent:*`)
    A_mero, mero_axes = _build_rel_block(
        n_syn, graph.edges.get("mero", np.zeros((0, 2), dtype=np.int64)),
        children, "mero:", all_ss, min_df=2, dedup_r=dedup_r, inherit_hops=2, inherit_decay=0.55, base_weight=0.55,
    )
    A_cause, cause_axes = _build_rel_block(
        n_syn, graph.edges.get("cause", np.zeros((0, 2), dtype=np.int64)),
        children, "cause:", all_ss, min_df=2, dedup_r=dedup_r, inherit_hops=0, base_weight=0.65, anchor_target=True,
    )
    A_ent, ent_axes = _build_rel_block(
        n_syn, graph.edges.get("ent", np.zeros((0, 2), dtype=np.int64)),
        children, "ent:", all_ss, min_df=2, dedup_r=dedup_r, inherit_hops=0, base_weight=0.60, anchor_target=True,
    )

    # 5. Cross-POS taxonomy projection across `deriv`/`pertainym` (`red.s.01` inherits `red.n.01` anc/dom)
    A_tax = sparse.hstack([A_anc, A_dom, A_mero, A_cause, A_ent], format="csr")
    deriv_edges = graph.edges.get("deriv", np.zeros((0, 2), dtype=np.int64))
    if deriv_tax_decay > 0 and len(deriv_edges) > 0 and A_tax.shape[1] > 0:
        d_deg: Dict[int, int] = Counter()
        for a, b in deriv_edges:
            d_deg[int(a)] += 1
            d_deg[int(b)] += 1
        dr, dc, dv = [], [], []
        for a, b in deriv_edges:
            ai, bi = int(a), int(b)
            dr.extend((ai, bi))
            dc.extend((bi, ai))
            dv.extend((deriv_tax_decay / max(1, d_deg[ai]), deriv_tax_decay / max(1, d_deg[bi])))
        D_deriv = sparse.csr_matrix((dv, (dr, dc)), shape=(n_syn, n_syn), dtype=np.float64)
        A_proj = (D_deriv @ A_tax).tocsr()
        # Antonym-safety on deriv projection: never project a shared taxonomy axis onto opposite antonym poles
        ant_edges = graph.edges.get("ant", np.zeros((0, 2), dtype=np.int64))
        if len(ant_edges) > 0:
            ant_opp_b: Dict[int, Set[int]] = defaultdict(set)
            for a, b in ant_edges:
                ant_opp_b[int(a)].add(int(b))
                ant_opp_b[int(b)].add(int(a))
            A_proj_lil = A_proj.tolil()
            A_tax_csr = A_tax.tocsr()
            for u, opps in ant_opp_b.items():
                u_cols = set(A_proj_lil.rows[u])
                if not u_cols:
                    continue
                for v in opps:
                    v_cols = set(A_proj_lil.rows[v]) | set(A_tax_csr.indices[A_tax_csr.indptr[v]:A_tax_csr.indptr[v + 1]])
                    for c in (u_cols & v_cols):
                        if c in A_proj_lil.rows[u]:
                            idx_u = A_proj_lil.rows[u].index(c)
                            A_proj_lil.rows[u].pop(idx_u)
                            A_proj_lil.data[u].pop(idx_u)
            A_proj = A_proj_lil.tocsr()
        A_tax = A_tax.maximum(A_proj).tocsr()

    M_b = sparse.hstack([A_lex, A_tax], format="csr")
    axes_b = lex_axes + anc_axes + dom_axes + mero_axes + cause_axes + ent_axes
    counts = {
        "lex": len(lex_axes),
        "anc": len(anc_axes),
        "anc_raw": len(cand_anc),
        "attr_domain": len(dom_axes),
        "attr_domain_raw": len(cand_dom),
        "mero": len(mero_axes),
        "cause": len(cause_axes),
        "ent": len(ent_axes),
    }
    return M_b, axes_b, counts


def build_block_d(
    graph: SynsetGraph,
    M_c: Optional[sparse.csr_matrix] = None,
    lexicons: Sequence[Dict] = (),
    *,
    min_prop_df: int = 4,
    max_prop_cols: int = 5000,
    dedup_r: float = 0.94,
    prop_weight: float = 0.70,
    self_prop_weight: float = 1.40,
    gloss_scale_weight: float = 0.35,
) -> Tuple[sparse.csr_matrix, Optional[sparse.csr_matrix], List[str], Dict[str, int]]:
    """Build Block D antonym-safe POS-disambiguated gloss property concepts (`prop:*`).

    Uses the deterministic closed-class tagger and lexicons (no English word lists)
    to tag WordNet definitions, flip polarity under ``NOT`` scopes, resolve each modifier
    to its POS-matched WordNet synset, optionally project gloss-adjective ``Block C``
    scales onto non-antonym nouns/verbs, and strip properties shared across antonyms.
    """
    from ..input_encoder import ParserInputEncoder
    from ..structure import PARSE_LABELS
    from ..tokenizer import SimpleTokenizer
    from ..wordnet import _wn

    wn = _wn()
    all_ss = graph.all_ss
    n_syn = len(all_ss)
    tagger = ParserInputEncoder(SimpleTokenizer.build([], extra_tokens=list(PARSE_LABELS)), lang="en")

    closed_words: Set[str] = set()
    not_words: Set[str] = set()
    for lex in lexicons:
        for w, entry in lex.get("entries", {}).items():
            wl = w.lower()
            closed_words.add(wl)
            if any("NOT" in r.get("dims", {}) for r in entry.get("readings", ())):
                not_words.add(wl)

    upos_to_wn = {"NOUN": ("n",), "VERB": ("v",), "ADJ": ("a", "s"), "ADV": ("r",)}
    skip_upos = frozenset({"DET", "ADP", "CCONJ", "SCONJ", "AUX", "PRON", "PUNCT", "PART", "NUM", "SYM"})

    lem_to_sids: Dict[str, List[int]] = defaultdict(list)
    syn_pos: List[str] = [ss.pos() for ss in all_ss]
    syn_lex: List[str] = [ss.lexname() for ss in all_ss]
    syn_scores = np.array([sum(l.count() for l in ss.lemmas()) for ss in all_ss], dtype=np.int64)
    for i, ss in enumerate(all_ss):
        for lem in ss.lemmas():
            w = lem.name().lower()
            if "_" not in w:
                lem_to_sids[w].append(i)
    for w, lst in lem_to_sids.items():
        if len(lst) > 1:
            lst.sort(key=lambda idx: (-int(syn_scores[idx]), all_ss[idx].name()))

    deriv_nbrs: Dict[int, Set[int]] = defaultdict(set)
    for a, b in graph.edges.get("deriv", np.zeros((0, 2), dtype=np.int64)):
        deriv_nbrs[int(a)].add(int(b))
        deriv_nbrs[int(b)].add(int(a))

    @lru_cache(maxsize=120_000)
    def _morph_pos(tok: str, wn_pos_key: Tuple[str, ...]) -> str:
        if tok in lem_to_sids and any(syn_pos[j] in wn_pos_key for j in lem_to_sids[tok]):
            return tok
        for p in wn_pos_key:
            m = wn.morphy(tok, p)
            if m and m in lem_to_sids:
                return m
        if tok in lem_to_sids:
            return tok
        for p in ("n", "a", "v", "r"):
            m = wn.morphy(tok, p)
            if m and m in lem_to_sids:
                return m
        return tok

    raw_props: List[Dict[int, float]] = [{} for _ in range(n_syn)]
    prop_df: Counter = Counter()

    for i, ss in enumerate(all_ss):
        defn = ss.definition() or ""
        if not defn:
            continue
        clean_defn = " ".join(_GLOSS_TOK_RE.findall(defn.lower()))
        if not clean_defn:
            continue
        words = tagger._tag(clean_defn)
        neg_ttl = 0
        my_lex = syn_lex[i]
        for w_obj in words:
            tok = w_obj.text.lower()
            upos = w_obj.pos.name
            if tok in not_words:
                neg_ttl = 3
                continue
            if upos in skip_upos or len(tok) <= 2 or not tok.isalpha():
                continue
            wn_p = upos_to_wn.get(upos, ("n", "a", "s", "v", "r"))
            lem = _morph_pos(tok, wn_p)
            cands = lem_to_sids.get(lem)
            if not cands:
                if neg_ttl > 0:
                    neg_ttl -= 1
                continue

            pos_set = set(wn_p)
            best_j = -1
            best_sc = -1.0
            for rank, j in enumerate(cands[:8]):
                if j == i:
                    continue
                sc = 0.08 / (rank + 1)
                if syn_pos[j] in pos_set:
                    sc += 0.55
                if syn_lex[j] == my_lex:
                    sc += 0.15
                if j in deriv_nbrs[i]:
                    sc += 0.25
                if sc > best_sc:
                    best_sc = sc
                    best_j = j

            if best_j >= 0:
                val = -prop_weight if neg_ttl > 0 else prop_weight
                prev = raw_props[i].get(best_j)
                if prev is None or abs(val) > abs(prev):
                    raw_props[i][best_j] = val
                    prop_df[best_j] += 1
            if neg_ttl > 0:
                neg_ttl -= 1

    cand_props = [p for p, cnt in prop_df.most_common(max_prop_cols) if cnt >= min_prop_df]
    cand_props.sort()
    if not cand_props:
        return sparse.csr_matrix((n_syn, 0), dtype=np.float64), M_c, [], {"prop": 0, "prop_raw": 0}

    p_pos = {p: k for k, p in enumerate(cand_props)}
    for p in cand_props:
        raw_props[p][p] = self_prop_weight

    # Antonym safety guard: strip shared gloss properties between opposite antonym poles
    ant_edges = graph.edges.get("ant", np.zeros((0, 2), dtype=np.int64))
    ant_opp: Dict[int, Set[int]] = defaultdict(set)
    for a, b in ant_edges:
        ant_opp[int(a)].add(int(b))
        ant_opp[int(b)].add(int(a))
    sim_nbrs: Dict[int, Set[int]] = defaultdict(set)
    for a, b in graph.edges.get("similar", np.zeros((0, 2), dtype=np.int64)):
        sim_nbrs[int(a)].add(int(b))
        sim_nbrs[int(b)].add(int(a))

    for u, opps in ant_opp.items():
        if not raw_props[u]:
            continue
        opp_pool = set(opps)
        for v in opps:
            opp_pool |= sim_nbrs[v]
        shared_bad = set()
        for v in opp_pool:
            for k, val_u in raw_props[u].items():
                if k in raw_props[v] and val_u * raw_props[v][k] > 0:
                    shared_bad.add(k)
        for k in shared_bad:
            raw_props[u].pop(k, None)
            for v in opp_pool:
                raw_props[v].pop(k, None)

    # Project gloss-adjective signed Block C scales onto non-antonym nouns/verbs cleanly
    M_c_out = M_c
    if M_c is not None and M_c.shape[1] > 0 and gloss_scale_weight > 0:
        M_c_csr = M_c.tocsr()
        c_nnz = np.diff(M_c_csr.indptr)
        has_ant = set(ant_opp.keys())
        gr, gc, gv = [], [], []
        for i in range(n_syn):
            if c_nnz[i] > 0 or i in has_ant or not raw_props[i]:
                continue
            acc: Dict[int, float] = {}
            for p_syn, pv in raw_props[i].items():
                if p_syn == i or c_nnz[p_syn] == 0:
                    continue
                lo, hi = int(M_c_csr.indptr[p_syn]), int(M_c_csr.indptr[p_syn + 1])
                for sc_col, sc_val in zip(M_c_csr.indices[lo:hi], M_c_csr.data[lo:hi]):
                    contrib = float(sc_val) * (gloss_scale_weight if pv > 0 else -gloss_scale_weight)
                    col_i = int(sc_col)
                    if abs(contrib) > abs(acc.get(col_i, 0.0)):
                        acc[col_i] = float(np.clip(contrib, -0.5, 0.5))
            for col_i, cv in acc.items():
                gr.append(i)
                gc.append(col_i)
                gv.append(cv)
        if gr:
            M_c_add = sparse.csr_matrix((gv, (gr, gc)), shape=M_c_csr.shape, dtype=np.float64)
            M_c_out = (M_c_csr + M_c_add).tocsr()

    rows, cols, vals = [], [], []
    for i, d in enumerate(raw_props):
        for p, v in d.items():
            k = p_pos.get(p)
            if k is not None and abs(v) > 1e-8:
                rows.append(i)
                cols.append(k)
                vals.append(v)

    M_d = sparse.csr_matrix((vals, (rows, cols)), shape=(n_syn, len(cand_props)), dtype=np.float64)
    keep = dedup_sparse_columns(M_d, r_thresh=dedup_r, max_cols=max_prop_cols)
    M_d = _ic_scale(M_d[:, keep].tocsr(), n_syn)
    # Restore strong self-anchor (1.0) on each kept property's defining synset so compositional queries align cleanly
    M_d_lil = M_d.tolil()
    for col_k, orig_idx in enumerate(keep):
        syn_p = cand_props[orig_idx]
        if syn_p not in ant_opp:
            M_d_lil[syn_p, col_k] = max(float(M_d_lil[syn_p, col_k]), 1.0)
    M_d = M_d_lil.tocsr()
    prop_axes = [f"prop:{all_ss[cand_props[k]].name()}" for k in keep]
    return M_d, M_c_out, prop_axes, {"prop": len(prop_axes), "prop_raw": len(cand_props)}


def append_unique_tiebreakers(
    M: sparse.csr_matrix,
    eps: float = 0.06,
) -> Tuple[sparse.csr_matrix, List[str], Dict[str, int]]:
    """Ensure 100% of rows in ``M`` are distinct via compact orthogonal ``id:`` tie-breakers."""
    M = M.tocsr()
    n_syn = M.shape[0]
    buckets: Dict[Tuple[tuple, tuple], List[int]] = defaultdict(list)
    for i in range(n_syn):
        a, b = int(M.indptr[i]), int(M.indptr[i + 1])
        sig = (
            tuple(int(x) for x in M.indices[a:b]),
            tuple(round(float(v), 4) for v in M.data[a:b]),
        )
        buckets[sig].append(i)

    coll_groups = [idxs for idxs in buckets.values() if len(idxs) > 1]
    if not coll_groups:
        return M, [], {"colliding_before": 0, "tie_axes": 0}

    rows, cols, vals = [], [], []
    n_colliding = 0
    for grp in coll_groups:
        n_colliding += len(grp)
        for rank, syn_i in enumerate(grp):
            t_idx = rank // 8
            s_idx = rank % 8
            if t_idx >= len(_TIE_TRIPLES):
                raise RuntimeError("Collision bucket exceeds deterministic tie-breaker capacity")
            tri = _TIE_TRIPLES[t_idx]
            sgns = _TIE_SIGNS[s_idx]
            for ax_i, sgn in zip(tri, sgns):
                rows.append(syn_i)
                cols.append(ax_i)
                vals.append(eps * sgn)

    M_e = sparse.csr_matrix((vals, (rows, cols)), shape=(n_syn, _N_TIE_AXES), dtype=np.float64)
    M_out = sparse.hstack([M, M_e], format="csr")
    tie_axes = [f"id:{k}" for k in range(_N_TIE_AXES)]
    return M_out, tie_axes, {"colliding_before": n_colliding, "tie_axes": len(tie_axes)}
