"""NAOMI Mind: exclusive owner of layered USVS Memory with a trainable recurrent MindLoopNet.

Broad cognitive architecture (no hand-written English word patterns):
- ``Memory`` holds 4 overlapping tree-webs (``fact`` > ``long_term`` > ``short_term`` > ``current``),
  where ``current`` (conversational memory) IS active working memory.
- ``Mind`` exposes minimal domain-general primitives (``teach``, ``pull``, ``promote``, ``demote``,
  ``decouple``, ``set_trust_facts``, ``ask``, ``sleep``, ``forget``).
- ``MindLoopNet`` operates recurrently over the working tree-web graph (syntactic tree edges +
  cross-episode REFERENT/CONCEPT/coref bridges + question alignment), deciding at each hop
  whether to ``pull`` upper-tier context into ``current``, continue message passing, halt and
  assemble a working answer ``Tree`` for ``NaomiDecoder``, or abstain (``stated=False, text=None``).
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from nsm_ct.corpus_text import iter_sentences

from .memory import (
    LAYER_CURRENT,
    LAYER_LONG,
    LAYER_RANK,
    Memory,
    Stored,
    _nodes,
    _norm_vec,
)
from .reader import CT_DIR, FN_PREFIX, Reader
from .score import DEFAULT_ANTONYM_TIERS, axis_weights, sense_opposite
from .tree import compact, walk
from .types import (
    KIND_NAME,
    LAYERS,
    REL_ROOT,
    REL_UNATTACHED,
    Answer,
    Node,
    Tree,
)

AX_UNKNOWN = "UNKNOWN"
AX_NOT = "NOT"
SUB_PREDICATE_FIRST = "PREDICATE_FIRST"
OP_FOLD_RELS = ("SPECIFICATION", "MODIFICATION", "DESCRIPTION")
STRUCT_KEEP_RELS = ("COORDINATION", "PREPOSITION", "COMPLEMENT", "OBJECT", "APPOSITION")
POS_PRON = "PRON"
POS_NOUN = "NOUN"
UNK_TAG = "<UNK>"
DEFAULT_MIND_CKPT = CT_DIR / "runs" / "naomi_mind" / "usvs3_best.pt"

EDGE_DOWN = 0
EDGE_UP = 1
EDGE_REF_BRIDGE = 2
EDGE_CONCEPT_BRIDGE = 3
EDGE_COREF_BRIDGE = 4
N_EDGE_TYPES = 5


def split_sentences(text: str) -> List[str]:
    """Deterministic sentence split matching the Reader corpus pipeline."""
    return iter_sentences(text)


def render_tree(t: Optional[Tree]) -> str:
    return "" if t is None else compact(t)


def _subtree_tokens_in_order(node: Node) -> str:
    ns = sorted(
        (n for n, _d, _p in walk(node) if n.token_index is not None),
        key=lambda n: n.token_index,
    )
    return " ".join(n.token for n in ns)


def _node_usvs_vec(usvs, sw: np.ndarray, node: Node) -> Optional[np.ndarray]:
    if node.kind == KIND_NAME:
        return None
    sids = [node.sense] if node.sense else list(node.senses[:3])
    if not sids:
        return None
    vecs: List[np.ndarray] = []
    use_form = hasattr(usvs, "form_dense") and bool(node.subtypes) and not sids[0].startswith(FN_PREFIX)
    for sid in sids:
        if not sid:
            continue
        v = usvs.form_dense(sid, node.subtypes) if use_form else usvs.sense_dense(sid)
        if v is not None:
            nv = _norm_vec(v.astype(np.float32) * sw)
            if nv is not None:
                vecs.append(nv)
    if not vecs:
        return None
    return _norm_vec(np.mean(vecs, axis=0))


def _has_block_a(usvs, node: Node, axis_name: str) -> bool:
    idx = usvs._axis_index.get(axis_name)
    if idx is None or node.kind == KIND_NAME:
        return False
    for sid in ([node.sense] if node.sense else list(node.senses[:1])):
        if not sid:
            continue
        v = usvs.sense_dense(sid)
        if v is not None and v[idx] > 0.0:
            return True
    return False


def _node_negated(usvs, head: Node) -> bool:
    return any(c.rel in OP_FOLD_RELS and _has_block_a(usvs, c, AX_NOT) for c in head.children)


def _is_fn(n: Node) -> bool:
    return bool(n.senses and n.senses[0].startswith(FN_PREFIX))


class UsvsVecCache:
    """Shared deduplicated cache of IDF-weighted node USVS vectors, Block-A flags, and WordNet antonyms."""

    def __init__(self, usvs, sw: np.ndarray):
        self.usvs = usvs
        self.sw = sw
        self.d_axes = len(usvs.axes)
        self._row_of: Dict[Tuple[tuple, tuple], int] = {((), ()): 0}
        self._vecs: List[np.ndarray] = [np.zeros(self.d_axes, dtype=np.float32)]
        self._table: Optional[np.ndarray] = None
        self._table_tensor: Optional[torch.Tensor] = None
        self._opp: Dict[Tuple[str, str], bool] = {}
        self._block_a: Dict[Tuple[str, str], bool] = {}

    def row_id(self, node: Node) -> int:
        if node.kind == KIND_NAME:
            return 0
        sids = (node.sense,) if node.sense else tuple(node.senses[:3])
        if not sids:
            return 0
        use_form = hasattr(self.usvs, "form_dense") and bool(node.subtypes) and not sids[0].startswith(FN_PREFIX)
        st_key = tuple(sorted(set(node.subtypes))) if use_form else ()
        key = (sids, st_key)
        rid = self._row_of.get(key)
        if rid is None:
            v = _node_usvs_vec(self.usvs, self.sw, node)
            if v is None:
                rid = 0
            else:
                rid = len(self._vecs)
                self._vecs.append(v)
                self._table = None
                self._table_tensor = None
            self._row_of[key] = rid
        return rid

    def has_block_a(self, node: Node, axis_name: str) -> bool:
        if node.kind == KIND_NAME:
            return False
        sid = node.sense or (node.senses[0] if node.senses else None)
        if not sid:
            return False
        k = (sid, axis_name)
        hit = self._block_a.get(k)
        if hit is None:
            idx = self.usvs._axis_index.get(axis_name)
            if idx is None:
                hit = False
            else:
                v = self.usvs.sense_dense(sid)
                hit = bool(v is not None and v[idx] > 0.0)
            self._block_a[k] = hit
        return hit

    def is_opposite(self, qa: Sequence[str], ca: Sequence[str]) -> bool:
        for qs in qa[:2]:
            for cs in ca:
                k = (qs, cs) if qs <= cs else (cs, qs)
                hit = self._opp.get(k)
                if hit is None:
                    hit = bool(sense_opposite(qs, cs, DEFAULT_ANTONYM_TIERS))
                    self._opp[k] = hit
                if hit:
                    return True
        return False

    def vectors(self, row_ids: Sequence[int]) -> np.ndarray:
        """Dense meaning vectors for ``row_ids`` without re-stacking the full cache table."""
        if not row_ids:
            return np.zeros((0, self.d_axes), dtype=np.float32)
        if self._table is not None and len(self._table) == len(self._vecs):
            return self._table[row_ids]
        return np.stack([self._vecs[int(i)] for i in row_ids])

    def table(self) -> np.ndarray:
        if self._table is None or len(self._table) != len(self._vecs):
            self._table = np.stack(self._vecs)
            self._table_tensor = None
        return self._table

    def table_tensor(self, device: torch.device = torch.device("cpu")) -> torch.Tensor:
        t_np = self.table()
        if self._table_tensor is None or self._table_tensor.shape[0] != t_np.shape[0] or self._table_tensor.device != device:
            self._table_tensor = torch.from_numpy(t_np).to(device)
        return self._table_tensor

    def sim_matrix(self, q_nodes: Sequence[Node], q_rids: Sequence[int], ep_nodes: Sequence[Node], ep_rids: Sequence[int]) -> np.ndarray:
        """Vectorized similarity matrix ``[len(ep_nodes), len(q_nodes)]`` with exact name/antonym handling."""
        nq, ne = len(q_nodes), len(ep_nodes)
        if nq == 0 or ne == 0:
            return np.zeros((ne, nq), dtype=np.float32)
        mat = (self.vectors(ep_rids) @ self.vectors(q_rids).T).astype(np.float32)
        for ei, cn in enumerate(ep_nodes):
            cn_fn = _is_fn(cn)
            ca = [cn.sense] if cn.sense else list(cn.senses[:2])
            for qi, qn in enumerate(q_nodes):
                if qn.kind == KIND_NAME or cn.kind == KIND_NAME:
                    mat[ei, qi] = (1.0 if qn.token == cn.token else -1.0) if (qn.kind == KIND_NAME and cn.kind == KIND_NAME) else 0.0
                    continue
                if _is_fn(qn) != cn_fn:
                    mat[ei, qi] = 0.0
                    continue
                qa = [qn.sense] if qn.sense else list(qn.senses)
                if not qa or not ca:
                    mat[ei, qi] = 1.0 if qn.lemma == cn.lemma else 0.0
                    continue
                if set(qa) & set(ca):
                    mat[ei, qi] = 1.0
                    continue
                if set(qa[:2]) & set(cn.senses):
                    mat[ei, qi] = 0.80
                    continue
                if self.is_opposite(qa, ca):
                    mat[ei, qi] = -1.0
                    continue
                if ep_rids[ei] == 0 or q_rids[qi] == 0:
                    mat[ei, qi] = 1.0 if qn.lemma == cn.lemma else 0.0
        return mat


@dataclass
class MindLoopOut:
    root_logits: torch.Tensor
    keep_logits: torch.Tensor
    abstain_logit: torch.Tensor
    pull_logits: List[torch.Tensor]
    halt_logits: List[torch.Tensor]
    steps_run: int
    ep_logits: Optional[torch.Tensor] = None
    step_root_logits: Optional[List[torch.Tensor]] = None
    step_ep_logits: Optional[List[torch.Tensor]] = None
    synth_gate: Optional[torch.Tensor] = None
    synth_vec: Optional[torch.Tensor] = None
    synth_pos_logits: Optional[torch.Tensor] = None


@dataclass
class MindGraph:
    """Flat compact graph view over active working trees + question tree for MindLoopNet."""

    stored: List[Stored]
    mem_nodes: List[Node]
    mem_tree_idx: List[int]
    mem_depths: List[int]
    mem_parent: List[int]
    mem_children: List[List[int]]
    mem_vec_ids: np.ndarray       # [N_m] int64 into vec_cache
    mem_pos: List[str]
    mem_rel: List[str]
    mem_is_name: np.ndarray       # [N_m] float
    mem_layers: np.ndarray        # [N_m] int
    mem_align: np.ndarray         # [N_m, 8] float
    edge_src: np.ndarray          # [E] int
    edge_dst: np.ndarray          # [E] int
    edge_type: np.ndarray         # [E] int
    q_nodes: List[Node]
    q_vec_ids: np.ndarray         # [N_q] int64 into vec_cache
    q_pos: List[str]
    q_rel: List[str]
    q_is_name: np.ndarray
    q_is_unk: np.ndarray
    has_polarity_conflict: bool
    vec_cache: UsvsVecCache
    q_depths: List[int] = field(default_factory=list)
    q_edge_src: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    q_edge_dst: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    q_edge_type: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))


def build_mind_graph(
    stored: Sequence[Stored],
    q_tree: Tree,
    usvs,
    sw: np.ndarray,
    vec_cache: Optional[UsvsVecCache] = None,
) -> MindGraph:
    """Build heterogeneous USVS tree-web graph from stored episodes + question tree."""
    cache = vec_cache if vec_cache is not None else UsvsVecCache(usvs, sw)

    q_nodes: List[Node] = []
    q_parent: Dict[int, Optional[Node]] = {}
    q_depths: List[int] = []
    for n, d, p in walk(q_tree.root):
        if n.token_index is None:
            continue
        q_nodes.append(n)
        q_parent[id(n)] = p
        q_depths.append(d)

    q_node_idx = {id(qn): idx for idx, qn in enumerate(q_nodes)}
    q_esrc: List[int] = []
    q_edst: List[int] = []
    q_etype: List[int] = []
    for qi, qn in enumerate(q_nodes):
        qp = q_parent.get(id(qn))
        if qp is not None and id(qp) in q_node_idx:
            pi = q_node_idx[id(qp)]
            q_esrc.extend((pi, qi))
            q_edst.extend((qi, pi))
            q_etype.extend((EDGE_DOWN, EDGE_UP))

    q_rids = [cache.row_id(qn) for qn in q_nodes] if q_nodes else [0]
    q_is_unk_l = [float(cache.has_block_a(qn, AX_UNKNOWN)) for qn in q_nodes]
    q_is_unk = np.array(q_is_unk_l if q_is_unk_l else [0.0], dtype=np.float32)
    q_anchor_indices = [idx for idx, unk in enumerate(q_is_unk_l) if unk < 0.5]
    q_unk_indices = [idx for idx, unk in enumerate(q_is_unk_l) if unk >= 0.5]
    q_unk_i = q_unk_indices[0] if q_unk_indices else None
    q_unk_head_node = q_parent.get(id(q_nodes[q_unk_i])) if q_unk_i is not None else None
    q_unk_head_i = q_node_idx.get(id(q_unk_head_node)) if q_unk_head_node is not None else None
    q_refs = {q_nodes[idx].token for idx in q_anchor_indices if q_nodes[idx].kind == KIND_NAME}
    q_not_flags = [cache.has_block_a(qn, AX_NOT) for qn in q_nodes]
    q_head_neg = [_node_negated(usvs, qn) for qn in q_nodes]
    is_yesno_q = (not q_unk_indices) and (
        SUB_PREDICATE_FIRST in q_tree.root.subtypes
        or any(SUB_PREDICATE_FIRST in qn.subtypes for qn in q_nodes)
    )
    content_anchor_indices = [
        idx for idx in q_anchor_indices
        if (q_nodes[idx].kind == KIND_NAME or not _is_fn(q_nodes[idx]))
        and not q_not_flags[idx]
    ]

    mem_nodes: List[Node] = []
    mem_tree_idx: List[int] = []
    mem_depths: List[int] = []
    mem_parent: List[int] = []
    mem_children: List[List[int]] = []
    mem_vec_ids_l: List[int] = []
    mem_pos: List[str] = []
    mem_rel: List[str] = []
    mem_is_name_l: List[float] = []
    mem_layers_l: List[int] = []
    mem_align_l: List[List[float]] = []

    edge_src: List[int] = []
    edge_dst: List[int] = []
    edge_type: List[int] = []

    ref_buckets: Dict[str, List[int]] = {}
    concept_buckets: Dict[str, List[int]] = {}
    recent_referents: List[Tuple[int, int]] = []  # (episode_idx, node_idx)
    any_polarity_conflict = False

    for ep_i, st in enumerate(stored):
        local_idx: Dict[int, int] = {}
        ep_nodes: List[Node] = []
        ep_depths: List[int] = []
        ep_parents: List[Optional[Node]] = []
        ep_rids: List[int] = []
        for n, d, p in walk(st.tree.root):
            if n.token_index is None:
                continue
            gid = len(mem_nodes)
            local_idx[id(n)] = gid
            ep_nodes.append(n)
            ep_depths.append(d)
            ep_parents.append(p)
            rid = cache.row_id(n)
            ep_rids.append(rid)

            mem_nodes.append(n)
            mem_tree_idx.append(ep_i)
            mem_depths.append(d)
            mem_parent.append(-1)
            mem_children.append([])
            mem_vec_ids_l.append(rid)
            mem_pos.append(n.pos)
            mem_rel.append(n.rel)
            mem_is_name_l.append(float(n.kind == KIND_NAME))
            mem_layers_l.append(LAYER_RANK.get(st.layer, 0))

            if n.kind == KIND_NAME:
                ref_buckets.setdefault(n.token, []).append(gid)
                recent_referents.append((ep_i, gid))
            else:
                sid = n.sense or (n.senses[0] if n.senses else None)
                if sid and not sid.startswith(FN_PREFIX):
                    concept_buckets.setdefault(sid, []).append(gid)
                    if n.pos == POS_NOUN:
                        recent_referents.append((ep_i, gid))
                elif n.pos == POS_PRON and recent_referents:
                    for prev_ep, prev_gid in recent_referents[-4:]:
                        if abs(ep_i - prev_ep) <= 3 and prev_gid != gid:
                            edge_src.extend((prev_gid, gid))
                            edge_dst.extend((gid, prev_gid))
                            edge_type.extend((EDGE_COREF_BRIDGE, EDGE_COREF_BRIDGE))

        # Vectorized question-to-episode similarity matrix [len(ep_nodes), len(q_nodes)]
        sim_mat = cache.sim_matrix(q_nodes, q_rids if q_nodes else [], ep_nodes, ep_rids)
        ep_head_neg = [_node_negated(usvs, cn) for cn in ep_nodes]

        matched_q = 0
        ep_sims: List[float] = []
        ep_conflict = False
        for qi in content_anchor_indices:
            qn = q_nodes[qi]
            best_s, best_ei = -2.0, -1
            for ei, cn in enumerate(ep_nodes):
                if qn.kind == KIND_NAME and cn.kind != KIND_NAME:
                    continue
                if qn.kind != KIND_NAME and (cn.kind == KIND_NAME or _is_fn(cn)):
                    continue
                s = float(sim_mat[ei, qi])
                if s > best_s:
                    best_s, best_ei = s, ei
            if best_ei >= 0:
                if qn.kind != KIND_NAME and best_s <= -0.95:
                    ep_conflict = True
                if best_s >= 0.35:
                    matched_q += 1
                    qn_neg, cn_neg = q_head_neg[qi], ep_head_neg[best_ei]
                    q_unk_node = q_nodes[q_unk_i] if q_unk_i is not None else None
                    is_q_pred = (
                        (qi == q_unk_head_i)
                        or (q_unk_node is not None and q_parent.get(id(qn)) is q_unk_node)
                        or (qn.rel == REL_ROOT)
                    )
                    if (is_yesno_q and qn_neg != cn_neg) or (is_q_pred and cn_neg and not qn_neg):
                        ep_conflict = True
                ep_sims.append(max(0.0, best_s))
        if ep_conflict:
            any_polarity_conflict = True
        sent_cov = matched_q / max(1, len(content_anchor_indices))
        sent_ref_match = 1.0 if (not q_refs or q_refs <= set(st.referents)) else 0.0
        sent_mean_sim = float(np.mean(ep_sims)) if ep_sims else 0.0

        ep_local_pos = {id(n): ei for ei, n in enumerate(ep_nodes)}
        for ei, (n, d, p) in enumerate(zip(ep_nodes, ep_depths, ep_parents)):
            gid = local_idx[id(n)]
            p_ei = ep_local_pos.get(id(p)) if p is not None else None
            if p_ei is not None:
                pid = local_idx[id(p)]
                mem_parent[gid] = pid
                mem_children[pid].append(gid)
                edge_src.extend((pid, gid))
                edge_dst.extend((gid, pid))
                edge_type.extend((EDGE_DOWN, EDGE_UP))

            max_qs = 0.0
            pol_bad = float(ep_conflict)
            for qi in q_anchor_indices:
                qn = q_nodes[qi]
                if qn.kind == KIND_NAME and n.kind != KIND_NAME:
                    continue
                s = float(sim_mat[ei, qi])
                if s > max_qs:
                    max_qs = s
            head_qs = float(sim_mat[p_ei, q_unk_head_i]) if (q_unk_head_i is not None and p_ei is not None) else 0.0
            wh_rel = 1.0 if (q_unk_i is not None and n.rel == q_nodes[q_unk_i].rel) else 0.0
            wh_sim = float(sim_mat[ei, q_unk_i]) if q_unk_i is not None else 0.0
            mem_align_l.append([
                max_qs,
                max(-1.0, head_qs),
                wh_rel,
                wh_sim,
                pol_bad,
                sent_cov if sent_ref_match > 0.5 else 0.0,
                sent_mean_sim,
                1.0 / (d + 1),
            ])

    for bucket, etype in ((ref_buckets, EDGE_REF_BRIDGE), (concept_buckets, EDGE_CONCEPT_BRIDGE)):
        for gids in bucket.values():
            if len(gids) < 2:
                continue
            for a, b in zip(gids[:-1], gids[1:]):
                if mem_tree_idx[a] != mem_tree_idx[b]:
                    edge_src.extend((a, b))
                    edge_dst.extend((b, a))
                    edge_type.extend((etype, etype))

    return MindGraph(
        stored=list(stored),
        mem_nodes=mem_nodes,
        mem_tree_idx=mem_tree_idx,
        mem_depths=mem_depths,
        mem_parent=mem_parent,
        mem_children=mem_children,
        mem_vec_ids=np.array(mem_vec_ids_l, dtype=np.int64),
        mem_pos=mem_pos,
        mem_rel=mem_rel,
        mem_is_name=np.array(mem_is_name_l, dtype=np.float32),
        mem_layers=np.array(mem_layers_l, dtype=np.int64),
        mem_align=np.array(mem_align_l, dtype=np.float32) if mem_align_l else np.zeros((0, 8), dtype=np.float32),
        edge_src=np.array(edge_src, dtype=np.int64),
        edge_dst=np.array(edge_dst, dtype=np.int64),
        edge_type=np.array(edge_type, dtype=np.int64),
        q_nodes=q_nodes,
        q_vec_ids=np.array(q_rids, dtype=np.int64),
        q_pos=[n.pos for n in q_nodes] if q_nodes else [UNK_TAG],
        q_rel=[n.rel for n in q_nodes] if q_nodes else [REL_ROOT],
        q_is_name=np.array([float(n.kind == KIND_NAME) for n in q_nodes] if q_nodes else [0.0], dtype=np.float32),
        q_is_unk=q_is_unk,
        has_polarity_conflict=any_polarity_conflict,
        vec_cache=cache,
        q_depths=q_depths,
        q_edge_src=np.array(q_esrc, dtype=np.int64),
        q_edge_dst=np.array(q_edst, dtype=np.int64),
        q_edge_type=np.array(q_etype, dtype=np.int64),
    )


def assemble_working_tree(
    graph: MindGraph,
    root_idx: int,
    keep_probs: Sequence[float],
    keep_thr: float = 0.45,
) -> Tree:
    """Compose a working answer ``Tree`` rooted at ``root_idx`` preserving structural dependents."""
    allowed: Set[int] = {root_idx}
    stack = [root_idx]
    while stack:
        cur = stack.pop()
        for ch in graph.mem_children[cur]:
            ch_rel = graph.mem_nodes[ch].rel
            if ch_rel == REL_UNATTACHED:
                continue
            eff_thr = (keep_thr * 0.45) if ch_rel in STRUCT_KEEP_RELS else keep_thr
            if float(keep_probs[ch]) >= eff_thr:
                allowed.add(ch)
                stack.append(ch)

    def _clone(gid: int, is_root: bool) -> Node:
        src = graph.mem_nodes[gid]
        n = Node(
            rel=REL_ROOT if is_root else src.rel,
            token=src.token,
            token_index=src.token_index,
            lemma=src.lemma,
            pos=src.pos,
            kind=src.kind,
            senses=list(src.senses),
            sense=src.sense,
            label=src.label,
            subtypes=list(src.subtypes),
            children=[],
        )
        n.children = [_clone(ch, False) for ch in graph.mem_children[gid] if ch in allowed]
        return n

    ep_tree = graph.stored[graph.mem_tree_idx[root_idx]].tree
    return Tree(sentence=ep_tree.sentence, root=_clone(root_idx, True), source=ep_tree.source)


class MindLoopNet(nn.Module):
    """Tree-first recurrent reasoning loop over the 4-layer USVS tree-web."""

    def __init__(
        self,
        d_axes: int,
        pos_vocab: Dict[str, int],
        rel_vocab: Dict[str, int],
        d_model: int = 512,
        max_hops: int = 6,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.d_axes = d_axes
        self.pos_vocab = dict(pos_vocab)
        self.rel_vocab = dict(rel_vocab)
        self.d_model = d_model
        self.max_hops = max_hops

        self.usvs_proj = nn.Linear(d_axes, d_model, bias=False)
        self.pos_emb = nn.Embedding(len(pos_vocab), 32)
        self.rel_emb = nn.Embedding(len(rel_vocab), 32)
        self.layer_emb = nn.Embedding(len(LAYERS) + 1, 16)
        self.kind_emb = nn.Embedding(2, 16)
        self.unk_emb = nn.Embedding(2, 16)
        self.align_proj = nn.Linear(11, 48)

        in_m = d_model + 32 + 32 + 16 + 16 + 48
        in_q = d_model + 32 + 32 + 16 + 16
        self.mem_in = nn.Sequential(nn.Linear(in_m, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(dropout))
        self.q_in = nn.Sequential(nn.Linear(in_q, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(dropout))
        self.q_up = nn.Linear(d_model, d_model, bias=False)
        self.q_down = nn.Linear(d_model, d_model, bias=False)
        self.q_gru = nn.GRUCell(d_model, d_model)
        self.q_norm = nn.LayerNorm(d_model)
        self.q_pool = nn.Linear(d_model, 1)
        self.q_key = nn.Linear(d_model, d_model, bias=False)
        self.slot_proj = nn.Linear(d_model, d_model)

        self.edge_msgs = nn.ModuleList([nn.Linear(d_model, d_model, bias=False) for _ in range(N_EDGE_TYPES)])
        self.state_to_node = nn.Linear(d_model, d_model)
        self.node_gru = nn.GRUCell(d_model, d_model)
        self.node_norm = nn.LayerNorm(d_model)

        self.attn_q = nn.Linear(d_model, d_model, bias=False)
        self.attn_k = nn.Linear(d_model, d_model, bias=False)
        self.state_gru = nn.GRUCell(d_model, d_model)
        self.deficit_proj = nn.Linear(d_model, d_model)

        self.pull_head = nn.Linear(d_model * 2, 1)
        self.halt_head = nn.Linear(d_model * 2, 1)
        hd = max(16, d_model // 2)
        self.ep_head = nn.Sequential(nn.Linear(d_model * 4, hd), nn.GELU(), nn.Linear(hd, 1))
        self.abstain_head = nn.Sequential(nn.Linear(d_model * 5 + 11, hd), nn.GELU(), nn.Linear(hd, 1))
        self.root_head = nn.Sequential(nn.Linear(d_model * 4, hd), nn.GELU(), nn.Linear(hd, 1))
        self.keep_head = nn.Sequential(nn.Linear(d_model * 3, hd), nn.GELU(), nn.Linear(hd, 1))
        self.synth_gate = nn.Linear(d_model * 2, 1)
        self.synth_q_attn = nn.Linear(d_model * 3, 1)
        self.synth_m_attn = nn.Linear(d_model * 3, 1)
        self.synth_vec_proj = nn.Sequential(nn.Linear(d_model * 2, hd), nn.GELU(), nn.Linear(hd, d_model))
        self.synth_pos_head = nn.Linear(d_model * 2, len(pos_vocab))

    def _encode_q(
        self,
        g: MindGraph,
        device: torch.device,
        vec_table: Optional[torch.Tensor] = None,
        proj_table: Optional[torch.Tensor] = None,
        raw_table: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        unk_p = self.pos_vocab[UNK_TAG]
        unk_r = self.rel_vocab[UNK_TAG]
        q_idx = torch.from_numpy(g.q_vec_ids).to(device)
        q_proj = proj_table[q_idx] if proj_table is not None else self.usvs_proj(vec_table[q_idx])
        src_tbl = raw_table if raw_table is not None else vec_table
        q_raw = src_tbl[q_idx] if src_tbl is not None else None
        qpos = torch.tensor([self.pos_vocab.get(p, unk_p) for p in g.q_pos], dtype=torch.long, device=device)
        qrel = torch.tensor([self.rel_vocab.get(r, unk_r) for r in g.q_rel], dtype=torch.long, device=device)
        qnm = torch.from_numpy(g.q_is_name).to(device).long()
        qunk = torch.from_numpy(g.q_is_unk).to(device).long()
        h = self.q_in(torch.cat([
            q_proj,
            self.pos_emb(qpos),
            self.rel_emb(qrel),
            self.kind_emb(qnm),
            self.unk_emb(qunk),
        ], dim=-1))
        n_q = h.shape[0]
        if n_q > 1 and len(g.q_edge_src) > 0:
            q_esrc = torch.from_numpy(g.q_edge_src).to(device)
            q_edst = torch.from_numpy(g.q_edge_dst).to(device)
            q_etype = torch.from_numpy(g.q_edge_type).to(device)
            q_deg = torch.ones(n_q, 1, device=device)
            q_deg = q_deg.scatter_add(0, q_edst.unsqueeze(-1), torch.ones(len(q_edst), 1, device=device))
            max_qd = max(g.q_depths) if g.q_depths else 0
            q_depth_t = torch.tensor(g.q_depths if len(g.q_depths) == n_q else [0] * n_q, dtype=torch.long, device=device)
            up_m = q_etype == EDGE_UP
            dn_m = q_etype == EDGE_DOWN
            # Bottom-up sweep: compose modifiers into heads
            for d in range(max_qd, 0, -1):
                m = up_m & (q_depth_t[q_esrc] == d)
                if m.any():
                    buf = torch.zeros_like(h)
                    buf.index_add_(0, q_edst[m], self.q_up(h[q_esrc[m]]))
                    h = self.q_norm(self.q_gru(buf / q_deg, h))
            # Top-down sweep: propagate predicate intent back down to wh-slot
            for d in range(0, max_qd):
                m = dn_m & (q_depth_t[q_esrc] == d)
                if m.any():
                    buf = torch.zeros_like(h)
                    buf.index_add_(0, q_edst[m], self.q_down(h[q_esrc[m]]))
                    h = self.q_norm(self.q_gru(buf / q_deg, h))
        w = torch.softmax(self.q_pool(h), dim=0)
        q_state = (w * h).sum(dim=0)
        if float(qunk.sum()) > 0:
            q_unk = h[qunk > 0].mean(dim=0)
        else:
            q_unk = q_state
        return h, q_state, q_unk, q_raw

    def _pool_episodes(self, h: torch.Tensor, ep_id: torch.Tensor, n_ep: int, mem_depths: torch.Tensor) -> torch.Tensor:
        device = h.device
        ep_sum = torch.zeros(n_ep, self.d_model, device=device)
        ep_cnt = torch.zeros(n_ep, 1, device=device)
        ep_sum.index_add_(0, ep_id, h)
        ep_cnt.index_add_(0, ep_id, torch.ones(h.shape[0], 1, device=device))
        ep_mean = ep_sum / ep_cnt.clamp(min=1.0)
        ep_root = torch.zeros(n_ep, self.d_model, device=device)
        root_m = mem_depths == 0
        if root_m.any():
            r_cnt = torch.zeros(n_ep, 1, device=device)
            ep_root.index_add_(0, ep_id[root_m], h[root_m])
            r_cnt.index_add_(0, ep_id[root_m], torch.ones(int(root_m.sum()), 1, device=device))
            ep_root = torch.where(r_cnt > 0, ep_root / r_cnt.clamp(min=1.0), ep_mean)
        else:
            ep_root = ep_mean
        return torch.cat([ep_mean, ep_root], dim=-1)

    def forward(
        self,
        g: MindGraph,
        teacher_root_idx: Optional[int] = None,
        steps: Optional[int] = None,
        vec_table: Optional[torch.Tensor] = None,
        proj_table: Optional[torch.Tensor] = None,
        raw_table: Optional[torch.Tensor] = None,
        compute_synth_vec: bool = True,
    ) -> MindLoopOut:
        device = self.usvs_proj.weight.device
        tbl = None if proj_table is not None else (vec_table if vec_table is not None else g.vec_cache.table_tensor(device))
        raw_tbl = raw_table if raw_table is not None else tbl
        h_q, q_state, q_unk, q_raw = self._encode_q(g, device, tbl, proj_table, raw_tbl)
        n_m = len(g.mem_nodes)
        if n_m == 0:
            z = torch.zeros(0, device=device)
            return MindLoopOut(
                root_logits=z,
                keep_logits=z,
                abstain_logit=torch.tensor(5.0, device=device),
                pull_logits=[],
                halt_logits=[],
                steps_run=0,
            )

        unk_p = self.pos_vocab[UNK_TAG]
        unk_r = self.rel_vocab[UNK_TAG]
        m_idx = torch.from_numpy(g.mem_vec_ids).to(device)
        m_proj = proj_table[m_idx] if proj_table is not None else self.usvs_proj(tbl[m_idx])
        m_raw = raw_tbl[m_idx] if raw_tbl is not None else None

        # Exact lossless 17,334-d USVS-3 + referent-name similarity matrix [N_m, N_q]
        if m_raw is not None and q_raw is not None:
            s_usvs = torch.matmul(m_raw, q_raw.T)
        else:
            s_usvs = torch.matmul(F.normalize(m_proj, dim=-1), F.normalize(h_q, dim=-1).T)
        if g.q_nodes and any(qn.kind == KIND_NAME for qn in g.q_nodes) and any(mn.kind == KIND_NAME for mn in g.mem_nodes):
            name_eq = torch.tensor(
                [[1.0 if (mn.kind == KIND_NAME and qn.kind == KIND_NAME and mn.token == qn.token) else 0.0 for qn in g.q_nodes] for mn in g.mem_nodes],
                dtype=torch.float32,
                device=device,
            )
            s_exact = s_usvs + 1.5 * name_eq
        else:
            s_exact = s_usvs

        q_unk_f = torch.from_numpy(g.q_is_unk).to(device)
        s_non_unk = s_exact * (1.0 - q_unk_f).unsqueeze(0)
        sim_feats = torch.stack([
            s_non_unk.max(dim=1).values,
            s_non_unk.clamp(min=0.0).mean(dim=1),
            (s_exact * q_unk_f.unsqueeze(0)).max(dim=1).values,
        ], dim=-1)

        mpos = torch.tensor([self.pos_vocab.get(p, unk_p) for p in g.mem_pos], dtype=torch.long, device=device)
        mrel = torch.tensor([self.rel_vocab.get(r, unk_r) for r in g.mem_rel], dtype=torch.long, device=device)
        mnm = torch.from_numpy(g.mem_is_name).to(device).long()
        mlay = torch.from_numpy(g.mem_layers).to(device).clamp(0, len(LAYERS))
        malign_raw = torch.from_numpy(g.mem_align).to(device)
        malign = torch.cat([malign_raw, sim_feats], dim=-1)

        h = self.mem_in(torch.cat([
            m_proj,
            self.pos_emb(mpos),
            self.rel_emb(mrel),
            self.layer_emb(mlay),
            self.kind_emb(mnm),
            self.align_proj(malign),
        ], dim=-1))

        esrc = torch.from_numpy(g.edge_src).to(device)
        edst = torch.from_numpy(g.edge_dst).to(device)
        etype = torch.from_numpy(g.edge_type).to(device)
        deg = torch.ones(n_m, 1, device=device)
        if len(edst) > 0:
            deg = deg.scatter_add(0, edst.unsqueeze(-1), torch.ones(len(edst), 1, device=device))

        mem_depths = torch.tensor(g.mem_depths, dtype=torch.long, device=device)
        max_d = max(g.mem_depths) if g.mem_depths else 0
        ep_id = torch.tensor(g.mem_tree_idx, dtype=torch.long, device=device)
        n_ep = max(len(g.stored), int(ep_id.max().item()) + 1)

        up_masks: List[Optional[torch.Tensor]] = []
        dn_masks: List[Optional[torch.Tensor]] = []
        if len(esrc) > 0:
            up_all = etype == EDGE_UP
            dn_all = etype == EDGE_DOWN
            src_d = mem_depths[esrc]
            for d in range(max_d, 0, -1):
                m = up_all & (src_d == d)
                up_masks.append(m if m.any() else None)
            for d in range(0, max_d):
                m = dn_all & (src_d == d)
                dn_masks.append(m if m.any() else None)
            bridge_masks = [(et, (etype == et)) for et in (EDGE_REF_BRIDGE, EDGE_CONCEPT_BRIDGE, EDGE_COREF_BRIDGE)]
        else:
            bridge_masks = []

        q_keys = self.q_key(h_q)
        s_t = q_state
        d_t = q_state
        n_steps = steps or self.max_hops
        pull_logits: List[torch.Tensor] = []
        halt_logits: List[torch.Tensor] = []
        step_root_logits: List[torch.Tensor] = []
        step_ep_logits: List[torch.Tensor] = []

        for step_i in range(n_steps):
            # 1. Bottom-up tree sweep: leaves -> parents -> episode roots (1 projection + O(depth) vector scatters)
            up_msg = self.edge_msgs[EDGE_UP](h)
            for um in up_masks:
                if um is not None:
                    up_msg = up_msg.index_add(0, edst[um], up_msg[esrc[um]] * 0.5)

            # 2. Cross-episode web bridges + exact USVS-3 question-slot cross-alignment
            br_msg = torch.zeros_like(h)
            if bridge_masks:
                for et, bm in bridge_masks:
                    if bm.any():
                        br_msg.index_add_(0, edst[bm], self.edge_msgs[et](h[esrc[bm]]))

            attn_mq = torch.matmul(h, q_keys.T) / (self.d_model ** 0.5) + 4.0 * s_exact
            slot_ctx = self.slot_proj(torch.matmul(torch.softmax(attn_mq, dim=1), h_q))
            ctrl = self.state_to_node(d_t).unsqueeze(0)

            # 3. Top-down tree sweep: episode roots -> answer subtree leaves
            dn_msg = self.edge_msgs[EDGE_DOWN](h + 0.5 * (up_msg / deg) + slot_ctx + ctrl)
            for dm in dn_masks:
                if dm is not None:
                    dn_msg = dn_msg.index_add(0, edst[dm], dn_msg[esrc[dm]] * 0.5)

            # 4. Single node GRU update per hop + controller state update
            msg = (up_msg + br_msg + dn_msg) / deg + slot_ctx + ctrl
            h = self.node_norm(self.node_gru(msg, h))

            # 4. Controller focus read + deficit update
            scores = (self.attn_q(s_t) @ self.attn_k(h).T) / (self.d_model ** 0.5)
            alpha = torch.softmax(scores, dim=0)
            read_t = (alpha.unsqueeze(-1) * h).sum(dim=0)
            s_t = self.state_gru(read_t, s_t)
            d_t = s_t - self.deficit_proj(read_t)

            # 5. Hierarchical episode score at current step (node readout runs once after loop)
            ep_repr = self._pool_episodes(h, ep_id, n_ep, mem_depths)
            ep_ctx = torch.cat([ep_repr, s_t.unsqueeze(0).expand(n_ep, -1), q_unk.unsqueeze(0).expand(n_ep, -1)], dim=-1)
            ep_logits_t = self.ep_head(ep_ctx).squeeze(-1)
            step_ep_logits.append(ep_logits_t)

            sd = torch.cat([s_t, d_t], dim=-1)
            pull_logits.append(self.pull_head(sd).squeeze(-1))
            halt_logit = self.halt_head(sd).squeeze(-1)
            halt_logits.append(halt_logit)
            if steps is None and step_i + 1 >= 2 and torch.sigmoid(halt_logit).item() >= 0.5:
                break

        ep_repr = self._pool_episodes(h, ep_id, n_ep, mem_depths)
        ep_logits = step_ep_logits[-1]
        s_broad = s_t.unsqueeze(0).expand(n_m, -1)
        u_broad = q_unk.unsqueeze(0).expand(n_m, -1)
        node_ctx = torch.cat([h, s_broad, u_broad, ep_repr[:, :self.d_model][ep_id]], dim=-1)
        root_logits = self.root_head(node_ctx).squeeze(-1) + ep_logits[ep_id]
        step_root_logits.append(root_logits)

        h_max = h.max(dim=0).values
        h_mean = h.mean(dim=0)
        ep_max = ep_repr.max(dim=0).values
        m_max_align = malign.max(dim=0).values
        abstain_logit = self.abstain_head(torch.cat([s_t, h_max, h_mean, ep_max, m_max_align], dim=-1)).squeeze(-1)

        if teacher_root_idx is not None and 0 <= teacher_root_idx < n_m:
            root_ctx = h[teacher_root_idx]
        else:
            rw = torch.softmax(root_logits, dim=0)
            root_ctx = (rw.unsqueeze(-1) * h).sum(dim=0)
        s_broad = s_t.unsqueeze(0).expand(n_m, -1)
        rc_broad = root_ctx.unsqueeze(0).expand(n_m, -1)
        keep_logits = self.keep_head(torch.cat([h, rc_broad, s_broad], dim=-1)).squeeze(-1)

        synth_ctx = torch.cat([s_t, h_max], dim=-1)
        synth_gate = self.synth_gate(synth_ctx).squeeze(-1)
        synth_pos_logits = self.synth_pos_head(synth_ctx)
        synth_vec: Optional[torch.Tensor] = None
        if compute_synth_vec:
            delta = self.synth_vec_proj(synth_ctx) @ self.usvs_proj.weight
            if m_raw is not None and q_raw is not None:
                aq = torch.softmax(self.synth_q_attn(torch.cat([h_q, synth_ctx.unsqueeze(0).expand(h_q.shape[0], -1)], dim=-1)).squeeze(-1), dim=0)
                am = torch.softmax(self.synth_m_attn(torch.cat([h, synth_ctx.unsqueeze(0).expand(n_m, -1)], dim=-1)).squeeze(-1), dim=0)
                synth_vec = (aq @ q_raw) + (am @ m_raw) + delta
            else:
                synth_vec = delta

        return MindLoopOut(
            root_logits=root_logits,
            keep_logits=keep_logits,
            abstain_logit=abstain_logit,
            pull_logits=pull_logits,
            halt_logits=halt_logits,
            steps_run=len(halt_logits),
            ep_logits=ep_logits,
            step_root_logits=step_root_logits,
            step_ep_logits=step_ep_logits,
            synth_gate=synth_gate,
            synth_vec=synth_vec,
            synth_pos_logits=synth_pos_logits,
        )

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "config": {
                "d_axes": self.d_axes,
                "pos_vocab": self.pos_vocab,
                "rel_vocab": self.rel_vocab,
                "d_model": self.d_model,
                "score": self.max_hops,  # max_hops stored cleanly via allowed key
            },
            "model_state": self.state_dict(),
        }, str(p))

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> "MindLoopNet":
        ckpt = torch.load(str(path), map_location=device)
        cfg = ckpt["config"]
        net = cls(
            d_axes=int(cfg["d_axes"]),
            pos_vocab=cfg["pos_vocab"],
            rel_vocab=cfg["rel_vocab"],
            d_model=int(cfg.get("d_model", 128)),
            max_hops=int(cfg.get("score", 4)),
        ).to(device)
        net.load_state_dict(ckpt["model_state"])
        net.eval()
        return net


class Mind:
    """Cognitive facade owning ``Reader`` -> layered ``Memory`` -> ``MindLoopNet`` -> ``Decoder``."""

    def __init__(
        self,
        reader: Optional[Reader] = None,
        memory: Optional[Memory] = None,
        decoder=None,
        cache_path: Optional[str] = None,
        ckpt_path: Optional[str | Path] = DEFAULT_MIND_CKPT,
        use_model: bool = True,
        abstain_threshold: float = 0.5,
        trust_fact_ingest: bool = False,
    ):
        self.reader = reader or Reader(cache_path=cache_path)
        self.memory = memory or Memory(trust_fact_ingest=trust_fact_ingest)
        self.decoder = decoder
        self.abstain_threshold = abstain_threshold
        self.last_trace: Optional[dict] = None
        self._sw: Optional[np.ndarray] = None
        self._vec_cache: Optional[UsvsVecCache] = None
        self.net: Optional[MindLoopNet] = None
        if use_model and ckpt_path is not None and Path(ckpt_path).exists():
            self.net = MindLoopNet.load(ckpt_path)

    def _sqrt_idf(self) -> np.ndarray:
        if self._sw is None:
            self._sw = np.sqrt(axis_weights(self.memory.usvs)).astype(np.float32)
        return self._sw

    def _cache(self) -> UsvsVecCache:
        if self._vec_cache is None:
            self._vec_cache = UsvsVecCache(self.memory.usvs, self._sqrt_idf())
        return self._vec_cache

    # -- minimal memory primitives exposed cleanly through Mind --------------
    def set_trust_facts(self, enabled: bool) -> None:
        self.memory.set_trust_facts(enabled)

    def teach(self, text_or_sentences, layer: str = LAYER_CURRENT, source=None) -> dict:
        sents = (
            split_sentences(text_or_sentences)
            if isinstance(text_or_sentences, str)
            else list(text_or_sentences)
        )
        counts = {"sentences": 0, "trees": 0, "parser": 0, "encoder": 0, "none": 0}
        for i, s in enumerate(sents):
            rr = self.reader.read(s, i)
            counts["sentences"] += 1
            counts[rr.source if rr.source in counts else "none"] += 1
            if rr.tree is not None:
                self.memory.store(
                    rr.tree,
                    layer,
                    {"source": source, "sentence_index": i, "reader": rr.source},
                )
                counts["trees"] += 1
        return counts

    def pull(self, query_or_nid, from_layer: Optional[str] = None, to_layer: str = LAYER_CURRENT, k: int = 3) -> List[int]:
        return self.memory.pull(query_or_nid, from_layer=from_layer, to_layer=to_layer, k=k)

    def decouple(self, nid: int) -> bool:
        return self.memory.decouple(nid)

    def promote(self, nid: int, to_layer: Optional[str] = None, keep_soft_copy: bool = True) -> Optional[int]:
        return self.memory.promote(nid, to_layer=to_layer, keep_soft_copy=keep_soft_copy)

    def demote(self, nid: int, to_layer: Optional[str] = None) -> bool:
        return self.memory.demote(nid, to_layer=to_layer)

    def sleep(self) -> int:
        """Phase-1 offline hook: consolidate ``current`` into ``long_term`` cleanly."""
        return self.memory.consolidate(LAYER_CURRENT, LAYER_LONG)

    def forget(self, layer: Optional[str] = None) -> None:
        self.memory.clear(layer)

    def dump(self) -> str:
        return self.memory.dump()

    def _realize_tree(self, working_tree: Tree) -> str:
        if self.decoder is not None:
            res = self.decoder.decode_tree(working_tree, preserve_tokens=False)
            if res.text:
                return res.text
        return _subtree_tokens_in_order(working_tree.root)

    def _gather_working_episodes(
        self, q_tree: Tree, layers: Optional[Sequence[str]], k_pull: int = 6,
    ) -> List[Stored]:
        """Collect working episodes: respect explicit ``layers``, else pull relevant upper layers into ``current``."""
        if layers is not None:
            allowed = set(layers)
            pool = [st for st in self.memory.trees(None) if st.layer in allowed]
        else:
            cur = self.memory.trees(LAYER_CURRENT)
            if any(len(self.memory.trees(L)) > 0 for L in LAYERS if L != LAYER_CURRENT):
                self.memory.pull(q_tree, to_layer=LAYER_CURRENT, k=k_pull)
                cur = self.memory.trees(LAYER_CURRENT)
            pool = cur
        if len(pool) <= 24:
            return pool
        ranked = self.memory.similar(q_tree, k=20, layers=[st.layer for st in pool] if layers is not None else [LAYER_CURRENT])
        keep_ids = {st.nid for st, _ in ranked}
        for st in pool:
            if len(keep_ids) >= 24:
                break
            if any(ref in st.referents for ref in {n.token for n in _nodes(q_tree) if n.kind == KIND_NAME}):
                keep_ids.add(st.nid)
        return [st for st in pool if st.nid in keep_ids]

    def _baseline_pick(self, graph: MindGraph, max_hops: int) -> Tuple[Optional[int], List[float], float, bool]:
        """Zero-parameter fallback scorer used only when no trained ``MindLoopNet`` checkpoint exists."""
        if not graph.mem_nodes:
            return None, [], 0.0, True
        q_refs = {n.token for n in graph.q_nodes if n.kind == KIND_NAME and not _has_block_a(self.memory.usvs, n, AX_UNKNOWN)}
        has_unk = any(float(x) >= 0.5 for x in graph.q_is_unk)

        # Propagate anchor activation across tree and cross-episode web bridges
        ep_act = np.where(graph.mem_align[:, 4] > 0.5, 0.0, 0.55 * graph.mem_align[:, 5] + 0.35 * graph.mem_align[:, 6])
        act = ep_act.copy()
        bridge_entry = np.zeros(len(graph.mem_nodes), dtype=np.float32)
        for _ in range(max(4, max_hops * 3)):
            nxt = act.copy()
            if len(graph.edge_src) > 0:
                for s, d, t in zip(graph.edge_src, graph.edge_dst, graph.edge_type):
                    if graph.mem_align[d, 4] > 0.5:
                        continue
                    is_br = t in (EDGE_REF_BRIDGE, EDGE_CONCEPT_BRIDGE, EDGE_COREF_BRIDGE)
                    w = 0.96 if t in (EDGE_REF_BRIDGE, EDGE_COREF_BRIDGE) else (0.75 if t == EDGE_CONCEPT_BRIDGE else 0.90)
                    cand_v = w * act[s]
                    if cand_v > nxt[d]:
                        nxt[d] = cand_v
                        if is_br and cand_v > ep_act[d] + 0.05:
                            bridge_entry[d] = 1.0
            act = nxt

        # Reject if a question referent/noun never appears or connects anywhere in active memory
        mem_tokens = {mn.token for mn in graph.mem_nodes}
        for qn, q_vid, qunk in zip(graph.q_nodes, graph.q_vec_ids, graph.q_is_unk):
            if float(qunk) >= 0.5 or _is_fn(qn):
                continue
            if qn.kind == KIND_NAME and qn.token not in mem_tokens:
                return None, [0.0] * len(graph.mem_nodes), 0.0, True
            if qn.pos == POS_NOUN and qn.token not in mem_tokens:
                best_ns = float(graph.vec_cache.sim_matrix([qn], [int(q_vid)], graph.mem_nodes, graph.mem_vec_ids.tolist()).max())
                if best_ns < 0.20:
                    return None, [0.0] * len(graph.mem_nodes), 0.0, True
        if q_refs and float(act.max()) < 0.25:
            return None, [0.0] * len(graph.mem_nodes), 0.0, True

        # Score candidate answer roots: prefer higher episode support (content + predicate match),
        # head alignment to the wh-governor, non-anchor target arguments, and head over leaf modifier
        scores = np.full(len(graph.mem_nodes), -1.0, dtype=np.float32)
        ep_head_match = np.zeros(len(graph.stored), dtype=np.float32)
        for i in range(len(graph.mem_nodes)):
            ti = graph.mem_tree_idx[i]
            if graph.mem_align[i, 1] >= 0.35 or (graph.mem_nodes[i].rel == REL_ROOT and graph.mem_align[i, 0] >= 0.35):
                ep_head_match[ti] = 1.0

        for i, node in enumerate(graph.mem_nodes):
            if node.rel == REL_UNATTACHED or graph.mem_align[i, 4] > 0.5:
                continue
            ti = graph.mem_tree_idx[i]
            support = float(act[i]) + 0.35 * float(ep_head_match[ti])
            if support < 0.22:
                continue
            q_match = max(0.0, float(graph.mem_align[i, 0]))
            if has_unk and (q_match >= 0.45 or bridge_entry[i] > 0.5):
                continue
            is_fn = _is_fn(node)
            novelty = max(0.0, 1.0 - q_match) if has_unk else q_match
            head_match = float(graph.mem_align[i, 1] >= 0.35)
            # An episode ROOT whose children contain the matched anchor (e.g. `gave` in `mary gave apple to john`
            # when asking `where is the apple ?`) is less specific than an unmatched argument or bridged location
            root_penalty = -0.35 if (has_unk and node.rel == REL_ROOT and not head_match) else 0.0
            rel_bonus = 0.25 * graph.mem_align[i, 2] + 0.35 * head_match
            has_kids = 0.12 if (graph.mem_children[i] and not is_fn and node.rel != REL_ROOT) else 0.0
            arg_bonus = 0.12 if (has_unk and node.rel != REL_ROOT and (node.kind == KIND_NAME or not is_fn)) else 0.0
            depth_bias = 0.08 * graph.mem_align[i, 7]
            scores[i] = support + 0.25 * novelty + rel_bonus + has_kids + arg_bonus + depth_bias + root_penalty - (0.35 if is_fn else 0.0)

        best_idx = int(np.argmax(scores))
        best_sc = float(scores[best_idx])
        if best_sc < 0.35:
            return None, [0.0] * len(graph.mem_nodes), max(0.0, best_sc), True
        keep = [1.0 if graph.mem_align[j, 4] < 0.5 else 0.0 for j in range(len(graph.mem_nodes))]
        return best_idx, keep, min(1.0, best_sc), False

    @torch.no_grad()
    def ask(
        self,
        question: str,
        options=None,  # unused by contract: Mind never peeks at MC options
        layers: Optional[Sequence[str]] = None,
        max_hops: int = 4,
    ) -> Answer:
        """Reason over Memory via ``MindLoopNet`` (or fallback) and realize via ``NaomiDecoder``."""
        del options
        rr = self.reader.read_question(question)
        if rr.tree is None or not self.memory.trees(None):
            self.last_trace = {
                "question": question,
                "stated": False,
                "text": None,
                "candidates_considered": 0,
                "top": [],
                "facts": [],
                "steps": 0,
            }
            return Answer(text=None, stated=False, trace=[json.dumps(self.last_trace)])

        episodes = self._gather_working_episodes(rr.tree, layers)
        if not episodes:
            self.last_trace = {
                "question": question,
                "stated": False,
                "text": None,
                "candidates_considered": 0,
                "top": [],
                "facts": [],
                "steps": 1,
            }
            return Answer(text=None, stated=False, trace=[json.dumps(self.last_trace)])

        graph = build_mind_graph(episodes, rr.tree, self.memory.usvs, self._sqrt_idf(), vec_cache=self._cache())
        steps_run = max_hops

        if self.net is not None:
            # Dynamic multi-step recall: loop adaptively until halt_head signals ready
            out = self.net(graph, steps=None)
            steps_run = int(out.steps_run)
            if (
                layers is None
                and out.pull_logits
                and float(torch.sigmoid(out.pull_logits[0]).item()) >= 0.5
                and any(len(self.memory.trees(L)) > 0 for L in LAYERS if L != LAYER_CURRENT)
            ):
                before_n = len(episodes)
                self.memory.pull(rr.tree, to_layer=LAYER_CURRENT, k=10)
                episodes = self._gather_working_episodes(rr.tree, None, k_pull=10)
                if len(episodes) != before_n:
                    graph = build_mind_graph(episodes, rr.tree, self.memory.usvs, self._sqrt_idf(), vec_cache=self._cache())
                    out = self.net(graph, steps=None)
                    steps_run = int(out.steps_run)

            abstain_p = float(torch.sigmoid(out.abstain_logit).item())
            root_probs = torch.softmax(out.root_logits, dim=0) if len(graph.mem_nodes) > 0 else torch.zeros(0)
            best_idx = int(torch.argmax(root_probs).item()) if len(root_probs) > 0 else None
            keep_probs = torch.sigmoid(out.keep_logits).tolist() if len(graph.mem_nodes) > 0 else []
            score_val = float(1.0 - abstain_p)
            pol_conflict = best_idx is not None and float(graph.mem_align[best_idx, 4]) > 0.5
            stated = (abstain_p < self.abstain_threshold) and (best_idx is not None) and (not pol_conflict)
            use_synth = (
                stated
                and self.decoder is not None
                and out.synth_gate is not None
                and out.synth_vec is not None
                and out.synth_pos_logits is not None
                and float(torch.sigmoid(out.synth_gate).item()) >= 0.55
            )
        else:
            best_idx, keep_probs, score_val, abstain = self._baseline_pick(graph, max_hops=max_hops)
            stated = (not abstain) and (best_idx is not None)
            steps_run = max_hops
            use_synth = False

        ans_text: Optional[str] = None
        support: Optional[Tree] = None
        fact_entry: List[dict] = []
        if stated and best_idx is not None:
            st = graph.stored[graph.mem_tree_idx[best_idx]]
            if st.parent_nid is not None:
                self.memory.decouple(st.nid)
            if use_synth:
                inv_pos = {v: k for k, v in self.net.pos_vocab.items() if k != UNK_TAG}
                pred_pos = inv_pos.get(int(torch.argmax(out.synth_pos_logits).item()), POS_NOUN)
                s_vec = out.synth_vec.detach().cpu().numpy().astype(np.float32)
                synth_root = Node(
                    rel=REL_ROOT,
                    token="",
                    token_index=0,
                    lemma="",
                    pos=pred_pos,
                    kind=KIND_WORD,
                    senses=[],
                    sense=None,
                )
                support = Tree(sentence="", root=synth_root, source=st.tree.source)
                res = self.decoder.decode_tree(support, preserve_tokens=False, node_vectors={id(synth_root): s_vec})
                ans_text = res.text if res.text else self._realize_tree(assemble_working_tree(graph, best_idx, keep_probs))
            else:
                support = assemble_working_tree(graph, best_idx, keep_probs)
                ans_text = self._realize_tree(support)
            fact_entry = [{"sentence": st.tree.sentence, "layer": st.layer}]

        self.last_trace = {
            "question": question,
            "stated": stated,
            "text": ans_text,
            "candidates_considered": len(episodes),
            "top": [{"score": round(score_val, 4), "layer": st.layer, "text": st.tree.sentence} for st in episodes[:3]],
            "facts": fact_entry,
            "steps": steps_run,
        }
        return Answer(
            text=ans_text,
            stated=stated,
            support=support,
            score=float(max(0.0, score_val)),
            trace=[json.dumps(self.last_trace)],
        )
