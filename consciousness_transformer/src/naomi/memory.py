"""NAOMI Memory: 4 overlapping USVS tree-webs owned exclusively by Mind.

Layers follow strict parent rank: ``fact`` > ``long_term`` > ``short_term`` > ``current``.
``current`` (conversational memory) doubles as active working memory:
- ``pull`` creates a downward soft copy (``parent_nid`` pointing upward) into a lower tier.
- ``decouple`` slips ``parent_nid`` before working-memory edits so upper tiers stay untouched.
- ``promote`` moves canonical ownership upward and optionally retains a lower-tier soft copy.
- ``demote`` / ``clear`` drops or pushes down lower records without touching parent tiers above.
- Writes/promotions into ``fact`` require ``trust_fact_ingest=True``.
"""

from __future__ import annotations

import copy
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from .reader import FN_PREFIX, _sense_space
from .score import axis_weights
from .tree import compact, walk
from .types import KIND_NAME, LAYERS, REL_ROOT, Node, Tree

LAYER_CURRENT, LAYER_SHORT, LAYER_LONG, LAYER_FACT = LAYERS
LAYER_RANK: Dict[str, int] = {name: i for i, name in enumerate(LAYERS)}

WEB_REFERENT = "REFERENT"
WEB_CONCEPT = "CONCEPT"
WEB_OPERATOR = "OPERATOR"

RULE_NONE = "no_candidates"
RULE_REUSE = "reuse_lemma_sense"
RULE_SAME = "same_synset_in_layer"
RULE_USVS = "usvs"
RULE_HYP = "hypernym_hyponym_neighbour"
RULE_FIRST = "first_candidate"


def _wn():
    try:
        from nltk.corpus import wordnet as wn
        wn.ensure_loaded()
        return wn
    except Exception:
        return None


def _nodes(tree: Tree) -> List[Node]:
    return [n for n, _d, _p in walk(tree.root)]


def _norm_vec(v: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if v is None:
        return None
    n = float(np.linalg.norm(v))
    return (v / n).astype(np.float32) if n > 1e-12 else None


@dataclass
class WebNode:
    key: str
    kind: str                          # WEB_REFERENT | WEB_CONCEPT | WEB_OPERATOR
    label: str                         # display token / lemma
    sense: Optional[str] = None
    usvs_vec: Optional[np.ndarray] = None
    tree_ids: Set[int] = field(default_factory=set)


@dataclass(frozen=True)
class WebEdge:
    src: str
    rel: str
    dst: str
    tree_id: int
    layer: str


@dataclass
class Stored:
    nid: int
    tree: Tree
    layer: str
    provenance: dict
    handle: np.ndarray
    referents: Tuple[str, ...] = ()
    concepts: Tuple[str, ...] = ()
    parent_nid: Optional[int] = None


@dataclass
class _Rec:
    tree: Tree
    layer: str
    provenance: dict
    handle: np.ndarray
    referents: Tuple[str, ...]
    concepts: Tuple[str, ...]
    node_keys: Dict[int, str]
    edges: List[WebEdge]
    parent_nid: Optional[int] = None


class Memory:
    """Layered USVS tree-web memory. Reads and writes belong exclusively to ``Mind``."""

    def __init__(self, usvs=None, trust_fact_ingest: bool = False):
        self._usvs = usvs
        self._sw: Optional[np.ndarray] = None
        self._wn = _wn()
        self._next_id = 1
        self._recs: Dict[int, _Rec] = {}
        self.web_nodes: Dict[str, WebNode] = {}
        self.edges: List[WebEdge] = []
        self._adj_out: Dict[str, List[WebEdge]] = defaultdict(list)
        self._adj_in: Dict[str, List[WebEdge]] = defaultdict(list)
        self._lemma_sense: Dict[str, str] = {}
        self.trust_fact_ingest: bool = bool(trust_fact_ingest)

    @property
    def usvs(self):
        if self._usvs is None:
            self._usvs = _sense_space()
        return self._usvs

    def set_trust_facts(self, enabled: bool) -> None:
        """Toggle permission to store or promote directly into the ``fact`` layer."""
        self.trust_fact_ingest = bool(enabled)

    def _require_writable_layer(self, layer: str) -> None:
        if layer not in LAYER_RANK:
            raise ValueError(f"Unknown memory layer: {layer!r}")
        if layer == LAYER_FACT and not self.trust_fact_ingest:
            raise PermissionError("Fact layer writes require trust_fact_ingest=True")

    def _sqrt_idf(self) -> np.ndarray:
        if self._sw is None:
            self._sw = np.sqrt(axis_weights(self.usvs)).astype(np.float32)
        return self._sw

    def _sense_vec(self, sid: str) -> Optional[np.ndarray]:
        v = self.usvs.sense_dense(sid)
        if v is None:
            return None
        return _norm_vec(v.astype(np.float32) * self._sqrt_idf())

    def _node_vec(self, n: Node) -> Optional[np.ndarray]:
        if n.kind == KIND_NAME:
            return None
        sid = n.sense or (n.senses[0] if n.senses else None)
        if not sid:
            return None
        if hasattr(self.usvs, "form_dense") and n.subtypes and not sid.startswith(FN_PREFIX):
            v = self.usvs.form_dense(sid, n.subtypes)
            return None if v is None else _norm_vec(v.astype(np.float32) * self._sqrt_idf())
        return self._sense_vec(sid)

    def handle_of(self, tree: Tree) -> np.ndarray:
        """Unit-normalized pooled USVS vector across all non-name nodes of ``tree``."""
        d = len(self.usvs.axes)
        acc = np.zeros(d, dtype=np.float32)
        for n, depth, _ in walk(tree.root):
            if n.token_index is None or n.kind == KIND_NAME:
                continue
            v = self._node_vec(n)
            if v is not None:
                acc += (1.0 / max(1, depth + 1)) * v
        nrm = float(np.linalg.norm(acc))
        return (acc / nrm).astype(np.float32) if nrm > 1e-12 else acc

    # -- contextual WSD ------------------------------------------------------
    def _layer_senses(self, layer: str) -> Set[str]:
        return {n.sense for r in self._recs.values() if r.layer == layer for n in _nodes(r.tree) if n.sense}

    def _layer_context_vec(self, layer: str) -> Optional[np.ndarray]:
        vecs = [r.handle for r in self._recs.values() if r.layer == layer and np.linalg.norm(r.handle) > 0]
        if not vecs:
            return None
        return _norm_vec(np.mean(vecs, axis=0))

    def _choose_sense(
        self, f: Node, layer: str, own: Set[str], ctx_vec: Optional[np.ndarray],
    ) -> Tuple[Optional[str], str]:
        if not f.senses:
            return f.sense, RULE_NONE
        if f.senses[0].startswith(FN_PREFIX) or len(f.senses) == 1:
            return f.senses[0], RULE_FIRST
        if f.lemma in self._lemma_sense and self._lemma_sense[f.lemma] in f.senses:
            return self._lemma_sense[f.lemma], RULE_REUSE
        pool = self._layer_senses(layer) | own
        for c in f.senses:
            if c in pool:
                return c, RULE_SAME

        if ctx_vec is not None:
            scored: List[Tuple[float, str]] = []
            for rank, c in enumerate(f.senses):
                cv = self._sense_vec(c)
                sim = float(np.dot(cv, ctx_vec)) if cv is not None else 0.0
                scored.append((sim + 0.03 / (rank + 1), c))
            scored.sort(key=lambda t: -t[0])
            if len(scored) >= 2 and scored[0][0] - scored[1][0] > 0.04:
                return scored[0][1], RULE_USVS

        if self._wn is not None and pool:
            for c in f.senses:
                try:
                    s = self._wn.synset(c)
                    nbrs = {x.name() for x in s.hypernyms() + s.hyponyms()}
                except Exception:
                    continue
                if nbrs & pool:
                    return c, RULE_HYP
        return f.senses[0], RULE_FIRST

    # -- web nodes & edges ---------------------------------------------------
    def _web_key(self, n: Node) -> Tuple[str, str]:
        if n.kind == KIND_NAME:
            return f"R:{n.token}", WEB_REFERENT
        sid = n.sense or (n.senses[0] if n.senses else None)
        if sid and sid.startswith(FN_PREFIX):
            return f"O:{sid}", WEB_OPERATOR
        if sid:
            return f"C:{sid}", WEB_CONCEPT
        return f"C:{n.lemma}:{n.pos}", WEB_CONCEPT

    def _touch_web_node(self, n: Node, tree_id: int) -> str:
        key, wkind = self._web_key(n)
        wnode = self.web_nodes.get(key)
        if wnode is None:
            vec = None if wkind == WEB_REFERENT else self._node_vec(n)
            wnode = WebNode(
                key=key,
                kind=wkind,
                label=n.token if wkind == WEB_REFERENT else n.lemma,
                sense=n.sense,
                usvs_vec=vec,
            )
            self.web_nodes[key] = wnode
        wnode.tree_ids.add(tree_id)
        return key

    def _wire_record(
        self,
        nid: int,
        tree: Tree,
        layer: str,
        provenance: dict,
        parent_nid: Optional[int] = None,
    ) -> _Rec:
        """Index ``tree`` nodes & edges into ``layer`` and register record ``nid``."""
        node_keys: Dict[int, str] = {}
        refs: Set[str] = set()
        concepts: Set[str] = set()
        for f in _nodes(tree):
            if f.token_index is None:
                continue
            wk = self._touch_web_node(f, nid)
            node_keys[id(f)] = wk
            if f.kind == KIND_NAME:
                refs.add(f.token)
            elif f.sense and not f.sense.startswith(FN_PREFIX):
                concepts.add(f.sense)

        new_edges: List[WebEdge] = []
        for f, _d, p in walk(tree.root):
            if p is None or p.token_index is None or f.token_index is None:
                continue
            src = node_keys[id(p)]
            dst = node_keys[id(f)]
            e = WebEdge(src=src, rel=f.rel, dst=dst, tree_id=nid, layer=layer)
            new_edges.append(e)
            self.edges.append(e)
            self._adj_out[src].append(e)
            self._adj_in[dst].append(e)

        rec = _Rec(
            tree=tree,
            layer=layer,
            provenance=dict(provenance),
            handle=self.handle_of(tree),
            referents=tuple(sorted(refs)),
            concepts=tuple(sorted(concepts)),
            node_keys=node_keys,
            edges=new_edges,
            parent_nid=parent_nid,
        )
        self._recs[nid] = rec
        return rec

    def _rebuild_adj(self) -> None:
        self._adj_out.clear()
        self._adj_in.clear()
        for e in self.edges:
            self._adj_out[e.src].append(e)
            self._adj_in[e.dst].append(e)

    def _deindex_records(self, drop: Set[int]) -> None:
        """Remove ``drop`` records, prune orphaned web nodes/edges, and clear broken soft links."""
        if not drop:
            return
        for nid in drop:
            self._recs.pop(nid, None)
        for r in self._recs.values():
            if r.parent_nid in drop:
                r.parent_nid = None
        self.edges = [e for e in self.edges if e.tree_id not in drop]
        self._rebuild_adj()
        for key in list(self.web_nodes):
            wn = self.web_nodes[key]
            wn.tree_ids -= drop
            if not wn.tree_ids:
                del self.web_nodes[key]
        self._lemma_sense = {}
        for r in self._recs.values():
            for f in _nodes(r.tree):
                if f.sense and not f.sense.startswith(FN_PREFIX):
                    self._lemma_sense.setdefault(f.lemma, f.sense)

    # -- store / layer primitives (pull, decouple, promote, demote, clear) ---
    def store(self, tree: Tree, layer: str = LAYER_CURRENT, provenance: Optional[dict] = None) -> int:
        self._require_writable_layer(layer)
        tree = copy.deepcopy(tree)
        nid = self._next_id
        self._next_id += 1

        sent_vecs = [
            self._sense_vec(n.senses[0]) for n in _nodes(tree)
            if n.kind != KIND_NAME and len(n.senses) == 1
        ]
        sent_vecs = [v for v in sent_vecs if v is not None]
        layer_ctx = self._layer_context_vec(layer)
        ctx_parts = ([layer_ctx] if layer_ctx is not None else []) + sent_vecs
        ctx_vec = _norm_vec(np.mean(ctx_parts, axis=0)) if ctx_parts else None

        rules: List[str] = []
        own: Set[str] = set()
        for f in _nodes(tree):
            if f.kind == KIND_NAME or f.token_index is None:
                continue
            f.sense, rule = self._choose_sense(f, layer, own, ctx_vec)
            if f.sense:
                own.add(f.sense)
                if not f.sense.startswith(FN_PREFIX):
                    self._lemma_sense.setdefault(f.lemma, f.sense)
                rules.append(f"{f.lemma}:{rule}")

        prov = dict(provenance or {})
        prov["sense_rules"] = rules
        self._wire_record(nid, tree, layer, prov, parent_nid=None)
        return nid

    def store_all(self, trees: Iterable[Tree], layer: str = LAYER_CURRENT, provenance=None) -> List[int]:
        return [self.store(t, layer, provenance) for t in trees]

    def _view(self, nid: int, r: _Rec) -> Stored:
        return Stored(nid, r.tree, r.layer, r.provenance, r.handle, r.referents, r.concepts, r.parent_nid)

    def get(self, nid: int) -> Optional[Stored]:
        r = self._recs.get(nid)
        return None if r is None else self._view(nid, r)

    def trees(self, layer: Optional[str] = None) -> List[Stored]:
        return [self._view(n, r) for n, r in self._recs.items() if layer is None or r.layer == layer]

    def soft_children(self, parent_nid: int) -> List[Stored]:
        """Return lower-tier soft copies currently pointing up to ``parent_nid``."""
        return [self._view(n, r) for n, r in self._recs.items() if r.parent_nid == parent_nid]

    def pull(
        self,
        query_or_nid,
        from_layer: Optional[str] = None,
        to_layer: str = LAYER_CURRENT,
        k: int = 3,
    ) -> List[int]:
        """Create soft copies in ``to_layer`` pointing up to matching parent records in upper tiers."""
        if to_layer not in LAYER_RANK:
            raise ValueError(f"Unknown target layer: {to_layer!r}")
        eligible = [
            L for L in LAYERS
            if LAYER_RANK[L] > LAYER_RANK[to_layer] and (from_layer is None or L == from_layer)
        ]
        if not eligible:
            return []

        if isinstance(query_or_nid, int):
            r = self._recs.get(query_or_nid)
            parent_ids = [query_or_nid] if (r is not None and r.layer in eligible) else []
        else:
            hits = self.similar(query_or_nid, k=k, layers=eligible)
            parent_ids = [st.nid for st, sc in hits if sc > 0.0]

        pulled: List[int] = []
        existing = {
            r.parent_nid: n for n, r in self._recs.items()
            if r.layer == to_layer and r.parent_nid is not None
        }
        for pid in parent_ids:
            if pid in existing:
                pulled.append(existing[pid])
                continue
            parent = self._recs[pid]
            nid = self._next_id
            self._next_id += 1
            self._wire_record(
                nid,
                copy.deepcopy(parent.tree),
                to_layer,
                dict(parent.provenance),
                parent_nid=pid,
            )
            pulled.append(nid)
        return pulled

    def decouple(self, nid: int) -> bool:
        """Slip a soft copy's upward ``parent_nid`` pointer before modifying it in working memory."""
        r = self._recs.get(nid)
        if r is None or r.parent_nid is None:
            return False
        r.parent_nid = None
        return True

    def promote(
        self,
        nid: int,
        to_layer: Optional[str] = None,
        keep_soft_copy: bool = True,
    ) -> Optional[int]:
        """Move canonical ownership of ``nid`` upward, optionally keeping a lower soft copy."""
        r = self._recs.get(nid)
        if r is None:
            return None
        cur_rank = LAYER_RANK[r.layer]
        target = LAYERS[cur_rank + 1] if (to_layer is None and cur_rank + 1 < len(LAYERS)) else to_layer
        if target is None:
            return nid
        self._require_writable_layer(target)
        if LAYER_RANK[target] <= cur_rank:
            return None

        orig_layer = r.layer
        r.layer = target
        r.parent_nid = None
        moved_set = {nid}
        self.edges = [
            WebEdge(e.src, e.rel, e.dst, e.tree_id, target if e.tree_id in moved_set else e.layer)
            for e in self.edges
        ]
        r.edges = [e for e in self.edges if e.tree_id == nid]
        self._rebuild_adj()

        if keep_soft_copy:
            copy_nid = self._next_id
            self._next_id += 1
            self._wire_record(
                copy_nid,
                copy.deepcopy(r.tree),
                orig_layer,
                dict(r.provenance),
                parent_nid=nid,
            )
        return nid

    def demote(self, nid: int, to_layer: Optional[str] = None) -> bool:
        """Drop ``nid`` (or move it down to ``to_layer``) without disturbing upper parents."""
        r = self._recs.get(nid)
        if r is None:
            return False
        if to_layer is None:
            self._deindex_records({nid})
            return True
        if to_layer not in LAYER_RANK or LAYER_RANK[to_layer] >= LAYER_RANK[r.layer]:
            return False
        r.layer = to_layer
        if r.parent_nid is not None:
            pr = self._recs.get(r.parent_nid)
            if pr is None or LAYER_RANK[pr.layer] <= LAYER_RANK[to_layer]:
                r.parent_nid = None
        self.edges = [
            WebEdge(e.src, e.rel, e.dst, e.tree_id, to_layer if e.tree_id == nid else e.layer)
            for e in self.edges
        ]
        r.edges = [e for e in self.edges if e.tree_id == nid]
        self._rebuild_adj()
        return True

    def consolidate(
        self, from_layer: str = LAYER_CURRENT, to_layer: str = LAYER_LONG, where=None,
    ) -> int:
        self._require_writable_layer(to_layer)
        targets = [
            nid for nid, r in list(self._recs.items())
            if r.layer == from_layer and (where is None or where(self._view(nid, r)))
        ]
        n = 0
        for nid in targets:
            if self.promote(nid, to_layer=to_layer, keep_soft_copy=False) is not None:
                n += 1
        return n

    def clear(self, layer: Optional[str] = None) -> None:
        """Forget trees (globally or in ``layer``) and prune orphaned web nodes & edges cleanly."""
        drop = {n for n, r in self._recs.items() if layer is None or r.layer == layer}
        self._deindex_records(drop)

    # -- query & web traversal ----------------------------------------------
    def similar(
        self, query_tree_or_vec, k: int = 10, layers: Optional[Sequence[str]] = None, query_referents: Iterable[str] = (),
    ) -> List[Tuple[Stored, float]]:
        """Retrieve trees ranked by USVS handle cosine + exact referent overlap."""
        if isinstance(query_tree_or_vec, Tree):
            q = self.handle_of(query_tree_or_vec)
            q_refs = {n.token for n in _nodes(query_tree_or_vec) if n.kind == KIND_NAME}
        else:
            q = np.asarray(query_tree_or_vec, dtype=np.float32)
            q_refs = set(query_referents)
        qn = float(np.linalg.norm(q))
        out: List[Tuple[Stored, float]] = []
        for nid, r in self._recs.items():
            if layers is not None and r.layer not in layers:
                continue
            hn = float(np.linalg.norm(r.handle))
            cos = (float(q @ r.handle) / (qn * hn)) if (qn > 1e-8 and hn > 1e-8) else 0.0
            if q_refs:
                r_refs = set(r.referents)
                ref_ov = len(q_refs & r_refs) / len(q_refs | r_refs) if (q_refs | r_refs) else 0.0
                score = 0.7 * cos + 0.3 * ref_ov
            else:
                score = cos
            out.append((self._view(nid, r), score))
        out.sort(key=lambda t: (-t[1], t[0].nid))
        return out[:k]

    def referent_trees(self, name: str, layers: Optional[Sequence[str]] = None) -> List[Stored]:
        """All stored episodes mentioning ``REFERENT`` ``name``."""
        wn = self.web_nodes.get(f"R:{name}")
        if wn is None:
            return []
        return [
            self._view(nid, self._recs[nid])
            for nid in sorted(wn.tree_ids)
            if nid in self._recs and (layers is None or self._recs[nid].layer in layers)
        ]

    def neighbours(self, web_key: str, layers: Optional[Sequence[str]] = None) -> List[WebEdge]:
        """All outgoing and incoming structural edges touching ``web_key``."""
        out = [e for e in self._adj_out.get(web_key, ()) if layers is None or e.layer in layers]
        inc = [e for e in self._adj_in.get(web_key, ()) if layers is None or e.layer in layers]
        return out + inc

    def find_paths(self, src_key: str, dst_key: str, max_hops: int = 4, layers: Optional[Sequence[str]] = None) -> List[List[WebEdge]]:
        """BFS shortest structural paths across the USVS tree-web between two nodes."""
        if src_key not in self.web_nodes or dst_key not in self.web_nodes or src_key == dst_key:
            return []
        q = deque([(src_key, [])])
        visited = {src_key}
        paths: List[List[WebEdge]] = []
        best_len: Optional[int] = None
        while q:
            u, p = q.popleft()
            if len(p) >= max_hops or (best_len is not None and len(p) >= best_len):
                continue
            for e in self.neighbours(u, layers=layers):
                nxt = e.dst if e.src == u else e.src
                np_path = p + [e]
                if nxt == dst_key:
                    best_len = len(np_path)
                    paths.append(np_path)
                elif nxt not in visited:
                    visited.add(nxt)
                    q.append((nxt, np_path))
        return paths

    def stats(self) -> dict:
        by = {L: 0 for L in LAYERS}
        for r in self._recs.values():
            by[r.layer] += 1
        kinds = {
            k: sum(1 for wn in self.web_nodes.values() if wn.kind == k)
            for k in (WEB_REFERENT, WEB_CONCEPT, WEB_OPERATOR)
        }
        return {
            "trees": len(self._recs),
            "by_layer": by,
            "nodes": len(self.web_nodes),
            "node_kinds": kinds,
            "edges": len(self.edges),
        }

    def dump(self) -> str:
        lines = []
        for L in LAYERS:
            cs = self.trees(L)
            if not cs:
                continue
            lines.append(f"[{L}] ({len(cs)})")
            for c in cs:
                p_info = f" -> #{c.parent_nid}" if c.parent_nid is not None else ""
                lines.append(f"  #{c.nid}{p_info} {compact(c.tree)}  prov={c.provenance}")
        return "\n".join(lines)
