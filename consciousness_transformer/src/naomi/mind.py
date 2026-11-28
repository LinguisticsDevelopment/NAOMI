"""NAOMI Mind: exclusive owner of Memory with an iterative USVS tree-web reasoning loop.

Nothing here contains English word lists or MC option-peeking:
- ``teach`` parses prose through ``Reader`` (yielding uncommitted Trees with candidate senses)
  and stores them in ``Memory`` where contextual USVS WSD wires ``REFERENT``, ``CONCEPT``,
  and ``OPERATOR`` nodes into one uncollapsed multi-layer USVS tree-web.
- ``ask`` runs an iterative tree-web retrieval & USVS alignment loop (multi-hop across shared
  referents/concepts, checking Block A ``NOT`` polarity and Block C antonym scales), then
  either derives a grounded answer subtree or abstains honestly (``stated=False, text=None``).
"""

from __future__ import annotations

import copy
import json
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from nsm_ct.corpus_text import iter_sentences

from .memory import Memory, Stored, _nodes, _norm_vec
from .reader import FN_PREFIX, Reader
from .score import DEFAULT_ANTONYM_TIERS, axis_weights, sense_opposite
from .tree import compact, walk
from .types import (
    KIND_NAME,
    REL_ROOT,
    REL_UNATTACHED,
    SOURCE_ENCODER,
    SOURCE_PARSER,
    Answer,
    Node,
    Tree,
)

AX_UNKNOWN = "UNKNOWN"
AX_NOT = "NOT"
SUB_PREDICATE_FIRST = "PREDICATE_FIRST"
OP_FOLD_RELS = ("SPECIFICATION", "MODIFICATION", "DESCRIPTION")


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


class Mind:
    """Cognitive facade owning ``Reader`` -> ``Memory`` (read/write) -> ``Decoder``."""

    def __init__(
        self,
        reader: Optional[Reader] = None,
        memory: Optional[Memory] = None,
        decoder=None,
        cache_path: Optional[str] = None,
        abstain_threshold: float = 0.28,
    ):
        self.reader = reader or Reader(cache_path=cache_path)
        self.memory = memory or Memory()
        self.decoder = decoder
        self.abstain_threshold = abstain_threshold
        self.last_trace: Optional[dict] = None
        self._sw: Optional[np.ndarray] = None

    def _sqrt_idf(self) -> np.ndarray:
        if self._sw is None:
            self._sw = np.sqrt(axis_weights(self.memory.usvs)).astype(np.float32)
        return self._sw

    def teach(self, text_or_sentences, layer: str = "current", source=None) -> dict:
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

    # -- USVS tree inspection helpers ----------------------------------------
    def _has_block_a_axis(self, node: Node, axis_name: str) -> bool:
        usvs = self.memory.usvs
        idx = usvs._axis_index.get(axis_name)
        if idx is None or node.kind == KIND_NAME:
            return False
        sids = [node.sense] if node.sense else list(node.senses[:1])
        for sid in sids:
            if not sid:
                continue
            v = usvs.sense_dense(sid)
            if v is not None and v[idx] > 0.0:
                return True
        return False

    def _node_negated(self, head: Node) -> bool:
        """True if ``head`` has a dependent carrying Block A ``NOT`` along an operator relation."""
        for c in head.children:
            if c.rel in OP_FOLD_RELS and self._has_block_a_axis(c, AX_NOT):
                return True
        return False

    def _query_anchor_nodes(self, q_tree: Tree) -> Tuple[List[Node], List[Node], bool]:
        """Partition query nodes into (wh_unknown_nodes, anchor_nodes, is_yesno)."""
        unknowns: List[Node] = []
        anchors: List[Node] = []
        for n, _d, _p in walk(q_tree.root):
            if n.token_index is None:
                continue
            if self._has_block_a_axis(n, AX_UNKNOWN):
                unknowns.append(n)
            else:
                anchors.append(n)
        is_yesno = (not unknowns) and (
            SUB_PREDICATE_FIRST in q_tree.root.subtypes
            or any(SUB_PREDICATE_FIRST in n.subtypes for n in anchors)
        )
        return unknowns, anchors, is_yesno

    def _sense_sim(self, qn: Node, cn: Node) -> float:
        if qn.kind == KIND_NAME or cn.kind == KIND_NAME:
            if qn.kind == KIND_NAME and cn.kind == KIND_NAME:
                return 1.0 if qn.token == cn.token else -1.0
            return 0.0
        usvs = self.memory.usvs
        qa = [qn.sense] if qn.sense else list(qn.senses)
        ca = [cn.sense] if cn.sense else list(cn.senses[:2])
        if not qa or not ca:
            return 1.0 if qn.lemma == cn.lemma else 0.0
        shared = set(qa) & set(ca)
        if shared:
            return 1.0
        for qs in qa[:2]:
            for cs in ca:
                if sense_opposite(qs, cs, DEFAULT_ANTONYM_TIERS):
                    return -1.0
        sw = self._sqrt_idf()
        best = -1.0
        for qs in qa:
            vdq = usvs.sense_dense(qs)
            vq = None if vdq is None else _norm_vec(vdq.astype(np.float32) * sw)
            if vq is None:
                continue
            for cs in ca:
                vdc = usvs.sense_dense(cs)
                if vdc is None:
                    continue
                vc = _norm_vec(vdc.astype(np.float32) * sw)
                if vc is not None:
                    best = max(best, float(np.dot(vq, vc)))
        return best if best > -1.0 else (1.0 if qn.lemma == cn.lemma else 0.0)

    def _retrieve_candidates(self, q_tree: Tree, anchors: List[Node], layers, max_hops: int) -> List[Stored]:
        """Hop-1 USVS + referent retrieval followed by Hop-2 referent/concept web expansion."""
        seen: Dict[int, Stored] = {}
        for st, _sc in self.memory.similar(q_tree, k=10, layers=layers):
            seen[st.nid] = st
        q_refs = {n.token for n in anchors if n.kind == KIND_NAME}
        frontier_keys: Set[str] = {f"R:{rt}" for rt in q_refs}
        for an in anchors:
            if an.kind != KIND_NAME and an.senses and not an.senses[0].startswith(FN_PREFIX):
                for s in an.senses[:2]:
                    frontier_keys.add(f"C:{s}")
        visited_keys: Set[str] = set()
        for _hop in range(max_hops):
            new_keys: Set[str] = set()
            for wk in sorted(frontier_keys - visited_keys):
                visited_keys.add(wk)
                wn = self.memory.web_nodes.get(wk)
                if wn is None:
                    continue
                for nid in sorted(wn.tree_ids):
                    if nid in self.memory._recs and (layers is None or self.memory._recs[nid].layer in layers):
                        st = self.memory._view(nid, self.memory._recs[nid])
                        seen[st.nid] = st
                        for ref2 in st.referents:
                            k2 = f"R:{ref2}"
                            if k2 not in visited_keys:
                                new_keys.add(k2)
                        for c2 in st.concepts:
                            k2 = f"C:{c2}"
                            if k2 not in visited_keys:
                                new_keys.add(k2)
            frontier_keys = new_keys
            if not frontier_keys:
                break
        return list(seen.values())

    def _extract_answer_node(
        self, q_unknown: Optional[Node], q_parent_rel_nodes: Dict[int, Optional[Node]],
        cand_tree: Tree, anchor_matches: Dict[int, Node],
    ) -> Optional[Node]:
        """Locate the subtree in ``cand_tree`` answering ``q_unknown`` using structural edges + USVS."""
        cand_nodes = [n for n, _d, _p in walk(cand_tree.root) if n.token_index is not None]
        matched_ids = {id(cn) for cn in anchor_matches.values()}
        unmatched = [cn for cn in cand_nodes if id(cn) not in matched_ids and cn.rel != REL_UNATTACHED]
        if not unmatched:
            return None

        if q_unknown is not None:
            q_head = q_parent_rel_nodes.get(id(q_unknown))
            # 1. Exact structural relation match under matched head or any node
            same_rel = [cn for cn in unmatched if cn.rel == q_unknown.rel]
            if same_rel:
                return same_rel[0]
            # 2. If unknown is a modifier (e.g. "where"/"when"), match PP/SPEC child on matched predicate
            if q_head is not None and id(q_head) in anchor_matches:
                c_head = anchor_matches[id(q_head)]
                for child in c_head.children:
                    if id(child) not in matched_ids:
                        return child
            # 3. Any unmatched core argument (OBJECT/SUBJECT/COMPLEMENT/PREPOSITION leaf/phrase)
            for cn in unmatched:
                if cn.kind == KIND_NAME or (cn.senses and not cn.senses[0].startswith(FN_PREFIX)):
                    return cn
            return unmatched[0]
        return cand_tree.root

    def _score_candidate(
        self, q_tree: Tree, unknowns: List[Node], anchors: List[Node],
        q_parents: Dict[int, Optional[Node]], cand: Stored,
    ) -> Tuple[float, dict]:
        cand_nodes = [n for n, _d, _p in walk(cand.tree.root) if n.token_index is not None]
        if not anchors:
            return 0.0, {"reason": "none"}

        # Require every explicit REFERENT (proper name) in the question to appear in candidate or linked bridge
        q_refs = {n.token for n in anchors if n.kind == KIND_NAME}
        if q_refs and not (q_refs <= set(cand.referents)):
            return -1.0, {"reason": "ref", "abstain": True}

        used: Set[int] = set()
        matches: Dict[int, Node] = {}
        sims: List[float] = []
        polarity_conflict = False

        for qn in anchors:
            if qn.kind != KIND_NAME and self._has_block_a_axis(qn, AX_NOT):
                continue
            best_n, best_s = None, -2.0
            for cn in cand_nodes:
                if id(cn) in used:
                    continue
                if qn.kind == KIND_NAME and cn.kind != KIND_NAME:
                    continue
                s = self._sense_sim(qn, cn)
                if s > best_s:
                    best_s = s
                    best_n = cn
            # Negation polarity check around aligned predicate/head
            if best_n is not None and best_s < -0.25:
                polarity_conflict = True
            if best_n is not None and best_s >= 0.35:
                used.add(id(best_n))
                matches[id(qn)] = best_n
                if self._node_negated(qn) != self._node_negated(best_n):
                    polarity_conflict = True
                rel_bonus = 0.15 if qn.rel == best_n.rel else 0.0
                sims.append(min(1.0, best_s + rel_bonus))
            else:
                # Unmatched query function words (e.g. auxiliary "did") weigh less than content anchors
                is_fn = bool(qn.senses and qn.senses[0].startswith(FN_PREFIX))
                sims.append(0.3 if is_fn else 0.0)

        content_anchors = [
            qn for qn in anchors
            if qn.kind == KIND_NAME or not (qn.senses and qn.senses[0].startswith(FN_PREFIX))
        ]
        matched_content = sum(1 for qn in content_anchors if id(qn) in matches)
        coverage = matched_content / max(1, len(content_anchors))
        mean_sim = float(np.mean(sims)) if sims else 0.0
        total_score = 0.55 * mean_sim + 0.45 * coverage

        if polarity_conflict:
            return min(0.1, total_score * 0.2), {"abstain": True, "score": total_score}

        q_unk = unknowns[0] if unknowns else None
        ans_node = self._extract_answer_node(q_unk, q_parents, cand.tree, matches)
        if unknowns and ans_node is None:
            return 0.1, {"abstain": True, "score": total_score}

        # Reward answers grounded directly under the matched question predicate head
        if q_unk is not None:
            q_head = q_parents.get(id(q_unk))
            if q_head is not None and id(q_head) in matches:
                total_score = min(1.0, total_score + 0.12)
            elif q_head is not None and ans_node is cand.tree.root:
                total_score *= 0.65

        return total_score, {
            "abstain": False,
            "score": round(total_score, 4),
            "node": ans_node,
            "fact": cand.tree.sentence,
            "layer": cand.layer,
        }

    def _bridge_two_hop(
        self, q_tree: Tree, q_unk: Node, anchors: List[Node],
        q_parents: Dict[int, Optional[Node]], cands: List[Stored],
    ) -> Optional[Tuple[float, Stored, dict]]:
        """Attempt 2-hop composition across two episodes connected by a shared REFERENT or CONCEPT."""
        content_q = [
            qn for qn in anchors
            if qn.kind == KIND_NAME or (qn.senses and not qn.senses[0].startswith(FN_PREFIX))
        ]
        if not content_q:
            return None
        q_head = q_parents.get(id(q_unk))
        req_q = list(content_q)
        if q_head is not None and id(q_head) not in {id(x) for x in req_q}:
            req_q.append(q_head)
        best_res: Optional[Tuple[float, Stored, dict]] = None
        for ep1 in cands:
            n1 = [n for n, _d, _p in walk(ep1.tree.root) if n.token_index is not None]
            m1: Set[int] = set()
            matched_c1: Set[int] = set()
            for qn in req_q:
                for cn in n1:
                    if id(cn) in matched_c1:
                        continue
                    if self._sense_sim(qn, cn) >= 0.5:
                        m1.add(id(qn))
                        matched_c1.add(id(cn))
                        break
            if not m1 or len(m1) == len(req_q) or self._node_negated(ep1.tree.root):
                continue
            rem_q = [qn for qn in anchors if id(qn) not in m1]
            # Shared bridge entities/concepts in ep1 that were not matched as query anchors
            bridges = [
                cn for cn in n1
                if id(cn) not in matched_c1
                and (cn.kind == KIND_NAME or (cn.senses and not cn.senses[0].startswith(FN_PREFIX)))
            ]
            for br in bridges:
                for ep2 in cands:
                    if ep2.nid == ep1.nid or self._node_negated(ep2.tree.root):
                        continue
                    n2 = [n for n, _d, _p in walk(ep2.tree.root) if n.token_index is not None]
                    if not any(self._sense_sim(br, c2) >= 0.85 for c2 in n2):
                        continue
                    # ep2 shares bridge `br`; see if ep2 satisfies the remaining query anchors (`rem_q`) + answer
                    aug_anchors = list(rem_q) + [br]
                    sc2, info2 = self._score_candidate(q_tree, [q_unk], aug_anchors, q_parents, ep2)
                    if not info2.get("abstain") and info2.get("node") is not None and sc2 >= self.abstain_threshold:
                        comb = 0.30 * (len(m1) / len(req_q)) + 0.70 * sc2
                        info2["score"] = round(comb, 4)
                        if best_res is None or comb > best_res[0]:
                            best_res = (comb, ep2, info2)
        return best_res

    def _realize_answer(self, ans_node: Node) -> str:
        if self.decoder is not None:
            sub = Tree(sentence="", root=copy.deepcopy(ans_node))
            sub.root.rel = REL_ROOT
            res = self.decoder.decode_tree(sub, preserve_tokens=False)
            if res.text:
                return res.text
        return _subtree_tokens_in_order(ans_node)

    def ask(
        self,
        question: str,
        options=None,  # unused by contract: Mind never peeks at MC options
        layers: Optional[Sequence[str]] = None,
        max_hops: int = 2,
    ) -> Answer:
        """Derive a grounded answer from ``Memory`` or abstain (``stated=False, text=None``)."""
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

        unknowns, anchors, is_yesno = self._query_anchor_nodes(rr.tree)
        q_parents = {id(n): p for n, _d, p in walk(rr.tree.root)}
        cands = self._retrieve_candidates(rr.tree, anchors, layers, max_hops=max_hops)

        ranked: List[Tuple[float, Stored, dict]] = []
        for st in cands:
            sc, info = self._score_candidate(rr.tree, unknowns, anchors, q_parents, st)
            ranked.append((sc, st, info))
        ranked.sort(key=lambda t: (-t[0], t[1].nid))

        if max_hops >= 2 and unknowns:
            best_bridge = self._bridge_two_hop(rr.tree, unknowns[0], anchors, q_parents, cands)
            if best_bridge is not None:
                bsc, bst, binfo = best_bridge
                if not ranked or bsc > ranked[0][0]:
                    ranked.insert(0, (bsc, bst, binfo))

        if not ranked:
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

        best_sc, best_st, best_info = ranked[0]
        stated = (
            best_sc >= self.abstain_threshold
            and not best_info.get("abstain", False)
            and best_info.get("node") is not None
        )

        ans_text: Optional[str] = None
        support: Optional[Tree] = None
        if stated:
            ans_node: Node = best_info["node"]
            ans_text = self._realize_answer(ans_node)
            sup_root = copy.deepcopy(ans_node)
            sup_root.rel = REL_ROOT
            support = Tree(sentence=best_st.tree.sentence, root=sup_root, source=best_st.tree.source)

        self.last_trace = {
            "question": question,
            "stated": stated,
            "text": ans_text,
            "candidates_considered": len(cands),
            "top": [
                {"score": round(sc, 4), "layer": st.layer, "text": st.tree.sentence}
                for sc, st, _ in ranked[:3]
            ],
            "facts": [{"sentence": best_st.tree.sentence, "layer": best_st.layer}] if stated else [],
            "steps": max_hops if len(cands) > 0 else 1,
        }
        return Answer(
            text=ans_text,
            stated=stated,
            support=support,
            score=float(max(0.0, best_sc)),
            trace=[json.dumps(self.last_trace)],
        )

    def sleep(self) -> int:
        return self.memory.consolidate("current", "long_term")

    def forget(self, layer: Optional[str] = None) -> None:
        self.memory.clear(layer)

    def dump(self) -> str:
        return self.memory.dump()
