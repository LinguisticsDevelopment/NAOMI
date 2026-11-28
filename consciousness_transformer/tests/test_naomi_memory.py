"""Tests for the USVS tree-web Memory (no TPR matrix collapse, clean clear, contextual WSD, graph paths)."""

from __future__ import annotations

import numpy as np
import pytest

from naomi.memory import Memory, WEB_CONCEPT, WEB_OPERATOR, WEB_REFERENT
from naomi.reader import Reader, make_node
from naomi.types import REL_ROOT, Tree


@pytest.fixture(scope="module")
def reader():
    return Reader(use_encoder=False)


def test_tree_web_stores_referents_concepts_operators_and_prunes_cleanly(reader):
    mem = Memory()
    t1 = reader.read("jim walked to the house .").tree
    t2 = reader.read("jim did not like the bank .").tree
    n1 = mem.store(t1, layer="current")
    n2 = mem.store(t2, layer="short_term")

    st = mem.stats()
    assert st["trees"] == 2
    assert st["by_layer"]["current"] == 1 and st["by_layer"]["short_term"] == 1
    assert st["node_kinds"][WEB_REFERENT] >= 1
    assert st["node_kinds"][WEB_CONCEPT] >= 2
    assert st["node_kinds"][WEB_OPERATOR] >= 1
    assert st["edges"] > 0

    # Shared REFERENT connects episodes across layers cleanly without collapse
    jim_eps = mem.referent_trees("jim")
    assert [e.nid for e in jim_eps] == [n1, n2]
    assert mem.find_paths("R:jim", f"C:{jim_eps[1].tree.root.sense}")

    # Clearing one layer prunes its edges/orphan nodes while preserving other layers
    mem.clear("short_term")
    assert mem.stats()["trees"] == 1
    assert len(mem.referent_trees("jim")) == 1

    # Clearing all leaves zero orphan nodes and zero dangling edges
    mem.clear()
    st_empty = mem.stats()
    assert st_empty["trees"] == 0 and st_empty["nodes"] == 0 and st_empty["edges"] == 0


def test_usvs_retrieval_respects_antonyms_and_referents(reader):
    mem = Memory()
    t_hap = reader.read("mary is happy .").tree
    t_unh = reader.read("mary is unhappy .").tree
    t_jim = reader.read("jim is happy .").tree

    id_h = mem.store(t_hap)
    id_u = mem.store(t_unh)
    id_j = mem.store(t_jim)

    ranked = mem.similar(t_hap, k=3)
    top_ids = [s.nid for s, _ in ranked]
    assert top_ids[0] == id_h
    assert top_ids.index(id_j) < top_ids.index(id_u) or ranked[0][1] > ranked[2][1]
    scores = {s.nid: sc for s, sc in ranked}
    assert scores[id_h] > scores[id_j] > scores[id_u]


def test_consolidate_moves_layer_and_updates_edges(reader):
    mem = Memory()
    t = reader.read("the dog ate the bone .").tree
    mem.store(t, layer="current")
    moved = mem.consolidate("current", "long_term")
    assert moved == 1
    assert mem.stats()["by_layer"]["current"] == 0
    assert mem.stats()["by_layer"]["long_term"] == 1
    assert all(e.layer == "long_term" for e in mem.edges)
