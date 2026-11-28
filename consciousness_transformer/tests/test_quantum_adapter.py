"""Regression tests for the quantum_adapter node-flags passthrough (HypGraph, ParseNode)."""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from nsm_ct.data_structures import ParseNode  # noqa: E402
from nsm_ct.input_encoder import ParserInputEncoder  # noqa: E402
from nsm_ct.quantum_adapter import HypGraph  # noqa: E402
from nsm_ct.structure import PARSE_LABELS  # noqa: E402
from nsm_ct.tokenizer import SimpleTokenizer  # noqa: E402

_SENTENCES = [
    "the ball was found by mary .",
    "mary is by the garden .",
    "where is the ball ?",
]


@pytest.fixture(scope="module")
def parser():
    tok = SimpleTokenizer.build(_SENTENCES, extra_tokens=list(PARSE_LABELS))
    p = ParserInputEncoder(tok)
    if getattr(p, "_parser", None) is None:
        pytest.skip("quantum_parser unavailable in this environment")
    return p


def test_hypgraph_constructor_without_flags_kwarg_still_works():
    """HypGraph constructors omitting flags= must keep defaulting to {}."""
    g = HypGraph(nodes=[(0, "NOMINAL", "mary")], edges=[], roots=[0])
    assert g.flags == {}
    assert g.flags_of(0) == []


def test_parsenode_constructor_without_flags_kwarg_still_works():
    n = ParseNode(label="CONTENT", token="cat")
    assert n.flags == []


def test_passive_flag_reaches_the_hypgraph(parser):
    graph = parser._parse_graph("the ball was found by mary .")
    clause_idx = next(idx for idx, label, tok in graph.nodes if tok == "found")
    assert "PASSIVE" in graph.flags_of(clause_idx)


def test_passive_flag_reaches_the_parse_tree(parser):
    tree = parser._parse_tree("the ball was found by mary .")
    found = next(n for n in tree.iter_preorder() if n.token == "found")
    assert "PASSIVE" in found.flags


def test_question_flag_reaches_the_hypgraph(parser):
    graph = parser._parse_graph("where is the ball ?")
    clause_idx = next(idx for idx, label, tok in graph.nodes if tok == "is")
    assert "PREDICATE_FIRST" in graph.flags_of(clause_idx)


def test_non_passive_predicate_has_no_passive_flag(parser):
    """An ordinary copula must not carry a PASSIVE flag."""
    graph = parser._parse_graph("mary is by the garden .")
    clause_idx = next(idx for idx, label, tok in graph.nodes if tok == "is")
    assert "PASSIVE" not in graph.flags_of(clause_idx)
