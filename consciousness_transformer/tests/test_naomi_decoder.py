"""Tests for the USVS-aware NAOMI decoder (naomi.decoder)."""
from pathlib import Path

import numpy as np
import pytest

from naomi import decoder as D
from naomi import orderer as O
from naomi.encoder import FeatureBuilder
from naomi.grammar import derive_order_table, load_grammar
from naomi.types import KIND_NAME, KIND_WORD, REL_ROOT, Node, Tree
from nsm_ct.ground.axes import MORPHOLOGY_SUBTYPE_DIMS, morphology_dims_for

AXES = [
    "NOT", "KNOWN", "GOAL", "BEFORE", "NOW", "MUCH_MANY", "ONE", "MORE",
    "lex:verb.contact", "lex:verb.motion", "lex:noun.person", "lex:noun.artifact",
]


class StubUSVS:
    """Lightweight USVS v2 stand-in with Block A + Block B axes and form_dense."""

    def __init__(self):
        self.axes = list(AXES)
        self._axis_index = {a: i for i, a in enumerate(self.axes)}
        self.sense_ids = [
            "fn.en.not.1",
            "fn.en.the.1",
            "fn.en.to.1",
            "fn.en.before.1",
            "punch.v.01",
            "hit.v.01",
            "run.v.01",
            "male_child.n.01",
            "bag.n.01",
        ]
        self.sense_lemmas = [
            ["not"],
            ["the"],
            ["to"],
            ["before"],
            ["plug", "punch"],
            ["hit"],
            ["run"],
            ["boy", "male_child"],
            ["bag"],
        ]
        self._sense_index = {s: i for i, s in enumerate(self.sense_ids)}
        self._vecs = {
            "fn.en.not.1": {"NOT": 1.0},
            "fn.en.the.1": {"KNOWN": 1.0},
            "fn.en.to.1": {"GOAL": 1.0},
            "fn.en.before.1": {"BEFORE": 1.0},
            "punch.v.01": {"lex:verb.contact": 1.0},
            "hit.v.01": {"lex:verb.contact": 0.9},
            "run.v.01": {"lex:verb.motion": 1.0},
            "male_child.n.01": {"lex:noun.person": 1.0},
            "bag.n.01": {"lex:noun.artifact": 1.0},
        }
        # CSR fields for nearest-synset Block-B/C search
        indptr, indices, vals = [0], [], []
        for sid in self.sense_ids:
            for ax, val in sorted((self._axis_index[a], v) for a, v in self._vecs[sid].items()):
                indices.append(ax)
                vals.append(val)
            indptr.append(len(indices))
        self.sense_indptr = np.asarray(indptr, dtype=np.int64)
        self.sense_axis_idx = np.asarray(indices, dtype=np.int32)
        self.sense_axis_val = np.asarray(vals, dtype=np.float32)

    def sense_signature(self, sid):
        return dict(self._vecs.get(sid, {}))

    def sense_dense(self, sid):
        sig = self._vecs.get(sid)
        if sig is None:
            return None
        v = np.zeros(len(self.axes), dtype=np.float32)
        for ax, val in sig.items():
            v[self._axis_index[ax]] = val
        return v

    def form_dense(self, sid, subtypes=()):
        v = self.sense_dense(sid)
        if v is None or sid.startswith("fn."):
            return v
        for ax, val in morphology_dims_for(subtypes).items():
            j = self._axis_index.get(ax)
            if j is not None and val > v[j]:
                v[j] = val
        return v


def _vec(usvs, dims):
    v = np.zeros(len(usvs.axes), dtype=np.float32)
    for ax, val in dims.items():
        v[usvs._axis_index[ax]] = val
    return v


def _stub_decoder():
    return D.NaomiDecoder(orderer=None, usvs=StubUSVS(), grammar=derive_order_table(load_grammar()))


def test_closed_class_realization_from_senses_and_vectors():
    dec = _stub_decoder()
    u = dec.usvs

    assert dec.realize_node(Node(rel="MODIFICATION", token="", token_index=0, lemma="", pos="PART",
                                 senses=["fn.en.not.1"])) == "not"
    assert dec.realize_node(Node(rel="DESCRIPTION", token="", token_index=0, lemma="", pos="DET",
                                 senses=["fn.en.the.1"])) == "the"
    assert dec.realize_node(Node(rel="PREPOSITION", token="", token_index=0, lemma="", pos="ADP",
                                 senses=["fn.en.to.1"])) == "to"
    assert dec.realize_node(Node(rel="PREPOSITION", token="", token_index=0, lemma="", pos="ADP",
                                 senses=["fn.en.before.1"])) == "before"

    # Pure Block-A vectors with no sense IDs
    assert dec.realize_node(Node(rel="MODIFICATION", token="", token_index=0, lemma="", pos="PART"),
                            vector=_vec(u, {"NOT": 1.0})) == "not"
    assert dec.realize_node(Node(rel="DESCRIPTION", token="", token_index=0, lemma="", pos="DET"),
                            vector=_vec(u, {"KNOWN": 1.0})) == "the"
    assert dec.realize_node(Node(rel="PREPOSITION", token="", token_index=0, lemma="", pos="ADP"),
                            vector=_vec(u, {"GOAL": 1.0})) == "to"
    assert dec.realize_node(Node(rel="PREPOSITION", token="", token_index=0, lemma="", pos="ADP"),
                            vector=_vec(u, {"BEFORE": 1.0})) == "before"
    assert dec.realize_node(Node(rel="MODIFICATION", token="", token_index=0, lemma="", pos="AUX"),
                            vector=_vec(u, {"BEFORE": 1.0})) == "did"


def test_open_class_lemma_and_inflection_via_subtypes_and_form_dense():
    dec = _stub_decoder()
    u = dec.usvs

    # Base form (lemma selected via synset head / single-word sense_lemmas)
    assert dec.realize_node(Node(rel=REL_ROOT, token="", token_index=0, lemma="", pos="VERB",
                                 senses=["punch.v.01"])) == "punch"
    assert dec.realize_node(Node(rel="SUBJECT", token="", token_index=0, lemma="", pos="NOUN",
                                 senses=["male_child.n.01"])) == "boy"

    # Inflection via node.subtypes
    assert dec.realize_node(Node(rel=REL_ROOT, token="", token_index=0, lemma="", pos="VERB",
                                 senses=["punch.v.01"], subtypes=["SINGULAR", "THIRD_PERSON"])) == "punches"
    assert dec.realize_node(Node(rel=REL_ROOT, token="", token_index=0, lemma="", pos="VERB",
                                 senses=["punch.v.01"], subtypes=["PAST_PARTICIPLE"])) == "punched"
    assert dec.realize_node(Node(rel=REL_ROOT, token="", token_index=0, lemma="", pos="VERB",
                                 senses=["punch.v.01"], subtypes=["PARTICIPLE"])) == "punching"
    assert dec.realize_node(Node(rel=REL_ROOT, token="", token_index=0, lemma="", pos="VERB",
                                 senses=["run.v.01"], subtypes=["PAST_PARTICIPLE"])) == "ran"
    assert dec.realize_node(Node(rel="SUBJECT", token="", token_index=0, lemma="", pos="NOUN",
                                 senses=["male_child.n.01"], subtypes=["PLURAL"])) == "boys"

    # Inflection via form_dense vector when subtypes & senses are stripped
    v_past = u.form_dense("punch.v.01", ["PAST_PARTICIPLE"])
    v_3sg = u.form_dense("punch.v.01", ["SINGULAR", "THIRD_PERSON"])
    v_base = u.form_dense("punch.v.01", [])
    assert dec.realize_node(Node(rel=REL_ROOT, token="", token_index=0, lemma="", pos="VERB"),
                            vector=v_past) == "punched"
    assert dec.realize_node(Node(rel=REL_ROOT, token="", token_index=0, lemma="", pos="VERB"),
                            vector=v_3sg) == "punches"
    assert dec.realize_node(Node(rel=REL_ROOT, token="", token_index=0, lemma="", pos="VERB"),
                            vector=v_base) == "punch"

    # Clean fallback to lemma when open_lexicon is disabled or ambiguous
    dec_no_lex = D.NaomiDecoder(orderer=None, usvs=u, grammar=False, open_lexicon_path=None)
    assert dec_no_lex.realize_node(Node(rel=REL_ROOT, token="", token_index=0, lemma="", pos="VERB",
                                        senses=["punch.v.01"], subtypes=["PAST_PARTICIPLE"])) == "punch"


def test_name_variable_preservation():
    dec = _stub_decoder()
    jim = Node(rel="SUBJECT", token="jim", token_index=0, lemma="jim", pos="PROPN", kind=KIND_NAME)
    assert dec.realize_node(jim, preserve_tokens=False) == "jim"
    assert dec.realize_node(jim, preserve_tokens=True) == "jim"


def test_single_node_and_stub_ordering_decode_tree():
    dec = _stub_decoder()
    single = Tree("", Node(rel=REL_ROOT, token="", token_index=0, lemma="", pos="NOUN", senses=["bag.n.01"]))
    out_single = dec.decode_tree(single, preserve_tokens=False)
    assert out_single.text == "bag"
    assert out_single.tokens == ["bag"]

    # Token-stripped tree ordered by grammar fallback: "the boy hit the bag"
    the1 = Node(rel="DESCRIPTION", token="", token_index=0, lemma="", pos="DET", senses=["fn.en.the.1"])
    boy = Node(rel="SUBJECT", token="", token_index=1, lemma="", pos="NOUN", senses=["male_child.n.01"],
               children=[the1])
    the2 = Node(rel="DESCRIPTION", token="", token_index=3, lemma="", pos="DET", senses=["fn.en.the.1"])
    bag = Node(rel="OBJECT", token="", token_index=4, lemma="", pos="NOUN", senses=["bag.n.01"],
               children=[the2])
    hit = Node(rel=REL_ROOT, token="", token_index=2, lemma="", pos="VERB", senses=["hit.v.01"],
               children=[boy, bag])
    out = dec.decode_tree(Tree("", hit), preserve_tokens=False)
    assert out.text == "the boy hit the bag"
    assert out.tokens == ["the", "boy", "hit", "the", "bag"]


def test_stub_orderer_and_decoder_roundtrip():
    u = StubUSVS()
    pos_vocab = {None: 0, "DET": 1, "NOUN": 2, "VERB": 3, "PROPN": 4}
    sub_vocab = {"PAST_PARTICIPLE": 0, "PLURAL": 1}
    rels = [REL_ROOT, "SUBJECT", "OBJECT", "DESCRIPTION", O.UNK_REL]
    net = O.OrdererNet(len(pos_vocab), len(sub_vocab), len(rels), len(u.axes), d=16, rounds=1, d_pair=24, dropout=0.0)
    orr = O.Orderer(net, FeatureBuilder(u, pos_vocab, sub_vocab, 0), rels, {})
    dec = D.NaomiDecoder(orderer=orr, usvs=u, grammar=derive_order_table(load_grammar()))

    jim = Node(rel="SUBJECT", token="jim", token_index=0, lemma="jim", pos="PROPN", kind=KIND_NAME)
    the = Node(rel="DESCRIPTION", token="", token_index=2, lemma="", pos="DET", senses=["fn.en.the.1"])
    bag = Node(rel="OBJECT", token="", token_index=3, lemma="", pos="NOUN", senses=["bag.n.01"], children=[the])
    punched = Node(rel=REL_ROOT, token="", token_index=1, lemma="", pos="VERB", senses=["punch.v.01"],
                   subtypes=["PAST_PARTICIPLE"], children=[jim, bag])
    out = dec.decode_tree(Tree("", punched), preserve_tokens=False)
    assert set(out.tokens) == {"jim", "punched", "the", "bag"}
    assert "jim" in out.tokens and "punched" in out.tokens


def test_real_usvs_and_orderer_if_present():
    ckpt = Path(D.DEFAULT_ORDERER_CKPT)
    if not ckpt.exists():
        pytest.skip("usvs2_best.pt not trained yet")
    dec = D.NaomiDecoder.load(ckpt)
    the1 = Node(rel="DESCRIPTION", token="", token_index=0, lemma="", pos="DET", senses=["fn.en.the.1"])
    boy = Node(rel="SUBJECT", token="", token_index=1, lemma="", pos="NOUN", senses=["male_child.n.01"],
               children=[the1])
    the2 = Node(rel="DESCRIPTION", token="", token_index=3, lemma="", pos="DET", senses=["fn.en.the.1"])
    bag = Node(rel="OBJECT", token="", token_index=4, lemma="", pos="NOUN", senses=["bag.n.01"],
               children=[the2])
    hit = Node(rel=REL_ROOT, token="", token_index=2, lemma="", pos="VERB", senses=["hit.v.01"],
               children=[boy, bag])
    out = dec.decode_tree(Tree("", hit), preserve_tokens=False)
    assert out.text == "the boy hit the bag"
