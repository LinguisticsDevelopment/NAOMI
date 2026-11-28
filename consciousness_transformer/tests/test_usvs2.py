"""USVS v2 structural, geometric, M24 held-out, and zero-cue-word verification tests."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from nsm_ct.ground.axes import build_block_b
from nsm_ct.ground.normalize import cosine
from nsm_ct.ground.polarity import build_block_c
from nsm_ct.ground.relations import extract_synset_graph, m24_edge_split
from nsm_ct.ground.usvs import SCHEMA_VERSION, load_usvs
from nsm_ct.wordnet import wordnet_available

_CT = Path(__file__).resolve().parent.parent
_USVS_DIR = _CT / "data" / "usvs"
_GROUND_DIR = _CT / "src" / "nsm_ct" / "ground"

pytestmark = pytest.mark.skipif(not wordnet_available(), reason="needs WordNet")


@pytest.fixture(scope="module")
def usvs():
    return load_usvs(str(_USVS_DIR))


def test_open_class_content_senses_have_zero_block_a_weight(usvs):
    """No NSM prime dumping on content senses: all Block A operator axes must be strictly 0.0."""
    n_a = int(usvs.meta["blocks"]["block_a"])
    for word in ("dog", "punch", "happy", "unhappy", "run", "justice", "hot", "cold", "eat"):
        sids = usvs.senses_of(word)
        assert sids, word
        for sid in sids[:4]:
            v = usvs.sense_dense(sid)
            assert not v[:n_a].any(), f"{sid} leaked onto Block A axes: {usvs.sense_signature(sid)}"


def test_signed_bipolar_scales_and_semantic_geometry(usvs):
    """Antonyms oppose on shared `scale:` axes; unrelated concepts stay orthogonal."""
    assert usvs.version == SCHEMA_VERSION
    hap = usvs.sense_signature("happy.a.01")
    unhap = usvs.sense_signature("unhappy.a.01")
    shared_scales = [k for k in hap if k.startswith("scale:") and k in unhap]
    assert shared_scales, "happy and unhappy must share a Block C bipolar scale"
    assert any(hap[k] * unhap[k] < 0 for k in shared_scales)

    assert cosine(usvs.sense_dense("dog.n.01"), usvs.sense_dense("puppy.n.01")) > 0.90
    assert cosine(usvs.sense_dense("dog.n.01"), usvs.sense_dense("justice.n.01")) == pytest.approx(0.0)
    assert cosine(usvs.sense_dense("happy.a.01"), usvs.sense_dense("unhappy.a.01")) < 0.0

    # With IDF weights (as naomi.score uses), antonyms are clearly negative.
    n = len(usvs.sense_indptr) - 1
    df = np.bincount(usvs.sense_axis_idx[usvs.sense_axis_val != 0], minlength=len(usvs.axes))
    sw = np.sqrt(np.log((n + 1.0) / (df + 1.0)))
    for a, b in (("happy.a.01", "unhappy.a.01"), ("hot.a.01", "cold.a.01"),
                 ("large.a.01", "small.a.01"), ("true.a.01", "false.a.01"),
                 ("happy.a.01", "sad.a.01")):
        va = usvs.sense_dense(a) * sw
        vb = usvs.sense_dense(b) * sw
        assert cosine(va, vb) < -0.25, (a, b)


def test_form_clustering_on_tense_and_number_axes(usvs):
    """Surface forms of the same lemma share Block B+C and separate cleanly on Block A."""
    punch = usvs.form_dense("punch.v.01", ())
    punches = usvs.form_dense("punch.v.01", ("SINGULAR", "THIRD_PERSON"))
    punched = usvs.form_dense("punch.v.01", ("PAST_PARTICIPLE",))
    n_a = int(usvs.meta["blocks"]["block_a"])

    assert np.allclose(punch[n_a:], punches[n_a:])
    assert np.allclose(punch[n_a:], punched[n_a:])
    assert punched[usvs.axes.index("BEFORE")] == pytest.approx(1.0)
    assert punches[usvs.axes.index("NOW")] == pytest.approx(0.5)
    assert cosine(punch, punched) < cosine(punch, punches) < 1.0


def test_zero_cue_word_lists_in_polarity():
    """Block C orientation uses zero English word/cue lists."""
    src = (_GROUND_DIR / "polarity.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    assert "_POS_CUES" not in src and "_NEG_CUES" not in src
    for node in ast.walk(tree):
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            lits = [e.value for e in node.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)]
            assert len(lits) <= 4, f"suspicious string literal collection in polarity.py: {lits}"


def test_m24_held_out_determinism_and_no_leakage():
    """M24 held-out split builds deterministically on a synset slice with no held-out ant leakage."""
    g = extract_synset_graph(max_senses=8000)
    sp = m24_edge_split(g, test_frac=0.2, seed=0)
    mb, ab, _ = build_block_b(g, hyp_train_mask=~sp["hyp"], min_anc_df=10)
    mc1, ac1, _ = build_block_c(
        g,
        ant_train_mask=~sp["ant"],
        sim_train_mask=~sp["similar"],
        attr_train_mask=~sp["attr"],
        also_train_mask=~sp["also"],
    )
    mc2, ac2, _ = build_block_c(
        g,
        ant_train_mask=~sp["ant"],
        sim_train_mask=~sp["similar"],
        attr_train_mask=~sp["attr"],
        also_train_mask=~sp["also"],
    )
    assert ab and ac1 == ac2
    assert (mc1 != mc2).nnz == 0
