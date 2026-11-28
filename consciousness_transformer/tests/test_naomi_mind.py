"""Tests for the reworked USVS Tree-Web Mind loop (teach, ask, derive-or-abstain, negation, antonyms, layers)."""

from __future__ import annotations

import pytest

from naomi.mind import Mind
from naomi.reader import Reader


@pytest.fixture(scope="module")
def reader():
    return Reader(use_encoder=False)


def test_teach_ask_fact_and_abstain_unmentioned(reader):
    mind = Mind(reader=reader)
    counts = mind.teach(["jim walked to the house .", "mary found the red ball ."])
    assert counts["sentences"] == 2 and counts["trees"] == 2

    ans = mind.ask("what did mary find ?")
    assert ans.stated is True
    assert ans.text is not None and "ball" in ans.text
    assert ans.support is not None

    ans_loc = mind.ask("where did jim walk ?")
    assert ans_loc.stated is True
    assert ans_loc.text is not None and "house" in ans_loc.text

    # Unmentioned entity / wrong question must abstain
    missing = mind.ask("what did tom find ?")
    assert missing.stated is False and missing.text is None


def test_negation_and_antonym_prevent_false_affirmation(reader):
    mind = Mind(reader=reader)
    mind.teach(["mary did not walk to the house .", "jim is unhappy ."])

    neg = mind.ask("where did mary walk ?")
    assert neg.stated is False and neg.text is None

    opp = mind.ask("is jim happy ?")
    assert opp.stated is False and opp.text is None


def test_layers_sleep_and_forget(reader):
    mind = Mind(reader=reader)
    mind.teach(["the dog ate the bone ."], layer="current")
    assert mind.ask("what did the dog eat ?", layers=("long_term",)).stated is False

    moved = mind.sleep()
    assert moved == 1
    ans = mind.ask("what did the dog eat ?", layers=("long_term",))
    assert ans.stated is True and "bone" in ans.text

    mind.forget("long_term")
    assert mind.memory.stats()["nodes"] == 0
    assert mind.ask("what did the dog eat ?").stated is False


def test_multihop_referent_web_expansion(reader):
    mind = Mind(reader=reader)
    mind.teach(["mary gave the apple to john .", "john is in the garden ."])
    ans = mind.ask("where is john ?", max_hops=2)
    assert ans.stated is True and "garden" in ans.text
    assert len(ans.support.root.token) > 0

    # True 2-hop composition: apple -> mary gave apple to john -> john is in the garden
    ans2 = mind.ask("where is the apple ?", max_hops=2)
    assert ans2.stated is True and "garden" in ans2.text


def test_mind_with_usvs_decoder_roundtrip(reader):
    from pathlib import Path
    from naomi.decoder import NaomiDecoder
    ckpt = Path(__file__).resolve().parents[1] / "runs" / "naomi_orderer" / "usvs2_best.pt"
    if not ckpt.exists():
        pytest.skip("requires trained runs/naomi_orderer/usvs2_best.pt")
    dec = NaomiDecoder.load(str(ckpt), usvs=reader._sense_space if hasattr(reader, "_sense_space") else None)
    mind = Mind(reader=reader, decoder=dec)
    mind.teach(["jim walked to the house .", "mary found the big bone ."])
    ans = mind.ask("what did mary find ?")
    assert ans.stated is True and ans.text is not None
    assert "bone" in ans.text


