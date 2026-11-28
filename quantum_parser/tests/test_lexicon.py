"""Tests for the WordNet-generated open-class lexicon layer in pos_tagger.

These lock the M41 contract: closed-class hand entries keep precedence, the
lexicon fills open-class coverage with frequency-ordered multi-POS entries +
morphological subtypes, and everything degrades gracefully if the artifact is
missing (see _load_lexicon).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from parser.data_structures import Word
from parser.enums import SubType, Tag
from parser.pos_tagger import (
    WORD_TAG_DICT,
    get_possible_tags,
    lexicon_entry,
    lexicon_subtypes,
    simple_tag,
    tag_words,
)


def test_lexicon_loads_and_has_open_class_coverage():
    assert lexicon_entry("zeppelin")[0][0] == Tag.NOUN
    assert lexicon_entry("wombat")[0][0] == Tag.NOUN


def test_past_participles_carry_the_passive_anchor_flag():
    for w in ("moved", "broken", "carried", "eaten"):
        assert SubType.PAST_PARTICIPLE in lexicon_subtypes(w, Tag.VERB), w


def test_third_person_verbs_get_agreement_subtypes():
    subs = lexicon_subtypes("thinks", Tag.VERB)
    assert SubType.THIRD_PERSON in subs and SubType.SINGULAR in subs


def test_plural_nouns_flagged():
    assert SubType.PLURAL in lexicon_subtypes("tables", Tag.NOUN)
    assert SubType.PLURAL in lexicon_subtypes("children", Tag.NOUN)  # irregular


def test_closed_class_dict_keeps_precedence():
    # "will" is a WordNet noun/verb but the hand dict says modal AUX — and wins.
    assert simple_tag("will") == Tag.AUX
    # Closed-class words never branch in the lattice.
    assert get_possible_tags(Word("behind", Tag.ADP, [])) == [Tag.ADP]


def test_new_prepositions_present():
    for p in ("behind", "beside", "above", "below", "onto", "against"):
        assert WORD_TAG_DICT[p] == Tag.ADP, p


def test_multi_pos_words_branch_in_the_lattice():
    tags = get_possible_tags(Word("shed", simple_tag("shed"), []))
    assert Tag.NOUN in tags and Tag.VERB in tags


def test_tag_words_merges_lexicon_subtypes():
    (w,) = tag_words(["broken"])
    assert w.pos == Tag.VERB
    assert SubType.PAST_PARTICIPLE in w.subtypes


def test_capitalized_names_stay_propn_even_if_lexicon_knows_them():
    # "Bill" the name must not become NOUN/VERB via the lexicon.
    assert simple_tag("Bill") == Tag.PROPN


def test_cvc_doubling_and_non_doubling_verbs_in_lexicon():
    for w in ("stopped", "planned", "begged", "punched", "happened", "listened", "clattered", "entered", "engraved"):
        entry = lexicon_entry(w)
        assert entry and entry[0][0] == Tag.VERB, (w, entry)
        assert SubType.PAST_PARTICIPLE in lexicon_subtypes(w, Tag.VERB), w

    for w in ("stopping", "planning", "running", "begging", "happening", "listening"):
        entry = lexicon_entry(w)
        assert entry and entry[0][0] == Tag.VERB, (w, entry)
        assert SubType.PARTICIPLE in lexicon_subtypes(w, Tag.VERB), w

    # Bogus double-consonant forms from the old naive CVC rule must not exist.
    for bogus in ("happenned", "happenning", "listenned", "listenning", "clatterred", "enterred"):
        assert lexicon_entry(bogus) is None, bogus


def test_sample_words_and_sentence_tagging():
    from parser.pos_tagger import is_bare_name_token, tag_sentence

    words = tag_sentence("jim ate the bone .")
    assert [(w.text, w.pos, w.subtypes) for w in words] == [
        ("jim", Tag.PROPN, []),
        ("ate", Tag.VERB, [SubType.PAST_PARTICIPLE]),
        ("the", Tag.DET, []),
        ("bone", Tag.NOUN, []),
        (".", Tag.PUNCT, [SubType.TERMINAL]),
    ]
    assert is_bare_name_token("jim")
    assert not is_bare_name_token("stopped")
    assert not is_bare_name_token("dogs")

    assert simple_tag("punches") == Tag.VERB
    assert SubType.THIRD_PERSON in lexicon_subtypes("punches", Tag.VERB)
    assert simple_tag("dogs") == Tag.NOUN
    assert SubType.PLURAL in lexicon_subtypes("dogs", Tag.NOUN)
    assert simple_tag("happy") == Tag.ADJ
    assert simple_tag("quickly") == Tag.ADV
    assert simple_tag("driest") == Tag.ADJ
    assert simple_tag("happier") == Tag.ADJ

