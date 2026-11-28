"""Build quantum_parser's English open-class tag lexicon from WordNet.

Generates ``quantum_parser/data/en_lexicon.json.gz`` from NLTK WordNet:
- every single-word English lemma across noun/verb/adj/adv, ordered by SemCor
  corpus frequency (``lemma.count() * 10 + n_senses``) so entry [0] is the
  context-free default tag;
- irregular inflections from WordNet's exception maps (``wn._exception_map``);
- regular inflections (noun plurals, 3sg present verbs, ``-ing`` participles,
  ``-ed`` past/past-participles) with morphological subtypes:
  ``PLURAL``, ``SINGULAR`` + ``THIRD_PERSON``, ``PARTICIPLE``, ``PAST_PARTICIPLE``.

Unlike the legacy generator, ``_doubles_final`` restricts final-consonant
doubling to bases attested with doubled forms in WordNet's verb exception
map or monosyllabic CVC bases (fixing multi-syllable unstressed stems such as
``happen -> happened``, ``listen -> listened``, ``clatter -> clattered``,
``open -> opened``, ``enter -> entered``).

Run:
    python scripts/build_en_lexicon.py [--out PATH]
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys
from collections import defaultdict
from typing import Set

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from nltk.corpus import wordnet as wn  # noqa: E402

_VOWELS = frozenset("aeiou")
WN_POS_TO_TAG = {"n": "NOUN", "v": "VERB", "a": "ADJ", "s": "ADJ", "r": "ADV"}


def _ok_word(w: str) -> bool:
    return w.isalpha() and w.isascii() and len(w) > 1


def _is_vowel_at(w: str, idx: int) -> bool:
    ch = w[idx]
    if ch == "u" and idx > 0 and w[idx - 1] == "q":
        return False
    if ch in _VOWELS:
        return True
    if ch == "y" and idx > 0 and w[idx - 1] not in _VOWELS:
        return idx + 1 == len(w) or w[idx + 1] not in _VOWELS
    return False


def _syllable_count(word: str) -> int:
    count = 0
    in_vowel = False
    for i in range(len(word)):
        v = _is_vowel_at(word, i)
        if v and not in_vowel:
            count += 1
        in_vowel = v
    return count


def _exception_doubling_bases() -> Set[str]:
    """Return verb bases attested with a doubled final consonant in WordNet's verb.exc."""
    bases: Set[str] = set()
    for inflected, base_list in wn._exception_map["v"].items():
        inf = inflected.lower()
        for base in base_list:
            b = base.lower()
            if len(b) < 2 or not _ok_word(b):
                continue
            dbl = b[-1] * 2
            if (inf.endswith("ed") and inf[:-2].endswith(dbl)) or (
                inf.endswith("ing") and inf[:-3].endswith(dbl)
            ):
                bases.add(b)
    return bases


def _doubles_final(base: str, exc_doubles: Set[str]) -> bool:
    """True when *base* doubles its final consonant before -ed / -ing."""
    if base in exc_doubles:
        return True
    if len(base) < 3:
        return False
    if _syllable_count(base) != 1:
        return False
    c = base[-1]
    if c in _VOWELS or c in "wxy":
        return False
    return _is_vowel_at(base, len(base) - 2) and not _is_vowel_at(base, len(base) - 3)


def plural(noun: str) -> str:
    if noun.endswith("y") and noun[-2] not in _VOWELS:
        return noun[:-1] + "ies"
    if noun.endswith(("s", "x", "z", "ch", "sh")):
        return noun + "es"
    return noun + "s"


def third_sg(verb: str) -> str:
    return plural(verb)


def ing_form(verb: str, exc_doubles: Set[str]) -> str:
    if verb.endswith("ie"):
        return verb[:-2] + "ying"
    if verb.endswith("e") and not verb.endswith("ee"):
        return verb[:-1] + "ing"
    if _doubles_final(verb, exc_doubles):
        return verb + verb[-1] + "ing"
    return verb + "ing"


def past_form(verb: str, exc_doubles: Set[str]) -> str:
    if verb.endswith("e"):
        return verb + "d"
    if verb.endswith("y") and verb[-2] not in _VOWELS:
        return verb[:-1] + "ied"
    if _doubles_final(verb, exc_doubles):
        return verb + verb[-1] + "ed"
    return verb + "ed"


def build() -> dict:
    # word -> tag -> [freq, set(subtypes)]
    acc: dict = defaultdict(lambda: defaultdict(lambda: [0, set()]))
    exc_doubles = _exception_doubling_bases()

    def add(word: str, tag: str, freq: int, subtypes: tuple = ()) -> None:
        cell = acc[word][tag]
        cell[0] += freq
        cell[1].update(subtypes)

    for pos in ("n", "v", "a", "r"):
        tag = WN_POS_TO_TAG[pos]
        for lemma_name in wn.all_lemma_names(pos=pos):
            w = lemma_name.lower()
            if not _ok_word(w):
                continue
            freq = 0
            n_senses = 0
            for syn in wn.synsets(w, pos=pos):
                for lem in syn.lemmas():
                    if lem.name().lower() == w:
                        freq += lem.count()
                        n_senses += 1
            add(w, tag, freq * 10 + n_senses)

    for pos, tag, subtypes in (
        ("n", "NOUN", ("PLURAL",)),
        ("v", "VERB", ("PAST_PARTICIPLE",)),
    ):
        for inflected, bases in wn._exception_map[pos].items():
            w = inflected.lower()
            if not _ok_word(w):
                continue
            base_freq = max(
                (acc[b.lower()][tag][0] for b in bases if b.lower() in acc),
                default=1,
            )
            add(w, tag, max(base_freq, 1), subtypes)

    nouns = [(w, tags["NOUN"][0]) for w, tags in list(acc.items()) if "NOUN" in tags]
    verbs = [(w, tags["VERB"][0]) for w, tags in list(acc.items()) if "VERB" in tags]
    for w, freq in nouns:
        add(plural(w), "NOUN", max(freq, 1), ("PLURAL",))
    for w, freq in verbs:
        f = max(freq, 1)
        add(third_sg(w), "VERB", f, ("THIRD_PERSON", "SINGULAR"))
        add(ing_form(w, exc_doubles), "VERB", f, ("PARTICIPLE",))
        add(past_form(w, exc_doubles), "VERB", f, ("PAST_PARTICIPLE",))

    out = {}
    for w, tags in acc.items():
        ordered = sorted(tags.items(), key=lambda kv: -kv[1][0])
        out[w] = [[tag, sorted(subs)] for tag, (freq, subs) in ordered]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    default_out = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..",
        "data",
        "en_lexicon.json.gz",
    )
    out_path = args.out or default_out

    lex = build()
    payload = json.dumps(
        lex, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with gzip.GzipFile(out_path, "wb", mtime=0) as f:
        f.write(payload)

    fp = hashlib.sha256(payload).hexdigest()[:16]
    n_multi = sum(1 for v in lex.values() if len(v) > 1)
    print(
        f"entries: {len(lex)}  multi-POS: {n_multi}  "
        f"gz size: {os.path.getsize(out_path) / 1e6:.2f} MB  fingerprint: {fp}"
    )
    for probe in (
        "stop", "stopped", "stopping", "plan", "planned", "planning",
        "run", "running", "beg", "begged", "begging",
        "punch", "punches", "punched", "happen", "happened", "happening",
        "listen", "listened", "listening", "clatter", "clattered",
        "engraved", "dogs", "happy", "quickly",
    ):
        print(f"  {probe}: {lex.get(probe)}")


if __name__ == "__main__":
    main()
