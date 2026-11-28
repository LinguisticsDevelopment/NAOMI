"""Deterministic prose sentence-splitting and corpus-style tokenization."""

from __future__ import annotations

import os
from typing import List

CORPUS_MAX_HYPOTHESES = 4000
CORPUS_MAX_PARSE_SECONDS = float(os.environ.get("CORPUS_MAX_PARSE_SECONDS", "10.0"))

_ABBREV = {"mr", "mrs", "ms", "dr", "st", "jr", "sr", "vs", "etc", "no", "prof", "capt", "gen", "col"}
_SENT_END_CHARS = ".!?"
_CONTRACTION_SUFFIXES = ("n't", "'s", "'re", "'ve", "'ll", "'d", "'m")


def _split_raw_sentences(text: str) -> List[str]:
    """Deterministic sentence splitter over raw (un-tokenized) prose."""
    normalized = " ".join(text.split())
    if not normalized:
        return []
    parts: List[str] = []
    buf = []
    i = 0
    n = len(normalized)
    while i < n:
        ch = normalized[i]
        buf.append(ch)
        if ch in _SENT_END_CHARS:
            j = i + 1
            while j < n and normalized[j] in _SENT_END_CHARS + '"\'':
                buf.append(normalized[j])
                j += 1
            i = j
            word = "".join(buf).strip()
            last_word = word.rstrip(_SENT_END_CHARS + '"\'').split(" ")[-1].lower()
            at_end = i >= n
            next_is_space = i < n and normalized[i] == " "
            if last_word in _ABBREV and not at_end:
                continue
            if at_end or next_is_space:
                parts.append(word)
                buf = []
            continue
        i += 1
    if buf:
        tail = "".join(buf).strip()
        if tail:
            parts.append(tail)
    return [p for p in parts if p]


def _tokenize_words(raw_sentence: str) -> List[str]:
    """Lowercase + split off contractions/punctuation as their own tokens."""
    text = raw_sentence.lower()
    text = text.replace("‘", "'").replace("’", "'")
    text = text.replace("“", '"').replace("”", '"')
    text = text.replace("--", " -- ")
    for suf in _CONTRACTION_SUFFIXES:
        text = text.replace(suf, " " + suf)
    for ch in ".,!?;:()\"":
        text = text.replace(ch, f" {ch} ")
    return text.split()


def iter_sentences(text: str) -> List[str]:
    """Raw prose -> normalized space-separated sentence strings."""
    out = []
    for raw in _split_raw_sentences(text):
        toks = _tokenize_words(raw)
        if toks:
            out.append(" ".join(toks))
    return out
