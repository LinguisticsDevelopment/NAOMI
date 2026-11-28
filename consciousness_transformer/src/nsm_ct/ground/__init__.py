"""USVS v2 grounding substrate: NSM-free interpretable semantic coordinate space.

Three orthogonal named axis blocks:
- Block A: closed-class operator/grammatical axes (read from data, zero on open-class content senses)
- Block B: taxonomic & domain category axes (`lex:`, IC-weighted `anc:`, inherited `attr:`)
- Block C: signed WordNet bipolar scales (`scale:`, zero English cue words)
"""

from __future__ import annotations

from .normalize import cosine
from .relations import ANTONYM_TIERS, DEFAULT_ANTONYM_TIERS
from .usvs import (
    DEFAULT_LEXICON_LANGS,
    SCHEMA_VERSION,
    USVS,
    build_usvs,
    export_dictionary,
    load_lexicon,
    load_usvs,
    save_usvs,
)

__all__ = [
    "ANTONYM_TIERS",
    "DEFAULT_ANTONYM_TIERS",
    "DEFAULT_LEXICON_LANGS",
    "SCHEMA_VERSION",
    "USVS",
    "build_usvs",
    "cosine",
    "export_dictionary",
    "load_lexicon",
    "load_usvs",
    "save_usvs",
]
