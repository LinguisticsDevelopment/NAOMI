"""Reader: sentence -> ReadResult (a Tree: every non-punctuation token a node, uncommitted senses).

Pattern-free by owner decision: no word lists, regexes or heuristics that encode a language live
here. Language knowledge comes only from (a) the deterministic grammar parser
(``quantum_parser`` + ``grammars/<lang>.json``) and (b) the lexicon. This file (1) normalises text
exactly like the corpus pipeline, (2) runs the parser under a wall-clock cap, (3) builds the tree
from ALL of its hypothesis-graph edges (``naomi.tree.attach_graph``: language-neutral traversal,
the grammar's edge types become the relation labels, anything unattached is marked UNATTACHED and
diagnosed, never repaired), (4) fills lemma / candidate senses (single seam: ``sense_candidates``),
(5) falls back to the stage-A learned encoder (``naomi.encoder.NaomiEncoder``, marked ``encoder``),
(6) caches.
"""

from __future__ import annotations

import json
import os
import signal
import threading
import time
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .tree import ROOT_TOKEN, attach_graph, tree_from_dict, tree_to_dict
from .types import (KIND_NAME, KIND_WORD, REL_ROOT, REL_UNATTACHED, SOURCE_NONE,
                    SOURCE_PARSER, Node, ReadResult, Tree)

CT_DIR = Path(__file__).resolve().parents[2]  # .../consciousness_transformer

PARSER_MAX_HYPOTHESES = 4000
DEFAULT_ENCODER_CKPT = "runs/naomi_encoder/usvs2_best.pt"
FALLBACK_ENCODER_CKPT = "runs/naomi_encoder/main_best.pt"
SOURCE_ENCODER = "encoder"
# tagger categories (the pipeline's own UPOS names) -> WordNet part-of-speech letters (lexicon access)
_WN_POS = {"NOUN": "n", "VERB": "v", "ADJ": "a", "ADV": "r"}
# tagger categories whose tokens are names: variables with no meaning point (owner: numerals too, for now)
_NAME_POS = ("PROPN", "NUM")
_PUNCT_POS = "PUNCT"
FN_PREFIX = "fn."  # id prefix of closed-class lexicon senses (see nsm_ct.ground.usvs)


class _ParserTimeout(Exception):
    pass


def normalize(text: str) -> str:
    """Lowercase + whitespace/punctuation tokenisation, exactly the corpus pipeline's."""
    from nsm_ct.corpus_text import _tokenize_words
    return " ".join(_tokenize_words(text))


# --------------------------------------------------------------------------- wordnet
@lru_cache(maxsize=50000)
def _wn_lemma(token: str, pos: Optional[str]) -> str:
    try:
        from nltk.corpus import wordnet as wn
        for p in ([pos] if pos else ["v", "n", "a", "r"]):
            m = wn.morphy(token, p)
            if m:
                return m
    except Exception:
        pass
    return token


@lru_cache(maxsize=50000)
def _wn_senses(lemma: str, pos: Optional[str]) -> Tuple[str, ...]:
    try:
        from nltk.corpus import wordnet as wn
        ss = []
        if pos:
            ss = list(wn.synsets(lemma, pos=pos))
            if pos == "a":
                ss += list(wn.synsets(lemma, pos="s"))
        rest = [s for s in wn.synsets(lemma) if s not in ss]
        return tuple(s.name() for s in (ss + rest)[:5])
    except Exception:
        return ()


_SENSE_SPACE = None  # the extended (614-axis) USVS the seam consults, loaded once


def _sense_space():
    global _SENSE_SPACE
    if _SENSE_SPACE is None:
        from nsm_ct.ground.usvs import load_usvs
        _SENSE_SPACE = load_usvs(str(CT_DIR / "data" / "usvs"))
    return _SENSE_SPACE


def sense_candidates(token: str, lemma: str, wn_pos: Optional[str], pos: Optional[str] = None,
                     lang: str = "en") -> List[str]:
    """THE single seam for candidate senses (best-first, uncommitted). Called for every non-name
    token, function words included; empty list if the lexicon knows nothing.

    The per-language closed-class lexicon is consulted first through USVS (``senses_of_surface``
    with the node's part of speech as the hint): a word it defines gets its lexicon sense(s)
    (ids carry the lexicon prefix). Every other word keeps its WordNet candidates, best-first."""
    try:
        cands, _ = _sense_space().senses_of_surface(token, pos, lang)
        if cands and all(c.startswith(FN_PREFIX) for c in cands):
            return list(cands)
    except Exception:
        pass
    return list(_wn_senses(lemma, wn_pos))


def make_node(rel: str, token: str, idx: Optional[int], pos: str, label: Optional[str] = None,
              subtypes: Optional[List[str]] = None, lang: str = "en") -> Node:
    token = (token or "").lower()
    if pos in _NAME_POS:
        return Node(rel=rel, token=token, token_index=idx, lemma=token, pos=pos, kind=KIND_NAME,
                    label=label, subtypes=list(subtypes or []))
    lemma_pos = _WN_POS.get(pos) or ("v" if pos == "AUX" else None)
    lemma = _wn_lemma(token, lemma_pos) if lemma_pos else token
    return Node(rel=rel, token=token, token_index=idx, lemma=lemma, pos=pos, kind=KIND_WORD,
                senses=sense_candidates(token, lemma, _WN_POS.get(pos), pos, lang), label=label,
                subtypes=list(subtypes or []))


def synthetic_root() -> Node:
    return Node(rel=REL_ROOT, token=ROOT_TOKEN, token_index=None, lemma=ROOT_TOKEN, pos=ROOT_TOKEN)


class Reader:
    def __init__(self, lang: str = "en", encoder_ckpt: str = DEFAULT_ENCODER_CKPT,
                 parser_seconds: float = 5.0, cache_path: Optional[str] = None,
                 use_parser: bool = True, use_encoder: bool = True):
        self.lang = lang
        self.encoder_ckpt = self._resolve(encoder_ckpt)
        self.parser_seconds = float(parser_seconds)
        self.use_parser, self.use_encoder = use_parser, use_encoder
        self.cache_path = self._resolve(cache_path) if cache_path else None
        self._parser = None
        self._enc = None
        self._cache: Dict[str, dict] = {}
        if self.cache_path and self.cache_path.exists():
            self._load_cache()

    # ---- paths / cache -----------------------------------------------------
    @staticmethod
    def _resolve(p) -> Path:
        p = Path(p)
        return p if p.is_absolute() else CT_DIR / p

    def _load_cache(self) -> None:
        with open(self.cache_path, encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    self._cache[rec["k"]] = rec["v"]
                except Exception:
                    continue

    def _cache_put(self, key: str, val: dict) -> None:
        self._cache[key] = val
        if self.cache_path:  # write-through (append)
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.cache_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"k": key, "v": val}) + "\n")

    def save_cache(self) -> None:
        """Rewrite the (write-through) cache file compactly."""
        if not self.cache_path:
            return
        tmp = self.cache_path.with_suffix(self.cache_path.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            for k, v in self._cache.items():
                f.write(json.dumps({"k": k, "v": v}) + "\n")
        os.replace(tmp, self.cache_path)

    # ---- lazy resources ----------------------------------------------------
    def _get_parser(self):
        if self._parser is None:
            from nsm_ct.input_encoder import ParserInputEncoder
            from nsm_ct.structure import PARSE_LABELS
            from nsm_ct.tokenizer import SimpleTokenizer
            tok = SimpleTokenizer.build([], extra_tokens=list(PARSE_LABELS))
            self._parser = ParserInputEncoder(tok, lang=self.lang)
        return self._parser

    def _get_encoder(self):
        if self._enc is None:
            from .encoder import NaomiEncoder, checkpoint_is_compatible
            usvs = _sense_space()
            candidates = [self.encoder_ckpt]
            fb = self._resolve(FALLBACK_ENCODER_CKPT)
            if self.encoder_ckpt == self._resolve(DEFAULT_ENCODER_CKPT) and fb != self.encoder_ckpt:
                candidates.append(fb)
            for path in candidates:
                if path.exists() and checkpoint_is_compatible(str(path), usvs):
                    self._enc = NaomiEncoder.load(str(path), usvs=usvs)
                    return self._enc
            raise FileNotFoundError(f"no compatible encoder checkpoint found in {[str(p) for p in candidates]}")
        return self._enc

    def tag_full(self, norm: str) -> Tuple[List[str], List[str], List[List[str]]]:
        """(tokens, UPOS tags, tagger subtype names) of a normalised sentence."""
        words = self._get_parser()._tag(norm)
        return ([w.text.lower() for w in words], [w.pos.name for w in words],
                [[getattr(st, "name", str(st)) for st in (w.subtypes or [])] for w in words])

    def tag(self, norm: str) -> Tuple[List[str], List[str]]:
        """(tokens, UPOS tags) of a normalised sentence, from the pipeline's own tagger."""
        t, p, _ = self.tag_full(norm)
        return t, p

    # ---- parser path -------------------------------------------------------
    def _raw_graph(self, norm: str) -> dict:
        """The parser's own hypothesis graph, JSON-able and cached: nodes (index, label, token),
        typed edges (type, parent, child) in the parser's order, and its unconsumed roots.
        ``{"fail": True}`` when the parser raised, hit the cap, or produced no hypothesis."""
        key = "g|" + norm
        if key in self._cache:
            return self._cache[key]
        parser = self._get_parser()
        out: dict = {"fail": True}
        use_alarm = threading.current_thread() is threading.main_thread() and hasattr(signal, "setitimer")
        old = None
        if use_alarm:
            def _h(signum, frame):
                raise _ParserTimeout()
            old = signal.signal(signal.SIGALRM, _h)
            signal.setitimer(signal.ITIMER_REAL, self.parser_seconds + 1.0)
        try:
            graph = parser._parse_graph(norm, max_hypotheses=PARSER_MAX_HYPOTHESES,
                                        max_seconds=self.parser_seconds)
            if graph is not None:
                out = {"fail": False, "nodes": [list(n) for n in graph.nodes],
                       "edges": [list(e) for e in graph.edges], "roots": list(graph.roots)}
        except BaseException as exc:  # noqa: BLE001 -- cap hit, no hypothesis, anything
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
        finally:
            if use_alarm:
                signal.setitimer(signal.ITIMER_REAL, 0)
                signal.signal(signal.SIGALRM, old)
        self._cache_put(key, out)
        return out

    def _from_parser(self, norm: str, sentence: str) -> Optional[Tree]:
        raw = self._raw_graph(norm)
        if raw.get("fail"):
            return None
        tokens, pos, subs = self.tag_full(norm)
        labels = {n[0]: n[1] for n in raw["nodes"]}
        diags: List[dict] = []
        for idx, _lab, tok in raw["nodes"]:
            if not (0 <= idx < len(tokens)) or (tok or "").lower() != tokens[idx]:
                diags.append({"kind": "graph_token_mismatch", "index": idx, "token": tok})

        def mk(i: int) -> Node:
            return make_node(REL_UNATTACHED, tokens[i], i, pos[i], labels.get(i), subs[i], self.lang)

        root, d = attach_graph(tokens, pos, [tuple(e) for e in raw["edges"]], raw["roots"], mk,
                               lambda i: pos[i] == _PUNCT_POS)
        return Tree(sentence=sentence, root=root, source=SOURCE_PARSER, diagnostics=diags + d)

    # ---- encoder path / public ---------------------------------------------
    def _cached_tree(self, kind: str, sentence: str, build) -> Optional[Tree]:
        key = f"{kind}|{sentence}"
        if key not in self._cache:
            t = build()
            self._cache_put(key, {"tree": tree_to_dict(t) if t is not None else None})
        d = self._cache[key]["tree"]
        return tree_from_dict(d) if d is not None else None

    def read_parser(self, sentence: str, sentence_index=None) -> Optional[ReadResult]:
        """Parser-only reading, or None if the parser failed (error, cap, no hypothesis)."""
        t0 = time.perf_counter()
        t = self._cached_tree("tp2", sentence, lambda: self._from_parser(normalize(sentence), sentence))
        if t is None:
            return None
        return ReadResult(sentence=sentence, tree=t, source=SOURCE_PARSER, seconds=time.perf_counter() - t0)

    def read_encoder(self, sentence: str, sentence_index=None) -> ReadResult:
        """Stage-A learned encoder reading (single-root Tree with all non-PUNCT tokens)."""
        def build():
            enc = self._get_encoder()
            norm = normalize(sentence)
            tokens, pos, subs = self.tag_full(norm)
            from .encoder import TokenInfo
            infos = []
            for i, t in enumerate(tokens):
                if pos[i] == _PUNCT_POS:
                    infos.append(TokenInfo(t, pos[i], list(subs[i]), KIND_WORD, [], t))
                else:
                    n = make_node(REL_UNATTACHED, t, i, pos[i], None, subs[i], self.lang)
                    infos.append(TokenInfo(t, pos[i], list(subs[i]), n.kind, list(n.senses), n.lemma))
            if not any(inf.is_node for inf in infos):
                return None
            return enc.decode_infos(sentence, infos)[0].tree
        t0 = time.perf_counter()
        try:
            t = self._cached_tree("te2", sentence, build)
        except Exception:
            t = None
        if t is None:
            return ReadResult(sentence=sentence, source=SOURCE_NONE, seconds=time.perf_counter() - t0)
        return ReadResult(sentence=sentence, tree=t, source=SOURCE_ENCODER, seconds=time.perf_counter() - t0)

    def read(self, sentence: str, sentence_index=None) -> ReadResult:
        """Parser tree; the stage-A encoder's tree if the parser fails."""
        if self.use_parser:
            rr = self.read_parser(sentence, sentence_index)
            if rr is not None:
                return rr
        if self.use_encoder:
            rr = self.read_encoder(sentence, sentence_index)
            if rr.tree is not None:
                return rr
        return ReadResult(sentence=sentence, source=SOURCE_NONE)

    def read_question(self, question: str) -> ReadResult:
        """Alias of :meth:`read`: questions get no special treatment here."""
        return self.read(question)
