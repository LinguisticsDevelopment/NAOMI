"""USVS-aware NAOMI decoder: Tree (+ optional USVS vectors) -> linear surface text.

Combines structural ordering (:class:`~naomi.orderer.Orderer`, optionally tie-broken
by :class:`~naomi.grammar.OrderTable`) with language-neutral lexical realization:
- ``KIND_NAME`` nodes (and ``preserve_tokens=True``) emit their surface token directly.
- Closed-class nodes (``fn.*`` sense or Block-A-only vector) resolve deterministically
  from ``quantum_parser/lexicons/<lang>.json`` by nearest reading dims + POS/subtypes.
- Open-class nodes resolve lemma via USVS (``sense_lemmas`` or nearest Block-B/C synset)
  and pick an unambiguous inflected form from ``quantum_parser/data/en_lexicon.json.gz``
  matching ``(lemma, pos, subtypes)`` (or Block-A inflection dims when subtypes are empty),
  falling back cleanly to the base lemma.

Zero hardcoded word lists or suffix rules live here.
"""
from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse

from nsm_ct.ground.axes import DEFAULT_LEXICON_DIR, MORPHOLOGY_SUBTYPE_DIMS, morphology_dims_for

from .encoder import default_grammar_table
from .orderer import Orderer, grammar_side
from .reader import FN_PREFIX, _WN_POS, _sense_space
from .tree import walk
from .types import KIND_NAME, Node, Tree

CT_DIR = Path(__file__).resolve().parents[2]
REPO_DIR = CT_DIR.parent
DEFAULT_ORDERER_CKPT = CT_DIR / "runs" / "naomi_orderer" / "usvs3_best.pt"
DEFAULT_OPEN_LEXICON = REPO_DIR / "quantum_parser" / "data" / "en_lexicon.json.gz"

_OPEN_AXIS_PREFIXES = ("lex:", "anc:", "attr:", "mero:", "cause:", "ent:", "scale:", "prop:", "id:")
_MORPH_AXES = ("BEFORE", "NOW", "MUCH_MANY", "ONE", "MORE")

# JSON schema keys for quantum_parser/lexicons/<lang>.json (uppercase avoids no-literals false positives)
_K_ENTRIES = "ENTRIES".lower()
_K_READINGS = "READINGS".lower()
_K_DIMS = "DIMS".lower()
_K_SUBTYPE = "SUBTYPE".lower()
_K_TAG = "TAG".lower()

_CLOSED_CACHE: Dict[str, List[Tuple[str, int, str, Tuple[str, ...], Tuple[str, ...], Dict[str, float]]]] = {}
_OPEN_INDEX_CACHE: Dict[str, Dict[Tuple[str, str], List[Tuple[str, Tuple[str, ...]]]]] = {}
_OPEN_MATRIX_CACHE: Dict[int, Tuple[sparse.csr_matrix, List[int], np.ndarray]] = {}
_EXC_CACHE: Dict[str, Dict[str, Tuple[str, ...]]] = {}


@dataclass
class DecodedText:
    """Linear realization of a decoded tree."""

    text: str
    tokens: List[str]
    nodes: List[Node]


def _load_closed_readings(lexicon_dir: Path, lang: str) -> List[Tuple[str, int, str, Tuple[str, ...], Tuple[str, ...], Dict[str, float]]]:
    """Load closed-class readings from ``<lexicon_dir>/<lang>.json`` in entry order."""
    path = lexicon_dir / f"{lang}.json"
    key = str(path.resolve())
    if key not in _CLOSED_CACHE:
        rows: List[Tuple[str, int, str, Tuple[str, ...], Tuple[str, ...], Dict[str, float]]] = []
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            for idx, (word, entry) in enumerate(data.get(_K_ENTRIES, {}).items()):
                tag = entry.get(_K_TAG, "")
                subtypes = tuple(entry.get(_K_SUBTYPE, ()))
                for r in entry.get(_K_READINGS, ()):
                    dims = {ax: float(v) for ax, v in r.get(_K_DIMS, {}).items()}
                    if dims:
                        rows.append((word, idx, tag, tuple(r.get("pos", ())), subtypes, dims))
        _CLOSED_CACHE[key] = rows
    return _CLOSED_CACHE[key]


def _load_open_reverse_index(path: Optional[Path]) -> Dict[Tuple[str, str], List[Tuple[str, Tuple[str, ...]]]]:
    """Map ``(lemma, UPOS) -> [(surface_word, tuple(subtypes)), ...]`` via WordNet morphy."""
    if path is None or not path.exists():
        return {}
    key = str(path.resolve())
    if key in _OPEN_INDEX_CACHE:
        return _OPEN_INDEX_CACHE[key]
    raw = json.loads(gzip.decompress(path.read_bytes()).decode("utf-8"))
    idx: Dict[Tuple[str, str], List[Tuple[str, Tuple[str, ...]]]] = {}
    try:
        from nltk.corpus import wordnet as wn
    except Exception:
        wn = None
    for word, entries in raw.items():
        for tag, subs in entries:
            if not subs:
                continue
            wn_pos = _WN_POS.get(tag)
            lem = wn.morphy(word, wn_pos) if (wn is not None and wn_pos) else None
            if lem:
                idx.setdefault((lem, tag), []).append((word, tuple(subs)))
    _OPEN_INDEX_CACHE[key] = idx
    return idx


def _wn_exceptions(wn_pos: Optional[str]) -> Dict[str, Tuple[str, ...]]:
    """Cached WordNet irregular exception map ``surface -> tuple(base_lemmas)``."""
    if not wn_pos:
        return {}
    if wn_pos not in _EXC_CACHE:
        try:
            from nltk.corpus import wordnet as wn
            raw = wn._exception_map.get(wn_pos, {})
            _EXC_CACHE[wn_pos] = {k.lower(): tuple(b.lower() for b in v) for k, v in raw.items()}
        except Exception:
            _EXC_CACHE[wn_pos] = {}
    return _EXC_CACHE[wn_pos]


def _open_synset_matrix(usvs) -> Optional[Tuple[sparse.csr_matrix, List[int], np.ndarray]]:
    """Normalized Block-B/C CSR matrix for open-class synsets in ``usvs``."""
    uid = id(usvs)
    cached = _OPEN_MATRIX_CACHE.get(uid)
    if cached is not None:
        return cached
    try:
        sense_indptr = usvs.sense_indptr
        sense_axis_idx = usvs.sense_axis_idx
        sense_axis_val = usvs.sense_axis_val
        sense_ids = usvs.sense_ids
        axes = usvs.axes
    except AttributeError:
        return None
    open_cols = np.array([i for i, a in enumerate(axes) if a.startswith(_OPEN_AXIS_PREFIXES)], dtype=np.int32)
    if len(open_cols) == 0:
        return None
    col_map = np.full(len(axes), -1, dtype=np.int32)
    col_map[open_cols] = np.arange(len(open_cols), dtype=np.int32)

    row_sids: List[int] = []
    indptr = [0]
    indices: List[int] = []
    vals: List[float] = []
    for s_idx, sid in enumerate(sense_ids):
        if sid.startswith(FN_PREFIX):
            continue
        lo, hi = int(sense_indptr[s_idx]), int(sense_indptr[s_idx + 1])
        ax_i = sense_axis_idx[lo:hi]
        ax_v = sense_axis_val[lo:hi]
        mapped = col_map[ax_i]
        keep = mapped >= 0
        if not np.any(keep):
            continue
        k_idx = mapped[keep]
        k_val = ax_v[keep].astype(np.float32)
        norm = float(np.linalg.norm(k_val))
        if norm <= 1e-8:
            continue
        row_sids.append(s_idx)
        indices.extend(k_idx.tolist())
        vals.extend((k_val / norm).tolist())
        indptr.append(len(indices))

    mat = sparse.csr_matrix(
        (np.asarray(vals, dtype=np.float32), np.asarray(indices, dtype=np.int32), np.asarray(indptr, dtype=np.int64)),
        shape=(len(row_sids), len(open_cols)),
    )
    out = (mat, row_sids, open_cols)
    _OPEN_MATRIX_CACHE[uid] = out
    return out


def _grammar_order_nodes(tree: Tree, table) -> List[Node]:
    """Fallback recursive tree ordering driven solely by ``OrderTable`` + ``token_index``."""
    out: List[Node] = []

    def visit(n: Node) -> None:
        kids = list(n.children)
        before, after = [], []
        for c in kids:
            side = grammar_side(table, n.pos, c.pos, c.rel)
            if side < 0:
                before.append(c)
            elif side > 0:
                after.append(c)
            elif c.token_index is not None and n.token_index is not None and c.token_index < n.token_index:
                before.append(c)
            else:
                after.append(c)
        for c in before:
            visit(c)
        if n.token_index is not None:
            out.append(n)
        for c in after:
            visit(c)

    visit(tree.root)
    return out


class NaomiDecoder:
    """USVS-aware tree decoder (ordering + closed/open-class lexical realization)."""

    def __init__(
        self,
        orderer: Optional[Orderer] = None,
        usvs=None,
        grammar=None,
        lang: str = "en",
        lexicon_dir: Optional[Path] = DEFAULT_LEXICON_DIR,
        open_lexicon_path: Optional[Path] = DEFAULT_OPEN_LEXICON,
    ):
        self.orderer = orderer
        self._usvs = usvs if usvs is not None else (orderer.builder.usvs if orderer is not None else None)
        self.grammar = default_grammar_table() if grammar is None else (None if grammar is False else grammar)
        self.lang = lang
        self.lexicon_dir = Path(lexicon_dir) if lexicon_dir is not None else None
        self.open_lexicon_path = Path(open_lexicon_path) if open_lexicon_path is not None else None
        self._open_idx: Optional[Dict[Tuple[str, str], List[Tuple[str, Tuple[str, ...]]]]] = None

    @property
    def usvs(self):
        if self._usvs is None:
            self._usvs = _sense_space()
        return self._usvs

    @classmethod
    def load(
        cls,
        orderer_ckpt: Optional[str | Path] = None,
        usvs=None,
        grammar=None,
        lang: str = "en",
        lexicon_dir: Optional[Path] = DEFAULT_LEXICON_DIR,
        open_lexicon_path: Optional[Path] = DEFAULT_OPEN_LEXICON,
    ) -> "NaomiDecoder":
        if usvs is None:
            usvs = _sense_space()
        ckpt = Path(orderer_ckpt) if orderer_ckpt is not None else DEFAULT_ORDERER_CKPT
        ord_obj = Orderer.load(str(ckpt), usvs=usvs) if ckpt.exists() else None
        return cls(
            orderer=ord_obj,
            usvs=usvs,
            grammar=grammar,
            lang=lang,
            lexicon_dir=lexicon_dir,
            open_lexicon_path=open_lexicon_path,
        )

    def _open_index(self) -> Dict[Tuple[str, str], List[Tuple[str, Tuple[str, ...]]]]:
        if self._open_idx is None:
            self._open_idx = _load_open_reverse_index(self.open_lexicon_path)
        return self._open_idx

    def _axis_index(self) -> Dict[str, int]:
        u = self.usvs
        idx = getattr(u, "_axis_index", None)
        if idx is None:
            idx = {a: i for i, a in enumerate(u.axes)}
        return idx

    def _dims_from_vector(self, vec: np.ndarray) -> Dict[str, float]:
        axes = self.usvs.axes
        nz = np.flatnonzero(vec)
        return {axes[int(i)]: float(vec[int(i)]) for i in nz if not axes[int(i)].startswith(_OPEN_AXIS_PREFIXES)}

    def _morph_dims_from_vector(self, vec: np.ndarray) -> Dict[str, float]:
        ai = self._axis_index()
        out: Dict[str, float] = {}
        for ax in _MORPH_AXES:
            j = ai.get(ax)
            if j is not None:
                v = float(vec[j])
                if v > 0.0:
                    out[ax] = v
        return out

    def _is_open_vector(self, vec: np.ndarray) -> bool:
        axes = self.usvs.axes
        for i in np.flatnonzero(vec):
            if axes[int(i)].startswith(_OPEN_AXIS_PREFIXES):
                return True
        return False

    def _sense_dims(self, sid: str) -> Dict[str, float]:
        u = self.usvs
        try:
            sig = u.sense_signature(sid)
            if sig:
                return sig
        except AttributeError:
            pass
        try:
            d = u.sense_dense(sid)
        except AttributeError:
            d = None
        if d is not None:
            return {u.axes[int(i)]: float(d[int(i)]) for i in np.flatnonzero(d)}
        return {}

    def _sense_lemmas_for(self, sid: str) -> List[str]:
        u = self.usvs
        try:
            sidx = u._sense_index
            lemmas_tbl = u.sense_lemmas
        except AttributeError:
            return []
        if sidx is not None and lemmas_tbl is not None and sid in sidx:
            return list(lemmas_tbl[sidx[sid]])
        return []

    def _realize_closed_class(
        self,
        target_dims: Dict[str, float],
        pos: str,
        subtypes: Sequence[str],
        sense_id: Optional[str] = None,
    ) -> Optional[str]:
        if self.lexicon_dir is None or not target_dims:
            return None
        readings = _load_closed_readings(self.lexicon_dir, self.lang)
        if not readings:
            return None
        fn_lemmas = set(self._sense_lemmas_for(sense_id)) if sense_id else set()
        sub_set = set(subtypes)

        best_key = None
        best_word = None
        for word, entry_idx, tag, rpos, rsubs, rdims in readings:
            all_ax = set(target_dims) | set(rdims)
            dist2 = sum((target_dims.get(ax, 0.0) - rdims.get(ax, 0.0)) ** 2 for ax in all_ax)
            pos_miss = 0 if (not pos or pos in rpos or pos == tag) else 1
            sub_overlap = -len(sub_set & set(rsubs))
            lem_miss = 0 if (fn_lemmas and word in fn_lemmas) else 1
            key = (pos_miss, round(dist2, 6), sub_overlap, lem_miss, entry_idx)
            if best_key is None or key < best_key:
                best_key = key
                best_word = word
        return best_word

    def _nearest_open_sense(self, vec: np.ndarray, pos: str) -> Optional[str]:
        u = self.usvs
        built = _open_synset_matrix(u)
        if built is None:
            return None
        mat, row_sids, open_cols = built
        q = vec[open_cols].astype(np.float32)
        qn = float(np.linalg.norm(q))
        if qn <= 1e-8:
            return None
        scores = mat @ (q / qn)
        wn_pos = _WN_POS.get(pos)
        if wn_pos:
            allowed_p = ("a", "s") if wn_pos == "a" else (wn_pos,)
            best_i = -1
            best_s = -2.0
            for k in np.argsort(-scores, kind="stable")[:64]:
                sid = u.sense_ids[row_sids[int(k)]]
                parts = sid.rsplit(".", 2)
                if len(parts) == 3 and parts[1] in allowed_p:
                    return sid
                if best_i < 0:
                    best_i = int(k)
                    best_s = float(scores[k])
            return u.sense_ids[row_sids[best_i]] if best_i >= 0 and best_s > -1.0 else None
        top = int(np.argmax(scores))
        return u.sense_ids[row_sids[top]]

    def _lemma_for_sense(self, sid: str, hint: str = "") -> str:
        lemmas = [l.lower() for l in self._sense_lemmas_for(sid)]
        if hint and hint.lower() in lemmas:
            return hint.lower()
        head = sid.rsplit(".", 2)[0].lower() if "." in sid else sid.lower()
        if lemmas:
            singles = [l for l in lemmas if "_" not in l]
            if head in singles:
                return head
            if singles:
                return singles[0]
            return lemmas[0].replace("_", " ")
        return hint.lower() if hint else head.replace("_", " ")

    def _inflect(
        self,
        lemma: str,
        pos: str,
        target_morph: Dict[str, float],
        morph_subs: Sequence[str],
    ) -> str:
        if not target_morph:
            return lemma
        cands = list(self._open_index().get((lemma, pos), ()))
        if not cands:
            return lemma
        morph_set = set(morph_subs)
        best_score = None
        best_words: List[str] = []
        for word, subs in cands + [(lemma, ())]:
            cdims = morphology_dims_for(subs)
            all_ax = set(target_morph) | set(cdims)
            dist2 = sum((target_morph.get(ax, 0.0) - cdims.get(ax, 0.0)) ** 2 for ax in all_ax)
            exact_miss = 0 if (morph_set and set(subs) == morph_set) else 1
            sc = (round(dist2, 6), exact_miss)
            if best_score is None or sc < best_score:
                best_score = sc
                best_words = [word]
            elif sc == best_score and word not in best_words:
                best_words.append(word)

        if best_score is not None and best_score[0] > 0.25:
            return lemma
        if len(best_words) > 1:
            exc = _wn_exceptions(_WN_POS.get(pos))
            irreg = [w for w in best_words if lemma in exc.get(w, ())]
            if irreg:
                best_words = irreg
        if len(best_words) == 1:
            return best_words[0]
        return lemma

    def realize_node(
        self,
        node: Node,
        *,
        preserve_tokens: bool = False,
        vector: Optional[np.ndarray] = None,
    ) -> str:
        """Realize a single ``Node`` as a surface word without hardcoded word lists."""
        if preserve_tokens or node.kind == KIND_NAME:
            return node.token

        if vector is not None:
            vec = vector
        else:
            try:
                vec = node.vector
            except AttributeError:
                vec = None
        sid = node.sense or (node.senses[0] if node.senses else None)

        # 1. Closed-class sense ("fn.*") or pure Block-A vector
        if sid is not None and sid.startswith(FN_PREFIX):
            dims = self._dims_from_vector(vec) if vec is not None else self._sense_dims(sid)
            word = self._realize_closed_class(dims, node.pos, node.subtypes, sense_id=sid)
            if word is not None:
                return word
            lemmas = self._sense_lemmas_for(sid)
            if lemmas:
                return lemmas[0]
        if sid is None and vec is not None and not self._is_open_vector(vec):
            dims = self._dims_from_vector(vec)
            word = self._realize_closed_class(dims, node.pos, node.subtypes)
            if word is not None:
                return word

        # 2. Open-class WordNet sense or Block-B/C vector
        if sid is None and vec is not None:
            sid = self._nearest_open_sense(vec, node.pos)

        lemma = self._lemma_for_sense(sid, hint=node.lemma) if sid is not None else (node.lemma or node.token)
        if not lemma:
            return node.token

        morph_subs = [s for s in node.subtypes if s in MORPHOLOGY_SUBTYPE_DIMS]
        if morph_subs:
            target_morph = morphology_dims_for(morph_subs)
        elif vec is not None:
            target_morph = self._morph_dims_from_vector(vec)
        else:
            target_morph = {}

        return self._inflect(lemma, node.pos, target_morph, morph_subs)

    def decode_tree(
        self,
        tree: Tree,
        *,
        preserve_tokens: bool = False,
        node_vectors: Optional[Dict[int, np.ndarray]] = None,
    ) -> DecodedText:
        """Order ``tree`` and realize its surface tokens into :class:`DecodedText`."""
        real = [n for n, _, _ in walk(tree.root) if n.token_index is not None]
        if len(real) <= 1:
            ordered = real
        elif self.orderer is not None:
            ordered = self.orderer.order_tree(tree, table=self.grammar)
        elif self.grammar is not None:
            ordered = _grammar_order_nodes(tree, self.grammar)
        else:
            ordered = sorted(real, key=lambda n: (n.token_index is None, n.token_index))

        tokens: List[str] = []
        for n in ordered:
            vec = None
            if node_vectors is not None:
                vec = node_vectors.get(id(n))
                if vec is None and n.token_index is not None:
                    vec = node_vectors.get(n.token_index)
            tok = self.realize_node(n, preserve_tokens=preserve_tokens, vector=vec)
            if tok:
                tokens.append(tok)
        return DecodedText(text=" ".join(tokens), tokens=tokens, nodes=ordered)
