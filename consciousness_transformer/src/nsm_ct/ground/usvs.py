"""USVS v2 — the NSM-free Universal Semantic Vector Space.

Cleanly separates semantic representation into three orthogonal blocks:
- **Block A** (`ext_axes` + lexicon operator axes): closed-class grammatical /
  operator readings (`fn.<lang>.<word>.<k>`) and surface inflection offsets
  (`form_dense` / `form_signature`). Zero on all open-class WordNet synsets.
- **Block B** (`lex:`, `anc:`, `attr:`): NSM-free taxonomic and domain coordinates
  over WordNet's full hierarchy (all-depth IC-weighted ancestors + inherited domains,
  branch-deduplicated).
- **Block C** (`scale:`): signed bipolar WordNet scales (`[-1.0, +1.0]`) built
  deterministically from antonym / attribute / similar_to / also_see relations and
  SemCor markedness — zero English cue-word lists.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse

from .axes import (
    DEFAULT_LEXICON_DIR,
    append_unique_tiebreakers,
    build_block_b,
    build_block_d,
    morphology_dims_for,
    operator_axes,
)
from .normalize import cosine
from .polarity import build_block_c
from .relations import (
    ANTONYM_TIERS,
    DEFAULT_ANTONYM_TIERS,
    extract_synset_graph,
    extract_word_antonyms,
    extract_word_genus,
)

SCHEMA_VERSION = "usvs-3"

_MORPHY_POS_ORDER: Tuple[str, ...] = ("n", "v", "a")
_UPOS_TO_WN: Dict[str, Tuple[str, ...]] = {
    "NOUN": ("n",), "PROPN": ("n",),
    "VERB": ("v",),
    "ADJ": ("a", "s"),
    "ADV": ("r",),
    "AUX": ("v",),
}
_MORPHY_VALID_POS = frozenset({"n", "v", "a", "r"})
_FUNCTION_POS_TAGS = frozenset({
    "AUX", "DET", "ADP", "PART", "PRON", "CCONJ", "SCONJ",
    "PUNCT", "NUM", "SYM", "INTJ",
})

LEXICON_DIR = DEFAULT_LEXICON_DIR
EXT_AXES_FILE = "ext_axes.json"
DEFAULT_LEXICON_LANGS: Tuple[str, ...] = ("en", "es")
_LEXICON_CACHE: Dict[str, Dict] = {}


def _wn_pos_of_sense_id(sense_id: str) -> Optional[str]:
    if sense_id.startswith("fn."):
        return None
    parts = sense_id.rsplit(".", 2)
    return parts[1] if len(parts) == 3 else None


def load_ext_axes(in_dir) -> List[Dict[str, str]]:
    """Load `ext_axes.json` beside a USVS directory, or `[]` when absent."""
    f = Path(in_dir) / EXT_AXES_FILE
    if not f.exists():
        return []
    return json.loads(f.read_text(encoding="utf-8"))["axes"]


def load_lexicon(lang: str) -> Dict:
    """Load `quantum_parser/lexicons/<lang>.json` (cached per process)."""
    if lang not in _LEXICON_CACHE:
        f = LEXICON_DIR / f"{lang}.json"
        _LEXICON_CACHE[lang] = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    return _LEXICON_CACHE[lang]


def _pos_priority_sort(sense_ids: List[str], wn_pos: Optional[frozenset]) -> List[str]:
    if not wn_pos:
        return sense_ids
    matched = [s for s in sense_ids if _wn_pos_of_sense_id(s) in wn_pos]
    if not matched:
        return sense_ids
    matched_set = set(matched)
    return matched + [s for s in sense_ids if s not in matched_set]


@dataclass
class USVS:
    version: str
    fingerprint: str
    axes: List[str]
    core_words: List[str]
    core_coords: np.ndarray                    # lightweight metadata or empty [0, D]
    sense_ids: List[str]
    sense_lemmas: List[List[str]]
    sense_indptr: np.ndarray                   # CSR indptr [N+1]
    sense_axis_idx: np.ndarray                 # CSR col indices
    sense_axis_val: np.ndarray                 # CSR float32 values (signed in [-1, 1])
    antonyms: List[Tuple[str, str, str]]       # (a, b, tier)
    genus: List[Tuple[str, str]]               # (hyponym, hypernym_head)
    meta: Dict
    n_base_axes: int = -1
    extended: bool = False

    def word_coord(self, word: str) -> Optional[np.ndarray]:
        i = self._word_index.get(word.lower())
        if i is not None and len(self.core_coords) > i:
            return self.core_coords[i]
        return None

    def sense_signature(self, sense_id: str) -> Dict[str, float]:
        i = self._sense_index.get(sense_id)
        if i is None:
            return {}
        lo, hi = self.sense_indptr[i], self.sense_indptr[i + 1]
        return {self.axes[j]: float(v)
                for j, v in zip(self.sense_axis_idx[lo:hi], self.sense_axis_val[lo:hi])}

    def sense_dense(self, sense_id: str) -> Optional[np.ndarray]:
        i = self._sense_index.get(sense_id)
        if i is None:
            return None
        v = np.zeros(len(self.axes), dtype=np.float32)
        lo, hi = self.sense_indptr[i], self.sense_indptr[i + 1]
        v[self.sense_axis_idx[lo:hi]] = self.sense_axis_val[lo:hi]
        return v

    def form_signature(self, sense_id: str, subtypes: Iterable[str] = ()) -> Dict[str, float]:
        """Sense signature plus Block A morphological inflection offsets (e.g. `BEFORE`, `MUCH_MANY`)."""
        sig = self.sense_signature(sense_id)
        if not sig or sense_id.startswith("fn."):
            return sig
        for ax, val in morphology_dims_for(subtypes).items():
            if ax in self._axis_index and val > sig.get(ax, 0.0):
                sig[ax] = val
        return sig

    def form_dense(self, sense_id: str, subtypes: Iterable[str] = ()) -> Optional[np.ndarray]:
        """Dense coordinate of `sense_id` with morphological Block A inflection offsets applied."""
        v = self.sense_dense(sense_id)
        if v is None or sense_id.startswith("fn."):
            return v
        for ax, val in morphology_dims_for(subtypes).items():
            j = self._axis_index.get(ax)
            if j is not None and val > v[j]:
                v[j] = val
        return v

    def senses_of(self, word: str) -> List[str]:
        return self._lemma_index.get(word.lower(), [])

    def senses_of_surface(
        self, word: str, pos_hint: Optional[str] = None, lang: str = "en",
    ) -> Tuple[List[str], str]:
        """Map a surface token to ordered candidate sense ids + lemma used."""
        from .. import wordnet as _wn_mod

        w = word.lower()
        fn = self._fn_index.get((lang, w))
        if fn:
            if pos_hint is None:
                return [fn[0][1]], w
            hit = [sid for pos_set, sid in fn if pos_hint in pos_set]
            if hit:
                return hit, w

        wn_pos = _UPOS_TO_WN.get(pos_hint) if pos_hint else None
        wn_pos_set = frozenset(wn_pos) if wn_pos else None
        is_function = pos_hint in _FUNCTION_POS_TAGS

        raw = self.senses_of(w)
        if raw:
            ordered = _pos_priority_sort(raw, wn_pos_set)
            if is_function or wn_pos_set is None:
                return ordered, w
            if any(_wn_pos_of_sense_id(s) in wn_pos_set for s in raw):
                return ordered, w
            for pos in wn_pos:
                if pos not in _MORPHY_VALID_POS:
                    continue
                lemma = _wn_mod.morphy(w, pos)
                if not lemma or lemma == w:
                    continue
                extra = [s for s in self.senses_of(lemma) if _wn_pos_of_sense_id(s) in wn_pos_set]
                if extra:
                    extra_set = set(extra)
                    return extra + [s for s in ordered if s not in extra_set], w
            return ordered, w

        if is_function:
            return [], w

        order = list(wn_pos) if wn_pos_set is not None else list(_MORPHY_POS_ORDER)
        for pos in order:
            if pos not in _MORPHY_VALID_POS:
                continue
            lemma = _wn_mod.morphy(w, pos)
            if not lemma or lemma == w:
                continue
            if wn_pos_set is None and len(lemma) < 3 and len(w) >= 3:
                continue
            lemma_cands = self.senses_of(lemma)
            if lemma_cands:
                return _pos_priority_sort(lemma_cands, wn_pos_set), lemma
        return [], w

    def similarity(self, a: str, b: str) -> float:
        sa, sb = self.senses_of(a), self.senses_of(b)
        if sa and sb:
            return cosine(self.sense_dense(sa[0]), self.sense_dense(sb[0]))
        ca, cb = self.word_coord(a), self.word_coord(b)
        if ca is not None and cb is not None:
            return cosine(ca, cb)
        return 0.0

    def antonyms_of(self, word: str, tiers: Sequence[str] = DEFAULT_ANTONYM_TIERS) -> List[str]:
        w, ts = word.lower(), set(tiers)
        return sorted({b if a == w else a for a, b, t in self.antonyms if t in ts and w in (a, b)})

    def genus_of(self, word: str) -> List[str]:
        w = word.lower()
        return sorted({g for a, g in self.genus if a == w})

    def extend(
        self,
        ext_axes: Sequence[Dict[str, str]],
        langs: Sequence[str] = DEFAULT_LEXICON_LANGS,
    ) -> "USVS":
        """Ensure closed-class axes & `fn.<lang>.<word>.<k>` lexicon senses are loaded cleanly."""
        if self.extended:
            return self
        new_names = [a["name"] for a in ext_axes if a["name"] not in self._axis_index]
        for lex in (load_lexicon(lang) for lang in langs):
            for entry in lex.get("entries", {}).values():
                for reading in entry.get("readings", ()):
                    for ax in reading.get("dims", {}):
                        if ax not in self._axis_index and ax not in new_names:
                            new_names.append(ax)
        if new_names:
            self.axes = list(self.axes) + sorted(new_names)
            if self.core_coords.shape[0] > 0:
                self.core_coords = np.concatenate(
                    [self.core_coords,
                     np.zeros((self.core_coords.shape[0], len(new_names)), dtype=self.core_coords.dtype)],
                    axis=1,
                )
            else:
                self.core_coords = np.zeros((0, len(self.axes)), dtype=np.float32)
            self._axis_index = {a: i for i, a in enumerate(self.axes)}

        idxs: List[int] = []
        vals: List[float] = []
        indptr: List[int] = []
        new_ids: List[str] = []
        new_lemmas: List[List[str]] = []
        fn_index: Dict[Tuple[str, str], List[Tuple[frozenset, str]]] = {}

        for lang in langs:
            for word, entry in load_lexicon(lang).get("entries", {}).items():
                for k, r in enumerate(entry.get("readings", ()), 1):
                    row = {self._axis_index[a]: float(w) for a, w in r.get("dims", {}).items()}
                    if not row:
                        continue
                    sid = f"fn.{lang}.{word}.{k}"
                    new_ids.append(sid)
                    new_lemmas.append([word])
                    for j in sorted(row):
                        idxs.append(j)
                        vals.append(row[j])
                    indptr.append(len(idxs))
                    fn_index.setdefault((lang, word.lower()), []).append((frozenset(r["pos"]), sid))

        n0, nnz0 = len(self.sense_ids), int(self.sense_indptr[-1])
        self.sense_ids = list(self.sense_ids) + new_ids
        self.sense_lemmas = list(self.sense_lemmas) + new_lemmas
        self.sense_indptr = np.concatenate(
            [self.sense_indptr, nnz0 + np.asarray(indptr, dtype=np.int64)]
        )
        self.sense_axis_idx = np.concatenate([self.sense_axis_idx, np.asarray(idxs, dtype=np.int32)])
        self.sense_axis_val = np.concatenate([self.sense_axis_val, np.asarray(vals, dtype=np.float32)])
        for i, sid in enumerate(new_ids):
            self._sense_index[sid] = n0 + i
        self._fn_index = fn_index
        self.extended = True
        return self

    def __post_init__(self) -> None:
        if self.n_base_axes < 0:
            self.n_base_axes = len(self.axes)
        self._axis_index = {a: i for i, a in enumerate(self.axes)}
        self._fn_index: Dict[Tuple[str, str], List[Tuple[frozenset, str]]] = {}
        self._word_index = {w: i for i, w in enumerate(self.core_words)}
        self._sense_index = {s: i for i, s in enumerate(self.sense_ids)}
        self._lemma_index: Dict[str, List[str]] = {}
        for sid, lemmas in zip(self.sense_ids, self.sense_lemmas):
            for lem in lemmas:
                self._lemma_index.setdefault(lem.lower(), []).append(sid)
        from ..wordnet import senses as _senses
        for lem, sids in self._lemma_index.items():
            if len(sids) > 1:
                order = {s["sense_id"]: k for k, s in enumerate(_senses(lem))}
                sids.sort(key=lambda s: order.get(s, 999))


def build_usvs(
    *,
    max_senses: Optional[int] = None,
    min_anc_df: int = 8,
    dedup_r: float = 0.94,
    sim_decay: float = 0.85,
    also_decay: float = 0.50,
    deriv_decay: float = 0.65,
    min_prop_df: int = 5,
    ext_axes_dir: Optional[Path] = None,
    langs: Sequence[str] = DEFAULT_LEXICON_LANGS,
    log=None,
) -> USVS:
    """Build deterministic NSM-free USVS v3 from WordNet + closed-class lexicon data."""
    def say(msg: str) -> None:
        if log:
            log(msg)

    graph = extract_synset_graph(max_senses=max_senses)
    n_syn = len(graph.all_ss)
    say(f"synsets extracted: {n_syn}")

    default_ext_dir = ext_axes_dir or (Path(__file__).resolve().parents[3] / "data" / "usvs")
    ext_defs = load_ext_axes(default_ext_dir)
    lexicons = [load_lexicon(l) for l in langs]
    axes_a = operator_axes(ext_defs, lexicons)
    M_a = sparse.csr_matrix((n_syn, len(axes_a)), dtype=np.float64)

    M_b, axes_b, counts_b = build_block_b(graph, min_anc_df=min_anc_df, dedup_r=dedup_r)
    say(f"block B: {len(axes_b)} axes ({counts_b})")

    M_c, axes_c, counts_c = build_block_c(
        graph, sim_decay=sim_decay, also_decay=also_decay, deriv_decay=deriv_decay,
    )
    say(f"block C: {len(axes_c)} scales ({counts_c})")

    M_d, M_c, axes_d, counts_d = build_block_d(graph, M_c=M_c, lexicons=lexicons, min_prop_df=min_prop_df, dedup_r=dedup_r)
    say(f"block D: {len(axes_d)} gloss props ({counts_d})")

    M_raw = sparse.hstack([M_a, M_b, M_c, M_d], format="csr")
    M, axes_e, counts_e = append_unique_tiebreakers(M_raw)
    say(f"block E: {len(axes_e)} unique tie-breakers ({counts_e})")

    axes = axes_a + axes_b + axes_c + axes_d + axes_e

    ants = extract_word_antonyms(graph)
    genus_edges = extract_word_genus(graph)
    sense_lemmas = [sorted({l.name().lower() for l in ss.lemmas()}) for ss in graph.all_ss]

    meta = {
        "schema": SCHEMA_VERSION,
        "blocks": {
            "block_a": len(axes_a),
            "block_b": len(axes_b),
            "block_c": len(axes_c),
            "block_d": len(axes_d),
            "block_e": len(axes_e),
        },
        "counts": {
            "axes": len(axes),
            "block_a_axes": len(axes_a),
            "block_b_axes": len(axes_b),
            "block_c_axes": len(axes_c),
            "block_d_axes": len(axes_d),
            "block_e_axes": len(axes_e),
            "senses": n_syn,
            "antonym_edges": len(ants),
            "genus_edges": len(genus_edges),
            **counts_b,
            **counts_c,
            **counts_d,
            **counts_e,
        },
        "params": {
            "min_anc_df": min_anc_df,
            "dedup_r": dedup_r,
            "sim_decay": sim_decay,
            "also_decay": also_decay,
            "deriv_decay": deriv_decay,
            "min_prop_df": min_prop_df,
        },
    }
    fp = hashlib.sha256(json.dumps({"axes": axes, "meta": meta}, sort_keys=True).encode()).hexdigest()[:16]

    return USVS(
        version=SCHEMA_VERSION,
        fingerprint=fp,
        axes=axes,
        core_words=[],
        core_coords=np.zeros((0, len(axes)), dtype=np.float32),
        sense_ids=list(graph.sids),
        sense_lemmas=sense_lemmas,
        sense_indptr=M.indptr.astype(np.int64),
        sense_axis_idx=M.indices.astype(np.int32),
        sense_axis_val=M.data.astype(np.float32),
        antonyms=ants,
        genus=genus_edges,
        meta=meta,
    )


def save_usvs(u: USVS, out_dir) -> Path:
    if u.extended:
        raise ValueError("refusing to save an extended USVS: save the unextended base artifact")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "usvs.npz",
        core_words=np.asarray(u.core_words),
        core_coords=u.core_coords,
        sense_ids=np.asarray(u.sense_ids),
        sense_indptr=u.sense_indptr,
        sense_axis_idx=u.sense_axis_idx,
        sense_axis_val=u.sense_axis_val,
    )
    with gzip.open(out / "usvs_senses.json.gz", "wt", encoding="utf-8") as f:
        json.dump(u.sense_lemmas, f, separators=(",", ":"))
    (out / "usvs_meta.json").write_text(
        json.dumps(
            {
                "version": u.version,
                "fingerprint": u.fingerprint,
                "axes": u.axes,
                "antonyms": u.antonyms,
                "genus": u.genus,
                "meta": u.meta,
            },
            indent=1,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return out


def _load_base(in_dir) -> USVS:
    p = Path(in_dir)
    z = np.load(p / "usvs.npz", allow_pickle=False)
    m = json.loads((p / "usvs_meta.json").read_text(encoding="utf-8"))
    with gzip.open(p / "usvs_senses.json.gz", "rt", encoding="utf-8") as f:
        sense_lemmas = json.load(f)
    return USVS(
        version=m["version"],
        fingerprint=m["fingerprint"],
        axes=m["axes"],
        core_words=[str(w) for w in z["core_words"]],
        core_coords=z["core_coords"],
        sense_ids=[str(s) for s in z["sense_ids"]],
        sense_lemmas=sense_lemmas,
        sense_indptr=z["sense_indptr"],
        sense_axis_idx=z["sense_axis_idx"],
        sense_axis_val=z["sense_axis_val"],
        antonyms=[tuple(e) for e in m["antonyms"]],
        genus=[tuple(e) for e in m["genus"]],
        meta=m["meta"],
    )


def load_usvs(
    in_dir,
    extended: bool = True,
    langs: Sequence[str] = DEFAULT_LEXICON_LANGS,
) -> USVS:
    """Load the USVS artifact (`extended=True` loads closed-class `fn.*` senses)."""
    u = _load_base(in_dir)
    if extended:
        u.extend(load_ext_axes(in_dir), langs)
    return u


def export_dictionary(u: USVS, path) -> int:
    """Export the human-browsable sense->coordinate dictionary (`JSONL.gz`)."""
    from ..wordnet import _wn

    glosses = {ss.name(): ss.definition() for ss in _wn().all_synsets()}
    n = 0
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for sid, lemmas in zip(u.sense_ids, u.sense_lemmas):
            f.write(
                json.dumps(
                    {
                        "sense": sid,
                        "lemmas": lemmas,
                        "gloss": glosses.get(sid, ""),
                        "axes": u.sense_signature(sid),
                    },
                    separators=(",", ":"),
                )
                + "\n"
            )
            n += 1
    return n
