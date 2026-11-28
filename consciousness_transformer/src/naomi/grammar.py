"""Grammar data loader and adjacency-table derivation from parser grammar JSON.

Reads word-order and lift rules strictly as data from
``quantum_parser/grammars/<lang>.json`` with zero hardcoded language rules.
"""
from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

CT_DIR = Path(__file__).resolve().parents[2]
REPO = CT_DIR.parent
DEFAULT_GRAMMAR = REPO / "quantum_parser" / "grammars" / "english.json"

_REF = re.compile(r"^(anchor|before\[(\d+|\*)\]|after\[(\d+|\*)\])$")


@dataclass(frozen=True)
class Entry:
    """One licensed (head, relation, dependent) adjacency read from a grammar rule."""
    rule: str
    head: str          # anchor category (NodeType name)
    dep: str           # dependent slot category
    rel: str           # connection type (SUBJECT, DESCRIPTION, MODIFICATION, PREPOSITION...)
    side: str          # "before" | "after" the anchor
    idx: int           # position in that side's slot list (-1 = quantifier-many)
    result: str        # category the rule builds
    extra: tuple[str, ...] = ()   # other slots the rule needs (function words / punctuation)


@dataclass
class OrderTable:
    entries: List[Entry] = field(default_factory=list)
    lift: Dict[str, set] = field(default_factory=dict)   # cat -> cats it can serve as (closure)
    conn_types: set = field(default_factory=set)         # all connection names in the grammar
    tag_to_cat: Dict[str, str] = field(default_factory=dict)

    def serves(self, cat: str, wanted: str) -> bool:
        return cat == wanted or wanted in self.lift.get(cat, ())

    def find(self, rel: str, head_cat: str, dep_cat: str, allow_extra=False) -> List[Entry]:
        return [
            e for e in self.entries
            if e.rel == rel and self.serves(head_cat, e.head)
            and self.serves(dep_cat, e.dep) and (allow_extra or not e.extra)
        ]


def load_grammar(path=DEFAULT_GRAMMAR) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _ref(s: str):
    m = _REF.match(s)
    if not m:
        return None
    if s == "anchor":
        return ("anchor", 0)
    side = "before" if s.startswith("before") else "after"
    k = s[s.index("[") + 1:-1]
    return (side, -1 if k == "*" else int(k))


def derive_order_table(grammar: dict, tag_to_cat: Optional[Dict[str, str]] = None) -> OrderTable:
    """Read adjacency/ordering facts out of the rule patterns. Pure data transform."""
    if tag_to_cat is None:  # the parser's own POS-tag -> node-category map (data in enums.py)
        qp = str(REPO / "quantum_parser")
        if qp not in sys.path:
            sys.path.insert(0, qp)
        from src.parser.enums import TAG_TO_NODE_TYPE
        tag_to_cat = {t.name: n.name for t, n in TAG_TO_NODE_TYPE.items()}
    tb = OrderTable(tag_to_cat=dict(tag_to_cat))
    for name in grammar["order"]:
        for r in grammar["rulesets"][name]["rules"]:
            pat = r["pattern"]
            anchor = pat["anchor"]
            slots = {("before", i): s for i, s in enumerate(pat.get("before", []))}
            slots.update({("after", i): s for i, s in enumerate(pat.get("after", []))})
            conns = r.get("connections", [])
            for c in conns:
                tb.conn_types.add(c["type"])
            if not conns and not slots:       # unit lift: anchor X builds Y  (e.g. NOUN -> NOMINAL)
                if r["result"] != anchor["type"] and not anchor.get("subtypes"):
                    tb.lift.setdefault(anchor["type"], set()).add(r["result"])
                continue
            touched, new = set(), []
            for c in conns:
                a, b = _ref(c["from"]), _ref(c["to"])
                if a is None or b is None or (a[0] == "anchor") == (b[0] == "anchor"):
                    continue
                dep = b if a[0] == "anchor" else a
                key = (dep[0], max(dep[1], 0))
                if key not in slots:
                    continue
                touched.add(key)
                if dep[1] < 0:
                    touched.update(k for k in slots if k[0] == dep[0])
                s = slots[key]
                if anchor.get("subtypes") or s.get("subtypes") or s.get("subcategories"):
                    continue
                new.append((c["type"], s["type"], dep[0], dep[1]))
            extra = tuple(
                s["type"] + ("/" + "|".join(s.get("subtypes", [])) if s.get("subtypes") else "")
                for k, s in slots.items() if k not in touched
            )
            for rel, dcat, side, idx in new:
                tb.entries.append(Entry(name, anchor["type"], dcat, rel, side, idx, r["result"], extra))
    changed = True
    while changed:
        changed = False
        for k, vs in list(tb.lift.items()):
            for v in list(vs):
                for w in tb.lift.get(v, ()):
                    if w not in vs:
                        vs.add(w)
                        changed = True
    return tb
