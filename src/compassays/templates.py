"""Surface templates, partitioned so that dev and validation never share one.

A *template* is every surface choice that is not part of the computation:
identifier names, object IDs, dictionary keys, value words, header comments,
chat instruction wording. Each pool is split into disjoint dev and validation
halves, either by an explicit list or by a fixed hash partition. Validation
items therefore use identifiers, IDs, keys, values and wordings never seen in
dev items. ``tests/test_splits.py`` asserts the disjointness.
"""
from __future__ import annotations

import hashlib
import string
from dataclasses import dataclass, field

from .rng import DetRNG

SPLITS = ("dev", "validation")


def hash_split(kind: str, token: str) -> str:
    """Fixed partition of a surface token into dev or validation."""
    d = hashlib.sha256(f"compassays-split/{kind}/{token}".encode()).digest()
    return SPLITS[d[0] & 1]


# Identifier names for list objects. Disjoint by construction; none shadow a
# Python or JavaScript builtin or keyword.
LIST_NAMES = {
    "dev": ["items", "stock", "queue", "crew", "slots", "tray", "batch", "group",
            "cart", "deck", "shelf", "lineup"],
    "validation": ["pool", "crate", "roster", "bin", "rack", "panel", "fleet",
                   "stack", "basket", "drawer", "squad", "column"],
}

# Single-letter variable names for tracing. 'l', 'o', 'I', 'O' are excluded as
# visually confusable with digits.
TRACE_NAMES = {
    "dev": list("abcdefghkm"),
    "validation": list("npqrstuvwxyz"),
}

# Dictionary variable names.
DICT_NAMES = {
    "dev": ["d", "table", "lookup", "registry"],
    "validation": ["m", "index", "catalog", "mapping"],
}

HEADERS = {
    "python": {
        "dev": ["# scratch", "# state update", "# quick check"],
        "validation": ["# worksheet", "# example run", "# trace"],
    },
    "javascript": {
        "dev": ["// scratch", "// state update", "// quick check"],
        "validation": ["// worksheet", "// example run", "// trace"],
    },
}

# Chat instruction wordings; {lang} is "Python" or "JavaScript", {stmt} is
# "print" or "console.log".
CHAT_INSTRUCTIONS = {
    "dev": [
        "What does the final {stmt} statement in this {lang} program output? Reply with only that output.",
        "Run this {lang} program in your head. What does its last line output? Reply with the output alone.",
    ],
    "validation": [
        "Determine the output of the last {stmt} call in the {lang} code below. Answer with just the output.",
        "Here is a short {lang} program. Give exactly what its final line outputs, and nothing else.",
    ],
}

# Common English nouns, curated so that for the Qwen4 tokenizer each word is a
# single token both with a leading space (" apple", raw comment slots) and
# without (chat answers), no word is a prefix of another (complete answers are
# prefix-free), and none starts with a contraction suffix (see below). Other
# tokenizers are qualified, not assumed: a multi-token word is still scored
# exactly by complete-answer scoring. tests/test_tokenizer_qwen4.py re-checks
# the Qwen4 properties. Partitioned by hash into dev and validation.
_WORDS = """
anchor apple arrow axe badge bag ball band bank basket bean bear bed bee bell
belt bench berry bike bird blade board boat bone book boot box brain branch
bread brick bridge brush bucket bus cake camel camera cap castle cat cell chain
chair chalk chest church circle clock cloud coal coat coin comb cookie corn cow
cream cube cup egg engine fan farm field finger fire fish flag flower fog forest
fork fox frame frog fruit gate ghost gift glass grass hall hammer hand hat hawk
heart hill hole hook horn horse house ice ink iron jar key king kite knife lace
lake lamp leaf leg letter lid line lion lip lock log neck needle nest net nose
nut oil orange orbit oven owl pan paper park path pear pen pie pin pipe plate
pond pool pot queen rabbit rail rain ray rice ring river road robe robot roof
room root rose rug van vine wagon wand watch web wheel wing wire wolf wood worm
yard
""".split()
WORDS = sorted(set(_WORDS))


# GPT-style pre-tokenizers (including Qwen4's) split a case-insensitive
# contraction after a quote: 'stone' -> "'s" + "tone", but 'apple' -> "'" + "apple".
# IDs, keys and value words never begin with a contraction suffix, so every
# quoted token in a panel has the same quote-then-word structure.
_CONTRACTIONS = ("s", "t", "m", "d", "ll", "re", "ve")


def contraction_safe(s: str) -> bool:
    return not s.lower().startswith(_CONTRACTIONS)


def split_words(split: str) -> list[str]:
    return [w for w in WORDS if hash_split("word", w) == split and contraction_safe(w)]


_CONS = "BCDFGHJKLMNPQRSTVWXZ"
_UPPER = string.ascii_uppercase


def random_code(rng: DetRNG, split: str, length: int = 4, avoid: set[str] | None = None) -> str:
    """Uppercase object ID in the split's hash partition."""
    avoid = avoid or set()
    while True:
        code = "".join(rng.choice(_UPPER) for _ in range(length))
        if code not in avoid and hash_split("code", code) == split and contraction_safe(code):
            return code


_KEY_LETTERS = "abcdefghijkmnpqrstuvwxyz"  # no 'l', 'o'
_KEY_DIGITS = "23456789"  # no '0', '1'


def random_key(rng: DetRNG, split: str, avoid: set[str] | None = None) -> str:
    """Dictionary key: letter, letter, digit (e.g. 'kq7'), in the split's partition."""
    avoid = avoid or set()
    while True:
        key = rng.choice(_KEY_LETTERS) + rng.choice(_KEY_LETTERS) + rng.choice(_KEY_DIGITS)
        if key not in avoid and hash_split("key", key) == split and contraction_safe(key):
            return key


def key_neighbours(key: str, kind: str, split: str) -> list[str]:
    """Keys at a controlled, single-edit similarity to ``key``, in the same split.

    kind: 'substitution' (one character changed, same class),
          'transposition' (the two letters swapped),
          'prefix' (same two letters, different digit),
          'suffix' (same second letter and digit, different first letter).
    """
    out: set[str] = set()
    a, b, c = key
    if kind in ("substitution", "prefix"):
        out |= {a + b + d for d in _KEY_DIGITS if d != c}
    if kind in ("substitution", "suffix"):
        out |= {x + b + c for x in _KEY_LETTERS if x != a}
    if kind == "substitution":
        out |= {a + x + c for x in _KEY_LETTERS if x != b}
    if kind == "transposition" and a != b:
        out.add(b + a + c)
    return sorted(k for k in out if k != key and hash_split("key", k) == split and contraction_safe(k))


def edit_distance(a: str, b: str) -> int:
    """Damerau-Levenshtein (optimal string alignment) distance."""
    d = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        d[i][0] = i
    for j in range(len(b) + 1):
        d[0][j] = j
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
    return d[len(a)][len(b)]


@dataclass(frozen=True)
class Template:
    """The surface choices for one item, drawn from one split's pools."""

    split: str
    header_index: int
    instruction_index: int
    names: tuple[str, ...] = field(default_factory=tuple)

    def header(self, language: str) -> str:
        return HEADERS[language][self.split][self.header_index]

    def instruction(self, language: str) -> str:
        lang = {"python": "Python", "javascript": "JavaScript"}[language]
        stmt = {"python": "print", "javascript": "console.log"}[language]
        return CHAT_INSTRUCTIONS[self.split][self.instruction_index].format(lang=lang, stmt=stmt)

    def to_json(self) -> dict:
        return {"split": self.split, "header_index": self.header_index,
                "instruction_index": self.instruction_index, "names": list(self.names)}

    @classmethod
    def from_json(cls, d: dict) -> "Template":
        return cls(d["split"], d["header_index"], d["instruction_index"], tuple(d["names"]))


def draw_template(rng: DetRNG, split: str, name_pool: list[str], n_names: int) -> Template:
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    return Template(
        split=split,
        header_index=rng.below(len(HEADERS["python"][split])),
        instruction_index=rng.below(len(CHAT_INSTRUCTIONS[split])),
        names=tuple(rng.sample(name_pool, n_names)),
    )
