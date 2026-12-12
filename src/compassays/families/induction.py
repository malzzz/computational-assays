"""Induction positive control: continue a repeated random word sequence.

Program IR::

    {"seq": ["frog", "lamp", ...], "gap": ["coin", ...], "upto": 4}

Prompt text (raw completion only): the sequence, the gap words, then the
sequence again through ``seq[upto]``; the answer is ``seq[upto + 1]``. Words
in ``seq`` are distinct, so the answer is the unique successor of the current
word in the first occurrence. Candidates: the words of ``seq``.

Minimal-pair axis ``successor``: the successor word in the first occurrence is
replaced by a word that appears nowhere else; nothing else changes.
"""
from __future__ import annotations

import copy as _copy

from ..render import Assembled
from ..rng import DetRNG
from ..templates import Template, draw_template, split_words

name = "induction"
formats = {"text": ("plain",)}
defaults = {"n_seq": 12, "n_gap": 4, "upto": 5, "axis": "successor"}


def factors(params: dict) -> dict[str, list]:
    return {"flip": [False, True]}


def interpret(program: dict) -> str:
    seq, j = program["seq"], program["upto"]
    if len(set(seq)) != len(seq) or set(seq) & set(program["gap"]):
        raise ValueError("sequence words must be distinct and absent from the gap")
    if not 0 <= j < len(seq) - 1:
        raise ValueError("upto out of range")
    return seq[j + 1]


def candidates(program: dict) -> list:
    return sorted(program["seq"])


def dependency(program: dict) -> dict:
    seq, j = program["seq"], program["upto"]
    n, g = len(seq), len(program["gap"])
    return {"kind": "induction", "cue_word_positions": [j, n + g + j],
            "answer_first_occurrence": j + 1, "word_distance_to_source": (n + g + j) - (j + 1) + 1}


def assemble_item(program: dict, template: Template, language: str, fmt: str) -> Assembled:
    if (language, fmt) != ("text", "plain"):
        raise ValueError("induction is raw text only")
    words = program["seq"] + program["gap"] + program["seq"][: program["upto"] + 1]
    spans: dict[str, tuple[int, int]] = {}
    pos = 0
    parts = []
    for i, w in enumerate(words):
        if i:
            parts.append(" ")
            pos += 1
        spans[f"w{i}"] = (pos, pos + len(w))
        parts.append(w)
        pos += len(w)
    return Assembled("plain", "".join(parts), " ", spans)


def generate_pair(rng: DetRNG, split: str, p: dict, cell: dict):
    words = split_words(split)
    if p["n_seq"] + p["n_gap"] + 1 > len(words):
        raise ValueError("not enough words in the split pool")
    tmpl = draw_template(rng.child("template"), split, ["-"], 1)
    pick = rng.sample(words, p["n_seq"] + p["n_gap"] + 1)
    seq, gap, alt = pick[: p["n_seq"]], pick[p["n_seq"]: -1], pick[-1]
    prog_a = {"seq": seq, "gap": gap, "upto": p["upto"]}
    prog_b = _copy.deepcopy(prog_a)
    prog_b["seq"][p["upto"] + 1] = alt
    edit = {"what": "successor", "position": p["upto"] + 1, "a": seq[p["upto"] + 1], "b": alt}
    meta = {"axis": "successor", "edit": edit, "roles": {}}
    if cell.get("flip"):
        prog_a, prog_b = prog_b, prog_a
        meta["edit"] = {**edit, "a": edit["b"], "b": edit["a"]}
    return prog_a, prog_b, meta, tmpl
