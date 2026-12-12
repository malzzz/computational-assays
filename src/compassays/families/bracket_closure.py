"""Bracket-closure positive control: predict the next closing bracket.

Program IR::

    {"open": [{"kind": "call", "name": "f"}, {"kind": "list"}, {"kind": "dict"}],
     "levels": [[<element>, ...], [...], [...]],   # completed elements inside each open level
     "atom": "x"}

where an element is an atom (``"y"``) or a completed group
``{"kind": ..., "name"/"key": ..., "items": [<element>, ...], "decoy": "(]"}``.
The prompt is the expression with every ``open`` bracket still open, ending
right after the final atom, e.g.::

    value = f(a, [b, (c, d), {'k': e, 'q': [g]}, x

and the answer is the closer of the innermost *open* bracket (here ``]``),
which in general is not the last bracket written: completed groups between the
innermost opener and the slot (``n_closed``) must be skipped, so this is a
genuine stack computation. String-literal decoys containing brackets may sit
inside completed calls.

The slot always follows an atom. GPT-style pre-tokenizers make a run of
punctuation one pre-token, so a slot *inside* a run of closers (after ``]``,
before ``)``) has no canonical token boundary; after an atom it does.
Candidates are ``)``, ``]``, ``}``, scored by first character
(``first_char``): every token whose text begins with that closer counts,
including merged runs such as ``])``.

Minimal-pair axis ``opener``: the innermost open bracket changes kind.
"""
from __future__ import annotations

import copy as _copy

from ..render import Assembled
from ..rng import DetRNG
from ..templates import TRACE_NAMES, Template, draw_template

name = "bracket_closure"
formats = {"python": ("plain",), "javascript": ("plain",)}
defaults = {"depth": 3, "n_closed": 1, "n_siblings": 1, "n_decoys": 0,
            "kinds": ["call", "index", "dict", "list", "paren"], "axis": "opener"}
CLOSER = {"call": ")", "index": "]", "dict": "}", "list": "]", "paren": ")"}
DECOY_STRINGS = ["(]", "[}", "{)", ")(", "]["]


def factors(params: dict) -> dict[str, list]:
    return {"flip": [False, True]}


def interpret(program: dict) -> str:
    if not program["open"]:
        raise ValueError("no open bracket")
    return CLOSER[program["open"][-1]["kind"]]


def candidates(program: dict) -> list:
    return [")", "]", "}"]


def remaining_closers(program: dict) -> list[str]:
    return [CLOSER[o["kind"]] for o in reversed(program["open"])]


def dependency(program: dict) -> dict:
    return {"kind": "stack", "open_depth": len(program["open"]), "answer_opener": len(program["open"]) - 1,
            "closed_groups_after_innermost": sum(1 for e in program["levels"][-1] if isinstance(e, dict)),
            "remaining_closers": remaining_closers(program)}


def _open_text(o: dict) -> str:
    k = o["kind"]
    if k == "call":
        return f"{o['name']}("
    if k == "index":
        return f"{o['name']}["
    if k == "dict":
        return "{"
    if k == "list":
        return "["
    return "("


def _elem_text(e, in_dict: bool, keys: list[str]) -> str:
    """Render one element; dict members get a 'key': prefix."""
    prefix = ""
    if in_dict:
        prefix = f"'{keys.pop(0)}': "
    if isinstance(e, str):
        return prefix + e
    inner_dict = e["kind"] == "dict"
    ikeys = list(e.get("keys", []))
    items = [_elem_text(x, inner_dict, ikeys) for x in e["items"]]
    if e.get("decoy"):
        items = [f"'{e['decoy']}'"] + items
    return prefix + _open_text(e) + ", ".join(items) + CLOSER[e["kind"]]


def assemble_item(program: dict, template: Template, language: str, fmt: str) -> Assembled:
    if fmt != "plain" or language not in ("python", "javascript"):
        raise ValueError("bracket closure is raw code only")
    text = "value = " if language == "python" else "const value = "
    spans: dict[str, tuple[int, int]] = {}
    n = len(program["open"])
    pending_key = ""  # a dict level's key for the nested open bracket that follows it
    for i, o in enumerate(program["open"]):
        text += pending_key
        t = _open_text(o)
        spans[f"o{i}"] = (len(text), len(text) + len(t))
        text += t
        in_dict = o["kind"] == "dict"
        keys = list(o.get("keys", []))
        elems = [_elem_text(e, in_dict, keys) for e in program["levels"][i]]
        last = i == n - 1
        if last:
            atom = (f"'{keys.pop(0)}': " if in_dict else "") + program["atom"]
            elems.append(atom)
        body = ", ".join(elems)
        if not last and elems:
            body += ", "
        text += body
        pending_key = f"'{keys.pop(0)}': " if in_dict and not last else ""
    a = len(text) - len(program["atom"])
    spans["atom"] = (a, len(text))
    return Assembled("plain", text, "", spans)


def generate_pair(rng: DetRNG, split: str, p: dict, cell: dict):
    names = TRACE_NAMES[split]
    tmpl = draw_template(rng.child("template"), split, names, 3)
    kinds = p["kinds"]
    key_pool = [a + b for a in "abcefghjknpqruvwxyz" for b in "bcefghjknpqruvwxyz" if a != b]

    def atom():
        return rng.choice(names)

    def keys(n):
        return rng.sample(key_pool, n)

    decoys_left = [p["n_decoys"]]

    def group(depth_left: int) -> dict:
        k = rng.choice(kinds)
        n_items = rng.randint(1, 2)
        items = [group(depth_left - 1) if depth_left > 1 and rng.bernoulli(1, 3) else atom() for _ in range(n_items)]
        g = {"kind": k, "items": items}
        if k in ("call", "index"):
            g["name"] = rng.choice(names)
        if k == "dict":
            g["keys"] = keys(len(items))
        if k in ("call", "list", "paren") and decoys_left[0] > 0:
            g["decoy"] = rng.choice(DECOY_STRINGS)
            decoys_left[0] -= 1
        return g

    opens, levels = [], []
    for i in range(p["depth"]):
        k = rng.choice(kinds)
        o = {"kind": k}
        if k in ("call", "index"):
            o["name"] = rng.choice(names)
        last = i == p["depth"] - 1
        n_el = p["n_closed"] if last else rng.randint(0, p["n_siblings"])
        if last:
            els = [group(2) for _ in range(n_el)]
        else:
            els = [group(2) if rng.bernoulli(1, 2) else atom() for _ in range(n_el)]
        if k == "dict":
            # one key per element, plus one for the nested opener or the final atom
            o["keys"] = keys(len(els) + 1)
        opens.append(o)
        levels.append(els)
    prog_a = {"open": opens, "levels": levels, "atom": atom()}
    old = opens[-1]
    alts = [k for k in kinds if CLOSER[k] != CLOSER[old["kind"]]]
    new_kind = rng.choice(alts)
    nb = {"kind": new_kind}
    if new_kind in ("call", "index"):
        nb["name"] = old.get("name") or rng.choice(names)
    if new_kind == "dict":
        nb["keys"] = keys(len(levels[-1]) + 1)
    prog_b = _copy.deepcopy(prog_a)
    prog_b["open"][-1] = nb
    edit = {"what": "innermost_opener", "opener": len(opens) - 1, "a": old, "b": nb}
    meta = {"axis": "opener", "edit": edit, "roles": {"answer_opener": len(opens) - 1}}
    if cell.get("flip"):
        prog_a, prog_b = prog_b, prog_a
        meta["edit"] = {**edit, "a": edit["b"], "b": edit["a"]}
    return prog_a, prog_b, meta, tmpl
