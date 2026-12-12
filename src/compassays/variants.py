"""Surface variants of an item with the same computation and answer.

Used for the renamed-identifier robustness *measurement* (never a gate).
``rename`` relabels identifiers consistently with other names from the same
split's pool, so a variant never borrows validation surface forms for a dev
item (or the reverse). The interpreter must give the same answer; the
dependency graph is recomputed.
"""
from __future__ import annotations

import copy

from .families import get
from .item import Item
from .rng import DetRNG, derive_seed
from .templates import DICT_NAMES, LIST_NAMES, TRACE_NAMES


def _mapping(rng: DetRNG, used: list[str], pool: list[str]) -> dict[str, str]:
    targets = rng.sample(pool, len(used))
    if targets == used and len(pool) > len(used):
        targets = rng.sample([p for p in pool if p not in used], len(used))
    return dict(zip(used, targets))


def rename(item: Item, k: int = 0) -> Item:
    rng = DetRNG(derive_seed("rename", item.item_id, k))
    prog = copy.deepcopy(item.program)
    split = item.split
    if item.family == "list_state":
        used = sorted({st["name"] for st in prog["statements"]} | {st["src"] for st in prog["statements"] if "src" in st})
        m = _mapping(rng, used, LIST_NAMES[split])
        for st in prog["statements"]:
            st["name"] = m[st["name"]]
            if "src" in st:
                st["src"] = m[st["src"]]
        prog["query"]["name"] = m[prog["query"]["name"]]
    elif item.family == "variable_tracing":
        used = sorted({st["var"] for st in prog["statements"]})
        m = _mapping(rng, used, TRACE_NAMES[split])
        for st in prog["statements"]:
            st["var"] = m[st["var"]]
            for key in ("src", "a", "b"):
                if key in st["expr"]:
                    st["expr"][key] = m[st["expr"][key]]
        prog["query"]["var"] = m[prog["query"]["var"]]
    elif item.family == "kv_lookup":
        others = [n for n in DICT_NAMES[split] if n != prog["dict"]]
        m = {prog["dict"]: rng.choice(others)}
        prog["dict"] = m[prog["dict"]]
    else:
        raise ValueError(f"no rename transform for {item.family}")
    fam = get(item.family)
    from .render import value_key
    if value_key(fam.interpret(prog)) != item.answer["value_key"]:
        raise AssertionError("rename changed the answer")
    d = item.to_json()
    d.update(item_id=f"{item.item_id}-r{k}", program=prog, dependency=fam.dependency(prog),
             annotations={**item.annotations, "variant_of": item.item_id, "transform": "rename", "mapping": m})
    return Item(**d)
